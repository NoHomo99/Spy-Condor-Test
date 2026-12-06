"""
SPY 0DTE Iron Condor Tester (v1, model-based)
Logic: each day, sell an iron condor at the open with short strikes k expected-moves away,
hold to the close, score it against the actual SPY day. Credits are MODELED (Black-Scholes
from VIX), not real option quotes. See the assumptions caption in the app.
Requirements: streamlit yfinance pandas numpy altair
"""
import math

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="0DTE Iron Condor Tester", layout="wide")
START = "2005-01-01"
T = 1 / 252  # one trading day of variance

# ---------------- Sidebar ----------------
st.sidebar.header("Settings")
st.sidebar.subheader("Structure")
k_mult = st.sidebar.number_input("Short strikes: N expected moves from open", value=1.0, min_value=0.25, step=0.25)
width = st.sidebar.number_input("Wing width ($)", value=5.0, min_value=1.0, step=1.0)
min_credit = st.sidebar.number_input("Skip if net credit below ($/share)", value=0.15, step=0.05)
contracts = st.sidebar.number_input("Contracts", value=1, min_value=1, step=1)
st.sidebar.subheader("Pricing model")
iv_mult = st.sidebar.number_input("0DTE IV = VIX x", value=1.0, min_value=0.3, step=0.05)
skew = st.sidebar.number_input("Put IV premium (%)", value=10.0, step=5.0)
slip = st.sidebar.number_input("Entry slippage ($/share)", value=0.03, step=0.01)
comm = st.sidebar.number_input("Commission ($/contract/leg)", value=0.65, step=0.05)
st.sidebar.subheader("Exit")
use_stop = st.sidebar.checkbox("Stop out when a short strike is touched", value=False)
stop_frac = st.sidebar.number_input("Spread value at touch (fraction of wing width)", value=0.5,
                                    min_value=0.1, max_value=1.0, step=0.05)
stop_slip = st.sidebar.number_input("Stop exit slippage ($/share)", value=0.10, min_value=0.0, step=0.05)
st.sidebar.subheader("Gates (block entries when off)")
vix_lo = st.sidebar.number_input("VIX open at least", value=12.0, step=1.0)
vix_hi = st.sidebar.number_input("VIX open at most", value=35.0, step=1.0)
gap_gate = st.sidebar.checkbox("Skip big overnight gaps", value=True)
gap_mult = st.sidebar.number_input("...gap larger than x expected moves", value=0.75, step=0.25)
term_gate = st.sidebar.checkbox("VIX9D <= VIX (no short-term stress)", value=False)
trend_gate = st.sidebar.checkbox("SPY above 200d SMA", value=False)
days_ok = st.sidebar.multiselect("Trade days", ["Mon", "Tue", "Wed", "Thu", "Fri"],
                                 default=["Mon", "Tue", "Wed", "Thu", "Fri"])
start_year = st.sidebar.number_input("Analysis start year", value=2016, min_value=2006, max_value=2025, step=1)
if st.sidebar.button("Refresh data"):
    st.cache_data.clear()

st.title("SPY 0DTE Iron Condor Tester")


# ---------------- Data ----------------
@st.cache_data(ttl=900)
def load(start: str) -> pd.DataFrame:
    raw = yf.download(["SPY", "^VIX", "^VIX9D"], start=start, auto_adjust=False, progress=False)
    o, h, l, c = raw["Open"], raw["High"], raw["Low"], raw["Close"]
    out = pd.DataFrame({
        "open": o["SPY"], "high": h["SPY"], "low": l["SPY"], "close": c["SPY"],
        "vix_o": o["^VIX"], "vix_c": c["^VIX"],
        "v9_o": o["^VIX9D"] if "^VIX9D" in o else np.nan,
        "v9_c": c["^VIX9D"] if "^VIX9D" in c else np.nan,
    })
    return out.dropna(subset=["open", "close", "vix_o"])


try:
    d = load(START)
except Exception as e:
    st.error(f"Data load failed: {e}")
    st.stop()

# ---------------- Pricing + simulation ----------------
_erf = np.vectorize(math.erf)


def ncdf(x):
    return 0.5 * (1 + _erf(np.asarray(x, dtype=float) / math.sqrt(2)))


def bs(S, K, sig, call):
    st_ = sig * math.sqrt(T)
    d1 = (np.log(S / K) + 0.5 * sig ** 2 * T) / st_
    d2 = d1 - st_
    if call:
        return S * ncdf(d1) - K * ncdf(d2)
    return K * ncdf(-d2) - S * ncdf(-d1)


def simulate(df, k, w, ok, iv_m=None, sl=None):
    """Per-day iron condor result. pnl is NaN on days with no trade.
    Strikes come from VIX itself; iv_m only changes the option prices (credit)."""
    iv_m = iv_mult if iv_m is None else iv_m
    sl = slip if sl is None else sl
    S = df.open.values
    sd = S * df.vix_o.values / 100 * math.sqrt(T)
    kc, kp = np.round(S + k * sd), np.round(S - k * sd)
    iv = df.vix_o.values / 100 * iv_m
    piv = iv * (1 + skew / 100)
    credit = (bs(S, kp, piv, False) - bs(S, kp - w, piv, False)
              + bs(S, kc, iv, True) - bs(S, kc + w, iv, True)) - sl
    trade = ok.values & (credit >= min_credit) & (credit < w)
    c = df.close.values
    settle = credit - np.clip(kp - c, 0, w) - np.clip(c - kc, 0, w)
    touched = (df.high.values >= kc) | (df.low.values <= kp)
    stopped = touched & use_stop
    # Stop fills when the breached spread is worth ~stop_frac of its width, plus exit slippage.
    stop_pnl = np.maximum(credit - stop_frac * w - stop_slip, -(w - credit))
    pnl_sh = np.where(stopped, stop_pnl, settle)
    fees = comm * 4 * (1 + stopped.astype(int))
    pnl = (pnl_sh * 100 - fees) * contracts
    return pd.DataFrame({
        "credit": credit, "kc": kc, "kp": kp, "touched": touched & trade,
        "pnl": np.where(trade, pnl, np.nan),
    }, index=df.index)


def stats(pnl, name, touched=None):
    x = pnl.dropna()
    if x.empty:
        return {"Cohort": name, "Trades": 0}
    loss = x[x <= 0].sum()
    cum = x.cumsum()
    row = {
        "Cohort": name, "Trades": len(x), "Win %": (x > 0).mean() * 100,
        "Avg $/trade": x.mean(), "Total $": x.sum(),
        "Profit factor": x[x > 0].sum() / -loss if loss < 0 else np.nan,
        "Worst day $": x.min(), "Max drawdown $": (cum - cum.cummax()).min(),
    }
    if touched is not None:
        row["Strike touched %"] = touched[x.index].mean() * 100
    return row


# ---------------- Indicators and gates ----------------
d["prev_close"] = d.close.shift(1)
d["gap"] = d.open / d.prev_close - 1
d["sd0"] = d.vix_o / 100 * math.sqrt(T)  # expected 1-day move as a fraction
d["sma200"] = d.close.shift(1).rolling(200).mean()
d["ts"] = d.v9_o / d.vix_o
d = d.iloc[200:]
d = d[d.index >= f"{int(start_year)}-01-01"]
if term_gate:
    d = d[d.ts.notna()]
if len(d) < 250:
    st.error("Not enough data for these settings.")
    st.stop()

wd_map = {0: "Mon", 1: "Tue", 2: "Wed", 3: "Thu", 4: "Fri"}
g_vix = (d.vix_o >= vix_lo) & (d.vix_o <= vix_hi)
g_gap = d.gap.abs() <= gap_mult * d.sd0 if gap_gate else pd.Series(True, index=d.index)
g_term = d.ts <= 1 if term_gate else pd.Series(True, index=d.index)
g_trend = d.open > d.sma200 if trend_gate else pd.Series(True, index=d.index)
g_day = pd.Series(d.index.dayofweek.map(wd_map).isin(days_ok), index=d.index)
ok = g_vix & g_gap & g_term & g_trend & g_day
all_ok = pd.Series(True, index=d.index)

st.caption(f"Analysis period: {d.index[0].date()} to {d.index[-1].date()}"
           + (" (VIX9D gate on: starts when VIX9D data allows)" if term_gate else ""))

res = simulate(d, k_mult, width, ok)
base = simulate(d, k_mult, width, all_ok)

# ---------------- Latest bar + next-session preview ----------------
st.subheader("Latest session")
t = d.iloc[-1]
prev = pd.DataFrame({"open": [t.close], "high": [t.close], "low": [t.close], "close": [t.close],
                     "vix_o": [t.vix_c if pd.notna(t.vix_c) else t.vix_o]}, index=[d.index[-1]])
pv = simulate(prev, k_mult, width, pd.Series([True], index=prev.index)).iloc[0]
c1, c2, c3 = st.columns(3)
c1.metric("Next-session preview (from last close)", f"{pv.kp:.0f}/{pv.kp - width:.0f} - {pv.kc:.0f}/{pv.kc + width:.0f}")
c2.metric("Est. credit", f"${pv.credit:.2f}/sh")
c3.metric("As of", str(d.index[-1].date()))

okf = lambda b: "✅" if bool(b) else "❌"
check = pd.DataFrame([
    (f"VIX open in {vix_lo:g}-{vix_hi:g}", f"{t.vix_o:.1f}", okf(g_vix.iloc[-1])),
    ("Gap within limit" + ("" if gap_gate else " (off)"), f"{t.gap * 100:+.2f}% vs {gap_mult * t.sd0 * 100:.2f}%",
     okf(g_gap.iloc[-1]) if gap_gate else "➖"),
    ("VIX9D <= VIX" + ("" if term_gate else " (off)"), f"{t.ts:.2f}", okf(g_term.iloc[-1]) if term_gate else "➖"),
    ("SPY above 200d SMA" + ("" if trend_gate else " (off)"), f"{t.open:.2f} vs {t.sma200:.2f}",
     okf(g_trend.iloc[-1]) if trend_gate else "➖"),
], columns=["Gate (latest bar)", "Value", "Met"])
st.dataframe(check, hide_index=True, use_container_width=True)

# ---------------- Results ----------------
st.subheader("Results")
rows = [stats(res.pnl, "Gated entries", res.touched), stats(base.pnl, "All days (no gates)", base.touched)]
st.dataframe(pd.DataFrame(rows).round(1), hide_index=True, use_container_width=True)

eq = pd.concat([
    pd.DataFrame({"Date": res.pnl.dropna().index, "Cumulative $": res.pnl.dropna().cumsum().values, "Series": "Gated"}),
    pd.DataFrame({"Date": base.pnl.dropna().index, "Cumulative $": base.pnl.dropna().cumsum().values, "Series": "All days"}),
])
st.altair_chart(alt.Chart(eq).mark_line().encode(x="Date:T", y="Cumulative $:Q", color="Series:N"),
                use_container_width=True)
st.caption("Iron condors win small and lose big, so judge them by max drawdown and worst day, not win rate alone.")

# ---------------- By year ----------------
st.subheader("By year")
yr = []
for y, g in res.pnl.groupby(res.index.year):
    x = g.dropna()
    if len(x):
        yr.append({"Year": int(y), "Trades": len(x), "Win %": (x > 0).mean() * 100,
                   "Avg $/trade": x.mean(), "Total $": x.sum(), "Worst $": x.min()})
st.dataframe(pd.DataFrame(yr).round(1), hide_index=True, use_container_width=True)

# ---------------- By VIX regime (all days) ----------------
st.subheader("By VIX regime (all days, no gates)")
bins = [0, 15, 20, 25, 35, 200]
labels = ["<15", "15-20", "20-25", "25-35", "35+"]
bucket = pd.cut(d.vix_o, bins=bins, labels=labels)
vr = []
for lab in labels:
    m = (bucket == lab).values
    x = base.pnl[m].dropna()
    if len(x):
        vr.append({"VIX open": lab, "Trades": len(x), "Win %": (x > 0).mean() * 100,
                   "Avg $/trade": x.mean(), "Total $": x.sum(), "Worst $": x.min()})
st.dataframe(pd.DataFrame(vr).round(1), hide_index=True, use_container_width=True)

# ---------------- Robustness grid ----------------
st.subheader("Robustness grid (nearby settings)")
ks = [max(0.25, k_mult - 0.5), k_mult, k_mult + 0.5]
ws = [max(1.0, width - 2), width, width + 3]
grid = {}
for k_ in ks:
    for w_ in ws:
        r_ = simulate(d, k_, w_, ok).pnl.dropna()
        grid[(k_, w_)] = (len(r_), (r_ > 0).mean() * 100 if len(r_) else np.nan,
                          r_.mean() if len(r_) else np.nan, r_.sum())


def grid_df(i):
    return pd.DataFrame([[grid[(k_, w_)][i] for w_ in ws] for k_ in ks],
                        index=[f"{k_:g} moves" for k_ in ks],
                        columns=[f"${w_:g} wings" for w_ in ws]).round(1)


tabs = st.tabs(["Trades", "Win %", "Avg $/trade", "Total $"])
for i, tb in enumerate(tabs):
    tb.dataframe(grid_df(i), use_container_width=True)
pos = sum(1 for v in grid.values() if v[3] > 0)
thin = sum(1 for v in grid.values() if v[0] < 100)
st.write(f"{pos} of {len(grid)} nearby settings have positive total P&L. "
         f"{thin} cells have fewer than 100 trades, so read those loosely.")
st.caption("Centered on your sidebar settings. An edge that only appears in one cell is likely overfit.")

# ---------------- Breakeven sweep ----------------
st.subheader("Breakeven sweep (IV multiplier x slippage)")
st.caption("Same strikes and gates as your settings; only the option prices change. Lower IV multiplier = you collect "
           "less credit than VIX implies. Where avg $/trade crosses zero is how much pricing cushion the edge has.")
mults = [1.2, 1.1, 1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4]
slips = sorted({round(float(slip), 2), 0.05, 0.10, 0.15})
sw = {}
for m_ in mults:
    for s_ in slips:
        r_ = simulate(d, k_mult, width, ok, iv_m=m_, sl=s_).pnl.dropna()
        sw[(m_, s_)] = (len(r_), (r_ > 0).mean() * 100 if len(r_) else np.nan,
                        r_.mean() if len(r_) else np.nan, r_.sum() if len(r_) else np.nan)


def sweep_df(i):
    return pd.DataFrame([[sw[(m_, s_)][i] for s_ in slips] for m_ in mults],
                        index=[f"IV x{m_:g}" for m_ in mults],
                        columns=[f"slip ${s_:.2f}" for s_ in slips]).round(1)


stabs = st.tabs(["Avg $/trade", "Total $", "Win %", "Trades"])
for tb, i in zip(stabs, [2, 3, 1, 0]):
    tb.dataframe(sweep_df(i), use_container_width=True)


def breakeven(s_):
    pts = [(m_, sw[(m_, s_)][2]) for m_ in mults if not np.isnan(sw[(m_, s_)][2])]
    for (m1, a1), (m2, a2) in zip(pts, pts[1:]):
        if a1 > 0 >= a2:
            return m1 + (m2 - m1) * a1 / (a1 - a2)
    return None


lines = []
for s_ in slips:
    be = breakeven(s_)
    avgs = [sw[(m_, s_)][2] for m_ in mults if not np.isnan(sw[(m_, s_)][2])]
    if be is not None:
        txt = f"breaks even near IV x{be:.2f}"
    elif avgs and all(a > 0 for a in avgs):
        txt = "positive at every multiplier tested"
    else:
        txt = "negative at every multiplier tested"
    lines.append(f"slip ${s_:.2f}: {txt}")
st.write("  \n".join(lines))
st.caption("Trade counts shrink at low multipliers because the min-credit filter skips thin-credit days, so check the "
           "Trades tab before trusting a cell.")

# ---------------- Recent trades ----------------
rec = res[res.pnl.notna()].tail(12).iloc[::-1]
if len(rec):
    st.subheader("Recent trades")
    st.dataframe(pd.DataFrame({
        "Date": [x.date() for x in rec.index],
        "Put spread": [f"{a:.0f}/{a - width:.0f}" for a in rec.kp],
        "Call spread": [f"{a:.0f}/{a + width:.0f}" for a in rec.kc],
        "Credit": rec.credit.round(2).values,
        "SPY close": d.close.loc[rec.index].round(2).values,
        "P&L $": rec.pnl.round(0).values,
    }), hide_index=True, use_container_width=True)

st.caption(
    "Research tool, not financial advice. MODEL ASSUMPTIONS: entry at the SPY open, hold to the close; credits are "
    "Black-Scholes priced from the VIX open (x your IV multiplier, plus put skew), not real quotes; the stop "
    "triggers on any intraday touch of a short strike (even if price later recovers) and exits at a fixed fraction "
    "of the wing width plus slippage, since daily bars can't show the true spread value at the touch; "
    "daily SPY expirations only existed from 2022, so earlier years are hypothetical. Data: Yahoo Finance."
)
