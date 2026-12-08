"""
Smart Scanner: Pakistan Stock Exchange + Crypto + Forex.  Technical analysis picks its own best holding time; fundamentals give scenario prices
with dated events and news.   Run locally:  streamlit run app.py
"""
import html as _h

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import psx_scanner as ps

st.set_page_config(page_title="Smart Scanner", page_icon="📈", layout="wide", initial_sidebar_state="expanded")

CSS = """
<style>
.block-container {padding-top: 1.1rem; padding-bottom: 3rem; max-width: 1250px;}
[data-testid="stSidebar"] {border-right: 1px solid rgba(128,128,128,.25);}
.brand {display:flex; align-items:center; gap:10px; margin: 2px 0 14px 0;}
.brand .logo {font-size: 1.9rem; background: linear-gradient(135deg,#6366f1,#10b981); border-radius: 12px; padding: 4px 9px;}
.brand .t {font-weight: 800; font-size: 1.1rem; line-height: 1.1;} .brand .s {font-size: .72rem; opacity: .65;}
.hdr {background: linear-gradient(120deg, rgba(99,102,241,.40), rgba(16,185,129,.28)); border: 1px solid rgba(255,255,255,.12);
      border-radius: 18px; padding: 18px 24px; margin-bottom: 16px; box-sizing: border-box; max-width: 100%;}
.hdr h1 {margin: 0; font-size: 1.65rem; line-height: 1.2;} .hdr p {margin: 6px 0 0 0; opacity: .78; font-size: .9rem; line-height: 1.45;}
.hero0 {background: radial-gradient(circle at 15% 20%, rgba(99,102,241,.45), transparent 55%), radial-gradient(circle at 85% 80%, rgba(16,185,129,.35), transparent 55%),
        rgba(128,128,128,.10); border: 1px solid rgba(128,128,128,.28); border-radius: 22px; padding: 34px 32px 28px 32px; margin-bottom: 18px;}
.hero0 h1 {font-size: 2.3rem; margin: 0 0 8px 0; line-height: 1.15; font-weight: 800;}
.hero0 p {font-size: 1.02rem; opacity: .85; margin: 0 0 14px 0; max-width: 760px; line-height: 1.5;}
.pill {display:inline-block; padding: 5px 14px; border-radius: 999px; font-size: .8rem; font-weight: 600; margin: 3px 6px 3px 0;
       background: rgba(255,255,255,.10); border: 1px solid rgba(255,255,255,.18);}
.sec {font-size: 1.15rem; font-weight: 800; margin: 20px 0 8px 0;}
.card {background: rgba(128,128,128,.10); border: 1px solid rgba(128,128,128,.22); border-radius: 14px; padding: 14px 16px; margin-bottom: 10px;}
.card:hover {border-color: rgba(99,102,241,.55);}
.mcard {background: rgba(128,128,128,.10); border: 1px solid rgba(128,128,128,.25); border-radius: 18px; padding: 18px 18px 12px 18px; min-height: 150px;}
.mcard.sel {border-color: #6366f1; box-shadow: 0 0 0 2px rgba(99,102,241,.35);}
.mcard .em {font-size: 2rem;} .mcard .nm {font-size: 1.1rem; font-weight: 800; margin-top: 2px;} .mcard .ds {font-size: .82rem; opacity: .75; margin: 4px 0 8px 0;}
.dot {display:inline-block; width:9px; height:9px; border-radius:50%; margin-right:6px;} .dot.on {background:#22c55e; box-shadow:0 0 8px #22c55e;} .dot.off {background:#ef4444;}
.fcard {background: linear-gradient(160deg, rgba(99,102,241,.14), rgba(128,128,128,.07)); border: 1px solid rgba(128,128,128,.25); border-radius: 16px; padding: 16px; min-height: 120px;}
.fcard .nm {font-weight: 800; font-size: 1rem;} .fcard .ds {font-size: .82rem; opacity: .75; margin-top: 4px;}
.hero {background: linear-gradient(135deg, rgba(99,102,241,.20), rgba(128,128,128,.08)); border: 1px solid rgba(128,128,128,.30);
       border-radius: 18px; padding: 18px 20px; margin-bottom: 12px;}
.hero .sym {font-size: 1.9rem; font-weight: 800; line-height: 1.1;} .hero .px {font-size: 1.1rem; opacity: .85; margin-top: 2px;}
.hero .score {font-size: 2.4rem; font-weight: 800; text-align: right; line-height: 1;} .hero .sub {font-size: .8rem; opacity: .7; text-align: right;}
.badge {display: inline-block; padding: 3px 12px; border-radius: 999px; font-weight: 700; font-size: .78rem; margin-right: 6px; border: 1px solid;}
.buy {background: rgba(22,163,74,.18); color: #22c55e; border-color: #16a34a;} .sell {background: rgba(220,38,38,.18); color: #ef4444; border-color: #dc2626;}
.wait {background: rgba(202,138,4,.18); color: #eab308; border-color: #ca8a04;} .info {background: rgba(99,102,241,.18); color: #818cf8; border-color: #6366f1;}
.pos {background: rgba(22,163,74,.18); color: #22c55e; border-color: #16a34a;} .neu {background: rgba(202,138,4,.18); color: #eab308; border-color: #ca8a04;}
.neg {background: rgba(220,38,38,.18); color: #ef4444; border-color: #dc2626;} .na {background: rgba(128,128,128,.18); color: #9ca3af; border-color: #6b7280;}
.tile {background: rgba(128,128,128,.10); border: 1px solid rgba(128,128,128,.22); border-radius: 12px; padding: 10px 8px; text-align: center; margin-bottom: 8px;}
.tile .lab {font-size: .72rem; opacity: .7; text-transform: uppercase; letter-spacing: .04em;} .tile .val {font-size: 1.25rem; font-weight: 800; margin-top: 2px;}
.tile .sub {font-size: .75rem; opacity: .8;} .tile.g .val {color: #22c55e;} .tile.r .val {color: #ef4444;}
.chip {display: inline-block; padding: 2px 9px; border-radius: 8px; font-size: .78rem; margin: 2px 4px 2px 0; background: rgba(128,128,128,.14); border: 1px solid rgba(128,128,128,.25);}
.ok {border-color: #16a34a;} .bad {border-color: #dc2626; opacity: .85;}
.fh {font-size: .8rem; opacity: .75;} .fs {font-size: 1.6rem; font-weight: 800;}
div.stButton > button {border-radius: 11px; font-weight: 600;}
div.stButton > button[kind="primary"] {background: linear-gradient(90deg,#6366f1,#10b981); border: 0; color: #fff; font-weight: 700; padding: .5rem 1.5rem;}
div.stButton > button[kind="primary"]:hover {filter: brightness(1.12);}
.stTabs [data-baseweb="tab-list"] {gap: 4px;} .stTabs [data-baseweb="tab"] {border-radius: 10px 10px 0 0; padding: 8px 14px;}
.stTextInput input, .stNumberInput input {border-radius: 10px;}
@media (max-width: 700px) {.hero0 h1 {font-size: 1.6rem;} .hero0 {padding: 22px 18px;}}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

MK = {"Pakistan Stock Exchange (PSX)": "PSX", "Crypto": "Crypto", "Forex": "Forex"}
MK_INFO = {"PSX": ("🇵🇰", "Pakistan Stock Exchange", "600+ stocks. Intraday to 10-day trades, fundamentals, sector outlook and policy news."),
           "Crypto": ("🪙", "Crypto", "Top 23 coins, 24/7. Long and short ideas, real 5-minute history, news and regulation risk."),
           "Forex": ("💱", "Forex and gold", "Majors, crosses, gold, silver and oil. Long and short ideas, central-bank and macro news.")}
MODES = {"Auto: best holding time (recommended)": "Auto", "Intraday only (same day)": "Intraday", "Swing only (days)": "Swing"}
PAGES = ["🏠 Home", "🔍 Analyse one symbol", "🏆 Best opportunities (ranked)", "🏛 Fundamentals and sectors"]
GROUPS = {"asset": "This asset", "sector": "Sector / related", "market": "Whole market", "macro": "Economy and central banks", "world": "World events"}
SIGCOL = {"BUY": "color:#22c55e;font-weight:700", "SELL (short)": "color:#ef4444;font-weight:700", "EXIT / AVOID": "color:#ef4444;font-weight:700", "NO TRADE": "color:#eab308"}
STANCE_CLS = {"Positive": "pos", "Slightly positive": "pos", "Neutral": "neu", "Weak": "neg", "Avoid": "neg", "No data": "na"}
SYMS = {"PSX": ["OGDC", "PPL", "HUBC", "LUCK", "MEBL", "ENGRO"], "Crypto": ["BTC", "ETH", "SOL", "XRP", "DOGE", "BNB"], "Forex": ["EURUSD", "GBPUSD", "USDJPY", "XAUUSD", "USDCAD", "AUDUSD"]}

for k_, d_ in (("_market", list(MK)[0]), ("_mode", list(MODES)[0]), ("page", PAGES[0])):
    st.session_state.setdefault(k_, d_)


def market_status(m):
    now = pd.Timestamp.now(tz="Asia/Karachi")
    wd, mins = now.weekday(), now.hour * 60 + now.minute
    if m == "PSX":
        on = wd < 5 and 9 * 60 + 15 <= mins <= 15 * 60 + 30
        return on, "Open now" if on else "Closed", "Mon-Fri 09:15-15:30 PKT"
    if m == "Crypto":
        return True, "Open 24/7", "never closes"
    u = now.tz_convert("UTC")
    on = not ((u.weekday() == 4 and u.hour >= 22) or u.weekday() == 5 or (u.weekday() == 6 and u.hour < 22))
    return on, "Open now" if on else "Closed (weekend)", "Sun 22:00 - Fri 22:00 UTC"


def go(page=None, market_label=None, symbol=None, run=False):
    """Button callback: jump to a page / market / symbol before the next run."""
    if market_label:
        st.session_state["_market"] = market_label
    if page:
        st.session_state["page"] = page
    if symbol:
        st.session_state[f"sym_{MK[st.session_state['_market']]}"] = symbol
        st.session_state[f"fsym_{MK[st.session_state['_market']]}"] = symbol
    if run:
        st.session_state["autorun"] = True


st.sidebar.markdown('<div class="brand"><div class="logo">📈</div><div><div class="t">Smart Scanner</div><div class="s">PSX · Crypto · Forex</div></div></div>', unsafe_allow_html=True)
page = st.sidebar.radio("Navigate", PAGES, key="page", label_visibility="collapsed")
st.sidebar.markdown("---")
use_news = st.sidebar.checkbox("Include news and events", value=True)
demo = st.sidebar.checkbox("Demo data (FAKE prices, test only)", value=False)

if page != PAGES[0]:
    st.markdown('<div class="hdr"><h1>📈 Smart Scanner</h1><p>The analysis chooses the best holding time itself (30 minutes to 10 days) and adds forecast checks, fundamentals, '
                'dated events and news. Educational tool, not financial advice. Always use a stop loss.</p></div>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns([1.1, 1.1, 1])
    market_lbl = c1.selectbox("Market", list(MK), index=list(MK).index(st.session_state["_market"]))
    mode_lbl = c2.selectbox("Trading style", list(MODES), index=list(MODES).index(st.session_state["_mode"]))
    st.session_state["_market"], st.session_state["_mode"] = market_lbl, mode_lbl
    _on, _txt, _sub = market_status(MK[market_lbl])
    c3.markdown(f'<div class="card" style="margin-top:1.7rem;padding:9px 14px"><span class="dot {"on" if _on else "off"}"></span><b>{_txt}</b>'
                f'<br><span class="fh">{_sub}</span></div>', unsafe_allow_html=True)
market_lbl, mode_lbl = st.session_state["_market"], st.session_state["_mode"]
market, mode = MK[market_lbl], MODES[mode_lbl]
cur = ps.CURRENCY[market]
amount = st.sidebar.number_input(f"Example amount ({cur}), only for profit/loss numbers", min_value=0, value=100000, step=10000)
st.sidebar.caption("No holding time to choose: the analysis tests 30 min, 1 h, 2 h, 4 h, 2, 5 and 10 days and shows the best one. The plan does not depend on your capital.")
SIG = (market, mode, demo)
if demo:
    st.error("⚠ DEMO MODE IS ON: all prices below are FAKE, randomly generated. Untick \"Demo data\" in the sidebar for real prices.")


# ------------------------------------------------------------------ helpers
def esc(t):
    return _h.escape(str(t))


def md(t):
    return str(t).replace("$", "\\$")


def badge(text, kind):
    return f'<span class="badge {kind}">{esc(text)}</span>'


def tile(lab, val, sub="", cls=""):
    return f'<div class="tile {cls}"><div class="lab">{esc(lab)}</div><div class="val">{esc(val)}</div><div class="sub">{esc(sub)}</div></div>'


def style_signal(df, col="Direction"):
    sty = df.style
    fn = getattr(sty, "map", None) or sty.applymap
    return fn(lambda v: SIGCOL.get(v, ""), subset=[col])


def show_fig(sym, r):
    fig = ps.draw(sym, r, fig_only=True)
    st.pyplot(fig)
    plt.close(fig)


def headlines(items, n=5):
    for i in items[:n]:
        ic = "🟢" if i["s"] > 0 else "🔴" if i["s"] < 0 else "⚪"
        st.write(f"{ic} {md(i['title'])}  ·  {i['src']}, {i['age']:.0f}d")


def render_news(nb, assets=True):
    if not nb:
        st.info("News is switched off (sidebar).")
        return
    if nb.get("err"):
        st.warning(f"News could not be loaded ({nb['err']}). Check the internet connection and retry.")
        return
    if nb["flags"]:
        st.warning("⚠ **Event risk in the last 2 days** (can move prices sharply, even against a good chart):\n\n" +
                   "\n".join(f"- {md(f['title'])} ({f['src']}, keyword: {f['word']})" for f in nb["flags"]))
    for g, lab in GROUPS.items():
        if g not in nb["groups"] or (g in ("asset", "sector") and not assets):
            continue
        items = nb["groups"][g]
        mood, _ = ps.news_label(nb["scores"].get(g, 0))
        st.markdown(f"**{lab}: {mood}** ({nb['scores'].get(g, 0):+.0f})")
        if items:
            headlines(items)
        else:
            st.caption("No headlines in this period.")
    st.caption("Mood is keyword-based. Read the headlines yourself, especially for intraday trades.")


def show_prediction(sym, results, key, hold=None, default_tf=None, plan=None):
    """Predicted candles for the holding horizon, on any timeframe (intraday candles are simulated from daily data if needed)."""
    hold = hold or 240
    if not hasattr(ps, "forecast_candles"):
        st.error("Your psx_scanner.py on GitHub is the OLD version (it has no prediction code). Replace psx_scanner.py with the new file, "
                 "then reboot the app (Manage app > Reboot).")
        return
    avail = {r["tf"]: r for r in results}
    opts = list(avail)
    sims = [f"{lab} (simulated from daily)" for lab in ("5m", "15m", "30m", "1h")] if "1D" in avail and not any(t in avail for t in ("5m", "15m")) else []
    pick = st.selectbox("Candle timeframe to predict", opts + sims, index=(opts + sims).index(default_tf) if default_tf in (opts + sims) else 0, key=f"fcsel_{key}")
    try:
        _predict(sym, avail, pick, hold, plan)
    except Exception as e:
        st.warning(f"Prediction could not be drawn for this symbol: {e}")


def _predict(sym, avail, pick, hold, plan=None):
    if pick in avail:
        r = avail[pick]
        fc = ps.forecast_candles(r["d"], pick, hold, market, score=r["score"], plan=plan)
        hist = r["d"]
    else:
        lab = pick.split(" ")[0]
        step = {"5m": 5, "15m": 15, "30m": 30, "1h": 60}[lab]
        r = avail["1D"]
        fc = ps.forecast_candles(r["d"], "1D", hold, market, sim_step=step, score=r["score"], plan=plan)
        hist = r["d"]
    if not fc:
        st.info("Not enough history to simulate this timeframe.")
        return
    fig = ps.draw_forecast(sym, hist, fc, r["dec"], plan=plan)
    st.pyplot(fig)
    plt.close(fig)
    st.caption(f"Next {fc['bars']} x {fc['label']} candles ({ps.fmt_dur(hold, market)}): chance up {fc['pu']:.0f}%, median move {fc['med']:+.2f}%, "
               f"likely range (50%) {ps.fp(fc['lo'], r['dec'])} to {ps.fp(fc['hi'], r['dec'])}, wide range (80%) {ps.fp(fc['lo90'], r['dec'])} to {ps.fp(fc['hi90'], r['dec'])}.")
    pp = fc.get("plan_prob")
    if pp:
        st.info(f"🎯 Same simulation, applied to the trade plan drawn on the chart: **{pp['p_t1'] * 100:.0f}%** of simulated paths reach Target 1 before the stop, "
                f"**{pp['p_t2'] * 100:.0f}%** reach Target 2, **{pp['p_sl'] * 100:.0f}%** hit the stop first, {pp['p_none'] * 100:.0f}% do neither within this horizon.")
    ml = fc.get("ml")
    if ml:
        verdict = ("no reliable edge: direction probability kept near 50%" if fc["skill"] < 0.2 else
                   "weak edge: probability moved only a little from 50%" if fc["skill"] < 0.7 else "some edge on this stock's own history")
        st.caption(f"🧪 Model self-check (walk-forward on this symbol's own past, {ml['n_oos']:,} unseen test candles): direction accuracy "
                   f"{ml['acc'] * 100:.0f}% vs {ml['base'] * 100:.0f}% for always guessing the common side, AUC {ml['auc']:.2f} (0.50 = coin flip). "
                   f"Verdict: {verdict}.")
    else:
        st.caption("🧪 Not enough history for the model self-check, so direction is kept at 50%. The ranges still reflect this stock's current volatility.")
    csv = fc["ohlc"].copy()
    for k in ("q10", "q25", "q50", "q75", "q90"):
        csv[f"{k}_price"] = fc[k]
    csv.insert(0, "forecast_made_at", f"{pd.Timestamp.now(tz=ps.TZ):%Y-%m-%d %H:%M}")
    st.download_button("⬇ Download this forecast (CSV) to compare with reality later", csv.to_csv(), f"forecast_{sym}.csv", "text/csv", key=f"dl_{sym}_{pick}")
    st.caption(f"Range width comes from this stock's current volatility (recent days weighted most) and {fc['history']:,} past candles. "
               "The candles show ONE typical scenario drawn from that distribution, not a certain future. No model can reliably predict price direction.")
    with st.expander("🔬 Proof: test this forecast on the stock's own past (check it yourself)"):
        st.write("The test goes back in time about 60 times. Each time it pretends it is that moment (it only sees data up to then), makes the same forecast, "
                 "and then we look at what REALLY happened. If the forecast is honest: the 50% range should contain the real price about 50% of the time, "
                 "the 80% range about 80%, and the direction call should beat a coin flip only if the model has real skill.")
        if pick in avail:
            ptf, pd_, phold = pick, avail[pick]["d"], hold
        else:
            ptf, pd_, phold = "1D", avail["1D"]["d"], ps.SESSION_MIN[market]
            st.caption("Daily-based forecast: the proof tests a 1-day horizon (real intraday history is not available to check smaller candles).")
        pkey = f"proof_{sym}_{ptf}_{int(phold)}_{len(pd_)}"
        if st.button("Run proof test", key=f"btn_{pkey}"):
            with st.spinner("Testing on past data (10 to 40 seconds)..."):
                st.session_state[pkey] = ps.forecast_proof(pd_, ptf, phold, market)
        pr = st.session_state.get(pkey)
        if pkey in st.session_state and not pr:
            st.info("Not enough history on this timeframe for a fair proof test.")
        if pr:
            def tick(v, target, se):
                return "✅" if abs(v - target) <= 2 * se else "⚠"
            st.dataframe(pd.DataFrame([
                {"Check": "50% range really contained the price", "Result": f"{pr['cov50'] * 100:.0f}%", "Honest value": "about 50%", "OK?": tick(pr["cov50"], .5, pr["se50"])},
                {"Check": "80% range really contained the price", "Result": f"{pr['cov80'] * 100:.0f}%", "Honest value": "about 80%", "OK?": tick(pr["cov80"], .8, pr["se80"])},
                {"Check": "Up/down direction call was right", "Result": f"{pr['dir_acc'] * 100:.0f}%", "Honest value": "50% = coin flip, 55%+ = useful", "OK?": "✅" if pr["dir_acc"] > .5 + 2 * pr["se_dir"] else "➖ no proven edge"},
                {"Check": "Brier score (lower is better)", "Result": f"{pr['brier']:.3f}", "Honest value": f"coin flip 0.250, always guessing the common side {pr['brier_base']:.3f}", "OK?": "✅" if pr["brier"] < min(.25, pr["brier_base"]) - .003 else "➖"}]),
                hide_index=True)
            st.caption(f"{pr['n']} past tests, each predicting {pr['horizon']} x {pr['label']} candles ahead. With this few tests, results within about "
                       f"±{2 * pr['se50'] * 100:.0f} points of the honest value are normal luck. "
                       "Range checks ✅ mean the width of the bands can be trusted. A direction call near 50% means: use the bands for stop loss and target sizing, "
                       "not as a buy/sell signal.")
    with st.expander("📋 How to check these predictions yourself"):
        st.markdown("""
1. **Run the proof test above.** It is a true out-of-sample test: no future data is used for any past forecast.
2. **Paper-trade the forecast.** Press *Download this forecast (CSV)* now. After the holding time passes, open the CSV and compare the real price with the
   `q25_price` to `q75_price` columns (should be inside about 1 time in 2) and `q10_price` to `q90_price` (about 4 times in 5). Do this on 20+ forecasts, not 2 or 3.
3. **Check on TradingView.** Open the same stock and timeframe. The bands should look wide enough that normal candles stay inside them most of the time.
4. **Be suspicious of any tool (including this one) that claims 70-90% direction accuracy.** Short-term direction is close to a coin flip; the reliable part is
   *how far* price can move, which is what the bands are for.
5. **Use it for risk, not certainty.** Put the stop loss outside the 50% band's noise, and take profit near the median/upper band.
""")




def render_hero(o, name="", chg=""):
    p, side = o["plan"], o["side"]
    dname = ps.dir_name(o["market"], side)
    kind = "buy" if side > 0 and o["valid"] else "sell" if side < 0 else "wait"
    sm = o.get("sim")
    wc = (f"{sm['blend'] * 100:.0f}% (history {o['bt']['pw'] * 100:.0f}%, simulation {sm['p_t1'] * 100:.0f}%)" if sm and o.get("bt")
          else f"{o['bt']['pw'] * 100:.0f}% (n={o['bt']['n']})" if o.get("bt") else "-")
    left = (f'<div class="sym">{esc(o["sym"])} <span style="font-size:1rem;opacity:.7">{esc(name)}</span></div>'
            f'<div class="px">{ps.fp(o["px"], o["dec"])} {cur if o["market"] == "PSX" else ""} {esc(chg)}</div>'
            f'<div style="margin-top:8px">{badge(dname, kind)}{badge("Grade " + o["grade"], "info")}{badge("Best horizon: " + o["hlabel"], "info")}'
            f'{badge("Chart " + o["tf"], "na")}</div>')
    right = f'<div class="score">{o["rank"]:.0f}<span style="font-size:1rem;opacity:.6">/100</span></div><div class="sub">rank score</div><div class="sub">chance to reach T1 before stop: {wc}</div>'
    st.markdown(f'<div class="hero"><div style="display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap"><div>{left}</div><div>{right}</div></div></div>',
                unsafe_allow_html=True)


def render_idea(o, key="x", chart=True, name="", chg=""):
    """One trade idea: hero card, plan tiles, horizon comparison, checks, news, optional chart."""
    p, dec = o["plan"], o["dec"]
    if not o["side"] or not p:
        st.markdown(f'<div class="card">{badge("NO TRADE", "wait")} No clear trade at any holding time (best combined score {o["final"]:+.0f}). '
                    f'Waiting is a valid position.</div>', unsafe_allow_html=True)
        return
    render_hero(o, name, chg)
    if not o["valid"]:
        st.caption("Not ranked as a trade because: " + "; ".join(o["why_not"]))
    pct = lambda v: f"{100 * (v - p['entry']) / p['entry']:+.2f}%"
    cols = st.columns(4)
    for col, (lab, v, cls) in zip(cols, (("Entry", p["entry"], ""), ("Stop loss", p["sl"], "r"), ("Target 1", p["t1"], "g"), ("Target 2", p["t2"], "g"))):
        col.markdown(tile(lab, ps.fp(v, dec), "" if lab == "Entry" else pct(v), cls), unsafe_allow_html=True)
    cols = st.columns(4)
    cols[0].markdown(tile("Reward : risk", f"{p['tm']:.1f}x", "to Target 1"), unsafe_allow_html=True)
    cols[1].markdown(tile("Target 1 in", ps.fmt_dur(o["t1_min"], o["market"]).replace("~", ""), "expected"), unsafe_allow_html=True)
    cols[2].markdown(tile("Target 2 in", ps.fmt_dur(o["t2_min"], o["market"]).replace("~", ""), "expected"), unsafe_allow_html=True)
    cols[3].markdown(tile("Time-stop", o["hlabel"], "exit if T1 not hit"), unsafe_allow_html=True)
    if o.get("note"):
        st.caption(o["note"])
    sm = o.get("sim")
    if sm:
        kind = {"agree": ("pos", "✅ Technical signal and statistical forecast AGREE"), "mixed": ("neu", "➖ Forecast is neutral on this trade"),
                "disagree": ("neg", "⚠ Technical signal and statistical forecast DISAGREE")}[o.get("agree", "mixed")]
        st.markdown(f'<div class="card">{badge(kind[1], kind[0])}<br><span class="fh">Same horizon, same plan: simulated chance the price ends higher '
                    f'<b>{sm["pu"]:.0f}%</b> · reaches T1 before stop <b>{sm["p_t1"] * 100:.0f}%</b> · reaches T2 <b>{sm["p_t2"] * 100:.0f}%</b> · '
                    f'stop first <b>{sm["p_sl"] * 100:.0f}%</b>. The forecast moves direction only when it has proven skill on this stock; otherwise it stays near 50%, '
                    f'so a BUY with a weak forecast means: the pattern is positive but the edge is small.</span></div>', unsafe_allow_html=True)
    if amount:
        rp = 100 * p["risk"] / p["entry"]
        g1, g2 = 100 * abs(p["t1"] - p["entry"]) / p["entry"], 100 * abs(p["t2"] - p["entry"]) / p["entry"]
        st.caption(f"Example with {amount:,.0f} {cur} (any amount works the same): stop-loss loses about {amount * rp / 100:,.0f}, "
                   f"T1 gains about {amount * g1 / 100:,.0f}, T2 about {amount * g2 / 100:,.0f}.")
    for w in o["warn"]:
        st.warning(w)
    if o.get("fund") and o["fund"].get("st3"):
        v = o["fund"]
        st.markdown(f'**Fundamentals:** 6-12 months {badge(v["st12"], STANCE_CLS[v["st12"]])} long term {badge(v["stL"], STANCE_CLS[v["stL"]])}', unsafe_allow_html=True)
    if o["checks"]:
        st.markdown("".join(f'<span class="chip {"ok" if ok else "bad"}">{"✅" if ok else "❌"} {esc(lab)}</span>' for lab, ok in o["checks"]), unsafe_allow_html=True)
    if o["setups"]:
        st.write("**Intraday setups:** " + "; ".join(f"{n} ({nt})" for n, p_, nt in o["setups"] if p_ * o["side"] > 0))
    pri = o["pri"]
    st.write("**Candles:** " + (", ".join(pri["candles"]) or "none") + "   |   **Chart patterns:** " +
             ("; ".join(f"{n} ({b}) {note}" for n, b, note in pri["chart"]) or "none"))
    if o["news"] and not o["news"].get("err"):
        (st.warning if "CONFLICT" in o["news_note"] else st.caption)(f"News: {o['news_label']} ({o['news_comb']:+.0f}). {o['news_note']}")
        for f in o["flags"][:2]:
            st.caption("Event: " + md(f["title"]))
    if o.get("alts"):
        with st.expander("⏱ How each holding time scored (the best one is chosen for you)"):
            rows = [{"Holding time": a["label"], "Rank": round(a["rank"]) if a["side"] else 0,
                     "Verdict": ("★ BEST" if a["label"] == o["hlabel"] else "setup OK" if a["valid"] else "no clean setup" if not a["side"] else "weak setup")} for a in o["alts"]]
            st.dataframe(pd.DataFrame(rows), hide_index=True, column_config={"Rank": st.column_config.ProgressColumn("Rank", min_value=0, max_value=100, format="%d")})
    if chart:
        show_fig(o["sym"], o["chart_r"])


def _style_ax(ax, title):
    ax.set_facecolor("#0e1117")
    ax.set_title(title, fontsize=9, color="#9ca3af", loc="left")
    ax.tick_params(colors="#9ca3af", labelsize=7)
    for sp in ax.spines.values():
        sp.set_visible(False)


def mini_bar(title, labels, values, colors=None, ref=None, ref_label="", fmt="{:.0f}"):
    fig, ax = plt.subplots(figsize=(3.3, 2.2), facecolor="#0e1117")
    vals = [0 if v is None or pd.isna(v) else float(v) for v in values]
    ax.bar([str(x) for x in labels], vals, color=colors or ["#6366f1"] * len(vals), width=.65)
    if ref is not None and not pd.isna(ref):
        ax.axhline(ref, color="#eab308", ls="--", lw=1)
        ax.text(len(vals) - .5, ref, ref_label, color="#eab308", fontsize=7, va="bottom", ha="right")
    for i, v in enumerate(vals):
        ax.text(i, v, fmt.format(v), ha="center", va="bottom" if v >= 0 else "top", fontsize=7, color="#e5e7eb")
    _style_ax(ax, title)
    fig.tight_layout()
    return fig


def fan_chart(ol):
    fig, ax = plt.subplots(figsize=(7, 2.8), facecolor="#0e1117")
    rows = ol["rows"]
    for i, r in enumerate(rows):
        col = "#22c55e" if r["ret"] >= 0 else "#ef4444"
        ax.vlines(i, r["bear"], r["bull"], color=col, lw=10, alpha=.30)
        ax.plot(i, r["price"], "o", color=col, ms=9)
        ax.text(i, r["bull"], f"{r['bull']:.0f}", ha="center", va="bottom", fontsize=7, color="#9ca3af")
        ax.text(i, r["bear"], f"{r['bear']:.0f}", ha="center", va="top", fontsize=7, color="#9ca3af")
        ax.text(i + .08, r["price"], f"{r['price']:.0f}\n{r['ret']:+.0f}%", fontsize=8, color=col, va="center")
    ax.axhline(ol["price"], color="#60a5fa", ls="--", lw=1)
    ax.text(-.4, ol["price"], f"now {ol['price']:.0f}", color="#60a5fa", fontsize=8, va="bottom")
    ax.set_xticks(range(len(rows)))
    ax.set_xticklabels([r["label"] for r in rows], color="#cbd5e1", fontsize=8)
    ax.set_xlim(-.5, len(rows) - .3)
    _style_ax(ax, "Fundamental scenarios: dot = most likely price, bar = bear to bull range (80%)")
    fig.tight_layout()
    return fig


def render_fund(v, key="f"):
    if not v:
        st.info("Fundamental data is not available right now.")
        return
    if v.get("alt"):
        st.info("Crypto and forex have no company accounts, so this view is built only from news, central-bank tone and macro mood (limited, treat it as context).")
    # ---- 0) dated events (new plant, policy change...) that you can edit
    ol = v.get("outlook")
    if v.get("events") is not None and not v.get("alt") and ol and (ol.get("path") is not None or v.get("metrics")):
        with st.expander("🏗 Company events and policy timeline: new plant, contracts, duty changes (edit or add your own)", expanded=bool(v["events"])):
            st.caption("Events below were found in recent company and sector headlines; the impact is a rough guess. Edit the year or the EPS impact %, untick to ignore, "
                       "or add rows. Examples: new plant starting in 2028 = +20; a duty that ends in 2029 = +10; a new tax from 2027 = -8. The projections update immediately.")
            base = pd.DataFrame(v["events"]) if v["events"] else pd.DataFrame({"Include": [True], "Event": [""], "Year": [pd.Timestamp.now().year + 2], "Impact": [0.0], "Source": ["you"]})
            ed = st.data_editor(base, num_rows="dynamic", hide_index=True, key=f"ev_{key}_{v.get('sym')}",
                                column_config={"Include": st.column_config.CheckboxColumn("Use", default=True),
                                               "Year": st.column_config.NumberColumn("Year", format="%d", min_value=2026, max_value=2040),
                                               "Impact": st.column_config.NumberColumn("EPS impact %", help="Estimated change in yearly earnings once the event is in effect"),
                                               "Source": st.column_config.TextColumn("Source")})
        ol = ps.fundamental_outlook(v, v.get("_daily"), ed.to_dict("records"))
    # ---- 1) what could the price do?
    if ol:
        st.markdown("#### 🎯 Expected price from fundamentals")
        cols = st.columns(len(ol["rows"]))
        for col, r in zip(cols, ol["rows"]):
            cls = "g" if r["ret"] >= 0 else "r"
            col.markdown(tile(r["label"], f"{r['price']:,.2f}", f"{r['ret']:+.1f}% · chance of gain {r['chance']:.0f}%", cls), unsafe_allow_html=True)
        if len(ol["rows"]) > 1:
            fig = fan_chart(ol)
            st.pyplot(fig)
            plt.close(fig)
        st.dataframe(pd.DataFrame([{"Horizon": r["label"], "Most likely price": round(r["price"], 2), "Change": f"{r['ret']:+.1f}%", "Chance price is higher": f"{r['chance']:.0f}%",
                                    "Bear case (10%)": round(r["bear"], 2), "Bull case (90%)": round(r["bull"], 2), "Confidence": r["conf"]} for r in ol["rows"]]), hide_index=True)
        st.caption(f"Built from: {ol['basis']}; spread from this stock's own volatility ({ol['sigma'] * 100:.0f}% a year). Values are nominal and deliberately cautious "
                   "(forecasts are noisy, so the estimate is shrunk toward zero). These are scenarios, not promises.")
        if ol.get("path"):
            with st.expander("📅 Year-by-year projection (earnings x P/E)", expanded=True):
                pth = pd.DataFrame(ol["path"])
                st.dataframe(pd.DataFrame({"Year": pth["year"], "EPS": pth["eps"].round(2), "P/E assumed": pth["pe"].round(1), "Implied price": pth["price"].round(2),
                                           "Events in effect": pth["events"]}), hide_index=True)
                fig = mini_bar("Projected EPS by year", pth["year"].tolist(), pth["eps"].tolist(), ["#6366f1" if not e else "#22c55e" for e in pth["events"]], fmt="{:.1f}")
                st.pyplot(fig); plt.close(fig)
                parts = ", ".join(f"{lab} {g:+.0f}%" for g, w, lab in (ol.get("g_parts") or []))
                st.caption(f"Starting growth {ol['g0']:+.1f}% a year ({parts}) fading toward the market-wide growth of {ol['ginf']:.0f}%. Green bars = years where a listed event is in effect.")
    # ---- 2) scores + stance
    cols = st.columns(3)
    for col, (lab, k) in zip(cols, (("Next ~3 months", "3"), ("6 to 12 months", "12"), ("2 to 5 years", "L"))):
        sc, stn = v.get("s" + k), v.get("st" + k, "No data")
        col.markdown(f'<div class="card"><div class="fh">{lab}</div><div class="fs">{"-" if sc is None else f"{sc:.0f}"}<span class="fh">/100</span></div>'
                     f'{badge(stn, STANCE_CLS.get(stn, "na"))}</div>', unsafe_allow_html=True)
    if v["st3"] in ("Weak", "Avoid"):
        st.error(f"🚫 Avoid for the next ~3 months: {v.get('sector') or ''} looks unfavourable right now (see the reasons below).")
    elif v["st3"] == "Positive":
        st.success("✅ Fundamentals and news support this for the next ~3 months.")
    # ---- 3) five-year mini charts
    hs, m = v.get("hist"), v.get("metrics") or {}
    st.markdown("#### 📊 Five-year picture")
    c = st.columns(4)
    tb = hs["table"] if hs else None
    with c[0]:
        k_ = "eps" if tb is not None and "eps" in tb and tb["eps"].notna().any() else "profit" if tb is not None and "profit" in tb else None
        if k_:
            s_ = tb[k_].dropna().tail(6)
            fig = mini_bar("EPS by year" if k_ == "eps" else "Net profit by year", s_.index.astype(int), s_.values, ["#22c55e" if x >= 0 else "#ef4444" for x in s_.values],
                           fmt="{:.1f}" if k_ == "eps" else "{:.2e}")
            st.pyplot(fig); plt.close(fig)
        else:
            st.caption("Yearly profit history is not available from the data sources for this stock.")
    with c[1]:
        if tb is not None and "pe_approx" in tb and tb["pe_approx"].notna().any():
            s_ = tb["pe_approx"].dropna().tail(6)
            fig = mini_bar("P/E at year end (approx)", s_.index.astype(int), s_.values, ref=v.get("pe_med"), ref_label="sector median", fmt="{:.1f}")
        elif m.get("pe") is not None and not pd.isna(m.get("pe")):
            fig = mini_bar("P/E now vs sector", ["This stock", "Sector median"], [m["pe"], v.get("pe_med") or 0], ["#6366f1", "#64748b"], fmt="{:.1f}")
        else:
            fig = None
            st.caption("P/E is not available.")
        if fig:
            st.pyplot(fig); plt.close(fig)
    with c[2]:
        yr = v.get("yr_ret")
        if yr:
            fig = mini_bar("Price return by year %", list(yr), list(yr.values()), ["#22c55e" if x >= 0 else "#ef4444" for x in yr.values()])
            st.pyplot(fig); plt.close(fig)
        else:
            st.caption("Price history not available.")
    with c[3]:
        comp = [("Value", v.get("V")), ("Growth", v.get("G")), ("Quality", v.get("Q")), ("News", v.get("C"))]
        comp = [(a_, b_) for a_, b_ in comp if b_ is not None]
        if comp:
            fig = mini_bar("Score breakdown (0-100)", [a_ for a_, _ in comp], [b_ for _, b_ in comp],
                           ["#22c55e" if b_ >= 60 else "#eab308" if b_ >= 45 else "#ef4444" for _, b_ in comp], ref=50, ref_label="neutral")
            st.pyplot(fig); plt.close(fig)
    if v.get("monthly") is not None and len(v["monthly"]) > 6:
        st.line_chart(pd.Series(v["monthly"], name="Monthly close (5 years)"), height=150)
    if hs:
        with st.expander(f"Yearly numbers ({v.get('hist_src')})"):
            t_ = hs["table"].copy()
            t_.index = t_.index.astype(int)
            st.dataframe(t_.round(2))
            if hs.get("cagr") is not None:
                st.caption(f"Earnings growth per year over the period: {hs['cagr']:+.1f}%")
    elif v.get("hist_src"):
        st.caption(f"Multi-year profit history: {v['hist_src']}")
    # ---- 4) reasons
    for title, reasons in v.get("why_h", {}).items():
        if reasons:
            with st.expander(f"Why: {title}", expanded=(title == "3 months")):
                for tone, text in reasons:
                    st.write(f"{ps._icon(tone)} {md(text)}")
    if m:
        fm = lambda x, f: "-" if x is None or pd.isna(x) else f.format(x)
        rows = [("Price", fm(m.get("close"), "{:,.2f}")), ("Market cap (PKR bn)", fm(None if m.get("mcap") is None else m["mcap"] / 1e9, "{:,.1f}")),
                ("P/E", fm(m.get("pe"), "{:.1f}")), ("EPS", fm(m.get("eps"), "{:.2f}")), ("EPS growth yoy", fm(m.get("eps_g"), "{:+.0f}%")),
                ("Sales growth yoy", fm(m.get("rev_g"), "{:+.0f}%")), ("Dividend yield", fm(m.get("div"), "{:.1f}%")), ("Price/Book", fm(m.get("pb"), "{:.2f}")),
                ("Debt/Equity", fm(m.get("de"), "{:.2f}")), ("Return on equity", fm(m.get("roe"), "{:.1f}%")), ("Net margin", fm(m.get("nm"), "{:.1f}%"))]
        with st.expander(f"Key numbers: {v.get('name', '')} · {v.get('sector', '')}"):
            st.dataframe(pd.DataFrame(rows, columns=["Metric", "Value"]), hide_index=True)
    if v.get("policy"):
        st.markdown("#### Policy / regulation headlines")
        headlines(v["policy"], 6)
    if v.get("gaps"):
        st.caption("Missing data (scores use what is available): " + ", ".join(v["gaps"]))
    st.caption("Fundamental scores compare the stock with its sector peers and its own history. Scenarios describe business conditions and news, not a price promise. "
               "Not financial advice.")



def render_home():
    sel = st.session_state["_market"]
    st.markdown('<div class="hero0"><h1>Find the best trade.<br>Know why.</h1>'
                '<p>One app for the Pakistan Stock Exchange, crypto and forex. It tests seven holding times for every symbol, checks the signal against a calibrated '
                'forecast, adds fundamentals, dated company events, news and policy risk, and ranks everything best first.</p>'
                '<span class="pill">⏱ 30 min to 10 days, chosen for you</span><span class="pill">🧪 forecast proof test</span>'
                '<span class="pill">🏛 fundamentals with scenarios</span><span class="pill">📰 news and policy risk</span></div>', unsafe_allow_html=True)
    st.markdown('<div class="sec">1 · Pick a market</div>', unsafe_allow_html=True)
    cols = st.columns(3)
    for col, (lab, m) in zip(cols, MK.items()):
        em, nm, ds = MK_INFO[m]
        on, txt, sub = market_status(m)
        col.markdown(f'<div class="mcard {"sel" if lab == sel else ""}"><div class="em">{em}</div><div class="nm">{nm}</div>'
                     f'<div class="ds">{ds}</div><span class="dot {"on" if on else "off"}"></span><b>{txt}</b> <span class="fh">· {sub}</span></div>', unsafe_allow_html=True)
        col.button(("✔ Selected" if lab == sel else f"Use {nm}"), key=f"mk_{m}", on_click=go, kwargs=dict(market_label=lab), use_container_width=True)
    m = MK[st.session_state["_market"]]
    st.markdown('<div class="sec">2 · What do you want to do?</div>', unsafe_allow_html=True)
    f = st.columns(3)
    feats = [("🔍 Analyse one symbol", "Full report: trade plan, best horizon, predicted candles, fundamentals, news.", PAGES[1]),
             ("🏆 Best opportunities", "Scan the market and get a ranked list, each with its own holding time.", PAGES[2]),
             ("🏛 Fundamentals and sectors", "Scenario prices, 5-year charts, policy news, which sectors to avoid.", PAGES[3])]
    for col, (nm, ds, pg) in zip(f, feats):
        col.markdown(f'<div class="fcard"><div class="nm">{nm}</div><div class="ds">{ds}</div></div>', unsafe_allow_html=True)
        col.button("Open", key=f"pg_{pg}", on_click=go, kwargs=dict(page=pg), use_container_width=True, type="primary")
    st.markdown(f'<div class="sec">3 · Quick start: {MK_INFO[m][1]}</div>', unsafe_allow_html=True)
    q = st.columns(6)
    for col, s_ in zip(q, SYMS[m]):
        col.button(s_, key=f"q_{m}_{s_}", on_click=go, kwargs=dict(page=PAGES[1], symbol=s_, run=True), use_container_width=True)
    st.markdown('<div class="sec">How it decides</div>', unsafe_allow_html=True)
    h = st.columns(4)
    for col, (t, d_) in zip(h, [("📐 Technical", "Candlesticks, chart patterns, indicators and support / resistance on every timeframe."),
                                ("🔮 Forecast", "Volatility-based simulation, checked on the symbol's own past before you rely on it."),
                                ("🏛 Fundamentals", "Earnings trend, valuation vs sector, dated events like new plants or policy changes."),
                                ("📰 News and risk", "Company, sector, economy and world headlines; event risk flagged.")]):
        col.markdown(f'<div class="card"><b>{t}</b><br><span class="fh">{d_}</span></div>', unsafe_allow_html=True)
    st.caption("Educational tool, not financial advice. Markets can move against any analysis. Always use a stop loss.")


# ------------------------------------------------------------------ single symbol
def render_single(out):
    res, o, sym = out["results"], out["opp"], out["sym"]
    d1 = next((r for r in res if r["tf"] == "1D"), None)
    chg = ""
    if d1 is not None and len(d1["d"]) > 1:
        c = d1["d"].close
        chg = f"{100 * (c.iloc[-1] / c.iloc[-2] - 1):+.2f}% today"
    nm = (out.get("fund") or {}).get("name", "") if out["market"] == "PSX" else ""
    st.caption(f"data to {res[0]['d'].index[-1]:%d %b %H:%M}   |   mode: {out['mode']}")
    if out["tick_info"]:
        st.caption(out["tick_info"])
    if out.get("fallback"):
        st.warning("Live intraday candles are not available right now (market closed or feed empty). The plan uses the daily chart as a next-session plan. "
                   "Confirm after the market opens.")
    lq = o.get("live")
    if out["market"] == "PSX":
        if lq and lq.get("close"):
            st.caption(f"Live price check (TradingView, {pd.Timestamp.now(tz=ps.TZ):%H:%M}): {lq['close']:,.2f}  |  today's range {lq['low']:,.2f} to {lq['high']:,.2f}.")
        elif out.get("errs"):
            st.caption("Live price check unavailable: " + " | ".join(out["errs"])[:200])
    t1, tp, tf_, t2, t3, t4 = st.tabs(["🎯 Trade idea", "🔮 Prediction", "🏛 Fundamentals", "📊 Timeframes", "🕯 Charts and patterns", "📰 News and events"])
    with t1:
        render_idea(o, "single", True, nm, chg)
        if o["daily"]:
            st.caption(f"Daily trend: {o['daily']}")
    with tp:
        alts = o.get("alts") or [dict(label=o["hlabel"], hold=o["hold_min"])]
        labs = [a["label"] for a in alts]
        hz = st.selectbox("Prediction horizon (default = best holding time)", labs, index=labs.index(o["hlabel"]) if o["hlabel"] in labs else 0, key="hz_single")
        hold = next(a["hold"] for a in alts if a["label"] == hz)
        dflt = o["tf"] if o["tf"] in [r["tf"] for r in res] and hold <= 360 else None
        pl = dict(entry=o["plan"]["entry"], sl=o["plan"]["sl"], t1=o["plan"]["t1"], t2=o["plan"]["t2"], side=o["side"], tm=o["plan"]["tm"]) if o.get("plan") and o["side"] else None
        show_prediction(sym, res, "single", hold=hold, default_tf=dflt, plan=pl)
    with tf_:
        if out.get("fund_err"):
            st.warning("Fundamental data could not be loaded: " + out["fund_err"])
        render_fund(out.get("fund"), "single")
    with t2:
        rows = []
        for r in res:
            p, bt = r["plan"], r["bt"]
            rows.append({"TF": r["tf"], "Type": r["kind"], "Direction": ps.dir_name(out["market"], r["side"]), "Score": round(r["score"]),
                         "Entry": ps.fp(p and p["entry"], r["dec"]), "SL": ps.fp(p and p["sl"], r["dec"]), "T1": ps.fp(p and p["t1"], r["dec"]),
                         "T2": ps.fp(p and p["t2"], r["dec"]), "Past T1 hit": f"{bt['win']:.0f}% (n={bt['n']})" if bt and bt["n"] else "-", "Candles": r["nbars"]})
        st.markdown("#### Each timeframe on its own")
        st.dataframe(style_signal(pd.DataFrame(rows)), hide_index=True)
        frows = [{"Horizon": r["fc"]["label"], "TF": r["tf"], "Bias": r["fc"]["bias"], "Chance up": f"{r['fc']['pu']:.0f}%",
                  "Likely range (50%)": f"{ps.fp(r['fc']['lo'], r['dec'])} to {ps.fp(r['fc']['hi'], r['dec'])}", "Median move": f"{r['fc']['med']:+.2f}%",
                  "Basis": r["fc"]["basis"]} for r in res if r["fc"]]
        st.markdown("#### Quick historical outlook")
        st.dataframe(pd.DataFrame(frows), hide_index=True)
        if out["psess"]:
            y = out["psess"][0]
            pos = "above yesterday's high" if o["px"] > y["high"] else "below yesterday's low" if o["px"] < y["low"] else "inside yesterday's range"
            st.markdown("**Previous sessions:** " + "  |  ".join(f"{p['date']:%d %b}: H {p['high']:,.2f} L {p['low']:,.2f} C {p['close']:,.2f}" for p in out["psess"]) + f"  → price is **{pos}**")
    with t3:
        tabs = st.tabs([r["tf"] for r in res])
        for tab, r in zip(tabs, res):
            with tab:
                show_fig(sym, r)
                x = r["d"].iloc[-1]
                st.caption(f"RSI {x.rsi:.0f}  |  ADX {x.adx:.0f}  |  ATR {ps.fp(x.atr, r['dec'])}  |  Support {ps.fp(r['sr']['sup'], r['dec'])}  |  Resistance {ps.fp(r['sr']['res'], r['dec'])}")
                st.write("**Candlestick patterns:** " + (", ".join(r["candles"]) or "none"))
                st.write("**Chart patterns:** " + ("; ".join(f"{n} ({b}) {note}" for n, b, note in r["chart"]) or "none"))
    with t4:
        render_news(out["nw"])


# ------------------------------------------------------------------ ranked scan
def render_scan(R):
    if R["n"] == 0:
        st.error(f"No symbol had usable data. Likely the market is closed or the data feed returned nothing. Skipped: {R['skipped']}")
        return
    sk = ", ".join(f"{k} {v}" for k, v in R["skipped"].items() if v)
    rk = R["ranked"]
    k = st.columns(4)
    k[0].markdown(tile("Scanned / analysed", f"{len(R['uni'])} / {R['n']}", (f"skipped: {sk}" if sk else "all downloaded")), unsafe_allow_html=True)
    k[1].markdown(tile("Opportunities found", str(len(rk)), f"{sum(1 for o in rk if o['grade'] == 'A')} grade A"), unsafe_allow_html=True)
    k[2].markdown(tile("Best pick", rk[0]["sym"] if rk else "-", f"{rk[0]['hlabel']} horizon" if rk else "none right now", "g" if rk else ""), unsafe_allow_html=True)
    k[3].markdown(tile("Data to", f"{R['last_ts']:%d %b %H:%M}", f"{R['secs']:.0f}s scan"), unsafe_allow_html=True)
    if R.get("fallback_n"):
        st.warning(f"5-minute candles could not be downloaded for {R['fallback_n']} symbols" + (f" ({R['feed_err']})" if R.get("feed_err") else "") +
                   ". For those, the plan is built from the daily chart as a NEXT-SESSION plan. Confirm the entry after the market opens.")
    t1, t2, t3 = st.tabs(["🏆 Ranked opportunities", "👀 Watchlist", "📰 Market and world news"])
    with t1:
        if not rk:
            st.info("No symbol passed all filters right now. That is normal: most of the time there is no clean setup. Check the Watchlist tab.")
        else:
            render_hero(rk[0])
            rows = [{"#": i, "Grade": o["grade"], "Symbol": o["sym"], "Direction": ps.dir_name(o["market"], o["side"]), "Rank": round(o["rank"]),
                     "Win chance %": round(o["bt"]["pw"] * 100), "Best horizon": o["hlabel"], "Entry": ps.fp(o["plan"]["entry"], o["dec"]),
                     "SL": ps.fp(o["plan"]["sl"], o["dec"]), "T1": ps.fp(o["plan"]["t1"], o["dec"]), "T2": ps.fp(o["plan"]["t2"], o["dec"]),
                     "T1 in": ps.fmt_dur(o["t1_min"], o["market"]).replace("~", ""),
                     "Why": ", ".join([n for n, p_, _ in o["setups"] if p_ * o["side"] > 0] + [n for n, b, _ in o["pri"]["chart"]
                                                                                           if b == ("bull" if o["side"] > 0 else "bear")])[:44] or "trend + momentum",
                     "News": o.get("news_label", "-"), "Fundamental 6-12m": (o.get("fund") or {}).get("st12", "-")} for i, o in enumerate(rk, 1)]
            st.dataframe(style_signal(pd.DataFrame(rows)), hide_index=True,
                         column_config={"Rank": st.column_config.ProgressColumn("Rank", min_value=0, max_value=100, format="%d"),
                                        "Win chance %": st.column_config.ProgressColumn("Win chance %", min_value=0, max_value=100, format="%d")})
            if R["market"] == "PSX":
                st.caption("PSX list shows BUY ideas only. Each stock is shown with its own best holding time.")
            for i, o in enumerate(rk, 1):
                with st.expander(f"#{i}  {o['grade']}  {o['sym']}  {ps.dir_name(o['market'], o['side'])}  {ps.fp(o['px'], o['dec'])}  ·  {o['hlabel']}  ·  rank {o['rank']:.0f}", expanded=(i == 1)):
                    render_idea(o, f"rk{i}", chart=(i <= 3))
                    if i <= 3:
                        st.markdown("**🔮 Predicted candles for its best holding time**")
                        pl = dict(entry=o["plan"]["entry"], sl=o["plan"]["sl"], t1=o["plan"]["t1"], t2=o["plan"]["t2"], side=o["side"], tm=o["plan"]["tm"])
                        show_prediction(o["sym"], o["results"], f"rk{i}", hold=o["hold_min"], default_tf=o["tf"] if o["tf"] != "1D" and o["hold_min"] <= 360 else None, plan=pl)
                    elif st.checkbox("Show chart", key=f"chart{i}"):
                        show_fig(o["sym"], o["chart_r"])
            csv = pd.DataFrame([dict(rank=i, symbol=o["sym"], direction=ps.dir_name(o["market"], o["side"]), grade=o["grade"], score=round(o["rank"]), price=o["px"],
                                     entry=o["plan"]["entry"], sl=o["plan"]["sl"], t1=o["plan"]["t1"], t2=o["plan"]["t2"], win_chance_pct=round(o["bt"]["pw"] * 100),
                                     best_horizon=o["hlabel"]) for i, o in enumerate(rk, 1)])
            st.download_button("Download ranking (CSV)", csv.to_csv(index=False), "ranked_opportunities.csv", "text/csv")
        if R["avoid"]:
            st.markdown("**🔴 Weak, avoid or exit:** " + ", ".join(f"{o['sym']} ({o['final']:+.0f})" for o in R["avoid"]))
    with t2:
        if R["watch"]:
            st.markdown("Close to a setup but something is missing. Wait for confirmation.")
            st.dataframe(pd.DataFrame([{"Symbol": o["sym"], "Lean": ps.dir_name(o["market"], 1 if o["final"] > 0 else -1), "Score": round(o["final"]),
                                        "Price": ps.fp(o["px"], o["dec"]), "Missing": "; ".join(o["why_not"] or [lab for lab, ok in o["checks"] if not ok][:3])[:90]}
                                       for o in R["watch"]]), hide_index=True)
        else:
            st.info("Nothing on the watchlist right now.")
    with t3:
        render_news(R["ctx"], assets=False)


# ------------------------------------------------------------------ fundamentals + sectors page
def render_sectors(S):
    if not S:
        st.info("No sector data.")
        return
    avoid = [x["sector"] for x in S if x["stance"] in ("Weak", "Avoid")]
    favour = [x["sector"] for x in S if x["stance"] == "Positive"]
    if favour:
        st.success("✅ Favoured for the next 1-3 months: " + ", ".join(favour))
    if avoid:
        st.error("🚫 Avoid / be careful for the next 1-3 months: " + ", ".join(avoid))
    st.dataframe(pd.DataFrame([{"Sector": x["sector"], "Stocks": x["n"], "Outlook": x["stance"], "Score": round(x["score"]) if x["score"] is not None else 0,
                                "News mood": round(x["mood"]), "Median P/E": None if pd.isna(x["pe"]) else round(x["pe"], 1),
                                "Median EPS growth %": None if pd.isna(x["eps_g"]) else round(x["eps_g"]), "Median div yield %": None if pd.isna(x["div"]) else round(x["div"], 1)}
                               for x in S]), hide_index=True,
                 column_config={"Score": st.column_config.ProgressColumn("Score", min_value=0, max_value=100, format="%d")})
    for x in S:
        with st.expander(f"{x['sector']}  ·  {x['stance']}  ·  {x['n']} stocks"):
            st.markdown(badge(x["stance"], STANCE_CLS.get(x["stance"], "na")), unsafe_allow_html=True)
            for r_ in x["reasons"]:
                st.write("• " + md(r_))
            if x["policy"]:
                st.markdown("**Policy / regulation headlines**")
                headlines(x["policy"], 4)
            elif x["items"]:
                headlines(x["items"], 4)


def page_fundamentals():
    if market == "PSX":
        st.markdown("### Sector outlook for the next 1-3 months")
        st.caption("Built from the last weeks of sector news (policy, duties, prices, regulation) plus the sector's earnings growth and valuation. "
                   "Use it to avoid sectors with bad news flow, for example a refinery policy change.")
        if st.button("Load sector outlook", type="primary", key="btn_sect"):
            with st.spinner("Reading sector news and company data (20 to 60 seconds)..."):
                try:
                    st.session_state["sect"] = dict(sig=SIG, S=ps.sector_outlook(demo=demo), top=ps.top_fundamental(ps.demo_fund_df() if demo else ps.fund_universe(), 15))
                except Exception as e:
                    st.session_state.pop("sect", None)
                    st.error(f"Sector data could not be loaded: {e}")
        sct = st.session_state.get("sect")
        if sct and sct["sig"] == SIG:
            render_sectors(sct["S"])
            st.markdown("### Best fundamental stocks (6 to 12 months)")
            st.caption("Ranked on valuation, growth and quality versus sector peers. News is not included here: open a stock below for the full view.")
            st.dataframe(pd.DataFrame([{"Symbol": r["sym"], "Company": r["name"], "Sector": r["sector"], "Score 6-12m": round(r["s12"]), "Score long term": None if r["sL"] is None else round(r["sL"]),
                                        "P/E": None if r["pe"] is None or pd.isna(r["pe"]) else round(r["pe"], 1), "ROE %": None if r["roe"] is None or pd.isna(r["roe"]) else round(r["roe"], 1),
                                        "EPS growth %": None if r["eps_g"] is None or pd.isna(r["eps_g"]) else round(r["eps_g"]),
                                        "Div yield %": None if r["div"] is None or pd.isna(r["div"]) else round(r["div"], 1)} for r in sct["top"]]), hide_index=True,
                         column_config={"Score 6-12m": st.column_config.ProgressColumn("Score 6-12m", min_value=0, max_value=100, format="%d")})
    st.markdown("### Fundamental analysis of one symbol")
    ex = {"PSX": "OGDC, PPL, HUBC", "Crypto": "BTC, ETH, SOL", "Forex": "EURUSD, USDJPY, XAUUSD"}[market]
    fs = st.text_input(f"Symbol (e.g. {ex})", value={"PSX": "OGDC", "Crypto": "BTC", "Forex": "EURUSD"}[market], key=f"fsym_{market}").strip().upper()
    if st.button("Analyse fundamentals", type="primary", key="btn_fund"):
        with st.spinner("Loading valuation, profit history and sector news..."):
            try:
                v = ps.fund_snapshot(market, fs if market == "PSX" else (ps.show_sym(market, ps.yf_symbol(market, fs))), None, demo)
                st.session_state["fsingle"] = dict(sig=SIG, v=v, sym=fs)
            except Exception as e:
                st.session_state.pop("fsingle", None)
                st.error(f"Fundamental data could not be loaded: {e}")
    fo = st.session_state.get("fsingle")
    if fo and fo["sig"] == SIG:
        st.markdown(f"## {fo['sym']}")
        render_fund(fo["v"], "page")



# ------------------------------------------------------------------ pages
if page.startswith("🏠"):
    render_home()
elif page.startswith("🔍"):
    ex = {"PSX": "OGDC, PPL, HUBC", "Crypto": "BTC, ETH, SOL", "Forex": "EURUSD, GBPUSD, USDJPY, XAUUSD (gold)"}[market]
    sym = st.text_input(f"Symbol (e.g. {ex})", value={"PSX": "OGDC", "Crypto": "BTC", "Forex": "EURUSD"}[market], key=f"sym_{market}").strip().upper()
    name = st.text_input("Company name for better news matching (optional)", value="").strip() if market == "PSX" else ""
    if st.button("Analyse", type="primary") or st.session_state.pop("autorun", False):
        with st.spinner("Downloading data, testing every holding time, reading fundamentals and news..."):
            try:
                o = ps.analyse_symbol(market, sym, mode, name or None, use_news, demo)
                o["sig"] = SIG
                try:
                    o["fund"] = ps.fund_snapshot(market, o["sym"] if market == "PSX" else o["sym"], name or None, demo, daily=next((r["d"] for r in o["results"] if r["tf"] == "1D"), None))
                    o["opp"]["fund"] = o["fund"]
                except Exception as e:
                    o["fund"], o["fund_err"] = None, str(e)[:160]
                st.session_state["single"] = o
            except SystemExit as e:
                st.session_state.pop("single", None)
                st.error(f"Could not load data for {sym}. {e}")
            except Exception as e:
                st.session_state.pop("single", None)
                st.error(f"Could not analyse {sym}: {e}")
    out = st.session_state.get("single")
    if out:
        if out["sig"] == SIG:
            render_single(out)
        else:
            st.info("You changed market, style or demo mode. Press **Analyse** again.")
elif page.startswith("🏆"):
    st.write(f"Scans {ps.MARKETS[market]} symbols, finds each symbol's **own best holding time** (30 minutes to 10 days), and ranks the best first.")
    top = st.slider("How many top opportunities to show", 3, 20, 10)
    custom = st.text_input("Only these symbols (optional, space separated)", value="").upper().split()
    all_psx, limit = False, 0
    if market == "PSX":
        all_psx = st.checkbox("Scan ALL PSX symbols, most traded first (slow, several minutes)", value=False)
        if all_psx:
            limit = int(st.number_input("Scan only the first N symbols (0 = all)", min_value=0, value=150, step=50))
    if st.button("Find best opportunities", type="primary"):
        bar = st.progress(0.0, text="Starting...")

        def cb(done, total, label="Working"):
            bar.progress(min(done / max(total, 1), 1.0), text=f"{label} {done}/{total}")

        try:
            R = ps.scan_best(market, mode, top, demo, custom, all_psx, limit, use_news, cb)
            R["sig"] = SIG
            st.session_state["scan"] = R
        except SystemExit as e:
            st.error(f"Scan failed. {e}")
        except Exception as e:
            st.error(f"Scan failed: {e}")
        bar.empty()
    R = st.session_state.get("scan")
    if R:
        if R["sig"] == SIG:
            render_scan(R)
        else:
            st.info("You changed market, style or demo mode. Press **Find best opportunities** again.")
else:
    page_fundamentals()
