#!/usr/bin/env python3
"""
Smart Scanner v3: Pakistan Stock Exchange + Crypto + Forex
Type a stock name -> data download -> multi-timeframe technical scan (5m/15m/30m intraday, 1h/1D swing)
-> news check (positive/negative) -> signals, trade plan, short-term forecast, annotated chart.

Terminal / Colab:
    python psx_scanner.py OGDC
    python psx_scanner.py OGDC PPL --capital 500000 --risk-pct 1
    python psx_scanner.py PPL --name "Pakistan Petroleum"      # better news matching
    python psx_scanner.py OGDC --no-news                        # skip news
    python psx_scanner.py OGDC --demo                           # synthetic data, to test
Notebook cell:  scan("OGDC", capital=500000, risk_pct=1)
Educational use only. Not financial advice.
"""
import argparse, os, re, subprocess, sys, time, warnings
from concurrent.futures import ThreadPoolExecutor
import datetime as dt
import urllib.parse, urllib.request
import xml.etree.ElementTree as ET
from email.utils import parsedate_to_datetime
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
try:
    from rich import box
    from rich.console import Console
    from rich.markup import escape as esc
    from rich.panel import Panel
    from rich.table import Table
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "rich"])
    from rich import box
    from rich.console import Console
    from rich.markup import escape as esc
    from rich.panel import Panel
    from rich.table import Table

con = Console(force_terminal=True, force_jupyter=False, width=112)
THR = 35            # |score| needed for a BUY / SELL signal
MIN_BARS = {"5m": 10, "15m": 6, "30m": 5, "1h": 4, "1D": 45}   # candles needed per timeframe (intraday: 10 candles is enough)
# name: (kind, backtest horizon in bars, minutes per bar or None)
TFS = {"5m": ("Intraday", 24, 5), "15m": ("Intraday", 16, 15), "30m": ("Intraday", 12, 30),
       "1h": ("Swing", 12, 60), "1D": ("Swing", 10, None)}
# forecast horizon in bars, label
FC = {"5m": (12, "next ~1 hour"), "15m": (8, "next ~2 hours"), "30m": (6, "next ~3 hours"),
      "1h": (6, "next ~1 day (6 hours)"), "1D": (5, "next ~1 week (5 days)")}
INTRADAY_ERR = None
NAMES = {"OGDC": "Oil and Gas Development", "PPL": "Pakistan Petroleum", "HUBC": "Hub Power",
         "ENGRO": "Engro Corporation", "LUCK": "Lucky Cement", "MEBL": "Meezan Bank", "HBL": "Habib Bank",
         "UBL": "United Bank", "MCB": "MCB Bank", "FFC": "Fauji Fertilizer", "PSO": "Pakistan State Oil",
         "SYS": "Systems Limited", "EFERT": "Engro Fertilizers", "POL": "Pakistan Oilfields",
         "MARI": "Mari Petroleum", "TRG": "TRG Pakistan", "NBP": "National Bank of Pakistan",
         "BAFL": "Bank Alfalah", "FCCL": "Fauji Cement", "DGKC": "DG Khan Cement", "MLCF": "Maple Leaf Cement",
         "KEL": "K-Electric", "ATRL": "Attock Refinery", "NRL": "National Refinery", "CNERGY": "Cnergyico",
         "PAEL": "Pak Elektron", "BAHL": "Bank AL Habib", "AIRLINK": "Air Link Communication",
         "SNGP": "Sui Northern Gas", "SSGC": "Sui Southern Gas", "KAPCO": "Kot Addu Power"}



def decimals(px):
    """Decimals to show for a price: 2 for big prices, more for forex / tiny coins."""
    px = abs(float(px)) if px is not None and not pd.isna(px) else 1.0
    return 2 if px >= 20 else 3 if px >= 5 else 5 if px >= 0.1 else 6 if px >= 0.01 else 8


def fp(x, dec=None):
    if x is None or pd.isna(x):
        return "-"
    return f"{x:,.{decimals(x) if dec is None else dec}f}"


# ------------------------------------------------------------------ data
def _norm(df):
    df = df.copy()
    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]
    if not isinstance(df.index, pd.DatetimeIndex):
        col = next((c for c in ("timestamp", "datetime", "time", "date") if c in df.columns), None)
        if col is None:
            try:
                df.index = pd.DatetimeIndex(pd.to_datetime(df.index))
                col = "__index__"
            except Exception:
                raise ValueError(f"No time column found. Columns: {list(df.columns)}")
    if not isinstance(df.index, pd.DatetimeIndex):
        s = df[col]
        if pd.api.types.is_numeric_dtype(s):
            m = s.dropna().abs().max()
            unit = "ns" if m > 1e17 else "us" if m > 1e14 else "ms" if m > 1e11 else "s"
            s = pd.to_datetime(s, unit=unit, utc=True).dt.tz_convert("Asia/Karachi")
        else:
            s = pd.to_datetime(s)
        df = df.drop(columns=[col])
        df.index = pd.DatetimeIndex(s)
    df = df.sort_index()
    return df[~df.index.duplicated(keep="last")]


def _ohlcv(df, allow_synth=False):
    if allow_synth and {"open", "close"} <= set(df.columns):
        df = df.copy()
        if "high" not in df.columns:
            df["high"] = df[["open", "close"]].max(axis=1)
        if "low" not in df.columns:
            df["low"] = df[["open", "close"]].min(axis=1)
    for c in ("open", "high", "low", "close"):
        if c not in df.columns:
            raise ValueError(f"Missing column '{c}'. Columns: {list(df.columns)}")
    if "volume" not in df.columns:
        df["volume"] = 0.0
    return df[["open", "high", "low", "close", "volume"]].astype(float).dropna(subset=["close"])


def candles_from(raw, rule):
    """Turn ticks (price, volume) or finer candles into OHLCV candles for `rule`."""
    if all(c in raw.columns for c in ("open", "high", "low", "close")):
        g = _ohlcv(raw).resample(rule)
        out = g.agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
    else:
        pc = next((c for c in ("price", "close", "last", "rate") if c in raw.columns), None)
        if pc is None:
            raise ValueError(f"No price column in intraday data. Columns: {list(raw.columns)}")
        vc = next((c for c in ("volume", "vol", "qty", "quantity") if c in raw.columns), None)
        p = raw[pc].astype(float)
        out = p.resample(rule).ohlc()
        out["volume"] = raw[vc].astype(float).resample(rule).sum() if vc else 0.0
    return out.dropna(subset=["close"])



DATA_ERR = []          # reasons the data sources failed (shown to the user)


def _err(msg):
    if msg not in DATA_ERR:
        DATA_ERR.append(msg)
    del DATA_ERR[8:]


def psx_portal(kind, sym):
    """Official PSX data portal (same source many PSX tools use). kind: 'eod' (daily) or 'int' (intraday ticks)."""
    import json
    url = f"https://dps.psx.com.pk/timeseries/{kind}/{sym}"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0", "Referer": "https://dps.psx.com.pk/", "Accept": "application/json"})
    js = json.loads(urllib.request.urlopen(req, timeout=15).read().decode("utf-8", "ignore"))
    rows = js.get("data") if isinstance(js, dict) else js
    if not rows:
        raise ValueError("portal returned no rows")
    if kind == "eod":                                  # [timestamp, close, volume, open]
        cols = ["timestamp", "close", "volume", "open"][:len(rows[0])]
    else:                                              # [timestamp, price, volume]
        cols = ["timestamp", "price", "volume"][:len(rows[0])]
    df = _norm(pd.DataFrame(rows, columns=cols))
    if kind == "eod":
        idx = pd.DatetimeIndex(df.index)
        df.index = (idx.tz_localize(None) if idx.tz is not None else idx).normalize()
        df = df[~df.index.duplicated(keep="last")]
    return df



QUOTES = {}            # PSX symbol -> latest quote (TradingView scanner), refreshed every 2 minutes


def tv_quotes(syms):
    """Latest quote (open/high/low/close/volume) for PSX stocks from TradingView's public scanner, one request per 100 symbols."""
    import json
    need = [x for x in syms if x not in QUOTES or time.time() - QUOTES[x]["t"] > 120]
    for k in range(0, len(need), 100):
        chunk = need[k:k + 100]
        payload = json.dumps({"symbols": {"tickers": ["PSX:" + x for x in chunk]}, "columns": ["open", "high", "low", "close", "volume"]}).encode()
        got, last = {}, None
        for market in ("pakistan", "global"):
            try:
                req = urllib.request.Request(f"https://scanner.tradingview.com/{market}/scan", data=payload,
                                             headers={"User-Agent": "Mozilla/5.0", "Content-Type": "application/json"})
                js = json.loads(urllib.request.urlopen(req, timeout=15).read().decode("utf-8", "ignore"))
                for row in js.get("data", []):
                    o, h, l, c, v = row["d"]
                    if c:
                        got[row["s"].split(":")[-1]] = dict(open=o or c, high=max(h or c, c), low=min(l or c, c), close=c, volume=v or 0, t=time.time())
                if got:
                    break
            except Exception as e:
                last = str(e)[:80]
        if not got and last:
            _err(f"TradingView quotes: {last}")
        for x in chunk:
            QUOTES[x] = got.get(x, dict(t=time.time()))


def overlay_live(d, sym):
    """Patch today's live quote into the daily candles (sources often lag one day)."""
    q = QUOTES.get(sym)
    if d is None or not q or not q.get("close"):
        return d
    now = pd.Timestamp.now(tz=TZ).tz_localize(None)
    sess = now.normalize() - (pd.Timedelta(days=1) if now.hour * 60 + now.minute < 9 * 60 + 15 else pd.Timedelta(0))
    while sess.weekday() >= 5:
        sess -= pd.Timedelta(days=1)
    d = d.copy()
    row = dict(open=q["open"], high=q["high"], low=q["low"], close=q["close"], volume=q["volume"])
    if d.index[-1] < sess:
        same = abs(d.close.iloc[-1] - q["close"]) < 1e-9 and abs(d.high.iloc[-1] - q["high"]) < 1e-9
        if not same:
            d.loc[sess] = [row.get(c, 0) for c in d.columns]
    elif d.index[-1] == sess:
        for c, v in row.items():
            if c in d.columns:
                d.iloc[-1, d.columns.get_loc(c)] = v
    d.attrs["live"] = q
    return d.sort_index()


# ---------- TradingView chart socket (public, no login): real PSX candles with long history
def _tv_once(sym, interval="5", n=3000, timeout=25):
    """Candles from TradingView's public chart socket. interval: '5', '15', '60', '1D'. Returns OHLCV DataFrame (Karachi time)."""
    import json, random, string
    from websockets.sync.client import connect
    rid = lambda p: p + "".join(random.choices(string.ascii_lowercase, k=12))

    def fr(m, p):
        s = json.dumps({"m": m, "p": p}, separators=(",", ":"))
        return f"~m~{len(s)}~m~{s}"

    cs, rows, done = rid("cs_"), {}, False
    kw = dict(open_timeout=10, max_size=None)
    hdr = {"Origin": "https://www.tradingview.com", "User-Agent": "Mozilla/5.0"}
    try:
        ws_ctx = connect("wss://data.tradingview.com/socket.io/websocket", additional_headers=hdr, **kw)
    except TypeError:
        ws_ctx = connect("wss://data.tradingview.com/socket.io/websocket", extra_headers=hdr, **kw)
    with ws_ctx as ws:
        ws.send(fr("set_auth_token", ["unauthorized_user_token"]))
        ws.send(fr("chart_create_session", [cs, ""]))
        ws.send(fr("resolve_symbol", [cs, "sds_sym_1", '={"symbol":"PSX:%s","adjustment":"splits","session":"regular"}' % sym]))
        ws.send(fr("create_series", [cs, "sds_1", "s1", "sds_sym_1", interval, int(n), ""]))
        end = time.time() + timeout
        while not done and time.time() < end:
            try:
                msg = ws.recv(timeout=max(1.0, end - time.time()))
            except TimeoutError:
                break
            msg = msg.decode("utf-8", "ignore") if isinstance(msg, bytes) else msg
            for part in re.split(r"~m~\d+~m~", msg):
                if not part:
                    continue
                if part.startswith("~h~"):
                    ws.send(f"~m~{len(part)}~m~{part}")
                    continue
                if not part.startswith("{"):
                    continue
                try:
                    js = json.loads(part)
                except Exception:
                    continue
                m = js.get("m")
                if m == "timescale_update":
                    for it in js["p"][1].get("sds_1", {}).get("s", []):
                        rows[it["v"][0]] = it["v"][:6]
                elif m in ("symbol_error", "critical_error"):
                    raise ValueError(f"TradingView {m}: {str(js.get('p'))[:80]}")
                elif m == "series_completed":
                    done = True
    if not rows:
        raise ValueError("TradingView returned no candles")
    arr = np.array([rows[k] for k in sorted(rows)], dtype=float)
    if arr.shape[1] < 6:
        arr = np.c_[arr, np.zeros(len(arr))]
    idx = pd.to_datetime(arr[:, 0], unit="s", utc=True).tz_convert(TZ).tz_localize(None)
    df = pd.DataFrame(dict(open=arr[:, 1], high=arr[:, 2], low=arr[:, 3], close=arr[:, 4], volume=arr[:, 5]), index=idx)
    if interval.upper().endswith("D"):
        df.index = df.index.normalize()
    return _ohlcv(df[~df.index.duplicated(keep="last")])


def tv_candles(sym, interval="5", n=3000, timeout=25):
    """_tv_once with automatic retries when TradingView answers 429 (too many connections) or drops the socket."""
    import random
    err = None
    for k in range(4):
        try:
            return _tv_once(sym, interval, n, timeout)
        except Exception as e:
            err = e
            if "TradingView" in str(e) and "no candles" not in str(e) and "429" not in str(e) and "reject" not in str(e):
                raise                                              # real symbol error, retrying will not help
            time.sleep(1.5 * (k + 1) + random.random())
    raise err


def tv_frames(sym, style):
    """PSX frames straight from TradingView: 5m (about 40 days), derived 15m/30m/1h, plus daily (about 6 years)."""
    f = {"1D": tv_candles(sym, "1D", 1500)}
    if style == "Intraday":
        d5 = tv_candles(sym, "5", 4000)
        f.update({"5m": d5, "15m": candles_from(d5, "15min"), "30m": candles_from(d5, "30min"), "1h": candles_from(d5, "60min")})
    else:
        try:
            f["1h"] = tv_candles(sym, "60", 1500)
        except Exception as e:
            _err(f"TradingView 1h: {str(e)[:70]}")
    return f


def daily_chain(sym):
    """Daily candles for one PSX stock: pypsx-toolkit -> PSX portal -> Yahoo (.KA). Returns DataFrame or None."""
    end = pd.Timestamp.today().normalize()
    start = end - pd.Timedelta(days=730)
    srcs = []
    try:
        tv_quotes([sym])
    except Exception as e:
        _err(f"TradingView quotes: {str(e)[:80]}")
    try:
        import pypsx_toolkit as pt
        t = pt.PSXTicker(sym)
        srcs += [("pypsx-toolkit", lambda: t.get_historical(start_date=start.strftime("%Y-%m-%d"), end_date=end.strftime("%Y-%m-%d"))),
                 ("pypsx-toolkit history", lambda: t.history(period="2y", interval="1d"))]
    except Exception as e:
        _err(f"pypsx-toolkit not usable: {str(e)[:80]}")
    srcs = [("TradingView", lambda: tv_candles(sym, "1D", 1500))] + srcs
    srcs += [("PSX portal", lambda: psx_portal("eod", sym)),
             ("Yahoo", lambda: yf_batch([sym + ".KA"], "1d", "5y")[sym + ".KA"])]
    for name, fn in srcs:
        try:
            cand = _norm(fn())
            if {"open", "close"} <= set(cand.columns) and len(cand) >= 20:
                return overlay_live(_ohlcv(cand, allow_synth=True), sym)
        except Exception as e:
            _err(f"{name}: {str(e)[:90]}")
    return None


def load_live(sym):
    global INTRADAY_ERR
    daily = daily_chain(sym)
    if daily is None:
        sys.exit(f"Could not download daily data for {sym} from any source. Tried: pypsx-toolkit, PSX portal, Yahoo. Reasons: "
                 + " | ".join(DATA_ERR or ["unknown"]))
    raw, INTRADAY_ERR = None, None
    try:
        import pypsx_toolkit as pt
        raw = _norm(pt.PSXTicker(sym).intraday())
    except Exception as e:
        INTRADAY_ERR = str(e)[:160]
    if raw is None or not len(raw):
        try:
            raw = psx_portal("int", sym)
            INTRADAY_ERR = None
        except Exception as e:
            INTRADAY_ERR = (INTRADAY_ERR or "") + f" | portal: {str(e)[:80]}"
            raw = None
    return daily, raw


def load_hourly_history(sym, days=25):
    """OPTIONAL (needs free pypsx API key in env PYPSX_API_KEY_ID / PYPSX_API_SECRET_KEY): ~25 days of 1h candles."""
    kid, sec = os.environ.get("PYPSX_API_KEY_ID"), os.environ.get("PYPSX_API_SECRET_KEY")
    if not (kid and sec):
        return None
    try:
        from pypsx import TradingClient
        cl = TradingClient(api_key=kid, secret_key=sec, paper=True)
        end = pd.Timestamp.today().normalize() + pd.Timedelta(days=1)
        start = end - pd.Timedelta(days=days)
        rows = cl.get_historical_intraday([sym], start=start.strftime("%Y-%m-%d"), end=end.strftime("%Y-%m-%d"), interval="1h")
        return _ohlcv(_norm(pd.DataFrame(rows)), allow_synth=True)
    except Exception as e:
        print(f"[!] pypsx hourly history failed ({str(e)[:100]}). Using ticks-based 1h candles.")
        return None


def load_demo(sym):
    rng = np.random.default_rng(7)
    n = 520
    r = rng.normal(0.0006, 0.017, n)
    close = 200 * np.exp(np.cumsum(r))
    op = np.r_[close[0], close[:-1]] * (1 + rng.normal(0, .003, n))
    hi = np.maximum(op, close) * (1 + np.abs(rng.normal(0, .007, n)))
    lo = np.minimum(op, close) * (1 - np.abs(rng.normal(0, .007, n)))
    daily = pd.DataFrame({"open": op, "high": hi, "low": lo, "close": close,
                          "volume": rng.integers(5e5, 5e6, n).astype(float)},
                         index=pd.bdate_range(end="2026-11-20", periods=n))
    ticks = []
    price = close[-1]
    for day in pd.bdate_range(end="2026-11-20", periods=3):
        for ts in pd.date_range(day + pd.Timedelta(hours=9, minutes=30),
                                day + pd.Timedelta(hours=15, minutes=25), freq="20s"):
            price *= 1 + rng.normal(0.00002, 0.0007)
            ticks.append((ts, price, int(rng.integers(100, 5000))))
    raw = pd.DataFrame(ticks, columns=["time", "price", "volume"]).set_index("time")
    return daily, raw


# ------------------------------------------------------------------ indicators
def add_ind(d, intraday=False):
    d = d.copy()
    c = d.close
    n = len(d)
    sf, ss, bw_ = min(20, max(4, n // 3)), min(50, max(8, (2 * n) // 3)), min(20, max(5, n // 2))   # windows shrink on short data
    d.attrs["spans"] = (sf, ss)
    d["ema20"] = c.ewm(span=sf, adjust=False).mean()
    d["ema50"] = c.ewm(span=ss, adjust=False).mean()
    dl = c.diff()
    up, dn = dl.clip(lower=0), -dl.clip(upper=0)
    rs = up.ewm(alpha=1 / 14, adjust=False).mean() / dn.ewm(alpha=1 / 14, adjust=False).mean().replace(0, np.nan)
    d["rsi"] = (100 - 100 / (1 + rs)).fillna(50)
    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    d["macd"], d["macd_sig"] = macd, macd.ewm(span=9, adjust=False).mean()
    d["mhist"] = d.macd - d.macd_sig
    tr = pd.concat([d.high - d.low, (d.high - c.shift()).abs(), (d.low - c.shift()).abs()], axis=1).max(axis=1)
    d["atr"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    m, s = c.rolling(bw_).mean(), c.rolling(bw_).std()
    d["bb_mid"], d["bb_up"], d["bb_lo"] = m, m + 2 * s, m - 2 * s
    d["vol_ma"] = d.volume.rolling(bw_, min_periods=3).mean()
    d["hh20"] = d.high.shift().rolling(bw_, min_periods=3).max()
    d["ll20"] = d.low.shift().rolling(bw_, min_periods=3).min()
    # ADX (trend strength)
    u, w_ = d.high.diff(), -d.low.diff()
    plus = pd.Series(np.where((u > w_) & (u > 0), u, 0.0), index=d.index)
    minus = pd.Series(np.where((w_ > u) & (w_ > 0), w_, 0.0), index=d.index)
    pdi = 100 * plus.ewm(alpha=1 / 14, adjust=False).mean() / d.atr
    mdi = 100 * minus.ewm(alpha=1 / 14, adjust=False).mean() / d.atr
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    d["adx"] = dx.ewm(alpha=1 / 14, adjust=False).mean().fillna(0)
    # session VWAP (intraday only)
    d["vwap"] = np.nan
    if intraday and d.volume.sum() > 0:
        tp = (d.high + d.low + d.close) / 3
        day = np.asarray(d.index.date)
        d["vwap"] = (tp * d.volume).groupby(day).cumsum() / d.volume.groupby(day).cumsum().replace(0, np.nan)
    return d


def prev_sessions(daily, ref_date=None, k=2):
    """Last k COMPLETED sessions from daily bars (yesterday, day before). Most recent first."""
    if daily is None or not len(daily):
        return []
    ref = pd.Timestamp(ref_date).date() if ref_date is not None else dt.date.today()
    dd = daily[[i.date() < ref for i in daily.index]].tail(k).iloc[::-1]
    return [dict(date=i.date(), high=float(b.high), low=float(b.low), close=float(b.close)) for i, b in dd.iterrows()]


def candle_patterns(d):
    o, h, l, c = d.open, d.high, d.low, d.close
    body, rng = (c - o).abs(), (h - l)
    up_w, lo_w = h - np.maximum(o, c), np.minimum(o, c) - l
    bull, bear = c > o, c < o
    po, pc_, pbody = o.shift(), c.shift(), body.shift()
    down_ctx, up_ctx = c < d.ema20, c > d.ema20
    big = body > body.rolling(10).mean()
    P = {
        "Hammer": (lo_w >= 2 * body) & (up_w <= 0.3 * body + 1e-9) & (body > 0) & down_ctx,
        "Inverted hammer": (up_w >= 2 * body) & (lo_w <= 0.3 * body + 1e-9) & (body > 0) & down_ctx,
        "Shooting star": (up_w >= 2 * body) & (lo_w <= 0.3 * body + 1e-9) & (body > 0) & up_ctx,
        "Bullish engulfing": bear.shift() & bull & (o <= pc_) & (c >= po),
        "Bearish engulfing": bull.shift() & bear & (o >= pc_) & (c <= po),
        "Morning star": bear.shift(2) & (body.shift() < 0.3 * body.shift(2)) & bull & (c > (o.shift(2) + c.shift(2)) / 2),
        "Evening star": bull.shift(2) & (body.shift() < 0.3 * body.shift(2)) & bear & (c < (o.shift(2) + c.shift(2)) / 2),
        "Bullish harami": bear.shift() & (pbody > body.rolling(10).mean().shift()) & bull & (o > pc_) & (c < po),
        "Bearish harami": bull.shift() & (pbody > body.rolling(10).mean().shift()) & bear & (o < pc_) & (c > po),
        "Bullish marubozu": bull & big & (body >= 0.9 * rng),
        "Bearish marubozu": bear & big & (body >= 0.9 * rng),
        "Doji": (body <= 0.1 * rng) & (rng > 0),
        "Piercing line": bear.shift() & bull & (o < pc_) & (c > (po + pc_) / 2) & (c < po) & down_ctx,
        "Dark cloud cover": bull.shift() & bear & (o > pc_) & (c < (po + pc_) / 2) & (c > po) & up_ctx,
        "Three white soldiers": bull & bull.shift() & bull.shift(2) & (c > c.shift()) & (c.shift() > c.shift(2)) & (o > o.shift()) & (o < c.shift()),
        "Three black crows": bear & bear.shift() & bear.shift(2) & (c < c.shift()) & (c.shift() < c.shift(2)) & (o < o.shift()) & (o > c.shift()),
        "Tweezer bottom": bear.shift() & bull & ((l - l.shift()).abs() <= 0.1 * rng) & down_ctx,
        "Tweezer top": bull.shift() & bear & ((h - h.shift()).abs() <= 0.1 * rng) & up_ctx,
    }
    P = {k: v.fillna(False).astype(bool) for k, v in P.items()}
    bn = ["Hammer", "Inverted hammer", "Bullish engulfing", "Morning star", "Bullish harami", "Bullish marubozu", "Piercing line", "Three white soldiers", "Tweezer bottom"]
    brn = ["Shooting star", "Bearish engulfing", "Evening star", "Bearish harami", "Bearish marubozu", "Dark cloud cover", "Three black crows", "Tweezer top"]
    return P, bn, brn


def score_series(d, P, bn, brn):
    c = d.close
    s = (np.where(c > d.ema20, 20, -20) + np.where(d.ema20 > d.ema50, 15, -15)
         + np.sign(d.mhist) * 10 + np.sign(d.mhist.diff()) * 5
         + (d.rsi - 50) * 0.3 + np.where(d.rsi > 75, -10, 0) + np.where(d.rsi < 25, 10, 0)
         + np.where(c > d.hh20, 20, 0) + np.where(c < d.ll20, -20, 0))
    cb = pd.concat([P[k] for k in bn], axis=1).any(axis=1).astype(int).rolling(2, min_periods=1).max()
    cr = pd.concat([P[k] for k in brn], axis=1).any(axis=1).astype(int).rolling(2, min_periods=1).max()
    s = s + 10 * cb - 10 * cr + np.where(d.volume > 1.5 * d.vol_ma, 5 * np.sign(c - d.open), 0)
    s = s + np.sign(c - d.vwap).fillna(0) * 10            # above/below session VWAP (intraday)
    s = s * np.where(d.adx < 18, 0.75, 1.0)               # weak trend / range market -> less conviction
    return pd.Series(s, index=d.index).fillna(0).clip(-100, 100)


# ------------------------------------------------------------------ levels + chart patterns
def pivots(d, k=3):
    h, l = d.high.values, d.low.values
    ph, pl = [], []
    for i in range(k, len(d) - k):
        if h[i] == h[i - k:i + k + 1].max():
            ph.append(i)
        if l[i] == l[i - k:i + k + 1].min():
            pl.append(i)
    return ph, pl


def sr_levels(d):
    w = d.iloc[-150:]
    a, c = w.atr.iloc[-1], w.close.iloc[-1]
    ph, pl = pivots(w)
    pts = sorted([w.high.iloc[i] for i in ph] + [w.low.iloc[i] for i in pl])
    cl = []
    for p in pts:
        if cl and abs(p - np.mean(cl[-1])) <= 0.6 * a:
            cl[-1].append(p)
        else:
            cl.append([p])
    lv = [(float(np.mean(x)), len(x)) for x in cl if len(x) >= 2] or [(float(np.mean(x)), len(x)) for x in cl]
    sup = max([x for x, _ in lv if x < c], default=None)
    res = min([x for x, _ in lv if x > c], default=None)
    return dict(levels=sorted(lv, key=lambda t: abs(t[0] - c))[:5], sup=sup, res=res)


def _chart_patterns_base(d):
    w = d.iloc[-120:]
    h, l, c, a = w.high.values, w.low.values, w.close.iloc[-1], w.atr.iloc[-1]
    n = len(w)
    ph, pl = pivots(w)
    out = []
    if len(ph) >= 2 and n - 1 - ph[-1] <= 25 and abs(h[ph[-1]] - h[ph[-2]]) <= a and ph[-1] - ph[-2] >= 5:
        tr = l[ph[-2]:ph[-1]].min()
        if h[ph[-1]] - tr >= 2 * a:
            out.append(("Double top", "bear", "CONFIRMED, broke " + fp(tr) + "" if c < tr else "forming, neckline " + fp(tr) + ""))
    if len(pl) >= 2 and n - 1 - pl[-1] <= 25 and abs(l[pl[-1]] - l[pl[-2]]) <= a and pl[-1] - pl[-2] >= 5:
        pk = h[pl[-2]:pl[-1]].max()
        if pk - l[pl[-1]] >= 2 * a:
            out.append(("Double bottom", "bull", "CONFIRMED, broke " + fp(pk) + "" if c > pk else "forming, neckline " + fp(pk) + ""))
    if len(ph) >= 2 and len(pl) >= 2 and n - 1 - min(ph[-1], pl[-1]) <= 30:
        flat_top = abs(h[ph[-1]] - h[ph[-2]]) <= 0.8 * a
        flat_bot = abs(l[pl[-1]] - l[pl[-2]]) <= 0.8 * a
        rising = l[pl[-1]] > l[pl[-2]] + 0.3 * a
        falling = h[ph[-1]] < h[ph[-2]] - 0.3 * a
        if flat_top and rising:
            out.append(("Ascending triangle", "bull", "flat top " + fp(h[ph[-1]]) + ", rising lows"))
        elif flat_bot and falling:
            out.append(("Descending triangle", "bear", "flat base " + fp(l[pl[-1]]) + ", falling highs"))
        elif rising and falling:
            out.append(("Symmetrical triangle", "neutral", "coiling, breakout pending"))
    if c > w.hh20.iloc[-1]:
        out.append(("20-bar breakout", "bull", "closed above " + fp(w.hh20.iloc[-1]) + ""))
    if c < w.ll20.iloc[-1]:
        out.append(("20-bar breakdown", "bear", "closed below " + fp(w.ll20.iloc[-1]) + ""))
    bw = (w.bb_up - w.bb_lo) / w.bb_mid
    if bw.notna().sum() > 40 and bw.iloc[-1] <= bw.dropna().iloc[-100:].quantile(0.10):
        out.append(("Bollinger squeeze", "neutral", "volatility very low, big move soon"))
    return out



def extra_patterns(d):
    """Head & shoulders, wedges, RSI divergence, Fibonacci pullback zone."""
    w = d.iloc[-120:]
    h, l, rsi = w.high.values, w.low.values, w.rsi.values
    c, a, n = w.close.iloc[-1], w.atr.iloc[-1], len(w)
    if not a or np.isnan(a) or n < 25:
        return []
    ph, pl = pivots(w)
    out = []
    if len(ph) >= 3 and n - 1 - ph[-1] <= 30:
        a_, b_, c_ = ph[-3], ph[-2], ph[-1]
        if h[b_] - max(h[a_], h[c_]) >= 0.5 * a and abs(h[a_] - h[c_]) <= 1.2 * a:
            neck = (l[a_:b_].min() + l[b_:c_].min()) / 2
            out.append(("Head and shoulders", "bear", ("CONFIRMED, broke " if c < neck else "forming, neckline ") + fp(neck)))
    if len(pl) >= 3 and n - 1 - pl[-1] <= 30:
        a_, b_, c_ = pl[-3], pl[-2], pl[-1]
        if min(l[a_], l[c_]) - l[b_] >= 0.5 * a and abs(l[a_] - l[c_]) <= 1.2 * a:
            neck = (h[a_:b_].max() + h[b_:c_].max()) / 2
            out.append(("Inverse head and shoulders", "bull", ("CONFIRMED, broke " if c > neck else "forming, neckline ") + fp(neck)))
    if len(ph) >= 2 and len(pl) >= 2 and n - 1 - min(ph[-1], pl[-1]) <= 30:
        dh, dl = h[ph[-1]] - h[ph[-2]], l[pl[-1]] - l[pl[-2]]
        if dh > 0.3 * a and dl > 0.3 * a and dh < 0.7 * dl:
            out.append(("Rising wedge", "bear", "highs rising slower than lows, reversal risk"))
        if dh < -0.3 * a and dl < -0.3 * a and abs(dh) > 1.4 * abs(dl):
            out.append(("Falling wedge", "bull", "lows flattening, upside breakout risk"))
    if len(pl) >= 2 and n - 1 - pl[-1] <= 15 and l[pl[-1]] < l[pl[-2]] and rsi[pl[-1]] > rsi[pl[-2]] + 3:
        out.append(("Bullish RSI divergence", "bull", "lower low in price, higher low in RSI"))
    if len(ph) >= 2 and n - 1 - ph[-1] <= 15 and h[ph[-1]] > h[ph[-2]] and rsi[ph[-1]] < rsi[ph[-2]] - 3:
        out.append(("Bearish RSI divergence", "bear", "higher high in price, lower high in RSI"))
    seg = w.iloc[-60:]
    hi, lo = seg.high.max(), seg.low.min()
    ih, il = int(np.argmax(seg.high.values)), int(np.argmin(seg.low.values))
    if hi - lo > 3 * a:
        if il < ih and w.ema20.iloc[-1] > w.ema50.iloc[-1]:           # up-leg, pulling back
            z1, z2 = hi - 0.618 * (hi - lo), hi - 0.382 * (hi - lo)
            if z1 - 0.3 * a <= c <= z2 + 0.3 * a:
                out.append(("Fibonacci pullback zone", "bull", f"in 38-62% retrace {fp(z1)} to {fp(z2)}"))
        elif ih < il and w.ema20.iloc[-1] < w.ema50.iloc[-1]:         # down-leg, bouncing
            z1, z2 = lo + 0.382 * (hi - lo), lo + 0.618 * (hi - lo)
            if z1 - 0.3 * a <= c <= z2 + 0.3 * a:
                out.append(("Fibonacci bounce zone", "bear", f"in 38-62% retrace {fp(z1)} to {fp(z2)}"))
    return out


def chart_patterns(d):
    return _chart_patterns_base(d) + extra_patterns(d)


# ------------------------------------------------------------------ plan, backtest, forecast
def make_plan(d, i, side):
    e, a = d.close.iloc[i], d.atr.iloc[i]
    lo, hi = d.low.iloc[max(0, i - 9):i + 1].min(), d.high.iloc[max(0, i - 9):i + 1].max()
    if side > 0:
        sl = min(max(lo, e - 2.5 * a), e - 1.0 * a); r = e - sl
        return dict(entry=e, sl=sl, t1=e + 1.5 * r, t2=e + 2.5 * r, risk=r, atr=a)
    sl = max(min(hi, e + 2.5 * a), e + 1.0 * a); r = sl - e
    return dict(entry=e, sl=sl, t1=e - 1.5 * r, t2=e - 2.5 * r, risk=r, atr=a)


def backtest(d, sc, side, H):
    idx = np.where(sc.values >= THR)[0] if side > 0 else np.where(sc.values <= -THR)[0]
    prev = set(idx)
    hi, lo = d.high.values, d.low.values
    w = l = t = 0
    for i in idx:
        if i < 30 or (i - 1) in prev or i + H >= len(d):   # warm-up, streak starts only, full horizon only
            continue
        p = make_plan(d, i, side)
        res = "t"
        for j in range(i + 1, i + 1 + H):
            if side > 0:
                if lo[j] <= p["sl"]: res = "l"; break      # SL first if both hit (conservative)
                if hi[j] >= p["t1"]: res = "w"; break
            else:
                if hi[j] >= p["sl"]: res = "l"; break
                if lo[j] <= p["t1"]: res = "w"; break
        w += res == "w"; l += res == "l"; t += res == "t"
    n = w + l + t
    if n == 0:
        return dict(n=0, win=None, loss=None, exp=None)
    return dict(n=n, win=100 * w / n, loss=100 * l / n, exp=(1.5 * w - l) / n)


def est_time(tf, plan, target):
    a = plan["atr"]
    bars = max(1.0, (abs(target - plan["entry"]) / (0.7 * a)) ** 2)
    mins = TFS[tf][2]
    if mins:
        total = bars * mins
        return f"~{bars:.0f} bars (~{total:.0f} min)" if total <= 360 else f"~{bars:.0f} bars (~{total / 360:.1f} days)"
    return f"~{bars:.0f} days"


def forecast(tf, d, sc):
    """Short-term outlook: what happened after similar scores on this stock; ATR fallback if sample is small."""
    H, label = FC[tf]
    s = float(sc.iloc[-1])
    last, a = d.close.iloc[-1], d.atr.iloc[-1]
    b = 1 if s >= 15 else -1 if s <= -15 else 0
    bucket = (sc >= 15) if b == 1 else (sc <= -15) if b == -1 else (sc.abs() < 15)
    fwd = d.close.shift(-H) / d.close - 1
    m = bucket & fwd.notna()
    m.iloc[:30] = False
    r = fwd[m]
    if len(r) >= 25:
        q1, med, q3 = r.quantile([.25, .5, .75])
        pu, lo, hi, basis = 100 * (r > 0).mean(), last * (1 + q1), last * (1 + q3), f"history n={len(r)}"
    else:
        sig = 0.7 * a * np.sqrt(H)
        tilt = np.clip(s / 100, -1, 1) * 0.35 * sig
        pu, med = 50 + 25 * np.clip(s / 100, -1, 1), tilt / last
        lo, hi, basis = last + tilt - 0.67 * sig, last + tilt + 0.67 * sig, "ATR-based (small history)"
    bias = "UP" if pu >= 57 else "DOWN" if pu <= 43 else "SIDEWAYS"
    return dict(H=H, label=label, pu=float(pu), med=float(med) * 100, lo=float(lo), hi=float(hi), bias=bias, basis=basis)


# ------------------------------------------------------------------ analysis
def analyse(tf, df, extra_levels=None):
    kind = TFS[tf][0]
    d = add_ind(df, intraday=(kind == "Intraday"))
    P, bn, brn = candle_patterns(d)
    sc = score_series(d, P, bn, brn)
    s = float(sc.iloc[-1])
    side = 1 if s >= THR else -1 if s <= -THR else 0
    last = len(d) - 1
    recent = [k + ("" if j == 0 else f" ({j} bar ago)") for j in range(3) for k, v in P.items()
              if last - j >= 0 and v.iloc[last - j] and (k != "Doji" or j == 0)]
    res = dict(tf=tf, kind=kind, d=d, sc=sc, nbars=len(d), score=s, side=side, candles=recent[:3], chart=chart_patterns(d),
               sr=sr_levels(d), fc=forecast(tf, d, sc) if tf in FC else None, plan=None, bt=None,
               spans=d.attrs.get("spans", (20, 50)), dec=decimals(d.close.iloc[-1]))
    if extra_levels:                                           # yesterday / day-before highs and lows
        px_, sr = d.close.iloc[-1], res["sr"]
        sr["levels"] = sorted(sr["levels"] + [(float(v), 3) for v in extra_levels], key=lambda t: abs(t[0] - px_))[:8]
        lv_ = [x for x, _ in sr["levels"]]
        sr["sup"] = max([x for x in lv_ if x < px_], default=None)
        sr["res"] = min([x for x in lv_ if x > px_], default=None)
    if side:
        p = make_plan(d, last, side)
        res["plan"], res["bt"] = p, backtest(d, sc, side, TFS[tf][1])
        res["t1_time"], res["t2_time"] = est_time(tf, p, p["t1"]), est_time(tf, p, p["t2"])
        sr = res["sr"]
        if side > 0 and sr["res"] and p["entry"] < sr["res"] < p["t1"]:
            res["warn"] = f"resistance {fp(sr['res'])} sits before Target 1"
        if side < 0 and sr["sup"] and p["t1"] < sr["sup"] < p["entry"]:
            res["warn"] = f"support {fp(sr['sup'])} sits before Target 1"
        mins = TFS[tf][2]
        if mins and kind == "Intraday":
            tm = max(1.0, (abs(p["t1"] - p["entry"]) / (0.7 * p["atr"])) ** 2) * mins
            if tm > 360:
                msg = f"T1 needs ~{tm / 360:.1f} sessions: too slow for same-day, treat as swing"
                res["warn"] = (res["warn"] + "; " if res.get("warn") else "") + msg
                res["slow"] = True
    return res


# ------------------------------------------------------------------ news
POS = set("""profit profits surge surges rally rallies gain gains jump jumps rise rises rose record growth dividend upgrade
upgrades bullish beat beats strong higher boost boosts discovery approval approves buyback expansion wins improves
improvement recovery rebound soars climbs payout bonus outperform increase increases upbeat""".split())
NEG = set("""loss losses fall falls fell drop drops plunge plunges slump decline declines downgrade downgrades bearish weak
lower default probe penalty fine ban lawsuit strike shutdown delay delays crisis slashes concern concerns warns
warning tumble tumbles selloff sell-off halt halts suspend suspended circular shortfall misses decrease decreases
fraud scam plummets""".split())


def head_score(title):
    words = re.findall(r"[a-z\-]+", title.lower())
    return int(np.clip(sum(w in POS for w in words) - sum(w in NEG for w in words), -2, 2))


def _rss(q, limit=20):
    url = "https://news.google.com/rss/search?q=" + urllib.parse.quote(q) + "&hl=en-PK&gl=PK&ceid=PK:en"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    root = ET.fromstring(urllib.request.urlopen(req, timeout=12).read())
    now = dt.datetime.now(dt.timezone.utc)
    out = []
    for it in list(root.iter("item"))[:limit]:
        title, src = (it.findtext("title") or "").strip(), (it.findtext("source") or "").strip()
        if src and title.endswith(" - " + src):
            title = title[: -(len(src) + 3)]
        try:
            age = max(0.0, (now - parsedate_to_datetime(it.findtext("pubDate"))).total_seconds() / 86400)
        except Exception:
            age = 7.0
        out.append(dict(title=title, src=src or "news", age=age, s=head_score(title)))
    return out


def _agg(items):
    if not items:
        return 0.0
    w = [1.0 if i["age"] <= 2 else 0.7 if i["age"] <= 4 else 0.4 for i in items]
    return float(np.clip(50 * sum(wi * i["s"] for wi, i in zip(w, items)) / sum(w), -100, 100))


def get_news(sym, name=None):
    name = name or NAMES.get(sym)
    try:
        qs = [f'"{name}" when:7d'] if name else []
        qs += [f'"{sym}" PSX when:7d']
        seen, items = set(), []
        for q in qs:
            for it in _rss(q):
                if it["title"] not in seen:
                    seen.add(it["title"]); items.append(it)
        pat = re.compile(r"\b" + re.escape(sym) + r"\b", re.I)
        keys = [w for w in (name or "").lower().split()[:2]]
        stock = [i for i in items if pat.search(i["title"]) or (keys and all(k in i["title"].lower() for k in keys))]
        mkt = _rss('KSE-100 OR "Pakistan Stock Exchange" when:3d', 8)
        stock.sort(key=lambda i: i["age"])
        return dict(stock=stock[:6], market=mkt[:4], score=_agg(stock), mscore=_agg(mkt), err=None)
    except Exception as e:
        return dict(stock=[], market=[], score=0.0, mscore=0.0, err=str(e)[:120])


def demo_news():
    S = lambda t, a: dict(title=t, src="Demo Wire", age=a, s=head_score(t))
    st = [S("Company reports record profit and announces higher dividend", 0.5),
          S("Brokerage upgrades target price on strong growth outlook", 1.2),
          S("Regulator probe raises concern over delay in project", 3.0)]
    mk = [S("KSE-100 rallies as inflation eases", 0.3), S("Index falls on profit taking", 1.0)]
    return dict(stock=st, market=mk, score=_agg(st), mscore=_agg(mk), err=None)


def news_label(x):
    return ("POSITIVE", "green") if x >= 25 else ("NEGATIVE", "red") if x <= -25 else ("MIXED / NEUTRAL", "yellow")


# ------------------------------------------------------------------ report
SIG = {"BUY": "bold green", "SELL/EXIT": "bold red", "NO TRADE": "yellow"}
BIAS = {"UP": "green", "DOWN": "red", "SIDEWAYS": "yellow"}


def sig_name(side):
    return "BUY" if side > 0 else "SELL/EXIT" if side < 0 else "NO TRADE"


def bar(p, n=10):
    k = int(round(p / 100 * n))
    return "█" * k + "░" * (n - k)


def fnum(x):
    return "-" if x is None else f"{x:,.2f}"


def group_view(results, kind):
    g = [r for r in results if r["kind"] == kind]
    if not g:
        return None
    sc = float(np.mean([r["score"] for r in g]))
    lab, col = ("BULLISH", "green") if sc >= 30 else ("BEARISH", "red") if sc <= -30 else ("MIXED / NEUTRAL", "yellow")
    return sc, lab, col, "  ".join(f"{r['tf']} {r['score']:+.0f}" for r in g)


def best_of(results):
    c = [r for r in results if r["side"] and not r.get("slow") and r["bt"] and r["bt"]["n"] >= 10 and r["bt"]["exp"] > 0]
    c.sort(key=lambda r: (r["bt"]["exp"], abs(r["score"])), reverse=True)
    return c[0] if c else None


def report(sym, results, news, capital, risk_pct, why=None, psess=None):
    by = {r["tf"]: r for r in results}
    why = why or {}
    price = results[0]["d"].close.iloc[-1]
    chg = ""
    if "1D" in by and len(by["1D"]["d"]) > 1:
        dd = by["1D"]["d"].close
        ch = 100 * (dd.iloc[-1] / dd.iloc[-2] - 1)
        chg = f"   [{'green' if ch >= 0 else 'red'}]{ch:+.2f}% last session[/]"
    con.print()
    con.print(Panel(f"[bold white]{esc(sym)}[/]   PKR [bold]{price:,.2f}[/]{chg}\n"
                    f"[dim]data as of {results[0]['d'].index[-1]}[/]",
                    title="📈 PSX SMART SCAN", border_style="cyan", box=box.ROUNDED))

    # --- data warnings (never silently skip a timeframe)
    intra_missing = [tf for tf in ("5m", "15m", "30m") if tf in why]
    if len(intra_missing) == 3:
        hard = bool(INTRADAY_ERR) or all("no intraday" in why[t] for t in intra_missing)
        con.print(Panel("\n".join(f"[yellow]{t}[/]: {esc(why[t])}" for t in intra_missing) +
                        ("\n[dim]The feed returned nothing/an error. Re-run in market hours; if it repeats, paste this message to me.[/]"
                         if hard else "\n[dim]Only a few candles exist so far today. Wait a few minutes, or use the daily and previous-session levels below.[/]"),
                        title="⚠ " + ("INTRADAY DATA MISSING" if hard else "NOT ENOUGH INTRADAY CANDLES YET"), border_style="red"))
    elif why:
        con.print(Panel("\n".join(f"[yellow]{tf}[/]: {esc(w)}" for tf, w in why.items()), title="⚠ NOT ANALYSED",
                        border_style="yellow"))
    low = [f"{r['tf']} ({r['nbars']} candles)" for r in results if r["nbars"] < 45 and r["tf"] != "1D"]
    if low:
        con.print(f"[yellow]Short history: {', '.join(low)}. Indicator windows were shortened automatically. Patterns and "
                  f"levels are still valid; trend filters are rougher. Confidence is lower early in the session.[/]")

    # --- verdict
    v = Table(box=box.SIMPLE_HEAD, title="VERDICT", title_style="bold cyan", expand=True)
    for c in ("Horizon", "View", "Score", "Timeframes", "Note"):
        v.add_column(c)
    d1 = group_view(results, "Swing")
    for kind, tag in (("Intraday", "Today (5m + 15m + 30m)"), ("Swing", "1-2 weeks (swing: 1h + 1D)")):
        g = group_view(results, kind)
        if not g:
            continue
        sc, lab, col, det = g
        note = ""
        if kind == "Intraday" and d1 and abs(sc) >= 30 and abs(d1[0]) >= 30 and np.sign(sc) != np.sign(d1[0]):
            note = "[yellow]counter-trend vs swing view, lower confidence[/]"
        elif kind == "Intraday" and d1 and abs(sc) >= 30 and np.sign(sc) == np.sign(d1[0]):
            note = "[green]aligned with swing view[/]"
        v.add_row(tag, f"[bold {col}]{lab}[/]", f"{sc:+.0f}", det, note)
    con.print(v)

    # --- signals + plans
    t = Table(box=box.SIMPLE_HEAD, title="SIGNALS & TRADE PLANS", title_style="bold cyan", expand=True)
    for c in ("TF", "Type", "Signal", "Score", "Entry", "SL", "T1", "T2", "Time to T1", "Past T1-hit"):
        t.add_column(c, justify="right" if c not in ("TF", "Type", "Signal") else "left")
    for r in results:
        p, bt = r["plan"], r["bt"]
        hit = "-"
        if bt and bt["n"]:
            hit = f"{bt['win']:.0f}% (n={bt['n']})" + ("" if bt["n"] >= 15 else " [dim]low[/]")
        t.add_row(r["tf"], r["kind"], f"[{SIG[sig_name(r['side'])]}]{sig_name(r['side'])}[/]", f"{r['score']:+.0f}",
                  fnum(p and p["entry"]), fnum(p and p["sl"]), fnum(p and p["t1"]), fnum(p and p["t2"]),
                  r.get("t1_time", "-"), hit)
    con.print(t)
    con.print("[dim]SELL/EXIT = bearish setup. Retail short selling is usually impractical on PSX: read it as exit / avoid.[/]")

    # --- forecast
    f = Table(box=box.SIMPLE_HEAD, title="SHORT-TERM PREDICTION", title_style="bold cyan", expand=True)
    for c in ("Horizon", "TF", "Bias", "Chance up", "Likely range (50%)", "Median move", "Basis"):
        f.add_column(c)
    for r in results:
        x = r["fc"]
        if not x:
            continue
        col = BIAS[x["bias"]]
        f.add_row(x["label"], r["tf"], f"[bold {col}]{x['bias']}[/]", f"[{col}]{bar(x['pu'])}[/] {x['pu']:.0f}%",
                  f"{x['lo']:,.2f} to {x['hi']:,.2f}", f"{x['med']:+.2f}%", f"[dim]{x['basis']}[/]")
    con.print(f)
    con.print("[dim]Range = where price landed half the time after similar setups on this stock. Not a guarantee.[/]")

    # --- news
    if news is not None:
        lab, col = news_label(news["score"])
        body = []
        if news["err"]:
            body.append(f"[yellow]News could not be loaded ({esc(news['err'])}). Check internet and retry.[/]")
        else:
            if news["stock"]:
                body.append(f"[bold]Stock news mood:[/] [bold {col}]{lab}[/]  ({news['score']:+.0f})  [dim]keyword-based, read headlines too[/]")
                for i in news["stock"]:
                    ic = "🟢" if i["s"] > 0 else "🔴" if i["s"] < 0 else "⚪"
                    body.append(f" {ic} {esc(i['title'][:88])} [dim]{esc(i['src'])}, {i['age']:.0f}d[/]")
            else:
                body.append("[dim]No stock-specific headlines found in the last 7 days.[/]")
            ml, mc = news_label(news["mscore"])
            body.append(f"\n[bold]Market mood (KSE-100 headlines):[/] [bold {mc}]{ml}[/]  ({news['mscore']:+.0f})")
            for i in news["market"][:3]:
                ic = "🟢" if i["s"] > 0 else "🔴" if i["s"] < 0 else "⚪"
                body.append(f" {ic} {esc(i['title'][:88])} [dim]{esc(i['src'])}, {i['age']:.0f}d[/]")
        con.print(Panel("\n".join(body), title="📰 NEWS CHECK", border_style="magenta", box=box.ROUNDED))

    # --- details
    dt_ = Table(box=box.SIMPLE_HEAD, title="WHAT THE CHARTS SHOW", title_style="bold cyan", expand=True)
    for c in ("TF", "Trend", "RSI", "ADX", "MACD", "Vol x", "Support", "Resist"):
        dt_.add_column(c)
    for r in results:
        x = r["d"].iloc[-1]
        trend = "[green]Up[/]" if x.close > x.ema20 > x.ema50 else "[red]Down[/]" if x.close < x.ema20 < x.ema50 else "[yellow]Mixed[/]"
        adx = f"{x.adx:.0f}" + (" [dim]weak[/]" if x.adx < 18 else " [green]strong[/]" if x.adx > 25 else "")
        vr = x.volume / x.vol_ma if x.vol_ma and x.vol_ma > 0 else float("nan")
        dt_.add_row(r["tf"], trend, f"{x.rsi:.0f}", adx, "[green]+[/]" if x.mhist > 0 else "[red]-[/]", f"{vr:.1f}",
                    fnum(r["sr"]["sup"]), fnum(r["sr"]["res"]))
    con.print(dt_)
    if psess:
        pxn, y = results[0]["d"].close.iloc[-1], psess[0]
        pos = "above yesterday's high" if pxn > y["high"] else "below yesterday's low" if pxn < y["low"] else "inside yesterday's range"
        con.print("[bold]Previous sessions:[/] " + "   |   ".join(f"{p['date']:%d %b}: H {p['high']:,.2f}  L {p['low']:,.2f}  C {p['close']:,.2f}" for p in psess)
                  + f"   -> price is [bold]{pos}[/]")
    for r in results:
        pat = "; ".join(f"{esc(n)} ({b})" + f" {esc(note)}" for n, b, note in r["chart"]) or "none"
        con.print(f"[bold]{r['tf']:>3}[/] candles: {esc(', '.join(r['candles']) or 'none')}   |   patterns: {pat}")
        if r.get("warn"):
            con.print(f"     [yellow]warning: {esc(r['warn'])}[/]")

    # --- best opportunity
    b_ = best_of(results)
    cands = [b_] if b_ else []
    if cands:
        b = cands[0]
        p, bt = b["plan"], b["bt"]
        lines = [f"[bold {('green' if b['side'] > 0 else 'red')}]{sig_name(b['side'])}[/] on [bold]{b['tf']}[/] ({b['kind']})   score {b['score']:+.0f}",
                 f"Entry {p['entry']:,.2f}   SL {p['sl']:,.2f} (risk {100 * p['risk'] / p['entry']:.1f}%)   "
                 f"T1 {p['t1']:,.2f} in {b['t1_time']}   T2 {p['t2']:,.2f} in {b['t2_time']}",
                 f"Past on this stock: T1 hit {bt['win']:.0f}%, SL hit {bt['loss']:.0f}%, avg {bt['exp']:+.2f}R, n={bt['n']}"]
        if capital and b["side"] > 0:
            lines.append(f"Position size: risk {risk_pct}% of {capital:,.0f} = {capital * risk_pct / 100:,.0f} PKR -> about "
                         f"{int(capital * risk_pct / 100 / p['risk'])} shares")
        if news and not news["err"] and news["stock"]:
            if b["side"] > 0 and news["score"] <= -25:
                lines.append("[yellow]News is negative: conflicts with the BUY. Wait for confirmation or cut size.[/]")
            elif b["side"] < 0 and news["score"] >= 25:
                lines.append("[yellow]News is positive: conflicts with the bearish setup. Be careful.[/]")
            elif abs(news["score"]) >= 25:
                lines.append("[green]News direction agrees with the setup.[/]")
        if b.get("warn"):
            lines.append(f"[yellow]{esc(b['warn'])}[/]")
        con.print(Panel("\n".join(lines), title="⭐ BEST OPPORTUNITY", border_style="green", box=box.ROUNDED))
    else:
        con.print(Panel("No timeframe has a signal that was also profitable in its own history.\n[bold]Waiting is a valid position.[/]",
                        title="⭐ BEST OPPORTUNITY", border_style="yellow", box=box.ROUNDED))
    con.print("[dim]Educational use only. Not financial advice. Always use a stop loss. Overlays and forecasts are statistical estimates.[/]\n")
    return cands[0] if cands else None


# ------------------------------------------------------------------ chart
def draw(sym, r, show=True, fig_only=False):
    import matplotlib
    if not show or fig_only:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import gridspec
    BG, FG, UP, DN = "#0f1218", "#d7dbe3", "#22c55e", "#ef4444"
    d, p, full = r["d"].iloc[-90:], r["plan"], r["d"]
    dc = r.get("dec", 2)
    n, x = len(d), np.arange(len(d))
    fig = plt.figure(figsize=(13, 8.2), facecolor=BG)
    gs = gridspec.GridSpec(3, 1, height_ratios=[5, 1.3, 1.3], hspace=.06)
    ax = fig.add_subplot(gs[0]); ar = fig.add_subplot(gs[1], sharex=ax); am = fig.add_subplot(gs[2], sharex=ax)
    for a in (ax, ar, am):
        a.set_facecolor(BG); a.tick_params(colors=FG, labelsize=8); a.grid(alpha=.12)
        for sp in a.spines.values():
            sp.set_color("#2a303b")
    for i, (o, h, l, c) in enumerate(zip(d.open, d.high, d.low, d.close)):
        col = UP if c >= o else DN
        ax.vlines(i, l, h, color=col, lw=1)
        ax.add_patch(plt.Rectangle((i - .32, min(o, c)), .64, max(abs(c - o), 1e-9), color=col))
    sp = r.get("spans", (20, 50))
    ax.plot(x, d.ema20, color="#60a5fa", lw=1.3, label=f"EMA {sp[0]}")
    ax.plot(x, d.ema50, color="#c084fc", lw=1.3, label=f"EMA {sp[1]}")
    ax.fill_between(x, d.bb_lo, d.bb_up, color="#94a3b8", alpha=.10, label="Bollinger")
    if d.vwap.notna().any():
        ax.plot(x, d.vwap, color="#fbbf24", lw=1.1, ls=":", label="VWAP")
    for lv, k in r["sr"]["levels"]:
        if d.low.min() * .98 <= lv <= d.high.max() * 1.02:
            ax.axhline(lv, color="#64748b", lw=.9, ls="--", alpha=.8)
            ax.text(0, lv, f" S/R {lv:.{dc}f}", color="#94a3b8", fontsize=7, va="bottom")
    shown = 0
    for k, v in candle_patterns(full)[0].items():
        if k == "Doji":
            continue
        for j in np.where(v.iloc[-90:].values)[0]:
            if j < n - 12 or shown >= 5:
                continue
            ax.annotate(k, (j, d.high.iloc[j]), xytext=(0, 14 + 12 * (shown % 3)), textcoords="offset points", ha="center",
                        fontsize=8, color="#fbbf24", arrowprops=dict(arrowstyle="-", color="#fbbf24"))
            shown += 1
    if p:
        x0, w = n + 1, 8
        ax.add_patch(plt.Rectangle((x0, min(p["entry"], p["t2"])), w, abs(p["t2"] - p["entry"]), color=UP, alpha=.25))
        ax.add_patch(plt.Rectangle((x0, min(p["entry"], p["sl"])), w, abs(p["sl"] - p["entry"]), color=DN, alpha=.25))
        for lab, v, col in (("Entry", p["entry"], "#60a5fa"), ("SL", p["sl"], "#f87171"), ("T1", p["t1"], "#4ade80"), ("T2", p["t2"], "#22c55e")):
            ax.hlines(v, n - 1, x0 + w, colors=col, linestyles="--", lw=1.2)
            ax.text(x0 + w + .5, v, f"{lab} {v:.{dc}f}", color=col, va="center", fontsize=9, fontweight="bold")
    fc = r["fc"]
    if fc:
        ax.vlines(n + 20, fc["lo"], fc["hi"], color="#fbbf24", lw=7, alpha=.75)
        ax.text(n + 20.8, (fc["lo"] + fc["hi"]) / 2, f"Forecast\n{fc['label']}\n{fc['lo']:.{dc}f}-{fc['hi']:.{dc}f}", color="#fbbf24", fontsize=7, va="center")
    pats = [f"{nm} ({b})" for nm, b, _ in r.get("chart", [])][:4]
    if pats:
        ax.text(0.995, 0.985, "\n".join(pats), transform=ax.transAxes, ha="right", va="top", fontsize=8, color="#c4b5fd",
                bbox=dict(facecolor=BG, edgecolor="#2a303b", alpha=.7))
    ax.set_xlim(-1, n + 32)
    ax.legend(loc="upper left", fontsize=8, facecolor=BG, labelcolor=FG, framealpha=.6)
    ax.set_title(f"{sym}  {r['tf']}   |   {sig_name(r['side'])}   |   score {r['score']:+.0f}", color=FG, fontsize=13, fontweight="bold")
    ar.plot(x, d.rsi, color="#60a5fa", lw=1.2); ar.axhline(70, color=DN, lw=.7, ls="--"); ar.axhline(30, color=UP, lw=.7, ls="--")
    ar.set_ylim(0, 100); ar.set_ylabel("RSI", color=FG, fontsize=8)
    am.bar(x, d.mhist, color=[UP if v >= 0 else DN for v in d.mhist], width=.7)
    am.plot(x, d.macd, color="#60a5fa", lw=1); am.plot(x, d.macd_sig, color="#fbbf24", lw=1); am.set_ylabel("MACD", color=FG, fontsize=8)
    ticks = np.linspace(0, n - 1, 7).astype(int)
    fmt_ = "%d %b %y" if r["tf"] == "1D" else "%d %b %H:%M"
    am.set_xticks(ticks); am.set_xticklabels([d.index[i].strftime(fmt_) for i in ticks])
    plt.setp(ax.get_xticklabels(), visible=False); plt.setp(ar.get_xticklabels(), visible=False)
    if fig_only:
        return fig
    fn = f"{sym}_{r['tf']}.png"
    fig.savefig(fn, dpi=130, facecolor=BG, bbox_inches="tight")
    con.print(f"Chart saved: [bold]{fn}[/]")
    if show:
        plt.show()
    plt.close(fig)


# ------------------------------------------------------------------ MARKET-WIDE INTRADAY SCANNER
def load_daily(sym):
    """Daily bars only, quiet. Returns DataFrame or None."""
    return daily_chain(sym)


def tv_universe(limit=1000):
    """All PSX stocks ordered by trading volume (most liquid first), from TradingView's scanner."""
    import json
    payload = json.dumps({"columns": ["name", "volume"], "range": [0, limit], "sort": {"sortBy": "volume", "sortOrder": "desc"}}).encode()
    req = urllib.request.Request("https://scanner.tradingview.com/pakistan/scan", data=payload,
                                 headers={"User-Agent": "Mozilla/5.0", "Content-Type": "application/json"})
    js = json.loads(urllib.request.urlopen(req, timeout=20).read().decode("utf-8", "ignore"))
    out = []
    for row in js.get("data", []):
        sym = row["s"].split(":")[-1]
        if re.fullmatch(r"[A-Z]{2,10}", sym) and sym not in out:     # skip futures / bonds / odd lots (hyphens, digits)
            out.append(sym)
    return out


def list_symbols():
    try:
        u = tv_universe()
        if len(u) >= 50:
            return u
    except Exception as e:
        _err(f"symbol list (TradingView): {str(e)[:70]}")
    try:
        import pypsx_toolkit as pt
        x = pt.get_symbols()
    except Exception as e:
        print(f"[!] Could not fetch symbol list ({e}). Using a built-in list of big stocks.")
        return sorted(NAMES)
    if isinstance(x, pd.DataFrame):
        col = next((c for c in x.columns if str(c).lower() in ("symbol", "ticker", "code")), x.columns[0])
        x = x[col].tolist()
    elif isinstance(x, dict):
        x = list(x.keys())
    out = []
    for i in x:
        if isinstance(i, dict):
            i = i.get("symbol") or i.get("ticker") or ""
        out.append(str(i).strip().upper())
    return sorted({s for s in out if re.fullmatch(r"[A-Z0-9]{2,8}", s)})   # drops futures / odd instruments


def load_demo_ticks(sym):
    import zlib
    rng = np.random.default_rng(zlib.crc32(sym.encode()))
    mode = rng.choice(["up", "up", "down", "flat", "flat"])
    base = float(rng.uniform(30, 400))
    rows, price = [], base
    days = pd.bdate_range(end="2026-11-20", periods=3)
    for k, day in enumerate(days):
        drift = (0.00004 if mode == "up" else -0.00004 if mode == "down" else 0.0) if k == len(days) - 1 else 0.0
        for ts in pd.date_range(day + pd.Timedelta(hours=9, minutes=30), day + pd.Timedelta(hours=15, minutes=25), freq="20s"):
            price *= 1 + rng.normal(drift, 0.0006)
            boost = 2.5 if (mode == "up" and k == len(days) - 1 and ts.hour >= 14) else 1
            rows.append((ts, price, int(rng.integers(200, 6000) * boost * (3 if rng.random() < .03 else 1))))
    return pd.DataFrame(rows, columns=["time", "price", "volume"]).set_index("time")


TICK_ERR = {}


def fetch_ticks(sym, demo):
    if demo:
        return load_demo_ticks(sym)
    try:
        import pypsx_toolkit as pt
    except Exception:
        pt = None
    for _ in range(2 if pt else 0):
        try:
            return _norm(pt.PSXTicker(sym).intraday())
        except Exception as e:
            TICK_ERR.setdefault("first", f"{sym}: {str(e)[:120]}")
            time.sleep(0.6)
    try:
        return psx_portal("int", sym)
    except Exception as e:
        TICK_ERR.setdefault("portal", f"{sym}: {str(e)[:100]}")
    return None


def setups_5m(d):
    """Pro-style intraday setups on 5m candles. Returns (list of (name, points, note), info)."""
    out = []
    c, px, atr = d.close, d.close.iloc[-1], d.atr.iloc[-1]
    day = np.asarray(d.index.date)
    today = day[-1]
    td, pv = d[day == today], d[day < today]
    mean_v = td.volume.mean() if len(td) else d.volume.mean()
    rv = float(d.volume.iloc[-3:].mean() / mean_v) if mean_v and mean_v > 0 else float("nan")
    info = dict(rv=rv, orh=None, orl=None, pdh=None, pdl=None, gap=None)
    if len(pv):
        info["pdh"], info["pdl"] = float(pv.high.max()), float(pv.low.min())
        info["gap"] = float(100 * (td.open.iloc[0] / pv.close.iloc[-1] - 1)) if len(td) else None
    if len(td) >= 8:                                           # opening range = first 6 candles (30 min)
        orh, orl = float(td.high.iloc[:6].max()), float(td.low.iloc[:6].min())
        info["orh"], info["orl"] = orh, orl
        recent_in = td.close.iloc[:-1].tail(6).min() <= orh
        recent_in_s = td.close.iloc[:-1].tail(6).max() >= orl
        vol_ok = not np.isnan(rv) and rv >= 1.2
        if px > orh and recent_in and px - orh <= 1.5 * atr:
            out.append(("Opening-range breakout", 20 if vol_ok else 12, f"above {orh:.2f}" + (" on volume" if vol_ok else "")))
        if px < orl and recent_in_s and orl - px <= 1.5 * atr:
            out.append(("Opening-range breakdown", -20 if vol_ok else -12, f"below {orl:.2f}"))
    if info["pdh"] is not None:
        if info["pdh"] < px <= info["pdh"] + 1.5 * atr:
            out.append(("Prev-day high break", 10, f"above {info['pdh']:.2f}"))
        if info["pdl"] - 1.5 * atr <= px < info["pdl"]:
            out.append(("Prev-day low break", -10, f"below {info['pdl']:.2f}"))
    v = d.vwap
    if v.notna().iloc[-1] and len(d) > 6:
        if (c.iloc[-5:-1] < v.iloc[-5:-1]).sum() >= 3 and px > v.iloc[-1]:
            out.append(("VWAP reclaim", 15, f"back above {v.iloc[-1]:.2f}"))
        if (c.iloc[-5:-1] > v.iloc[-5:-1]).sum() >= 3 and px < v.iloc[-1]:
            out.append(("VWAP rejection", -15, f"lost {v.iloc[-1]:.2f}"))
    e20, e50, lo4 = d.ema20.iloc[-1], d.ema50.iloc[-1], d.low.iloc[-4:]
    if e20 > e50 and px > e50 and (lo4 <= d.ema20.iloc[-4:] + 0.3 * atr).any() and c.iloc[-1] > d.open.iloc[-1] and px > e20:
        out.append(("EMA20 pullback in uptrend", 15, f"bounce off {e20:.2f}"))
    hi4 = d.high.iloc[-4:]
    if e20 < e50 and px < e50 and (hi4 >= d.ema20.iloc[-4:] - 0.3 * atr).any() and c.iloc[-1] < d.open.iloc[-1] and px < e20:
        out.append(("EMA20 rejection in downtrend", -15, f"fell from {e20:.2f}"))
    if len(d) > 14:                                            # flag: impulse then tight pause
        leg, cons = c.iloc[-5] - c.iloc[-13], d.high.iloc[-4:].max() - d.low.iloc[-4:].min()
        if leg >= 2.0 * atr and cons <= 1.2 * atr:
            out.append(("Bull flag", 10, f"break above {d.high.iloc[-4:].max():.2f}"))
        if leg <= -2.0 * atr and cons <= 1.2 * atr:
            out.append(("Bear flag", -10, f"break below {d.low.iloc[-4:].min():.2f}"))
    bw = (d.bb_up - d.bb_lo) / d.bb_mid
    if bw.notna().sum() > 40 and bw.iloc[-6:-1].min() <= bw.dropna().iloc[-100:].quantile(.15):
        if px > d.bb_up.iloc[-1]:
            out.append(("Squeeze breakout", 12, "Bollinger band expansion up"))
        if px < d.bb_lo.iloc[-1]:
            out.append(("Squeeze breakdown", -12, "Bollinger band expansion down"))
    return out, info


def evaluate(sym, raw, min_turnover):
    try:
        c5 = candles_from(raw, "5min")
    except Exception:
        return None, "bad data"
    if len(c5) < MIN_BARS["5m"]:
        return None, "too few candles"
    day = np.asarray(c5.index.date)
    has_vol = bool(c5.volume.sum() > 0)
    turn = float((c5.close * c5.volume)[day == day[-1]].sum())
    if has_vol and turn < min_turnover:
        return None, "illiquid"
    r5 = analyse("5m", c5)
    c15 = candles_from(raw, "15min")
    r15 = analyse("15m", c15) if len(c15) >= MIN_BARS["15m"] else None
    c30 = candles_from(raw, "30min")
    r30 = analyse("30m", c30) if len(c30) >= MIN_BARS["30m"] else None
    d = r5["d"]
    x, px = d.iloc[-1], d.close.iloc[-1]
    sl_, info = setups_5m(d)
    pts = sum(p for _, p, _ in sl_)
    for n, b, note in r5["chart"]:
        if "CONFIRMED" in note:
            pts += 10 if b == "bull" else -10 if b == "bear" else 0
        elif n == "Ascending triangle":
            pts += 6
        elif n == "Descending triangle":
            pts -= 6
    b15 = r15["score"] if r15 else 0.0
    b30 = r30["score"] if r30 else 0.0
    wts = [(0.5, r5["score"])] + ([(0.3, b15)] if r15 else []) + ([(0.2, b30)] if r30 else [])
    base = sum(a * b for a, b in wts) / sum(a for a, _ in wts)
    htf = float(np.mean([r["score"] for r in (r15, r30) if r])) if (r15 or r30) else 0.0
    final = float(np.clip(base + pts, -100, 100))
    plan = make_plan(d, len(d) - 1, 1)
    above = [lv for lv, _ in r5["sr"]["levels"] if lv > px * 1.0005]
    above += [v for v in (info["orh"], info["pdh"]) if v and v > px * 1.0005]
    room = (min(above) - px) / plan["risk"] if above and plan["risk"] > 0 else float("inf")
    atr_pct = 100 * x.atr / px
    brk = any(n.split()[0] in ("Opening-range", "Prev-day", "Squeeze") and p > 0 for n, p, _ in sl_)
    checks = [("Score 40+", final >= 40), ("15m/30m not bearish", htf >= 0),
              ("Above VWAP", bool(pd.isna(x.vwap)) or px > x.vwap), ("RSI 45-75", 45 <= x.rsi <= 75),
              ("Trend strength / breakout", x.adx >= 18 or brk),
              ("Volume pickup", (not has_vol) or bool(np.isnan(info["rv"])) or info["rv"] >= 1.0),
              ("Room to run 1R+", room >= 1.0), ("Volatility OK", 0.12 <= atr_pct <= 3.5)]
    mins_t1 = max(1.0, (abs(plan["t1"] - plan["entry"]) / (0.7 * plan["atr"])) ** 2) * 5
    checks.append(("T1 within ~4h", mins_t1 <= 240))
    need = [k for k, ok in checks if not ok]
    kind = "BUY" if not need else "WATCH" if (final >= 25 and len(need) <= 2) else "BEAR" if (final <= -40 and htf <= 0) else None
    ext = (px - x.ema20) / x.atr if x.atr else 0
    grade = "A" if final >= 65 else "B" if final >= 50 else "C"
    nb = backtest(d, r5["sc"], 1, TFS["5m"][1])
    return dict(sym=sym, kind=kind, px=float(px), final=final, b5=r5["score"], b15=b15, b30=b30, setups=sl_, info=info, checks=checks,
                need=need, plan=plan, room=room, rv=info["rv"], atr_pct=atr_pct, turn=turn, mins_t1=mins_t1, grade=grade,
                ext=ext, ema20=float(x.ema20), r5=r5, r15=r15, r30=r30, last_ts=d.index[-1], trig=float(d.high.iloc[-6:].max()),
                bt=nb, daily=None, note=""), None


def apply_daily(ev, daily):
    """Higher-timeframe filter: daily trend + daily resistance."""
    dd = add_ind(daily)
    x, px = dd.iloc[-1], ev["px"]
    ev["daily"] = "Up" if x.close > x.ema20 > x.ema50 else "Down" if x.close < x.ema20 < x.ema50 else "Mixed"
    res = [lv for lv, _ in sr_levels(dd)["levels"] if lv > px * 1.0005]
    if ev["kind"] == "BUY":
        if res and (min(res) - px) < ev["plan"]["risk"]:
            ev["kind"], ev["need"] = "WATCH", ev["need"] + ["Daily resistance %.2f too close" % min(res)]
        elif ev["daily"] == "Down":
            ev["grade"] = {"A": "B", "B": "C", "C": "C"}[ev["grade"]]
            ev["note"] = "counter daily trend"
        elif ev["daily"] == "Up":
            ev["note"] = "with daily uptrend"


def fmt_hold(m):
    return f"~{m:.0f} min" if m < 90 else f"~{m / 60:.1f} h"


def scan_market(symbols, demo, top, min_turnover, workers, want_news, limit, progress=None):
    """Compute only (no printing). Returns a dict of results."""
    t0 = time.time()
    uni = symbols or (sorted({f"DEM{i:02d}" for i in range(60)}) if demo else list_symbols())
    if limit:
        uni = uni[:limit]
    if progress:
        progress(0, len(uni))
    raws, done = {}, 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for sym, raw in zip(uni, ex.map(lambda s: fetch_ticks(s, demo), uni)):
            done += 1
            if raw is not None and len(raw):
                raws[sym] = raw
            if progress:
                progress(done, len(uni))
    skipped, evs = {}, []
    for sym, raw in raws.items():
        try:
            ev, why = evaluate(sym, raw, min_turnover)
        except Exception as e:
            ev, why = None, f"error: {str(e)[:30]}"
        if ev:
            evs.append(ev)
        else:
            skipped[why] = skipped.get(why, 0) + 1
    skipped["no intraday data"] = len(uni) - len(raws)
    if not evs:
        return dict(evs=[], skipped=skipped, uni=uni, t0=t0)
    # pooled history of the 5m long setup across everything scanned (small window, honest label)
    W = L = T = 0
    for ev in evs:
        b = ev["bt"]
        if b["n"]:
            W += round(b["win"] * b["n"] / 100); L += round(b["loss"] * b["n"] / 100); T += b["n"] - round(b["win"] * b["n"] / 100) - round(b["loss"] * b["n"] / 100)
    N = W + L + T
    # stage 2: daily context for the best candidates
    cand = sorted([e for e in evs if e["kind"] in ("BUY", "WATCH")], key=lambda e: -e["final"])[:max(top * 3, 20)]
    for ev in cand:
        dly = load_demo(ev["sym"])[0] if demo else load_daily(ev["sym"])
        if dly is not None and len(dly) > 55:
            apply_daily(ev, dly)
    buys = sorted([e for e in evs if e["kind"] == "BUY"], key=lambda e: (-"CBA".index(e["grade"]), e["final"]), reverse=True)[:top]
    buys.sort(key=lambda e: ("ABC".index(e["grade"]), -e["final"]))
    watch = sorted([e for e in evs if e["kind"] == "WATCH"], key=lambda e: -e["final"])[:8]
    bears = sorted([e for e in evs if e["kind"] == "BEAR"], key=lambda e: e["final"])[:6]
    nw = {}
    if want_news and not demo:
        for e in buys[:5]:
            nw[e["sym"]] = get_news(e["sym"])
    last_ts, age = max(e["last_ts"] for e in evs), None
    if not demo:
        try:
            now = pd.Timestamp.now(tz=last_ts.tz) if last_ts.tzinfo else pd.Timestamp.now()
            age = (now - last_ts).total_seconds() / 60
        except Exception:
            age = None
    return dict(uni=uni, evs=evs, skipped=skipped, pool=(W, L, T, N), buys=buys, watch=watch, bears=bears, nw=nw,
                last_ts=last_ts, age=age, t0=t0)


def market_scan(symbols, demo, top, min_turnover, workers, capital, risk_pct, want_news, show, limit):
    def prog(done, total):
        if done == 0:
            con.print(f"[bold cyan]Scanning {total} symbols...[/] (this can take a few minutes)")
        elif done % 50 == 0:
            con.print(f"  [dim]downloaded {done}/{total}[/]")
    R = scan_market(symbols, demo, top, min_turnover, workers, want_news, limit, prog)
    if not R["evs"]:
        con.print(Panel("No stock had usable intraday data. Likely market closed with no ticks, or the feed returned nothing.\n"
                        f"Skipped: {R['skipped']}", title="NO DATA", border_style="red"))
        return
    uni, evs, skipped, (W, L, T, N) = R["uni"], R["evs"], R["skipped"], R["pool"]
    buys, watch, bears, nw, last_ts, t0 = R["buys"], R["watch"], R["bears"], R["nw"], R["last_ts"], R["t0"]
    stale = ""
    if R["age"] and R["age"] > 45:
        stale = (f"\n[bold yellow]Latest tick is {R['age'] / 60:.1f} h old ({last_ts:%d %b %H:%M}). Market looks closed: "
                 f"these are setups to confirm at the NEXT open, not live entries.[/]")
    pool = ""
    if N >= 30:
        exp = (1.5 * W - L) / N
        col = "green" if exp > 0.05 else "red" if exp < -0.05 else "yellow"
        pool = (f"\nSame 5m long rule across all scanned stocks (data window only): T1 hit {100 * W / N:.0f}%, SL hit {100 * L / N:.0f}%, "
                f"[{col}]avg {exp:+.2f}R[/] over {N} past signals" + ("  [yellow](weak edge in this window: size down)[/]" if exp <= 0 else ""))
    con.print()
    con.print(Panel(f"[bold]INTRADAY SIGNAL SCAN[/]   data to {last_ts:%d %b %Y %H:%M}\n"
                    f"Universe {len(uni)} | analysed {len(evs)} | skipped {sum(skipped.values())} "
                    f"({', '.join(f'{k} {v}' for k, v in skipped.items() if v)})" + pool + stale,
                    border_style="cyan", box=box.ROUNDED))
    # ---- signals
    if buys:
        t = Table(box=box.SIMPLE_HEAD, title="🟢 INTRADAY BUY SIGNALS (best first)", title_style="bold green", expand=True)
        for c in ("#", "Gr", "Stock", "Price", "Score", "Setup", "Entry", "SL", "T1", "T2", "Hold to T1", "RVol", "Daily"):
            t.add_column(c)
        for i, e in enumerate(buys, 1):
            p = e["plan"]
            t.add_row(str(i), f"[bold]{e['grade']}[/]", f"[bold]{esc(e['sym'])}[/]", f"{e['px']:,.2f}", f"{e['final']:+.0f}",
                      esc(", ".join(n for n, pt_, _ in e["setups"] if pt_ > 0)[:34] or "trend + momentum"),
                      f"{p['entry']:,.2f}", f"[red]{p['sl']:,.2f}[/]", f"[green]{p['t1']:,.2f}[/]", f"[green]{p['t2']:,.2f}[/]",
                      fmt_hold(e["mins_t1"]), "-" if np.isnan(e["rv"]) else f"{e['rv']:.1f}x", e["daily"] or "-")
        con.print(t)
        for e in buys[:3]:
            p, r5 = e["plan"], e["r5"]
            lines = ["  ".join(f"{'[green]✔[/]' if ok else '[red]✘[/]'} {k}" for k, ok in e["checks"])]
            lines.append("Setups: " + esc("; ".join(f"{n} ({nt})" for n, pt_, nt in e["setups"] if pt_ > 0) or "none"))
            cp = [f"{esc(n)} ({b})" for n, b, _ in r5["chart"]]
            lines.append("Candles: " + esc(", ".join(r5["candles"]) or "none") + "   Patterns: " + (", ".join(cp) or "none"))
            fc = r5["fc"]
            lines.append(f"Plan: entry {p['entry']:,.2f}, SL {p['sl']:,.2f} (risk {100 * p['risk'] / p['entry']:.2f}%), "
                         f"T1 {p['t1']:,.2f} in {fmt_hold(e['mins_t1'])}, T2 {p['t2']:,.2f} in {fmt_hold(e['mins_t1'] * 2.8)}. "
                         f"[yellow]Time-stop: if T1 is not hit within ~{fmt_hold(2 * e['mins_t1'])}, exit. Square off before the market closes.[/]")
            lines.append(f"Next ~1 hour outlook: {fc['bias']} ({fc['pu']:.0f}% up), range {fc['lo']:,.2f} to {fc['hi']:,.2f}")
            if e["ext"] > 1.8:
                lines.append(f"[yellow]Extended above EMA20: safer entry is a pullback near {e['ema20']:,.2f}.[/]")
            if e["note"]:
                lines.append(f"Daily context: {e['note']}")
            if capital:
                lines.append(f"Size: risk {risk_pct}% of {capital:,.0f} = {capital * risk_pct / 100:,.0f} PKR -> about {int(capital * risk_pct / 100 / p['risk'])} shares")
            n_ = nw.get(e["sym"])
            if n_ and not n_["err"] and n_["stock"]:
                lab, col = news_label(n_["score"])
                lines.append(f"News: [bold {col}]{lab}[/] ({n_['score']:+.0f}): " + esc(n_["stock"][0]["title"][:80]))
                if n_["score"] <= -25:
                    lines.append("[yellow]News is negative, conflicts with this BUY. Skip or cut size.[/]")
            con.print(Panel("\n".join(lines), title=f"{e['grade']}  {esc(e['sym'])}  {e['px']:,.2f}", border_style="green", box=box.ROUNDED))
    else:
        con.print(Panel("[bold]No stock passes all 9 checks right now.[/] That is a normal outcome: most of the day offers no clean setup.\n"
                        "Watch the list below and wait for triggers.", title="🟢 INTRADAY BUY SIGNALS", border_style="yellow"))
    if watch:
        w = Table(box=box.SIMPLE_HEAD, title="👀 WATCHLIST (almost there)", title_style="bold yellow", expand=True)
        for c in ("Stock", "Price", "Score", "Trigger", "Still needs"):
            w.add_column(c)
        for e in watch:
            w.add_row(f"[bold]{esc(e['sym'])}[/]", f"{e['px']:,.2f}", f"{e['final']:+.0f}", f"close above {e['trig']:,.2f}", esc(", ".join(e["need"])))
        con.print(w)
    if bears:
        con.print("[bold red]🔴 Weak / avoid or exit:[/] " + ", ".join(f"{esc(e['sym'])} ({e['final']:+.0f})" for e in bears)
                  + "  [dim](retail shorting is usually impractical on PSX)[/]")
    # ---- save + charts
    rows = [dict(symbol=e["sym"], type=e["kind"], grade=e["grade"], price=e["px"], score=round(e["final"]), entry=e["plan"]["entry"],
                 sl=e["plan"]["sl"], t1=e["plan"]["t1"], t2=e["plan"]["t2"], hold_to_t1_min=round(e["mins_t1"]),
                 setups="; ".join(n for n, p_, _ in e["setups"] if p_ > 0), need="; ".join(e["need"]), daily=e["daily"])
            for e in buys + watch]
    if rows:
        fn = f"psx_signals_{pd.Timestamp.now():%Y%m%d_%H%M}.csv"
        pd.DataFrame(rows).to_csv(fn, index=False)
        con.print(f"Saved: [bold]{fn}[/]")
    for e in buys[:3]:
        r = dict(e["r5"]); r.update(plan=e["plan"], side=1, score=e["final"])
        draw(e["sym"], r, show)
    con.print(f"[dim]Done in {time.time() - t0:.0f}s. Educational use only, not financial advice. Always use the stop loss. "
              f"Re-run every 15-30 minutes during market hours.[/]\n")


# ------------------------------------------------------------------ MULTI-MARKET ENGINE (PSX + Crypto + Forex)
import zlib
from concurrent.futures import ThreadPoolExecutor as _TPE

MARKETS = {"PSX": "Pakistan Stock Exchange", "Crypto": "Crypto", "Forex": "Forex"}
SESSION_MIN = {"PSX": 360, "Crypto": 1440, "Forex": 1440}      # minutes of trading per day
CURRENCY = {"PSX": "PKR", "Crypto": "USD", "Forex": "USD"}
TZ = "Asia/Karachi"
LONG_ONLY = {"PSX"}                                              # retail shorting is impractical on PSX

PSX_CORE = sorted(set(NAMES) | set("""PIOC CHCC KOHC FATIMA AKBL FABL SNBL BOP ISL INIL GAL TPLP HASCOL PIBTL UNITY WTL FFL DCR KTML ILP
INDU HCAR PAKT NESTLE LOTCHEM EPCL GATM NML IMAGE CPHL SEARL AGP MTL PRL AVN PIAA HUMNL SAZEW DAWH GGL""".split()))
CRYPTO_UNI = "BTC ETH BNB SOL XRP ADA DOGE AVAX TRX LINK DOT LTC BCH ATOM XLM ETC NEAR UNI AAVE SHIB FIL HBAR ALGO".split()
FOREX_UNI = ("EURUSD GBPUSD USDJPY USDCHF AUDUSD USDCAD NZDUSD EURGBP EURJPY GBPJPY AUDJPY EURCHF EURAUD GBPAUD CADJPY CHFJPY "
             "XAUUSD XAGUSD USOIL USDPKR").split()
COIN_NAMES = {"BTC": "Bitcoin", "ETH": "Ethereum", "BNB": "Binance BNB", "SOL": "Solana", "XRP": "Ripple XRP", "ADA": "Cardano",
              "DOGE": "Dogecoin", "AVAX": "Avalanche", "TRX": "Tron", "LINK": "Chainlink", "DOT": "Polkadot", "LTC": "Litecoin",
              "BCH": "Bitcoin Cash", "ATOM": "Cosmos ATOM", "XLM": "Stellar", "ETC": "Ethereum Classic", "NEAR": "NEAR Protocol",
              "UNI": "Uniswap", "AAVE": "Aave", "SHIB": "Shiba Inu", "FIL": "Filecoin", "HBAR": "Hedera", "ALGO": "Algorand"}
CCY = {"EUR": "euro ECB", "USD": "US dollar Federal Reserve", "JPY": "Japanese yen Bank of Japan", "GBP": "British pound Bank of England",
       "AUD": "Australian dollar RBA", "CAD": "Canadian dollar Bank of Canada", "CHF": "Swiss franc SNB", "NZD": "New Zealand dollar RBNZ",
       "PKR": "Pakistani rupee State Bank of Pakistan", "XAU": "gold price", "XAG": "silver price", "USOIL": "crude oil price OPEC"}
FX_ALIAS = {"XAUUSD": "GC=F", "GOLD": "GC=F", "XAGUSD": "SI=F", "SILVER": "SI=F", "USOIL": "CL=F", "OIL": "CL=F", "USDPKR": "PKR=X"}
FX_BACK = {"GC=F": "XAUUSD", "SI=F": "XAGUSD", "CL=F": "USOIL", "PKR=X": "USDPKR"}
SECTORS = {
    "oil": ("OGDC PPL POL MARI PSO ATRL NRL CNERGY SNGP SSGC HASCOL", "Pakistan oil gas exploration OR petroleum prices OR circular debt when:5d"),
    "bank": ("HBL UBL MCB MEBL NBP BAFL BAHL AKBL FABL BOP SNBL", "State Bank of Pakistan interest rate OR Pakistan banks when:5d"),
    "cement": ("LUCK FCCL DGKC MLCF CHCC PIOC KOHC", "Pakistan cement despatches OR cement prices when:5d"),
    "fert": ("FFC EFERT ENGRO FATIMA", "Pakistan fertilizer urea OR gas prices when:5d"),
    "power": ("HUBC KEL KAPCO", "Pakistan power sector OR IPPs OR electricity tariff when:5d"),
    "tech": ("SYS TRG AIRLINK", "Pakistan IT exports OR technology sector when:5d")}
EVENT_RE = re.compile(r"\b(war|sanctions?|tariffs?|imf|budget|rate (?:hike|cut|decision)|policy rate|interest rate|fomc|fed|cpi|nfp|opec|election|"
                      r"default|downgrade|delist\w*|hack\w*|exploit|lawsuit|sec|etf|halving|bankrupt\w*|earnings|dividend|book closure|circuit|"
                      r"suspend\w*|ban|strike|ceasefire|crash|plunge)\b", re.I)


# ---------- symbols
def yf_symbol(market, s):
    s = s.strip().upper().replace(" ", "")
    if market == "Crypto":
        for suf in ("/USDT", "-USDT", "USDT", "/USD", "-USD", "USD"):
            if s.endswith(suf) and len(s) > len(suf):
                s = s[:-len(suf)]
                break
        return s + "-USD"
    s = s.replace("/", "").replace("-", "")
    if s in FX_ALIAS:
        return FX_ALIAS[s]
    return s if s.endswith(("=X", "=F")) else (s + "=X" if len(s) == 6 else s)


def show_sym(market, ticker):
    if market == "Crypto":
        return ticker.replace("-USD", "")
    return FX_BACK.get(ticker, ticker.replace("=X", ""))


def default_universe(market, all_psx=False):
    if market == "PSX":
        return list_symbols() if all_psx else PSX_CORE
    return CRYPTO_UNI if market == "Crypto" else FOREX_UNI


# ---------- yfinance data (crypto + forex)
def _local_idx(idx, daily=False):
    idx = pd.DatetimeIndex(idx)
    if idx.tz is not None:
        idx = idx.tz_convert(TZ).tz_localize(None)
    return idx.normalize() if daily else idx


def _clean_yf(df, daily=False):
    if df is None or len(df) == 0:
        return None
    df = df.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]
    df = df.loc[:, ~pd.Index(df.columns).duplicated()]
    if not {"open", "high", "low", "close"} <= set(df.columns):
        return None
    df.index = _local_idx(df.index, daily)
    df = _ohlcv(df.dropna(subset=["close"]))
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df if len(df) else None


def yf_batch(tickers, interval, period):
    import yfinance as yf
    out, daily = {}, interval == "1d"
    try:
        raw = yf.download(tickers if len(tickers) > 1 else tickers[0], interval=interval, period=period, group_by="ticker",
                          auto_adjust=False, progress=False, threads=True)
    except Exception:
        raw = None
    if raw is not None and len(raw):
        if isinstance(raw.columns, pd.MultiIndex):
            l0, l1 = set(raw.columns.get_level_values(0)), set(raw.columns.get_level_values(1))
            for t in tickers:
                sub = raw[t] if t in l0 else raw.xs(t, axis=1, level=1) if t in l1 else None
                c = _clean_yf(sub, daily) if sub is not None else None
                if c is not None:
                    out[t] = c
        elif len(tickers) == 1:
            c = _clean_yf(raw, daily)
            if c is not None:
                out[tickers[0]] = c
    if len(tickers) <= 4:                                       # fallback for the symbols the batch call missed
        for t in tickers:
            if t not in out:
                try:
                    c = _clean_yf(yf.Ticker(t).history(interval=interval, period=period, auto_adjust=False), daily)
                    if c is not None:
                        out[t] = c
                except Exception:
                    pass
    return out


def yf_frames(tickers, style, progress=None):
    plan = [("5m", "59d"), ("1h", "365d"), ("1d", "5y")] if style == "Intraday" else [("1h", "365d"), ("1d", "5y")]
    frames = {t: {} for t in tickers}
    for k, (iv, per) in enumerate(plan):
        for t, df in yf_batch(tickers, iv, per).items():
            frames[t]["1D" if iv == "1d" else iv] = df
        if progress:
            progress(k + 1, len(plan))
    for f in frames.values():
        if "5m" in f:
            f["15m"], f["30m"] = candles_from(f["5m"], "15min"), candles_from(f["5m"], "30min")
    return frames


def demo_frames(sym, market, style):
    """Synthetic OHLCV for crypto / forex demo mode (offline test)."""
    rng = np.random.default_rng(zlib.crc32(sym.encode()))
    mode = rng.choice(["up", "up", "down", "flat", "flat"])
    base = float({"Crypto": rng.choice([0.4, 30, 3000, 60000]), "Forex": rng.choice([1.08, 150.0, 0.65])}.get(market, 100))
    n = 8640
    drift = np.where(np.arange(n) > n - 400, {"up": 0.0004, "down": -0.0004}.get(mode, 0.0), 0.0)
    r = rng.normal(0, 0.0012 if market == "Forex" else 0.0025, n) * (0.25 if market == "Forex" else 1) + drift
    close = base * np.exp(np.cumsum(r))
    op = np.r_[close[0], close[:-1]]
    hi = np.maximum(op, close) * (1 + np.abs(rng.normal(0, 0.0008, n)))
    lo = np.minimum(op, close) * (1 - np.abs(rng.normal(0, 0.0008, n)))
    vol = rng.integers(100, 5000, n).astype(float) * (0 if market == "Forex" else 1)
    end = pd.Timestamp.now(tz=TZ).tz_localize(None).floor("5min")
    d5 = pd.DataFrame(dict(open=op, high=hi, low=lo, close=close, volume=vol), index=pd.date_range(end=end, periods=n, freq="5min"))
    nd = 520
    rd = rng.normal(0.0003, 0.02 if market == "Crypto" else 0.005, nd)
    dc = close[-1] * np.exp(np.cumsum(rd) - rd.sum())
    dop = np.r_[dc[0], dc[:-1]]
    d1 = pd.DataFrame(dict(open=dop, high=np.maximum(dop, dc) * 1.004, low=np.minimum(dop, dc) * 0.996, close=dc,
                           volume=rng.integers(1e5, 1e6, nd).astype(float) * (0 if market == "Forex" else 1)),
                      index=pd.date_range(end=end.normalize(), periods=nd, freq="D"))
    f = {"1D": d1, "1h": candles_from(d5, "60min")}
    if style == "Intraday":
        f.update({"5m": d5, "15m": candles_from(d5, "15min"), "30m": candles_from(d5, "30min")})
    return f


# ---------- PSX frames
def psx_frames(sym, style, demo=False, min_turnover=0):
    """Returns (frames, reason_if_skipped). Intraday: PSX ticks, else Yahoo .KA 5m history, else DAILY history (previous days)."""
    if not demo:
        try:
            fr = tv_frames(sym, style)
            if len(fr["1D"]) >= MIN_BARS["1D"] and (style == "Swing" or len(fr.get("5m", [])) >= MIN_BARS["5m"]):
                return fr, None
        except Exception as e:
            TICK_ERR.setdefault("tv", f"{sym}: TradingView {str(e)[:90]}")
    if style == "Swing":
        d = load_demo(sym)[0] if demo else load_daily(sym)
        if d is None or len(d) < MIN_BARS["1D"]:
            return None, "no daily data"
        return {"1D": d}, None
    frames, raw = {}, fetch_ticks(sym, demo)
    if raw is not None and len(raw):
        try:
            for tf, rule in (("5m", "5min"), ("15m", "15min"), ("30m", "30min"), ("1h", "60min")):
                frames[tf] = candles_from(raw, rule)
        except Exception:
            frames = {}
    if not frames and not demo:                                   # backup source: Yahoo (not every PSX stock exists there)
        try:
            y = yf_frames([sym + ".KA"], "Intraday")[sym + ".KA"]
            frames = {k: v for k, v in y.items() if k != "1D"}
        except Exception:
            frames = {}
    if frames and len(frames.get("5m", [])) >= MIN_BARS["5m"]:
        c5 = frames["5m"]
        day = np.asarray(c5.index.date)
        if c5.volume.sum() > 0 and float((c5.close * c5.volume)[day == day[-1]].sum()) < min_turnover:
            return None, "illiquid"
        return frames, None
    d = load_demo(sym)[0] if demo else load_daily(sym)             # market closed / feed empty: use previous days (daily candles)
    if d is not None and len(d) >= MIN_BARS["1D"]:
        return {"1D": d, "_daily_only": True}, None
    return None, "no intraday data"


# ---------- news (stock / sector / market / macro / world)
_NEWS_CACHE = {}


def _rss_cached(q, limit=10, ttl=600):
    hit = _NEWS_CACHE.get(q)
    if hit and time.time() - hit[0] < ttl:
        return hit[1]
    items = _rss(q, limit)
    _NEWS_CACHE[q] = (time.time(), items)
    return items


def news_queries(market, sym, name=None, sector_q=None):
    if market == "PSX":
        name = name or NAMES.get(sym)
        sec = sector_q or next((q for syms, q in SECTORS.values() if sym in syms.split()), "Pakistan stock market sector when:5d")
        return dict(asset=([f'"{name}" when:7d'] if name else []) + [f'"{sym}" PSX when:7d'], sector=[sec],
                    market=['KSE-100 OR "Pakistan Stock Exchange" when:3d'],
                    macro=['State Bank of Pakistan OR IMF Pakistan OR Pakistan budget when:5d'],
                    world=['global markets OR oil prices OR Federal Reserve when:3d'])
    if market == "Crypto":
        nm = COIN_NAMES.get(sym, sym)
        return dict(asset=[f"{nm} crypto when:3d"], sector=["altcoins OR DeFi OR crypto exchange when:3d"],
                    market=["cryptocurrency market OR Bitcoin ETF OR crypto regulation when:3d"],
                    macro=["Federal Reserve OR inflation OR interest rates when:3d"], world=["geopolitics OR global markets when:3d"])
    pair = sym.replace("/", "")
    parts = [pair[:3], pair[3:6]] if len(pair) == 6 else [pair]
    if pair in ("USOIL",):
        parts = ["USOIL"]
    return dict(asset=[f"{CCY.get(p, p)} when:3d" for p in parts], sector=["forex market dollar index when:2d"],
                market=["currency markets OR dollar index when:2d"],
                macro=["central bank interest rate decision OR NFP OR CPI when:3d"], world=["geopolitics OR oil prices when:3d"])


def get_news_bundle(market, sym, name=None, asset=True, sector_q=None):
    """Headlines in 5 layers: asset, sector, market, macro (economy), world. Scores are keyword-based."""
    qs = news_queries(market, sym, name, sector_q)
    if not asset:
        qs.pop("asset"), qs.pop("sector")
    errs, groups = [], {}

    def run(g):
        seen, items = set(), []
        for q in qs[g]:
            try:
                for it in _rss_cached(q):
                    if it["title"] not in seen:
                        seen.add(it["title"]); items.append(it)
            except Exception as e:
                errs.append(str(e)[:80])
        items.sort(key=lambda i: i["age"])
        return g, items

    with _TPE(max_workers=5) as ex:
        for g, items in ex.map(run, list(qs)):
            groups[g] = items[:6]
    if asset and market == "PSX":                                   # keep PSX asset headlines that really mention the stock
        nm = (name or NAMES.get(sym) or "").lower().split()[:2]
        pat = re.compile(r"\b" + re.escape(sym) + r"\b", re.I)
        groups["asset"] = [i for i in groups["asset"] if pat.search(i["title"]) or (nm and all(k in i["title"].lower() for k in nm))]
    allitems = [i for g in groups.values() for i in g]
    scores = {g: _agg(v) for g, v in groups.items()}
    flags, seen = [], set()
    for g in ("asset", "sector", "market", "macro", "world"):
        for i in groups.get(g, []):
            m = EVENT_RE.search(i["title"])
            if m and i["age"] <= 2.0 and i["title"] not in seen:
                seen.add(i["title"]); flags.append(dict(word=m.group(0).lower(), title=i["title"], src=i["src"], age=i["age"], group=g))
    err = errs[0] if errs and not allitems else None
    return dict(groups=groups, scores=scores, flags=flags[:5], err=err)


def demo_news_bundle():
    S = lambda t, a: dict(title=t, src="Demo Wire", age=a, s=head_score(t))
    g = dict(asset=[S("Company reports record profit and higher dividend", 0.5), S("Regulator probe raises concern over delay", 3.0)],
             sector=[S("Sector rallies on strong demand", 1.0)], market=[S("Index rallies as inflation eases", 0.3)],
             macro=[S("Central bank holds interest rate steady", 1.0)], world=[S("Oil prices fall on supply concern", 0.8)])
    flags = [dict(word="dividend", title=g["asset"][0]["title"], src="Demo Wire", age=0.5, group="asset")]
    return dict(groups=g, scores={k: _agg(v) for k, v in g.items()}, flags=flags, err=None)


def apply_news(opp, nb):
    """Adjust rank by news mood (asset > sector/market/macro/world). Never flips the technical direction, only confidence."""
    if not nb or nb.get("err") or not opp:
        return opp
    sc = nb["scores"]
    has_asset = bool(nb["groups"].get("asset"))
    comb = (0.55 * sc.get("asset", 0) + 0.15 * sc.get("sector", 0) + 0.15 * sc.get("market", 0) + 0.15 * sc.get("world", 0)) if has_asset \
        else (0.4 * sc.get("sector", 0) + 0.3 * sc.get("market", 0) + 0.3 * sc.get("world", 0))
    side = opp["side"] or 1
    adj = float(np.clip(side * comb * 0.12, -10, 8))
    if nb["flags"]:
        adj -= 3
    opp["news"], opp["news_comb"], opp["news_adj"], opp["flags"] = nb, float(comb), adj, nb["flags"]
    opp["rank"] = float(np.clip(opp["rank"] + adj, 0, 100))
    opp["grade"] = grade_of(opp["rank"])
    lab, _ = news_label(comb)
    opp["news_note"] = ("News mood agrees with the trade." if side * comb >= 25 else
                        "NEWS CONFLICTS with the trade direction: wait for confirmation or cut size." if side * comb <= -25 else
                        "News is mixed / neutral.")
    opp["news_label"] = lab
    return opp


# ------------------------------------------------------------------ PREDICTED CANDLES (analog + recency-weighted simulation)
def _step_label(m):
    return "1D" if m >= 1440 else "1h" if m == 60 else f"{int(m)}m"


def sim_step_for(hold_min):
    """Candle size used to draw the prediction when only daily data exists."""
    return 5 if hold_min <= 60 else 15 if hold_min <= 240 else 30 if hold_min <= 480 else 60


def _next_bd(t):
    t = t + pd.Timedelta(days=1)
    while t.weekday() >= 5:
        t += pd.Timedelta(days=1)
    return t


def future_index(start, step, bars, market, daily=False):
    out, t = [], pd.Timestamp(start)
    for _ in range(bars):
        if daily:
            t = t + pd.Timedelta(days=1)
            while market != "Crypto" and t.weekday() >= 5:
                t += pd.Timedelta(days=1)
        else:
            t = t + pd.Timedelta(minutes=step)
            if market == "PSX":
                op = t.normalize() + pd.Timedelta(hours=9, minutes=15)
                cl = t.normalize() + pd.Timedelta(hours=15, minutes=30)
                if t > cl or t.weekday() >= 5:
                    t = (_next_bd(t.normalize()) if t.weekday() < 5 else _next_bd(t.normalize() - pd.Timedelta(days=0))) + pd.Timedelta(hours=9, minutes=15 + step)
                elif t <= op:
                    t = op + pd.Timedelta(minutes=step)
            elif market == "Forex" and t.weekday() >= 5:
                t = _next_bd(t.normalize()) if t.weekday() == 6 else _next_bd(t.normalize() + pd.Timedelta(days=1))
        out.append(t)
    return pd.DatetimeIndex(out)


def _ewma_sigma(r, lam=0.94):
    """Causal EWMA volatility: sig_t is known BEFORE seeing r[t]. Returns (sig_t array, sigma_now)."""
    v = float(np.var(r[:30])) + 1e-12 if len(r) > 30 else float(np.var(r)) + 1e-12
    out = np.empty(len(r))
    for i, x in enumerate(r):
        out[i] = v
        v = lam * v + (1 - lam) * x * x
    return np.sqrt(out), float(np.sqrt(v))


def _ml_features(d, step):
    c, h, l, o = (d[k].values.astype(float) for k in ("close", "high", "low", "open"))
    v = d.volume.values.astype(float)
    n = len(c)
    lr = np.r_[0.0, np.diff(np.log(c))]
    sig = pd.Series(lr).rolling(20).std().bfill().values + 1e-9
    ret = lambda k: np.r_[np.zeros(k), np.log(c[k:] / c[:-k])]
    rng_ = h - l + 1e-12
    dl = pd.Series(c).diff()
    up, dn = dl.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean(), (-dl.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rsi = (100 - 100 / (1 + up / (dn + 1e-12))).fillna(50).values
    e20, e50 = pd.Series(c).ewm(span=20, adjust=False).mean().values, pd.Series(c).ewm(span=50, adjust=False).mean().values
    hh, ll = pd.Series(h).rolling(20).max().bfill().values, pd.Series(l).rolling(20).min().bfill().values
    f = [ret(1) / sig, ret(3) / sig / np.sqrt(3), ret(5) / sig / np.sqrt(5), ret(10) / sig / np.sqrt(10), ret(20) / sig / np.sqrt(20),
         np.log((pd.Series(lr).rolling(5).std().bfill().values + 1e-9) / sig), (rsi - 50) / 25,
         (c / e20 - 1) / sig, (e20 / e50 - 1) / sig, (c - o) / rng_, (h - np.maximum(o, c)) / rng_, (np.minimum(o, c) - l) / rng_,
         (c - ll) / (hh - ll + 1e-12) - 0.5]
    if v.sum() > 0:
        f.append(np.log((v + 1) / (pd.Series(v).rolling(20).mean().bfill().values + 1)))
    if step < 1440:
        mod = (d.index.hour * 60 + d.index.minute).values / 1440 * 2 * np.pi
        f += [np.sin(mod), np.cos(mod)]
    else:
        f.append((d.index.dayofweek.values - 2) / 2)
    return np.clip(np.nan_to_num(np.column_stack(f)), -5, 5)


def _logit_fit(X, y, l2=5.0, it=8):
    A = np.c_[np.ones(len(X)), X]
    b = np.zeros(A.shape[1])
    reg = l2 * np.eye(A.shape[1]); reg[0, 0] = 0
    for _ in range(it):
        p = 1 / (1 + np.exp(-np.clip(A @ b, -30, 30)))
        g = A.T @ (p - y) + reg @ b
        Hm = (A * (p * (1 - p))[:, None]).T @ A + reg + 1e-6 * np.eye(A.shape[1])
        b -= np.linalg.solve(Hm, g)
    return b


def _logit_pred(b, X):
    return 1 / (1 + np.exp(-np.clip(np.c_[np.ones(len(X)), X] @ b, -30, 30)))


def _auc(y, p):
    if y.min() == y.max():
        return 0.5
    rk = pd.Series(p).rank().values
    n1, n0 = y.sum(), len(y) - y.sum()
    return float((rk[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def ml_direction(d, H, step, max_rows=6000):
    """Regularised logistic model of 'will price be higher in H candles', checked WALK-FORWARD on this symbol's own past
    (4 expanding folds, purged by H candles, so the test never sees its own future). Returns probability + honest skill numbers."""
    X = _ml_features(d.iloc[-max_rows:], step)
    c = d.close.values[-max_rows:].astype(float)
    n = len(c)
    m = n - H
    if m < 250:
        return None
    y = (c[H:] / c[:-H] - 1 > 0).astype(float)                 # label for rows 0..m-1
    Xl = X[:m]
    start = int(m * 0.5)
    bounds = np.linspace(start, m, 5).astype(int)
    oy, op, base = [], [], []
    for a, b in zip(bounds[:-1], bounds[1:]):
        tr = slice(0, max(0, a - H))
        if a - H < 150:
            continue
        mu, sd = Xl[tr].mean(0), Xl[tr].std(0) + 1e-9
        w = _logit_fit((Xl[tr] - mu) / sd, y[tr])
        op.append(_logit_pred(w, (Xl[a:b] - mu) / sd)); oy.append(y[a:b]); base.append(np.full(b - a, y[tr].mean()))
    if not oy:
        return None
    oy, op = np.concatenate(oy), np.concatenate(op)
    auc = _auc(oy, op)
    acc = float(((op > 0.5) == (oy > 0.5)).mean())
    maj = float(max(oy.mean(), 1 - oy.mean()))
    mu, sd = Xl.mean(0), Xl.std(0) + 1e-9
    w = _logit_fit((Xl - mu) / sd, y)
    p_raw = float(_logit_pred(w, ((X[-1:] - mu) / sd))[0])
    return dict(p_raw=p_raw, auc=auc, acc=acc, base=maj, n_oos=int(len(oy)))


def forecast_candles(d, tf, horizon_min, market, sim_step=None, score=0.0, n_paths=400, plan=None):
    """Predict the next candles for the holding horizon.
    1) VOLATILITY: today's EWMA volatility of THIS symbol (recent days count most) sets how far price can move.
    2) SHAPE: filtered historical simulation: past standardised moves (look-alike situations + block bootstrap), so tails and bursts are realistic.
    3) DIRECTION: a walk-forward-checked logistic model. Its probability is pulled toward 50% unless it proved skill out-of-sample.
    If only daily candles exist and the horizon is intraday, daily volatility is scaled down to finer candles (PSX open/close are more volatile)."""
    from statistics import NormalDist
    close = d.close.values.astype(float)
    native = TFS[tf][2] or SESSION_MIN[market]
    scaled = bool(sim_step) and tf == "1D"
    step = sim_step if scaled else native
    bpd = SESSION_MIN[market] / step
    bars = int(np.clip(round(horizon_min / step), 3, 150))
    H = 1 if scaled else bars
    r = np.diff(np.log(close))
    r = r[np.isfinite(r)]
    n = len(r)
    if n < 60 or n < H + 40:
        return None
    sig_t, sig_now = _ewma_sigma(r)
    sig = 0.7 * sig_now + 0.3 * float(r.std())
    z = np.clip(r / sig_t, -6, 6)
    rng = np.random.default_rng(zlib.crc32(f"{n}{close[-1]:.8f}{tf}{bars}".encode()))
    # ---- direction
    ml = ml_direction(d, H, step)
    skill = float(np.clip((ml["auc"] - 0.5) / 0.08, 0, 1)) if ml else 0.0
    p_ml = 0.5 + (ml["p_raw"] - 0.5) * skill if ml else 0.5
    p_fin = float(np.clip(p_ml + 0.03 * score / 100.0, 0.35, 0.65))
    ppf = NormalDist().inv_cdf(p_fin)
    # ---- timestamps first (PSX open/close volatility profile)
    last_ts = d.index[-1]
    now = pd.Timestamp.now(tz=TZ).tz_localize(None).floor(f"{max(1, int(step))}min") if step < 1440 else last_ts
    start = max(last_ts, now) if step < 1440 and not scaled and (now - last_ts) < pd.Timedelta(days=1) else (now if scaled else last_ts)
    fidx = future_index(start, step, bars, market, daily=(step >= 1440))
    last = close[-1]
    if scaled:
        sb = sig / np.sqrt(bpd)
        prof = np.ones(bars)
        if market == "PSX":
            mm = np.asarray((fidx - (fidx.normalize() + pd.Timedelta(hours=9, minutes=15))).total_seconds() / 60, dtype=float)
            prof = 1 + 0.9 * np.exp(-np.clip(mm, 0, None) / 25) + 0.6 * np.exp(-np.clip(375 - mm, 0, None) / 25)
            prof = prof / prof.mean()
        noise = rng.standard_t(4, (n_paths, bars)) / np.sqrt(2) * (sb * np.sqrt(prof))
        mu_bar = sig * ppf / bpd
        P = np.cumsum(noise - noise.mean(0) + mu_bar, axis=1)
        n_an = 0
    else:
        w = 0.5 ** ((n - 1 - np.arange(n)) / float(np.clip(n / 6, 10, 120)))
        L = int(min(20, max(8, n // 10)))
        win = np.lib.stride_tricks.sliding_window_view(z, L)
        zc = z[-L:] - z[-L:].mean()
        zz = win - win.mean(1, keepdims=True)
        sim = (zz @ zc) / (np.sqrt((zz ** 2).sum(1) * (zc ** 2).sum()) + 1e-12)
        idx = np.arange(0, n - L - H + 1)
        cs = np.r_[0.0, np.cumsum(z)]
        out = cs[idx[:, None] + L + np.arange(1, H + 1)] - cs[idx + L][:, None]
        a = np.clip(sim[idx], 0, None) ** 2 * w[idx + L - 1]
        top = np.argsort(-a)[:80]
        n_an = int(len(top))
        parts = []
        if a[top].sum() > 0:
            parts.append(out[rng.choice(top, size=200, p=a[top] / a[top].sum())])
        pw_ = w[:n - 3] / w[:n - 3].sum()
        bs = np.empty((200, H))
        for k in range(200):
            seq = []
            while len(seq) < H:
                s0 = rng.choice(n - 3, p=pw_)
                seq.extend(z[s0:s0 + 4])
            bs[k] = np.cumsum(seq[:H])
        Z = np.vstack(parts + [bs])
        Z = Z - Z.mean(0)                                          # remove historical drift; direction comes from step 3 only
        sdh = float((sig * Z[:, -1]).std())
        P = sig * Z + (sdh * ppf) * (np.arange(1, H + 1) / H)
    price = last * np.exp(P)
    q = {k: np.quantile(price, v, axis=0) for k, v in (("q10", .10), ("q25", .25), ("q50", .50), ("q75", .75), ("q90", .90))}
    fin = price[:, -1]
    pp = None
    if plan:                                                       # same paths: which comes first, target or stop?
        sd = plan["side"]
        first = lambda m_: np.where(m_.any(1), m_.argmax(1), np.inf)
        if sd > 0:
            f1, f2, fs = first(price >= plan["t1"]), first(price >= plan["t2"]), first(price <= plan["sl"])
        else:
            f1, f2, fs = first(price <= plan["t1"]), first(price <= plan["t2"]), first(price >= plan["sl"])
        p1, p2, ps_ = float(((f1 < fs) & np.isfinite(f1)).mean()), float(((f2 < fs) & np.isfinite(f2)).mean()), float(((fs < f1) & np.isfinite(fs)).mean())
        pp = dict(p_t1=p1, p_t2=p2, p_sl=ps_, p_none=max(0.0, 1 - p1 - ps_), exp=float(plan.get("tm", 1.5) * p1 - ps_))
    # ---- one realistic (jagged) scenario: close to the median outcome, typical roughness
    dist = np.abs(np.log(fin / q["q50"][-1]))
    cand = np.argsort(dist)[:30]
    rough = np.abs(np.diff(np.log(price[cand]), axis=1, prepend=np.log(last))).mean(1)
    pick = cand[int(np.argmin(np.abs(rough - np.median(rough))))]
    tp = price[pick]
    opn = np.r_[last, tp[:-1]]
    atr0 = float(d.atr.iloc[-1]) if "atr" in d.columns else float((d.high - d.low).ewm(span=14, adjust=False).mean().iloc[-1])
    wk = 0.35 * atr0 / (np.sqrt(bpd) if scaled else 1.0)
    ohlc = pd.DataFrame(dict(open=opn, high=np.maximum(opn, tp) + np.abs(rng.normal(0, wk, bars)),
                             low=np.minimum(opn, tp) - np.abs(rng.normal(0, wk, bars)), close=tp), index=fidx)
    return dict(tf=tf, label=_step_label(step), step=step, bars=bars, scaled=scaled, ohlc=ohlc, last=last, n_analogs=n_an, history=n,
                pu=float((fin > last).mean() * 100), med=float(100 * (q["q50"][-1] / last - 1)), lo=float(q["q25"][-1]), hi=float(q["q75"][-1]),
                lo90=float(q["q10"][-1]), hi90=float(q["q90"][-1]), ml=ml, skill=skill, p_fin=p_fin, sigma=sig, plan_prob=pp, **q)


def forecast_proof(d, tf, horizon_min, market, n_tests=60):
    """Back-test the forecaster on this symbol's own past: at ~60 earlier moments it only sees data up to then, predicts the next horizon,
    and we compare with what REALLY happened. Reports band hit-rates, direction accuracy and Brier score."""
    native = TFS[tf][2] or SESSION_MIN[market]
    H = int(np.clip(round(horizon_min / native), 3, 150)) if tf != "1D" else int(np.clip(round(horizon_min / SESSION_MIN[market]), 1, 150))
    hm = H * native if tf != "1D" else H * SESSION_MIN[market]
    n = len(d)
    lo_t, hi_t = max(300, n // 3), n - H - 1
    if hi_t - lo_t < 20:
        return None
    rows = []
    for t in np.linspace(lo_t, hi_t, n_tests).astype(int):
        sub = d.iloc[:t + 1]
        fc = forecast_candles(sub, tf, hm, market, None, 0.0, n_paths=150)
        if not fc:
            continue
        act, last = float(d.close.iloc[t + H]), float(sub.close.iloc[-1])
        if fc["bars"] != H and tf != "1D":
            continue
        rows.append(dict(in50=fc["lo"] <= act <= fc["hi"], in80=fc["lo90"] <= act <= fc["hi90"], up=act > last, pu=fc["pu"] / 100,
                         hit_dir=(fc["pu"] > 50) == (act > last)))
    k = len(rows)
    if k < 15:
        return None
    df = pd.DataFrame(rows)
    brier = float(((df.pu - df.up.astype(float)) ** 2).mean())
    base_p = float(df.up.mean())
    return dict(n=k, horizon=H, label=_step_label(native if tf != "1D" else 1440), cov50=float(df.in50.mean()), cov80=float(df.in80.mean()),
                dir_acc=float(df.hit_dir.mean()), up_rate=base_p, brier=brier, brier_base=float(((base_p - df.up.astype(float)) ** 2).mean()),
                se50=float(np.sqrt(.25 / k)), se80=float(np.sqrt(.16 / k)), se_dir=float(np.sqrt(.25 / k)))


def draw_forecast(sym, hist, fc, dec=2, fig_only=True, plan=None):
    """Last candles + predicted candles with 50% and 80% probability bands."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    bg, up, dn = "#0e1117", "#22c55e", "#ef4444"
    fig, ax = plt.subplots(figsize=(11, 5.2), facecolor=bg)
    ax.set_facecolor(bg)
    m = 0
    if not fc["scaled"]:
        h = hist.iloc[-50:]
        m = len(h)
        for i, (_, rw) in enumerate(h.iterrows()):
            col = up if rw.close >= rw.open else dn
            ax.plot([i, i], [rw.low, rw.high], color=col, lw=1)
            ax.add_patch(Rectangle((i - .3, min(rw.open, rw.close)), .6, max(abs(rw.close - rw.open), 1e-12), color=col))
        xt = list(range(0, m, max(1, m // 4)))
        lab = [f"{h.index[i]:%d %b %H:%M}" if fc["step"] < 1440 else f"{h.index[i]:%d %b}" for i in xt]
    else:
        pr = hist.iloc[-2:-1] if len(hist) > 1 else hist
        for nm, v, col in (("Prev high", pr.high.iloc[-1], "#94a3b8"), ("Prev low", pr.low.iloc[-1], "#94a3b8"), ("Prev close", pr.close.iloc[-1], "#60a5fa")):
            ax.axhline(v, color=col, lw=.8, ls="--")
            ax.text(0, v, f" {nm} {v:.{dec}f}", color=col, fontsize=7, va="bottom")
        xt, lab = [], []
    o = fc["ohlc"]
    xs = np.arange(m, m + len(o))
    ax.fill_between(np.r_[m - 1, xs], np.r_[fc["last"], fc["q10"]], np.r_[fc["last"], fc["q90"]], color="#a78bfa", alpha=.12, label="80% range")
    ax.fill_between(np.r_[m - 1, xs], np.r_[fc["last"], fc["q25"]], np.r_[fc["last"], fc["q75"]], color="#a78bfa", alpha=.25, label="50% range")
    for x, (_, rw) in zip(xs, o.iterrows()):
        col = up if rw.close >= rw.open else dn
        ax.plot([x, x], [rw.low, rw.high], color=col, lw=1, alpha=.7)
        ax.add_patch(Rectangle((x - .3, min(rw.open, rw.close)), .6, max(abs(rw.close - rw.open), 1e-12), facecolor=col, edgecolor="#e5e7eb", alpha=.55, ls="--", lw=.6))
    ax.plot(np.r_[m - 1, xs], np.r_[fc["last"], fc["q50"]], color="#e5e7eb", lw=1.4, label="median path")
    if plan:
        for nm_, v_, col_ in (("Entry", plan["entry"], "#60a5fa"), ("Stop", plan["sl"], "#ef4444"), ("T1", plan["t1"], "#22c55e"), ("T2", plan["t2"], "#16a34a")):
            ax.axhline(v_, color=col_, lw=1, ls="-.", alpha=.9)
            ax.text(m + len(o) - .5, v_, f" {nm_} {v_:.{dec}f}", color=col_, fontsize=8, va="bottom", ha="right")
    ax.axvline(m - .5, color="#64748b", ls=":", lw=1)
    ax.text(m + len(o) / 2, ax.get_ylim()[1], "PREDICTED: one typical scenario + probability bands", color="#c4b5fd", ha="center", va="top", fontsize=9, fontweight="bold")
    step_x = max(1, len(o) // 2)
    xt = [x for x in xt if x < m - 2 or fc['scaled']]
    xt += [int(x) for x in xs[::step_x]]
    lab = lab[:len([x for x in xt if x < m])] + [f"{t:%d %b %H:%M}" if fc["step"] < 1440 else f"{t:%d %b}" for t in o.index[::step_x]]
    ax.set_xticks(xt)
    ax.set_xticklabels(lab, color="#94a3b8", fontsize=8)
    ax.tick_params(colors="#94a3b8")
    for sp in ax.spines.values():
        sp.set_color("#2a303b")
    ax.grid(color="#1f2430", lw=.5)
    ax.set_title(f"{sym}  |  next {fc['bars']} x {fc['label']} candles  |  chance up {fc['pu']:.0f}%  |  median {fc['med']:+.2f}%", color="#e5e7eb", fontsize=11)
    ax.legend(facecolor=bg, edgecolor="#2a303b", labelcolor="#cbd5e1", fontsize=8, loc="upper left")
    fig.tight_layout()
    return fig


# ---------- opportunity scoring
def grade_of(rank):
    return "A" if rank >= 70 else "B" if rank >= 58 else "C"


def dir_name(market, side):
    return "BUY" if side > 0 else ("EXIT / AVOID" if market in LONG_ONLY else "SELL (short)") if side < 0 else "NO TRADE"


def fmt_dur(m, market="PSX"):
    if m < 90:
        return f"~{m:.0f} min"
    if m < 2 * SESSION_MIN[market]:
        return f"~{m / 60:.1f} h"
    return f"~{m / SESSION_MIN[market]:.1f} days"


def tf_weights(style, hold_min, market):
    if style == "Intraday":
        return {"5m": .5, "15m": .3, "30m": .2} if hold_min <= 90 else {"15m": .5, "5m": .25, "30m": .25} if hold_min <= 180 \
            else {"30m": .5, "15m": .3, "5m": .2}
    return {"1h": .6, "1D": .4} if hold_min / SESSION_MIN[market] <= 2 else {"1D": .75, "1h": .25}


def fit_plan(p, side, hold_bars, nextday=False):
    """Fit stop + targets to the holding time: stop no wider than what price can cover (reach/1.2), T1 = 1.5R capped at reach.
    nextday=True: intraday plan for the next session built from DAILY candles (stop ~0.5 daily range, T1 1.5R, T2 2.5R)."""
    a, e = p["atr"], p["entry"]
    if nextday:
        r = max(0.4 * a, min(p["risk"], 0.5 * a))
        return dict(entry=e, sl=e - side * r, risk=r, atr=a, t1=e + side * 1.5 * r, t2=e + side * 2.5 * r, tm=1.5), True
    reach = 0.7 * a * np.sqrt(hold_bars)
    r = max(a, min(p["risk"], reach / 1.2))
    d1 = min(1.5 * r, reach)
    adapted = r < p["risk"] - 1e-12 or d1 < 1.5 * r - 1e-12
    q = dict(entry=e, sl=e - side * r, risk=r, atr=a, t1=e + side * d1, t2=e + side * (2.5 * r if d1 >= 1.5 * r else min(2.5 * r, 1.6 * d1)), tm=d1 / r)
    return q, adapted


def backtest_plan(d, sc, side, H, hold_bars, nextday=False):
    """Past signals of the same kind: did T1 hit before SL within H bars (same fitted plan rules)?"""
    idx = np.where(sc.values >= THR)[0] if side > 0 else np.where(sc.values <= -THR)[0]
    prev, hi, lo = set(idx), d.high.values, d.low.values
    w = l = t = 0
    for i in idx:
        if i < 30 or (i - 1) in prev or i + H >= len(d):
            continue
        p, _ = fit_plan(make_plan(d, i, side), side, hold_bars, nextday)
        res = "t"
        for j in range(i + 1, i + 1 + H):
            if side > 0:
                if lo[j] <= p["sl"]: res = "l"; break
                if hi[j] >= p["t1"]: res = "w"; break
            else:
                if hi[j] >= p["sl"]: res = "l"; break
                if lo[j] <= p["t1"]: res = "w"; break
        w += res == "w"; l += res == "l"; t += res == "t"
    return dict(n=w + l + t, w=w, l=l, t=t)


def pattern_points(chart):
    pts = 0.0
    for n, b, note in chart:
        if n.startswith("20-bar") or b == "neutral":
            continue
        pts += (10 if "CONFIRMED" in note else 5) * (1 if b == "bull" else -1)
    return pts


def build_opportunity(sym, market, results, style, hold_min, demo=False, nextday=False):
    """Turns analysed timeframes into ONE trade idea sized to the user's holding time, with a rank score (0-100)."""
    by = {r["tf"]: r for r in results}
    w = {k: v for k, v in tf_weights(style, hold_min, market).items() if k in by}
    if not w:                                                       # fall back to whatever exists
        w = {r["tf"]: 1.0 for r in results if r["kind"] == ("Intraday" if style == "Intraday" else "Swing")} or {results[-1]["tf"]: 1.0}
    pri = by[max(w, key=w.get)]
    d, px = pri["d"], float(pri["d"].close.iloc[-1])
    base = sum(w[k] * by[k]["score"] for k in w) / sum(w.values())
    bonus, setups, info = pattern_points(pri["chart"]), [], {}
    if market == "PSX" and style == "Intraday" and "5m" in by:
        try:
            setups, info = setups_5m(by["5m"]["d"])
            bonus += sum(p for _, p, _ in setups)
        except Exception:
            pass
    if style == "Intraday" and "1D" in by:
        bonus += float(np.clip(0.1 * by["1D"]["score"], -8, 8))
    final = float(np.clip(base + bonus, -100, 100))
    side = 1 if final >= 30 else -1 if final <= -30 else 0
    tf_min = TFS[pri["tf"]][2] or SESSION_MIN[market]
    hold_bars = max(1.0, hold_min / tf_min)
    opp = dict(sym=sym, market=market, style=style, hold_min=hold_min, tf=pri["tf"], side=side, final=final, px=px, dec=decimals(px),
               results=results, pri=pri, setups=setups, info=info, rank=0.0, grade="C", valid=False, why_not=[], plan=None, bt=None,
               checks=[], n_ok=0, news=None, news_adj=0.0, news_note="", flags=[], warn=[], last_ts=d.index[-1], note="")
    ctxw = dict(w, **({"1h": .15, "1D": .25} if style == "Intraday" else {}))
    ctxw = {k: v for k, v in ctxw.items() if k in by}
    align = (sum(v for k, v in ctxw.items() if side and np.sign(by[k]["score"]) == side and abs(by[k]["score"]) >= 10) / sum(ctxw.values())) if side else 0.0
    opp["align"] = align
    opp["chart_r"] = dict(pri, side=side, score=final)
    if "1D" in by:
        x1 = by["1D"]["d"].iloc[-1]
        opp["daily"] = "Up" if x1.close > x1.ema20 > x1.ema50 else "Down" if x1.close < x1.ema20 < x1.ema50 else "Mixed"
    else:
        opp["daily"] = None
    if not side:
        opp["why_not"] = ["combined score between -30 and +30: no clear edge"]
        return opp
    p0 = make_plan(d, len(d) - 1, side)
    if not (p0["risk"] > 0 and p0["atr"] > 0):
        opp["why_not"] = ["could not size a stop loss"]
        return opp
    p, adapted = fit_plan(p0, side, hold_bars, nextday)
    a, tm = p["atr"], p["tm"]
    opp["plan"] = p
    opp["t1_min"] = max(1.0, (abs(p["t1"] - p["entry"]) / (0.7 * a)) ** 2) * tf_min
    opp["t2_min"] = max(1.0, (abs(p["t2"] - p["entry"]) / (0.7 * a)) ** 2) * tf_min
    if nextday:
        opp["t1_min"], opp["t2_min"] = SESSION_MIN[market] * 0.4, SESSION_MIN[market] * 0.8
    if adapted:
        opp["note"] = ("Next-session plan from the daily chart: tight stop (half the daily range), confirm the entry after the open." if nextday
                       else "Stop and targets were fitted to your holding time (tighter stop, nearer target).")
    if tm < 1.0:
        opp["why_not"].append(f"holding time is too short for a sensible stop (reward only {tm:.1f}x risk)")
    H = 1 if nextday else int(np.clip(round(hold_bars), 3, 300))
    bt = backtest_plan(d, pri["sc"], side, H, hold_bars, nextday)
    n = bt["n"]
    pw, pl = (bt["w"] + 2.28) / (n + 6), (bt["l"] + 2.7) / (n + 6)    # shrink small samples toward a 38% / 45% prior
    exp = tm * pw - pl
    bt.update(pw=pw, pl=pl, exp=exp, H=H)
    opp["bt"] = bt
    # ---- checks
    x, vw = d.iloc[-1], d.iloc[-1].vwap
    vol_ok = d.volume.iloc[-60:].mean() <= 0 or d.volume.iloc[-3:].mean() >= d.volume.iloc[-60:].mean()
    brk = any(("breakout" in n_.lower() or "breakdown" in n_.lower() or "CONFIRMED" in nt) for n_, _, nt in pri["chart"])
    lv = [lv_ for lv_, _ in pri["sr"]["levels"]]
    block = [v for v in lv if (v > px and v < p["t1"])] if side > 0 else [v for v in lv if (v < px and v > p["t1"])]
    atr_pct = 100 * a / px
    opp["checks"] = [
        ("Combined score 40+", abs(final) >= 40), ("Higher timeframes agree", align >= 0.6),
        ("Right side of VWAP", True if pd.isna(vw) else (px > vw if side > 0 else px < vw)),
        ("RSI not stretched", 40 <= x.rsi <= 75 if side > 0 else 25 <= x.rsi <= 60),
        ("Trend strength or breakout", x.adx >= 18 or brk), ("Volume pickup", bool(vol_ok)),
        ("Clear path to T1", not block), ("Volatility OK", 0.02 <= atr_pct <= 12), ("Target fits holding time", tm >= 1.0)]
    opp["n_ok"] = sum(ok for _, ok in opp["checks"])
    if block:
        opp["warn"].append(f"{'resistance' if side > 0 else 'support'} {fp(min(block) if side > 0 else max(block))} sits before Target 1")
    if opp["daily"] and style == "Intraday" and ((side > 0 and opp["daily"] == "Down") or (side < 0 and opp["daily"] == "Up")):
        opp["warn"].append("trade is against the daily trend")
    s_strength = min(abs(final), 100) / 100
    s_prob = float(np.clip((pw - 0.2) / 0.5, 0, 1))
    s_exp = float(np.clip((exp + 0.3) / 1.0, 0, 1))
    opp["rank"] = 100 * (0.28 * s_strength + 0.20 * s_prob + 0.20 * s_exp + 0.17 * align + 0.15 * opp["n_ok"] / len(opp["checks"]))
    if market in LONG_ONLY and side < 0:
        opp["why_not"].append("bearish setup: shorting is impractical on PSX, treat as exit / avoid")
    if exp <= 0 and n >= 12:
        opp["why_not"].append("this setup lost money on this symbol's own history")
        opp["rank"] *= 0.7
    if n < 8:
        opp["warn"].append(f"only {n} similar past signals on this symbol: win-chance is a rough estimate")
        opp["rank"] = min(opp["rank"], 69.0)
    if opp["rank"] < 40:
        opp["why_not"].append("overall quality score too low")
    opp["valid"] = not opp["why_not"]
    opp["grade"] = grade_of(opp["rank"])
    if not demo:
        age = age_minutes(opp["last_ts"])
        lim = 45 if market == "PSX" else 90
        if style == "Intraday" and age and age > lim:
            opp["warn"].append(f"latest candle is {age / 60:.1f} h old: market looks closed, confirm at the next open")
    opp["chart_r"] = dict(pri, plan=p, side=side, score=final)
    return opp


def age_minutes(ts):
    try:
        ts = pd.Timestamp(ts)
        now = pd.Timestamp.now(tz=ts.tz) if ts.tzinfo else pd.Timestamp.now(tz=TZ).tz_localize(None)
        return (now - ts).total_seconds() / 60
    except Exception:
        return None


def analyse_frames(frames, extra=None):
    results, why = [], {}
    for tf in TFS:
        if tf not in frames:
            continue
        n = len(frames[tf])
        if n < MIN_BARS[tf]:
            why[tf] = f"only {n} candles (need {MIN_BARS[tf]})"
            continue
        try:
            results.append(analyse(tf, frames[tf], extra if TFS[tf][0] == "Intraday" or tf == "1h" else None))
        except Exception as e:
            why[tf] = f"analysis failed: {str(e)[:80]}"
    return results, why


# ------------------------------------------------------------------ FUNDAMENTAL ANALYSIS (PSX stocks, sectors, crypto, forex)
FUND_CANDS = {
    "name": ["description"], "sector": ["sector"], "industry": ["industry"], "close": ["close"], "mcap": ["market_cap_basic"], "volume": ["volume"],
    "pe": ["price_earnings_ttm"], "eps": ["earnings_per_share_basic_ttm", "earnings_per_share_diluted_ttm"],
    "eps_g": ["earnings_per_share_diluted_yoy_growth_ttm", "earnings_per_share_basic_yoy_growth_ttm", "earnings_per_share_diluted_yoy_growth_fy"],
    "rev_g": ["total_revenue_yoy_growth_ttm", "revenue_growth_ttm_yoy", "total_revenue_yoy_growth_fy"],
    "div": ["dividends_yield_current", "dividends_yield", "dividend_yield_recent"], "pb": ["price_book_fq", "price_book_ratio"],
    "de": ["debt_to_equity", "debt_to_equity_fq"], "roe": ["return_on_equity", "return_on_equity_fq"], "roa": ["return_on_assets", "return_on_assets_fq"],
    "nm": ["net_margin", "net_margin_ttm"], "gm": ["gross_margin", "gross_margin_ttm"], "om": ["operating_margin", "operating_margin_ttm"]}
TEXT_COLS = {"name", "sector", "industry"}
_FUND = dict(t=0.0, df=None, cols=None)
POLICY_RE = re.compile(r"\b(policy|policies|regulat\w*|duty|duties|tax\w*|levy|tariff\w*|subsid\w*|deregulat\w*|ban|circular debt|imf|budget|"
                       r"price (?:hike|cut|increase|decrease)|margins?|quota|licen[cs]e|nepra|ogra|sbp|fbr|cabinet|ecc)\b", re.I)
HAWK = re.compile(r"\b(hike|hikes|raise[sd]? (?:interest )?rates?|hawkish|tighten\w*|higher for longer|inflation (?:rises|jumps|accelerat\w*)|strong jobs)\b", re.I)
DOVE = re.compile(r"\b(cut|cuts|lower(?:s|ed)? (?:interest )?rates?|dovish|eas(?:e|es|ing)|stimulus|recession|weak jobs|inflation (?:falls|slows|cools))\b", re.I)


def _tv_post(columns, rng=(0, 1000), sort=None):
    import json
    payload = {"columns": columns, "range": list(rng)}
    if sort:
        payload["sort"] = sort
    req = urllib.request.Request("https://scanner.tradingview.com/pakistan/scan", data=json.dumps(payload).encode(),
                                 headers={"User-Agent": "Mozilla/5.0", "Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=25).read().decode("utf-8", "ignore"))


def fund_columns():
    """Find which TradingView field names exist (names differ between versions), once per session."""
    if _FUND["cols"]:
        return _FUND["cols"]

    def probe(item):
        metric, aliases = item
        for al in aliases:
            try:
                _tv_post(["name", al], (0, 1))
                return metric, al
            except Exception:
                continue
        return metric, None
    ok = {}
    with _TPE(max_workers=6) as ex:
        for m, al in ex.map(probe, FUND_CANDS.items()):
            if al:
                ok[m] = al
    if ok:
        _FUND["cols"] = ok
    return ok


def fund_universe(force=False):
    """One snapshot of every PSX stock: valuation, growth, profitability, sector. Cached 6 hours."""
    if _FUND["df"] is not None and not force and time.time() - _FUND["t"] < 6 * 3600:
        return _FUND["df"]
    cols = fund_columns()
    if not cols:
        raise ValueError("TradingView fundamentals are not reachable from this server")
    order = list(cols)
    sort = {"sortBy": cols["mcap"], "sortOrder": "desc"} if "mcap" in cols else None
    js = _tv_post(["name"] + [cols[m] for m in order], (0, 1000), sort)
    rows = {}
    for r in js.get("data", []):
        sym = r["s"].split(":")[-1]
        if re.fullmatch(r"[A-Z]{2,10}", sym):
            rows[sym] = dict(zip(order, r["d"][1:]))
    df = pd.DataFrame.from_dict(rows, orient="index")
    for c in df.columns:
        if c not in TEXT_COLS:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    if "sector" not in df:
        df["sector"] = "Unknown"
    df["sector"] = df["sector"].fillna("Unknown")
    if "industry" not in df:
        df["industry"] = ""
    _FUND.update(t=time.time(), df=df)
    return df


def demo_fund_df():
    rng = np.random.default_rng(5)
    secs = ["Energy Minerals", "Finance", "Non-Energy Minerals", "Process Industries", "Utilities"]
    n = 60
    syms = [f"{a}{b}" for a in "ABCDE" for b in "KLMNOPQRSTUV"][:n]
    df = pd.DataFrame(dict(name=[f"Company {s}" for s in syms], sector=rng.choice(secs, n), industry=["Oil Refining/Marketing" if i % 9 == 0 else "General" for i in range(n)],
                           close=rng.uniform(20, 400, n), mcap=rng.uniform(1e9, 5e11, n), volume=rng.uniform(1e5, 1e7, n), pe=rng.uniform(-3, 30, n),
                           eps=rng.uniform(-2, 40, n), eps_g=rng.uniform(-40, 80, n), rev_g=rng.uniform(-10, 40, n), div=rng.uniform(0, 14, n), pb=rng.uniform(.4, 4, n),
                           de=rng.uniform(.1, 3, n), roe=rng.uniform(-5, 35, n), roa=rng.uniform(-2, 15, n), nm=rng.uniform(-5, 30, n), gm=rng.uniform(5, 45, n),
                           om=rng.uniform(0, 35, n)), index=syms)
    return df


def _numtxt(x):
    if x is None:
        return np.nan
    t = str(x).strip().replace(",", "")
    if t in ("", "-", "--", "nan", "None"):
        return np.nan
    neg = t.startswith("(") and t.endswith(")")
    t = re.sub(r"[^0-9.\-eE]", "", t)
    try:
        v = float(t)
    except ValueError:
        return np.nan
    return -abs(v) if neg else v


def parse_fin_tables(tables):
    """Find annual EPS / profit / revenue rows in any tables whose columns contain years."""
    out = {}
    for t in tables:
        if t.shape[1] < 3:
            continue
        first = t.columns[0]
        yrs = {}
        for c in t.columns[1:]:
            m = re.search(r"((?:19|20)\d\d)", str(c))
            if m:
                yrs[c] = int(m.group(1))
        if len(yrs) < 2:
            continue
        for _, row in t.iterrows():
            lab = str(row[first]).lower()
            key = ("pe" if re.search(r"p/e|pe ratio|price.?to.?earn", lab) else "npm" if re.search(r"net profit margin|net margin", lab)
                   else "gpm" if re.search(r"gross profit margin|gross margin", lab) else "eps" if re.search(r"\beps\b|earnings? per share", lab) and "growth" not in lab else "profit" if re.search(r"profit after|net profit|net income|profit for the", lab)
                   else "revenue" if re.search(r"\bsales\b|revenue|turnover", lab) else None)
            if key and key not in out:
                out[key] = {yrs[c]: _numtxt(row[c]) for c in yrs}
    if not out:
        return None
    df = pd.DataFrame(out).sort_index()
    df.index.name = "year"
    return df.dropna(how="all")


def fund_history(sym):
    """Several years of EPS / net profit / sales. Tries Yahoo (.KA) then the PSX company page. Returns (DataFrame or None, source or reason)."""
    reasons = []
    try:
        import yfinance as yf
        inc = yf.Ticker(sym + ".KA").income_stmt
        if inc is not None and len(inc.columns):
            rows = {}
            for key, labs in (("eps", ("Diluted EPS", "Basic EPS")), ("profit", ("Net Income", "Net Income Common Stockholders")), ("revenue", ("Total Revenue", "Operating Revenue"))):
                for lab in labs:
                    if lab in inc.index:
                        rows[key] = {pd.Timestamp(c).year: float(v) for c, v in inc.loc[lab].items() if pd.notna(v)}
                        break
            if rows:
                return pd.DataFrame(rows).sort_index(), "Yahoo (annual statements)"
        reasons.append("Yahoo has no statements for this stock")
    except Exception as e:
        reasons.append(f"Yahoo: {str(e)[:60]}")
    try:
        import io
        req = urllib.request.Request(f"https://dps.psx.com.pk/company/{sym}", headers={"User-Agent": "Mozilla/5.0"})
        html = urllib.request.urlopen(req, timeout=20).read().decode("utf-8", "ignore")
        df = parse_fin_tables(pd.read_html(io.StringIO(html)))
        if df is not None:
            return df, "PSX company page"
        reasons.append("PSX page had no yearly tables")
    except Exception as e:
        reasons.append(f"PSX page: {str(e)[:60]}")
    return None, "; ".join(reasons)


def hist_stats(h, daily=None):
    """Growth, consistency and approximate historical P/E from yearly history."""
    if h is None or h.empty:
        return None
    h = h.copy()
    for k in ("eps", "profit", "revenue"):
        if k in h:
            prev = h[k].shift(1)
            h[k + "_g"] = (h[k] - prev) / prev.abs().replace(0, np.nan) * 100
    base = "eps" if "eps" in h and h["eps"].notna().sum() >= 2 else "profit" if "profit" in h and h["profit"].notna().sum() >= 2 else None
    st_ = dict(table=h, base=base, cagr=None, up_share=None, years=int(h.index.nunique()))
    if base:
        s = h[base].dropna()
        if len(s) >= 3 and s.iloc[0] > 0 and s.iloc[-1] > 0:
            st_["cagr"] = float(((s.iloc[-1] / s.iloc[0]) ** (1 / (len(s) - 1)) - 1) * 100)
        g = h[base + "_g"].dropna()
        if len(g):
            st_["up_share"] = float((g > 0).mean())
    if daily is not None and "eps" in h:
        pe = {}
        for y, e in h["eps"].dropna().items():
            px = daily.close[daily.index <= pd.Timestamp(f"{int(y)}-12-31")]
            if len(px) and e and e > 0:
                pe[int(y)] = float(px.iloc[-1] / e)
        h["pe_approx"] = pd.Series(pe)
    return st_


def _pct_rank(series, v, higher_better=True):
    s = pd.to_numeric(series, errors="coerce").dropna()
    if len(s) < 5 or v is None or pd.isna(v):
        return None
    p = (s < v).mean() * 100 + 0.5 * (s == v).mean() * 100
    return float(p if higher_better else 100 - p)


def _lin(x, x0, y0, x1, y1):
    if x is None or pd.isna(x):
        return None
    t = float(np.clip((x - x0) / (x1 - x0), 0, 1))
    return float(np.clip(y0 + (y1 - y0) * t, 0, 100))


def _avg(parts):
    p = [(s, w) for s, w in parts if s is not None]
    return sum(s * w for s, w in p) / sum(w for _, w in p) if p else None


def stance(sc):
    return "No data" if sc is None else "Positive" if sc >= 68 else "Slightly positive" if sc >= 56 else "Neutral" if sc >= 45 else "Weak" if sc >= 33 else "Avoid"


def sector_query(sector, industry=""):
    t = f"{sector} {industry}".lower()
    rules = [("refin", 'refinery OR "refining margins" OR "oil marketing"'), ("oil", "oil gas exploration OR petroleum prices OR gas prices"),
             ("bank", 'banks OR "State Bank of Pakistan" OR "policy rate"'), ("financ", 'banks OR "State Bank of Pakistan" OR "policy rate"'),
             ("insur", "insurance sector"), ("cement", "cement despatches OR cement prices"), ("fertil", "fertilizer OR urea prices"), ("agri", "fertilizer OR urea prices"),
             ("chemic", "chemicals OR PVC OR polyester"), ("electric", '"power sector" OR IPPs OR "electricity tariff" OR "circular debt"'),
             ("utilit", '"power sector" OR IPPs OR "electricity tariff" OR "circular debt"'), ("power", '"power sector" OR IPPs OR "electricity tariff"'),
             ("textile", "textile exports OR cotton prices"), ("pharma", "pharmaceutical OR DRAP drug prices"), ("steel", "steel OR scrap prices"),
             ("metal", "steel OR metals prices"), ("auto", "auto sales OR car prices"), ("motor", "auto sales OR car prices"),
             ("software", "IT exports OR technology sector"), ("tech", "IT exports OR technology sector"), ("food", "food OR sugar OR edible oil prices"),
             ("sugar", "sugar prices OR sugar export"), ("beverage", "food OR beverages"), ("real estate", "real estate OR housing OR construction"),
             ("paper", "paper OR packaging"), ("glass", "glass OR ceramics"), ("transport", "airline OR shipping OR logistics"), ("mineral", "mining OR minerals")]
    kw = next((q for k, q in rules if k in t), (sector or "stock market").lower())
    return f"Pakistan ({kw}) (policy OR duty OR tax OR prices OR demand OR outlook) when:45d"


def _icon(tone):
    return {"good": "🟢", "bad": "🔴"}.get(tone, "⚪")


def fundamental_view(sym, df, hist=None, nb=None, daily=None):
    """Score a PSX stock on valuation, growth, quality and catalysts, then three horizons (about 3 months, 6-12 months, 2-5 years), with reasons."""
    why = dict(valuation=[], growth=[], quality=[], catalyst=[])
    row = df.loc[sym] if df is not None and sym in df.index else None
    gaps, V = [], None
    G = Q = C = None
    pe_med = eg_med = univ_g = None
    metrics, sector, industry, name = {}, "Unknown", "", sym
    hs = hist_stats(hist, daily)
    if row is not None:
        g = lambda k: (None if k not in row.index or pd.isna(row[k]) else row[k])
        sector, industry, name = g("sector") or "Unknown", g("industry") or "", g("name") or sym
        peers = df[df["sector"] == sector] if sector != "Unknown" else df
        fin = bool(re.search(r"financ|bank|insur", str(sector), re.I))
        if "eps_g" in df and df["eps_g"].notna().sum() > 10:
            univ_g = float(df["eps_g"].median())
        if "pe" in peers and (peers["pe"] > 0).any():
            pe_med = float(peers["pe"][peers["pe"] > 0].median())
        if "eps_g" in peers and peers["eps_g"].notna().any():
            eg_med = float(peers["eps_g"].median())
        metrics = {k: g(k) for k in ("close", "mcap", "pe", "eps", "eps_g", "rev_g", "div", "pb", "de", "roe", "roa", "nm", "gm", "om")}
        # -- valuation
        pe, parts = g("pe"), []
        if pe is None:
            gaps.append("P/E")
        elif pe <= 0:
            parts.append((10, .5)); why["valuation"].append(("bad", f"Loss-making: P/E is negative ({pe:.1f}), so there are no earnings to value."))
        else:
            pp = peers["pe"][peers["pe"] > 0] if "pe" in peers else pd.Series(dtype=float)
            pct, ab = _pct_rank(pp, pe, False), _lin(pe, 5, 85, 25, 25)
            parts.append((ab if pct is None else .6 * pct + .4 * ab, .5))
            med = pp.median() if len(pp) else np.nan
            tone = "good" if (pct or ab) >= 60 else "bad" if (pct or ab) <= 35 else "neutral"
            why["valuation"].append((tone, f"P/E {pe:.1f}" + ((f" vs {sector} median {med:.1f}: " + (f"cheaper than {pct:.0f}% of {len(pp)} sector peers." if pct >= 50 else f"more expensive than {100 - pct:.0f}% of {len(pp)} sector peers.")) if pct is not None else ".")))
        pb = g("pb")
        if pb is not None and pb > 0:
            pct = _pct_rank(peers["pb"][peers["pb"] > 0], pb, False) if "pb" in peers else None
            sc = _lin(pb, .5, 85, 4, 25) if pct is None else .6 * pct + .4 * _lin(pb, .5, 85, 4, 25)
            parts.append((sc, .2)); why["valuation"].append(("good" if sc >= 60 else "bad" if sc <= 35 else "neutral", f"Price/Book {pb:.2f}" + ((f" (cheaper than {pct:.0f}% of peers)." if pct >= 50 else f" (more expensive than {100 - pct:.0f}% of peers).") if pct is not None else ".")))
        dv = g("div")
        if dv is not None:
            sc = _lin(dv, 0, 25, 12, 90)
            parts.append((sc, .3)); why["valuation"].append(("good" if dv >= 6 else "neutral" if dv >= 2 else "bad", f"Dividend yield {dv:.1f}%."))
        V = _avg(parts)
        # -- growth
        gp = []
        eg, rg = g("eps_g"), g("rev_g")
        if eg is not None:
            gp.append((_lin(eg, -30, 10, 50, 90), .4)); why["growth"].append(("good" if eg > 10 else "bad" if eg < -5 else "neutral", f"Earnings per share changed {eg:+.0f}% versus a year ago."))
        else:
            gaps.append("EPS growth")
        if rg is not None:
            gp.append((_lin(rg, -10, 25, 30, 85), .2)); why["growth"].append(("good" if rg > 10 else "bad" if rg < 0 else "neutral", f"Sales changed {rg:+.0f}% versus a year ago."))
        if hs and hs["cagr"] is not None:
            gp.append((_lin(hs["cagr"], -10, 15, 25, 90), .4))
            why["growth"].append(("good" if hs["cagr"] > 8 else "bad" if hs["cagr"] < 0 else "neutral", f"Earnings grew {hs['cagr']:+.1f}% per year over {hs['years']} years of history."))
        if hs and hs["up_share"] is not None:
            gp.append((hs["up_share"] * 100, .2)); why["growth"].append(("good" if hs["up_share"] >= .7 else "bad" if hs["up_share"] <= .4 else "neutral", f"Profit rose in {hs['up_share'] * 100:.0f}% of the past years (consistency)."))
        G = _avg(gp)
        # -- quality
        qp = []
        roe, nm, de = g("roe"), g("nm"), g("de")
        if roe is not None:
            qp.append((_lin(roe, 5, 25, 25, 90), .45)); why["quality"].append(("good" if roe >= 15 else "bad" if roe < 8 else "neutral", f"Return on equity {roe:.1f}%."))
        if nm is not None:
            qp.append((_lin(nm, 0, 25, 25, 85), .3)); why["quality"].append(("good" if nm >= 15 else "bad" if nm < 5 else "neutral", f"Net profit margin {nm:.1f}%."))
        if de is not None and not fin:
            qp.append((_lin(de, 2.5, 25, .3, 85), .25)); why["quality"].append(("good" if de <= .8 else "bad" if de >= 1.8 else "neutral", f"Debt/Equity {de:.2f}."))
        Q = _avg(qp)
        if V is None: gaps.append("valuation")
    else:
        gaps.append("stock not found in the fundamentals snapshot")
    # -- catalyst: sector / company news, policy headlines
    pol = []
    if nb and not nb.get("err"):
        sc = nb["scores"]
        grp = [(sc.get("asset", 0), .35, bool(nb["groups"].get("asset"))), (sc.get("sector", 0), .4, bool(nb["groups"].get("sector"))),
               (sc.get("macro", 0), .15, bool(nb["groups"].get("macro"))), (sc.get("world", 0), .1, bool(nb["groups"].get("world")))]
        used = [(s, w) for s, w, ok in grp if ok]
        comb = sum(s * w for s, w in used) / sum(w for _, w in used) if used else 0.0
        C = 50 + .5 * comb
        for gname, lab in (("sector", "Sector"), ("asset", "Company"), ("macro", "Economy")):
            sv = sc.get(gname, 0)
            if nb["groups"].get(gname):
                why["catalyst"].append(("good" if sv >= 15 else "bad" if sv <= -15 else "neutral", f"{lab} news mood is {news_label(sv)[0].lower()} ({sv:+.0f}) from {len(nb['groups'][gname])} recent headlines."))
        seen = set()
        for gname in ("sector", "asset", "macro"):
            for it in nb["groups"].get(gname, []):
                if POLICY_RE.search(it["title"]) and it["title"] not in seen:
                    seen.add(it["title"]); pol.append(it)
        neg = sum(1 for it in pol if it["s"] < 0)
        posn = sum(1 for it in pol if it["s"] > 0)
        C = float(np.clip(C - min(12, 4 * neg) + min(9, 3 * posn), 0, 100))
        if pol:
            why["catalyst"].append(("bad" if neg > posn else "good" if posn > neg else "neutral", f"{len(pol)} policy / regulation headlines found ({neg} negative, {posn} positive): see list below."))
    else:
        gaps.append("news")
    s3 = _avg([(C, .5), (G, .3), (V, .2)])
    s12 = _avg([(V, .35), (G, .35), (Q, .15), (C, .15)])
    sL = _avg([(Q, .4), (G, .3), (V, .3)])
    return dict(sym=sym, name=name, sector=sector, industry=industry, V=V, G=G, Q=Q, C=C, s3=s3, s12=s12, sL=sL, pe_med=pe_med, eps_g_med=eg_med, univ_g=univ_g,
                st3=stance(s3), st12=stance(s12), stL=stance(sL), why=why, metrics=metrics, hist=hs, hist_src=None, policy=pol[:6], gaps=gaps,
                why_h={"3 months": why["catalyst"] + why["growth"][:2], "6 to 12 months": why["valuation"] + why["growth"], "2 to 5 years": why["quality"] + why["growth"][2:] + why["valuation"][:1]})


def year_returns(daily, n=6):
    """Calendar-year price returns (last n years) from daily candles, always available when prices exist."""
    if daily is None or len(daily) < 60:
        return None
    c = daily.close
    last = c.groupby(c.index.year).last()
    ret = (last / last.shift(1) - 1) * 100
    ret = ret.dropna().tail(n)
    return {int(k): float(v) for k, v in ret.items()}


def monthly_closes(daily, years=5):
    if daily is None or len(daily) < 60:
        return None
    c = daily.close.iloc[-int(years * 250):]
    return c.groupby([c.index.year, c.index.month]).last().values.astype(float)


CAT_POS = re.compile(r"\b(new plant|plant|expansion|expand\w*|capacity|commission\w*|new project|project|contract|agreement|approved?|award\w*|upgrade\w*|"
                     r"invest\w*|acqui\w*|merger|privati[sz]\w*|export order|discover\w*|production|launch\w*|refinery|deemed duty|incentive|subsid\w*)\b", re.I)
CAT_NEG = re.compile(r"\b(duty|tax\w*|levy|ban|penalt\w*|fine[sd]?|probe|shutdown|closure|strike|default|dues|circular debt|windfall|price cut|margin cut|"
                     r"suspend\w*|delay\w*|loss(?:es)?|cap|curb\w*|phase.?out)\b", re.I)
CAT_END = re.compile(r"\b(end|ends|ended|ending|abolish\w*|remov\w*|withdraw\w*|scrap\w*|exempt\w*|waive\w*|expire\w*|lifted|relief)\b", re.I)
CAT_BIG = re.compile(r"\b(plant|expansion|expand\w*|capacity|commission\w*|upgrade\w*|acqui\w*|merger)\b", re.I)


def catalyst_queries(sym, name, sector, industry):
    nm = f'"{name}"' if name and name != sym else f'"{sym}" PSX'
    kw = sector_query(sector, industry).split(" (policy OR")[0].replace("Pakistan ", "")
    return [f"{nm} (plant OR expansion OR capacity OR project OR contract OR agreement OR upgrade OR dividend) when:365d",
            f"{nm} (2026 OR 2027 OR 2028 OR 2029 OR 2030) when:365d",
            f"Pakistan {kw} (policy OR duty OR agreement OR plan) (2026 OR 2027 OR 2028 OR 2029 OR 2030) when:365d"]


def find_catalysts(items, max_events=8):
    """Turn headlines into dated events: year mentioned in the headline + positive/negative keywords -> estimated EPS impact (rough, editable)."""
    now_y = pd.Timestamp.now().year
    out, seen = [], set()
    for it in items:
        t = it["title"]
        yrs = [int(y) for y in re.findall(r"\b(20[2-3]\d)\b", t) if int(y) >= now_y]
        pos, neg = bool(CAT_POS.search(t)), bool(CAT_NEG.search(t))
        if not (pos or neg) or (not yrs and it["age"] > 45):
            continue
        sc = head_score(t)
        pol = 1 if (sc > 0 or (pos and not neg)) else -1 if (sc < 0 or (neg and not pos)) else 0
        if neg and CAT_END.search(t):                              # a duty / ban / levy that ENDS is good news
            pol = 1
        if pol == 0:
            continue
        size = 10.0 if CAT_BIG.search(t) else 5.0
        key = (t[:50].lower())
        if key in seen:
            continue
        seen.add(key)
        out.append(dict(Include=True, Event=t[:110], Year=(min(yrs) if yrs else now_y), Impact=pol * size, Source=it["src"]))
    return out[:max_events]


def _years_path(eps, g0, ginf, events, now_y):
    path = [eps]
    for t in range(1, 6):
        path.append(path[-1] * (1 + (ginf + (g0 - ginf) * 0.6 ** (t - 1)) / 100.0))
    adj, applied = [eps], [[]]
    for t in range(1, 6):
        f, ap = 1.0, []
        for e in events:
            dy = (now_y + t) - e["year"]
            if dy >= 1:
                f *= 1 + e["impact"] / 100.0; ap.append(f"{e['impact']:+.0f}% ({e['year']})")
            elif dy == 0:
                f *= 1 + 0.5 * e["impact"] / 100.0; ap.append(f"{0.5 * e['impact']:+.0f}% phase-in ({e['year']})")
        adj.append(path[t] * f); applied.append(ap)
    return adj, applied


def fundamental_outlook(v, daily=None, events=None):
    """Scenario outlook for ~3 months, 1 year, 2 years, 5 years.
    Earnings path = the company's OWN recent growth trend (recent years weighted most, blended with latest year-on-year and sector growth) fading
    toward the market-wide growth rate, PLUS dated events (new plant, policy change, contracts) found in news or entered by you.
    Price = earnings path x P/E drifting toward a sector-based target (higher growth earns a higher multiple) + dividends; shrunk because forecasts are noisy.
    Spread = the stock's own volatility. Nominal terms."""
    from statistics import NormalDist
    nd = NormalDist()
    m = v.get("metrics") or {}
    px = m.get("close")
    if (px is None or pd.isna(px)) and daily is not None and len(daily):
        px = float(daily.close.iloc[-1])
    if px is None or pd.isna(px):
        return None
    sig = 0.35
    if daily is not None and len(daily) > 120:
        r = np.diff(np.log(daily.close.values[-500:].astype(float)))
        sig = float(np.clip(np.nanstd(r) * np.sqrt(245), 0.15, 0.70))
    HZ = ((0.25, "3 months"), (1, "1 year"), (2, "2 years"), (5, "5 years"))
    C = v.get("C")
    if v.get("alt"):
        rows = []
        T, lab = HZ[0]
        sc = v.get("s3")
        mu = ((sc - 50) / 50 * 0.04) if sc is not None else 0.0
        sdT = sig * np.sqrt(T)
        rows.append(dict(label=lab, years=T, price=px * float(np.exp(mu)), ret=100 * (float(np.exp(mu)) - 1), chance=float(nd.cdf(mu / sdT)) * 100,
                         bear=px * float(np.exp(mu - 1.2816 * sdT)), bull=px * float(np.exp(mu + 1.2816 * sdT)), conf="low"))
        return dict(price=px, sigma=sig, rows=rows, basis="news and macro mood only", g0=None, path=None, events=[])
    pe, eps, dv = m.get("pe"), m.get("eps"), (m.get("div") if m.get("div") is not None and not pd.isna(m.get("div")) else 0.0)
    pe_med, eg_med = v.get("pe_med"), v.get("eps_g_med")
    comps = []
    hs = v.get("hist")
    if hs and hs.get("base") and hs["table"] is not None:
        g = hs["table"][hs["base"] + "_g"].dropna().tail(4).clip(-60, 80).values
        if len(g):
            w = np.array([0.6 ** (len(g) - 1 - i) for i in range(len(g))])
            comps.append((float(np.average(g, weights=w)), .45, "recent yearly profit trend"))
    eg = m.get("eps_g")
    if eg is not None and not pd.isna(eg):
        comps.append((float(np.clip(eg, -40, 60)), .35, "latest year-on-year EPS growth"))
    if eg_med is not None and not pd.isna(eg_med):
        comps.append((float(np.clip(eg_med, -20, 40)), .20, "sector growth"))
    g0 = sum(g * w for g, w, _ in comps) / sum(w for _, w, _ in comps) if comps else None
    ug = v.get("univ_g")
    ginf = float(np.clip(ug, 2, 16)) if ug is not None and not pd.isna(ug) else 9.0
    now_y = pd.Timestamp.now().year
    evs = []
    for e in (events or []):
        try:
            inc = e.get("Include", True)
            inc = True if inc is None or (isinstance(inc, float) and pd.isna(inc)) else bool(inc)
            if inc and int(e["Year"]) >= now_y and e["Impact"] not in (None, 0) and not pd.isna(e["Impact"]):
                evs.append(dict(year=int(e["Year"]), impact=float(np.clip(e["Impact"], -60, 150)), text=str(e.get("Event", ""))))
        except Exception:
            continue
    earn_ok = pe is not None and not pd.isna(pe) and pe > 0 and eps is not None and not pd.isna(eps) and eps > 0 and g0 is not None
    rows, path_tbl = [], None
    if earn_ok:
        adj, applied = _years_path(float(eps), g0, ginf, evs, now_y)
        tgt = float(np.clip(pe_med * np.clip(1 + 0.005 * (g0 - (eg_med if eg_med is not None and not pd.isna(eg_med) else g0)), .75, 1.4), .5 * pe, 2 * pe)) if pe_med and pe_med > 0 else float(pe)
        pe_at = lambda T: pe + (tgt - pe) * (1 - 0.7 ** T)
        eps_at = lambda T: float(eps * (adj[1] / eps) ** T) if T < 1 else float(adj[int(round(T))])
        path_tbl = [dict(year=now_y + t, eps=adj[t], pe=pe_at(t), price=adj[t] * pe_at(t), events=", ".join(applied[t])) for t in range(0, 6)]
        for T, lab in HZ:
            shrink = 0.8 if T <= .25 else 0.65
            mu = (np.log(eps_at(T) / eps) + np.log(pe_at(T) / pe) + dv / 100.0 * T) * shrink
            if C is not None:
                mu += (C - 50) / 50 * 0.04 * (1.0 if T <= .25 else .5 if T <= 1 else 0.0)
            sdT = sig * np.sqrt(T) * (0.85 if T >= 5 else 1.0)
            rows.append(dict(label=lab, years=T, price=px * float(np.exp(mu)), ret=100 * (float(np.exp(mu)) - 1), chance=float(nd.cdf(mu / sdT)) * 100,
                             bear=px * float(np.exp(mu - 1.2816 * sdT)), bull=px * float(np.exp(mu + 1.2816 * sdT)),
                             conf="medium" if len(comps) >= 2 else "low", eps_T=eps_at(T), pe_T=pe_at(T)))
        basis = ("own recent earnings trend + dated events + P/E drift toward sector target + dividends" if evs else "own recent earnings trend + P/E drift toward sector target + dividends")
    else:
        for T, lab in HZ:
            sc = v.get("s3" if T <= .25 else "s12" if T <= 1 else "sL")
            mu = (ginf / 100 * 0.5 + ((sc - 50) / 50 * 0.08 if sc is not None else 0.0)) * T
            for e in evs:
                if now_y + T >= e["year"] + 1:
                    mu += np.log(1 + e["impact"] / 100) * 0.5
            if C is not None:
                mu += (C - 50) / 50 * 0.04 * (1.0 if T <= .25 else .5 if T <= 1 else 0.0)
            sdT = sig * np.sqrt(T) * (0.85 if T >= 5 else 1.0)
            rows.append(dict(label=lab, years=T, price=px * float(np.exp(mu)), ret=100 * (float(np.exp(mu)) - 1), chance=float(nd.cdf(mu / sdT)) * 100,
                             bear=px * float(np.exp(mu - 1.2816 * sdT)), bull=px * float(np.exp(mu + 1.2816 * sdT)), conf="low"))
        basis = "fundamental score only (earnings or P/E data missing: low confidence)"
    return dict(price=px, sigma=sig, rows=rows, basis=basis, g0=g0, ginf=ginf, g_parts=comps, path=path_tbl, events=evs)


def _safe_rss(q):
    try:
        return _rss_cached(q, 15)
    except Exception:
        return []


def fund_snapshot(market, sym, name=None, demo=False, daily=None):
    """Everything the Fundamentals tab needs for one symbol."""
    if market == "PSX":
        df = demo_fund_df() if demo else fund_universe()
        if demo and sym not in df.index:
            sym_ = df.index[0]
        else:
            sym_ = sym
        row = df.loc[sym_] if sym_ in df.index else None
        sec, ind = (row["sector"], row.get("industry", "")) if row is not None else ("Unknown", "")
        hist, src = (None, "demo") if demo else fund_history(sym)
        if demo:
            yrs = list(range(2021, 2026)); rng = np.random.default_rng(3)
            hist = pd.DataFrame(dict(eps=np.cumsum(rng.uniform(-1, 6, 5)) + 5, profit=rng.uniform(1e9, 9e9, 5), revenue=rng.uniform(1e10, 9e10, 5)), index=yrs)
        nb = demo_news_bundle() if demo else get_news_bundle("PSX", sym, name, sector_q=sector_query(sec, ind))
        if daily is None:
            try:
                daily = demo_frames("X", "Crypto", "Swing")["1D"] if demo else daily_chain(sym)
            except Exception:
                daily = None
        v = fundamental_view(sym_, df, hist, nb, daily)
        v["hist_src"] = src if hist is not None else f"not available ({src})"
        v["nb"] = nb
        evs = []
        try:
            if demo:
                evs = [dict(Include=True, Event="Demo: new plant to be commissioned in 2028", Year=pd.Timestamp.now().year + 2, Impact=10.0, Source="Demo Wire")]
            else:
                qs = catalyst_queries(sym, name or (df.loc[sym_, "name"] if sym_ in df.index and "name" in df else None), sec, ind)
                with _TPE(max_workers=3) as ex:
                    items = [i for lst in ex.map(lambda q: _safe_rss(q), qs) for i in lst]
                evs = find_catalysts(items)
        except Exception as e:
            _err(f"catalysts: {str(e)[:60]}")
        v["events"], v["_daily"] = evs, daily
        v["outlook"], v["yr_ret"], v["monthly"] = fundamental_outlook(v, daily, evs), year_returns(daily), monthly_closes(daily)
        return v
    v = fundamental_alt(market, sym, demo)
    v["outlook"], v["yr_ret"], v["monthly"] = fundamental_outlook(v, daily), year_returns(daily), monthly_closes(daily)
    return v


def fundamental_alt(market, sym, demo=False):
    """Crypto / forex: no company accounts exist, so the fundamental view is built from news, central banks and macro mood."""
    nb = demo_news_bundle() if demo else get_news_bundle(market, sym)
    sc = nb["scores"]
    why = dict(valuation=[], growth=[], quality=[], catalyst=[])
    if nb.get("err"):
        return dict(sym=sym, market=market, st3="No data", st12="No data", stL="No data", s3=None, s12=None, sL=None, why=why, why_h={}, gaps=["news"], nb=nb, alt=True, policy=[])
    if market == "Crypto":
        comb = .5 * sc.get("asset", 0) + .2 * sc.get("market", 0) + .2 * sc.get("macro", 0) + .1 * sc.get("world", 0)
        for g_, lab in (("asset", "Coin"), ("market", "Crypto market / regulation"), ("macro", "Interest rates and inflation (liquidity)"), ("world", "World events")):
            if nb["groups"].get(g_):
                why["catalyst"].append(("good" if sc.get(g_, 0) >= 15 else "bad" if sc.get(g_, 0) <= -15 else "neutral", f"{lab}: news mood {news_label(sc.get(g_, 0))[0].lower()} ({sc.get(g_, 0):+.0f})."))
    else:
        pair = sym.replace("/", "")
        base, quote = (pair[:3], pair[3:6]) if len(pair) == 6 else (pair, "")
        tone = {}
        for ccy in (base, quote):
            heads = [i for i in nb["groups"].get("asset", []) if (CCY.get(ccy, ccy).split()[0].lower() in i["title"].lower() or ccy.lower() in i["title"].lower())] or nb["groups"].get("asset", [])
            h = sum(1 for i in heads if HAWK.search(i["title"])) - sum(1 for i in heads if DOVE.search(i["title"]))
            tone[ccy] = h
        comb = float(np.clip(25 * (tone.get(base, 0) - tone.get(quote, 0)) + .3 * sc.get("asset", 0), -100, 100))
        why["catalyst"].append(("neutral", f"Central-bank tone (hawkish minus dovish headlines): {base} {tone.get(base, 0):+d}, {quote} {tone.get(quote, 0):+d}. A more hawkish base currency supports {pair}."))
        why["catalyst"].append(("neutral", f"Macro / central bank news mood: {news_label(sc.get('macro', 0))[0].lower()} ({sc.get('macro', 0):+.0f})."))
    s3 = float(np.clip(50 + .5 * comb, 0, 100))
    pol = [i for g_ in ("asset", "market", "macro") for i in nb["groups"].get(g_, []) if POLICY_RE.search(i["title"]) or EVENT_RE.search(i["title"])][:6]
    return dict(sym=sym, market=market, name=sym, sector=market, industry="", V=None, G=None, Q=None, C=s3, s3=s3, s12=None, sL=None, st3=stance(s3), st12="No data", stL="No data",
                why=why, why_h={"3 months": why["catalyst"]}, metrics={}, hist=None, hist_src=None, policy=pol, gaps=["company accounts do not exist for this asset class"], nb=nb, alt=True)


def sector_outlook(df=None, demo=False):
    """Sector table: news mood + policy headlines + valuation/growth medians, with an outlook for the next 1-3 months."""
    df = df if df is not None else (demo_fund_df() if demo else fund_universe())
    out = []
    secs = [s for s, n in df["sector"].value_counts().items() if n >= 3 and s != "Unknown"]

    def one(sec):
        sub = df[df["sector"] == sec]
        ind = sub["industry"].mode().iloc[0] if "industry" in sub and len(sub["industry"].dropna()) else ""
        try:
            items = [] if demo else _rss_cached(sector_query(sec, ind), 12)
        except Exception:
            items = []
        if demo:
            items = demo_news_bundle()["groups"]["sector"]
        mood = _agg(items) if items else 0.0
        pol = [i for i in items if POLICY_RE.search(i["title"])][:4]
        pe = sub["pe"][sub["pe"] > 0].median() if "pe" in sub else np.nan
        eg = sub["eps_g"].median() if "eps_g" in sub else np.nan
        roe = sub["roe"].median() if "roe" in sub else np.nan
        dv = sub["div"].median() if "div" in sub else np.nan
        sc = _avg([(50 + .5 * mood, .55), (_lin(eg, -20, 15, 30, 85), .2), (_lin(pe, 4, 80, 18, 30), .15), (_lin(roe, 5, 25, 25, 85), .10)])
        neg = sum(1 for i in pol if i["s"] < 0)
        if sc is not None:
            sc = float(np.clip(sc - min(10, 3 * neg), 0, 100))
        reasons = [f"News mood over the last weeks is {news_label(mood)[0].lower()} ({mood:+.0f}) from {len(items)} headlines."]
        if pol:
            reasons.append(f"{len(pol)} policy / regulation headlines ({neg} negative).")
        if not pd.isna(eg):
            reasons.append(f"Median earnings growth of its stocks: {eg:+.0f}% year on year.")
        if not pd.isna(pe):
            reasons.append(f"Median P/E {pe:.1f}, median dividend yield {0 if pd.isna(dv) else dv:.1f}%.")
        return dict(sector=sec, industry=ind, n=len(sub), score=sc, stance=stance(sc), mood=mood, pe=pe, eps_g=eg, roe=roe, div=dv, reasons=reasons, items=items[:5], policy=pol)

    with _TPE(max_workers=4) as ex:
        out = list(ex.map(one, secs))
    return sorted(out, key=lambda x: -(x["score"] if x["score"] is not None else -1))


def top_fundamental(df, n=15, min_mcap=0):
    """Best-scoring stocks on valuation + growth + quality (no news), as a quick screen."""
    rows = []
    for sym in df.index:
        try:
            v = fundamental_view(sym, df)
        except Exception:
            continue
        if v["s12"] is not None and (min_mcap <= 0 or (df.loc[sym].get("mcap") or 0) >= min_mcap):
            rows.append(dict(sym=sym, name=v["name"], sector=v["sector"], s12=v["s12"], sL=v["sL"], V=v["V"], G=v["G"], Q=v["Q"],
                             pe=v["metrics"].get("pe"), roe=v["metrics"].get("roe"), eps_g=v["metrics"].get("eps_g"), div=v["metrics"].get("div")))
    return sorted(rows, key=lambda r: -r["s12"])[:n]


# ---------- automatic horizon: the analysis decides how long the trade needs
HZ_INTRA = [30, 60, 120, 240]          # minutes
HZ_SWING_D = [2, 5, 10]                # trading days


def hlabel(kind, hold_min, market):
    if kind == "NextDay":
        return "next session"
    if kind == "Intraday":
        return f"{hold_min:.0f} min" if hold_min < 60 else f"{hold_min / 60:g} h"
    return f"{hold_min / SESSION_MIN[market]:g} days"


def horizons_for(mode, market, has_intraday):
    out = []
    if mode in ("Auto", "Intraday"):
        out += [("Intraday", m) for m in HZ_INTRA if m <= SESSION_MIN[market]] if has_intraday else [("NextDay", SESSION_MIN[market])]
    if mode in ("Auto", "Swing"):
        out += [("Swing", d * SESSION_MIN[market]) for d in HZ_SWING_D]
    return out


def best_opportunity(sym, market, results, mode="Auto", demo=False):
    """Try every sensible horizon (30 min ... 10 days) and keep the one with the best risk-adjusted rank."""
    has_i = any(r["kind"] == "Intraday" for r in results)
    cands = []
    for kind, hm in horizons_for(mode, market, has_i):
        try:
            o = build_opportunity(sym, market, results, "Swing" if kind == "NextDay" else kind, hm, demo, nextday=(kind == "NextDay"))
        except Exception:
            continue
        o["fallback"] = kind == "NextDay"
        o["kind"] = kind
        o["hlabel"] = hlabel(kind, hm, market)
        cands.append(o)
    if not cands:
        return None
    best = max(cands, key=lambda o: (o["valid"], o["rank"] if o["side"] else -1, abs(o["final"])))
    best["alts"] = [dict(label=o["hlabel"], kind=o["kind"], side=o["side"], rank=o["rank"], valid=o["valid"], final=o["final"], hold=o["hold_min"]) for o in cands]
    return best



def attach_forecast(o):
    """Run the statistical forecast on the SAME timeframe/horizon/plan as the trade idea and make the two agree (or say that they do not)."""
    p, side = o.get("plan"), o.get("side")
    if not p or not side or o.get("fc_done"):
        return o
    o["fc_done"] = True
    try:
        market, tf = o["market"], o["tf"]
        scaled = tf == "1D" and o["hold_min"] <= SESSION_MIN[market]
        fc = forecast_candles(o["pri"]["d"], tf, o["hold_min"], market, sim_step=sim_step_for(o["hold_min"]) if scaled else None, score=o["final"],
                              plan=dict(entry=p["entry"], sl=p["sl"], t1=p["t1"], t2=p["t2"], side=side, tm=p["tm"]))
    except Exception as e:
        _err(f"forecast: {str(e)[:60]}")
        return o
    if not fc or not fc.get("plan_prob"):
        return o
    pp = fc["plan_prob"]
    o["fc"] = fc
    hist_pw = o["bt"]["pw"] if o.get("bt") else pp["p_t1"]
    o["sim"] = dict(pu=fc["pu"], p_t1=pp["p_t1"], p_t2=pp["p_t2"], p_sl=pp["p_sl"], exp=pp["exp"], blend=0.5 * hist_pw + 0.5 * pp["p_t1"], skill=fc["skill"])
    sig_up = fc["pu"] >= 50 if side > 0 else fc["pu"] <= 50
    if pp["exp"] <= 0:
        o["rank"] *= 0.8
        o["warn"].append(f"Technical signal and statistical forecast DISAGREE: the simulation gives only {pp['p_t1'] * 100:.0f}% to reach Target 1 before the stop "
                         f"(break-even is about {100 / (1 + p['tm']):.0f}%). Treat this as low conviction.")
        o["agree"] = "disagree"
    elif pp["exp"] > 0.10 and sig_up:
        o["rank"] = min(100.0, o["rank"] + 3)
        o["agree"] = "agree"
    else:
        o["agree"] = "mixed"
    o["grade"] = grade_of(o["rank"])
    return o


def _fetch_style(mode):
    return "Swing" if mode == "Swing" else "Intraday"


# ---------- single symbol
def analyse_symbol(market, sym, mode="Auto", name=None, news=True, demo=False):
    sym = sym.strip().upper()
    style = _fetch_style(mode)
    out = dict(market=market, mode=mode, tick_info="", psess=[], notes=[])
    tvf = None
    if market == "PSX" and not demo:
        try:
            tvf = tv_frames(sym, style)
        except Exception as e:
            _err(f"TradingView: {str(e)[:90]}")
    if market == "PSX" and tvf:
        ref = tvf["5m"].index[-1].date() if "5m" in tvf else None
        ps_ = prev_sessions(tvf["1D"], ref)
        results, why = analyse_frames(tvf, [v for p in ps_ for v in (p["high"], p["low"])])
        shown = sym
        out.update(psess=ps_, notes=["Candles: TradingView (real PSX data)."],
                   tick_info="Source: TradingView, " + ", ".join(f"{k} {len(v):,} candles" for k, v in tvf.items() if k in ("5m", "1h", "1D")))
    elif market == "PSX":
        o = analyse_stock(sym, demo, name, False)
        results, why = o["results"], o["why"]
        out.update(tick_info=o["tick_info"], psess=o["psess"], notes=o["notes"])
        shown = sym
        if not any(r["kind"] == "Intraday" for r in results) and not demo:
            try:
                y = yf_frames([sym + ".KA"], "Intraday")[sym + ".KA"]
                y.pop("1D", None)
                ry, _ = analyse_frames(y)
                if ry:
                    results = sorted(results + ry, key=lambda r: list(TFS).index(r["tf"]))
                    why = {k: v for k, v in why.items() if k not in {r["tf"] for r in ry}}
                    out["notes"] = out["notes"] + ["Intraday candles come from Yahoo (.KA) because the PSX feeds returned nothing."]
            except Exception as e:
                _err(f"Yahoo intraday: {str(e)[:80]}")
    else:
        t = yf_symbol(market, sym)
        shown = show_sym(market, t)
        frames = demo_frames(t, market, style) if demo else yf_frames([t], style)[t]
        if not frames:
            raise ValueError(f"No price data came back for {shown}. Check the symbol (examples: BTC, ETH, EURUSD, XAUUSD) or try again in a minute.")
        results, why = analyse_frames(frames)
        if not results:
            raise ValueError("Not enough candles to analyse " + shown)
        out["tick_info"] = f"Data: {', '.join(f'{k} {len(v)} candles' for k, v in frames.items())}"
    if not results:
        raise ValueError("Not enough candles to analyse " + shown)
    opp = best_opportunity(shown, market, results, mode, demo)
    if not opp:
        raise ValueError("Could not build a trade idea for " + shown)
    nb = None
    if news:
        nb = demo_news_bundle() if demo else get_news_bundle(market, shown, name)
        apply_news(opp, nb)
    attach_forecast(opp)
    opp["live"] = QUOTES.get(shown) if market == "PSX" else None
    out.update(sym=shown, results=results, why=why, opp=opp, nw=nb, fallback=opp.get("fallback", False), errs=list(DATA_ERR))
    return out


# ---------- ranked scan
def scan_best(market, mode="Auto", top=10, demo=False, custom=None, all_psx=False, limit=0, want_news=True, progress=None, workers=4):
    """Scan a universe, find each symbol's best horizon automatically, rank all symbols best-first."""
    t0 = time.time()
    style = _fetch_style(mode)
    uni = list(dict.fromkeys([s.strip().upper() for s in (custom or []) if s.strip()])) or default_universe(market, all_psx)
    if limit:
        uni = uni[:limit]
    skipped, framesets = {}, {}
    if progress:
        progress(0, len(uni), "Starting")
    if market == "PSX":
        done = 0
        try:
            tv_quotes(uni)
        except Exception:
            pass
        with _TPE(max_workers=workers) as ex:
            for s, (fr, why) in zip(uni, ex.map(lambda s_: psx_frames(s_, style, demo, 0), uni)):
                done += 1
                if fr:
                    framesets[s] = fr
                else:
                    skipped[why] = skipped.get(why, 0) + 1
                if progress:
                    progress(done, len(uni), "Downloading PSX data")
    else:
        tick = {s: yf_symbol(market, s) for s in uni}
        if demo:
            got = {t: demo_frames(t, market, style) for t in tick.values()}
        else:
            got = yf_frames(list(tick.values()), style, lambda k, n: progress and progress(k, n, "Downloading prices"))
        for s, t in tick.items():
            if got.get(t):
                framesets[show_sym(market, t)] = got[t]
            else:
                skipped["no data"] = skipped.get("no data", 0) + 1
    opps = []

    def evaluate_one(s, fr):
        res, _ = analyse_frames(fr)
        return best_opportunity(s, market, res, mode, demo) if res else None

    for k, (s, fr) in enumerate(framesets.items()):
        if progress:
            progress(k + 1, len(framesets), "Analysing")
        try:
            o = evaluate_one(s, fr)
        except Exception:
            o, skipped["error"] = None, skipped.get("error", 0) + 1
        if o:
            opps.append(o)
        else:
            skipped["not enough candles"] = skipped.get("not enough candles", 0) + 1
    if market == "PSX" and style == "Intraday":                       # stage 2: daily trend for candidates that came without daily candles
        cand = sorted([o for o in opps if o["side"] > 0], key=lambda o: -o["rank"])[:max(top * 3, 20)]
        for o in cand:
            if "1D" in framesets[o["sym"]]:
                continue
            dly = load_demo(o["sym"])[0] if demo else load_daily(o["sym"])
            if dly is not None and len(dly) > 55:
                try:
                    new = evaluate_one(o["sym"], dict(framesets[o["sym"]], **{"1D": dly}))
                    if new:
                        opps = [new if x is o else x for x in opps]
                except Exception:
                    pass
    ok = lambda o: o["valid"] and (o["side"] > 0 or market not in LONG_ONLY)
    ranked = sorted([o for o in opps if ok(o)], key=lambda o: -o["rank"])
    for o in ranked[:max(top * 2, 12)]:                              # same simulation as the Prediction tab, so signal and forecast agree
        attach_forecast(o)
    ranked = [o for o in ranked if o["valid"]]
    ranked.sort(key=lambda o: -o["rank"])
    if want_news:
        lead = ranked[:max(top, 8)]
        with _TPE(max_workers=3) as ex:
            bundles = list(ex.map(lambda o: demo_news_bundle() if demo else get_news_bundle(market, o["sym"]), lead))
        for o, nb in zip(lead, bundles):
            apply_news(o, nb)
        ranked.sort(key=lambda o: -o["rank"])
    if market == "PSX" and want_news and not demo:                  # fundamentals nudge the rank (max +4 / -5): cheap, one cached snapshot
        try:
            fdf = fund_universe()
            for o in ranked:
                v = fundamental_view(o["sym"], fdf)
                o["fund"] = v
                if v["s12"] is not None:
                    o["rank"] = float(np.clip(o["rank"] + np.clip((v["s12"] - 50) / 50 * 5, -5, 4), 0, 100))
                    o["grade"] = grade_of(o["rank"])
            ranked.sort(key=lambda o: -o["rank"])
        except Exception as e:
            _err(f"fundamentals: {str(e)[:70]}")
    ranked = ranked[:top]
    top_ids = {id(o) for o in ranked}
    rest = [o for o in opps if id(o) not in top_ids]
    watch = sorted([o for o in rest if o["final"] >= 20 or (market not in LONG_ONLY and o["final"] <= -20)], key=lambda o: -abs(o["final"]))[:8]
    avoid = sorted([o for o in opps if market in LONG_ONLY and o["side"] < 0], key=lambda o: o["final"])[:6]
    fb = sum(1 for o in opps if o.get("fallback"))
    ctx = (demo_news_bundle() if demo else get_news_bundle(market, "", None, asset=False)) if want_news else None
    last_ts = max((o["last_ts"] for o in opps), default=None)
    return dict(market=market, mode=mode, ranked=ranked, watch=watch, avoid=avoid, uni=uni, n=len(opps), skipped=skipped, ctx=ctx, last_ts=last_ts,
                fallback_n=fb, feed_err=(TICK_ERR.get("tv") or TICK_ERR.get("first") or TICK_ERR.get("portal")), secs=time.time() - t0, demo=demo)


# ------------------------------------------------------------------ main
def analyse_stock(sym, demo=False, name=None, news=True):
    """Compute only (no printing). Used by the console script AND the web app."""
    sym = sym.upper()
    daily, raw = load_demo(sym) if demo else load_live(sym)
    frames, why, notes, tick_info = {"1D": daily}, {}, [], ""
    has_raw = raw is not None and len(raw) > 0
    if not has_raw:
        for tf in ("5m", "15m", "30m", "1h"):
            why[tf] = "no intraday data loaded" + (f" ({INTRADAY_ERR})" if INTRADAY_ERR else " (empty response)")
    else:
        tick_info = f"Intraday ticks loaded: {len(raw):,} rows, {raw.index.min():%d %b %H:%M} to {raw.index.max():%d %b %H:%M}"
        for tf, rule in (("5m", "5min"), ("15m", "15min"), ("30m", "30min"), ("1h", "60min")):
            try:
                frames[tf] = candles_from(raw, rule)
            except Exception as e:
                why[tf] = f"could not build candles: {str(e)[:100]}"
    if not demo:
        h = load_hourly_history(sym)
        if h is not None and len(h) > len(frames.get("1h", [])):
            frames["1h"] = h
            why.pop("1h", None)
            notes.append(f"1h history loaded via pypsx key ({len(h)} candles)")
    psess = prev_sessions(daily, raw.index[-1].date() if has_raw else None)
    extra = [v for p in psess for v in (p["high"], p["low"])]
    results = []
    for tf in TFS:
        if tf not in frames:
            continue
        n = len(frames[tf])
        if n < MIN_BARS[tf]:
            mins = TFS[tf][2]
            wait = f" about {(MIN_BARS[tf] - n) * mins} more minutes of trading needed." if mins else ""
            why[tf] = f"only {n} candles so far (need {MIN_BARS[tf]}).{wait}"
            continue
        results.append(analyse(tf, frames[tf], extra if TFS[tf][0] == "Intraday" or tf == "1h" else None))
    if not results:
        raise ValueError("No usable data for " + sym)
    nw = (demo_news() if demo else get_news(sym, name)) if news else None
    return dict(sym=sym, results=results, why=why, notes=notes, tick_info=tick_info, nw=nw, psess=psess)


def scan(sym, demo=False, capital=0, risk_pct=1.0, show=True, name=None, news=True):
    try:
        out = analyse_stock(sym, demo, name, news)
    except ValueError as e:
        sys.exit(str(e))
    if out["tick_info"]:
        con.print(f"[dim]{out['tick_info']}[/]")
    for n_ in out["notes"]:
        con.print(f"[dim]{esc(n_)}[/]")
    results = out["results"]
    best = report(out["sym"], results, out["nw"], capital, risk_pct, out["why"], out["psess"])
    draw(out["sym"], best or max(results, key=lambda r: abs(r["score"])), show)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("symbols", nargs="*")
    ap.add_argument("--scan", action="store_true", help="MARKET SCAN: find intraday signals across many stocks")
    ap.add_argument("--top", type=int, default=10, help="max BUY signals to list (scan mode)")
    ap.add_argument("--min-turnover", type=float, default=20_000_000, help="min last-session turnover in PKR (scan mode)")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0, help="scan only the first N symbols (testing)")
    ap.add_argument("--news", action="store_true", help="also check news for the top signals (scan mode)")
    ap.add_argument("--demo", action="store_true", help="use synthetic data")
    ap.add_argument("--capital", type=float, default=0)
    ap.add_argument("--risk-pct", type=float, default=1.0)
    ap.add_argument("--name", default=None, help="company name for better news matching")
    ap.add_argument("--no-news", action="store_true")
    ap.add_argument("--no-show", action="store_true")
    a, _ = ap.parse_known_args()   # ignore extra args like Colab's -f
    syms = [x.upper() for x in a.symbols if not x.startswith("-") and not x.endswith(".json")]
    if a.scan:
        market_scan(syms, a.demo, a.top, a.min_turnover, a.workers, a.capital, a.risk_pct, a.news, not a.no_show, a.limit)
    else:
        syms = syms or input("Stock symbol(s), e.g. OGDC PPL: ").upper().split()
        for s_ in syms:
            scan(s_, a.demo, a.capital, a.risk_pct, not a.no_show, a.name, not a.no_news)
