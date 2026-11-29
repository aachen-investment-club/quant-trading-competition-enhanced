#!/usr/bin/env python3
"""
binance_data.py - free Binance USD-M perpetual futures data for a small/mid-cap coin universe.

Setup (Python 3.9+):
    pip install requests pandas pyarrow

1) Pick coins. Uses Binance's public futures API (no key, no account):
       python binance_data.py universe
       python binance_data.py universe --n 30 --min-vol 10e6 --min-listed-days 180
   -> all_perps.csv   every USDT perp, ranked by median daily $ volume (look here to tune the band)
   -> universe.csv    your picks (tradable=True) + BTC/ETH as data-only reference (tradable=False)

2) Download data for every coin in universe.csv from data.binance.vision:
       python binance_data.py download                                   # ~last 3 months, default types
       python binance_data.py download --months 12 --types klines fundingRate
       python binance_data.py download --months 0 --types aggTrades       # this month only: trade files are big
   Raw zips  -> data/raw/...
   Per coin  -> data/parquet/<type>/<SYMBOL>.parquet   (every table gets a UTC 'ts' column)
   Re-running only fetches what is missing.

3) Health check per coin (volume, dead minutes, book depth, spread):
       python binance_data.py quicklook

Then, in a notebook:
       import pandas as pd
       k = pd.read_parquet("data/parquet/klines_1m/<SYMBOL>.parquet")

Data types (USD-M futures):
    klines              1m OHLCV + number of trades + taker-buy volume
    premiumIndexKlines  1m premium of the perp over the spot index (basis)
    markPriceKlines     1m mark price            indexPriceKlines  1m spot index price
    bookDepth           cumulative depth at +-0.2/1/2/3/4/5 % from mid, ~every 30 s (daily files only)
    metrics             open interest, long/short ratios, taker buy/sell ratio, 5 min (daily files only)
    fundingRate         funding history (monthly files; the current month is filled from the REST API)
    bookTicker          best bid/ask - may not be published for recent dates; quicklook shows the last day
    aggTrades / trades  every trade with a buyer-/seller-initiated flag (large!)
"""

import argparse
import io
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

FAPI = "https://fapi.binance.com"
VISION = "https://data.binance.vision/data/futures/um"
DATA = Path("data")

DEFAULT_TYPES = ["klines", "premiumIndexKlines", "bookDepth", "metrics", "fundingRate", "bookTicker"]
STABLE_BASES = {"USDC", "FDUSD", "TUSD", "BUSD", "DAI", "USDE", "USDP", "PYUSD", "USD1", "RLUSD", "EUR"}

# How each type is published on data.binance.vision, and whether its URL contains an interval (1m, ...)
#   both    = one monthly zip per finished month, daily zips for the current month
#   daily   = daily zips only
#   monthly = monthly zips only
TYPE_INFO = {
    "klines": ("both", True),
    "premiumIndexKlines": ("both", True),
    "markPriceKlines": ("both", True),
    "indexPriceKlines": ("both", True),
    "aggTrades": ("both", False),
    "trades": ("both", False),
    "bookTicker": ("both", False),
    "bookDepth": ("daily", False),
    "metrics": ("daily", False),
    "fundingRate": ("monthly", False),
}

KLINE_COLS = ["open_time", "open", "high", "low", "close", "volume", "close_time", "quote_volume",
              "count", "taker_buy_volume", "taker_buy_quote_volume", "ignore"]
COLS = {  # used only when a file has no header row (older files)
    "klines": KLINE_COLS, "premiumIndexKlines": KLINE_COLS,
    "markPriceKlines": KLINE_COLS, "indexPriceKlines": KLINE_COLS,
    "aggTrades": ["agg_trade_id", "price", "quantity", "first_trade_id", "last_trade_id",
                  "transact_time", "is_buyer_maker"],
    "trades": ["id", "price", "qty", "quote_qty", "time", "is_buyer_maker"],
    "bookTicker": ["update_id", "best_bid_price", "best_bid_qty", "best_ask_price", "best_ask_qty",
                   "transaction_time", "event_time"],
    "bookDepth": ["timestamp", "percentage", "depth", "notional"],
    "metrics": ["create_time", "symbol", "sum_open_interest", "sum_open_interest_value",
                "count_toptrader_long_short_ratio", "sum_toptrader_long_short_ratio",
                "count_long_short_ratio", "sum_taker_long_short_vol_ratio"],
    "fundingRate": ["calc_time", "funding_interval_hours", "last_funding_rate"],
}
TIME_COL = {"aggTrades": "transact_time", "trades": "time", "bookTicker": "transaction_time",
            "bookDepth": "timestamp", "metrics": "create_time", "fundingRate": "calc_time"}
KEY_COLS = {"aggTrades": ["agg_trade_id"], "trades": ["id"], "bookTicker": ["update_id"],
            "bookDepth": ["timestamp", "percentage"]}


class Blocked(Exception):
    pass


_local = threading.local()


def http():
    if not hasattr(_local, "s"):
        _local.s = requests.Session()
        _local.s.headers["User-Agent"] = "aic-quant-data/1.0"
    return _local.s


def get_json(url, params=None, tries=5):
    for i in range(tries):
        try:
            r = http().get(url, params=params, timeout=30)
        except requests.RequestException:
            if i == tries - 1:
                raise
            time.sleep(2 ** i)
            continue
        if r.status_code in (403, 451):
            raise Blocked(f"HTTP {r.status_code} from {url}")
        if r.status_code in (418, 429) or r.status_code >= 500:
            time.sleep(int(r.headers.get("Retry-After", 2 ** i)))
            continue
        r.raise_for_status()
        return r.json()
    raise RuntimeError(f"giving up on {url}")


# --------------------------------------------------------------------------- universe

def cmd_universe(a):
    try:
        info = get_json(f"{FAPI}/fapi/v1/exchangeInfo")
        books = get_json(f"{FAPI}/fapi/v1/ticker/bookTicker")
    except Blocked as e:
        raise SystemExit(f"Binance blocked the request ({e}). This happens from US and some cloud IPs. "
                         "Run it from a normal German/EU connection without a VPN.")

    now_ms = int(time.time() * 1000)
    perps = [s for s in info["symbols"]
             if s.get("contractType") == "PERPETUAL" and s.get("quoteAsset") == "USDT"
             and s.get("status") == "TRADING" and s.get("underlyingType", "COIN") == "COIN"
             and s.get("baseAsset") not in STABLE_BASES and s["symbol"] not in set(a.exclude)]

    spread_now = {}
    for t in books:
        bid, ask = float(t["bidPrice"]), float(t["askPrice"])
        if bid > 0 and ask > 0:
            spread_now[t["symbol"]] = (ask - bid) / ((ask + bid) / 2) * 1e4

    print(f"Getting {a.vol_days} days of daily volume for {len(perps)} USDT perps (about a minute) ...")
    rows = []
    for i, s in enumerate(perps, 1):
        sym = s["symbol"]
        kl = get_json(f"{FAPI}/fapi/v1/klines",
                      {"symbol": sym, "interval": "1d", "limit": a.vol_days + 1})[:-1]  # drop unfinished day
        if kl:
            onboard = s.get("onboardDate", now_ms)
            rows.append({
                "symbol": sym,
                "median_daily_usd_vol": float(np.median([float(k[7]) for k in kl])),
                "spread_bps_now": round(spread_now.get(sym, np.nan), 2),
                "listed_days": int((now_ms - onboard) / 86_400_000),
                "onboard_date": datetime.fromtimestamp(onboard / 1000, timezone.utc).date().isoformat(),
            })
        if i % 100 == 0:
            print(f"  {i}/{len(perps)}")
        time.sleep(0.05)

    df = pd.DataFrame(rows).sort_values("median_daily_usd_vol", ascending=False).reset_index(drop=True)
    df.insert(0, "vol_rank", df.index + 1)
    df.to_csv("all_perps.csv", index=False)

    band = df[(df.median_daily_usd_vol >= a.min_vol) & (df.median_daily_usd_vol <= a.max_vol)
              & (df.listed_days >= a.min_listed_days) & (~df.symbol.isin(a.reference))]
    if a.max_spread_bps is not None:
        band = band[band.spread_bps_now <= a.max_spread_bps]
    n_match = len(band)
    if len(band) > a.n:  # spread the picks evenly over the volume band
        band = band.iloc[np.linspace(0, len(band) - 1, a.n).round().astype(int)]

    uni = pd.concat([df[df.symbol.isin(a.reference)].assign(tradable=False), band.assign(tradable=True)])
    uni.to_csv(a.out, index=False)

    show = uni.assign(vol_musd=(uni.median_daily_usd_vol / 1e6).round(1))
    print(show[["vol_rank", "symbol", "tradable", "vol_musd", "spread_bps_now", "listed_days"]]
          .to_string(index=False))
    print(f"\n{int(uni.tradable.sum())} tradable coins (+{int((~uni.tradable).sum())} reference) -> {a.out}")
    print(f"{n_match} coins matched the band ${a.min_vol / 1e6:g}M-${a.max_vol / 1e6:g}M/day "
          f"and >= {a.min_listed_days} days listed. Full ranking -> all_perps.csv")


# --------------------------------------------------------------------------- download

def next_month(d):
    return (d.replace(day=28) + timedelta(days=4)).replace(day=1)


def file_url(dtype, sym, period, stamp, interval):
    if TYPE_INFO[dtype][1]:
        return f"{VISION}/{period}/{dtype}/{sym}/{interval}/{sym}-{interval}-{stamp}.zip"
    return f"{VISION}/{period}/{dtype}/{sym}/{sym}-{dtype}-{stamp}.zip"


def raw_dir(dtype, sym, interval):
    d = DATA / "raw" / dtype
    return (d / interval if TYPE_INFO[dtype][1] else d) / sym


def plan(dtype, sym, start, end, interval, today):
    """List of (url, local_path, daily_fallback_jobs)."""
    mode = TYPE_INFO[dtype][0]
    folder = raw_dir(dtype, sym, interval)

    def job(period, stamp, fallback=()):
        u = file_url(dtype, sym, period, stamp, interval)
        return (u, folder / u.rsplit("/", 1)[1], list(fallback))

    jobs, m = [], start.replace(day=1)
    while m <= end:
        days = [m + timedelta(i) for i in range((next_month(m) - m).days)]
        daily = [job("daily", d.isoformat()) for d in days if start <= d <= end]
        finished = next_month(m) <= today
        if mode == "daily" or (mode == "both" and not finished):
            jobs += daily
        elif finished:  # monthly file; for "both" fall back to daily files if it isn't out yet
            jobs.append(job("monthly", m.strftime("%Y-%m"), daily if mode == "both" else ()))
        m = next_month(m)
    return jobs


def fetch(url, path):
    if path.exists():
        return "have"
    for i in range(5):
        try:
            r = http().get(url, timeout=120)
        except requests.RequestException:
            time.sleep(2 ** i)
            continue
        if r.status_code in (403, 404):  # not published (coin not listed yet, type discontinued, ...)
            return "missing"
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(2 ** i)
            continue
        r.raise_for_status()
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".part")
        tmp.write_bytes(r.content)
        tmp.replace(path)
        return "ok"
    return "error"


def run_jobs(jobs, workers, label):
    stats, fallbacks = {}, []
    with ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(fetch, u, p): fb for u, p, fb in jobs}
        for n, f in enumerate(as_completed(futs), 1):
            res = f.result()
            if res == "missing" and futs[f]:
                fallbacks += futs[f]
                res = "monthly->daily"
            stats[res] = stats.get(res, 0) + 1
            if n % 500 == 0:
                print(f"    {label}: {n}/{len(jobs)} files")
    return stats, fallbacks


def cmd_download(a):
    if a.symbols:
        syms = a.symbols
    else:
        df_uni = pd.read_csv(a.universe)
        # Apply filters if columns exist
        if "median_daily_usd_vol" in df_uni.columns and hasattr(a, "min_vol"):
            df_uni = df_uni[df_uni.median_daily_usd_vol >= a.min_vol]
        if "listed_days" in df_uni.columns and hasattr(a, "min_listed_days"):
            df_uni = df_uni[df_uni.listed_days >= a.min_listed_days]
        if "tradable" in df_uni.columns:
            syms = df_uni[df_uni.tradable].symbol.tolist()
        else:
            syms = df_uni.symbol.tolist()

    today = datetime.now(timezone.utc).date()
    end = today - timedelta(days=1)
    if a.start:
        start = date.fromisoformat(a.start)
    else:
        start = today.replace(day=1)
        for _ in range(a.months):
            start = (start - timedelta(days=1)).replace(day=1)
    print(f"{len(syms)} symbols, {start} -> {end}, types: {' '.join(a.types)}")

    for dtype in a.types:
        if dtype not in TYPE_INFO:
            print(f"  unknown type '{dtype}', skipping (choose from {', '.join(TYPE_INFO)})")
            continue
        jobs = [j for s in syms for j in plan(dtype, s, start, end, a.interval, today)]
        stats, fallbacks = run_jobs(jobs, a.workers, dtype)
        if fallbacks:
            s2, _ = run_jobs(fallbacks, a.workers, f"{dtype} daily")
            for k, v in s2.items():
                stats[k] = stats.get(k, 0) + v
        print(f"  {dtype:20s} " + "  ".join(f"{k}={v}" for k, v in sorted(stats.items())))
        if not a.no_parquet:
            for s in syms:
                build_parquet(dtype, s, a.interval, start)
    print(f"Done. Per-coin files are in {(DATA / 'parquet').resolve()}")


# --------------------------------------------------------------------------- parquet

def parquet_path(dtype, sym, interval):
    name = f"{dtype}_{interval}" if TYPE_INFO[dtype][1] else dtype
    return DATA / "parquet" / name / f"{sym}.parquet"


def read_zip(path, dtype):
    with zipfile.ZipFile(path) as z:
        raw = z.read(z.namelist()[0])
    if not raw.strip():
        return None
    first = raw.split(b"\n", 1)[0].decode(errors="ignore").split(",")[0]
    has_header = not any(ch.isdigit() for ch in first)
    df = pd.read_csv(io.BytesIO(raw), header=0 if has_header else None)
    if not has_header:
        cols = COLS.get(dtype)
        df.columns = cols if cols and len(cols) == df.shape[1] else [f"c{i}" for i in range(df.shape[1])]
    return df


def to_utc(s):
    if pd.api.types.is_numeric_dtype(s):
        s = s.astype("int64")
        s = s.where(s < 10 ** 14, s // 1000)  # some newer files use microseconds
        return pd.to_datetime(s, unit="ms", utc=True)
    return pd.to_datetime(s, utc=True)


def funding_from_rest(sym, parts, start):
    """data.binance.vision has funding only as monthly files, so fill the rest from the REST API."""
    last = max((int(p["calc_time"].max()) for p in parts if "calc_time" in p), default=None)
    t = last + 60_000 if last else int(datetime(start.year, start.month, start.day,
                                                tzinfo=timezone.utc).timestamp() * 1000)
    rows = []
    try:
        while True:
            batch = get_json(f"{FAPI}/fapi/v1/fundingRate", {"symbol": sym, "startTime": t, "limit": 1000})
            rows += batch
            if len(batch) < 1000:
                break
            t = batch[-1]["fundingTime"] + 1
    except Blocked as e:
        print(f"    {sym}: recent funding not filled ({e})")
    if not rows:
        return None
    df = pd.DataFrame(rows)
    return pd.DataFrame({"calc_time": df.fundingTime.astype("int64"), "funding_interval_hours": np.nan,
                         "last_funding_rate": df.fundingRate.astype(float)})


def build_parquet(dtype, sym, interval, start):
    parts = []
    for f in sorted(raw_dir(dtype, sym, interval).glob("*.zip")):
        try:
            df = read_zip(f, dtype)
        except (zipfile.BadZipFile, pd.errors.ParserError) as e:
            print(f"    broken file {f.name} ({e}) - deleted, re-run download")
            f.unlink()
            continue
        if df is not None and len(df):
            parts.append(df)
    if dtype == "fundingRate":
        parts.append(funding_from_rest(sym, parts, start))
    parts = [p for p in parts if p is not None and len(p)]
    if not parts:
        return
    df = pd.concat(parts, ignore_index=True)
    df = df.drop(columns=[c for c in ("ignore",) if c in df])
    tcol = TIME_COL.get(dtype, "open_time")
    df.insert(0, "ts", to_utc(df[tcol]))
    if "is_buyer_maker" in df:
        df["is_buyer_maker"] = df["is_buyer_maker"].astype(str).str.lower().eq("true")
    df = df.drop_duplicates(subset=KEY_COLS.get(dtype, [tcol])).sort_values("ts").reset_index(drop=True)
    out = parquet_path(dtype, sym, interval)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)


# --------------------------------------------------------------------------- quicklook

def load(name, sym):
    p = DATA / "parquet" / name / f"{sym}.parquet"
    return pd.read_parquet(p) if p.exists() else None


def trade_spread_bps(t, bucket="5s"):
    """Spread estimate from trades alone. In each short time bucket: VWAP of buyer-initiated trades
    (they paid the ask) minus VWAP of seller-initiated trades (they hit the bid), relative to mid."""
    g = (pd.DataFrame({"b": t.ts.dt.floor(bucket),
                       "side": np.where(t.is_buyer_maker, "sell", "buy"),
                       "pq": t.price * t.quantity, "q": t.quantity})
         .groupby(["b", "side"])[["pq", "q"]].sum())
    vwap = (g.pq / g.q).unstack("side")
    if "buy" not in vwap or "sell" not in vwap:
        return np.nan
    vwap = vwap.dropna()
    if vwap.empty:
        return np.nan
    return round(float(((vwap.buy - vwap.sell) / ((vwap.buy + vwap.sell) / 2) * 1e4).median()), 2)


def cmd_quicklook(a):
    uni = pd.read_csv(a.universe)
    rows, near_pct = [], None
    for sym in uni.symbol:
        r = {"symbol": sym}
        k = load(f"klines_{a.interval}", sym)
        if k is not None and len(k):
            day = k.ts.dt.floor("D")
            n_days = day.nunique()
            r["days"] = n_days
            r["vol_musd_day"] = round(k.groupby(day).quote_volume.sum().median() / 1e6, 2)
            r["dead_bars_pct"] = round(100 * (k["count"] == 0).mean(), 2)  # bars with zero trades
            r["volatility_pct_day"] = round(np.log(k.close).diff().std() * np.sqrt(len(k) / n_days) * 100, 2)
        bd = load("bookDepth", sym)
        if bd is not None and len(bd):
            near_pct = bd.percentage.abs().min()
            near = bd[bd.percentage.abs() == near_pct]
            r["near_depth_kusd"] = round(near.groupby("ts").notional.sum().median() / 1e3, 1)
        bt = load("bookTicker", sym)
        if bt is not None and len(bt):
            mid = (bt.best_bid_price + bt.best_ask_price) / 2
            r["spread_bps_book"] = round(float(((bt.best_ask_price - bt.best_bid_price) / mid * 1e4).median()), 2)
            r["book_last_day"] = str(bt.ts.max().date())
        t = load("aggTrades", sym)
        if t is not None and len(t):
            r["spread_bps_trades"] = trade_spread_bps(t)
        rows.append(r)
    out = pd.DataFrame(rows)
    out.to_csv("quicklook.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_rows", 500, "display.max_columns", 20):
        print(out.to_string(index=False))
    print("\nvol_musd_day = median daily volume ($M), dead_bars_pct = bars with zero trades")
    if near_pct is not None:
        print(f"near_depth_kusd = median $k resting within +-{near_pct:g}% of mid (bids + asks)")
    print("spread_bps_book = real spread from bookTicker, spread_bps_trades = estimate from aggTrades")
    print("-> quicklook.csv")


# --------------------------------------------------------------------------- main

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    u = sub.add_parser("universe", help="pick small/mid-cap USDT perps by volume")
    u.add_argument("--n", type=int, default=40, help="number of tradable coins (default 40)")
    u.add_argument("--min-vol", type=float, default=10e6, help="min median daily $ volume (default 10e6 / $10M)")
    u.add_argument("--max-vol", type=float, default=100e6, help="max median daily $ volume (default 100e6)")
    u.add_argument("--min-listed-days", type=int, default=180, help="min days since listing (default 180 / 6 months)")
    u.add_argument("--max-spread-bps", type=float, default=None, help="drop coins with a wider spread right now")
    u.add_argument("--vol-days", type=int, default=30, help="days used for the median volume (default 30)")
    u.add_argument("--reference", nargs="*", default=["BTCUSDT", "ETHUSDT"], help="data-only coins")
    u.add_argument("--exclude", nargs="*", default=[], help="symbols to leave out")
    u.add_argument("--out", default="universe.csv")

    d = sub.add_parser("download", help="download data.binance.vision files for the universe")
    d.add_argument("--universe", default="universe.csv")
    d.add_argument("--symbols", nargs="*", help="use these symbols instead of universe.csv")
    d.add_argument("--min-vol", type=float, default=10e6, help="min median daily $ volume filter (default 10e6 / $10M)")
    d.add_argument("--min-listed-days", type=int, default=180, help="min days listed filter (default 180 / 6 months)")
    d.add_argument("--months", type=int, default=3, help="full months back, plus this month (default 3)")
    d.add_argument("--start", help="start date YYYY-MM-DD (overrides --months)")
    d.add_argument("--types", nargs="*", default=DEFAULT_TYPES, help=f"default: {' '.join(DEFAULT_TYPES)}")
    d.add_argument("--interval", default="1m", help="kline interval (default 1m)")
    d.add_argument("--workers", type=int, default=8)
    d.add_argument("--no-parquet", action="store_true", help="only download the zips")

    q = sub.add_parser("quicklook", help="summary table per coin")
    q.add_argument("--universe", default="universe.csv")
    q.add_argument("--interval", default="1m")

    a = p.parse_args()
    {"universe": cmd_universe, "download": cmd_download, "quicklook": cmd_quicklook}[a.cmd](a)


if __name__ == "__main__":
    main()