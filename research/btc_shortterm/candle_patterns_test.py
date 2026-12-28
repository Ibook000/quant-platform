"""Reversal candlestick patterns test, BTC+ETH 5m/15m. Local only.
Signal confirmed at bar close, bet next bar direction (next close>open = up).
Patterns (standard definitions):
 body=|c-o|, upper=h-max(o,c), lower=min(o,c)-l, rng=h-l
 hammer:        lower>=2*body, upper<=0.5*body, body>0, after decline -> bet up
 inverted_hammer: upper>=2*body, lower<=0.5*body, after decline -> bet up
 shooting_star: upper>=2*body, lower<=0.5*body, after rise -> bet down
 hanging_man:   lower>=2*body, upper<=0.5*body, after rise -> bet down
 bull_engulf: prev bear, curr bull, open<=prev_close and close>=prev_open -> up
 bear_engulf: opposite -> down
 doji: body<=0.1*rng; after decline bet up / after rise bet down
 long_lower: lower>=0.6*rng -> up ; long_upper: upper>=0.6*rng -> down
Decline/rise = close vs close 5 bars ago (ret5 sign). Filters: RSI extreme, weekend.
"""
import glob, json
import numpy as np, pandas as pd

BASE = "data"

def load(coin):
    files = sorted(glob.glob(f"{BASE}/{coin}USDT-5m-20*.csv"))
    files = [f for f in files if "livecache" not in f]
    cols = ["ts","open","high","low","close","vol","close_ts","qvol","trades","taker_base","taker_quote","ignore"]
    df = pd.concat([pd.read_csv(f, header=None, names=cols) for f in files], ignore_index=True)
    df = df.drop_duplicates("ts").sort_values("ts").reset_index(drop=True)
    df["dt"] = pd.to_datetime(df["ts"], unit="us", utc=True)
    return df[["dt","open","high","low","close","vol"]]

def resample15(df):
    d = df.set_index("dt").resample("15min").agg(
        open=("open","first"), high=("high","max"), low=("low","min"),
        close=("close","last"), vol=("vol","sum")).dropna().reset_index()
    return d

def rsi_wilder(close, n=14):
    delta = close.diff()
    gain = delta.clip(lower=0); loss = -delta.clip(upper=0)
    ag = gain.ewm(alpha=1/n, adjust=False, min_periods=n).mean()
    al = loss.ewm(alpha=1/n, adjust=False, min_periods=n).mean()
    rs = ag / al.replace(0, np.nan)
    return 100 - 100/(1+rs)

def build(df):
    df = df.copy()
    o,h,l,c = df.open, df.high, df.low, df.close
    body = (c-o).abs(); rng = (h-l).replace(0, np.nan)
    upper = h - np.maximum(o,c); lower = np.minimum(o,c) - l
    df["rsi"] = rsi_wilder(c)
    ret5 = np.log(c / c.shift(5))
    decline = ret5 < 0; rise = ret5 > 0
    # strong prior move: |ret5| above its 48-bar median abs
    strong = ret5.abs() > ret5.abs().rolling(48).median()
    small_upper = upper <= 0.5*body; small_lower = lower <= 0.5*body
    long_lower_shape = (lower >= 2*body) & small_upper & (body > 0)
    long_upper_shape = (upper >= 2*body) & small_lower & (body > 0)
    prev_bear = c.shift(1) < o.shift(1); prev_bull = c.shift(1) > o.shift(1)
    bull_eng = prev_bear & (c > o) & (o <= c.shift(1)) & (c >= o.shift(1))
    bear_eng = prev_bull & (c < o) & (o >= c.shift(1)) & (c <= o.shift(1))
    doji = body <= 0.1*rng
    sig = {}
    def S(up_mask, dn_mask):
        return np.where(up_mask, 1, np.where(dn_mask, -1, 0))
    sig["hammer"] = S(long_lower_shape & decline, pd.Series(False, index=df.index))
    sig["inv_hammer"] = S(long_upper_shape & decline, pd.Series(False, index=df.index))
    sig["shooting_star"] = S(pd.Series(False, index=df.index), long_upper_shape & rise)
    sig["hanging_man"] = S(pd.Series(False, index=df.index), long_lower_shape & rise)
    sig["hammer_nopos"] = S(long_lower_shape, pd.Series(False, index=df.index))
    sig["shooting_nopos"] = S(pd.Series(False, index=df.index), long_upper_shape)
    sig["bull_engulf"] = S(bull_eng, pd.Series(False, index=df.index))
    sig["bear_engulf"] = S(pd.Series(False, index=df.index), bear_eng)
    sig["engulf_both"] = S(bull_eng, bear_eng)
    sig["doji_rev"] = S(doji & decline, doji & rise)
    sig["long_shadow"] = S(lower >= 0.6*rng, upper >= 0.6*rng)
    sig["hammer_star"] = S(long_lower_shape & decline, long_upper_shape & rise)
    sig["all_patterns"] = S(
        (long_lower_shape & decline) | (long_upper_shape & decline) | bull_eng,
        (long_upper_shape & rise) | (long_lower_shape & rise) | bear_eng)
    # filtered variants of the combined set
    base_up = (long_lower_shape & decline) | (long_upper_shape & decline) | bull_eng
    base_dn = (long_upper_shape & rise) | (long_lower_shape & rise) | bear_eng
    sig["all_strong_prior"] = S(base_up & strong, base_dn & strong)
    sig["all_rsi_extreme"] = S(base_up & (df.rsi < 40), base_dn & (df.rsi > 60))
    sig["all_rsi_deep"] = S(base_up & (df.rsi < 35), base_dn & (df.rsi > 65))
    sig["hammer_strong"] = S(long_lower_shape & decline & strong, pd.Series(False, index=df.index))
    sig["hammer_rsi40"] = S(long_lower_shape & decline & (df.rsi < 40), pd.Series(False, index=df.index))
    sig["engulf_strong"] = S(bull_eng & strong, bear_eng & strong)
    sig["engulf_rsi"] = S(bull_eng & (df.rsi < 40), bear_eng & (df.rsi > 60))
    return df, sig

def stats(df, direction):
    nxt_up = (df["close"].shift(-1) > df["open"].shift(-1)).values
    nxt_dn = (df["close"].shift(-1) < df["open"].shift(-1)).values
    win = np.where(direction==1, nxt_up, np.where(direction==-1, nxt_dn, False))
    # evaluation period 2025-2026 only
    m = (direction!=0) & df["rsi"].notna().values & (df["dt"].dt.year>=2025).values
    m[-1] = False
    sub = pd.DataFrame({"dt": df["dt"].values[m], "dir": direction[m], "win": win[m]})
    sub["dt"] = pd.to_datetime(sub["dt"], utc=True)
    days = 730  # 2025+2026 approx (2026 data to Nov, use actual span below)
    ev = df[df["dt"].dt.year>=2025]
    days = (ev["dt"].iloc[-1]-ev["dt"].iloc[0]).days + 1
    def agg(s):
        return {"n": int(len(s)), "per_day": round(len(s)/days,2),
                "win_rate": round(100*s["win"].mean(),2) if len(s) else None}
    out = {"all": agg(sub)}
    for y in (2025,2026):
        out[str(y)] = agg(sub[sub["dt"].dt.year==y])
    wk = sub["dt"].dt.dayofweek>=5
    out["weekend"] = agg(sub[wk]); out["weekday"] = agg(sub[~wk])
    out["bet_up"] = agg(sub[sub["dir"]==1]); out["bet_down"] = agg(sub[sub["dir"]==-1])
    return out

results = {}
for tf in ("5m","15m"):
    for coin in ("BTC","ETH"):
        df = load(coin)
        if tf == "15m":
            df = resample15(df)
        df, sigs = build(df)
        results[f"{tf}_{coin}"] = {k: stats(df, v) for k,v in sigs.items()}
    # combined coins: pool by summing n/wins approx via weighted
    comb = {}
    for k in results[f"{tf}_BTC"]:
        comb[k] = {}
        for part in results[f"{tf}_BTC"][k]:
            n = results[f"{tf}_BTC"][k][part]["n"] + results[f"{tf}_ETH"][k][part]["n"]
            w = sum((results[f"{tf}_{c}"][k][part]["win_rate"] or 0)*results[f"{tf}_{c}"][k][part]["n"] for c in ("BTC","ETH"))
            comb[k][part] = {"n": n, "per_day": round(results[f"{tf}_BTC"][k][part]["per_day"]+results[f"{tf}_ETH"][k][part]["per_day"],2),
                             "win_rate": round(w/n,2) if n else None}
    results[f"{tf}_BOTH"] = comb

with open("candle_patterns_results.json","w") as f:
    json.dump(results, f, indent=1)

for tf in ("5m","15m"):
    print(f"\n=== {tf} BTC+ETH ===")
    print(f"{'pattern':22s} {'/day':>6s} {'win%':>6s} {'2025':>6s} {'2026':>6s} {'wknd':>6s} {'wkday':>6s} {'n':>7s}")
    for k,v in results[f"{tf}_BOTH"].items():
        a=v["all"]
        print(f"{k:22s} {a['per_day']:6.2f} {a['win_rate'] or 0:6.2f} {v['2025']['win_rate'] or 0:6.2f} {v['2026']['win_rate'] or 0:6.2f} {v['weekend']['win_rate'] or 0:6.2f} {v['weekday']['win_rate'] or 0:6.2f} {a['n']:7d}")
