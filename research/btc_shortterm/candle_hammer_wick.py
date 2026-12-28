"""Hammer upper-wick relaxation sweep, BTC+ETH 5m. Local only.
User: hammer upper wick can be a bit longer. Previous round cap was
upper <= 0.5*body (lower >= 2*body). Sweep caps: 0.2 / 0.5 / 1.0 x body,
<= lower/3, unlimited. Symmetric for shooting star (lower-wick cap).
Trend backgrounds same as strict round: 'strict' (z12>=1 + EMA20/50 same
side + near 12-bar extreme) and 'ret12_0.5pct'. Control: same trend, any
bar bet reversal (strict control was 54.15%).
Signal at close, bet next bar. Eval 2025-2026.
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

CAPS = ["0.2body", "0.5body", "1.0body", "lower_third", "unlimited"]

def build(df):
    df = df.copy()
    o,h,l,c = df.open, df.high, df.low, df.close
    body = (c-o).abs()
    upper = h - np.maximum(o,c); lower = np.minimum(o,c) - l

    def hammer(cap):
        base = (lower >= 2*body) & (body > 0)
        if cap == "0.2body": return base & (upper <= 0.2*body)
        if cap == "0.5body": return base & (upper <= 0.5*body)
        if cap == "1.0body": return base & (upper <= 1.0*body)
        if cap == "lower_third": return base & (upper <= lower/3)
        return base  # unlimited
    def star(cap):  # shooting star: upper>=2body, lower cap symmetric
        base = (upper >= 2*body) & (body > 0)
        if cap == "0.2body": return base & (lower <= 0.2*body)
        if cap == "0.5body": return base & (lower <= 0.5*body)
        if cap == "1.0body": return base & (lower <= 1.0*body)
        if cap == "lower_third": return base & (lower <= upper/3)
        return base

    ret1 = np.log(c/c.shift(1)); ret12 = np.log(c/c.shift(12))
    sd48 = ret1.rolling(48).std(); z12 = ret12/(sd48*np.sqrt(12))
    ema20 = c.ewm(span=20, adjust=False).mean()
    ema50 = c.ewm(span=50, adjust=False).mean()
    near_low = l <= l.shift(1).rolling(12).min()*1.001
    near_high = h >= h.shift(1).rolling(12).max()*0.999
    dn = {"strict": (z12 <= -1.0) & (c < ema20) & (c < ema50) & near_low,
          "ret12_0.5pct": ret12 <= -0.005}
    up = {"strict": (z12 >= 1.0) & (c > ema20) & (c > ema50) & near_high,
          "ret12_0.5pct": ret12 >= 0.005}

    sig = {}
    for ctx in dn:
        sig[f"control_{ctx}"] = np.where(dn[ctx], 1, np.where(up[ctx], -1, 0))
        for cap in CAPS:
            hm, st = hammer(cap), star(cap)
            sig[f"hammer_{ctx}_{cap}"] = np.where(hm & dn[ctx], 1, 0)
            sig[f"star_{ctx}_{cap}"] = np.where(st & up[ctx], -1, 0)
            sig[f"combined_{ctx}_{cap}"] = np.where(hm & dn[ctx], 1,
                                            np.where(st & up[ctx], -1, 0))
    return df, sig

def bets(df, direction, coin):
    nxt_up = (df["close"].shift(-1) > df["open"].shift(-1)).values
    nxt_dn = (df["close"].shift(-1) < df["open"].shift(-1)).values
    win = np.where(direction==1, nxt_up, np.where(direction==-1, nxt_dn, False))
    m = (direction!=0) & (df["dt"].dt.year>=2025).values
    m[-1] = False
    sub = pd.DataFrame({"dt": df["dt"].values[m], "dir": direction[m],
                        "win": win[m], "coin": coin})
    sub["dt"] = pd.to_datetime(sub["dt"], utc=True)
    return sub

all_bets, days = {}, None
for coin in ("BTC","ETH"):
    df = load(coin)
    ev = df[df["dt"].dt.year>=2025]
    d = (ev["dt"].iloc[-1]-ev["dt"].iloc[0]).days + 1
    days = d if days is None else max(days, d)
    df, sigs = build(df)
    for k,v in sigs.items():
        all_bets.setdefault(k, []).append(bets(df, v, coin))

def agg(s):
    return {"n": int(len(s)), "per_day": round(len(s)/days,2),
            "win_rate": round(100*s["win"].mean(),2) if len(s) else None}

results = {}
for k, parts in all_bets.items():
    sub = pd.concat(parts, ignore_index=True)
    results[k] = {"all": agg(sub),
                  "2025": agg(sub[sub["dt"].dt.year==2025]),
                  "2026": agg(sub[sub["dt"].dt.year==2026]),
                  "BTC": agg(sub[sub.coin=="BTC"]), "ETH": agg(sub[sub.coin=="ETH"])}

with open("candle_hammer_wick_results.json","w") as f:
    json.dump({"days": days, "results": results}, f, indent=1)

print(f"eval days={days}")
for ctx in ("strict","ret12_0.5pct"):
    ctl = results[f"control_{ctx}"]["all"]
    print(f"\n== {ctx} == control any-bar: {ctl['per_day']}/day {ctl['win_rate']}% n={ctl['n']}")
    print(f"{'cap':14s} {'comb/day':>8s} {'comb%':>6s} {'2025':>6s} {'2026':>6s} | {'ham/day':>7s} {'ham%':>6s} {'25/26':>13s} | {'star/day':>8s} {'star%':>6s} {'25/26':>13s}")
    for cap in CAPS:
        cb, hm, st = (results[f"combined_{ctx}_{cap}"], results[f"hammer_{ctx}_{cap}"],
                      results[f"star_{ctx}_{cap}"])
        print(f"{cap:14s} {cb['all']['per_day']:8.2f} {cb['all']['win_rate']:6.2f} "
              f"{cb['2025']['win_rate']:6.2f} {cb['2026']['win_rate']:6.2f} | "
              f"{hm['all']['per_day']:7.2f} {hm['all']['win_rate']:6.2f} "
              f"{hm['2025']['win_rate']:6.2f}/{hm['2026']['win_rate']:<6.2f} | "
              f"{st['all']['per_day']:8.2f} {st['all']['win_rate']:6.2f} "
              f"{st['2025']['win_rate']:6.2f}/{st['2026']['win_rate']:<6.2f}")
