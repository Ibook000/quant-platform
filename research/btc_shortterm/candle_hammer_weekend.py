"""Hammer/shooting-star strict-trend, WEEKEND ONLY, BTC+ETH 5m. Local only.
Same definitions as candle_hammer_wick.py (strict ctx + ret12_0.5pct ctx,
caps 0.5body / unlimited), filtered to signal bars on UTC Sat/Sun.
Control: same weekend trend background, any bar bet reversal.
Reference: RSI14 cross 70/30 weekend (known ~58.3%).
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

def rsi_wilder(close, n=14):
    delta = close.diff()
    gain = delta.clip(lower=0); loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1/n, adjust=False, min_periods=n).mean()
    avg_loss = loss.ewm(alpha=1/n, adjust=False, min_periods=n).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - 100/(1+rs)

CAPS = ["0.5body", "unlimited"]

def build(df):
    df = df.copy()
    o,h,l,c = df.open, df.high, df.low, df.close
    body = (c-o).abs()
    upper = h - np.maximum(o,c); lower = np.minimum(o,c) - l

    def hammer(cap):
        base = (lower >= 2*body) & (body > 0)
        return base & (upper <= 0.5*body) if cap == "0.5body" else base
    def star(cap):
        base = (upper >= 2*body) & (body > 0)
        return base & (lower <= 0.5*body) if cap == "0.5body" else base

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
    r = rsi_wilder(c); rp = r.shift(1)
    sig["rsi_cross"] = np.where((rp<=70)&(r>70), -1, np.where((rp>=30)&(r<30), 1, 0))
    return df, sig

def bets(df, direction, coin):
    nxt_up = (df["close"].shift(-1) > df["open"].shift(-1)).values
    nxt_dn = (df["close"].shift(-1) < df["open"].shift(-1)).values
    win = np.where(direction==1, nxt_up, np.where(direction==-1, nxt_dn, False))
    dow = df["dt"].dt.dayofweek.values  # Mon=0 .. Sat=5 Sun=6, UTC
    m = (direction!=0) & (df["dt"].dt.year>=2025).values & (dow>=5)
    m[-1] = False
    sub = pd.DataFrame({"dt": df["dt"].values[m], "dir": direction[m],
                        "win": win[m], "coin": coin})
    sub["dt"] = pd.to_datetime(sub["dt"], utc=True)
    return sub

all_bets, days, wk_days = {}, None, None
for coin in ("BTC","ETH"):
    df = load(coin)
    ev = df[df["dt"].dt.year>=2025]
    d = (ev["dt"].iloc[-1]-ev["dt"].iloc[0]).days + 1
    days = d if days is None else max(days, d)
    wk = ev[ev["dt"].dt.dayofweek>=5]["dt"].dt.date.nunique()
    wk_days = wk if wk_days is None else max(wk_days, wk)
    df, sigs = build(df)
    for k,v in sigs.items():
        all_bets.setdefault(k, []).append(bets(df, v, coin))

def agg(s):
    return {"n": int(len(s)),
            "per_wk_day": round(len(s)/wk_days,2),
            "per_day": round(len(s)/days,2),
            "win_rate": round(100*s["win"].mean(),2) if len(s) else None}

results = {}
for k, parts in all_bets.items():
    sub = pd.concat(parts, ignore_index=True)
    results[k] = {"all": agg(sub),
                  "2025": agg(sub[sub["dt"].dt.year==2025]),
                  "2026": agg(sub[sub["dt"].dt.year==2026]),
                  "BTC": agg(sub[sub.coin=="BTC"]), "ETH": agg(sub[sub.coin=="ETH"]),
                  "up": agg(sub[sub.dir==1]), "down": agg(sub[sub.dir==-1])}

with open("candle_hammer_weekend_results.json","w") as f:
    json.dump({"days": days, "weekend_days": int(wk_days), "results": results}, f, indent=1)

print(f"eval days={days} weekend_days={wk_days}")
for ctx in ("strict","ret12_0.5pct"):
    ctl = results[f"control_{ctx}"]
    print(f"\n== {ctx} WEEKEND == control any-bar: {ctl['all']['per_wk_day']}/wkday "
          f"{ctl['all']['win_rate']}% n={ctl['all']['n']} 2025/2026 "
          f"{ctl['2025']['win_rate']}/{ctl['2026']['win_rate']}")
    for cap in CAPS:
        cb, hm, st = (results[f"combined_{ctx}_{cap}"], results[f"hammer_{ctx}_{cap}"],
                      results[f"star_{ctx}_{cap}"])
        print(f"cap={cap}: combined {cb['all']['per_wk_day']}/wkday ({cb['all']['per_day']}/day) "
              f"{cb['all']['win_rate']}% n={cb['all']['n']} 25/26 {cb['2025']['win_rate']}/{cb['2026']['win_rate']} "
              f"BTC {cb['BTC']['win_rate']}% ETH {cb['ETH']['win_rate']}% "
              f"up {cb['up']['win_rate']}% down {cb['down']['win_rate']}%")
        print(f"  hammer {hm['all']['per_wk_day']}/wkday {hm['all']['win_rate']}% 25/26 {hm['2025']['win_rate']}/{hm['2026']['win_rate']} | "
              f"star {st['all']['per_wk_day']}/wkday {st['all']['win_rate']}% 25/26 {st['2025']['win_rate']}/{st['2026']['win_rate']}")
r = results["rsi_cross"]
print(f"\nRSI cross weekend ref: {r['all']['per_wk_day']}/wkday ({r['all']['per_day']}/day) "
      f"{r['all']['win_rate']}% n={r['all']['n']} 25/26 {r['2025']['win_rate']}/{r['2026']['win_rate']} "
      f"BTC {r['BTC']['win_rate']}% ETH {r['ETH']['win_rate']}% up {r['up']['win_rate']}% down {r['down']['win_rate']}%")
