"""Strict-trend hammer / inverted-hammer retest, BTC+ETH 5m. Local only.
User clarification: hammer in a downtrend -> bet next bar up;
inverted hammer in an uptrend -> bet next bar down (same shape as shooting
star; in an uptrend the classic name is shooting star, inverted hammer is
the same shape at a bottom betting up -- here we follow user's direction).
Previous round used loose trend (ret5 sign only): hammer 50.44%, inv 51.20%.
This round: strict trend tiers + control (same trend, no pattern).
Signal at bar close, bet next bar (next close>open = up). Eval 2025-2026.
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

def build(df):
    df = df.copy()
    o,h,l,c = df.open, df.high, df.low, df.close
    body = (c-o).abs(); rng = (h-l).replace(0, np.nan)
    upper = h - np.maximum(o,c); lower = np.minimum(o,c) - l
    hammer_shape = (lower >= 2*body) & (upper <= 0.5*body) & (body > 0)
    inv_shape    = (upper >= 2*body) & (lower <= 0.5*body) & (body > 0)
    # stricter shape: shadow dominates range
    hammer_strict_shape = hammer_shape & (lower >= 0.6*rng)
    inv_strict_shape    = inv_shape & (upper >= 0.6*rng)

    ret1 = np.log(c/c.shift(1))
    ret6 = np.log(c/c.shift(6)); ret12 = np.log(c/c.shift(12))
    sd48 = ret1.rolling(48).std()
    z12 = ret12/(sd48*np.sqrt(12))
    ema20 = c.ewm(span=20, adjust=False).mean()
    ema50 = c.ewm(span=50, adjust=False).mean()
    # prior consecutive down/up closes (3 bars before pattern bar)
    down_bar = (c < o).astype(int); up_bar = (c > o).astype(int)
    prior_down3 = (down_bar.shift(1)+down_bar.shift(2)+down_bar.shift(3)) == 3
    prior_up3   = (up_bar.shift(1)+up_bar.shift(2)+up_bar.shift(3)) == 3
    prior_low12 = l.shift(1).rolling(12).min()
    prior_high12 = h.shift(1).rolling(12).max()
    new_low = l <= prior_low12
    near_low = l <= prior_low12*1.001
    new_high = h >= prior_high12
    near_high = h >= prior_high12*0.999

    # downtrend tiers (for hammer -> up)
    dn = {}
    dn["ret6_ret12"] = (ret6 < 0) & (ret12 < 0)
    dn["ret12_0.3pct"] = ret12 <= -0.003
    dn["ret12_0.5pct"] = ret12 <= -0.005
    dn["z12_1"] = z12 <= -1.0
    dn["ema20_50"] = (c < ema20) & (c < ema50)
    dn["prior3"] = prior_down3
    dn["new_extreme12"] = new_low
    dn["near_extreme12"] = near_low
    dn["moderate"] = (ret12 < 0) & (c < ema20)
    dn["strict"] = (z12 <= -1.0) & (c < ema20) & (c < ema50) & near_low
    dn["strict2"] = (ret12 <= -0.003) & (c < ema50) & prior_down3
    dn["all_tiers"] = dn["ret6_ret12"] & dn["ema20_50"] & prior_down3 & near_low
    # uptrend tiers (for inverted hammer -> down), symmetric
    up = {}
    up["ret6_ret12"] = (ret6 > 0) & (ret12 > 0)
    up["ret12_0.3pct"] = ret12 >= 0.003
    up["ret12_0.5pct"] = ret12 >= 0.005
    up["z12_1"] = z12 >= 1.0
    up["ema20_50"] = (c > ema20) & (c > ema50)
    up["prior3"] = prior_up3
    up["new_extreme12"] = new_high
    up["near_extreme12"] = near_high
    up["moderate"] = (ret12 > 0) & (c > ema20)
    up["strict"] = (z12 >= 1.0) & (c > ema20) & (c > ema50) & near_high
    up["strict2"] = (ret12 >= 0.003) & (c > ema50) & prior_up3
    up["all_tiers"] = up["ret6_ret12"] & up["ema20_50"] & prior_up3 & near_high

    sig = {}
    for k in dn:
        sig[f"hammer_{k}"] = np.where(hammer_shape & dn[k], 1, 0)
        sig[f"invhammer_{k}"] = np.where(inv_shape & up[k], -1, 0)
        sig[f"combined_{k}"] = np.where(hammer_shape & dn[k], 1,
                                np.where(inv_shape & up[k], -1, 0))
        # control: same trend background, ANY bar bet reversal
        sig[f"control_{k}"] = np.where(dn[k], 1, np.where(up[k], -1, 0))
        # control excluding pattern bars
        sig[f"control_nopat_{k}"] = np.where(dn[k] & ~hammer_shape, 1,
                                    np.where(up[k] & ~inv_shape, -1, 0))
    sig["combined_strict_shape_strict_trend"] = np.where(
        hammer_strict_shape & dn["strict"], 1,
        np.where(inv_strict_shape & up["strict"], -1, 0))
    sig["combined_strict_shape_moderate"] = np.where(
        hammer_strict_shape & dn["moderate"], 1,
        np.where(inv_strict_shape & up["moderate"], -1, 0))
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

all_bets = {}
days = None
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
    wk = sub["dt"].dt.dayofweek>=5
    results[k] = {
        "all": agg(sub),
        "2025": agg(sub[sub["dt"].dt.year==2025]),
        "2026": agg(sub[sub["dt"].dt.year==2026]),
        "weekend": agg(sub[wk]), "weekday": agg(sub[~wk]),
        "BTC": agg(sub[sub.coin=="BTC"]), "ETH": agg(sub[sub.coin=="ETH"]),
        "bet_up": agg(sub[sub.dir==1]), "bet_down": agg(sub[sub.dir==-1]),
    }

with open("candle_hammer_strict_results.json","w") as f:
    json.dump({"days": days, "results": results}, f, indent=1)

print(f"eval days={days}")
print(f"{'variant':42s} {'/day':>7s} {'win%':>6s} {'2025':>6s} {'2026':>6s} {'wknd':>6s} {'wkday':>6s} {'BTC':>6s} {'ETH':>6s} {'n':>7s}")
for k,v in results.items():
    a=v["all"]
    print(f"{k:42s} {a['per_day']:7.2f} {a['win_rate'] or 0:6.2f} {v['2025']['win_rate'] or 0:6.2f} {v['2026']['win_rate'] or 0:6.2f} {v['weekend']['win_rate'] or 0:6.2f} {v['weekday']['win_rate'] or 0:6.2f} {v['BTC']['win_rate'] or 0:6.2f} {v['ETH']['win_rate'] or 0:6.2f} {a['n']:7d}")
