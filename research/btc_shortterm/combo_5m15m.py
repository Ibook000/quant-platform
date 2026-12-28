"""BTC 5m new filters + 5m/15m combo. Local only, no GitHub sync.

5m: restrained LightGBM quarterly WF 2025-2026, enhanced features (same as 15m).
New filters transplanted at same clock horizons: EMA20/50/200 on 15m
= EMA60/150/600 on 5m; SuperTrend ATR period 10x15m = 30x5m, near = |dist|<0.2%.
EMA50-near threshold = pre-2025 quartile of |dev| (causal, as in new_filters).
Combo aligned by window start S: 15m bet covers [S,S+15), 5m bets [S,S+5) etc.
Chainlink check: base-feature restrained LGBM trained 2024-2025, Binance 10s
bars for features, Chainlink TWAP60 labels, 2026-11-26..12-21 (26d, small).
ETH-confirm filter unavailable in Chainlink period (no ETH 10s data);
funding data ends 2026-11, funding variants restricted to fresh (<=8h) rows.
EV at 51c incl fee, $10/bet.
"""
import json, os, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from btc_5m15m_predict import load_5m, resample, make_features, HERE
from selective_strategy import enhanced, load_eth
from optimize_strategy import wf_predict, lgbm_restrained, stats
from new_filters_strategy import supertrend, load_funding
from chainlink_strategy import load_kind, agg_bars, DAYS

DAYS_YR = [(2025, 365), (2026, 334)]

def ev(mask, win, years):
    out = {}
    for yr, days in DAYS_YR:
        out[str(yr)] = stats(win[mask & (years == yr)], days)
    out["2025-26"] = stats(win[mask & (years >= 2025)], 699)
    return out

def build(df, eth, minutes):
    """Return dict of full-length arrays + dt Series."""
    f, y, d = enhanced(df, eth)
    ok = (f.notna().all(axis=1) & y.notna()).values
    p = np.full(len(y), np.nan)
    p[ok] = wf_predict(f[ok].reset_index(drop=True), y[ok].reset_index(drop=True).values,
                       d.loc[ok, "dt"].reset_index(drop=True), lgbm_restrained)
    dt, close = d["dt"], d["close"]
    pred = np.where(p > .5, 1, -1)
    win = ((p > .5).astype(float) == y.values).astype(float)
    ret_cc = np.log(close / close.shift(1))
    pre = (dt < "2025-01-01").values
    scale = 15 // minutes  # 5m -> 3
    g = {"p": p, "pred": pred, "win": win, "dt": dt, "years": dt.dt.year.values,
         "window_start": dt + pd.Timedelta(minutes=minutes)}
    g["consec3"] = (f["consec_signed"].abs() >= 3).values
    g["weekend"] = (dt.dt.dayofweek >= 5).values
    g["taker_ext"] = ((2 * f["taker_ratio"] - 1).abs() > 0.3).values
    g["base_or"] = g["consec3"] | g["weekend"] | g["taker_ext"]
    trend1 = ret_cc.rolling(60 // minutes).sum().values
    g["against_1h"] = np.sign(trend1) != pred
    # EMA at same clock horizons as 15m EMA20/50/200
    for n15 in (20, 50, 200):
        ema = close.ewm(span=n15 * scale, adjust=False).mean()
        dev = (close / ema - 1).values
        g[f"ema{n15}_with"] = np.sign(dev) == pred
        g[f"ema{n15}_against"] = np.sign(dev) != pred
        if n15 == 50:
            thr = float(np.nanquantile(np.abs(dev)[pre], 0.25))
            g["ema50_near"] = np.abs(dev) < thr
    # funding as of decision time
    fr = load_funding()
    fund = pd.merge_asof(pd.DataFrame({"dt": dt + pd.Timedelta(minutes=minutes)}),
                         fr[["dt", "last_funding_rate"]], on="dt",
                         direction="backward")["last_funding_rate"].values
    g["funding"] = fund
    g["funding_negative"] = fund < 0
    g["funding_crowded_against"] = np.sign(fund) != pred
    g["late"] = dt.dt.hour.values >= 21
    g["eth_against"] = np.sign(f["eth_ret_sum3"].values) != pred
    # SuperTrend near line, ATR period scaled to same clock horizon
    _, line = supertrend(d, n=10 * scale)
    dist = (close.values - line) / close.values
    g["st_near"] = np.abs(dist) < 0.002
    votes = (g["funding_crowded_against"].astype(int) + g["ema200_with"].astype(int)
             + g["late"].astype(int) + g["st_near"].astype(int)
             + g["ema50_near"].astype(int))
    g["votes"] = votes
    return g

def variants(g, thr):
    conf = np.abs(g["p"] - .5) >= thr - .5
    base = conf & g["base_or"] & g["against_1h"]
    free = base & g["ema20_against"] & g["eth_against"]
    return {
        f"conf>={thr} only": conf,
        f"base >={thr}+OR+against1h": base,
        f"base+funding_negative": base & g["funding_negative"],
        f"base+funding_crowded_against": base & g["funding_crowded_against"],
        f"base+ema50_near": base & g["ema50_near"],
        f"base+late": base & g["late"],
        f"base+ema20_against+eth_against (free lunch)": free,
        f"base+votes>=2 (5cond)": base & (g["votes"] >= 2),
        f"free+votes>=2": free & (g["votes"] >= 2),
        f"base+(fc or late or ema200with)": base & (g["funding_crowded_against"]
                                                    | g["late"] | g["ema200_with"]),
    }

def fmt(s):
    if "win_rate" not in s: return f"n={s['n']}"
    return (f"{s['per_day']}/d wr={s['win_rate']*100:.2f}% ev/d=${s['ev_day_$10']} "
            f"dd=${s['max_dd_$10']:.0f} streak={s['max_lose_streak']}")

def show_all(label, var, g, store):
    print(f"\n== {label} ==")
    store[label] = {}
    for name, mask in var.items():
        r = ev(np.asarray(mask, bool), g["win"], g["years"])
        store[label][name] = r
        print(f"{name:48s} 2025[{fmt(r['2025'])}] 2026[{fmt(r['2026'])}] ALL[{fmt(r['2025-26'])}]")

# ---------- combo ----------
def bets_frame(g, mask, tf):
    m = np.asarray(mask, bool) & (g["years"] >= 2025)
    return pd.DataFrame({"start": g["window_start"][m].values,
                         "pred": g["pred"][m], "win": g["win"][m], "tf": tf})

def pooled_stats(bets):
    bets = bets.sort_values(["start", "tf"]).reset_index(drop=True)
    out = {}
    for yr, days in DAYS_YR:
        out[str(yr)] = stats(bets.loc[bets["start"].dt.year == yr, "win"].values, days)
    out["2025-26"] = stats(bets["win"].values, 699)
    return out

def show_combo(label, bets, store):
    r = pooled_stats(bets); store[label] = r
    print(f"{label:52s} 2025[{fmt(r['2025'])}] 2026[{fmt(r['2026'])}] ALL[{fmt(r['2025-26'])}]")

# ---------- chainlink ----------
def chainlink_5m(hist5):
    cl = load_kind("chainlink.btc", ["ts", "price", "twap_60s"]).dropna(subset=["twap_60s"])
    bn10 = load_kind("binance.btc", ["ts", "instrument_class", "open", "high", "low",
                                     "close", "volume", "trades", "taker_buy_volume"])
    bn10 = bn10[bn10["instrument_class"] == "spot"].drop(columns=["instrument_class"])
    twap = cl.set_index("ts")["twap_60s"].sort_index()
    out = {}
    for minutes in (5, 15):
        starts = pd.date_range(DAYS[0], DAYS[-1] + pd.Timedelta(days=1),
                               freq=f"{minutes}min", tz="UTC")
        lab = pd.DataFrame({"dt": starts})
        lab["twap_start"] = twap.reindex(starts - pd.Timedelta(seconds=10)).values
        lab["twap_end"] = twap.reindex(starts + pd.Timedelta(minutes=minutes, seconds=-10)).values
        lab = lab.dropna().reset_index(drop=True)
        lab["y_cl"] = (lab["twap_end"] >= lab["twap_start"]).astype(float)
        bn_bars = agg_bars(bn10, f"{minutes}min")
        hist = hist5 if minutes == 5 else resample(hist5, "15min")
        test_bars = bn_bars[(bn_bars["dt"] >= DAYS[0] - pd.Timedelta(days=3)) &
                            (bn_bars["dt"] < DAYS[-1] + pd.Timedelta(days=1))]
        all_bars = pd.concat([hist[hist["dt"] < DAYS[0] - pd.Timedelta(days=3)], test_bars],
                             ignore_index=True)
        all_bars = all_bars.drop_duplicates("dt").sort_values("dt").reset_index(drop=True)
        f, y_bn, d = make_features(all_bars)
        ok = f.notna().all(axis=1) & y_bn.notna()
        tr = ok & (d["dt"] < "2026-01-01")
        model = lgbm_restrained(); model.fit(f[tr], y_bn[tr])
        p = np.where(f.notna().all(axis=1), model.predict_proba(f.fillna(0))[:, 1], np.nan)
        scale = 15 // minutes
        close, dtb = d["close"], d["dt"]
        pred_all = np.where(p > .5, 1, -1)
        s = np.sign(d["close"] - d["open"]); grp = (s != s.shift()).cumsum()
        consec = (s * (s.groupby(grp).cumcount() + 1)).abs()
        ret_cc = np.log(close / close.shift(1))
        trend1 = ret_cc.rolling(60 // minutes).sum()
        fr = load_funding()
        fdt = pd.merge_asof(pd.DataFrame({"dt": dtb + pd.Timedelta(minutes=minutes)}),
                            fr[["dt", "last_funding_rate"]], on="dt", direction="backward")
        fund = fdt["last_funding_rate"].values
        # funding freshness: last funding calc within 8h of decision
        last_fund_dt = pd.merge_asof(
            pd.DataFrame({"dt": dtb + pd.Timedelta(minutes=minutes)}),
            fr[["dt"]].rename(columns={"dt": "fdt"}), left_on="dt", right_on="fdt",
            direction="backward")
        fresh = ((dtb + pd.Timedelta(minutes=minutes)).values
                 - last_fund_dt["fdt"].values) <= np.timedelta64(8, "h")
        dev = {}
        for n15 in (20, 50, 200):
            ema = close.ewm(span=n15 * scale, adjust=False).mean()
            dev[n15] = (close / ema - 1).values
        pre = (dtb < "2025-01-01").values
        near_thr = float(np.nanquantile(np.abs(dev[50])[pre], 0.25))
        _, line = supertrend(d, n=10 * scale)
        st_dist = np.abs((close.values - line) / close.values)
        pred_df = pd.DataFrame({
            "dt": dtb + pd.Timedelta(minutes=minutes), "p": p,
            "consec3": (consec >= 3).values,
            "taker_ext": ((2 * f["taker_ratio"] - 1).abs() > 0.3).values,
            "against_1h": (np.sign(trend1.values) != pred_all),
            "funding_negative": fund < 0, "funding_fresh": fresh,
            "funding_crowded_against": np.sign(fund) != pred_all,
            "ema50_near": np.abs(dev[50]) < near_thr,
            "ema20_against": np.sign(dev[20]) != pred_all,
            "ema200_with": np.sign(dev[200]) == pred_all,
            "st_near": st_dist < 0.002,
        })
        pred_df["weekend"] = pred_df["dt"].dt.dayofweek >= 5
        pred_df["late"] = pred_df["dt"].dt.hour >= 21
        m = lab.merge(pred_df, on="dt", how="inner").dropna(subset=["p"]).reset_index(drop=True)
        m["pred"] = np.where(m["p"] > .5, 1, -1)
        m["win"] = ((m["p"] > .5).astype(float) == m["y_cl"]).astype(float)
        out[minutes] = m
    # evaluate 5m variants
    m = out[5]
    res = {}
    print("\n== Chainlink 5m (26d, base-feature LGBM, small sample) ==")
    for thr in (0.55, 0.575):
        conf = np.abs(m["p"] - .5) >= thr - .5
        base = conf & (m["consec3"] | m["weekend"] | m["taker_ext"]) & m["against_1h"]
        votes = (m["funding_crowded_against"].astype(int) + m["ema200_with"].astype(int)
                 + m["late"].astype(int) + m["st_near"].astype(int)
                 + m["ema50_near"].astype(int))
        var = {
            f"base >={thr}": base,
            f"base+funding_negative (fresh only)": base & m["funding_negative"] & m["funding_fresh"],
            f"base+funding_crowded_against (fresh)": base & m["funding_crowded_against"] & m["funding_fresh"],
            f"base+ema50_near": base & m["ema50_near"],
            f"base+late": base & m["late"],
            f"base+ema20_against (no ETH data)": base & m["ema20_against"],
            f"base+votes>=2": base & (votes >= 2),
        }
        for name, mask in var.items():
            w = m.loc[mask.values, "win"].values
            s = stats(w, 26)
            res[name] = s
            print(f"{name:42s} {fmt(s) if 'win_rate' in s else 'n='+str(s['n'])}")
    # chainlink combo confirmation at same window start
    m15, m5 = out[15], out[5]
    def sig(m, thr):
        conf = np.abs(m["p"] - .5) >= thr - .5
        return conf & (m["consec3"] | m["weekend"] | m["taker_ext"]) & m["against_1h"]
    s15 = m15[sig(m15, 0.575).values][["dt", "pred", "win"]].rename(
        columns={"pred": "pred15", "win": "win15"})
    s5 = m5[sig(m5, 0.55).values][["dt", "pred", "win"]].rename(
        columns={"pred": "pred5", "win": "win5"})
    j = s15.merge(s5, on="dt", how="inner")
    print(f"\nChainlink combo same-start: 15m signals={len(s15)} 5m signals={len(s5)} "
          f"overlap={len(j)} agree={int((j['pred15']==j['pred5']).sum())} "
          f"conflict={int((j['pred15']!=j['pred5']).sum())}")
    for name, sub, col in [("15m alone", s15, "win15"),
                           ("15m + 5m agree", j[j["pred15"] == j["pred5"]], "win15"),
                           ("15m + 5m conflict", j[j["pred15"] != j["pred5"]], "win15"),
                           ("5m alone (at 15m starts subset n/a)", s5, "win5")]:
        s = stats(sub[col].values, 26); res[f"cl_combo {name}"] = s
        print(f"{name:42s} {fmt(s) if 'win_rate' in s else 'n='+str(s['n'])}")
    return res

if __name__ == "__main__":
    btc5, eth5 = load_5m(), load_eth()
    g5 = build(btc5, eth5, 5)
    g15 = build(resample(btc5, "15min"), resample(eth5, "15min"), 15)
    store = {}
    show_all("5m thr=0.525", variants(g5, 0.525), g5, store)
    show_all("5m thr=0.55", variants(g5, 0.55), g5, store)
    show_all("5m thr=0.575", variants(g5, 0.575), g5, store)
    show_all("15m thr=0.575 (reference)", variants(g15, 0.575), g15, store)

    # ---- combo ----
    print("\n== combo 5m+15m ==")
    combo = {}
    v5 = variants(g5, 0.55); v15 = variants(g15, 0.575)
    b15_free = bets_frame(g15, v15["base+ema20_against+eth_against (free lunch)"], "15m")
    b15_base = bets_frame(g15, v15["base >=0.575+OR+against1h"], "15m")
    b5_base = bets_frame(g5, v5["base >=0.55+OR+against1h"], "5m")
    b5_free = bets_frame(g5, v5["base+ema20_against+eth_against (free lunch)"], "5m")
    show_combo("single 15m free lunch", b15_free, combo)
    show_combo("single 5m base>=55", b5_base, combo)
    show_combo("single 5m free lunch>=55", b5_free, combo)
    show_combo("both open independent (15free+5free)",
               pd.concat([b15_free, b5_free]), combo)
    show_combo("both open independent (15base+5base)",
               pd.concat([b15_base, b5_base]), combo)
    # same-start alignment: 5m bet starting exactly at a 15m window start
    key15 = b15_free.set_index("start")["pred"].rename("pred15")
    b5_at = b5_free.join(key15, on="start")
    agree = b5_at[b5_at["pred15"].notna() & (b5_at["pred"] == b5_at["pred15"])]
    conflict = b5_at[b5_at["pred15"].notna() & (b5_at["pred"] != b5_at["pred15"])]
    no15 = b5_at[b5_at["pred15"].isna()]
    print(f"5m free bets at 15m-free window starts: agree n={len(agree)} "
          f"conflict n={len(conflict)}; 5m bets with no 15m signal n={len(no15)}")
    show_combo("5m bets agreeing with 15m (same start)", agree, combo)
    show_combo("5m bets conflicting with 15m (same start)", conflict, combo)
    show_combo("5m bets, no 15m signal at start", no15, combo)
    # conflict handling variants
    show_combo("both, drop conflicting 5m",
               pd.concat([b15_free, b5_free.drop(index=conflict.index)]), combo)
    show_combo("both, drop both on conflict",
               pd.concat([b15_free[~b15_free["start"].isin(conflict["start"])],
                          b5_free.drop(index=conflict.index)]), combo)
    show_combo("both, agree=same start only one bet (15m)",
               pd.concat([b15_free, b5_free.drop(index=agree.index)]), combo)
    # confirmation: 15m only when 5m agrees at same start
    agree_starts = set(agree["start"])
    show_combo("15m free only if 5m agrees at start",
               b15_free[b15_free["start"].isin(agree_starts)], combo)
    show_combo("15m free, no 5m agree at start",
               b15_free[~b15_free["start"].isin(agree_starts)], combo)
    # NOTE: sub-5m signals at S+5/S+10 use intra-window data = lookahead for a
    # 15m bet placed at S; not tradable at window open, deliberately excluded.
    # direction agreement diagnostic at aligned starts (all bars 2025-26)
    s5 = pd.Series(g5["pred"], index=pd.DatetimeIndex(g5["window_start"]))
    s15 = pd.Series(g15["pred"], index=pd.DatetimeIndex(g15["window_start"]))
    both = pd.concat([s5.rename("p5"), s15.rename("p15")], axis=1, join="inner").dropna()
    both = both[both.index.year >= 2025]
    print(f"direction agreement at aligned starts (all bars): "
          f"{(both['p5']==both['p15']).mean()*100:.1f}% n={len(both)}")
    combo["_direction_agreement_all"] = round(float((both["p5"] == both["p15"]).mean()), 4)
    # correlation of outcomes on overlapping same-direction bets
    j = agree.merge(b15_free[["start", "win"]].rename(columns={"win": "win15"}), on="start")
    if len(j) > 20:
        print(f"agree overlap outcome corr(5m win, 15m win) = "
              f"{np.corrcoef(j['win'], j['win15'])[0,1]:.3f} n={len(j)}")
        combo["_agree_outcome_corr"] = round(float(np.corrcoef(j["win"], j["win15"])[0, 1]), 3)
    store["combo"] = combo
    store["chainlink"] = chainlink_5m(btc5)
    json.dump(store, open(os.path.join(HERE, "combo_5m15m_results.json"), "w"),
              indent=2, ensure_ascii=False, default=str)
    print("\nsaved combo_5m15m_results.json")
