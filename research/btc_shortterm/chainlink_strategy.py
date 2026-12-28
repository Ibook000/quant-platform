"""BTC 5m/15m reversal signal re-tested on Chainlink TWAP60 settlement labels.

Data (free, keydata.shop 10s bars, newest-30-days archive):
  chainlink.btc  : Chainlink BTC/USD price + 60s TWAP (settlement feed), 10s bars
  polymarket.btc.5m / .15m : market rows incl. winning_outcome + ask prices
  binance.btc    : Binance spot/perp 10s bars (features incl. taker buy volume)
Coverage: 2026-11-26..2026-12-21 (Chainlink feed stops 2026-12-21 in archive).
Labels: TWAP60 at window end >= TWAP60 at window start -> Up (Polymarket rule).
Model: logistic trained on Binance 2024-2025 (same as btc_5m15m_predict base
features), applied to Nov-Dec 2026 test windows; labels swapped to Chainlink.
Also: Chainlink-only price features (no taker/volume) with price-only model.
Local only, no GitHub sync.
"""
import json, os, urllib.request
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, accuracy_score
from btc_5m15m_predict import load_5m, resample, make_features, HERE

CL = os.path.join(HERE, "data", "chainlink"); os.makedirs(CL, exist_ok=True)
DAYS = pd.date_range("2026-11-26", "2026-12-21", freq="D", tz="UTC")
KINDS = ["chainlink.btc", "binance.btc", "polymarket.btc.5m", "polymarket.btc.15m"]

def download():
    for d in DAYS:
        ds = d.strftime("%Y%m%d")
        for kind in KINDS:
            fn = os.path.join(CL, f"{kind}_{ds}.v4.10s.parquet")
            if os.path.exists(fn) and os.path.getsize(fn) > 1000:
                continue
            url = f"https://keydata.shop/free/10s/{ds}/{kind}_{ds}.v4.10s.parquet"
            try:
                urllib.request.urlretrieve(url, fn)
                print("got", fn, os.path.getsize(fn))
            except Exception as e:
                print("FAIL", url, e)

def load_kind(kind, cols=None):
    frames = []
    for d in DAYS:
        fn = os.path.join(CL, f"{kind}_{d.strftime('%Y%m%d')}.v4.10s.parquet")
        if os.path.exists(fn):
            frames.append(pd.read_parquet(fn, columns=cols))
    return pd.concat(frames, ignore_index=True).sort_values("ts").reset_index(drop=True)

def agg_bars(df10, rule, price_col=None):
    """Aggregate 10s bars to 5m/15m OHLCV bars aligned to UTC window starts."""
    d = df10.set_index("ts")
    if price_col:  # Chainlink: single price series
        g = d[price_col].resample(rule)
        out = pd.DataFrame({"open": g.first(), "high": g.max(), "low": g.min(),
                            "close": g.last()})
        out["vol"] = 1.0; out["taker_buy_vol"] = 0.5; out["trades"] = 1.0
    else:  # Binance spot rows
        g = d.resample(rule)
        out = pd.DataFrame({"open": g["open"].first(), "high": g["high"].max(),
                            "low": g["low"].min(), "close": g["close"].last(),
                            "vol": g["volume"].sum(), "trades": g["trades"].sum(),
                            "taker_buy_vol": g["taker_buy_volume"].sum()})
    return out.dropna(subset=["open", "close"]).reset_index().rename(columns={"ts": "dt"})

def fee(q): return 0.05 * q * (1 - q)

def stats(win):
    win = np.asarray(win, float)
    if len(win) < 20: return {"n": int(len(win))}
    wr = float(win.mean()); se = float(np.sqrt(wr * (1 - wr) / len(win)))
    return {"n": int(len(win)), "win_rate": round(wr, 4),
            "ci95": [round(wr - 1.96 * se, 4), round(wr + 1.96 * se, 4)],
            "ev51_pct": round((wr / (0.51 + fee(0.51)) - 1) * 100, 2)}

PRICE_COLS = ["ret_sum1","ret_sum2","ret_sum3","ret_sum6","ret_sum12","ret_last",
              "rsi14","rsi_dev","range_pct","volatility_12","volatility_48",
              "dist_ma48","body_ratio","hour_sin","hour_cos"]

def evaluate(rule, minutes, cl, bn_bars, hist_bars, poly):
    # --- Chainlink TWAP60 boundary labels ---
    twap = cl.set_index("ts")["twap_60s"].sort_index()
    starts = pd.date_range(DAYS[0], DAYS[-1] + pd.Timedelta(days=1),
                           freq=f"{minutes}min", tz="UTC")
    lab = pd.DataFrame({"dt": starts})
    # 10s bar ts holds last value in [ts, ts+10s); boundary value = bar at boundary-10s
    # (validated: 99.5-99.8% agreement with Polymarket winning_outcome vs 97-98% at offset 0)
    lab["twap_start"] = twap.reindex(starts - pd.Timedelta(seconds=10)).values
    lab["twap_end"] = twap.reindex(starts + pd.Timedelta(minutes=minutes, seconds=-10)).values
    lab = lab.dropna().reset_index(drop=True)
    lab["y_cl"] = (lab["twap_end"] >= lab["twap_start"]).astype(float)

    # validate vs Polymarket winning_outcome (5m file has all 5m markets;
    # for 15m use 15m file) + opening ask of each outcome
    mk = poly.drop_duplicates(["market_start_ts", "outcome"])[
        ["market_start_ts", "outcome", "winning_outcome"]]
    win = mk[mk["outcome"] == "Up"].set_index("market_start_ts")["winning_outcome"]
    lab["y_poly"] = lab["dt"].map((win == "Up").astype(float))
    both = lab.dropna(subset=["y_poly"])
    agree = float((both["y_cl"] == both["y_poly"]).mean()) if len(both) else None

    # --- Binance bars: history (train) + test period (features) ---
    test_bars = bn_bars[(bn_bars["dt"] >= DAYS[0] - pd.Timedelta(days=3)) &
                        (bn_bars["dt"] < DAYS[-1] + pd.Timedelta(days=1))]
    all_bars = pd.concat([hist_bars[hist_bars["dt"] < DAYS[0] - pd.Timedelta(days=3)],
                          test_bars], ignore_index=True)
    all_bars = all_bars.drop_duplicates("dt").sort_values("dt").reset_index(drop=True)
    f, y_bn_all, d = make_features(all_bars)
    d = d.assign(y_bn=y_bn_all.values)
    # train logistic (base features) on 2024-2025 Binance labels
    ok = f.notna().all(axis=1) & y_bn_all.notna()
    tr = ok & (d["dt"] < "2026-01-01")
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=0.1))
    model.fit(f[tr], y_bn_all[tr])
    price_model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=0.1))
    price_model.fit(f.loc[tr, PRICE_COLS], y_bn_all[tr])

    # prediction at bar t (features from bar t) -> label of window starting t+1 bar
    # Polymarket window starting at S is predicted at S (using bars before S),
    # i.e. features of bar starting S-minutes. Equivalent: shift.
    pred = pd.DataFrame({"dt": d["dt"] + pd.Timedelta(minutes=minutes),
                         "y_bn": d["y_bn"].values})
    pred["p"] = np.where(f.notna().all(axis=1), model.predict_proba(f.fillna(0))[:, 1], np.nan)
    # filters from bar before window
    s = np.sign(d["close"] - d["open"]); grp = (s != s.shift()).cumsum()
    consec = (s * (s.groupby(grp).cumcount() + 1)).abs()
    ret_cc = np.log(d["close"] / d["close"].shift(1))
    h1 = int(60 / minutes)
    trend1 = ret_cc.rolling(h1).sum()
    pred["consec3"] = (consec >= 3).values
    pred["taker_extreme"] = ((2 * f["taker_ratio"] - 1).abs() > 0.3).values
    pred["weekend"] = (pred["dt"].dt.dayofweek >= 5).values
    pred_up = pred["p"] > 0.5
    pred["against_1h"] = (np.sign(trend1.values) != np.where(pred_up, 1, -1))
    m = lab.merge(pred, on="dt", how="inner").dropna(subset=["p", "y_bn"]).reset_index(drop=True)

    # --- Chainlink-only features ---
    cl_bars = agg_bars(cl, rule, price_col="price")
    fc, _, dc = make_features(cl_bars)
    pred_c = pd.DataFrame({"dt": dc["dt"] + pd.Timedelta(minutes=minutes)})
    pred_c["p_cl"] = np.where(fc[PRICE_COLS].notna().all(axis=1),
                              price_model.predict_proba(fc[PRICE_COLS].fillna(0))[:, 1], np.nan)
    m = m.merge(pred_c, on="dt", how="left")

    out = {"windows": int(len(m)), "period": [str(m["dt"].min()), str(m["dt"].max())],
           "up_rate_chainlink": round(float(m["y_cl"].mean()), 4),
           "twap_label_vs_polymarket_outcome_agree": None if agree is None else round(agree, 4),
           "n_outcome_checked": int(len(both)),
           "binance_vs_chainlink_label_disagree_rate":
               round(float((m["y_bn"] != m["y_cl"]).mean()), 4)}
    for name, pcol in [("binance_features", "p"), ("chainlink_price_features", "p_cl")]:
        mm = m.dropna(subset=[pcol])
        res = {}
        for lab_name, ycol in [("chainlink_label", "y_cl"), ("binance_label", "y_bn")]:
            y = mm[ycol].values; p = mm[pcol].values
            win = ((p > .5).astype(float) == y).astype(float)
            sel = np.abs(p - .5) >= .05
            filt = sel & (mm["consec3"] | mm["taker_extreme"] | mm["weekend"]).values \
                   & mm["against_1h"].values
            res[lab_name] = {
                "acc": round(float(accuracy_score(y, p > .5)), 4),
                "auc": round(float(roc_auc_score(y, p)), 4),
                "sel_>=55": stats(win[sel]),
                "sel_>=55_filtered": stats(win[filt]),
            }
        out[name] = res

    # --- actual opening ask (first valid ask within first 60s of window) ---
    ask = poly[(poly["ts"] >= poly["market_start_ts"]) &
               (poly["ts"] < poly["market_start_ts"] + pd.Timedelta(seconds=60)) &
               poly["ask_price"].notna()].sort_values("ts")
    first_ask = ask.groupby(["market_start_ts", "outcome"])["ask_price"].first().unstack()
    if {"Up", "Down"}.issubset(first_ask.columns):
        mm = m.copy()
        mm["ask_up"] = mm["dt"].map(first_ask["Up"]); mm["ask_down"] = mm["dt"].map(first_ask["Down"])
        sel = np.abs(mm["p"] - .5) >= .05
        filt = sel & (mm["consec3"] | mm["taker_extreme"] | mm["weekend"]).values \
               & mm["against_1h"].values
        for nm, mask in [("sel_>=55", sel), ("sel_>=55_filtered", filt)]:
            t = mm[mask].dropna(subset=["ask_up", "ask_down"])
            if len(t) < 20: continue
            buy_up = t["p"] > .5
            ask_px = np.where(buy_up, t["ask_up"], t["ask_down"])
            win = ((buy_up.astype(float)) == t["y_cl"]).astype(float).values
            cost = ask_px + fee(ask_px)
            pnl = np.where(win == 1, 10 * (1 / cost - 1), -10.0)
            out.setdefault("actual_opening_ask", {})[nm] = {
                "n": int(len(t)), "win_rate": round(float(win.mean()), 4),
                "mean_ask": round(float(ask_px.mean()), 4),
                "median_ask": round(float(np.median(ask_px)), 4),
                "ev_per_dollar_pct": round(float((win / cost).mean() - 1) * 100, 2),
                "pnl_per_100_bets_$10": round(float(pnl.mean() * 100), 2)}
    return out

if __name__ == "__main__":
    download()
    cl = load_kind("chainlink.btc", ["ts", "price", "twap_60s"]).dropna(subset=["twap_60s"])
    bn10 = load_kind("binance.btc", ["ts", "instrument_class", "open", "high", "low",
                                     "close", "volume", "trades", "taker_buy_volume"])
    bn10 = bn10[bn10["instrument_class"] == "spot"].drop(columns=["instrument_class"])
    hist5 = load_5m()
    out = {"data": {"source": "keydata.shop free 10s bars (Chainlink TWAP60 stream)",
                    "chainlink_rows": int(len(cl)),
                    "chainlink_period": [str(cl["ts"].min()), str(cl["ts"].max())]}}
    for rule, minutes in [("5min", 5), ("15min", 15)]:
        bn_bars = agg_bars(bn10, rule)
        hist = hist5 if minutes == 5 else resample(hist5, "15min")
        poly = load_kind(f"polymarket.btc.{minutes}m",
                         ["ts", "outcome", "market_start_ts", "winning_outcome", "ask_price"])
        out[f"{minutes}m"] = evaluate(rule, minutes, cl, bn_bars, hist, poly)
        print(minutes, "done")
    json.dump(out, open(os.path.join(HERE, "chainlink_results.json"), "w"),
              indent=2, ensure_ascii=False)
    print(json.dumps(out, indent=2, ensure_ascii=False))
