"""On-chain factor test: active addresses / tx count (CoinMetrics Community, free, no key)
and exchange netflow for BTC/ETH (whale-flow proxy) vs the 16-coin relative-strength model.

Data: https://raw.githubusercontent.com/coinmetrics/data/master/csv/<asset>.csv
(CC BY-NC 4.0, non-commercial). Cached in ./data/.
Panel: relative_strength_model/data_extra/user13_panel_HYPE16.parquet
(decision date D, features from bucket D-1, label y5 = beta-residual 5d return, vol-normalised).

Lookahead guard: on-chain day T (UTC) is only used for decision dates >= T+2,
i.e. feature value at decision D comes from on-chain data up to D-2.
Missing coins (no on-chain series) get z=0 after cross-sectional standardisation,
same convention as existing features.
"""
import json
import os
import urllib.request

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
PANEL = os.path.expanduser(
    "~/workspace/relative_strength_model/data_extra/user13_panel_HYPE16.parquet")
COINS = ["TRX", "BNB", "ZEC", "HYPE", "BTC", "ETH", "SOL", "XRP",
         "UNI", "DOGE", "SUI", "PEPE", "AAVE", "BCH", "LINK", "NEAR"]
CORE = ["mom1", "mom3", "mom7", "mom14", "mom30", "dist_high7", "drawdown30",
        "sma_dist7", "sma_dist30", "rsi14", "log_rv_rel_mkt3", "rv_ratio_3_30",
        "down_share3", "log_dollar_rel1", "log_dollar_rel3", "log_dollar30",
        "funding_mean3", "funding_change", "log_funding_abs3", "beta30",
        "corr30", "log_age"]
EXTRA = ["oi_chg1", "oi_chg3", "oi_chg7", "log_top_pos", "top_pos_chg3",
         "log_acct_ratio", "taker_imb1", "taker_imb3", "taker_imb7",
         "log_oi_dollar"]
ONCHAIN = ["adr_act_7v30", "adr_act_chg7", "tx_cnt_7v30", "adr_bal_chg30",
           "ex_netflow_7"]
FRICTION = 0.0003


def fetch_api(coin):
    """CoinMetrics Community API (free, no key). GitHub CSV archive lags months,
    so prefer the API; fall back to the CSV archive on failure."""
    import urllib.parse
    metrics = ["AdrActCnt", "TxCnt", "AdrBalCnt", "FlowInExUSD",
               "FlowOutExUSD", "CapMrktCurUSD"]
    while metrics:
        q = urllib.parse.urlencode(dict(
            assets=coin.lower(), metrics=",".join(metrics), frequency="1d",
            page_size=10000, start_time="2020-01-01"))
        url = f"https://community-api.coinmetrics.io/v4/timeseries/asset-metrics?{q}"
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                payload = json.load(r)
        except Exception:
            return None
        if "data" in payload and payload["data"]:
            d = pd.DataFrame(payload["data"]).rename(columns={"time": "time"})
            return d
        # forbidden metric for this asset: drop the least essential and retry
        metrics.pop()
    return None


def load_onchain():
    os.makedirs(DATA, exist_ok=True)
    frames, coverage = [], {}
    for coin in COINS:
        cache = os.path.join(DATA, coin.lower() + "_api.csv")
        if os.path.exists(cache):
            d = pd.read_csv(cache, low_memory=False)
        else:
            d = fetch_api(coin)
            if d is not None and "AdrActCnt" in d.columns:
                d.to_csv(cache, index=False)
            else:
                path = os.path.join(DATA, coin.lower() + ".csv")
                if not os.path.exists(path):
                    url = f"https://raw.githubusercontent.com/coinmetrics/data/master/csv/{coin.lower()}.csv"
                    urllib.request.urlretrieve(url, path)
                d = pd.read_csv(path, low_memory=False)
        if "AdrActCnt" not in d.columns or d["AdrActCnt"].notna().sum() == 0:
            coverage[coin] = "no active-address series (price only)"
            continue
        d = d[d["AdrActCnt"].notna()].copy()
        d["time"] = pd.to_datetime(d["time"], utc=True).dt.tz_localize(None)
        # stale series (e.g. BNB ERC-20 ended 2019) count as missing
        if d["time"].max() < pd.Timestamp("2022-01-01"):
            coverage[coin] = f"series ended {d['time'].max().date()} (stale)"
            continue
        coverage[coin] = f"{d['time'].min().date()}..{d['time'].max().date()}"
        keep = ["time", "AdrActCnt", "TxCnt"]
        for c in ["AdrBalCnt", "FlowInExUSD", "FlowOutExUSD", "CapMrktCurUSD"]:
            if c in d.columns:
                keep.append(c)
        d = d[keep].sort_values("time")
        for c in keep[1:]:
            d[c] = pd.to_numeric(d[c], errors="coerce")
        # reindex to daily, forward-fill gaps up to 3d
        idx = pd.date_range(d["time"].min(), d["time"].max(), freq="D")
        d = d.set_index("time").reindex(idx).ffill(limit=3).reset_index(names="time")
        g = d
        def roll(col, w):
            return g[col].rolling(w, min_periods=max(2, w // 2)).mean()
        d["adr_act_7v30"] = np.log(roll("AdrActCnt", 7) / roll("AdrActCnt", 30))
        d["adr_act_chg7"] = np.log(roll("AdrActCnt", 3) / roll("AdrActCnt", 3).shift(7))
        d["tx_cnt_7v30"] = np.log(roll("TxCnt", 7) / roll("TxCnt", 30))
        if "AdrBalCnt" in d.columns:
            d["adr_bal_chg30"] = np.log(d["AdrBalCnt"] / d["AdrBalCnt"].shift(30))
        if "FlowInExUSD" in d.columns and "CapMrktCurUSD" in d.columns:
            net = (d["FlowInExUSD"] - d["FlowOutExUSD"]) / d["CapMrktCurUSD"]
            d["ex_netflow_7"] = net.rolling(7, min_periods=4).mean() * 100
        d["coin"] = coin
        # decision date D may use on-chain up to D-2
        d["date"] = d["time"] + pd.Timedelta(days=2)
        frames.append(d[["date", "coin"] + [c for c in ONCHAIN if c in d.columns]])
    return pd.concat(frames, ignore_index=True), coverage


def zscore(panel, cols):
    for c in cols:
        grp = panel.groupby("date")[c]
        med = grp.transform("median")
        mad = (panel[c] - med).abs().groupby(panel["date"]).transform("median")
        scale = (1.4826 * mad).replace(0, np.nan)
        scale = scale.fillna(grp.transform("std")).replace(0, np.nan)
        panel[f"{c}_z"] = ((panel[c] - med) / scale).clip(-3, 3).fillna(0.0)
    return panel


def rank_ic(df, feat, label="y5"):
    ics = []
    for _, day in df.groupby("date"):
        s = day[[feat, label]].dropna()
        if len(s) >= 6 and s[feat].std() > 0:
            ics.append(s[feat].corr(s[label], method="spearman"))
    ics = pd.Series(ics)
    return dict(mean_ic=round(float(ics.mean()), 4),
                t_stat=round(float(ics.mean() / ics.std() * np.sqrt(len(ics))), 2),
                n_days=int(len(ics)))


def simulate(test, horizon=5, k=4):
    """Top-k/bottom-k equal weight, staggered cohorts, daily pnl from ret_next1."""
    dates = sorted(test["date"].unique())
    by_date = {d: g for d, g in test.groupby("date")}
    cohorts, prev, rows = [{} for _ in range(horizon)], {}, []
    for i, date in enumerate(dates):
        day = by_date[date].dropna(subset=["score"])
        if len(day) >= 2 * k:
            srt = day.sort_values("score")
            target = {}
            for c in srt.tail(k)["coin"]:
                target[c] = 0.5 / k
            for c in srt.head(k)["coin"]:
                target[c] = -0.5 / k
            if i == 0:
                cohorts = [dict(target) for _ in range(horizon)]
            else:
                cohorts[i % horizon] = target
        w = {}
        for cd in cohorts:
            for c, wi in cd.items():
                w[c] = w.get(c, 0) + wi / horizon
        ret = dict(zip(day["coin"], day["ret_next1"]))
        fund = dict(zip(day["coin"], day["funding_sum"].fillna(0)))
        pnl = sum(wi * (np.exp(ret.get(c, 0) if pd.notna(ret.get(c, np.nan)) else 0)
                        - 1 - fund.get(c, 0)) for c, wi in w.items())
        turnover = sum(abs(w.get(c, 0) - prev.get(c, 0)) for c in set(w) | set(prev))
        rows.append(dict(date=date, pnl=pnl - turnover * FRICTION))
        prev = w
    return pd.DataFrame(rows)


def perf(daily):
    eq = (1 + daily["pnl"]).cumprod()
    return dict(total_pct=round(float((eq.iloc[-1] - 1) * 100), 1),
                sharpe=round(float(daily["pnl"].mean() / daily["pnl"].std()
                                   * np.sqrt(365)), 2),
                max_dd_pct=round(float(((eq / eq.cummax()) - 1).min() * 100), 1))


def main():
    onchain, coverage = load_onchain()
    print("coverage:", json.dumps(coverage, indent=1, ensure_ascii=False))
    panel = pd.read_parquet(PANEL)
    panel = panel.merge(onchain, on=["date", "coin"], how="left")
    for c in ONCHAIN:
        if c not in panel.columns:
            panel[c] = np.nan
    panel = zscore(panel, ONCHAIN)
    usable = panel.dropna(subset=["rv7", "mom7"]).copy()

    results = {"coverage": coverage, "rank_ic": {}, "walk_forward": {}}
    for period, lo, hi in [("2022-2024", "2022-01-01", "2024-12-31"),
                           ("2025-2026", "2025-01-01", "2026-12-31")]:
        sub = usable[(usable["date"] >= lo) & (usable["date"] <= hi)
                     & usable["y5"].notna()]
        results["rank_ic"][period] = {
            f: rank_ic(sub, f) for f in ONCHAIN}
        # only days where the factor actually varies across >=6 coins count;
        # ex_netflow exists for BTC/ETH only -> cross-sectional IC not meaningful
        print(period, json.dumps(results["rank_ic"][period], indent=1))

    base_feats = [f"{c}_z" for c in CORE + EXTRA]
    oc_feats = [f"{c}_z" for c in ONCHAIN[:4]]  # exclude BTC/ETH-only netflow
    for label, feats in [("base32", base_feats),
                         ("base32+onchain4", base_feats + oc_feats)]:
        yearly, all_daily, ics = {}, [], {}
        for year in (2022, 2023, 2024, 2025, 2026):
            ts = pd.Timestamp(f"{year}-01-01")
            train = usable[(usable["date"] <= ts - pd.Timedelta(days=5))
                           & usable["y5"].notna()
                           & (usable["date"] >= "2020-09-01")]
            test = usable[usable["date"].dt.year == year].copy()
            if len(test) == 0:
                continue
            Xtr, Xte = train[feats].values, test[feats].values
            mu, sd = Xtr.mean(0), Xtr.std(0)
            sd[sd == 0] = 1
            age = (train["date"].max() - train["date"]).dt.days.values
            sw = 0.5 ** (age / 730)
            m = Ridge(alpha=10).fit((Xtr - mu) / sd, train["y5"].values,
                                    sample_weight=sw)
            test["score"] = m.predict((Xte - mu) / sd)
            ics[year] = rank_ic(test[test["y5"].notna()], "score")
            daily = simulate(test)
            yearly[year] = perf(daily)
            all_daily.append(daily.assign(year=year))
        pooled = pd.concat(all_daily)
        oos = pooled[pooled["year"] >= 2025]
        results["walk_forward"][label] = dict(
            yearly=yearly, score_ic=ics,
            pooled_2022_2026=perf(pooled), pooled_2025_2026=perf(oos))
        print(label, json.dumps(results["walk_forward"][label], indent=1,
                                  default=str))

    out = os.path.join(HERE, "onchain_factor_results.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=1, ensure_ascii=False, default=str)
    print("written", out)


if __name__ == "__main__":
    main()
