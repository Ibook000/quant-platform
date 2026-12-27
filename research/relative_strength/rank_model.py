"""Relative-strength ranking model v1. See README.md for the fixed spec."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)
sys.path.insert(0, str(ROOT.parent / "volatility_model"))
import vol_model as vm  # noqa: E402

CORE = [
    "mom1", "mom3", "mom7", "mom14", "mom30",
    "dist_high7", "drawdown30", "sma_dist7", "sma_dist30", "rsi14",
    "log_rv_rel_mkt3", "rv_ratio_3_30", "down_share3",
    "log_dollar_rel1", "log_dollar_rel3", "log_dollar30",
    "funding_mean3", "funding_change", "log_funding_abs3",
    "beta30", "corr30", "log_age",
]
MARKET = ["log_mkt_rv3", "btc_ret3", "log_btc_rv3"]
FRICTION = 0.0003


def add_rank_features(daily: pd.DataFrame) -> pd.DataFrame:
    df = daily.copy()
    g = df.groupby("coin", sort=False)

    def roll(col, window, min_periods, agg="mean"):
        r = g[col].rolling(window, min_periods=min_periods)
        return getattr(r, agg)().reset_index(level=0, drop=True)

    for k in (7, 14, 30):
        df[f"ret{k}"] = roll("day_ret", k, k, "sum")
    for k, col in [(1, "ret1"), (3, "ret3"), (7, "ret7"),
                   (14, "ret14"), (30, "ret30")]:
        df[f"mom{k}"] = df[col] / (df["rv7"] * np.sqrt(k))
    df["dist_high7"] = df["close"] / roll("high", 7, 7, "max") - 1
    df["sma_dist7"] = np.log(df["close"] / roll("close", 7, 7))
    df["sma_dist30"] = np.log(df["close"] / roll("close", 30, 20))
    # RSI(14) on daily closes
    delta = g["close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    df["_gain"], df["_loss"] = gain, loss
    avg_gain = roll("_gain", 14, 14)
    avg_loss = roll("_loss", 14, 14)
    df["rsi14"] = 100 - 100 / (1 + avg_gain / avg_loss.replace(0, np.nan))
    df["rsi14"] = df["rsi14"].fillna(50.0) / 100.0
    df = df.drop(columns=["_gain", "_loss"])
    df["rv_ratio_3_30"] = np.log(df["rv3"] / df["rv30"])
    df["log_dollar30"] = np.log(roll("dollar", 30, 20))
    df["funding_mean7"] = roll("funding_mean", 7, 4)
    df["funding_change"] = df["funding_mean3"] - df["funding_mean7"]

    # BTC beta / correlation over trailing 30 days of daily returns
    btc_ret = (
        df[df["coin"] == "BTC"][["bucket", "day_ret"]]
        .rename(columns={"day_ret": "btc_day_ret"})
    )
    df = df.merge(btc_ret, on="bucket", how="left")
    df["_xy"] = df["day_ret"] * df["btc_day_ret"]
    df["_yy"] = df["btc_day_ret"] ** 2
    g = df.groupby("coin", sort=False)

    def roll2(col, window=30, min_periods=20):
        return (g[col].rolling(window, min_periods=min_periods).mean()
                .reset_index(level=0, drop=True))

    mx, my = roll2("day_ret"), roll2("btc_day_ret")
    cov = roll2("_xy") - mx * my
    var_y = roll2("_yy") - my ** 2
    var_x = roll2("day_ret") * 0  # placeholder, replaced below
    df["_xx"] = df["day_ret"] ** 2
    g = df.groupby("coin", sort=False)
    var_x = (g["_xx"].rolling(30, min_periods=20).mean()
             .reset_index(level=0, drop=True) - mx ** 2)
    df["beta30"] = cov / var_y.replace(0, np.nan)
    df["corr30"] = cov / np.sqrt((var_x * var_y).clip(lower=1e-12))
    df = df.drop(columns=["_xy", "_yy", "_xx", "btc_day_ret"])

    # Future returns (labels): buckets after this one.
    # Decision date D uses bucket D-1 features, buckets D..D+2 labels.
    g = df.groupby("coin", sort=False)
    df["ret_next1"] = g["day_ret"].shift(-1)
    fut = pd.concat([g["day_ret"].shift(-k) for k in (1, 2, 3)], axis=1)
    df["ret_next3"] = fut.sum(axis=1).where(fut.notna().all(axis=1))
    return df


def build_panel(members_override=None):
    daily, members = vm.build_daily_panel()
    if members_override is not None:
        members = members_override
    daily = vm.add_features(daily)
    daily = add_rank_features(daily)
    panel = vm.build_decision_panel(daily, members)

    # BTC 3d return as market context
    btc3 = (
        daily[daily["coin"] == "BTC"][["bucket", "ret3"]]
        .assign(date=lambda d: d["bucket"] + pd.Timedelta(days=1))
        .rename(columns={"ret3": "btc_ret3"})
        .drop(columns="bucket")
    )
    panel = panel.merge(btc3, on="date", how="left")

    # Label: relative, vol-normalised, clipped
    panel["rel_ret3"] = panel["ret_next3"] - panel.groupby("date")["ret_next3"].transform("median")
    panel["rel_ret1"] = panel["ret_next1"] - panel.groupby("date")["ret_next1"].transform("median")
    panel["y"] = (panel["rel_ret3"] / (panel["rv7"] * np.sqrt(3))).clip(-3, 3)

    # Cross-sectional robust standardisation of core features
    for c in CORE:
        grp = panel.groupby("date")[c]
        med = grp.transform("median")
        mad = (panel[c] - med).abs().groupby(panel["date"]).transform("median")
        scale = (1.4826 * mad).replace(0, np.nan)
        scale = scale.fillna(grp.transform("std")).replace(0, np.nan)
        panel[f"{c}_z"] = ((panel[c] - med) / scale).clip(-3, 3).fillna(0.0)

    # Next-day returns + funding for every coin (portfolio accounting,
    # including coins that leave the universe after being held)
    funding = pd.read_parquet(vm.DATA / "funding_1h.parquet")
    funding["bucket"] = (funding["datetime"] + pd.Timedelta(hours=7)).dt.normalize()
    fund_sum = (
        funding.groupby(["coin", "bucket"])["funding_rate"].sum()
        .rename("funding_sum").reset_index()
        .rename(columns={"bucket": "date"})
    )
    returns = daily[["coin", "bucket", "day_ret"]].rename(
        columns={"bucket": "date", "day_ret": "ret_day"})
    returns = returns.merge(fund_sum, on=["coin", "date"], how="left")
    returns["funding_sum"] = returns["funding_sum"].fillna(0.0)
    return panel, returns


def fit_models(train: pd.DataFrame) -> dict:
    core_z = [f"{c}_z" for c in CORE]
    models = {}
    ridge = make_pipeline(SimpleImputer(strategy="median"), Ridge(alpha=10.0))
    ridge.fit(train[core_z], train["y"])
    models["ridge"] = (ridge, core_z)

    params = dict(
        n_estimators=500, learning_rate=0.03, num_leaves=31,
        min_child_samples=100, subsample=0.8, subsample_freq=1,
        colsample_bytree=0.8, reg_lambda=5.0, random_state=7, verbose=-1,
    )
    lgbm = lgb.LGBMRegressor(**params)
    lgbm.fit(train[core_z + MARKET], train["y"])
    models["lightgbm"] = (lgbm, core_z + MARKET)

    tr = train.sort_values("date").copy()
    rank_pct = tr.groupby("date")["y"].rank(pct=True)
    relevance = np.minimum((rank_pct * 10).astype(int), 9)
    groups = tr.groupby("date").size().tolist()
    ranker = lgb.LGBMRanker(objective="lambdarank", **params)
    ranker.fit(tr[core_z + MARKET], relevance, group=groups)
    models["ranker"] = (ranker, core_z + MARKET)
    return models


def score_all(models: dict, df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    out["momentum"] = df["mom7"]
    out["reversal"] = -df["mom1"]
    for name, (model, cols) in models.items():
        out[name] = model.predict(df[cols])
    return out


def signal_metrics(df: pd.DataFrame, score_col: str) -> dict:
    d = df[["date", "rel_ret3", "y", score_col]].dropna()
    ics, spreads = [], []
    for _, grp in d.groupby("date"):
        if len(grp) >= 10:
            ics.append(grp["rel_ret3"].corr(grp[score_col], method="spearman"))
            q = pd.qcut(grp[score_col].rank(method="first"), 5, labels=False)
            spreads.append(grp.loc[q == 4, "rel_ret3"].mean()
                           - grp.loc[q == 0, "rel_ret3"].mean())
    ics = np.array(ics)
    return {
        "n": len(d), "days": len(ics),
        "rank_ic_mean": float(np.nanmean(ics)),
        "rank_ic_std": float(np.nanstd(ics)),
        "icir": float(np.nanmean(ics) / np.nanstd(ics)),
        "ic_positive_share": float((ics > 0).mean()),
        "quintile_spread_72h_pct": float(np.nanmean(spreads) * 100),
        "_ics": ics,
    }


def target_weights(day: pd.DataFrame, score_col: str, weighting: str) -> dict:
    d = day.dropna(subset=[score_col]).copy()
    if len(d) < 10:
        return {}
    k = max(5, int(round(len(d) * 0.2)))
    d = d.sort_values(score_col)
    shorts, longs = d.head(k), d.tail(k)
    weights = {}
    for side, sign in [(longs, 1), (shorts, -1)]:
        if weighting == "invvol":
            rel = (side["vol_pred"].median() / side["vol_pred"]).clip(0.3, 2.0)
            w = 0.5 * rel / rel.sum()
        else:
            w = pd.Series(0.5 / len(side), index=side.index)
        for coin, wi in zip(side["coin"], w):
            weights[coin] = weights.get(coin, 0.0) + sign * float(wi)
    return weights


def simulate(scores: pd.DataFrame, returns: pd.DataFrame, score_col: str,
             schedule: str, weighting: str, return_contrib: bool = False):
    ret_map = {
        (r.date, r.coin): (r.ret_day, r.funding_sum)
        for r in returns.itertuples()
    }
    dates = sorted(scores["date"].unique())
    cohorts: list[dict] = [{}, {}, {}]
    prev_w: dict = {}
    rows = []
    contrib: dict[str, float] = {}
    for i, date in enumerate(dates):
        day = scores[scores["date"] == date]
        target = target_weights(day, score_col, weighting)
        if schedule == "daily":
            w = target
        else:  # staggered 3-day cohorts
            if i == 0:
                cohorts = [dict(target) for _ in range(3)]
            else:
                cohorts[i % 3] = target
            w = {}
            for c in cohorts:
                for coin, wi in c.items():
                    w[coin] = w.get(coin, 0.0) + wi / 3
        turnover = sum(abs(w.get(c, 0) - prev_w.get(c, 0))
                       for c in set(w) | set(prev_w))
        pnl = long_pnl = short_pnl = missing_w = 0.0
        for coin, wi in w.items():
            ret, fund = ret_map.get((date, coin), (np.nan, 0.0))
            if pd.isna(ret):
                missing_w += abs(wi)
                ret = 0.0
            leg = wi * (np.exp(ret) - 1 - fund)
            contrib[coin] = contrib.get(coin, 0.0) + leg
            pnl += leg
            if wi > 0:
                long_pnl += leg
            else:
                short_pnl += leg
        fee = turnover * FRICTION
        rows.append({
            "date": date, "pnl": pnl - fee, "gross_pnl": pnl,
            "long_pnl": long_pnl, "short_pnl": short_pnl,
            "turnover": turnover, "fee": fee, "missing_weight": missing_w,
        })
        prev_w = w
    out = pd.DataFrame(rows)
    if return_contrib:
        return out, pd.Series(contrib).sort_values(ascending=False)
    return out


def portfolio_metrics(daily_pnl: pd.DataFrame) -> dict:
    pnl = daily_pnl["pnl"]
    equity = (1 + pnl).cumprod()
    dd = equity / equity.cummax() - 1
    n = len(pnl)
    return {
        "days": n,
        "total_return_pct": float((equity.iloc[-1] - 1) * 100),
        "ann_return_pct": float((equity.iloc[-1] ** (365 / n) - 1) * 100),
        "sharpe": float(pnl.mean() / pnl.std() * np.sqrt(365)),
        "max_drawdown_pct": float(dd.min() * 100),
        "hit_rate": float((pnl > 0).mean()),
        "turnover_per_day": float(daily_pnl["turnover"].mean()),
        "fee_pp_total": float(daily_pnl["fee"].sum() * 100),
        "long_pnl_pp": float(daily_pnl["long_pnl"].sum() * 100),
        "short_pnl_pp": float(daily_pnl["short_pnl"].sum() * 100),
        "missing_weight_mean": float(daily_pnl["missing_weight"].mean()),
    }


def main() -> None:
    panel, returns = build_panel()
    usable = panel.dropna(subset=["rv7", "mom7"]).copy()
    print(f"panel={len(panel)} usable={len(usable)} "
          f"{usable.date.min().date()}..{usable.date.max().date()}")

    vol_preds = pd.read_parquet(
        ROOT.parent / "volatility_model" / "results" / "predictions_test.parquet")
    vol_preds = vol_preds[vol_preds.horizon_h == 72][
        ["date", "coin", "pred_ridge"]].rename(columns={"pred_ridge": "vol_pred"})
    usable = usable.merge(vol_preds, on=["date", "coin"], how="left")
    usable["vol_pred"] = usable["vol_pred"].fillna(usable["rv3"])

    sig_rows, port_rows, pred_frames, daily_frames = [], [], [], []
    test_frames = {}
    last_models = {}
    for year in (2025, 2026):
        test_start = pd.Timestamp(f"{year}-01-01")
        train = usable[(usable["date"] <= test_start - pd.Timedelta(days=3))
                       & usable["y"].notna()]
        test = usable[(usable["date"].dt.year == year)].copy()
        models = fit_models(train)
        last_models[year] = models
        scores = score_all(models, test)
        for c in scores.columns:
            test[f"score_{c}"] = scores[c]
        print(f"year={year} train={len(train)} test_rows={len(test)}")

        for c in scores.columns:
            m = signal_metrics(test, f"score_{c}")
            ics = m.pop("_ics")
            # block bootstrap CI for mean Rank IC (7-day blocks)
            rng = np.random.default_rng(7)
            n = len(ics)
            starts = rng.integers(0, n, size=(2000, int(np.ceil(n / 7))))
            idx = (starts[:, :, None] + np.arange(7)) % n
            means = ics[idx].reshape(2000, -1)[:, :n].mean(axis=1)
            m["rank_ic_ci95_low"] = float(np.quantile(means, 0.025))
            m["rank_ic_ci95_high"] = float(np.quantile(means, 0.975))
            sig_rows.append({"test_year": year, "model": c, **m})

            for schedule in ("staggered3", "daily"):
                for weighting in ("invvol", "equal"):
                    dp = simulate(test, returns, f"score_{c}", schedule, weighting)
                    dp["model"], dp["schedule"], dp["weighting"] = c, schedule, weighting
                    dp["test_year"] = year
                    daily_frames.append(dp)
                    port_rows.append({
                        "test_year": year, "model": c, "schedule": schedule,
                        "weighting": weighting, **portfolio_metrics(dp),
                    })
        keep = ["date", "coin", "rel_ret3", "ret_next1", "y", "vol_pred"] + \
               [f"score_{c}" for c in scores.columns]
        pred_frames.append(test[keep])
        test_frames[year] = test

    all_preds = pd.concat(pred_frames)
    all_daily = pd.concat(daily_frames)
    # Pooled signal + portfolio (primary schedule/weighting and ablations)
    for c in ["momentum", "reversal", "ridge", "lightgbm", "ranker"]:
        m = signal_metrics(all_preds, f"score_{c}")
        m.pop("_ics")
        sig_rows.append({"test_year": "2025-2026", "model": c, **m})
        for schedule in ("staggered3", "daily"):
            for weighting in ("invvol", "equal"):
                dp = all_daily[(all_daily.model == c)
                               & (all_daily.schedule == schedule)
                               & (all_daily.weighting == weighting)]
                port_rows.append({
                    "test_year": "2025-2026", "model": c, "schedule": schedule,
                    "weighting": weighting, **portfolio_metrics(dp),
                })

    sig = pd.DataFrame(sig_rows)
    port = pd.DataFrame(port_rows)
    sig.to_csv(OUT / "signal_metrics.csv", index=False)
    port.to_csv(OUT / "portfolio_metrics.csv", index=False)
    all_preds.to_parquet(OUT / "predictions_test.parquet", index=False)
    all_daily.to_csv(OUT / "portfolio_daily.csv", index=False)
    print("\nSIGNAL\n", sig.round(4).to_string(index=False))
    primary = port[(port.schedule == "staggered3") & (port.weighting == "invvol")]
    print("\nPORTFOLIO primary (staggered3, invvol)\n",
          primary.round(3).to_string(index=False))

    # Diagnostics: beta, monthly profile, contributors, single-feature IC
    btc_daily = returns[returns.coin == "BTC"][["date", "ret_day"]].copy()
    btc_daily["btc_ret"] = np.exp(btc_daily["ret_day"]) - 1
    mkt_daily = (all_preds.groupby("date")["ret_next1"].median()
                 .rename("mkt_ret").reset_index())
    diag_rows = []
    for c in ["momentum", "ridge", "lightgbm", "ranker"]:
        dp = all_daily[(all_daily.model == c)
                       & (all_daily.schedule == "staggered3")
                       & (all_daily.weighting == "invvol")].merge(
                           btc_daily[["date", "btc_ret"]], on="date").merge(
                           mkt_daily, on="date")
        monthly = dp.set_index("date")["pnl"].resample("ME").apply(
            lambda x: (1 + x).prod() - 1)
        contrib_total = None
        for year, tf in test_frames.items():
            _, contrib = simulate(tf, returns, f"score_{c}",
                                  "staggered3", "invvol", return_contrib=True)
            contrib_total = contrib if contrib_total is None else \
                contrib_total.add(contrib, fill_value=0)
        contrib_total = contrib_total.sort_values(ascending=False)
        contrib_total.rename("contrib_pp").mul(100).to_csv(
            OUT / f"contributors_{c}.csv")
        diag_rows.append({
            "model": c,
            "beta_btc": float(dp["pnl"].cov(dp["btc_ret"]) / dp["btc_ret"].var()),
            "corr_btc": float(dp["pnl"].corr(dp["btc_ret"])),
            "beta_mkt_median": float(dp["pnl"].cov(dp["mkt_ret"]) / dp["mkt_ret"].var()),
            "corr_mkt_median": float(dp["pnl"].corr(dp["mkt_ret"])),
            "positive_months_share": float((monthly > 0).mean()),
            "worst_month_pct": float(monthly.min() * 100),
            "best_month_pct": float(monthly.max() * 100),
            "top5_contrib_pp": float(contrib_total.head(5).sum() * 100),
            "bottom5_contrib_pp": float(contrib_total.tail(5).sum() * 100),
            "n_coins_contrib": int(len(contrib_total)),
        })
    pd.DataFrame(diag_rows).to_csv(OUT / "diagnostics.csv", index=False)
    print("\nDIAGNOSTICS\n", pd.DataFrame(diag_rows).round(3).to_string(index=False))

    # Single-feature Rank IC by year (what is actually driving the score)
    feat_rows = []
    for year in (2025, 2026):
        d = usable[(usable["date"].dt.year == year) & usable["y"].notna()]
        for c in CORE:
            ics = []
            for _, grp in d.groupby("date"):
                gg = grp[[c, "rel_ret3"]].dropna()
                if len(gg) >= 10 and gg[c].nunique() > 1:
                    ics.append(gg[c].corr(gg["rel_ret3"], method="spearman"))
            feat_rows.append({"test_year": year, "feature": c,
                              "rank_ic": float(np.nanmean(ics))})
    pd.DataFrame(feat_rows).to_csv(OUT / "single_feature_ic.csv", index=False)

    # Ridge coefficients + LightGBM importance (2026 models)
    ridge_model, ridge_cols = last_models[2026]["ridge"]
    coef = pd.Series(ridge_model.steps[-1][1].coef_, index=ridge_cols)
    coef.sort_values(key=abs, ascending=False).to_csv(
        OUT / "ridge_coefficients.csv", header=["coef"])
    lgb_model, lgb_cols = last_models[2026]["lightgbm"]
    imp = pd.DataFrame({
        "feature": lgb_cols,
        "gain_share": lgb_model.booster_.feature_importance("gain")
        / lgb_model.booster_.feature_importance("gain").sum(),
    }).sort_values("gain_share", ascending=False)
    imp.to_csv(OUT / "feature_importance.csv", index=False)

    # Latest ranking
    latest_date = usable["date"].max()
    latest = usable[usable["date"] == latest_date].copy()
    vol_latest = pd.read_csv(
        ROOT.parent / "volatility_model" / "results" / "latest_forecast.csv")
    latest = latest.drop(columns=["vol_pred"]).merge(
        vol_latest[["coin", "pred_ridge"]].rename(
            columns={"pred_ridge": "vol_pred"}), on="coin", how="left")
    train_all = usable[(usable["date"] <= latest_date - pd.Timedelta(days=3))
                       & usable["y"].notna()]
    models_all = fit_models(train_all)
    scores = score_all(models_all, latest)
    for c in scores.columns:
        latest[f"score_{c}"] = scores[c]
    for c in ["ridge", "ranker"]:
        w = target_weights(latest, f"score_{c}", "invvol")
        latest[f"weight_{c}"] = latest["coin"].map(w).fillna(0.0)
    latest_out = latest[[
        "date", "coin", "vol_pred", "score_momentum", "score_ridge",
        "score_lightgbm", "score_ranker", "weight_ridge", "weight_ranker",
    ]].sort_values("score_ridge", ascending=False)
    latest_out.to_csv(OUT / "latest_ranking.csv", index=False)
    print(f"\nlatest {latest_date.date()} coins={len(latest_out)}")
    print(latest_out.round(4).to_string(index=False))

    # Chart: pooled cumulative PnL (primary) + quintile spreads
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for c in ["momentum", "ridge", "lightgbm", "ranker"]:
        dp = all_daily[(all_daily.model == c)
                       & (all_daily.schedule == "staggered3")
                       & (all_daily.weighting == "invvol")].sort_values("date")
        axes[0].plot(dp["date"], (1 + dp["pnl"]).cumprod(), label=c)
    axes[0].legend()
    axes[0].set_title("Long-short equity, staggered 3d, inv-vol (2025-2026)")
    axes[0].set_ylabel("equity (start=1)")
    pooled_sig = sig[sig.test_year == "2025-2026"]
    axes[1].bar(pooled_sig["model"], pooled_sig["quintile_spread_72h_pct"])
    axes[1].axhline(0, color="grey", linewidth=0.8)
    axes[1].set_ylabel("top-bottom quintile rel. return per 72h (%)")
    axes[1].set_title("Quintile spread, pooled")
    plt.setp(axes[1].get_xticklabels(), rotation=30, ha="right")
    fig.tight_layout()
    fig.savefig(OUT / "chart.png", dpi=150)

    # Success bar check
    checks = {}
    for c in ["ridge", "lightgbm", "ranker"]:
        ic_ok = all(
            sig[(sig.model == c) & (sig.test_year == y)]["rank_ic_mean"].iloc[0] > 0
            for y in (2025, 2026))
        pnl_ok = all(
            primary[(primary.model == c) & (primary.test_year == y)]
            ["total_return_pct"].iloc[0] > 0
            for y in (2025, 2026))
        checks[c] = {"rank_ic_positive_both_years": bool(ic_ok),
                     "portfolio_profitable_both_years": bool(pnl_ok)}
    report = {
        "latest_ranking_date": str(latest_date.date()),
        "latest_coins": int(len(latest_out)),
        "success_bar": checks,
        "note": "2026 not untouched in broader programme; see README.",
    }
    (OUT / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
