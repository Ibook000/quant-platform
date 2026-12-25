"""Volatility model v1: predict next-72h (and 24h) realized volatility.

See README.md for the fixed task definition. Decision time is daily
00:00 Asia/Shanghai; features use completed hourly bars before that,
labels use the following 1 / 3 Shanghai calendar days.
"""
from __future__ import annotations

import json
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
from sklearn.preprocessing import FunctionTransformer, StandardScaler

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "supertrend_cross_section_robustness" / "data"
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)

FEATURES = [
    "log_rv1", "log_rv3", "log_rv7", "log_rv30",
    "down_share3", "log_down_vol3", "log_up_vol3",
    "log_maxabs1", "log_maxabs3", "log_meanabs3",
    "log_park1", "log_park3", "log_atr3",
    "ret1", "log_absret1", "ret3", "log_absret3",
    "log_dollar_rel1", "log_dollar_rel3",
    "funding_mean1", "log_funding_abs1", "funding_mean3", "log_funding_abs3",
    "log_btc_rv1", "log_btc_rv3", "log_mkt_rv1", "log_mkt_rv3",
    "log_rv_rel_mkt3", "drawdown30", "log_age",
]
HAR_FEATURES = ["log_rv1", "log_rv7", "log_rv30"]


def build_daily_panel() -> pd.DataFrame:
    members = pd.read_parquet(DATA / "members_top20pct.parquet")
    members["date"] = pd.to_datetime(members["date"])
    coins = sorted(members["coin"].unique())

    bars = pd.read_parquet(DATA / "bars_1h.parquet")
    bars = bars[bars["coin"].isin(coins)].sort_values(["coin", "datetime"])
    g = bars.groupby("coin", sort=False)
    prev_close = g["close"].shift(1)
    prev_dt = g["datetime"].shift(1)
    contiguous = (bars["datetime"] - prev_dt) == pd.Timedelta(hours=1)
    bars["logret"] = np.where(
        contiguous, np.log(bars["close"] / prev_close), np.nan
    )
    bars["sq"] = bars["logret"] ** 2
    bars["down_sq"] = np.where(bars["logret"] < 0, bars["sq"], 0.0)
    bars["up_sq"] = np.where(bars["logret"] > 0, bars["sq"], 0.0)
    bars["absret"] = bars["logret"].abs()
    bars["park_var"] = (np.log(bars["high"] / bars["low"]) ** 2) / (4 * np.log(2))
    tr = pd.concat(
        [
            bars["high"] - bars["low"],
            (bars["high"] - prev_close).abs(),
            (bars["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    bars["atr_pct"] = tr / bars["close"]
    bars["dollar"] = bars["close"] * bars["volume"]

    # EWMA of hourly squared returns, 72h half-life -> daily vol at bar close
    alpha = 1 - np.exp(-np.log(2) / 72)
    bars["ewma_var_h"] = (
        bars.groupby("coin", sort=False)["sq"]
        .ewm(alpha=alpha, adjust=False, min_periods=72)
        .mean()
        .reset_index(level=0, drop=True)
    )
    bars["ewma_vol"] = np.sqrt(bars["ewma_var_h"] * 24)

    # Shanghai calendar-day bucket of the bar start
    bars["bucket"] = (bars["datetime"] + pd.Timedelta(hours=8)).dt.normalize()

    daily = (
        bars.groupby(["coin", "bucket"])
        .agg(
            n_bars=("close", "size"),
            n_ret=("logret", "count"),
            daily_var=("sq", "sum"),
            down_var=("down_sq", "sum"),
            up_var=("up_sq", "sum"),
            park_var=("park_var", "sum"),
            maxabs=("absret", "max"),
            meanabs=("absret", "mean"),
            atr_pct=("atr_pct", "mean"),
            dollar=("dollar", "sum"),
            day_ret=("logret", "sum"),
            close=("close", "last"),
            high=("high", "max"),
            ewma_vol=("ewma_vol", "last"),
        )
        .reset_index()
    )
    # Require a reasonably complete day for variance to be meaningful
    incomplete = (daily["n_bars"] < 18) | (daily["n_ret"] < 18)
    for c in ["daily_var", "down_var", "up_var", "park_var", "day_ret"]:
        daily.loc[incomplete, c] = np.nan

    funding = pd.read_parquet(DATA / "funding_1h.parquet")
    funding = funding[funding["coin"].isin(coins)].copy()
    # Funding timestamp t is known at t; bucket (T-24h, T] into the
    # Shanghai day ending at T. Hourly timestamps: +7h lands in that day.
    funding["bucket"] = (funding["datetime"] + pd.Timedelta(hours=7)).dt.normalize()
    funding["funding_abs"] = funding["funding_rate"].abs()
    fund_daily = (
        funding.groupby(["coin", "bucket"])
        .agg(funding_mean=("funding_rate", "mean"),
             funding_abs=("funding_abs", "mean"))
        .reset_index()
    )
    daily = daily.merge(fund_daily, on=["coin", "bucket"], how="left")

    # Reindex each coin onto the full calendar so rolling windows are
    # calendar windows, not observation-count windows.
    all_dates = pd.date_range(daily["bucket"].min(), daily["bucket"].max(), freq="D")
    idx = pd.MultiIndex.from_product([coins, all_dates], names=["coin", "bucket"])
    daily = daily.set_index(["coin", "bucket"]).reindex(idx).reset_index()
    daily = daily.sort_values(["coin", "bucket"]).reset_index(drop=True)
    return daily, members


def add_features(daily: pd.DataFrame) -> pd.DataFrame:
    df = daily.copy()
    g = df.groupby("coin", sort=False)

    def roll(col, window, min_periods, agg="mean"):
        r = g[col].rolling(window, min_periods=min_periods)
        out = getattr(r, agg)()
        return out.reset_index(level=0, drop=True)

    df["rv1"] = np.sqrt(df["daily_var"])
    df["rv3"] = np.sqrt(roll("daily_var", 3, 3))
    df["rv7"] = np.sqrt(roll("daily_var", 7, 5))
    df["rv30"] = np.sqrt(roll("daily_var", 30, 20))
    df["down_vol3"] = np.sqrt(roll("down_var", 3, 3))
    df["up_vol3"] = np.sqrt(roll("up_var", 3, 3))
    df["down_share3"] = roll("down_var", 3, 3, "sum") / roll("daily_var", 3, 3, "sum")
    df["park1"] = np.sqrt(df["park_var"])
    df["park3"] = np.sqrt(roll("park_var", 3, 3))
    df["maxabs1"] = df["maxabs"]
    df["maxabs3"] = roll("maxabs", 3, 3, "max")
    df["meanabs3"] = roll("meanabs", 3, 3)
    df["atr3"] = roll("atr_pct", 3, 3)
    df["ret1"] = df["day_ret"]
    df["absret1"] = df["day_ret"].abs()
    df["ret3"] = roll("day_ret", 3, 3, "sum")
    df["absret3"] = df["ret3"].abs()
    dollar30 = roll("dollar", 30, 20)
    df["log_dollar_rel1"] = np.log(df["dollar"] / dollar30)
    df["log_dollar_rel3"] = np.log(roll("dollar", 3, 3) / dollar30)
    df["funding_mean1"] = df["funding_mean"]
    df["funding_abs1"] = df["funding_abs"]
    df["funding_mean3"] = roll("funding_mean", 3, 2)
    df["funding_abs3"] = roll("funding_abs", 3, 2)
    df["drawdown30"] = df["close"] / roll("high", 30, 20, "max") - 1
    df["age_days"] = g["daily_var"].transform(lambda s: s.notna().cumsum())
    df["log_age"] = np.log1p(df["age_days"].clip(upper=365))

    for c in ["rv1", "rv3", "rv7", "rv30", "down_vol3", "up_vol3", "park1", "park3"]:
        df[f"log_{c}"] = np.log(df[c].clip(lower=1e-6))
    # Heavy-tailed positive features enter in logs: raw values let a linear
    # model extrapolate with huge cancelling terms on extreme coins.
    df["log_maxabs1"] = np.log(df["maxabs1"].clip(lower=1e-4))
    df["log_maxabs3"] = np.log(df["maxabs3"].clip(lower=1e-4))
    df["log_meanabs3"] = np.log(df["meanabs3"].clip(lower=1e-5))
    df["log_atr3"] = np.log(df["atr3"].clip(lower=1e-5))
    df["log_absret1"] = np.log(df["absret1"].clip(lower=1e-4))
    df["log_absret3"] = np.log(df["absret3"].clip(lower=1e-4))
    df["log_funding_abs1"] = np.log(df["funding_abs1"].clip(lower=1e-7))
    df["log_funding_abs3"] = np.log(df["funding_abs3"].clip(lower=1e-7))

    # Labels: next 1 and next 3 Shanghai days after this bucket.
    # A decision on date D uses bucket D-1 features and buckets D..D+2 labels.
    df["label24"] = np.sqrt(g["daily_var"].shift(-1))
    fut = pd.concat(
        [g["daily_var"].shift(-k) for k in (1, 2, 3)], axis=1
    )
    df["label72"] = np.sqrt(fut.mean(axis=1).where(fut.notna().all(axis=1)))
    return df


def build_decision_panel(daily: pd.DataFrame, members: pd.DataFrame) -> pd.DataFrame:
    feat = daily.copy()
    feat["date"] = feat["bucket"] + pd.Timedelta(days=1)  # decision date
    panel = members.merge(feat, on=["coin", "date"], how="left",
                          suffixes=("", "_feat"))
    # Market context from the member universe at each decision date
    mkt = (
        panel.groupby("date")
        .agg(mkt_rv1=("rv1", "median"), mkt_rv3=("rv3", "median"))
        .reset_index()
    )
    btc = (
        daily[daily["coin"] == "BTC"][["bucket", "rv1", "rv3"]]
        .assign(date=lambda d: d["bucket"] + pd.Timedelta(days=1))
        .rename(columns={"rv1": "btc_rv1", "rv3": "btc_rv3"})
        .drop(columns="bucket")
    )
    panel = panel.merge(mkt, on="date", how="left").merge(btc, on="date", how="left")
    panel["log_mkt_rv1"] = np.log(panel["mkt_rv1"].clip(lower=1e-6))
    panel["log_mkt_rv3"] = np.log(panel["mkt_rv3"].clip(lower=1e-6))
    panel["log_btc_rv1"] = np.log(panel["btc_rv1"].clip(lower=1e-6))
    panel["log_btc_rv3"] = np.log(panel["btc_rv3"].clip(lower=1e-6))
    panel["log_rv_rel_mkt3"] = np.log(panel["rv3"] / panel["mkt_rv3"])
    return panel.sort_values(["date", "coin"]).reset_index(drop=True)


def fit_models(train: pd.DataFrame, target: str) -> dict:
    y = np.log(train[target].clip(lower=1e-6))
    models = {}
    har = make_pipeline(SimpleImputer(strategy="median"), Ridge(alpha=1.0))
    har.fit(train[HAR_FEATURES], y)
    models["har_ridge"] = ("log", har, HAR_FEATURES)

    ridge = make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler(),
        FunctionTransformer(lambda X: np.clip(X, -6, 6)),
        Ridge(alpha=10.0),
    )
    ridge.fit(train[FEATURES], y)
    models["ridge"] = ("log", ridge, FEATURES)

    lgbm = lgb.LGBMRegressor(
        n_estimators=500, learning_rate=0.03, num_leaves=31,
        min_child_samples=100, subsample=0.8, subsample_freq=1,
        colsample_bytree=0.8, reg_lambda=5.0, random_state=7, verbose=-1,
    )
    lgbm.fit(train[FEATURES], y)
    models["lightgbm"] = ("log", lgbm, FEATURES)
    return models


def predict(models: dict, df: pd.DataFrame, horizon: int) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    out["persistence"] = df["rv3"] if horizon == 72 else df["rv1"]
    out["ewma"] = df["ewma_vol"]
    for name, (kind, model, cols) in models.items():
        out[name] = np.exp(model.predict(df[cols]))
    return out


def metrics(df: pd.DataFrame, pred_col: str, target: str) -> dict:
    d = df[["date", target, pred_col]].dropna()
    d = d[(d[target] > 0) & (d[pred_col] > 0)]
    y, p = d[target], d[pred_col]
    ratio = (y / p) ** 2
    rank_ics = []
    for _, grp in d.groupby("date"):
        if len(grp) >= 10:
            rank_ics.append(grp[target].corr(grp[pred_col], method="spearman"))
    return {
        "n": len(d),
        "qlike": float((ratio - np.log(ratio) - 1).mean()),
        "mae_pp": float((p - y).abs().mean() * 100),
        "rmse_pp": float(np.sqrt(((p - y) ** 2).mean()) * 100),
        "log_corr": float(np.log(y).corr(np.log(p))),
        "rank_ic": float(np.nanmean(rank_ics)),
        "calib_mean_pred_over_actual": float(p.mean() / y.mean()),
        "mean_actual_daily_vol_pct": float(y.mean() * 100),
        "mean_pred_daily_vol_pct": float(p.mean() * 100),
    }


def main() -> None:
    daily, members = build_daily_panel()
    daily = add_features(daily)
    panel = build_decision_panel(daily, members)
    assert not panel.duplicated(["date", "coin"]).any()
    usable = panel.dropna(subset=["rv1", "rv3"]).copy()
    print(f"panel rows={len(panel)} usable={len(usable)} "
          f"dates {usable.date.min().date()}..{usable.date.max().date()} "
          f"coins/day median={usable.groupby('date').size().median()}")

    rows, pred_frames = [], []
    last_models = {}
    for horizon, target in [(72, "label72"), (24, "label24")]:
        for year in (2025, 2026):
            test_start = pd.Timestamp(f"{year}-01-01")
            # Purge: training labels (3 days) must end before the test year
            train = usable[
                (usable["date"] <= test_start - pd.Timedelta(days=3))
                & usable[target].notna()
            ]
            test = usable[
                (usable["date"] >= test_start)
                & (usable["date"] < test_start + pd.Timedelta(days=366))
                & (usable["date"].dt.year == year)
                & usable[target].notna()
            ].copy()
            models = fit_models(train, target)
            if horizon == 72:
                last_models[year] = models
            preds = predict(models, test, horizon)
            for c in preds.columns:
                test[f"pred_{c}"] = preds[c]
                m = metrics(test, f"pred_{c}", target)
                rows.append({"horizon_h": horizon, "test_year": year,
                             "model": c, "train_n": len(train), **m})
            keep = ["date", "coin", target] + [f"pred_{c}" for c in preds.columns]
            pf = test[keep].copy()
            pf["horizon_h"] = horizon
            pf = pf.rename(columns={target: "actual"})
            pred_frames.append(pf)
            print(f"h={horizon} year={year} train={len(train)} test={len(test)}")

    met = pd.DataFrame(rows)
    # Pooled 2025-2026
    pooled_rows = []
    all_preds = pd.concat(pred_frames)
    for (horizon, ), grp in all_preds.groupby(["horizon_h"]):
        for c in ["persistence", "ewma", "har_ridge", "ridge", "lightgbm"]:
            m = metrics(grp, f"pred_{c}", "actual")
            pooled_rows.append({"horizon_h": horizon, "test_year": "2025-2026",
                                "model": c, "train_n": np.nan, **m})
    met = pd.concat([met, pd.DataFrame(pooled_rows)], ignore_index=True)
    met.to_csv(OUT / "metrics.csv", index=False)
    all_preds.to_parquet(OUT / "predictions_test.parquet", index=False)
    print(met.to_string(index=False))

    # QLIKE difference significance: circular block bootstrap over dates
    # (7-day blocks for the overlapping 72h labels and regime persistence).
    # Daily-mean differences, so cross-sectionally correlated coins on the
    # same day do not inflate the sample size.
    rng = np.random.default_rng(7)
    sig_rows = []
    for horizon in (72, 24):
        dd = all_preds[all_preds.horizon_h == horizon].copy()

        def qlike_series(col, dd=dd):
            ratio = (dd["actual"] / dd[col]) ** 2
            return ratio - np.log(ratio) - 1

        for a, b in [("pred_ridge", "pred_persistence"),
                     ("pred_ridge", "pred_har_ridge"),
                     ("pred_ridge", "pred_lightgbm"),
                     ("pred_lightgbm", "pred_persistence")]:
            diff = (qlike_series(a) - qlike_series(b)).groupby(dd["date"]).mean()
            x, n = diff.values, len(diff)
            starts = rng.integers(0, n, size=(2000, int(np.ceil(n / 7))))
            idx = (starts[:, :, None] + np.arange(7)) % n
            means = x[idx].reshape(2000, -1)[:, :n].mean(axis=1)
            sig_rows.append({
                "horizon_h": horizon, "model_a": a, "model_b": b,
                "daily_mean_qlike_diff_a_minus_b": float(x.mean()),
                "ci95_low": float(np.quantile(means, 0.025)),
                "ci95_high": float(np.quantile(means, 0.975)),
                "prob_a_better": float((means < 0).mean()),
            })
    pd.DataFrame(sig_rows).to_csv(OUT / "significance.csv", index=False)

    # Decile calibration, LightGBM 72h pooled
    d = all_preds[all_preds.horizon_h == 72].dropna(
        subset=["actual", "pred_ridge"]).copy()
    d["decile"] = pd.qcut(d["pred_ridge"], 10, labels=False) + 1
    calib = (
        d.groupby("decile")
        .agg(n=("actual", "size"),
             pred_pct=("pred_ridge", lambda s: s.mean() * 100),
             actual_pct=("actual", lambda s: s.mean() * 100),
             median_actual_pct=("actual", lambda s: s.median() * 100))
        .reset_index()
    )
    calib.to_csv(OUT / "calibration_deciles.csv", index=False)

    # Feature importance from the 2026 LightGBM (72h)
    lgb_model = last_models[2026]["lightgbm"][1]
    imp = pd.DataFrame({
        "feature": FEATURES,
        "gain_importance": lgb_model.booster_.feature_importance("gain"),
    }).sort_values("gain_importance", ascending=False)
    imp["gain_share"] = imp["gain_importance"] / imp["gain_importance"].sum()
    imp.to_csv(OUT / "feature_importance.csv", index=False)

    # Latest forecast: last decision date with features available
    latest_date = usable["date"].max()
    latest = usable[usable["date"] == latest_date].copy()
    train_all = usable[
        (usable["date"] <= latest_date - pd.Timedelta(days=3))
        & usable["label72"].notna()
    ]
    models_all = fit_models(train_all, "label72")
    preds = predict(models_all, latest, 72)
    for c in preds.columns:
        latest[f"pred_{c}"] = preds[c]
    latest["size_rel_median"] = (
        latest["pred_ridge"].median() / latest["pred_ridge"]
    ).clip(0.3, 2.0)
    latest_out = latest[[
        "date", "coin", "rv1", "rv3", "rv7", "rv30",
        "pred_persistence", "pred_ewma", "pred_har_ridge",
        "pred_ridge", "pred_lightgbm", "size_rel_median",
    ]].sort_values("pred_ridge")
    latest_out.to_csv(OUT / "latest_forecast.csv", index=False)
    print(f"\nlatest decision date {latest_date.date()} coins={len(latest_out)}")
    print(latest_out.to_string(index=False))

    # Chart: decile calibration + monthly median actual vs predicted
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(calib["pred_pct"], calib["actual_pct"], "o-")
    lims = [min(calib.pred_pct.min(), calib.actual_pct.min()) * 0.9,
            max(calib.pred_pct.max(), calib.actual_pct.max()) * 1.1]
    axes[0].plot(lims, lims, "--", color="grey")
    axes[0].set_xlabel("predicted daily vol % (decile mean)")
    axes[0].set_ylabel("realised daily vol % (decile mean)")
    axes[0].set_title("Ridge 72h calibration, 2025-2026")
    monthly = (
        d.set_index("date")[["actual", "pred_ridge", "pred_persistence"]]
        .resample("ME").median() * 100
    )
    monthly.plot(ax=axes[1])
    axes[1].set_ylabel("median daily vol %")
    axes[1].set_title("Monthly median: actual vs predicted (72h)")
    fig.tight_layout()
    fig.savefig(OUT / "calibration.png", dpi=150)

    report = {
        "decision_time": "daily 00:00 Asia/Shanghai",
        "universe": "top20pct membership",
        "panel_rows": int(len(panel)),
        "usable_rows": int(len(usable)),
        "date_range": [str(usable.date.min().date()), str(usable.date.max().date())],
        "latest_forecast_date": str(latest_date.date()),
        "latest_coins": int(len(latest_out)),
        "note_2026": "2026 was the OOS year for the earlier cross-sectional "
                     "strategy; walk-forward clean for this model, not untouched overall.",
    }
    (OUT / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
