"""Large-cap-only variant, requested by the user 2026-12-25.

Fixed list of long-standing large-cap coins (chosen as large caps at the
start of the sample, including several that later fell in rank, to limit
survivorship bias). Same Ridge model, features, label and portfolio
construction as v1; only the universe changes. Labels and cross-sectional
standardisation are recomputed inside the large-cap universe.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import rank_model as rm  # noqa: E402

LARGECAP = [
    "BTC", "ETH", "BNB", "SOL", "XRP", "DOGE", "ADA", "TRX", "LINK",
    "DOT", "LTC", "BCH", "XLM", "ATOM", "NEAR", "UNI", "FIL", "ICP",
    "AVAX", "ARB", "OP", "SUI", "APT", "AAVE",
]


def main() -> None:
    dates = pd.date_range("2023-11-05", "2026-12-25", freq="D")
    members = pd.MultiIndex.from_product(
        [dates, LARGECAP], names=["date", "coin"]).to_frame(index=False)
    panel, returns = rm.build_panel(members_override=members)
    df = panel.copy()
    coverage = df.groupby("date")["coin"].nunique()
    print("coins/day in panel: median", coverage.median(),
          "min", coverage.min(), "max", coverage.max())
    print("missing coin-days vs full list:",
          int((len(LARGECAP) - coverage).clip(lower=0).sum()))

    # Recompute label + standardisation inside large-cap universe
    df["rel_ret3"] = df["ret_next3"] - df.groupby("date")["ret_next3"].transform("median")
    df["rel_ret1"] = df["ret_next1"] - df.groupby("date")["ret_next1"].transform("median")
    df["y"] = (df["rel_ret3"] / (df["rv7"] * np.sqrt(3))).clip(-3, 3)
    for c in rm.CORE:
        grp = df.groupby("date")[c]
        med = grp.transform("median")
        mad = (df[c] - med).abs().groupby(df["date"]).transform("median")
        scale = (1.4826 * mad).replace(0, np.nan)
        scale = scale.fillna(grp.transform("std")).replace(0, np.nan)
        df[f"{c}_z"] = ((df[c] - med) / scale).clip(-3, 3).fillna(0.0)
    df["vol_pred"] = df["rv3"]  # trailing vol for sizing in this variant
    usable = df.dropna(subset=["rv7", "mom7"]).copy()

    rows, daily_frames = [], []
    for year in (2025, 2026):
        test_start = pd.Timestamp(f"{year}-01-01")
        train = usable[(usable["date"] <= test_start - pd.Timedelta(days=3))
                       & usable["y"].notna()]
        test = usable[usable["date"].dt.year == year].copy()
        models = rm.fit_models(train)
        scores = rm.score_all(models, test)
        for c in ["momentum", "ridge"]:
            test[f"score_{c}"] = scores[c]
            m = rm.signal_metrics(test, f"score_{c}")
            m.pop("_ics")
            dp, contrib = rm.simulate(test, returns, f"score_{c}",
                                      "staggered3", "invvol",
                                      return_contrib=True)
            dp["model"], dp["test_year"] = c, year
            daily_frames.append(dp)
            pm = rm.portfolio_metrics(dp)
            # beta vs large-cap median return + hedged return (in-sample beta)
            mkt = (test.groupby("date")["ret_next1"].median()
                   .rename("mkt_ret").reset_index())
            dp2 = dp.merge(mkt, on="date", how="left").dropna(subset=["mkt_ret"])
            beta = dp2["pnl"].cov(dp2["mkt_ret"]) / dp2["mkt_ret"].var()
            hedged = dp2["pnl"] - beta * dp2["mkt_ret"]
            rows.append({
                "test_year": year, "model": c, **m, **pm,
                "beta_mkt_median": float(beta),
                "hedged_total_return_pct": float(((1 + hedged).prod() - 1) * 100),
                "hedged_sharpe": float(hedged.mean() / hedged.std() * np.sqrt(365)),
            })
            print(year, c, "IC", round(m["rank_ic_mean"], 4),
                  "ret%", round(pm["total_return_pct"], 2),
                  "sharpe", round(pm["sharpe"], 3),
                  "maxDD%", round(pm["max_drawdown_pct"], 2),
                  "beta", round(float(beta), 3),
                  "hedged%", round(rows[-1]["hedged_total_return_pct"], 2))
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "results" / "largecap_metrics.csv", index=False)
    pd.concat(daily_frames).to_csv(
        ROOT / "results" / "largecap_portfolio_daily.csv", index=False)

    # Latest ranking among large caps present on the last date
    latest_date = usable["date"].max()
    latest = usable[usable["date"] == latest_date].copy()
    train_all = usable[(usable["date"] <= latest_date - pd.Timedelta(days=3))
                       & usable["y"].notna()]
    models_all = rm.fit_models(train_all)
    scores = rm.score_all(models_all, latest)
    latest["score_ridge"] = scores["ridge"]
    w = rm.target_weights(latest, "score_ridge", "invvol")
    latest["weight_ridge"] = latest["coin"].map(w).fillna(0.0)
    latest_out = latest[["date", "coin", "score_ridge", "weight_ridge"]] \
        .sort_values("score_ridge", ascending=False)
    latest_out.to_csv(ROOT / "results" / "largecap_latest_ranking.csv",
                      index=False)
    print("\nlatest", latest_date.date(), len(latest_out), "coins")
    print(latest_out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
