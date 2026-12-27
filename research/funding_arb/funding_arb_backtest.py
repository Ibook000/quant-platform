"""Funding-rate arbitrage backtest: long spot + short equal-notional perp.

Data: data_cache/funding/*.parquet (hourly rows; binance_funding_rate is
non-zero only at the 00/08/16 UTC settlements, so summing a day's rows =
that day's 3 settlements).

Simplifications (stated in the report):
- Spot/perp price moves cancel exactly; basis fluctuation ignored.
- Fees: spot 0.03% + perp 0.03% per open, same per close
  (round trip 0.12% of notional; real Binance spot taker is higher).
- Returns are on NOTIONAL (spot value = perp short value). Capital needed
  depends on margin mode: 1x isolated margin => 2x notional total capital;
  unified margin with spot as collateral => ~1x notional.

Strategies:
1. btc_hold      : BTC arb held the whole period, no switching.
2. btc_positive  : hold BTC arb only while trailing-3d average funding
                   (per settlement) > +0.005% to enter, exit when < 0.
                   Decision at day end, applied next day (no lookahead).
3. rotate_top3   : every day pick the 3 coins with highest trailing-3d
                   average funding among those > 0, equal weight;
                   fees charged on turnover.
"""
import glob
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
POOL = ["BTC", "ETH", "SOL", "BNB", "XRP", "DOGE", "LINK", "TRX", "BCH", "NEAR"]
FEE_ONE_WAY = 0.0003 + 0.0003  # spot + perp, per open or close
START, END = "2022-01-01", "2026-12-25"


def load_daily():
    """Daily funding received by the perp short, per coin.

    Venue splice (data limitation, disclosed in report): Binance settlement
    rates 2022-01..2023-10, Hyperliquid hourly funding summed per day from
    2023-11 on (Binance column is empty in the cache after 2023-10; HL
    funding ran higher/more volatile in the 2023 overlap, so 2024+ figures
    are optimistic vs Binance). Some coins settled every 2-4h in stress
    periods; summing all settlement rows captures that.
    """
    frames = []
    for p in sorted(glob.glob(os.path.join(ROOT, "data_cache", "funding", "*.parquet"))):
        d = pd.read_parquet(p, columns=["datetime", "coin",
                                        "binance_funding_rate", "funding_rate"])
        frames.append(d[d.coin.isin(POOL)])
    f = pd.concat(frames)
    f["date"] = f["datetime"].dt.normalize()
    f["rate"] = np.where(f["date"] < "2023-11-01",
                         f["binance_funding_rate"], f["funding_rate"])
    daily = (f.groupby(["date", "coin"])["rate"].sum()
               .unstack("coin").sort_index())
    daily = daily.loc[START:END]
    return daily


def stats(name, ret, extra=None):
    ret = ret.dropna()
    eq = (1 + ret).cumprod()
    years = len(ret) / 365.25
    cagr = eq.iloc[-1] ** (1 / years) - 1
    yearly = ret.groupby(ret.index.year).apply(lambda r: (1 + r).prod() - 1)
    monthly = ret.groupby(ret.index.to_period("M")).apply(lambda r: (1 + r).prod() - 1)
    out = {
        "strategy": name,
        "total_return_notional": float(eq.iloc[-1] - 1),
        "cagr_notional": float(cagr),
        "yearly": {int(k): float(v) for k, v in yearly.items()},
        "worst_month": [str(monthly.idxmin()), float(monthly.min())],
        "best_month": [str(monthly.idxmax()), float(monthly.max())],
        "neg_days_share": float((ret < 0).mean()),
    }
    if extra:
        out.update(extra)
    return out


def main():
    daily = load_daily()
    print("coverage", daily.index.min(), daily.index.max(), "coins", list(daily.columns))
    print("missing per coin:\n", daily.isna().sum().to_string())
    daily = daily.fillna(0.0)
    trail3 = daily.rolling(3).mean() / 3.0  # avg per settlement

    results = []

    # 1. BTC hold
    ret = daily["BTC"].copy()
    ret.iloc[0] -= FEE_ONE_WAY
    ret.iloc[-1] -= FEE_ONE_WAY
    results.append(stats("btc_hold", ret))

    # 2. BTC positive-only with hysteresis
    sig = trail3["BTC"].shift(1)
    hold = pd.Series(False, index=daily.index)
    state = False
    for i, v in enumerate(sig):
        if not state and pd.notna(v) and v > 0.00005:
            state = True
        elif state and pd.notna(v) and v < 0:
            state = False
        hold.iloc[i] = state
    switches = int(hold.ne(hold.shift(1, fill_value=False)).sum())
    ret2 = daily["BTC"].where(hold, 0.0)
    ret2 = ret2 - hold.ne(hold.shift(1, fill_value=False)) * FEE_ONE_WAY
    results.append(stats("btc_positive", ret2,
                         {"switches": switches, "holding_share": float(hold.mean())}))

    # 3. Rotate top3 by trailing funding, positive only
    score = trail3.shift(1)
    weights = pd.DataFrame(0.0, index=daily.index, columns=daily.columns)
    for date, row in score.iterrows():
        top = row[row > 0].nlargest(3)
        if len(top):
            weights.loc[date, top.index] = 1.0 / 3.0  # missing slots stay cash
    turnover = weights.diff().abs().sum(axis=1).fillna(weights.iloc[0].abs().sum())
    ret3 = (weights * daily).sum(axis=1) - turnover * FEE_ONE_WAY
    results.append(stats("rotate_top3", ret3,
                         {"avg_invested": float(weights.sum(axis=1).mean()),
                          "avg_daily_turnover": float(turnover.mean())}))

    # Funding facts (per settlement = daily/3 approx; use settlement rows for BTC)
    btc = daily["BTC"]
    neg_share = float((btc < 0).mean())
    # longest consecutive negative-funding days (BTC daily sum < 0)
    streak = mx = 0
    for v in btc:
        streak = streak + 1 if v < 0 else 0
        mx = max(mx, streak)
    facts = {
        "btc_neg_days_share": neg_share,
        "btc_longest_neg_streak_days": int(mx),
        "pool_daily_funding_max": [str(daily.stack().idxmax()), float(daily.stack().max())],
        "pool_daily_funding_min": [str(daily.stack().idxmin()), float(daily.stack().min())],
        "btc_avg_funding_per_settlement": float(btc.mean() / 3),
        "btc_avg_annualised_funding": float(btc.mean() * 365.25),
        "per_coin_avg_annualised_funding": {
            c: float(daily[c].mean() * 365.25) for c in daily.columns},
        "per_coin_neg_days_share": {
            c: float((daily[c] < 0).mean()) for c in daily.columns},
    }

    out = {"period": [str(daily.index.min().date()), str(daily.index.max().date())],
           "pool": POOL, "fee_one_way": FEE_ONE_WAY,
           "results": results, "facts": facts}
    with open(os.path.join(HERE, "funding_arb_results.json"), "w") as fh:
        json.dump(out, fh, indent=1, ensure_ascii=False)
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
