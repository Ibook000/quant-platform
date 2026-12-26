"""Pairs-trading backtest: buy the weak / short the strong leg of a
highly correlated coin pair when their log-price spread deviates.

Design (anti-overfit choices stated up front):
- Pool: 16 large caps present since 2022 (data_cache48 hourly klines,
  resampled to UTC daily closes).
- Pair selection is ROLLING, never full-sample: every 90 days, rank all
  pool pairs by trailing-180d daily-return correlation and greedily pick
  the top 5 disjoint pairs (each coin used once). Those pairs trade for
  the next 90 days. A fixed BTC-ETH pair is run as the single-pair
  baseline (common-sense pair, not data-mined).
- Spread = log(Pa) - log(Pb); z = (spread - 60d rolling mean) / 60d
  rolling std. Enter |z| > entry (default 2.0), exit |z| < 0.5,
  stop |z| > 3.5 with a 10-day cooldown. Sensitivity: entry 1.5/2.5.
- Dollar-neutral: long 50% / short 50% of the pair's capital, gross =
  capital, no leverage. Signal at day-t close, position earns day t+1
  returns (no lookahead).
- Costs: 0.03% per leg per open/close (= 0.03% of pair capital per
  entry or exit event). Funding on both legs: long pays, short
  receives. Funding data splice as in research/funding_arb: Binance
  settlement rates until 2023-10, Hyperliquid hourly summed after
  (HL ran higher in the overlap, so funding drag/credit post-2023 is
  somewhat overstated vs Binance).
- Multi-pair portfolio: capital split equally across the 5 selected
  pairs; a pair with no signal holds cash (0 return).
"""
import glob
import itertools
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
POOL = ["BTC", "ETH", "BNB", "SOL", "XRP", "DOGE", "ADA", "TRX",
        "LINK", "DOT", "AVAX", "NEAR", "LTC", "UNI", "AAVE", "BCH"]
START, END = "2022-01-01", "2026-12-25"
FEE_EVENT = 0.0003          # per entry or exit, on pair capital
LOOKBACK_Z = 60
CORR_WIN, RESELECT = 180, 90
N_PAIRS = 5


def load_daily():
    """Daily close + daily funding-paid-by-long, wide frames."""
    closes, funds = [], []
    for p in sorted(glob.glob(os.path.join(ROOT, "data_cache48", "kline", "*.parquet"))):
        d = pd.read_parquet(p, columns=["datetime", "coin", "close"])
        closes.append(d[d.coin.isin(POOL)])
    k = pd.concat(closes)
    k["date"] = k.datetime.dt.normalize()
    px = (k.sort_values("datetime").groupby(["date", "coin"]).close.last()
            .unstack().sort_index())
    for p in sorted(glob.glob(os.path.join(ROOT, "data_cache48", "funding", "*.parquet"))):
        d = pd.read_parquet(p)
        d = d[d.coin.isin(POOL)].copy()
        # Binance settlement rate where present, else HL hourly rate;
        # summing a day's rows gives that day's total funding.
        d["rate"] = d.binance_funding_rate.fillna(d.funding_rate)
        funds.append(d[["datetime", "coin", "rate"]])
    f = pd.concat(funds)
    f["date"] = f.datetime.dt.normalize()
    fund = f.groupby(["date", "coin"]).rate.sum().unstack().sort_index()
    px = px.loc["2021-06-01":END]           # warm-up for rolling windows
    fund = fund.reindex(px.index).fillna(0.0)
    return px, fund


def zscore(spread):
    m = spread.rolling(LOOKBACK_Z).mean()
    s = spread.rolling(LOOKBACK_Z).std()
    return (spread - m) / s


def run_pair(px, fund, a, b, entry=2.0, exit_z=0.5, stop_z=3.5):
    """Daily returns (on pair capital) + trade list for one pair."""
    spread = np.log(px[a]) - np.log(px[b])
    z = zscore(spread)
    ret_a, ret_b = px[a].pct_change(), px[b].pct_change()
    dates = px.index
    pos = np.zeros(len(dates))        # +1 long a/short b, -1 reverse
    state, cooldown, entry_i = 0, 0, None
    trades = []
    for i in range(len(dates)):
        zi = z.iloc[i]
        if np.isnan(zi):
            continue
        if state == 0:
            if cooldown > 0:
                cooldown -= 1
            elif zi < -entry:         # a cheap vs b
                state, entry_i = 1, i
            elif zi > entry:
                state, entry_i = -1, i
        else:
            if abs(zi) < exit_z or abs(zi) > stop_z:
                trades.append((entry_i, i, state, abs(zi) > stop_z))
                if abs(zi) > stop_z:
                    cooldown = 10
                state, entry_i = 0, None
        pos[i] = state
    if state != 0:
        trades.append((entry_i, len(dates) - 1, state, False))
    # position decided at close t earns return t+1
    pos_eff = pd.Series(pos, index=dates).shift(1).fillna(0)
    gross = 0.5 * pos_eff * (ret_a - ret_b)
    funding = 0.5 * pos_eff * (-fund[a] + fund[b])
    turnover = pos_eff.diff().abs().fillna(0)     # 1 per entry/exit event
    daily = (gross + funding - FEE_EVENT * turnover).fillna(0)
    # per-trade net return over its holding window
    trade_rets, hold_days = [], []
    for ei, xi, s, stopped in trades:
        seg = daily.iloc[ei + 1:xi + 2]
        trade_rets.append(float((1 + seg).prod() - 1))
        hold_days.append(xi - ei)
    return daily, trade_rets, hold_days, [t[0] for t in trades]


def select_pairs(px, asof_idx):
    """Top-N disjoint pairs by trailing correlation, using data < asof."""
    rets = px.pct_change().iloc[asof_idx - CORR_WIN:asof_idx]
    corr = rets.corr()
    ranked = sorted(
        ((corr.loc[a, b], a, b) for a, b in itertools.combinations(POOL, 2)),
        reverse=True)
    used, picked = set(), []
    for c, a, b in ranked:
        if a in used or b in used:
            continue
        picked.append((a, b, round(float(c), 3)))
        used |= {a, b}
        if len(picked) == N_PAIRS:
            break
    return picked


def metrics(daily):
    daily = daily.loc[START:END]
    eq = (1 + daily).cumprod()
    years = len(daily) / 365.25
    total = float(eq.iloc[-1] - 1)
    ann = float(eq.iloc[-1] ** (1 / years) - 1)
    sharpe = float(daily.mean() / daily.std() * np.sqrt(365)) if daily.std() else 0
    dd = float((eq / eq.cummax() - 1).min())
    yearly = {str(y): round(float((1 + g).prod() - 1) * 100, 1)
              for y, g in daily.groupby(daily.index.year)}
    return {"total_pct": round(total * 100, 1), "annual_pct": round(ann * 100, 1),
            "sharpe": round(sharpe, 2), "maxdd_pct": round(dd * 100, 1),
            "yearly_pct": yearly}


def main():
    px, fund = load_daily()
    print("daily bars", px.shape, px.index.min().date(), px.index.max().date())
    out = {}

    # 1) fixed single pair BTC-ETH
    for entry in (1.5, 2.0, 2.5):
        daily, trets, holds, _ = run_pair(px, fund, "BTC", "ETH", entry=entry)
        m = metrics(daily)
        # trades fully inside the report window
        out[f"btc_eth_entry{entry}"] = {
            **m, "trades_all_period": len(trets),
            "win_rate_pct": round(100 * np.mean([t > 0 for t in trets]), 1) if trets else None,
            "avg_hold_days": round(float(np.mean(holds)), 1) if holds else None,
            "exposure_pct": round(100 * float((daily.loc[START:END] != 0).mean()), 1)}
        print(f"BTC-ETH entry={entry}", out[f"btc_eth_entry{entry}"])

    # 2) rolling-selected 5-pair portfolio
    for entry in (1.5, 2.0, 2.5):
        port = pd.Series(0.0, index=px.index)
        all_trets, all_holds, selections = [], [], []
        start_i = px.index.get_loc(START)
        for block_start in range(start_i, len(px), RESELECT):
            pairs = select_pairs(px, block_start)
            selections.append((str(px.index[block_start].date()), pairs))
            block = slice(block_start, min(block_start + RESELECT, len(px)))
            for a, b, c in pairs:
                daily, trets, holds, starts = run_pair(px, fund, a, b, entry=entry)
                port.iloc[block] += daily.iloc[block] / N_PAIRS
                for tr, hd, st in zip(trets, holds, starts):
                    if block_start <= st < block_start + RESELECT:
                        all_trets.append(tr); all_holds.append(hd)
        m = metrics(port)
        out[f"rolling5_entry{entry}"] = {
            **m,
            "trades": len(all_trets), "win_rate_pct": round(100 * float(np.mean([t > 0 for t in all_trets])), 1),
            "avg_hold_days": round(float(np.mean(all_holds)), 1),
            "active_day_pct": round(100 * float((port.loc[START:END] != 0).mean()), 1)}
        print(f"rolling5 entry={entry}", out[f"rolling5_entry{entry}"])
        if entry == 2.0:
            out["selections_sample"] = selections[::4]
            port.to_csv(os.path.join(HERE, "pairs_rolling5_daily.csv"),
                        header=["ret"])
            # correlation vs BTC and vs 16-coin cross-sectional (weekly)
            def wk(ret):  # weekly compounded return, labelled by week start
                r = (1 + ret).groupby(ret.index.to_period("W").start_time).prod() - 1
                return r
            port_w = wk(port.loc[START:END])
            btc_w = wk(px.BTC.loc[START:END].pct_change().fillna(0))
            dj = json.load(open(os.path.join(ROOT, "data.json")))
            curve = [s for s in dj["strategies"] if s["id"] == "user16_5d"][0]["curve"]
            cs = pd.Series({pd.Timestamp(c["date"]): c["equity"] for c in curve})
            cs_w = cs.pct_change()
            cs_w.index = cs_w.index.to_period("W").start_time
            j = pd.concat([port_w.rename("pairs"), btc_w.rename("btc"),
                           cs_w.rename("cs")], axis=1, sort=True).dropna()
            out["weekly_corr"] = {
                "vs_btc": round(float(j.pairs.corr(j.btc)), 3),
                "vs_cross_sectional_16coin": round(float(j.pairs.corr(j.cs)), 3),
                "weeks": len(j)}
            print("weekly corr", out["weekly_corr"])
            print("selections sample", selections[::4])

    # robustness: shorter 30d z window, rolling-5, entry 2.0
    global LOOKBACK_Z
    LOOKBACK_Z = 30
    port = pd.Series(0.0, index=px.index)
    start_i = px.index.get_loc(START)
    for block_start in range(start_i, len(px), RESELECT):
        block = slice(block_start, min(block_start + RESELECT, len(px)))
        for a, b, c in select_pairs(px, block_start):
            daily, *_ = run_pair(px, fund, a, b, entry=2.0)
            port.iloc[block] += daily.iloc[block] / N_PAIRS
    out["rolling5_entry2.0_z30"] = metrics(port)
    print("rolling5 entry=2.0 z30", out["rolling5_entry2.0_z30"])
    LOOKBACK_Z = 60

    with open(os.path.join(HERE, "pairs_results.json"), "w") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print("saved pairs_results.json")


if __name__ == "__main__":
    main()
