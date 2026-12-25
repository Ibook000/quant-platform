# Relative-strength ranking model v1

Started 2026-12-25, after the volatility model
(`../volatility_model/`), at the user's request.

## Task definition (fixed before running)

- Universe / decision time: same as the volatility model — AlphaPilot
  top20pct perpetuals, daily 00:00 Asia/Shanghai, features from completed
  hourly bars only.
- Question: which coins will be relatively stronger / weaker over the
  next 72 hours? Not whether the market rises or falls.
- Label: `(next-72h log return - cross-sectional median next-72h log
  return) / (trailing 7d daily vol * sqrt(3))`, clipped to [-3, 3].
  Trailing vol (known at decision time) is used in the label to avoid
  needing nested walk-forward vol forecasts inside the training set;
  the volatility model's forecast is used for position sizing.
- Features are cross-sectionally standardised each day (median / MAD,
  clipped at +/-3), so the model only sees relative information:
  risk-adjusted momentum 1/3/7/14/30d, distance from 7/30d highs,
  price vs 7/30d mean, RSI(14), relative vol and vol ratio, downside
  share, volume relative to 30d, liquidity level, funding level/change,
  BTC beta and correlation (30d), log age. LightGBM models also get
  market-context features (market vol, BTC 3d return) for interactions.

## Models (fixed hyperparameters, no test-set tuning)

1. Momentum baseline: 7d risk-adjusted momentum score.
2. Reversal baseline: minus 1d risk-adjusted return.
3. Ridge regression (alpha 10) on the clipped label.
4. LightGBM regression on the clipped label (same conservative
   parameters as the volatility model).
5. LightGBM Ranker (LambdaRank), relevance = within-day label decile.

## Validation

- Expanding walk-forward by calendar year, test 2025 then 2026,
  3-day purge at the boundary (same scheme as the volatility model;
  2026 is not an untouched dataset in the broader programme).
- Signal metrics: daily cross-sectional Rank IC vs realised relative
  return (mean, ICIR, block-bootstrap CI), quintile spread of next-72h
  relative returns.
- Portfolio: long top quintile / short bottom quintile, 50% gross per
  side, inverse-volatility weights within each side using the
  volatility model's walk-forward forecast (relative size clipped to
  [0.3, 2.0]); equal-weight variant reported as an ablation.
  Primary schedule: 3 staggered cohorts, each rebalancing every 3 days
  (matches the 72h horizon, removes start-date luck). Daily
  rebalancing reported for comparison.
  Costs: 0.03% of traded notional (same friction as the earlier
  cross-sectional work), funding included (long pays positive funding).
  Weight drift between rebalances is ignored; final exit cost is not
  charged. Missing next-day returns are counted and treated as 0.
- Success bar, stated in advance: Rank IC positive in both test years
  and the staggered long-short portfolio profitable after costs in
  both years. Anything less is not a tradable edge yet, whatever the
  pooled number says.

## Outputs

- `results/signal_metrics.csv`, `results/portfolio_metrics.csv`
- `results/predictions_test.parquet`, `results/portfolio_daily.csv`
- `results/latest_ranking.csv` — current universe ranked, with
  suggested long/short quintile weights
- `results/chart.png`, `results/report.json`

## Results v1 (staggered 3-day cohorts, inverse-vol weights, after costs)

| model | Rank IC 2025 | Rank IC 2026 | return 2025 | return 2026 | pooled Sharpe | pooled max DD |
|---|---|---|---|---|---|---|
| momentum | 0.024 | 0.021 | +15.7% | +39.0% | 1.20 | -25.2% |
| reversal | 0.004 | 0.001 | -16.9% | -19.2% | -1.29 | -40.4% |
| Ridge | 0.149 | 0.074 | +117.8% | +7.7% | 1.59 | -18.0% |
| LightGBM | 0.019 | 0.044 | +11.1% | -2.8% | 0.30 | -28.5% |
| Ranker | -0.006 | 0.003 | +13.0% | -20.0% | -0.16 | -28.3% |

Ridge is the only model passing the pre-stated bar (positive Rank IC
and profitable after costs in both years). Its IC halved from 2025 to
2026, so the edge is decaying or regime-dependent; pooled numbers
flatter it.

What the Ridge score actually is: mostly a quality / low-vol /
liquidity tilt, not pure momentum. Largest coefficients: BTC
correlation (+), relative vol (-), 14/30d momentum (+), volume
relative to 30d (+), BTC beta (-), liquidity level (+). Single-feature
ICs agree: low relative vol, near 30d highs, older coins, high BTC
correlation, low beta and high liquidity predicted relative strength
in both years.

Risk profile, stated plainly:
- Profit comes from the short leg. Pooled simple-sum leg PnL: long
  -41pp, short +140pp. The long leg lost money in both years.
- It is not beta-neutral: beta to the cross-sectional median coin
  return is -0.22 (correlation -0.53). It is effectively short alt
  beta / short weak alts and will bleed in broad alt rallies.
  Worst month -10.0%, positive months 75%.
- Concentration: top 5 contributing coins (mostly shorts: XPL,
  VIRTUAL, PONS, IP, KAITO) sum to +49pp of simple-sum PnL.
- Inverse-vol weighting vs equal weight: similar return, lower
  drawdown (-18.0% vs -21.1%) for Ridge. The vol model helps risk,
  not return.
- Turnover is low for Ridge (0.21/day staggered) because the score is
  persistent; fees total 4.7pp over two years at 0.03% friction.
  Short-leg capacity / squeeze risk on weak alts is not captured by
  this friction assumption.

Latest ranking (2026-12-25): long quintile XRP, ETH, BTC, BNB, AVAX,
LINK, LTC; short quintile WLFI, STRK, TRUMP, INIT, PONS, ALGO, XPL
(Ridge score, inverse-vol weights in `results/latest_ranking.csv`).

## Large-cap-only variant (user request, 2026-12-25)

Fixed list of 24 long-standing large caps (BTC ETH BNB SOL XRP DOGE ADA
TRX LINK DOT LTC BCH XLM ATOM NEAR UNI FIL ICP AVAX ARB OP SUI APT
AAVE), same Ridge/features/label/portfolio. Rank IC 0.087 in both 2025
and 2026 (more stable than the broad universe), but returns lower:
+41.2% in 2025 and +0.9% in 2026, max DD -14.1% / -19.5%. Beta to the
large-cap median return was still negative (-0.16 / -0.25) and the
beta-hedged return was +14.3% in 2025 and -22.6% in 2026, so the same
caveat applies: 2026 profit was net-short market exposure, not neutral
alpha. Files: `results/largecap_metrics.csv`,
`results/largecap_latest_ranking.csv`, code `largecap_variant.py`.

## Large-cap dynamic-only variant (2026-12-25, user concern: large caps can fall too)
Removed 5 static quality features (log_rv_rel_mkt3, log_dollar30, beta30, corr30, log_age); 17 dynamic trend/change features remain. Code: largecap_dynamic_variant.py; metrics: results/largecap_dynamic_metrics.csv.
- Rank IC 0.043 (2025) / 0.061 (2026) vs 0.087/0.087 all-features.
- Return +12.7% / +2.4% vs +41.1% / +0.9%; beta -0.035 / -0.216; beta-hedged +7.5% / -18.9%.
- BTC long/short frequency 53.5%/8.1% (was 70.4%/7.0%), ETH 39.6%/6.8% (was 65.2%/1.7%): big coins can be shorted more, but static quality carried much of the edge and 2026 hedged result stays negative.

## Large-cap market-switch variant (2026-12-25, user request)
Rule fixed before running: median mom7 and mom30 across 24 large caps both >0 = strong (long 75/short 25), both <0 = weak (long 25/short 75), else neutral 50/50. Gross 100%. Code: largecap_market_switch.py; metrics: results/largecap_market_switch_metrics.csv.
- Return 2025 +44.8% (no switch +41.1%), 2026 +9.1% (no switch +0.9%).
- Max drawdown worsened: -24.1% / -26.6% vs -14.1% / -19.5%; worst day 2026 -10.4%.
- Weak state dominated (178d in 2025, 138d in 2026), avg net exposure -16.5% / -8.5%, beta -0.36 / -0.41: switch mostly adds net-short market timing. Switch-only on median coin earned +19.4% / +16.9%, so gains are largely market-timing in a weak sample, not better coin selection. Latest state 2026-12-25: neutral.

## Volume top-24 universe variant (2026-12-25, user question)
Universe = top 24 by trailing 30d mean dollar volume, rolling daily (point-in-time), same count as fixed large-cap list. Code: volume_top24_variant.py; metrics: results/volume_top24_metrics.csv.
- Return +91.9% (2025) / -26.2% (2026), Rank IC 0.121 / 0.073, max DD -25.0% / -30.1%, beta-hedged +36.3% / -40.6%.
- Latest list overlaps fixed large-cap list only 11/24; meme coins (kPEPE/kSHIB/kBONK/kFLOKI) rank top by volume. BTC long 98.8% of days, short 0%.
- Conclusion: volume ranking brings hot/meme coins back in; much worse and unstable vs fixed large caps.

## Large-cap + OI/taker features (2026-12-25, user request)
Downloaded apilot oi/1h/crypto (open interest, top-position and account long/short ratios) and kline taker_buy_volume, 2023-11..2026-12, 24 large caps, coverage 100% from 2024. Daily features cached in data_extra/oi_taker_daily_24coins.parquet (raw monthly files deleted). Code: largecap_oi_taker_variant.py; metrics: results/largecap_oi_taker_metrics.csv.
- Base22: +41.1% / +0.9%, max DD -14.1% / -19.5%, hedged +14.2% / -22.6%, IC 0.087 / 0.087.
- Base+OI/taker (10 extra features): +48.7% / +13.1%, max DD -11.2% / -12.3%, hedged +21.7% / -7.8%, IC 0.085 / 0.073.
- OI/taker only: +38.9% / +17.1%, hedged +8.0% / -4.1%, IC 0.037 / 0.017.
- Stable signs both years: crowded longs (account/top-position ratio) and strong taker buying over 7d predict relative weakness (contrarian). IC did not improve and many variants have been tested on 2025/26, so treat improvement as provisional until validated on earlier years / paper trading.

## Long-history validation 2022-2026 (2026-12-25, user request)
Extended apilot data to 2020-01 for the 24 large caps (OI from 2020-08; pre-Hyperliquid funding filled with Binance settlement rate). Walk-forward test years 2022-2026, expanding train. Code: long_history_validation.py; metrics: results/long_history_validation_metrics.csv; panel cache: data_extra/long_panel_24coins.parquet.
- Unseen years base22: 2022 +42.6%, 2023 -15.0%, 2024 -7.7% (compounded +11.9%).
- Unseen years base+OI/taker: 2022 +25.0%, 2023 -3.4%, 2024 +22.7% (compounded +48.2%), shallower drawdown every year, beta-hedged better every year (-1.6%/-9.8%/+5.5% vs -3.9%/-21.3%/-21.8%) but still mostly negative.
- With long training, 2025 +32.6% vs base +34.7%, 2026 +20.6% vs +3.7%.
- Caveats: 20 coins/day in 2022 (some large caps did not exist), OI feature coverage 69% in 2022, fixed list chosen with hindsight, funding source changes era. Improvement survives unseen years; neutral alpha still not proven.

## Residual-label + beta-neutral variant (2026-12-26, user request)
Label changed to residual return: ret_next3 - beta90 * median_ret_next3, beta90 = trailing 90d slope vs median coin (pre-decision data only), vol-normalised. Optional beta-neutral gross scaling: long/short gross inversely proportional to side average beta (clipped 25/75). Base+OI/taker features, walk-forward 2022-2026. Code: residual_label_variant.py; metrics: results/residual_label_metrics.csv.
- Original label: +25.0/-3.4/+22.7/+32.6/+20.6%, beta -0.10..-0.25.
- Residual label: +38.9/+20.1/+9.4/+33.1/+1.8%, beta -0.08..-0.21, hedged +15.5/+15.5/-1.9/+1.5/-15.3%.
- Residual + beta-neutral: +20.2/+27.8/+28.2/+25.9/-8.9%, beta approx 0 every year, max DD -8.3/-11.5/-6.7/-7.7/-13.4%. Compounded 2022-26 about +126% vs original +137%, much smoother and genuinely market-neutral; 2026 decayed (residual IC 0.020).

## Fear & Greed variant (2026-12-26, user request)
Alternative.me Crypto Fear & Greed, decision date D uses value dated D-1. Tested on residual+beta-neutral: (A) interaction features fng x beta/crowding/momentum, (B) gross exposure 1.25-0.005*fng, (C) both. Code: fear_greed_variant.py; metrics: results/fear_greed_metrics.csv; raw data data_extra/fear_greed.json.
Compounded 2022-26: base +125.9%, +FNG features +79.0%, +exposure scaling +119.5%, both +72.3%. FNG does not help; likely repackages price/vol/momentum already in features. Not adopted.

## Retrain frequency / alpha ensemble (2026-12-26)
Residual+beta-neutral, walk-forward 2022-2026. Code: retrain_ensemble_variant.py; metrics: results/retrain_ensemble_metrics.csv.
- Yearly alpha10: compounded +125.9%, max DD -14.2%, Sharpe 1.30.
- Monthly alpha10: +132.5%, max DD -17.1%, Sharpe 1.32 (2022 much worse, 2024 much better; unstable).
- Yearly alpha ensemble (3/10/30/100): +127.7%, max DD -14.2%, Sharpe 1.31. Small robust gain, adoptable.
- Monthly+ensemble: +134.2%, max DD -17.1%.

## 4h rebalance variant (2026-12-26, user request)
Same strategy computed every 4h (Shanghai 00/04/08/12/16/20), 18 staggered cohorts, 72h hold. Features use same calendar windows; mom1 is 4h return and RSI is 14x4h bars. Code: four_hour_variant.py; panel: data_extra/four_hour_panel_24coins.parquet; metrics: results/four_hour_metrics.csv. Recent OI hourly downloaded to data_extra/oi_recent/.
Yearly: 2022 +1.2%, 2023 +23.9%, 2024 +42.9%, 2025 +16.6%, 2026 -3.7%. Compounded +101.1% vs daily +125.9%; max DD -17.1% vs -14.2%; Sharpe 1.10 vs 1.30. Fees similar (~3-4pp/yr). 4h not adopted.

## Holding horizon test (2026-12-26, user question)
Label/cohorts 1/2/3/5/7 days, daily decisions, residual+beta-neutral. Code: horizon_variant.py; metrics: results/horizon_metrics.csv.
Compounded 2022-26: 1d +93.6% (DD -18.7%, Sharpe 0.94, fees 42.9pp), 2d +100.1%, 3d +125.9% (DD -14.2%, Sharpe 1.30), 5d +156.8% (DD -14.5%, Sharpe 1.49, fees 10.7pp, 2026 -1.4%), 7d +117.6%. Smooth hump suggests 5d may be better, but picking it after seeing results is tuning; prefer paper-tracking 3d and 5d side by side or averaging.

## Daily full reset variant (2026-12-26, user proposal)
Every day reset whole portfolio to today's top/bottom list; overlapping coins naturally kept (only differences traded). Label3d top5: gross +189.7%, net +99.6%, fees 37.2pp, turnover 0.68/day. Label5d top4: gross +252.9%, net +144.1%, max DD -20.3%, fees 36.9pp. Skipping trades below 5% of capital improves net (label5d top4 +174.1%, DD -17.8%) but turnover stays ~0.61/day. Daily reset only wins if execution fees are well below 0.03% (maker).

## User 13-coin universe (2026-12-26, user request)
TRX BNB ZEC HYPER BTC ETH SOL XRP UNI DOGE SUI PEPE(kPEPE) AAVE; variant with HYPE instead of HYPER. Code: user_universe_variant.py; panels data_extra/user13_panel_*.parquet.
HYPER version best: horizon5d top3 compounded +76.8%, max DD -19.0%, Sharpe 0.75. HYPE version best: horizon5d top3 +109.9%, max DD -16.1%, Sharpe 1.03. Both worse than 24-coin universe (3d +125.9%, 5d +156.8%). Fewer coins = less diversification; PEPE/HYPER add volatility.
Correction: first user13 run missed PEPE (name PEPE in kline/OI, kPEPE in funding). Fixed and reran: HYPE13 best horizon3d top4 +118.8% DD -17.1%; horizon5d top3 +116.6%.
User then added BCH, LINK, NEAR (16 coins with HYPE). Results: horizon5d top4 compounded +253.0%, max DD -15.0%, Sharpe 1.73, yearly 2022 +6.3 / 2023 +46.1 / 2024 +40.5 / 2025 +43.1 / 2026 +13.0. Horizon3d top4 +159.8%. Caution: universe hand-picked in 2026 including recent winners HYPE/ZEC/PEPE, survivorship/selection bias likely inflates backtest.

## Paper trading (started 2026-12-26, user request)
16-coin universe, $1000, 5d horizon top4/bottom4 staggered beta-neutral. Engine: paper/paper_engine.py; state: paper/state.json; dashboard data: paper/dashboard.json. First decision 2026-12-25, equity $999.70 after initial fee. Website artifact slug: 16bi-mo-ni-pan. Daily cron paper-trading-16coins-daily ~08:10 Asia/Shanghai updates engine, pushes dashboard to website, reports in chat. Paper only, no real orders.
