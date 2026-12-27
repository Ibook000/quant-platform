# Volatility model v1

Started 2026-12-25 at the user's request: build the volatility model first,
before any relative-strength / direction model.

## Task definition (fixed before running)

- Universe: AlphaPilot top20pct perpetuals membership (point-in-time,
  effective date as constructed in
  `../supertrend_cross_section_robustness/prepare_data.py`).
- Decision time: daily 00:00 Asia/Shanghai (16:00 UTC previous day).
  Features use only completed hourly bars before the decision time.
- Primary target: realized volatility over the next 72 hours, expressed as
  daily volatility: `sqrt(sum of squared hourly log returns / 3)`.
  Secondary target: next 24 hours, same definition with `/ 1`.
- Purpose: position sizing / risk scaling and volatility-normalised labels
  for a later cross-sectional model. This model makes no direction call.

## Features (all trailing, no future data)

- log realized vol over 1d / 3d / 7d / 30d (HAR components)
- downside and upside semivariance shares (3d), downside vol (3d)
- max absolute hourly return (1d / 3d), mean absolute hourly return (3d)
- Parkinson range volatility (1d / 3d), ATR% (3d)
- signed and absolute returns (1d / 3d)
- dollar volume: log 1d dollar volume relative to trailing 30d mean
- funding: mean and mean absolute Hyperliquid funding (1d / 3d)
- market context: BTC realized vol (1d / 3d), cross-sectional median
  realized vol (1d / 3d), coin vol relative to that median
- drawdown from trailing 30d high, log data age in days (capped)

## Models (fixed hyperparameters, no test-set tuning)

1. Persistence: past 3d realized vol (for 72h target) / past 1d (24h).
2. EWMA: exponentially weighted hourly squared returns, 72h half-life,
   sampled at the decision time.
3. HAR-Ridge: ridge regression on log RV 1d/7d/30d, target log future RV.
4. Ridge: all features, standardised, alpha = 10.
5. LightGBM: all features, target log future RV, 500 trees, lr 0.03,
   31 leaves, min_child 100, subsample 0.8, colsample 0.8, lambda 5.

## Validation

- Expanding-window walk-forward by calendar year: train on data whose
  label window ends before the test year (3-day purge at the boundary),
  test on 2025, then refit and test on 2026. 2026 was already used as the
  out-of-sample year for the earlier cross-sectional strategy, so it is a
  clean walk-forward test for this model but not an untouched dataset in
  the broader research programme; this is stated in the report.
- Metrics: QLIKE (primary, standard for vol forecasts), MAE and RMSE on
  daily-vol scale, log-scale correlation, mean daily cross-sectional
  Rank IC, and calibration (mean predicted / mean realised).
- A model only counts as useful if it beats persistence on QLIKE in both
  test years. Otherwise the honest answer is to use persistence/EWMA.

## Outputs

- `results/metrics.csv` — per model, horizon, test year
- `results/predictions_test.parquet` — walk-forward predictions
- `results/latest_forecast.csv` — next-72h vol forecast for the current
  universe as of the last completed day in the data
- `results/report.json` — run summary

## v1.1 robust-transform fix

The first run used raw heavy-tailed features (max abs return, mean abs
return, ATR%, vol relative to market). Inspecting the latest forecast
showed an extreme coin (INIT, past-3d daily vol 58%) where the linear
model extrapolated with huge cancelling terms and predicted only 6%
daily vol. Those features now enter in logs and standardised features
are clipped at +/-6 SD in the Ridge pipeline. INIT's forecast became
17.8% daily vol. The same walk-forward was re-run after the fix, so the
comparison is diagnostic rather than a pristine untouched test; the
transform is a standard robustness choice, not a tuned hyperparameter.
`results/metrics_v1_raw_features.csv` keeps the first run.

## Results (72h target, QLIKE, lower is better)

| model | 2025 | 2026 | pooled | Rank IC pooled |
|---|---|---|---|---|
| persistence | 0.324 | 0.376 | 0.351 | 0.832 |
| EWMA | 0.260 | 0.273 | 0.267 | 0.849 |
| HAR-Ridge | 0.252 | 0.257 | 0.254 | 0.857 |
| Ridge (all features) | 0.247 | 0.245 | 0.246 | 0.865 |
| LightGBM | 0.266 | 0.259 | 0.263 | 0.850 |

Ridge beats persistence decisively (block-bootstrap 95% CI for the
QLIKE difference excludes zero) and beats LightGBM; its edge over
HAR-Ridge is small and not conclusive at 72h (85% bootstrap probability).
Volatility is mostly log-linear; the tree model overfits regimes.
Decile calibration is close to the diagonal. In the realised-vol top
decile all models under-predict (mean pred/actual about 0.72-0.74 for
the regression models), so position sizing should keep a floor/cap and
not trust the point forecast in tails.

Latest forecast (decision 2026-12-25 00:00 Shanghai, 36 coins) is in
`results/latest_forecast.csv`, with `size_rel_median` = median predicted
vol / coin predicted vol, clipped to [0.3, 2.0], as an illustrative
relative position size.
