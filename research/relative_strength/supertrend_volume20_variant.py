#!/usr/bin/env python3
"""SuperTrend directional variant (user idea 2026-12-26):
universe = top20 by 30d dollar volume; regime = BTC daily SuperTrend(10,3);
regime long -> long strongest-trend 4; regime short -> short weakest-trend 4.
Daily rebalance, inverse-vol weights, gross=1, 0.03% friction + funding.
Also reports always-long-short version for comparison."""
import glob, json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'strategy'))
import rank_model as rm
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CACHE = os.path.join(ROOT, 'data_cache48')

def load(series):
    frames = [pd.read_parquet(f) for f in sorted(glob.glob(f'{CACHE}/{series}/*.parquet'))]
    return pd.concat(frames).drop_duplicates(['coin', 'datetime'])

def supertrend(d, period=10, mult=3.0):
    hl2 = (d.high + d.low) / 2
    tr = pd.concat([d.high - d.low, (d.high - d.close.shift()).abs(),
                    (d.low - d.close.shift()).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / period, adjust=False).mean()
    upper, lower = hl2 + mult * atr, hl2 - mult * atr
    fu, fl, trend = upper.copy(), lower.copy(), pd.Series(1, index=d.index)
    for i in range(1, len(d)):
        fu.iloc[i] = upper.iloc[i] if (upper.iloc[i] < fu.iloc[i-1] or d.close.iloc[i-1] > fu.iloc[i-1]) else fu.iloc[i-1]
        fl.iloc[i] = lower.iloc[i] if (lower.iloc[i] > fl.iloc[i-1] or d.close.iloc[i-1] < fl.iloc[i-1]) else fl.iloc[i-1]
        if d.close.iloc[i] > fu.iloc[i-1]: trend.iloc[i] = 1
        elif d.close.iloc[i] < fl.iloc[i-1]: trend.iloc[i] = -1
        else: trend.iloc[i] = trend.iloc[i-1]
    line = np.where(trend == 1, fl, fu)
    return trend, (d.close - line) / atr.replace(0, np.nan)

def main():
    kl = load('kline'); fund = load('funding')
    fund['funding_rate'] = fund.funding_rate.fillna(fund.binance_funding_rate)
    kl['bucket'] = (kl.datetime + pd.Timedelta(hours=8)).dt.normalize()
    daily = kl.groupby(['coin', 'bucket']).agg(
        open=('open', 'first'), high=('high', 'max'), low=('low', 'min'),
        close=('close', 'last'), dollar=('volume', lambda v: 0)).reset_index()
    kl['dollar'] = kl.close * kl.volume
    dol = kl.groupby(['coin', 'bucket']).dollar.sum().rename('dollar').reset_index()
    daily = daily.drop(columns='dollar').merge(dol, on=['coin', 'bucket'])
    fund['bucket'] = (fund.datetime + pd.Timedelta(hours=7)).dt.normalize()
    fd = fund.groupby(['coin', 'bucket']).funding_rate.sum().rename('funding_sum').reset_index()
    daily = daily.merge(fd, on=['coin', 'bucket'], how='left')
    daily['funding_sum'] = daily.funding_sum.fillna(0)
    parts = []
    for coin, g in daily.sort_values('bucket').groupby('coin'):
        g = g.copy()
        g['trend'], g['strength'] = supertrend(g)
        g['ret_next'] = np.log(g.close.shift(-1) / g.close)
        g['fund_next'] = g.funding_sum.shift(-1)
        g['vol30'] = g.dollar.rolling(30).mean()
        g['rv7'] = g.close.pct_change().rolling(7).std()
        parts.append(g)
    d = pd.concat(parts)
    d = d[(d.bucket >= '2022-01-01') & (d.bucket < '2026-12-26')]
    btc_trend = d[d.coin == 'BTC'].set_index('bucket').trend
    results = {}
    for mode in ('directional', 'long_short', 'tilt7030', 'tilt7030_weekly'):
        prev, rows = {}, []
        for date, day in d.groupby('bucket'):
            if mode == 'tilt7030_weekly' and prev and date.weekday() != 0:
                w = prev
                ret = dict(zip(day.coin, day.ret_next)); fundm = dict(zip(day.coin, day.fund_next))
                pnl = sum(wi * (np.exp(ret.get(c, 0) if pd.notna(ret.get(c)) else 0) - 1 -
                                (fundm.get(c, 0) if pd.notna(fundm.get(c)) else 0)) for c, wi in w.items())
                rows.append(dict(date=date, pnl=pnl, fee=0.0)); continue
            day = day.dropna(subset=['vol30', 'strength', 'rv7'])
            uni = day.nlargest(20, 'vol30')
            if len(uni) < 10: continue
            uni = uni.sort_values('strength')
            def weights(sel, sign):
                rel = (sel.rv7.median() / sel.rv7).clip(0.3, 2.0)
                return {c: sign * float(w) for c, w in zip(sel.coin, rel / rel.sum())}
            if mode.startswith('tilt'):
                regime = btc_trend.get(date, 1)
                lg, sg = (0.7, 0.3) if regime == 1 else (0.3, 0.7)
                w = {**weights(uni.tail(4), lg), **weights(uni.head(4), -sg)}
            elif mode == 'long_short':
                w = {**weights(uni.tail(4), 0.5), **weights(uni.head(4), -0.5)}
                w = {c: v * 2 for c, v in w.items()}  # gross 1 (0.5 each side -> scale)
                w = {c: v / 2 for c, v in w.items()}
            else:
                regime = btc_trend.get(date, 1)
                w = weights(uni.tail(4), 1) if regime == 1 else weights(uni.head(4), -1)
            ret = dict(zip(day.coin, day.ret_next)); fundm = dict(zip(day.coin, day.fund_next))
            turnover = sum(abs(w.get(c, 0) - prev.get(c, 0)) for c in set(w) | set(prev))
            pnl = sum(wi * (np.exp(ret.get(c, 0) if pd.notna(ret.get(c)) else 0) - 1 -
                            (fundm.get(c, 0) if pd.notna(fundm.get(c)) else 0))
                      for c, wi in w.items())
            rows.append(dict(date=date, pnl=pnl - turnover * rm.FRICTION, fee=turnover * rm.FRICTION))
            prev = w
        sim = pd.DataFrame(rows); eq = (1 + sim.pnl).cumprod()
        yearly = {int(y): round(((1 + g.pnl).prod() - 1) * 100, 1)
                  for y, g in sim.groupby(sim.date.dt.year)}
        out = dict(total=round((eq.iloc[-1] - 1) * 100, 1),
                   sharpe=round(sim.pnl.mean() / sim.pnl.std() * np.sqrt(365), 2),
                   maxdd=round(((eq / eq.cummax()) - 1).min() * 100, 1),
                   fees=round(sim.fee.sum() * 100, 1), yearly=yearly)
        curve = (1000 * eq).groupby(sim.date.dt.to_period('W').apply(lambda p: p.start_time)).last()
        out['curve'] = [dict(date=str(k.date()), equity=round(float(v), 1)) for k, v in curve.items()]
        results[mode] = out
        print(mode, json.dumps({k: v for k, v in out.items() if k != 'curve'}, ensure_ascii=False))
    json.dump(results, open(os.path.join(ROOT, 'supertrend_results.json'), 'w'), ensure_ascii=False, indent=1)

if __name__ == '__main__':
    main()
