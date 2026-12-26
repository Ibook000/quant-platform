#!/usr/bin/env python3
"""Variant test: SuperTrend mcap-top10 long-top3/short-bottom3,
but longs only when strength score > 0 (missing slots stay in cash,
long gross scales with count/3, no single-name upsizing).
Optional symmetric version: shorts only when score < 0.
Same engine/costs as strategy/supertrend_paper.py: daily rebalance,
inverse-vol weights, gross 0.5/0.5, 0.03% friction + funding."""
import json, os, sys
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, 'strategy'))
import types
rm = types.ModuleType('rank_model'); rm.FRICTION = 0.0003
sys.modules['rank_model'] = rm
import supertrend_paper as sp

def run(d, mode):
    dates = sorted(x for x in d.bucket.unique()
                   if pd.Timestamp('2022-01-01') <= x)
    equity, prev, rows = 1000.0, {}, []
    long_gross_hist, cash_hist = [], []
    for date in dates:
        day = d[d.bucket == date].dropna(subset=['strength', 'rv7']).sort_values('strength')
        if len(day) < 8 or day.ret_next.isna().all():
            continue
        longs = day.tail(3)
        shorts = day.head(3)
        if mode in ('pos_long', 'symmetric'):
            longs = longs[longs.strength > 0]
        if mode == 'symmetric':
            shorts = shorts[shorts.strength < 0]
        w = {}
        if len(longs):
            w.update(sp.weights(longs, 0.5 * len(longs) / 3))
        if len(shorts):
            w.update(sp.weights(shorts, -0.5 * len(shorts) / 3))
        ret = dict(zip(day.coin, day.ret_next)); fm = dict(zip(day.coin, day.fund_next))
        pnl = sum(wi * (np.exp(ret.get(c, 0) if pd.notna(ret.get(c)) else 0) - 1 -
                        (fm.get(c, 0) if pd.notna(fm.get(c)) else 0))
                  for c, wi in w.items())
        turnover = sum(abs(w.get(c, 0) - prev.get(c, 0)) for c in set(w) | set(prev))
        fee = turnover * rm.FRICTION
        equity *= (1 + pnl) * (1 - fee)
        rows.append(dict(date=date, equity=equity, pnl=pnl - fee))
        long_gross_hist.append(sum(v for v in w.values() if v > 0))
        cash_hist.append(1 - sum(abs(v) for v in w.values()))
        prev = w
    r = pd.DataFrame(rows).set_index('date')
    daily = r.equity.pct_change().dropna()
    yearly = {}
    for y, g in r.groupby(r.index.year):
        base = r[r.index < pd.Timestamp(f'{y}-01-01')].equity
        start = base.iloc[-1] if len(base) else 1000.0
        yearly[str(y)] = round((g.equity.iloc[-1] / start - 1) * 100, 1)
    dd = (r.equity / r.equity.cummax() - 1).min() * 100
    return dict(total=round((r.equity.iloc[-1] / 1000 - 1) * 100, 1),
                sharpe=round(float(daily.mean() / daily.std() * np.sqrt(365)), 2),
                maxdd=round(float(dd), 1), yearly=yearly,
                avg_long_gross=round(float(np.mean(long_gross_hist)) * 100, 1),
                avg_cash=round(float(np.mean(cash_hist)) * 100, 1),
                days=len(r), end=str(r.index[-1].date()))

if __name__ == '__main__':
    d = sp.build_daily()
    out = {m: run(d, m) for m in ('base', 'pos_long', 'symmetric')}
    print(json.dumps(out, ensure_ascii=False, indent=1))
    json.dump(out, open(os.path.join(ROOT, 'research/relative_strength/results/'
              'supertrend_positive_long_variant.json'), 'w'), ensure_ascii=False, indent=1)
