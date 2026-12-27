#!/usr/bin/env python3
"""Variant test: SuperTrend mcap-top10 long-top3/short-bottom3,
position sizing by score extremity instead of pure inverse-vol.

Selection unchanged (long top3 / short bottom3 by strength, gross 0.5/0.5,
daily rebalance, 0.03% friction + funding, same engine as
strategy/supertrend_paper.py).

Extremity measure (linear, floor 0.5 so nobody gets zero):
  long side:  e = score - min(long scores) + 0.5   (most positive = biggest)
  short side: e = max(short scores) - score + 0.5  (most negative = biggest)
This works even when all long scores are negative (relative ordering kept).

Modes:
  base       current: weight ~ clip(median(rv7)/rv7, 0.3, 2.0)
  score      A pure score: weight ~ e
  score_vol  B mixed:      weight ~ e * clip(median(rv7)/rv7, 0.3, 2.0)
"""
import json, os, sys, types
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, 'strategy'))
rm = types.ModuleType('rank_model'); rm.FRICTION = 0.0003
sys.modules['rank_model'] = rm
import supertrend_paper as sp


def side_weights(sel, gross, mode, is_long):
    if mode == 'base':
        return sp.weights(sel, gross)
    s = sel.strength.astype(float)
    e = (s - s.min() + 0.5) if is_long else (s.max() - s + 0.5)
    if mode == 'score_vol':
        rel = (sel.rv7.median() / sel.rv7).clip(0.3, 2.0)
        e = e * rel
    return {c: gross * float(w) for c, w in zip(sel.coin, e / e.sum())}


def run(d, mode):
    dates = sorted(x for x in d.bucket.unique()
                   if pd.Timestamp('2022-01-01') <= x)
    equity, prev, rows = 1000.0, {}, []
    turnovers, fees = [], []
    max_pos = []
    for date in dates:
        day = d[d.bucket == date].dropna(subset=['strength', 'rv7']).sort_values('strength')
        if len(day) < 8 or day.ret_next.isna().all():
            continue
        w = {**side_weights(day.tail(3), 0.5, mode, True),
             **side_weights(day.head(3), -0.5, mode, False)}
        ret = dict(zip(day.coin, day.ret_next)); fm = dict(zip(day.coin, day.fund_next))
        pnl = sum(wi * (np.exp(ret.get(c, 0) if pd.notna(ret.get(c)) else 0) - 1 -
                        (fm.get(c, 0) if pd.notna(fm.get(c)) else 0))
                  for c, wi in w.items())
        turnover = sum(abs(w.get(c, 0) - prev.get(c, 0)) for c in set(w) | set(prev))
        fee = turnover * rm.FRICTION
        equity *= (1 + pnl) * (1 - fee)
        rows.append(dict(date=date, equity=equity))
        turnovers.append(turnover); fees.append(fee)
        max_pos.append(max(abs(v) for v in w.values()))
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
                avg_daily_turnover_pct=round(float(np.mean(turnovers)) * 100, 1),
                cum_fee_drag_pct=round(float((1 - np.prod([1 - f for f in fees])) * 100), 1),
                avg_max_position_pct=round(float(np.mean(max_pos)) * 100, 1),
                days=len(r), end=str(r.index[-1].date()))


if __name__ == '__main__':
    d = sp.build_daily()
    out = {m: run(d, m) for m in ('base', 'score', 'score_vol')}
    print(json.dumps(out, ensure_ascii=False, indent=1))
    json.dump(out, open(os.path.join(ROOT, 'research/relative_strength/results/'
              'supertrend_score_weight_variant.json'), 'w'), ensure_ascii=False, indent=1)
