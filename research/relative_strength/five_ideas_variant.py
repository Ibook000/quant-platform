#!/usr/bin/env python3
"""Five ideas vs baseline: position cap 15%, 3d+5d mix, score smoothing,
recent-weighted training, high-vol throttle. Walk-forward 2022-2026."""
import json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'strategy'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import update_github as ug, rank_model as rm
from ensemble_wide_variant import simulate
from sklearn.linear_model import Ridge

FEATS = rm.CORE + ug.EXTRA

def cap_weights(scaled, cap=0.15):
    out = dict(scaled)
    for sign in (1, -1):
        side = {c: w for c, w in out.items() if np.sign(w) == sign}
        gross = sum(abs(w) for w in side.values())
        if not side or gross == 0: continue
        w = {c: abs(v) for c, v in side.items()}
        for _ in range(20):
            over = {c: v - cap for c, v in w.items() if v > cap}
            if not over: break
            excess = sum(over.values())
            for c in over: w[c] = cap
            under = [c for c in w if w[c] < cap]
            if not under: break
            room = sum(cap - w[c] for c in under)
            for c in under: w[c] += excess * (cap - w[c]) / room if room > 0 else 0
        scale = gross / sum(w.values()) if sum(w.values()) > 0 else 1
        # after renormalising some may exceed cap again; accept soft cap
        for c, v in w.items(): out[c] = sign * v * min(scale, 1.0)
    return out

def simulate_custom(test, ret_map, target_fn, horizon=5):
    dates = sorted(test.date.unique()); cohorts = [{} for _ in range(horizon)]
    prev = {}; rows = []
    by_date = {d: g for d, g in test.groupby('date')}
    for i, date in enumerate(dates):
        scaled = target_fn(by_date[date], date)
        if i == 0: cohorts = [dict(scaled) for _ in range(horizon)]
        else: cohorts[i % horizon] = scaled
        w = {}
        for cd in cohorts:
            for c, wi in cd.items(): w[c] = w.get(c, 0) + wi / horizon
        turnover = sum(abs(w.get(c, 0) - prev.get(c, 0)) for c in set(w) | set(prev))
        pnl = sum(wi * (np.exp(ret_map.get((date, c), (np.nan, 0.0))[0]
                               if pd.notna(ret_map.get((date, c), (np.nan, 0.0))[0]) else 0)
                        - 1 - ret_map.get((date, c), (np.nan, 0.0))[1]) for c, wi in w.items())
        rows.append(dict(date=date, pnl=pnl - turnover * rm.FRICTION, fee=turnover * rm.FRICTION))
        prev = w
    return pd.DataFrame(rows)

def report(name, sims):
    d = pd.concat(sims); eq = (1 + d.pnl).cumprod()
    yearly = {int(y): round(((1 + g.pnl).prod() - 1) * 100, 1)
              for y, g in d.groupby(d.date.dt.year)}
    print(json.dumps(dict(name=name, total=round((eq.iloc[-1] - 1) * 100, 1),
        sharpe=round(d.pnl.mean() / d.pnl.std() * np.sqrt(365), 2),
        maxdd=round(((eq / eq.cummax()) - 1).min() * 100, 1),
        fees=round(d.fee.sum() * 100, 1), yearly=yearly), ensure_ascii=False))

def main():
    panel, returns = ug.build_panel(); df = ug.prepare(panel)
    usable = df.dropna(subset=['rv7', 'mom7']).copy()
    ret_map = {(r.date, r.coin): (r.ret_day, r.funding_sum) for r in returns.itertuples()}
    # market vol regime: median rv3, trailing 365d 80th pct (shifted 1d)
    mktvol = usable.groupby('date').rv3.median()
    thresh = mktvol.rolling(365, min_periods=180).quantile(0.8).shift(1)
    hot = (mktvol > thresh).fillna(False)
    sims = {k: [] for k in ['baseline', 'cap15', 'mix35', 'smooth', 'recent_w', 'vol_throttle']}
    for year in (2022, 2023, 2024, 2025, 2026):
        ts = pd.Timestamp(f'{year}-01-01')
        train = usable[(usable.date <= ts - pd.Timedelta(days=5)) & usable.y5.notna() &
                       (usable.date >= '2020-09-01')]
        test = usable[usable.date.dt.year == year].copy()
        Xtr = train[[f'{c}_z' for c in FEATS]].values
        Xte = test[[f'{c}_z' for c in FEATS]].values
        mu, sd = Xtr.mean(0), Xtr.std(0); sd[sd == 0] = 1
        test['score_ridge'] = Ridge(alpha=10).fit((Xtr - mu) / sd, train.y5.values).predict((Xte - mu) / sd)
        sims['baseline'].append(simulate(test, ret_map))
        sims['cap15'].append(simulate_custom(test, ret_map,
            lambda day, date: cap_weights(ug.target_for(day)[0])))
        # mix: y3 model half + y5 half, separate cohort clocks approximated
        # by blending daily targets then 5d cohorts (close approximation)
        train3 = train[train.y3.notna()]
        Xtr3 = train3[[f'{c}_z' for c in FEATS]].values
        mu3, sd3 = Xtr3.mean(0), Xtr3.std(0); sd3[sd3 == 0] = 1
        test3 = test.copy()
        test3['score_ridge'] = Ridge(alpha=10).fit((Xtr3 - mu3) / sd3, train3.y3.values).predict((Xte - mu3) / sd3)
        t3 = {d: ug.target_for(g)[0] for d, g in test3.groupby('date')}
        def mix_target(day, date, t3=t3):
            a = ug.target_for(day)[0]; b = t3.get(date, {})
            return {c: 0.5 * a.get(c, 0) + 0.5 * b.get(c, 0) for c in set(a) | set(b)}
        sims['mix35'].append(simulate_custom(test, ret_map, mix_target))
        # smoothing: 3d rolling mean score per coin
        tsmooth = test.sort_values(['coin', 'date']).copy()
        tsmooth['score_ridge'] = tsmooth.groupby('coin').score_ridge.transform(
            lambda s: s.rolling(3, min_periods=1).mean())
        sims['smooth'].append(simulate(tsmooth, ret_map))
        # recent-weighted training (halflife 2y)
        age_days = (train.date.max() - train.date).dt.days.values
        sw = 0.5 ** (age_days / 730)
        trecent = test.copy()
        trecent['score_ridge'] = Ridge(alpha=10).fit((Xtr - mu) / sd, train.y5.values,
                                                     sample_weight=sw).predict((Xte - mu) / sd)
        sims['recent_w'].append(simulate(trecent, ret_map))
        # vol throttle: half gross on hot days
        sims['vol_throttle'].append(simulate_custom(test, ret_map,
            lambda day, date: {c: w * (0.5 if hot.get(date, False) else 1.0)
                               for c, w in ug.target_for(day)[0].items()}))
    for name, s in sims.items():
        report(name, s)

if __name__ == '__main__':
    main()
