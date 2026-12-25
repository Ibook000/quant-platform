#!/usr/bin/env python3
"""Two variants vs baseline (16-coin, Ridge alpha=10, 5d, top4/bottom4):
A) ensemble: Ridge alpha 1/10/100 averaged scores.
B) wide-train: train on ~48 coins, trade only the user's 16.
Walk-forward yearly 2022-2026, beta-neutral staggered cohorts, 0.03% friction + funding.
"""
import glob, json, os, sys, urllib.request
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'strategy'))
import update_github as ug, rank_model as rm
from sklearn.linear_model import Ridge

EXTRA_COINS = ['LTC','ADA','AVAX','DOT','ATOM','ETC','FIL','APT','ARB','OP','INJ','RUNE',
               'WLD','SHIB','FLOKI','GALA','CRV','MKR','DYDX','STX','SEI','TIA','ORDI',
               'PYTH','JUP','WIF','BONK','ENA','ONDO','FET','RENDER','TAO']
WIDE = ug.COINS + [c for c in EXTRA_COINS if c not in ug.COINS]
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def seed_wide_cache():
    cache = os.path.join(ROOT, 'data_cache48')
    if os.path.exists(os.path.join(cache, 'kline', '2026-12.parquet')):
        return cache
    home = os.path.expanduser('~')
    src = {'kline': [f'{home}/workspace/relative_strength_model/data_extra/long/kline',
                     f'{home}/workspace/supertrend_cross_section_robustness/data/kline_1h_crypto'],
           'oi': [f'{home}/workspace/relative_strength_model/data_extra/long/oi',
                  f'{home}/workspace/relative_strength_model/data_extra/oi_recent'],
           'funding': [f'{home}/workspace/relative_strength_model/data_extra/long/funding',
                       f'{home}/workspace/relative_strength_model/data_extra/live/funding']}
    for series, roots in src.items():
        os.makedirs(f'{cache}/{series}', exist_ok=True)
        frames = {}
        for root in roots:
            for f in glob.glob(root + '/*.parquet'):
                m = os.path.basename(f)[:7]
                d = pd.read_parquet(f)
                d = d[d.coin.replace({'kPEPE': 'PEPE'}).isin(WIDE)].copy()
                d['coin'] = d.coin.replace({'kPEPE': 'PEPE'})
                frames.setdefault(m, []).append(d)
        for m, fs in frames.items():
            pd.concat(fs).drop_duplicates(['coin', 'datetime']).to_parquet(
                f'{cache}/{series}/{m}.parquet', index=False)
        print('seeded', series, len(frames))
    # funding snapshot gap fill
    d = pd.read_parquet(f'{home}/workspace/supertrend_cross_section_robustness/data/funding_1h.parquet')
    d = d[d.coin.replace({'kPEPE': 'PEPE'}).isin(WIDE)].copy()
    d['coin'] = d.coin.replace({'kPEPE': 'PEPE'}); d['binance_funding_rate'] = np.nan
    for m, g in d.groupby(d.datetime.dt.strftime('%Y-%m')):
        p = f'{cache}/funding/{m}.parquet'
        if os.path.exists(p):
            g = pd.concat([pd.read_parquet(p), g]).drop_duplicates(['coin', 'datetime'])
        g.to_parquet(p, index=False)
    # recent months straight from AlphaPilot (fill any gaps, refresh current)
    today = pd.Timestamp.now(tz='Asia/Shanghai').tz_localize(None)
    for series, cols in ug.COLS.items():
        for m in [str(p) for p in pd.period_range('2025-01', today, freq='M')]:
            path = f'{cache}/{series}/{m}.parquet'
            if os.path.exists(path) and m < str(today.to_period('M') - 1):
                continue
            url = f'https://data.alphapilot.tech/{series}/1h/crypto/{m}.parquet'
            try:
                urllib.request.urlretrieve(url, path + '.full')
            except Exception as e:
                print('skip', series, m, e); continue
            d = pd.read_parquet(path + '.full', columns=cols)
            d = d[d.coin.replace({'kPEPE': 'PEPE'}).isin(WIDE)].copy()
            d['coin'] = d.coin.replace({'kPEPE': 'PEPE'})
            d.to_parquet(path, index=False); os.remove(path + '.full')
    return cache

def simulate(test, ret_map):
    dates = sorted(test.date.unique()); cohorts = [{} for _ in range(5)]; prev = {}; rows = []
    by_date = {d: g for d, g in test.groupby('date')}
    for i, date in enumerate(dates):
        day = by_date[date]
        scaled, L, S = ug.target_for(day)
        if i == 0: cohorts = [dict(scaled) for _ in range(5)]
        else: cohorts[i % 5] = scaled
        w = {}
        for cd in cohorts:
            for c, wi in cd.items(): w[c] = w.get(c, 0) + wi / 5
        turnover = sum(abs(w.get(c, 0) - prev.get(c, 0)) for c in set(w) | set(prev))
        pnl = 0.0
        for c, wi in w.items():
            ret, fund = ret_map.get((date, c), (np.nan, 0.0))
            pnl += wi * (np.exp(ret if pd.notna(ret) else 0) - 1 - fund)
        rows.append(dict(date=date, pnl=pnl - turnover * rm.FRICTION, fee=turnover * rm.FRICTION))
        prev = w
    return pd.DataFrame(rows)

def run_variant(name, usable, ret_map, score_fn, trade_coins):
    feats = rm.CORE + ug.EXTRA
    yearly, all_rows, hits, ics = {}, [], [], []
    for year in (2022, 2023, 2024, 2025, 2026):
        ts = pd.Timestamp(f'{year}-01-01')
        train = usable[(usable.date <= ts - pd.Timedelta(days=5)) & usable.y5.notna() &
                       (usable.date >= '2020-09-01')]
        test = usable[(usable.date.dt.year == year) & usable.coin.isin(trade_coins)].copy()
        Xtr = train[[f'{c}_z' for c in feats]].values
        Xte = test[[f'{c}_z' for c in feats]].values
        mu, sd = Xtr.mean(0), Xtr.std(0); sd[sd == 0] = 1
        test['score_ridge'] = score_fn((Xtr - mu) / sd, train.y5.values, (Xte - mu) / sd)
        t = test[test.y5.notna()].copy()
        t['med'] = t.groupby('date').score_ridge.transform('median')
        t['resid'] = t.ret_next5d - t.beta90 * t.mkt_next5d
        hits.append(((t.score_ridge > t.med) == (t.resid > 0)))
        ics.append(t.groupby('date').apply(
            lambda d: d.score_ridge.corr(d.y5, method='spearman'), include_groups=False))
        sim = simulate(test, ret_map)
        yearly[year] = round(((1 + sim.pnl).prod() - 1) * 100, 1)
        all_rows.append(sim)
    d = pd.concat(all_rows); eq = (1 + d.pnl).cumprod()
    out = dict(name=name, total=round((eq.iloc[-1] - 1) * 100, 1),
               sharpe=round(d.pnl.mean() / d.pnl.std() * np.sqrt(365), 2),
               maxdd=round(((eq / eq.cummax()) - 1).min() * 100, 1),
               fees=round(d.fee.sum() * 100, 1), yearly=yearly,
               hit=round(pd.concat(hits).mean() * 100, 2),
               ic=round(pd.concat(ics).mean(), 3))
    curve = (1000 * eq).groupby(d.date.dt.to_period('W').apply(lambda p: p.start_time)).last()
    out['curve'] = [dict(date=str(k.date()), equity=round(float(v), 1)) for k, v in curve.items()]
    print(json.dumps({k: v for k, v in out.items() if k != 'curve'}, ensure_ascii=False))
    return out

def main():
    # 16-coin panel (baseline + ensemble)
    panel, returns = ug.build_panel(); df = ug.prepare(panel)
    usable = df.dropna(subset=['rv7', 'mom7']).copy()
    ret_map = {(r.date, r.coin): (r.ret_day, r.funding_sum) for r in returns.itertuples()}
    results = []
    results.append(run_variant('baseline', usable, ret_map,
        lambda Xtr, y, Xte: Ridge(alpha=10).fit(Xtr, y).predict(Xte), ug.COINS))
    def ensemble(Xtr, y, Xte):
        preds = []
        for a in (1, 10, 100):
            p = Ridge(alpha=a).fit(Xtr, y).predict(Xte)
            preds.append((p - p.mean()) / (p.std() or 1))
        return np.mean(preds, axis=0)
    results.append(run_variant('ensemble', usable, ret_map, ensemble, ug.COINS))
    # wide-train panel
    ug.CACHE = seed_wide_cache(); ug.COINS = WIDE
    panel2, returns2 = ug.build_panel(); df2 = ug.prepare(panel2)
    usable2 = df2.dropna(subset=['rv7', 'mom7']).copy()
    ret_map2 = {(r.date, r.coin): (r.ret_day, r.funding_sum) for r in returns2.itertuples()}
    trade = [c for c in WIDE if c in results and False] or \
            ['TRX','BNB','ZEC','BTC','ETH','SOL','XRP','UNI','DOGE','SUI','PEPE','AAVE','HYPE','BCH','LINK','NEAR']
    results.append(run_variant('wide_train', usable2, ret_map2,
        lambda Xtr, y, Xte: Ridge(alpha=10).fit(Xtr, y).predict(Xte), trade))
    json.dump(results, open(os.path.join(ROOT, 'variant_results.json'), 'w'), ensure_ascii=False, indent=1)
    print('saved variant_results.json')

if __name__ == '__main__':
    main()
