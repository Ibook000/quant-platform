#!/usr/bin/env python3
"""Paper trading: SuperTrend mcap-top10, long top3 / short bottom3.
Daily rebalance, inverse-vol weights, gross=1, 0.03% friction + funding.
State: paper_state_supertrend.json; writes into data.json papers dict.
No real orders."""
import glob, json, os, sys, urllib.request
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import rank_model as rm
from position_pnl import enrich_paper
COINS = ['BTC','ETH','BNB','SOL','XRP','DOGE','ADA','TRX','LINK','DOT']
CACHE = os.path.join(ROOT, 'data_cache_st')
STATE = os.path.join(ROOT, 'paper_state_supertrend.json')
COLS = {'kline': ['datetime','coin','high','low','close'],
        'funding': ['datetime','coin','funding_rate','binance_funding_rate']}

def fetch():
    today = pd.Timestamp.now(tz='Asia/Shanghai').tz_localize(None)
    months = [str(p) for p in pd.period_range('2021-06', today, freq='M')]
    for series, cols in COLS.items():
        dest = os.path.join(CACHE, series); os.makedirs(dest, exist_ok=True)
        for m in months:
            path = os.path.join(dest, m + '.parquet')
            if os.path.exists(path) and m < str(today.to_period('M') - 1):
                continue
            url = f'https://data.alphapilot.tech/{series}/1h/crypto/{m}.parquet'
            try:
                urllib.request.urlretrieve(url, path + '.full')
            except Exception as e:
                print('skip', series, m, e); continue
            d = pd.read_parquet(path + '.full', columns=cols)
            d = d[d.coin.isin(COINS)]
            d.to_parquet(path, index=False); os.remove(path + '.full')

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

def build_daily():
    kl, fund = load('kline'), load('funding')
    fund['funding_rate'] = fund.funding_rate.fillna(fund.binance_funding_rate)
    kl['bucket'] = (kl.datetime + pd.Timedelta(hours=8)).dt.normalize()
    daily = kl.groupby(['coin', 'bucket']).agg(
        high=('high', 'max'), low=('low', 'min'), close=('close', 'last'),
        n_bars=('datetime', 'nunique')).reset_index()
    # Use completed daily bars only (same as the backtest): the Shanghai day
    # `bucket` closes at 00:00 Shanghai the next day, and a full day has 24
    # hourly bars. Drop the current unfinished day and any day with gaps.
    today_sh = pd.Timestamp.now(tz='Asia/Shanghai').tz_localize(None).normalize()
    daily = daily[(daily.bucket < today_sh) & (daily.n_bars >= 24)]
    daily = daily.drop(columns='n_bars')
    fund['bucket'] = (fund.datetime + pd.Timedelta(hours=7)).dt.normalize()
    fd = fund.groupby(['coin', 'bucket']).funding_rate.sum().rename('funding_sum').reset_index()
    daily = daily.merge(fd, on=['coin', 'bucket'], how='left')
    daily['funding_sum'] = daily.funding_sum.fillna(0)
    parts = []
    for coin, g in daily.sort_values('bucket').groupby('coin'):
        g = g.copy(); g['trend'], g['strength'] = supertrend(g)
        g['ret_next'] = np.log(g.close.shift(-1) / g.close)
        g['fund_next'] = g.funding_sum.shift(-1)
        g['rv7'] = g.close.pct_change().rolling(7).std()
        parts.append(g)
    return pd.concat(parts)

def weights(sel, sign):
    rel = (sel.rv7.median() / sel.rv7).clip(0.3, 2.0)
    return {c: sign * float(w) for c, w in zip(sel.coin, rel / rel.sum())}

def main():
    fetch(); d = build_daily()
    today = pd.Timestamp.now(tz='Asia/Shanghai').tz_localize(None).normalize()
    dates = sorted(x for x in d.bucket.unique() if x < today)
    if os.path.exists(STATE):
        state = json.load(open(STATE))
        todo = [x for x in dates if x > pd.Timestamp(state['last_decision'])]
    else:
        state = dict(start_equity=1000.0, equity=1000.0, prev_weights={},
                     last_decision=None, history=[], trades=[], positions=[],
                     ranking=[], start_date=None, long_gross=0.5, short_gross=0.5)
        todo = [dates[-1]]
    for date in todo:
        day = d[d.bucket == date].dropna(subset=['strength', 'rv7']).sort_values('strength')
        if len(day) < 8: continue
        w = {**weights(day.tail(3), 0.5), **weights(day.head(3), -0.5)}
        prev = state['prev_weights']
        if state['last_decision'] is not None:
            prev_day = d[d.bucket == pd.Timestamp(state['last_decision'])]
            ret = dict(zip(prev_day.coin, prev_day.ret_next))
            fm = dict(zip(prev_day.coin, prev_day.fund_next))
            pnl = sum(wi * (np.exp(ret.get(c, 0) if pd.notna(ret.get(c)) else 0) - 1 -
                            (fm.get(c, 0) if pd.notna(fm.get(c)) else 0)) for c, wi in prev.items())
            state['equity'] *= (1 + pnl)
            state['history'].append(dict(date=state['last_decision'],
                                         pnl_pct=round(pnl * 100, 4),
                                         equity=round(state['equity'], 2)))
        turnover = sum(abs(w.get(c, 0) - prev.get(c, 0)) for c in set(w) | set(prev))
        state['equity'] *= (1 - turnover * rm.FRICTION)
        trades = [dict(date=str(date.date()), coin=c, from_pct=round(prev.get(c, 0) * 100, 2),
                       to_pct=round(w.get(c, 0) * 100, 2),
                       amount=round((w.get(c, 0) - prev.get(c, 0)) * state['equity'], 2))
                  for c in sorted(set(w) | set(prev)) if abs(w.get(c, 0) - prev.get(c, 0)) > 0.0005]
        state['trades'] = (state['trades'] + trades)[-200:]
        price = dict(zip(day.coin, day.close)); score = dict(zip(day.coin, day.strength))
        state['positions'] = [dict(coin=c, weight_pct=round(wi * 100, 2),
                                   amount=round(wi * state['equity'], 2),
                                   side='long' if wi > 0 else 'short',
                                   price=float(price.get(c, np.nan)),
                                   score=round(float(score.get(c, 0)), 4))
                              for c, wi in sorted(w.items(), key=lambda x: -x[1])]
        state['ranking'] = [dict(coin=r.coin, score=round(float(r.strength), 4),
                                 beta90=0, price=float(r.close))
                            for r in day.sort_values('strength', ascending=False).itertuples()]
        state['prev_weights'] = w; state['last_decision'] = str(date.date())
        if state['start_date'] is None:
            state['start_date'] = str(date.date())
            state['history'] = [dict(date=state['start_date'], pnl_pct=0.0,
                                     equity=round(state['equity'], 2))]
        print(date.date(), round(state['equity'], 2), list(w))
    json.dump(state, open(STATE, 'w'), ensure_ascii=False, indent=1)
    dash = dict(updated_at=pd.Timestamp.now(tz='Asia/Shanghai').strftime('%Y-%m-%d %H:%M'),
                start_date=state['start_date'], last_decision=state['last_decision'],
                start_equity=state['start_equity'], equity=round(state['equity'], 2),
                total_return_pct=round((state['equity'] / state['start_equity'] - 1) * 100, 2),
                long_gross=0.5, short_gross=0.5, history=state['history'],
                positions=state['positions'], ranking=state['ranking'],
                trades=state['trades'][-50:], coins=COINS)
    enrich_paper(dash)  # per-position floating PnL vs latest Binance price
    data_path = os.path.join(ROOT, 'data.json')
    data = json.load(open(data_path))
    data.setdefault('papers', {})['supertrend_mcap10_top3'] = dash
    btc = d[d.coin == 'BTC'].sort_values('bucket').tail(400)
    data['btc_daily'] = [dict(date=str(r.bucket.date()), price=float(r.close))
                         for r in btc.itertuples()]
    json.dump(data, open(data_path, 'w'), ensure_ascii=False)
    print('done', dash['equity'], dash['total_return_pct'])

if __name__ == '__main__':
    main()
