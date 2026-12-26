#!/usr/bin/env python3
"""Self-contained daily update for GitHub Actions.

Downloads AlphaPilot monthly kline/oi/funding parquet (public data),
caches only the 16 strategy coins, rebuilds the panel, advances the
paper portfolio, and rewrites data.json. No real orders, no secrets.
Run from repo root: python strategy/update_github.py
"""
import glob, json, os, sys, urllib.request
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import rank_model as rm, vol_model as vm
from position_pnl import enrich_paper, fetch_prices
EXTRA = ['oi_chg1','oi_chg3','oi_chg7','log_top_pos','top_pos_chg3','log_acct_ratio',
         'taker_imb1','taker_imb3','taker_imb7','log_oi_dollar']
from sklearn.linear_model import Ridge

COINS = ['TRX','BNB','ZEC','BTC','ETH','SOL','XRP','UNI','DOGE','SUI',
         'PEPE','AAVE','HYPE','BCH','LINK','NEAR']
CACHE = os.path.join(ROOT, 'data_cache')
STATE = os.path.join(ROOT, 'paper_state.json')
HORIZON, TOPK = 5, 4
COLS = {
 'kline': ['datetime','coin','open','high','low','close','volume','taker_buy_volume'],
 'oi': ['datetime','coin','open_interest','top_position_ratio','account_ratio'],
 'funding': ['datetime','coin','funding_rate','binance_funding_rate'],
}

def fetch_months():
    today = pd.Timestamp.now(tz='Asia/Shanghai').tz_localize(None)
    months = [str(p) for p in pd.period_range('2020-01', today, freq='M')]
    for series, cols in COLS.items():
        dest = os.path.join(CACHE, series); os.makedirs(dest, exist_ok=True)
        for m in months:
            path = os.path.join(dest, m + '.parquet')
            recent = m >= str(today.to_period('M') - 1)
            if os.path.exists(path) and not recent:
                continue
            url = f'https://data.alphapilot.tech/{series}/1h/crypto/{m}.parquet'
            tmp = path + '.full'
            try:
                urllib.request.urlretrieve(url, tmp)
            except Exception as e:
                print('skip', series, m, e); continue
            d = pd.read_parquet(tmp, columns=[c for c in cols])
            d = d[d.coin.replace({'kPEPE': 'PEPE'}).isin(COINS)].copy()
            d['coin'] = d.coin.replace({'kPEPE': 'PEPE'})
            d.to_parquet(path, index=False); os.remove(tmp)
            print('fetched', series, m, len(d))

def load(series):
    frames = [pd.read_parquet(f) for f in sorted(glob.glob(f'{CACHE}/{series}/*.parquet'))]
    return pd.concat(frames).drop_duplicates(['coin', 'datetime']) if frames else pd.DataFrame()

def daily_from_bars(bars, funding):
    bars = bars.sort_values(['coin', 'datetime']).copy()
    g = bars.groupby('coin', sort=False)
    prev_close = g['close'].shift(1); prev_dt = g['datetime'].shift(1)
    bars['logret'] = np.where((bars.datetime - prev_dt) == pd.Timedelta(hours=1),
                              np.log(bars.close / prev_close), np.nan)
    bars['sq'] = bars.logret**2
    bars['down_sq'] = np.where(bars.logret < 0, bars.sq, 0.0)
    bars['up_sq'] = np.where(bars.logret > 0, bars.sq, 0.0)
    bars['absret'] = bars.logret.abs()
    bars['park_var'] = (np.log(bars.high / bars.low)**2) / (4 * np.log(2))
    tr = pd.concat([bars.high - bars.low, (bars.high - prev_close).abs(),
                    (bars.low - prev_close).abs()], axis=1).max(axis=1)
    bars['atr_pct'] = tr / bars.close; bars['dollar'] = bars.close * bars.volume
    alpha = 1 - np.exp(-np.log(2) / 72)
    bars['ewma_var_h'] = bars.groupby('coin', sort=False)['sq'].ewm(
        alpha=alpha, adjust=False, min_periods=72).mean().reset_index(level=0, drop=True)
    bars['ewma_vol'] = np.sqrt(bars.ewma_var_h * 24)
    bars['bucket'] = (bars.datetime + pd.Timedelta(hours=8)).dt.normalize()
    daily = bars.groupby(['coin', 'bucket']).agg(
        n_bars=('close', 'size'), n_ret=('logret', 'count'),
        daily_var=('sq', 'sum'), down_var=('down_sq', 'sum'), up_var=('up_sq', 'sum'),
        park_var=('park_var', 'sum'), maxabs=('absret', 'max'), meanabs=('absret', 'mean'),
        atr_pct=('atr_pct', 'mean'), dollar=('dollar', 'sum'), day_ret=('logret', 'sum'),
        close=('close', 'last'), high=('high', 'max'), ewma_vol=('ewma_vol', 'last')).reset_index()
    incomplete = (daily.n_bars < 18) | (daily.n_ret < 18)
    for c in ['daily_var', 'down_var', 'up_var', 'park_var', 'day_ret']:
        daily.loc[incomplete, c] = np.nan
    funding = funding.copy()
    funding['bucket'] = (funding.datetime + pd.Timedelta(hours=7)).dt.normalize()
    funding['funding_abs'] = funding.funding_rate.abs()
    fd = funding.groupby(['coin', 'bucket']).agg(
        funding_mean=('funding_rate', 'mean'), funding_abs=('funding_abs', 'mean'),
        funding_sum=('funding_rate', 'sum')).reset_index()
    return daily.merge(fd, on=['coin', 'bucket'], how='left')

def build_panel():
    kl = load('kline'); fund = load('funding'); oi = load('oi')
    fund['funding_rate'] = fund.funding_rate.fillna(fund.binance_funding_rate)
    daily = daily_from_bars(kl, fund[['datetime', 'coin', 'funding_rate']])
    end = pd.Timestamp.now(tz='Asia/Shanghai').tz_localize(None).normalize() + pd.Timedelta(days=1)
    dates = pd.date_range('2020-01-01', end, freq='D')
    idx = pd.MultiIndex.from_product([COINS, dates], names=['coin', 'bucket'])
    daily = daily.set_index(['coin', 'bucket']).reindex(idx).reset_index().sort_values(
        ['coin', 'bucket']).reset_index(drop=True)
    daily = vm.add_features(daily); daily = rm.add_rank_features(daily)
    mdates = pd.date_range('2020-09-01', end, freq='D')
    members = pd.MultiIndex.from_product([mdates, COINS], names=['date', 'coin']).to_frame(index=False)
    panel = vm.build_decision_panel(daily, members)
    panel['vol_pred'] = panel.rv3
    oi['bucket'] = (oi.datetime + pd.Timedelta(hours=7)).dt.normalize()
    oi_d = oi.groupby(['coin', 'bucket']).agg(
        oi=('open_interest', 'last'), top_pos=('top_position_ratio', 'last'),
        acct=('account_ratio', 'last')).reset_index()
    kl2 = kl.copy(); kl2['bucket'] = (kl2.datetime + pd.Timedelta(hours=8)).dt.normalize()
    kl_d = kl2.groupby(['coin', 'bucket']).agg(
        vol=('volume', 'sum'), taker=('taker_buy_volume', 'sum')).reset_index()
    d = oi_d.merge(kl_d, on=['coin', 'bucket'], how='outer')
    d = d.set_index(['coin', 'bucket']).reindex(idx).reset_index().sort_values(['coin', 'bucket'])
    logoi = np.log(d.oi.clip(lower=1e-9)); d['_logoi'] = logoi
    g = d.groupby('coin', sort=False)
    for k in (1, 3, 7): d[f'oi_chg{k}'] = logoi - g['_logoi'].shift(k)
    d['log_top_pos'] = np.log(d.top_pos.clip(lower=1e-6)); g = d.groupby('coin', sort=False)
    d['top_pos_chg3'] = d.log_top_pos - g['log_top_pos'].shift(3)
    d['log_acct_ratio'] = np.log(d.acct.clip(lower=1e-6))
    for k in (1, 3, 7):
        tv = g['taker'].rolling(k, min_periods=k).sum().reset_index(level=0, drop=True)
        vv = g['vol'].rolling(k, min_periods=k).sum().reset_index(level=0, drop=True)
        d[f'taker_imb{k}'] = 2 * tv / vv.replace(0, np.nan) - 1
    d['date'] = d.bucket + pd.Timedelta(days=1)
    panel = panel.merge(d[['date', 'coin', 'oi'] + EXTRA[:-1]], on=['date', 'coin'], how='left')
    panel['log_oi_dollar'] = np.log((panel.oi * panel.close).clip(lower=1e-9)) - panel.log_dollar30
    for c in rm.CORE + EXTRA:
        grp = panel.groupby('date')[c]; med = grp.transform('median')
        mad = (panel[c] - med).abs().groupby(panel.date).transform('median')
        scale = (1.4826 * mad).replace(0, np.nan).fillna(grp.transform('std')).replace(0, np.nan)
        panel[f'{c}_z'] = ((panel[c] - med) / scale).clip(-3, 3).fillna(0)
    returns = daily[['coin', 'bucket', 'day_ret', 'funding_sum']].rename(
        columns={'bucket': 'date', 'day_ret': 'ret_day'})
    returns['funding_sum'] = returns.funding_sum.fillna(0)
    return panel.sort_values(['coin', 'date']), returns

def prepare(df):
    df = df.copy()
    df['mkt_ret1'] = df.groupby('date')['ret_next1'].transform('median')
    betas = []
    for coin, g in df.groupby('coin', sort=False):
        x = g.mkt_ret1.shift(1); y = g.ret_next1.shift(1)
        cov = (x*y).rolling(90, min_periods=45).mean() - x.rolling(90, min_periods=45).mean()*y.rolling(90, min_periods=45).mean()
        var = (x*x).rolling(90, min_periods=45).mean() - x.rolling(90, min_periods=45).mean()**2
        betas.append(pd.Series((cov/var).values, index=g.index))
    df['beta90'] = pd.concat(betas).sort_index().clip(-0.5, 3.0)
    g = df.groupby('coin', sort=False)
    for k in (3, 5):
        fut = pd.concat([g['ret_next1'].shift(-j) for j in range(k)], axis=1)
        df[f'ret_next{k}d'] = fut.sum(axis=1).where(fut.notna().all(axis=1))
        df[f'mkt_next{k}d'] = df.groupby('date')[f'ret_next{k}d'].transform('median')
        df[f'y{k}'] = ((df[f'ret_next{k}d'] - df.beta90 * df[f'mkt_next{k}d']) /
                       (df.rv7 * np.sqrt(k))).clip(-3, 3)
    return df

def weights_k(day, k):
    d = day.dropna(subset=['score_ridge', 'vol_pred']).sort_values('score_ridge')
    if len(d) < 2 * k: return {}
    shorts, longs = d.head(k), d.tail(k); w = {}
    for side, sign in [(longs, 1), (shorts, -1)]:
        rel = (side.vol_pred.median() / side.vol_pred).clip(0.3, 2.0)
        for coin, wi in zip(side.coin, 0.5 * rel / rel.sum()): w[coin] = sign * float(wi)
    return w

def cap_weights(scaled, cap=0.15):
    """Soft per-coin cap: redistribute excess over cap to uncapped coins."""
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
        for c, v in w.items(): out[c] = sign * v * min(scale, 1.0)
    return out

def target_for(day):
    target = weights_k(day, TOPK)
    beta_map = dict(zip(day.coin, day.beta90.fillna(1.0)))
    lb = sum(w * beta_map.get(c, 1) for c, w in target.items() if w > 0) / 0.5
    sb = sum(-w * beta_map.get(c, 1) for c, w in target.items() if w < 0) / 0.5
    L = float(np.clip(sb / (lb + sb), 0.25, 0.75)) if lb + sb > 0 else 0.5; S = 1 - L
    scaled = {c: (w * (L / 0.5) if w > 0 else w * (S / 0.5)) for c, w in target.items()}
    return cap_weights(scaled, 0.15), L, S

def main():
    fetch_months()
    panel, returns = build_panel(); df = prepare(panel)
    ret_map = {(r.date, r.coin): (r.ret_day, r.funding_sum) for r in returns.itertuples()}
    usable = df.dropna(subset=['rv7', 'mom7']).copy()
    counts = usable.groupby('date').coin.nunique()
    valid = sorted(counts[counts >= 16].index)
    # decision date must be fully in the past (Shanghai today or earlier)
    today = pd.Timestamp.now(tz='Asia/Shanghai').tz_localize(None).normalize()
    valid = [d for d in valid if d <= today]
    state = json.load(open(STATE))
    feats = rm.CORE + EXTRA
    todo = [d for d in valid if d > pd.Timestamp(state['last_decision'])]
    for date in todo:
        day = usable[usable.date == date].copy()
        train = usable[(usable.date <= date - pd.Timedelta(days=HORIZON)) &
                       usable.y5.notna() & (usable.date >= '2020-09-01')]
        Xtr = train[[f'{c}_z' for c in feats]].values
        Xte = day[[f'{c}_z' for c in feats]].values
        mu, sd = Xtr.mean(0), Xtr.std(0); sd[sd == 0] = 1
        age_days = (train.date.max() - train.date).dt.days.values
        sw = 0.5 ** (age_days / 730)  # recent 2y halflife weighting
        m = Ridge(alpha=10).fit((Xtr - mu) / sd, train.y5.values, sample_weight=sw)
        day['score_ridge'] = m.predict((Xte - mu) / sd)
        scaled, L, S = target_for(day)
        state['cohorts'][state['day_index'] % HORIZON] = scaled
        w = {}
        for cd in state['cohorts']:
            for c, wi in cd.items(): w[c] = w.get(c, 0) + wi / HORIZON
        prev = state['prev_weights']
        turnover = sum(abs(w.get(c, 0) - prev.get(c, 0)) for c in set(w) | set(prev))
        fee = turnover * rm.FRICTION
        prev_date = pd.Timestamp(state['last_decision'])
        pnl = sum(wi * (np.exp(ret_map.get((prev_date, c), (np.nan, 0.0))[0]
                               if pd.notna(ret_map.get((prev_date, c), (np.nan, 0.0))[0]) else 0)
                        - 1 - ret_map.get((prev_date, c), (np.nan, 0.0))[1])
                  for c, wi in prev.items())
        state['equity'] *= (1 + pnl)
        state['history'].append(dict(date=str(prev_date.date()), pnl_pct=round(pnl * 100, 4),
                                     equity=round(state['equity'], 2)))
        state['equity'] *= (1 - fee)
        trades = [dict(date=str(date.date()), coin=c, from_pct=round(prev.get(c, 0) * 100, 2),
                       to_pct=round(w.get(c, 0) * 100, 2),
                       amount=round((w.get(c, 0) - prev.get(c, 0)) * state['equity'], 2))
                  for c in sorted(set(w) | set(prev)) if abs(w.get(c, 0) - prev.get(c, 0)) > 0.0005]
        state['trades'] = (state['trades'] + trades)[-200:]
        price = dict(zip(day.coin, day.close)); score = dict(zip(day.coin, day.score_ridge))
        state['positions'] = [dict(coin=c, weight_pct=round(wi * 100, 2),
                                   amount=round(wi * state['equity'], 2),
                                   side='long' if wi > 0 else 'short',
                                   price=float(price.get(c, np.nan)),
                                   score=round(float(score.get(c, 0)), 4))
                              for c, wi in sorted(w.items(), key=lambda x: -x[1]) if abs(wi) > 0.0005]
        state['ranking'] = [dict(coin=r.coin, score=round(float(r.score_ridge), 4),
                                 beta90=round(float(r.beta90), 3), price=float(r.close))
                            for r in day.sort_values('score_ridge', ascending=False).itertuples()]
        state['prev_weights'] = w; state['last_decision'] = str(date.date())
        state['day_index'] += 1; state['long_gross'] = round(L, 4); state['short_gross'] = round(S, 4)
        print(date.date(), 'equity', round(state['equity'], 2))
    json.dump(state, open(STATE, 'w'), ensure_ascii=False, indent=1)
    dash = dict(updated_at=pd.Timestamp.now(tz='Asia/Shanghai').strftime('%Y-%m-%d %H:%M'),
                start_date=state['start_date'], last_decision=state['last_decision'],
                start_equity=state['start_equity'], equity=round(state['equity'], 2),
                total_return_pct=round((state['equity'] / state['start_equity'] - 1) * 100, 2),
                long_gross=state['long_gross'], short_gross=state['short_gross'],
                history=state['history'], positions=state['positions'],
                ranking=state['ranking'], trades=state['trades'][-50:], coins=COINS)
    # rebuild data.json from registry + existing curves + fresh dashboard
    data = json.load(open(os.path.join(ROOT, 'data.json')))
    # per-position floating PnL vs latest Binance price
    _prices = fetch_prices([p['coin'] for p in dash['positions']] +
                           [p['coin'] for v in data.get('papers', {}).values()
                            for p in v.get('positions', [])])
    enrich_paper(dash, _prices)
    for _v in data.get('papers', {}).values():
        enrich_paper(_v, _prices)
    data['paper'] = dash; data['updated_at'] = dash['updated_at']
    json.dump(data, open(os.path.join(ROOT, 'data.json'), 'w'), ensure_ascii=False)
    print('done', dash['last_decision'], dash['equity'], dash['total_return_pct'])

if __name__ == '__main__':
    main()
