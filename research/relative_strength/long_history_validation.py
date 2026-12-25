"""Validate large-cap base vs base+OI/taker on unseen years 2022-2024.
Data extended back to 2020-01 (apilot kline/funding; OI from 2020-08)
for the fixed 24 large caps. Recent segment reuses existing local panel
+ cached OI/taker daily features. Same features/label/portfolio.
Walk-forward: test 2022,2023,2024,2025,2026, expanding train, 3d purge.
"""
import sys; sys.path.insert(0,'.'); sys.path.insert(0,'../volatility_model')
import glob, numpy as np, pandas as pd
import rank_model as rm, largecap_variant as lc, vol_model as vm
from largecap_oi_taker_variant import EXTRA, run
from sklearn.linear_model import Ridge

COINS=sorted(lc.LARGECAP)

def load_filtered(series, cols):
    frames=[]
    for f in sorted(glob.glob(f'data_extra/long/{series}/*.parquet')):
        d=pd.read_parquet(f,columns=cols)
        frames.append(d[d.coin.isin(COINS)])
    return pd.concat(frames).sort_values(['coin','datetime'])

def daily_from_bars(bars, funding):
    bars=bars.sort_values(['coin','datetime']).copy()
    g=bars.groupby('coin',sort=False)
    prev_close=g['close'].shift(1); prev_dt=g['datetime'].shift(1)
    contiguous=(bars['datetime']-prev_dt)==pd.Timedelta(hours=1)
    bars['logret']=np.where(contiguous,np.log(bars['close']/prev_close),np.nan)
    bars['sq']=bars['logret']**2
    bars['down_sq']=np.where(bars['logret']<0,bars['sq'],0.0)
    bars['up_sq']=np.where(bars['logret']>0,bars['sq'],0.0)
    bars['absret']=bars['logret'].abs()
    bars['park_var']=(np.log(bars['high']/bars['low'])**2)/(4*np.log(2))
    tr=pd.concat([bars['high']-bars['low'],(bars['high']-prev_close).abs(),
                  (bars['low']-prev_close).abs()],axis=1).max(axis=1)
    bars['atr_pct']=tr/bars['close']
    bars['dollar']=bars['close']*bars['volume']
    alpha=1-np.exp(-np.log(2)/72)
    bars['ewma_var_h']=(bars.groupby('coin',sort=False)['sq']
        .ewm(alpha=alpha,adjust=False,min_periods=72).mean()
        .reset_index(level=0,drop=True))
    bars['ewma_vol']=np.sqrt(bars['ewma_var_h']*24)
    bars['bucket']=(bars['datetime']+pd.Timedelta(hours=8)).dt.normalize()
    daily=(bars.groupby(['coin','bucket']).agg(
        n_bars=('close','size'),n_ret=('logret','count'),
        daily_var=('sq','sum'),down_var=('down_sq','sum'),up_var=('up_sq','sum'),
        park_var=('park_var','sum'),maxabs=('absret','max'),meanabs=('absret','mean'),
        atr_pct=('atr_pct','mean'),dollar=('dollar','sum'),day_ret=('logret','sum'),
        close=('close','last'),high=('high','max'),ewma_vol=('ewma_vol','last'))
        .reset_index())
    incomplete=(daily.n_bars<18)|(daily.n_ret<18)
    for c in ['daily_var','down_var','up_var','park_var','day_ret']:
        daily.loc[incomplete,c]=np.nan
    funding=funding.copy()
    funding['bucket']=(funding['datetime']+pd.Timedelta(hours=7)).dt.normalize()
    funding['funding_abs']=funding['funding_rate'].abs()
    fund_daily=(funding.groupby(['coin','bucket'])
        .agg(funding_mean=('funding_rate','mean'),funding_abs=('funding_abs','mean'))
        .reset_index())
    daily=daily.merge(fund_daily,on=['coin','bucket'],how='left')
    return daily

def extra_from_long():
    oi=load_filtered('oi',['datetime','coin','open_interest','top_position_ratio','account_ratio'])
    kl=load_filtered('kline',['datetime','coin','volume','taker_buy_volume'])
    oi['bucket']=(oi.datetime+pd.Timedelta(hours=7)).dt.normalize()
    oi_d=oi.groupby(['coin','bucket']).agg(oi=('open_interest','last'),
        top_pos=('top_position_ratio','last'),acct=('account_ratio','last')).reset_index()
    kl['bucket']=(kl.datetime+pd.Timedelta(hours=8)).dt.normalize()
    kl_d=kl.groupby(['coin','bucket']).agg(vol=('volume','sum'),
        taker=('taker_buy_volume','sum')).reset_index()
    d=oi_d.merge(kl_d,on=['coin','bucket'],how='outer')
    # append recent cached extra (already feature-level) later; here raw daily
    return d

def extra_features(d):
    d=d.sort_values(['coin','bucket']).copy()
    dates=pd.date_range(d.bucket.min(),d.bucket.max(),freq='D')
    idx=pd.MultiIndex.from_product([COINS,dates],names=['coin','bucket'])
    d=d.set_index(['coin','bucket']).reindex(idx).reset_index().sort_values(['coin','bucket'])
    g=d.groupby('coin',sort=False)
    logoi=np.log(d.oi.clip(lower=1e-9))
    for k in (1,3,7):
        d[f'oi_chg{k}']=logoi-g['oi'].transform(lambda s,k=k: np.log(s.clip(lower=1e-9)).shift(k))
    d['log_top_pos']=np.log(d.top_pos.clip(lower=1e-6))
    d['top_pos_chg3']=d.log_top_pos-g['log_top_pos'].shift(3)
    d['log_acct_ratio']=np.log(d.acct.clip(lower=1e-6))
    d['taker_imb1']=2*d.taker/d.vol.replace(0,np.nan)-1
    for k in (3,7):
        tv=g['taker'].transform(lambda s,k=k: s.rolling(k,min_periods=k).sum())
        vv=g['vol'].transform(lambda s,k=k: s.rolling(k,min_periods=k).sum())
        d[f'taker_imb{k}']=2*tv/vv.replace(0,np.nan)-1
    d['date']=d.bucket+pd.Timedelta(days=1)
    return d[['date','coin','oi']+EXTRA[:-1]]

def main():
    bars=load_filtered('kline',['datetime','coin','open','high','low','close','volume'])
    funding=load_filtered('funding',['datetime','coin','funding_rate','binance_funding_rate'])
    print('long bars',bars.shape,bars.datetime.min(),bars.datetime.max(),'coins',bars.coin.nunique())
    print('funding_rate non-null share',funding.funding_rate.notna().mean(),
          'binance non-null',funding.binance_funding_rate.notna().mean())
    print('BTC funding 2021 sample')
    print(funding[(funding.coin=='BTC')&(funding.datetime.dt.year==2021)].head(3).to_string())
    # Pre-Hyperliquid era: funding_rate is mostly NaN; use Binance settlement
    funding['funding_rate']=funding['funding_rate'].fillna(funding['binance_funding_rate'])
    daily_long=daily_from_bars(bars,funding)
    # recent daily from existing panel builder, 24 coins, bucket>=2023-11-01
    daily_recent,_=vm.build_daily_panel()
    daily_recent=daily_recent[daily_recent.coin.isin(COINS)]
    daily=pd.concat([daily_long[daily_long.bucket<'2023-11-01'],
                     daily_recent[daily_recent.bucket>='2023-11-01']],ignore_index=True)
    # full calendar
    dates=pd.date_range(daily.bucket.min(),daily.bucket.max(),freq='D')
    idx=pd.MultiIndex.from_product([COINS,dates],names=['coin','bucket'])
    daily=daily.set_index(['coin','bucket']).reindex(idx).reset_index()
    daily=daily.sort_values(['coin','bucket']).reset_index(drop=True)
    print('daily',daily.shape,daily.bucket.min(),daily.bucket.max())
    print('coins with data by year (median/day):')
    cnt=daily.dropna(subset=['close']).groupby([daily.bucket.dt.year,'bucket']).coin.nunique()
    print(cnt.groupby(level=0).median().to_string())
    daily=vm.add_features(daily)
    daily=rm.add_rank_features(daily)
    mdates=pd.date_range('2020-09-01','2026-12-25',freq='D')
    members=pd.MultiIndex.from_product([mdates,COINS],names=['date','coin']).to_frame(index=False)
    panel=vm.build_decision_panel(daily,members)
    df=panel.copy(); df['vol_pred']=df.rv3
    df['rel_ret3']=df.ret_next3-df.groupby('date').ret_next3.transform('median')
    df['y']=(df.rel_ret3/(df.rv7*np.sqrt(3))).clip(-3,3)
    # extra features: long segment computed, recent from cache
    extra_long=extra_features(extra_from_long())
    extra_recent=pd.read_parquet('data_extra/oi_taker_daily_24coins.parquet')
    extra=pd.concat([extra_long[extra_long.date<'2023-11-02'],
                     extra_recent[extra_recent.date>='2023-11-02']],ignore_index=True)
    df=df.merge(extra,on=['date','coin'],how='left')
    df['log_oi_dollar']=np.log((df.oi*df.close).clip(lower=1e-9))-df.log_dollar30
    for c in rm.CORE+EXTRA:
        grp=df.groupby('date')[c]; med=grp.transform('median')
        mad=(df[c]-med).abs().groupby(df.date).transform('median')
        scale=(1.4826*mad).replace(0,np.nan).fillna(grp.transform('std')).replace(0,np.nan)
        df[f'{c}_z']=((df[c]-med)/scale).clip(-3,3).fillna(0)
    print('extra coverage by year:')
    print(df.groupby(df.date.dt.year)[EXTRA].apply(lambda x: x.notna().mean().mean()).round(3).to_string())
    # returns for simulate: day_ret + funding sum (long funding + recent local)
    fund_long=funding.copy()
    fund_long['bucket']=(fund_long.datetime+pd.Timedelta(hours=7)).dt.normalize()
    fs_long=(fund_long.groupby(['coin','bucket'])['funding_rate'].sum()
             .rename('funding_sum').reset_index().rename(columns={'bucket':'date'}))
    fund_recent=pd.read_parquet(vm.DATA/'funding_1h.parquet')
    fund_recent=fund_recent[fund_recent.coin.isin(COINS)]
    fund_recent['bucket']=(fund_recent.datetime+pd.Timedelta(hours=7)).dt.normalize()
    fs_recent=(fund_recent.groupby(['coin','bucket'])['funding_rate'].sum()
               .rename('funding_sum').reset_index().rename(columns={'bucket':'date'}))
    fs=pd.concat([fs_long[fs_long.date<'2023-11-01'],fs_recent[fs_recent.date>='2023-11-01']])
    returns=daily[['coin','bucket','day_ret']].rename(columns={'bucket':'date','day_ret':'ret_day'})
    returns=returns.merge(fs,on=['coin','date'],how='left')
    returns['funding_sum']=returns.funding_sum.fillna(0)
    # run() in oi_taker module only tests 2025/2026; replicate for all years
    import largecap_oi_taker_variant as ov
    orig_run=ov.run
    def run_years(feats,label):
        usable=df.dropna(subset=['rv7','mom7']).copy(); rows=[]
        for year in (2022,2023,2024,2025,2026):
            ts=pd.Timestamp(f'{year}-01-01')
            train=usable[(usable.date<=ts-pd.Timedelta(days=3))&usable.y.notna()&(usable.date>='2020-09-01')]
            test=usable[usable.date.dt.year==year].copy()
            Xtr=train[[f'{c}_z' for c in feats]].values; Xte=test[[f'{c}_z' for c in feats]].values
            mu,sd=Xtr.mean(0),Xtr.std(0); sd[sd==0]=1
            m=Ridge(alpha=10).fit((Xtr-mu)/sd,train.y.values)
            test['score_ridge']=m.predict((Xte-mu)/sd)
            sig=rm.signal_metrics(test,'score_ridge')
            daily_p=rm.simulate(test,returns,'score_ridge','staggered3','invvol')
            stats=rm.portfolio_metrics(daily_p)
            mkt=test.groupby('date')['ret_next1'].median().rename('mkt').reset_index()
            dd=daily_p.merge(mkt,on='date').dropna(subset=['mkt'])
            beta=dd.pnl.cov(dd.mkt)/dd.mkt.var(); hedged=dd.pnl-beta*dd.mkt
            rows.append(dict(variant=label,year=year,coins_day=test.groupby('date').coin.nunique().median(),
                rank_ic=sig['rank_ic_mean'],ret_pct=stats['total_return_pct'],sharpe=stats['sharpe'],
                max_dd_pct=stats['max_drawdown_pct'],beta=beta,
                hedged_ret_pct=((1+hedged).prod()-1)*100,
                long_pnl_pp=stats['long_pnl_pp'],short_pnl_pp=stats['short_pnl_pp'],
                worst_day_pct=daily_p.pnl.min()*100,turnover=stats['turnover_per_day']))
        return pd.DataFrame(rows)
    out=pd.concat([run_years(rm.CORE,'base22'),run_years(rm.CORE+EXTRA,'base_plus_oi_taker')])
    print(out.round(3).to_string(index=False))
    out.to_csv('results/long_history_validation_metrics.csv',index=False)
    df.to_parquet('data_extra/long_panel_24coins.parquet',index=False)

if __name__=='__main__':
    main()
