"""Large-cap Ridge + open-interest / long-short ratio / taker-buy features.
Data: apilot oi/1h/crypto + kline/1h/crypto taker_buy_volume, downloaded
2026-12-25 to data_extra/. Features fixed before running:
 oi_chg1/3/7 (log change), log top_position_ratio + 3d change,
 log account_ratio, taker imbalance 1/3/7d, log(OI value / 30d dollar vol).
Same universe/label/portfolio as largecap variant; baseline rerun in-script.
"""
import sys; sys.path.insert(0,'.')
import glob, numpy as np, pandas as pd
import rank_model as rm, largecap_variant as lc
from largecap_dynamic_variant import prepare
from sklearn.linear_model import Ridge

EXTRA=['oi_chg1','oi_chg3','oi_chg7','log_top_pos','top_pos_chg3','log_acct_ratio',
       'taker_imb1','taker_imb3','taker_imb7','log_oi_dollar']

def load_extra():
    import os
    if os.path.exists('data_extra/oi_taker_daily_24coins.parquet'):
        return pd.read_parquet('data_extra/oi_taker_daily_24coins.parquet')
    coins=set(lc.LARGECAP); oi_frames=[]; kl_frames=[]
    for f in sorted(glob.glob('data_extra/oi/*.parquet')):
        d=pd.read_parquet(f,columns=['datetime','coin','open_interest','top_position_ratio','account_ratio'])
        oi_frames.append(d[d.coin.isin(coins)])
    for f in sorted(glob.glob('data_extra/kline/*.parquet')):
        d=pd.read_parquet(f,columns=['datetime','coin','volume','taker_buy_volume'])
        kl_frames.append(d[d.coin.isin(coins)])
    oi=pd.concat(oi_frames).sort_values(['coin','datetime'])
    kl=pd.concat(kl_frames).sort_values(['coin','datetime'])
    print('oi rows',len(oi),'coins',oi.coin.nunique(),oi.datetime.min(),oi.datetime.max())
    print('kline rows',len(kl),'coins',kl.coin.nunique(),kl.datetime.min(),kl.datetime.max())
    # OI is a point series known at timestamp t: bucket (T-24h,T] Shanghai day
    oi['bucket']=(oi.datetime+pd.Timedelta(hours=7)).dt.normalize()
    oi_d=oi.groupby(['coin','bucket']).agg(oi=('open_interest','last'),
        top_pos=('top_position_ratio','last'),acct=('account_ratio','last')).reset_index()
    # Kline bars start at t: Shanghai calendar-day bucket like main panel
    kl['bucket']=(kl.datetime+pd.Timedelta(hours=8)).dt.normalize()
    kl_d=kl.groupby(['coin','bucket']).agg(vol=('volume','sum'),
        taker=('taker_buy_volume','sum')).reset_index()
    d=oi_d.merge(kl_d,on=['coin','bucket'],how='outer').sort_values(['coin','bucket'])
    # full calendar per coin
    dates=pd.date_range(d.bucket.min(),d.bucket.max(),freq='D')
    idx=pd.MultiIndex.from_product([sorted(coins),dates],names=['coin','bucket'])
    d=d.set_index(['coin','bucket']).reindex(idx).reset_index().sort_values(['coin','bucket'])
    g=d.groupby('coin',sort=False)
    logoi=np.log(d.oi.clip(lower=1e-9))
    d['oi_chg1']=logoi-g['oi'].transform(lambda s: np.log(s.clip(lower=1e-9)).shift(1))
    for k in (3,7):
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

def run(df,returns,feats,label):
    usable=df.dropna(subset=['rv7','mom7']).copy(); rows=[]
    for year in (2025,2026):
        ts=pd.Timestamp(f'{year}-01-01')
        train=usable[(usable.date<=ts-pd.Timedelta(days=3))&usable.y.notna()]
        test=usable[usable.date.dt.year==year].copy()
        Xtr=train[[f'{c}_z' for c in feats]].values; Xte=test[[f'{c}_z' for c in feats]].values
        mu,sd=Xtr.mean(0),Xtr.std(0); sd[sd==0]=1
        m=Ridge(alpha=10).fit((Xtr-mu)/sd,train.y.values)
        test['score_ridge']=m.predict((Xte-mu)/sd)
        sig=rm.signal_metrics(test,'score_ridge')
        daily=rm.simulate(test,returns,'score_ridge','staggered3','invvol')
        stats=rm.portfolio_metrics(daily)
        mkt=test.groupby('date')['ret_next1'].median().rename('mkt').reset_index()
        dd=daily.merge(mkt,on='date').dropna(subset=['mkt'])
        beta=dd.pnl.cov(dd.mkt)/dd.mkt.var(); hedged=dd.pnl-beta*dd.mkt
        rows.append(dict(variant=label,year=year,rank_ic=sig['rank_ic_mean'],
            ret_pct=stats['total_return_pct'],sharpe=stats['sharpe'],
            max_dd_pct=stats['max_drawdown_pct'],beta=beta,
            hedged_ret_pct=((1+hedged).prod()-1)*100,
            long_pnl_pp=stats['long_pnl_pp'],short_pnl_pp=stats['short_pnl_pp'],
            worst_day_pct=daily.pnl.min()*100,turnover=stats['turnover_per_day']))
        if label=='base_plus_oi_taker':
            coef=pd.Series(m.coef_,index=feats)
            print(year,'extra coefs',coef[EXTRA].round(3).to_dict())
    return pd.DataFrame(rows)

def main():
    df,returns=prepare()
    extra=load_extra()
    df=df.merge(extra,on=['date','coin'],how='left')
    # OI value relative to 30d average daily dollar volume
    df['log_oi_dollar']=np.log((df.oi*df.close).clip(lower=1e-9))-df.log_dollar30
    cov=df[df.date>='2024-01-01'][EXTRA].notna().mean()
    print('extra coverage 2024+'); print(cov.round(3).to_string())
    for c in EXTRA:
        grp=df.groupby('date')[c]; med=grp.transform('median')
        mad=(df[c]-med).abs().groupby(df.date).transform('median')
        scale=(1.4826*mad).replace(0,np.nan).fillna(grp.transform('std')).replace(0,np.nan)
        df[f'{c}_z']=((df[c]-med)/scale).clip(-3,3).fillna(0)
    out=[]
    for feats,label in [(rm.CORE,'base22'),(rm.CORE+EXTRA,'base_plus_oi_taker'),(EXTRA,'oi_taker_only')]:
        out.append(run(df,returns,feats,label))
    out=pd.concat(out); print(out.round(3).to_string(index=False))
    out.to_csv('results/largecap_oi_taker_metrics.csv',index=False)

if __name__=='__main__':
    main()
