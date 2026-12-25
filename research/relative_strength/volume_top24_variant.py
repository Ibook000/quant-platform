"""Universe = top 24 by trailing 30d dollar volume (rolling, point-in-time),
requested 2026-12-25. Same count as fixed large-cap list for comparison.
Decision date D ranks coins by mean daily dollar volume over buckets
D-30..D-1 (all known before D). Same Ridge/features/label/portfolio.
Candidate pool: coins ever in apilot top20pct (132), as in local panel.
"""
import sys; sys.path.insert(0,'.')
import numpy as np, pandas as pd
import rank_model as rm, largecap_variant as lc
sys.path.insert(0,'../volatility_model')
import vol_model as vm
from sklearn.linear_model import Ridge

def build_members(topn=24):
    daily,_=vm.build_daily_panel()
    daily=daily.sort_values(['coin','bucket'])
    daily['adv30']=daily.groupby('coin')['dollar'].transform(
        lambda s: s.rolling(30,min_periods=20).mean())
    daily['date']=daily['bucket']+pd.Timedelta(days=1)  # decision date
    d=daily.dropna(subset=['adv30'])
    d=d[d.date>='2023-12-01']
    members=(d.sort_values(['date','adv30'],ascending=[True,False])
               .groupby('date').head(topn)[['date','coin','adv30']])
    return members

def main():
    members=build_members(24)
    print('members days',members.date.nunique(),'per day',members.groupby('date').size().describe().to_dict())
    latest=members[members.date==members.date.max()].sort_values('adv30',ascending=False)
    print('latest',latest.date.iloc[0].date(),latest.coin.tolist())
    print('overlap with fixed largecap',len(set(latest.coin)&set(lc.LARGECAP)),'/24')
    # membership churn: share replaced vs previous day
    sets=members.groupby('date').coin.apply(set)
    churn=[1-len(a&b)/24 for a,b in zip(sets.iloc[1:],sets.iloc[:-1])]
    print('avg daily membership replacement %',round(np.mean(churn)*100,2))
    panel,returns=rm.build_panel(members_override=members[['date','coin']])
    df=panel.copy(); df['vol_pred']=df.rv3
    df['rel_ret3']=df.ret_next3-df.groupby('date').ret_next3.transform('median')
    df['y']=(df.rel_ret3/(df.rv7*np.sqrt(3))).clip(-3,3)
    for c in rm.CORE:
        grp=df.groupby('date')[c]; med=grp.transform('median')
        mad=(df[c]-med).abs().groupby(df.date).transform('median')
        scale=(1.4826*mad).replace(0,np.nan).fillna(grp.transform('std')).replace(0,np.nan)
        df[f'{c}_z']=((df[c]-med)/scale).clip(-3,3).fillna(0)
    usable=df.dropna(subset=['rv7','mom7']).copy()
    rows=[]; frames=[]
    for year in (2025,2026):
        ts=pd.Timestamp(f'{year}-01-01')
        train=usable[(usable.date<=ts-pd.Timedelta(days=3))&usable.y.notna()]
        test=usable[usable.date.dt.year==year].copy()
        Xtr=train[[f'{c}_z' for c in rm.CORE]].values; Xte=test[[f'{c}_z' for c in rm.CORE]].values
        mu,sd=Xtr.mean(0),Xtr.std(0); sd[sd==0]=1
        m=Ridge(alpha=10).fit((Xtr-mu)/sd,train.y.values)
        test['score_ridge']=m.predict((Xte-mu)/sd); frames.append(test)
        sig=rm.signal_metrics(test,'score_ridge')
        daily=rm.simulate(test,returns,'score_ridge','staggered3','invvol')
        stats=rm.portfolio_metrics(daily)
        mkt=test.groupby('date')['ret_next1'].median().rename('mkt').reset_index()
        dd=daily.merge(mkt,on='date').dropna(subset=['mkt'])
        beta=dd.pnl.cov(dd.mkt)/dd.mkt.var(); hedged=dd.pnl-beta*dd.mkt
        rows.append(dict(year=year,rank_ic=sig['rank_ic_mean'],ret_pct=stats['total_return_pct'],
            sharpe=stats['sharpe'],max_dd_pct=stats['max_drawdown_pct'],beta=beta,
            hedged_ret_pct=((1+hedged).prod()-1)*100,long_pnl_pp=stats['long_pnl_pp'],
            short_pnl_pp=stats['short_pnl_pp'],worst_day_pct=daily.pnl.min()*100,
            turnover=stats['turnover_per_day']))
    out=pd.DataFrame(rows); print(out.round(3).to_string(index=False))
    out.to_csv('results/volume_top24_metrics.csv',index=False)
    allf=pd.concat(frames)
    for coin in ['BTC','ETH']:
        sub=allf[allf.coin==coin]; long=short=0
        for _,day in allf.groupby('date'):
            day=day.sort_values('score_ridge')
            if coin in day.head(5).coin.values: short+=1
            if coin in day.tail(5).coin.values: long+=1
        print(coin,'in universe %',round(len(sub)/allf.date.nunique()*100,1),
              'long %',round(long/allf.date.nunique()*100,1),'short %',round(short/allf.date.nunique()*100,1))
    last=usable[usable.date==usable.date.max()].copy()
    train=usable[(usable.date<=last.date.iloc[0]-pd.Timedelta(days=3))&usable.y.notna()]
    Xtr=train[[f'{c}_z' for c in rm.CORE]].values; Xte=last[[f'{c}_z' for c in rm.CORE]].values
    mu,sd=Xtr.mean(0),Xtr.std(0); sd[sd==0]=1
    m=Ridge(alpha=10).fit((Xtr-mu)/sd,train.y.values)
    last['score']=m.predict((Xte-mu)/sd)
    print('latest ranking',last.sort_values('score',ascending=False)[['coin','score']].round(3).values.tolist())

if __name__=='__main__':
    main()
