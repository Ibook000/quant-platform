"""Large-cap Ridge using only dynamic (change/trend) features.
Removes static quality features (log_rv_rel_mkt3, log_dollar30, beta30, corr30, log_age)
that make big coins almost permanently long. User concern 2026-12-25:
large caps can fall too, model should be able to short them when weak.
"""
import sys; sys.path.insert(0,'.')
import numpy as np, pandas as pd
import rank_model as rm, largecap_variant as lc
from sklearn.linear_model import Ridge

STATIC=['log_rv_rel_mkt3','log_dollar30','beta30','corr30','log_age']
DYNAMIC=[c for c in rm.CORE if c not in STATIC]

def prepare():
    dates=pd.date_range('2023-11-05','2026-12-25',freq='D')
    members=pd.MultiIndex.from_product([dates,lc.LARGECAP],names=['date','coin']).to_frame(index=False)
    panel,returns=rm.build_panel(members_override=members)
    df=panel.copy(); df['vol_pred']=df.rv3
    df['rel_ret3']=df.ret_next3-df.groupby('date').ret_next3.transform('median')
    df['y']=(df.rel_ret3/(df.rv7*np.sqrt(3))).clip(-3,3)
    for c in rm.CORE:
        grp=df.groupby('date')[c]; med=grp.transform('median')
        mad=(df[c]-med).abs().groupby(df.date).transform('median')
        scale=(1.4826*mad).replace(0,np.nan).fillna(grp.transform('std')).replace(0,np.nan)
        df[f'{c}_z']=((df[c]-med)/scale).clip(-3,3).fillna(0)
    return df,returns

def run(df,returns,feats,label):
    usable=df.dropna(subset=['rv7','mom7'])
    rows=[]; frames=[]
    for year in (2025,2026):
        ts=pd.Timestamp(f'{year}-01-01')
        train=usable[(usable.date<=ts-pd.Timedelta(days=3))&usable.y.notna()]
        test=usable[usable.date.dt.year==year].copy()
        Xtr=train[[f'{c}_z' for c in feats]].values; Xte=test[[f'{c}_z' for c in feats]].values
        mu,sd=Xtr.mean(0),Xtr.std(0); sd[sd==0]=1
        m=Ridge(alpha=10).fit((Xtr-mu)/sd,train.y.values)
        test['score']=m.predict((Xte-mu)/sd)
        frames.append(test)
        test['score_ridge']=test['score']
        m=rm.signal_metrics(test,'score_ridge')
        daily=rm.simulate(test,returns,'score_ridge','staggered3','invvol')
        stats=rm.portfolio_metrics(daily)
        mkt=test.groupby('date')['ret_next1'].median().rename('mkt').reset_index()
        dd=daily.merge(mkt,on='date').dropna(subset=['mkt'])
        beta=dd.pnl.cov(dd.mkt)/dd.mkt.var()
        hedged=dd.pnl-beta*dd.mkt
        rows.append(dict(variant=label,year=year,rank_ic=m['rank_ic_mean'],
            ret_pct=stats['total_return_pct'],sharpe=stats['sharpe'],max_dd_pct=stats['max_drawdown_pct'],
            beta=beta,hedged_ret_pct=((1+hedged).prod()-1)*100,
            long_pnl_pp=stats['long_pnl_pp'],short_pnl_pp=stats['short_pnl_pp'],
            worst_day_pct=daily.pnl.min()*100,turnover=stats['turnover_per_day']))
    allf=pd.concat(frames)
    freq={}
    counts={c:[0,0,0] for c in ['BTC','ETH','BNB','SOL','TRX']}
    for _,day in allf.groupby('date'):
        day=day.sort_values('score')
        for c in counts:
            counts[c][2]+=1
            if c in day.head(5).coin.values: counts[c][1]+=1
            if c in day.tail(5).coin.values: counts[c][0]+=1
    freq={c:(v[0]/v[2]*100,v[1]/v[2]*100) for c,v in counts.items()}
    return pd.DataFrame(rows),freq,allf

if __name__=='__main__':
    df,returns=prepare()
    out=[]
    for feats,label in [(rm.CORE,'all_features'),(DYNAMIC,'dynamic_only')]:
        r,freq,allf=run(df,returns,feats,label); out.append(r)
        print('\n',label,'features:',len(feats))
        print(r.round(4).to_string(index=False))
        print('long%/short%:',{k:(round(a,1),round(b,1)) for k,(a,b) in freq.items()})
        if label=='dynamic_only':
            latest=allf[allf.date==allf.date.max()].sort_values('score',ascending=False)
            print('latest',latest.date.iloc[0].date())
            print(latest[['coin','score']].round(3).to_string(index=False))
    pd.concat(out).to_csv('results/largecap_dynamic_metrics.csv',index=False)
