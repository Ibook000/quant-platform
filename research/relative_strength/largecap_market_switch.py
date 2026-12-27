"""Large-cap Ridge + market switch, requested 2026-12-25.
Rule fixed before running (no tuning):
 market trend = median mom7 and median mom30 across the 24 large caps
 (mom = trailing return / vol, known at decision time).
 both > 0  -> strong: long 75% / short 25%
 both < 0  -> weak:   long 25% / short 75%
 mixed     -> neutral: long 50% / short 50%
Gross exposure always 100%. Coin selection unchanged (all-features Ridge).
Also reports switch-only benchmark: net exposure applied to median coin return.
"""
import sys; sys.path.insert(0,'.')
import numpy as np, pandas as pd
import rank_model as rm
from largecap_dynamic_variant import prepare
from sklearn.linear_model import Ridge

def simulate_switch(test, returns, use_switch=True):
    ret_map={(r.date,r.coin):(r.ret_day,r.funding_sum) for r in returns.itertuples()}
    dates=sorted(test.date.unique()); cohorts=[{},{},{}]; prev={}
    rows=[]
    for i,date in enumerate(dates):
        day=test[test.date==date]
        target=rm.target_weights(day,'score_ridge','invvol')
        state=day.state.iloc[0]
        if use_switch:
            long_share={'strong':0.75,'weak':0.25,'neutral':0.50}[state]
        else:
            long_share=0.50
        scaled={}
        for c,w in target.items():
            scaled[c]=w*(long_share/0.5) if w>0 else w*((1-long_share)/0.5)
        if i==0: cohorts=[dict(scaled) for _ in range(3)]
        else: cohorts[i%3]=scaled
        w={}
        for cdict in cohorts:
            for c,wi in cdict.items(): w[c]=w.get(c,0)+wi/3
        turnover=sum(abs(w.get(c,0)-prev.get(c,0)) for c in set(w)|set(prev))
        pnl=long_pnl=short_pnl=0.0
        for coin,wi in w.items():
            ret,fund=ret_map.get((date,coin),(np.nan,0.0))
            if pd.isna(ret): ret=0.0
            leg=wi*(np.exp(ret)-1-fund); pnl+=leg
            if wi>0: long_pnl+=leg
            else: short_pnl+=leg
        rows.append(dict(date=date,pnl=pnl-turnover*rm.FRICTION,long_pnl=long_pnl,
                         short_pnl=short_pnl,turnover=turnover,fee=turnover*rm.FRICTION,missing_weight=0.0,state=state,
                         net_exposure=sum(w.values())))
        prev=w
    return pd.DataFrame(rows)

def main():
    df,returns=prepare()
    # market state from median momentum, known at decision
    med=df.groupby('date')[['mom7','mom30']].median()
    state=np.where((med.mom7>0)&(med.mom30>0),'strong',
          np.where((med.mom7<0)&(med.mom30<0),'weak','neutral'))
    df['state']=df.date.map(pd.Series(state,index=med.index))
    usable=df.dropna(subset=['rv7','mom7']).copy()
    feats=rm.CORE; rows=[]; state_rows=[]
    for year in (2025,2026):
        ts=pd.Timestamp(f'{year}-01-01')
        train=usable[(usable.date<=ts-pd.Timedelta(days=3))&usable.y.notna()]
        test=usable[usable.date.dt.year==year].copy()
        Xtr=train[[f'{c}_z' for c in feats]].values; Xte=test[[f'{c}_z' for c in feats]].values
        mu,sd=Xtr.mean(0),Xtr.std(0); sd[sd==0]=1
        m=Ridge(alpha=10).fit((Xtr-mu)/sd,train.y.values)
        test['score_ridge']=m.predict((Xte-mu)/sd)
        for label,use in [('no_switch',False),('market_switch',True)]:
            daily=simulate_switch(test,returns,use)
            stats=rm.portfolio_metrics(daily)
            mkt=test.groupby('date')['ret_next1'].median().rename('mkt').reset_index()
            dd=daily.merge(mkt,on='date').dropna(subset=['mkt'])
            beta=dd.pnl.cov(dd.mkt)/dd.mkt.var()
            rows.append(dict(variant=label,year=year,ret_pct=stats['total_return_pct'],
                sharpe=stats['sharpe'],max_dd_pct=stats['max_drawdown_pct'],beta=beta,
                long_pnl_pp=stats['long_pnl_pp'],short_pnl_pp=stats['short_pnl_pp'],
                worst_day_pct=daily.pnl.min()*100,turnover=stats['turnover_per_day'],
                avg_net_exposure=daily.net_exposure.mean()))
            if use:
                for st,g in daily.groupby('state'):
                    state_rows.append(dict(year=year,state=st,days=len(g),
                        pnl_pp=g.pnl.sum()*100,win_rate=(g.pnl>0).mean()))
        # switch-only: net exposure (strong +0.5, weak -0.5, neutral 0) x median return
        mkt=test.groupby('date').agg(mkt=('ret_next1','median'),state=('state','first')).reset_index()
        mkt['net']=mkt.state.map({'strong':0.5,'weak':-0.5,'neutral':0.0})
        pnl=mkt.net*mkt.mkt
        rows.append(dict(variant='switch_only_on_median',year=year,
            ret_pct=((1+pnl).prod()-1)*100,sharpe=pnl.mean()/pnl.std()*np.sqrt(365),
            max_dd_pct=(((1+pnl).cumprod()/(1+pnl).cumprod().cummax())-1).min()*100,
            beta=np.nan,long_pnl_pp=np.nan,short_pnl_pp=np.nan,
            worst_day_pct=pnl.min()*100,turnover=np.nan,avg_net_exposure=mkt.net.mean()))
        print(year,'state days:',test.groupby('date').state.first().value_counts().to_dict())
    out=pd.DataFrame(rows)
    print(out.round(3).to_string(index=False))
    print(pd.DataFrame(state_rows).round(2).to_string(index=False))
    out.to_csv('results/largecap_market_switch_metrics.csv',index=False)
    # latest state
    latest=usable[usable.date==usable.date.max()]
    print('latest',latest.date.iloc[0].date(),'state',latest.state.iloc[0],
          'median mom7',round(med.loc[latest.date.iloc[0],'mom7'],3),
          'mom30',round(med.loc[latest.date.iloc[0],'mom30'],3))

if __name__=='__main__':
    main()
