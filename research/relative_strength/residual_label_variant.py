"""Change the exam question: residual label after removing market beta.
For each coin, beta90 = trailing 90d regression slope of coin daily return
on median-coin daily return (only data before decision date).
New label: (ret_next3 - beta90 * median_ret_next3) / (rv7*sqrt3), clipped.
Compare original label vs residual label, both base+OI/taker features,
walk-forward 2022-2026 on long panel. Also residual label + beta-neutral
gross scaling (long/short gross inversely proportional to side avg beta).
"""
import sys; sys.path.insert(0,'.'); sys.path.insert(0,'../volatility_model')
import glob, numpy as np, pandas as pd
import rank_model as rm, largecap_variant as lc, vol_model as vm
from largecap_oi_taker_variant import EXTRA
from sklearn.linear_model import Ridge

def build_returns(df):
    returns=df[['date','coin','ret_next1']].rename(columns={'ret_next1':'ret_day'}).copy()
    frames=[]
    for f in sorted(glob.glob('data_extra/long/funding/*.parquet')):
        d=pd.read_parquet(f,columns=['datetime','coin','funding_rate','binance_funding_rate'])
        d=d[d.coin.isin(lc.LARGECAP)]
        d['funding_rate']=d.funding_rate.fillna(d.binance_funding_rate)
        frames.append(d[['datetime','coin','funding_rate']])
    recent=pd.read_parquet(vm.DATA/'funding_1h.parquet',columns=['datetime','coin','funding_rate'])
    frames.append(recent[recent.coin.isin(lc.LARGECAP)])
    funding=pd.concat(frames)
    funding['bucket']=(funding.datetime+pd.Timedelta(hours=7)).dt.normalize()
    fs=(funding.groupby(['coin','bucket'])['funding_rate'].sum()
        .rename('funding_sum').reset_index().rename(columns={'bucket':'date'}))
    returns=returns.merge(fs,on=['coin','date'],how='left')
    returns['funding_sum']=returns.funding_sum.fillna(0)
    return returns

def simulate_beta_neutral(test,returns):
    ret_map={(r.date,r.coin):(r.ret_day,r.funding_sum) for r in returns.itertuples()}
    dates=sorted(test.date.unique()); cohorts=[{},{},{}]; prev={}; rows=[]
    for i,date in enumerate(dates):
        day=test[test.date==date]
        target=rm.target_weights(day,'score_ridge','invvol')
        beta_map=dict(zip(day.coin,day.beta90.fillna(1.0)))
        long_beta=sum(w*beta_map.get(c,1) for c,w in target.items() if w>0)/0.5
        short_beta=sum(-w*beta_map.get(c,1) for c,w in target.items() if w<0)/0.5
        # gross shares so beta exposure equal: L*long_beta = S*short_beta, L+S=1
        L=short_beta/(long_beta+short_beta) if long_beta+short_beta>0 else 0.5
        L=float(np.clip(L,0.25,0.75)); S=1-L
        scaled={c:(w*(L/0.5) if w>0 else w*(S/0.5)) for c,w in target.items()}
        if i==0: cohorts=[dict(scaled) for _ in range(3)]
        else: cohorts[i%3]=scaled
        w={}
        for cd in cohorts:
            for c,wi in cd.items(): w[c]=w.get(c,0)+wi/3
        turnover=sum(abs(w.get(c,0)-prev.get(c,0)) for c in set(w)|set(prev))
        pnl=long_pnl=short_pnl=0.0
        for coin,wi in w.items():
            ret,fund=ret_map.get((date,coin),(np.nan,0.0))
            if pd.isna(ret): ret=0.0
            leg=wi*(np.exp(ret)-1-fund); pnl+=leg
            if wi>0: long_pnl+=leg
            else: short_pnl+=leg
        rows.append(dict(date=date,pnl=pnl-turnover*rm.FRICTION,long_pnl=long_pnl,
            short_pnl=short_pnl,turnover=turnover,fee=turnover*rm.FRICTION,missing_weight=0.0))
        prev=w
    return pd.DataFrame(rows)

def main():
    df=pd.read_parquet('data_extra/long_panel_24coins.parquet')
    df=df.sort_values(['coin','date']).copy()
    mkt1=df.groupby('date')['ret_next1'].transform('median')
    df['mkt_ret1']=mkt1
    df['mkt_ret3']=df.groupby('date')['ret_next3'].transform('median')
    # trailing 90d beta, shifted so only returns before decision date
    betas=[]
    for coin,g in df.groupby('coin',sort=False):
        x=g.mkt_ret1.shift(1); y=g.ret_next1.shift(1)
        cov=(x*y).rolling(90,min_periods=45).mean()-x.rolling(90,min_periods=45).mean()*y.rolling(90,min_periods=45).mean()
        var=(x*x).rolling(90,min_periods=45).mean()-x.rolling(90,min_periods=45).mean()**2
        betas.append(pd.Series((cov/var).values,index=g.index))
    df['beta90']=pd.concat(betas).sort_index().clip(-0.5,3.0)
    print('beta90 by coin median 2024+:')
    print(df[df.date>='2024-01-01'].groupby('coin').beta90.median().sort_values().round(2).to_string())
    df['resid3']=df.ret_next3-df.beta90*df.mkt_ret3
    df['y_resid']=(df.resid3/(df.rv7*np.sqrt(3))).clip(-3,3)
    returns=build_returns(df)
    feats=rm.CORE+EXTRA
    usable=df.dropna(subset=['rv7','mom7']).copy()
    rows=[]
    for label_col,variant,neutral in [('y','original_label',False),
                                      ('y_resid','residual_label',False),
                                      ('y_resid','residual_plus_beta_neutral',True)]:
        for year in (2022,2023,2024,2025,2026):
            ts=pd.Timestamp(f'{year}-01-01')
            train=usable[(usable.date<=ts-pd.Timedelta(days=3))&usable[label_col].notna()&(usable.date>='2020-09-01')]
            test=usable[usable.date.dt.year==year].copy()
            Xtr=train[[f'{c}_z' for c in feats]].values; Xte=test[[f'{c}_z' for c in feats]].values
            mu,sd=Xtr.mean(0),Xtr.std(0); sd[sd==0]=1
            m=Ridge(alpha=10).fit((Xtr-mu)/sd,train[label_col].values)
            test['score_ridge']=m.predict((Xte-mu)/sd)
            # IC vs residual return (fair exam) and vs relative return
            ics_r=[];ics_rel=[]
            for _,g in test.dropna(subset=['resid3','rel_ret3']).groupby('date'):
                if len(g)>=10:
                    ics_r.append(g.score_ridge.corr(g.resid3,method='spearman'))
                    ics_rel.append(g.score_ridge.corr(g.rel_ret3,method='spearman'))
            daily=(simulate_beta_neutral(test,returns) if neutral
                   else rm.simulate(test,returns,'score_ridge','staggered3','invvol'))
            stats=rm.portfolio_metrics(daily)
            mkt=test.groupby('date')['ret_next1'].median().rename('mkt').reset_index()
            dd=daily.merge(mkt,on='date').dropna(subset=['mkt'])
            beta=dd.pnl.cov(dd.mkt)/dd.mkt.var(); hedged=dd.pnl-beta*dd.mkt
            rows.append(dict(variant=variant,year=year,ic_resid=np.nanmean(ics_r),
                ic_rel=np.nanmean(ics_rel),ret_pct=stats['total_return_pct'],
                sharpe=stats['sharpe'],max_dd_pct=stats['max_drawdown_pct'],beta=beta,
                hedged_ret_pct=((1+hedged).prod()-1)*100,
                long_pnl_pp=stats['long_pnl_pp'],short_pnl_pp=stats['short_pnl_pp'],
                worst_day_pct=daily.pnl.min()*100,turnover=stats['turnover_per_day']))
    out=pd.DataFrame(rows)
    print(out.round(3).to_string(index=False))
    out.to_csv('results/residual_label_metrics.csv',index=False)

if __name__=='__main__':
    main()
