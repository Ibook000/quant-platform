"""Add Crypto Fear & Greed Index (alternative.me) to residual+beta-neutral model.
Timing: decision Shanghai date D 00:00 uses FNG dated D-1 (UTC), known then.
Two pre-stated uses, tested separately and combined:
 A) interaction features in training: fng level/change x coin beta/crowding/momentum
    (FNG alone is same for all coins, cannot affect ranking).
 B) gross exposure scaling: exposure = 1.25 - 0.005*fng (fear 0 -> 1.25x,
    neutral 50 -> 1.0x, greed 100 -> 0.75x), beta neutrality preserved.
"""
import sys; sys.path.insert(0,'.'); sys.path.insert(0,'../volatility_model')
import json, numpy as np, pandas as pd
import rank_model as rm
from largecap_oi_taker_variant import EXTRA
from residual_label_variant import build_returns
from sklearn.linear_model import Ridge

def load_fng():
    d=json.load(open('data_extra/fear_greed.json'))['data']
    f=pd.DataFrame(d)
    f['fng_date']=pd.to_datetime(f.timestamp.astype(int),unit='s').dt.normalize()
    f['fng']=f.value.astype(float)
    f=f.sort_values('fng_date')[['fng_date','fng']]
    f['fng_chg7']=f.fng-f.fng.shift(7)
    f['date']=f.fng_date+pd.Timedelta(days=1)  # decision date using prior day value
    return f[['date','fng','fng_chg7']]

def simulate(test,returns,exposure_map=None):
    ret_map={(r.date,r.coin):(r.ret_day,r.funding_sum) for r in returns.itertuples()}
    dates=sorted(test.date.unique()); cohorts=[{},{},{}]; prev={}; rows=[]
    for i,date in enumerate(dates):
        day=test[test.date==date]
        target=rm.target_weights(day,'score_ridge','invvol')
        beta_map=dict(zip(day.coin,day.beta90.fillna(1.0)))
        long_beta=sum(w*beta_map.get(c,1) for c,w in target.items() if w>0)/0.5
        short_beta=sum(-w*beta_map.get(c,1) for c,w in target.items() if w<0)/0.5
        L=short_beta/(long_beta+short_beta) if long_beta+short_beta>0 else 0.5
        L=float(np.clip(L,0.25,0.75)); S=1-L
        exp=1.0 if exposure_map is None else exposure_map.get(date,1.0)
        scaled={c:(w*(L/0.5)*exp if w>0 else w*(S/0.5)*exp) for c,w in target.items()}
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
    df=pd.read_parquet('data_extra/long_panel_24coins.parquet').sort_values(['coin','date']).copy()
    df['mkt_ret1']=df.groupby('date')['ret_next1'].transform('median')
    df['mkt_ret3']=df.groupby('date')['ret_next3'].transform('median')
    betas=[]
    for coin,g in df.groupby('coin',sort=False):
        x=g.mkt_ret1.shift(1); y=g.ret_next1.shift(1)
        cov=(x*y).rolling(90,min_periods=45).mean()-x.rolling(90,min_periods=45).mean()*y.rolling(90,min_periods=45).mean()
        var=(x*x).rolling(90,min_periods=45).mean()-x.rolling(90,min_periods=45).mean()**2
        betas.append(pd.Series((cov/var).values,index=g.index))
    df['beta90']=pd.concat(betas).sort_index().clip(-0.5,3.0)
    df['resid3']=df.ret_next3-df.beta90*df.mkt_ret3
    df['y_resid']=(df.resid3/(df.rv7*np.sqrt(3))).clip(-3,3)
    fng=load_fng()
    print('fng range',fng.date.min(),fng.date.max(),'latest',fng.tail(3).values.tolist())
    df=df.merge(fng,on='date',how='left')
    print('fng coverage',df.fng.notna().mean())
    fng_c=(df.fng-50)/50
    df['fng_x_beta_z']=(fng_c*(df.beta90-1)).clip(-2,2).fillna(0)
    df['fng_x_crowd_z']=(fng_c*df.log_acct_ratio_z).clip(-3,3).fillna(0)
    df['fng_x_mom_z']=(fng_c*df.mom7_z).clip(-3,3).fillna(0)
    df['fngchg_x_beta_z']=((df.fng_chg7/50)*(df.beta90-1)).clip(-2,2).fillna(0)
    FNG=['fng_x_beta','fng_x_crowd','fng_x_mom','fngchg_x_beta']
    exposure={r.date: float(np.clip(1.25-0.005*r.fng,0.75,1.25)) for r in fng.itertuples() if pd.notna(r.fng)}
    returns=build_returns(df)
    usable=df.dropna(subset=['rv7','mom7']).copy()
    rows=[]
    for variant,use_fng_feats,use_exposure in [
            ('residual_neutral',False,False),
            ('plus_fng_features',True,False),
            ('plus_fng_exposure',False,True),
            ('plus_both',True,True)]:
        feats=rm.CORE+EXTRA+(FNG if use_fng_feats else [])
        for year in (2022,2023,2024,2025,2026):
            ts=pd.Timestamp(f'{year}-01-01')
            train=usable[(usable.date<=ts-pd.Timedelta(days=3))&usable.y_resid.notna()&(usable.date>='2020-09-01')]
            test=usable[usable.date.dt.year==year].copy()
            Xtr=train[[f'{c}_z' for c in feats]].values; Xte=test[[f'{c}_z' for c in feats]].values
            mu,sd=Xtr.mean(0),Xtr.std(0); sd[sd==0]=1
            m=Ridge(alpha=10).fit((Xtr-mu)/sd,train.y_resid.values)
            test['score_ridge']=m.predict((Xte-mu)/sd)
            if use_fng_feats:
                coef=pd.Series(m.coef_,index=feats)
                print(variant,year,'fng coefs',coef[FNG].round(3).to_dict())
            daily=simulate(test,returns,exposure if use_exposure else None)
            stats=rm.portfolio_metrics(daily)
            mkt=test.groupby('date')['ret_next1'].median().rename('mkt').reset_index()
            dd=daily.merge(mkt,on='date').dropna(subset=['mkt'])
            beta=dd.pnl.cov(dd.mkt)/dd.mkt.var()
            rows.append(dict(variant=variant,year=year,ret_pct=stats['total_return_pct'],
                sharpe=stats['sharpe'],max_dd_pct=stats['max_drawdown_pct'],beta=beta,
                worst_day_pct=daily.pnl.min()*100,turnover=stats['turnover_per_day']))
    out=pd.DataFrame(rows)
    print(out.round(3).to_string(index=False))
    for v,g in out.groupby('variant'):
        print(v,'compounded %',round((np.prod(1+g.ret_pct/100)-1)*100,1))
    out.to_csv('results/fear_greed_metrics.csv',index=False)

if __name__=='__main__':
    main()
