"""Small capital: top/bottom 3,4,5,6 coins, horizon 3d and 5d."""
import sys; sys.path.insert(0,'.'); sys.path.insert(0,'../volatility_model')
import numpy as np, pandas as pd
import rank_model as rm
from largecap_oi_taker_variant import EXTRA
from residual_label_variant import build_returns
from sklearn.linear_model import Ridge

df=pd.read_parquet('data_extra/long_panel_24coins.parquet').sort_values(['coin','date']).copy()
df['mkt_ret1']=df.groupby('date')['ret_next1'].transform('median')
betas=[]
for coin,g in df.groupby('coin',sort=False):
    x=g.mkt_ret1.shift(1); y=g.ret_next1.shift(1)
    cov=(x*y).rolling(90,min_periods=45).mean()-x.rolling(90,min_periods=45).mean()*y.rolling(90,min_periods=45).mean()
    var=(x*x).rolling(90,min_periods=45).mean()-x.rolling(90,min_periods=45).mean()**2
    betas.append(pd.Series((cov/var).values,index=g.index))
df['beta90']=pd.concat(betas).sort_index().clip(-0.5,3.0)
g=df.groupby('coin',sort=False)
for k in (3,5):
    fut=pd.concat([g['ret_next1'].shift(-j) for j in range(k)],axis=1)
    df[f'ret_next{k}d']=fut.sum(axis=1).where(fut.notna().all(axis=1))
    df[f'mkt_next{k}d']=df.groupby('date')[f'ret_next{k}d'].transform('median')
    df[f'y{k}']=((df[f'ret_next{k}d']-df.beta90*df[f'mkt_next{k}d'])/(df.rv7*np.sqrt(k))).clip(-3,3)
returns=build_returns(df)
ret_map={(r.date,r.coin):(r.ret_day,r.funding_sum) for r in returns.itertuples()}
feats=rm.CORE+EXTRA; usable=df.dropna(subset=['rv7','mom7']).copy()

def weights_k(day,k):
    d=day.dropna(subset=['score_ridge']).sort_values('score_ridge')
    shorts,longs=d.head(k),d.tail(k); w={}
    for side,sign in [(longs,1),(shorts,-1)]:
        rel=(side.vol_pred.median()/side.vol_pred).clip(0.3,2.0)
        for coin,wi in zip(side.coin,0.5*rel/rel.sum()): w[coin]=sign*float(wi)
    return w

def simulate(test,horizon,k):
    dates=sorted(test.date.unique()); cohorts=[{} for _ in range(horizon)]; prev={}; rows=[]
    by_date={d:grp for d,grp in test.groupby('date')}
    for i,date in enumerate(dates):
        day=by_date[date]; target=weights_k(day,k)
        beta_map=dict(zip(day.coin,day.beta90.fillna(1.0)))
        lb=sum(w*beta_map.get(c,1) for c,w in target.items() if w>0)/0.5
        sb=sum(-w*beta_map.get(c,1) for c,w in target.items() if w<0)/0.5
        L=float(np.clip(sb/(lb+sb),0.25,0.75)) if lb+sb>0 else 0.5; S=1-L
        scaled={c:(w*(L/0.5) if w>0 else w*(S/0.5)) for c,w in target.items()}
        if i==0: cohorts=[dict(scaled) for _ in range(horizon)]
        else: cohorts[i%horizon]=scaled
        w={}
        for cd in cohorts:
            for c,wi in cd.items(): w[c]=w.get(c,0)+wi/horizon
        turnover=sum(abs(w.get(c,0)-prev.get(c,0)) for c in set(w)|set(prev))
        pnl=sum(wi*(np.exp(ret_map.get((date,c),(np.nan,0))[0] if pd.notna(ret_map.get((date,c),(np.nan,0))[0]) else 0)-1-ret_map.get((date,c),(0,0))[1]) for c,wi in w.items())
        rows.append(dict(date=date,pnl=pnl-turnover*rm.FRICTION,fee=turnover*rm.FRICTION,
                         n_pos=sum(1 for wi in w.values() if abs(wi)>0.001),
                         min_pos=min((abs(wi) for wi in w.values() if abs(wi)>0.001),default=0)))
        prev=w
    return pd.DataFrame(rows)

for horizon in (3,5):
    # train once per year, reuse scores for all k
    tests={}
    for year in (2022,2023,2024,2025,2026):
        ts=pd.Timestamp(f'{year}-01-01')
        train=usable[(usable.date<=ts-pd.Timedelta(days=horizon))&usable[f'y{horizon}'].notna()&(usable.date>='2020-09-01')]
        test=usable[usable.date.dt.year==year].copy()
        Xtr=train[[f'{c}_z' for c in feats]].values; Xte=test[[f'{c}_z' for c in feats]].values
        mu,sd=Xtr.mean(0),Xtr.std(0); sd[sd==0]=1
        m=Ridge(alpha=10).fit((Xtr-mu)/sd,train[f'y{horizon}'].values)
        test['score_ridge']=m.predict((Xte-mu)/sd); tests[year]=test
    for k in (3,4,5,6):
        d=pd.concat([simulate(tests[y],horizon,k) for y in tests])
        eq=(1+d.pnl).cumprod()
        print(f'horizon {horizon}d top{k}: compounded {((eq.iloc[-1]-1)*100):.1f}% maxDD {(((eq/eq.cummax())-1).min()*100):.1f}% '
              f'sharpe {d.pnl.mean()/d.pnl.std()*np.sqrt(365):.2f} fees {d.fee.sum()*100:.1f}pp avg positions {d.n_pos.mean():.1f}')
