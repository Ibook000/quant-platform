"""Process improvements on residual+beta-neutral model:
 A yearly retrain (baseline), B monthly retrain, C alpha ensemble (3/10/30/100),
 D monthly + ensemble. Walk-forward 2022-2026.
"""
import sys; sys.path.insert(0,'.'); sys.path.insert(0,'../volatility_model')
import numpy as np, pandas as pd
import rank_model as rm
from largecap_oi_taker_variant import EXTRA
from residual_label_variant import build_returns
from fear_greed_variant import simulate
from sklearn.linear_model import Ridge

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
df['y_resid']=((df.ret_next3-df.beta90*df.mkt_ret3)/(df.rv7*np.sqrt(3))).clip(-3,3)
returns=build_returns(df)
feats=rm.CORE+EXTRA
usable=df.dropna(subset=['rv7','mom7']).copy()

def score_period(train,test,alphas):
    Xtr=train[[f'{c}_z' for c in feats]].values; Xte=test[[f'{c}_z' for c in feats]].values
    mu,sd=Xtr.mean(0),Xtr.std(0); sd[sd==0]=1
    preds=[]
    for a in alphas:
        m=Ridge(alpha=a).fit((Xtr-mu)/sd,train.y_resid.values)
        preds.append(m.predict((Xte-mu)/sd))
    return np.mean(preds,axis=0)

def run(variant,monthly,alphas):
    rows=[]; all_daily=[]
    for year in (2022,2023,2024,2025,2026):
        test_year=usable[usable.date.dt.year==year].copy()
        if monthly:
            parts=[]
            for (y,mo),test in test_year.groupby([test_year.date.dt.year,test_year.date.dt.month]):
                ts=test.date.min()
                train=usable[(usable.date<=ts-pd.Timedelta(days=3))&usable.y_resid.notna()&(usable.date>='2020-09-01')]
                test=test.copy(); test['score_ridge']=score_period(train,test,alphas)
                parts.append(test)
            test_year=pd.concat(parts)
        else:
            ts=pd.Timestamp(f'{year}-01-01')
            train=usable[(usable.date<=ts-pd.Timedelta(days=3))&usable.y_resid.notna()&(usable.date>='2020-09-01')]
            test_year['score_ridge']=score_period(train,test_year,alphas)
        daily=simulate(test_year,returns,None)
        all_daily.append(daily)
        stats=rm.portfolio_metrics(daily)
        rows.append(dict(variant=variant,year=year,ret_pct=stats['total_return_pct'],
            sharpe=stats['sharpe'],max_dd_pct=stats['max_drawdown_pct'],
            worst_day_pct=daily.pnl.min()*100,turnover=stats['turnover_per_day']))
    d=pd.concat(all_daily)
    print(variant,'compounded %',round(((1+d.pnl).prod()-1)*100,1),
          'overall maxDD %',round((((1+d.pnl).cumprod()/(1+d.pnl).cumprod().cummax())-1).min()*100,1),
          'sharpe',round(d.pnl.mean()/d.pnl.std()*np.sqrt(365),2))
    return pd.DataFrame(rows)

out=pd.concat([
    run('yearly_alpha10',False,[10]),
    run('monthly_alpha10',True,[10]),
    run('yearly_ensemble',False,[3,10,30,100]),
    run('monthly_ensemble',True,[3,10,30,100]),
])
print(out.round(2).to_string(index=False))
out.to_csv('results/retrain_ensemble_metrics.csv',index=False)
