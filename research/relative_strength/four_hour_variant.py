"""4h rebalance version of residual+beta-neutral strategy.
Same 24 large caps, same 32 features (windows in calendar time, computed
every 4h), same next-72h residual label, top5/bottom5, inverse-vol,
beta-neutral gross, 18 staggered cohorts (72h hold, rotate every 4h).
Walk-forward yearly retrain 2022-2026, 3d purge. Friction 0.03%.
Decision times: every 4h Shanghai (00/04/08/12/16/20).
"""
import sys; sys.path.insert(0,'.'); sys.path.insert(0,'../volatility_model')
import glob, numpy as np, pandas as pd
import rank_model as rm, largecap_variant as lc
from largecap_oi_taker_variant import EXTRA
from sklearn.linear_model import Ridge
COINS=sorted(lc.LARGECAP); B=6  # 4h buckets per day

def load_long(series,cols):
    frames=[]
    for f in sorted(glob.glob(f'data_extra/long/{series}/*.parquet')):
        d=pd.read_parquet(f,columns=cols); frames.append(d[d.coin.isin(COINS)])
    return pd.concat(frames)
def load_recent_kline():
    frames=[]
    for f in sorted(glob.glob('../supertrend_cross_section_robustness/data/kline_1h_crypto/*.parquet')):
        if f.split('/')[-1]>='2023-11':
            d=pd.read_parquet(f,columns=['datetime','coin','open','high','low','close','volume','taker_buy_volume'])
            frames.append(d[d.coin.isin(COINS)])
    return pd.concat(frames)
def load_recent_oi():
    frames=[]
    for f in sorted(glob.glob('data_extra/oi_recent/*.parquet')):
        d=pd.read_parquet(f,columns=['datetime','coin','open_interest','top_position_ratio','account_ratio'])
        frames.append(d[d.coin.isin(COINS)])
    return pd.concat(frames)

def bucket4(dt):  # Shanghai-aligned 4h bucket start, stored as naive Shanghai time
    s=dt+pd.Timedelta(hours=8)
    return s.dt.floor('4h')

def build():
    kl_long=load_long('kline',['datetime','coin','open','high','low','close','volume','taker_buy_volume'])
    kl=pd.concat([kl_long,load_recent_kline()]).drop_duplicates(['coin','datetime']).sort_values(['coin','datetime'])
    fund_long=load_long('funding',['datetime','coin','funding_rate','binance_funding_rate'])
    fund_long['funding_rate']=fund_long.funding_rate.fillna(fund_long.binance_funding_rate)
    fund_recent=pd.read_parquet('../supertrend_cross_section_robustness/data/funding_1h.parquet')
    fund_recent=fund_recent[fund_recent.coin.isin(COINS)]
    fund=pd.concat([fund_long[['datetime','coin','funding_rate']],
                    fund_recent[['datetime','coin','funding_rate']]]).drop_duplicates(['coin','datetime'])
    oi=pd.concat([load_long('oi',['datetime','coin','open_interest','top_position_ratio','account_ratio']),
                  load_recent_oi()]).drop_duplicates(['coin','datetime'])
    print('kline',kl.shape,kl.datetime.min(),kl.datetime.max(),'fund',fund.shape,'oi',oi.shape)
    g=kl.groupby('coin',sort=False)
    prev_close=g['close'].shift(1); prev_dt=g['datetime'].shift(1)
    kl['logret']=np.where((kl.datetime-prev_dt)==pd.Timedelta(hours=1),np.log(kl.close/prev_close),np.nan)
    kl['sq']=kl.logret**2; kl['down_sq']=np.where(kl.logret<0,kl.sq,0.0)
    kl['dollar']=kl.close*kl.volume
    kl['bucket']=bucket4(kl.datetime)
    agg=kl.groupby(['coin','bucket']).agg(n_bars=('close','size'),n_ret=('logret','count'),
        var4=('sq','sum'),down_var4=('down_sq','sum'),dollar=('dollar','sum'),
        ret4=('logret','sum'),close=('close','last'),high=('high','max'),
        vol=('volume','sum'),taker=('taker_buy_volume','sum')).reset_index()
    incomplete=(agg.n_bars<3)|(agg.n_ret<3)
    for c in ['var4','down_var4','ret4']: agg.loc[incomplete,c]=np.nan
    fund['bucket']=bucket4(fund.datetime-pd.Timedelta(hours=1))  # funding at t known at t, belongs to bucket ending >=t
    fa=fund.groupby(['coin','bucket']).agg(funding_mean=('funding_rate','mean'),
        funding_abs=('funding_rate',lambda s:s.abs().mean()),
        funding_sum=('funding_rate','sum')).reset_index()
    oi['bucket']=bucket4(oi.datetime-pd.Timedelta(hours=1))
    oa=oi.groupby(['coin','bucket']).agg(oi=('open_interest','last'),
        top_pos=('top_position_ratio','last'),acct=('account_ratio','last')).reset_index()
    df=agg.merge(fa,on=['coin','bucket'],how='left').merge(oa,on=['coin','bucket'],how='left')
    times=pd.date_range(df.bucket.min(),df.bucket.max(),freq='4h')
    idx=pd.MultiIndex.from_product([COINS,times],names=['coin','bucket'])
    df=df.set_index(['coin','bucket']).reindex(idx).reset_index().sort_values(['coin','bucket']).reset_index(drop=True)
    df['funding_sum']=df.funding_sum.fillna(0)
    return df

def features(df):
    g=df.groupby('coin',sort=False)
    def roll(col,days,min_frac=0.7,agg='mean'):
        w=int(days*B); r=g[col].rolling(w,min_periods=max(1,int(w*min_frac)))
        return getattr(r,agg)().reset_index(level=0,drop=True)
    df['rv1']=np.sqrt(roll('var4',1)*B); df['rv3']=np.sqrt(roll('var4',3)*B)
    df['rv7']=np.sqrt(roll('var4',7,0.7)*B); df['rv30']=np.sqrt(roll('var4',30,0.66)*B)
    df['down_share3']=roll('down_var4',3,1.0,'sum')/roll('var4',3,1.0,'sum')
    for k in (3,7,14,30): df[f'ret{k}']=roll('ret4',k,1.0,'sum')
    df['mom1']=df.ret4/(df.rv7/np.sqrt(B))
    for k in (3,7,14,30): df[f'mom{k}']=df[f'ret{k}']/(df.rv7*np.sqrt(k))
    df['dist_high7']=df.close/roll('high',7,1.0,'max')-1
    df['drawdown30']=df.close/roll('high',30,0.66,'max')-1
    df['sma_dist7']=np.log(df.close/roll('close',7,1.0))
    df['sma_dist30']=np.log(df.close/roll('close',30,0.66))
    delta=g['close'].diff(); df['_gain']=delta.clip(lower=0); df['_loss']=-delta.clip(upper=0)
    g=df.groupby('coin',sort=False)
    ag=g['_gain'].rolling(14,min_periods=14).mean().reset_index(level=0,drop=True)
    al=g['_loss'].rolling(14,min_periods=14).mean().reset_index(level=0,drop=True)
    df['rsi14']=(100-100/(1+ag/al.replace(0,np.nan))).fillna(50)/100
    df=df.drop(columns=['_gain','_loss']); g=df.groupby('coin',sort=False)
    df['rv_ratio_3_30']=np.log(df.rv3/df.rv30)
    dollar30=roll('dollar',30,0.66)
    df['log_dollar_rel1']=np.log(roll('dollar',1,1.0)/dollar30)
    df['log_dollar_rel3']=np.log(roll('dollar',3,1.0)/dollar30)
    df['log_dollar30']=np.log(dollar30)
    df['funding_mean3']=roll('funding_mean',3,0.66)
    df['funding_change']=df.funding_mean3-roll('funding_mean',7,0.57)
    df['log_funding_abs3']=np.log(roll('funding_abs',3,0.66).clip(lower=1e-7))
    df['log_age']=np.log1p((g['var4'].transform(lambda s:s.notna().cumsum())/B).clip(upper=365))
    # BTC beta/corr 30d of 4h returns
    btc=df[df.coin=='BTC'][['bucket','ret4']].rename(columns={'ret4':'btc_ret4'})
    df=df.merge(btc,on='bucket',how='left')
    df['_xy']=df.ret4*df.btc_ret4; df['_yy']=df.btc_ret4**2; df['_xx']=df.ret4**2
    g=df.groupby('coin',sort=False)
    def roll30(col): return g[col].rolling(30*B,min_periods=20*B).mean().reset_index(level=0,drop=True)
    mx,my=roll30('ret4'),roll30('btc_ret4')
    cov=roll30('_xy')-mx*my; vy=roll30('_yy')-my**2; vx=roll30('_xx')-mx**2
    df['beta30']=cov/vy.replace(0,np.nan)
    df['corr30']=cov/np.sqrt((vx*vy).clip(lower=1e-12))
    df=df.drop(columns=['_xy','_yy','_xx','btc_ret4'])
    # extra OI/taker
    g=df.groupby('coin',sort=False)
    logoi=np.log(df.oi.clip(lower=1e-9)); df['_logoi']=logoi; g=df.groupby('coin',sort=False)
    for k in (1,3,7): df[f'oi_chg{k}']=logoi-g['_logoi'].shift(k*B)
    df['log_top_pos']=np.log(df.top_pos.clip(lower=1e-6))
    g=df.groupby('coin',sort=False)
    df['top_pos_chg3']=df.log_top_pos-g['log_top_pos'].shift(3*B)
    df['log_acct_ratio']=np.log(df.acct.clip(lower=1e-6))
    for k in (1,3,7):
        tv=g['taker'].rolling(k*B,min_periods=k*B).sum().reset_index(level=0,drop=True)
        vv=g['vol'].rolling(k*B,min_periods=k*B).sum().reset_index(level=0,drop=True)
        df[f'taker_imb{k}']=2*tv/vv.replace(0,np.nan)-1
    df['log_oi_dollar']=np.log((df.oi*df.close).clip(lower=1e-9))-df.log_dollar30-np.log(B)
    df=df.drop(columns=['_logoi'])
    # decision time = bucket end
    df['date']=df.bucket+pd.Timedelta(hours=4)
    # market context + labels
    df['mkt_ret4']=df.groupby('bucket')['ret4'].transform('median')
    mkt_rv3=df.groupby('date')['rv3'].transform('median')
    df['log_rv_rel_mkt3']=np.log(df.rv3/mkt_rv3)
    g=df.groupby('coin',sort=False)
    df['ret_next4']=g['ret4'].shift(-1)
    df['fund_next4']=g['funding_sum'].shift(-1)
    fut=pd.concat([g['ret4'].shift(-k) for k in range(1,19)],axis=1)
    df['ret_next72']=fut.sum(axis=1).where(fut.notna().all(axis=1))
    df['mkt_ret_next72']=df.groupby('date')['ret_next72'].transform('median')
    # beta90 on 4h returns vs median, lagged one bucket
    df['_mkt_lag']=df.groupby('coin',sort=False)['mkt_ret4'].shift(1)
    df['_ret_lag']=df.groupby('coin',sort=False)['ret4'].shift(1)
    df['_xy']=df._ret_lag*df._mkt_lag; df['_yy']=df._mkt_lag**2
    g=df.groupby('coin',sort=False)
    def roll90(col): return g[col].rolling(90*B,min_periods=45*B).mean().reset_index(level=0,drop=True)
    mx,my=roll90('_ret_lag'),roll90('_mkt_lag')
    cov=roll90('_xy')-mx*my; vy=roll90('_yy')-my**2
    df['beta90']=(cov/vy.replace(0,np.nan)).clip(-0.5,3.0)
    df=df.drop(columns=['_mkt_lag','_ret_lag','_xy','_yy'])
    df['y_resid']=((df.ret_next72-df.beta90*df.mkt_ret_next72)/(df.rv7*np.sqrt(3))).clip(-3,3)
    df['vol_pred']=df.rv3
    for c in rm.CORE+EXTRA:
        grp=df.groupby('date')[c]; med=grp.transform('median')
        mad=(df[c]-med).abs().groupby(df.date).transform('median')
        scale=(1.4826*mad).replace(0,np.nan).fillna(grp.transform('std')).replace(0,np.nan)
        df[f'{c}_z']=((df[c]-med)/scale).clip(-3,3).fillna(0)
    return df

def simulate(test):
    ret_map={(r.date,r.coin):(r.ret_next4,r.fund_next4) for r in test.itertuples()}
    dates=sorted(test.date.unique()); cohorts=[{} for _ in range(18)]; prev={}; rows=[]
    by_date={d:grp for d,grp in test.groupby('date')}
    for i,date in enumerate(dates):
        day=by_date[date]
        target=rm.target_weights(day,'score_ridge','invvol')
        beta_map=dict(zip(day.coin,day.beta90.fillna(1.0)))
        lb=sum(w*beta_map.get(c,1) for c,w in target.items() if w>0)/0.5
        sb=sum(-w*beta_map.get(c,1) for c,w in target.items() if w<0)/0.5
        L=float(np.clip(sb/(lb+sb),0.25,0.75)) if lb+sb>0 else 0.5; S=1-L
        scaled={c:(w*(L/0.5) if w>0 else w*(S/0.5)) for c,w in target.items()}
        if i==0: cohorts=[dict(scaled) for _ in range(18)]
        else: cohorts[i%18]=scaled
        w={}
        for cd in cohorts:
            for c,wi in cd.items(): w[c]=w.get(c,0)+wi/18
        turnover=sum(abs(w.get(c,0)-prev.get(c,0)) for c in set(w)|set(prev))
        pnl=0.0
        for coin,wi in w.items():
            ret,fund=ret_map.get((date,coin),(np.nan,0.0))
            if pd.isna(ret): ret=0.0
            pnl+=wi*(np.exp(ret)-1-(fund if pd.notna(fund) else 0.0))
        rows.append(dict(date=date,pnl=pnl-turnover*rm.FRICTION,turnover=turnover,fee=turnover*rm.FRICTION))
        prev=w
    return pd.DataFrame(rows)

def main():
    df=features(build())
    print('panel',df.shape,df.date.min(),df.date.max())
    print('extra coverage by year'); print(df.groupby(df.date.dt.year)[EXTRA].apply(lambda x:x.notna().mean().mean()).round(3).to_string())
    df.to_parquet('data_extra/four_hour_panel_24coins.parquet',index=False)
    feats=rm.CORE+EXTRA
    usable=df.dropna(subset=['rv7','mom7']).copy()
    rows=[]; all_daily=[]
    for year in (2022,2023,2024,2025,2026):
        ts=pd.Timestamp(f'{year}-01-01')
        train=usable[(usable.date<=ts-pd.Timedelta(days=3))&usable.y_resid.notna()&(usable.date>='2020-09-01')]
        test=usable[usable.date.dt.year==year].copy()
        # subsample training rows every 4th decision to limit overlap dominance? keep all, ridge fast
        Xtr=train[[f'{c}_z' for c in feats]].values; Xte=test[[f'{c}_z' for c in feats]].values
        mu,sd=Xtr.mean(0),Xtr.std(0); sd[sd==0]=1
        m=Ridge(alpha=10).fit((Xtr-mu)/sd,train.y_resid.values)
        test['score_ridge']=m.predict((Xte-mu)/sd)
        daily=simulate(test); all_daily.append(daily)
        eq=(1+daily.pnl).cumprod()
        rows.append(dict(year=year,ret_pct=(eq.iloc[-1]-1)*100,
            sharpe=daily.pnl.mean()/daily.pnl.std()*np.sqrt(365*6),
            max_dd_pct=((eq/eq.cummax())-1).min()*100,
            worst_4h_pct=daily.pnl.min()*100,
            turnover_per_day=daily.turnover.mean()*6,fee_pp=daily.fee.sum()*100))
        print(rows[-1])
    d=pd.concat(all_daily); eq=(1+d.pnl).cumprod()
    print('compounded %',round((eq.iloc[-1]-1)*100,1),'maxDD %',round(((eq/eq.cummax())-1).min()*100,1),
          'sharpe',round(d.pnl.mean()/d.pnl.std()*np.sqrt(365*6),2),'fee pp total',round(d.fee.sum()*100,1))
    pd.DataFrame(rows).to_csv('results/four_hour_metrics.csv',index=False)
    d.to_csv('results/four_hour_daily_pnl.csv',index=False)

if __name__=='__main__':
    main()
