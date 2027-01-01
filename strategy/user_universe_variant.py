"""User-chosen 13-coin universe: TRX BNB ZEC HYPER BTC ETH SOL XRP UNI
DOGE SUI PEPE AAVE. Also variant with HYPE instead of HYPER.
Residual label + beta-neutral, staggered cohorts, horizon 3/5, top3/top4.
Walk-forward yearly retrain 2022-2026.
"""
import sys; sys.path.insert(0,'.'); sys.path.insert(0,'../volatility_model')
import glob, numpy as np, pandas as pd
import rank_model as rm, vol_model as vm
from largecap_oi_taker_variant import EXTRA
from sklearn.linear_model import Ridge

BASE=['TRX','BNB','ZEC','BTC','ETH','SOL','XRP','UNI','DOGE','SUI','PEPE','AAVE']

def load_filtered(series,cols,coins,root='data_extra/long'):
    frames=[]
    for f in sorted(glob.glob(f'{root}/{series}/*.parquet')):
        d=pd.read_parquet(f,columns=cols); frames.append(d[d.coin.isin(coins)])
    return pd.concat(frames) if frames else pd.DataFrame(columns=cols)
def load_recent_kline(coins):
    frames=[]
    for f in sorted(glob.glob('../supertrend_cross_section_robustness/data/kline_1h_crypto/*.parquet')):
        if f.split('/')[-1]>='2023-11':
            d=pd.read_parquet(f,columns=['datetime','coin','open','high','low','close','volume','taker_buy_volume'])
            frames.append(d[d.coin.isin(coins)])
    return pd.concat(frames)
def load_recent_oi(coins):
    frames=[]
    for f in sorted(glob.glob('data_extra/oi_recent/*.parquet')):
        d=pd.read_parquet(f,columns=['datetime','coin','open_interest','top_position_ratio','account_ratio'])
        frames.append(d[d.coin.isin(coins)])
    return pd.concat(frames)

def daily_from_bars(bars,funding):
    bars=bars.sort_values(['coin','datetime']).copy()
    g=bars.groupby('coin',sort=False)
    prev_close=g['close'].shift(1); prev_dt=g['datetime'].shift(1)
    bars['logret']=np.where((bars.datetime-prev_dt)==pd.Timedelta(hours=1),np.log(bars.close/prev_close),np.nan)
    bars['sq']=bars.logret**2; bars['down_sq']=np.where(bars.logret<0,bars.sq,0.0)
    bars['up_sq']=np.where(bars.logret>0,bars.sq,0.0); bars['absret']=bars.logret.abs()
    bars['park_var']=(np.log(bars.high/bars.low)**2)/(4*np.log(2))
    tr=pd.concat([bars.high-bars.low,(bars.high-prev_close).abs(),(bars.low-prev_close).abs()],axis=1).max(axis=1)
    bars['atr_pct']=tr/bars.close; bars['dollar']=bars.close*bars.volume
    alpha=1-np.exp(-np.log(2)/72)
    bars['ewma_var_h']=bars.groupby('coin',sort=False)['sq'].ewm(alpha=alpha,adjust=False,min_periods=72).mean().reset_index(level=0,drop=True)
    bars['ewma_vol']=np.sqrt(bars.ewma_var_h*24)
    bars['bucket']=(bars.datetime+pd.Timedelta(hours=8)).dt.normalize()
    daily=bars.groupby(['coin','bucket']).agg(n_bars=('close','size'),n_ret=('logret','count'),
        daily_var=('sq','sum'),down_var=('down_sq','sum'),up_var=('up_sq','sum'),
        park_var=('park_var','sum'),maxabs=('absret','max'),meanabs=('absret','mean'),
        atr_pct=('atr_pct','mean'),dollar=('dollar','sum'),day_ret=('logret','sum'),
        close=('close','last'),high=('high','max'),ewma_vol=('ewma_vol','last')).reset_index()
    incomplete=(daily.n_bars<18)|(daily.n_ret<18)
    for c in ['daily_var','down_var','up_var','park_var','day_ret']: daily.loc[incomplete,c]=np.nan
    funding=funding.copy(); funding['bucket']=(funding.datetime+pd.Timedelta(hours=7)).dt.normalize()
    funding['funding_abs']=funding.funding_rate.abs()
    fd=funding.groupby(['coin','bucket']).agg(funding_mean=('funding_rate','mean'),
        funding_abs=('funding_abs','mean'),funding_sum=('funding_rate','sum')).reset_index()
    return daily.merge(fd,on=['coin','bucket'],how='left')

def build_panel(coins, end_date='2026-12-25'):
    # end_date defaults to the backtest cutoff; paper trading passes a live end
    kl=pd.concat([load_filtered('kline',['datetime','coin','open','high','low','close','volume','taker_buy_volume'],coins),
                  load_recent_kline(coins)]).drop_duplicates(['coin','datetime'])
    fund_long=load_filtered('funding',['datetime','coin','funding_rate','binance_funding_rate'],coins)
    fund_long['funding_rate']=fund_long.funding_rate.fillna(fund_long.binance_funding_rate)
    fund_recent=pd.read_parquet('../supertrend_cross_section_robustness/data/funding_1h.parquet')
    fund_recent['coin']=fund_recent.coin.replace({'kPEPE':'PEPE'})
    fund_recent=fund_recent[fund_recent.coin.isin(coins)]
    fund_live=load_filtered('funding',['datetime','coin','funding_rate'],coins,root='data_extra/live')
    if len(fund_live): fund_live['coin']=fund_live.coin.replace({'kPEPE':'PEPE'})
    fund=pd.concat([fund_long[['datetime','coin','funding_rate']],
                    fund_recent[['datetime','coin','funding_rate']],
                    fund_live]).drop_duplicates(['coin','datetime'])
    daily=daily_from_bars(kl,fund)
    dates=pd.date_range('2020-01-01',end_date,freq='D')
    idx=pd.MultiIndex.from_product([coins,dates],names=['coin','bucket'])
    daily=daily.set_index(['coin','bucket']).reindex(idx).reset_index().sort_values(['coin','bucket']).reset_index(drop=True)
    daily=vm.add_features(daily); daily=rm.add_rank_features(daily)
    mdates=pd.date_range('2020-09-01',end_date,freq='D')
    members=pd.MultiIndex.from_product([mdates,coins],names=['date','coin']).to_frame(index=False)
    panel=vm.build_decision_panel(daily,members)
    panel['vol_pred']=panel.rv3
    # extra OI/taker daily
    oi=pd.concat([load_filtered('oi',['datetime','coin','open_interest','top_position_ratio','account_ratio'],coins),
                  load_recent_oi(coins)]).drop_duplicates(['coin','datetime'])
    oi['bucket']=(oi.datetime+pd.Timedelta(hours=7)).dt.normalize()
    oi_d=oi.groupby(['coin','bucket']).agg(oi=('open_interest','last'),
        top_pos=('top_position_ratio','last'),acct=('account_ratio','last')).reset_index()
    kl2=kl.copy(); kl2['bucket']=(kl2.datetime+pd.Timedelta(hours=8)).dt.normalize()
    kl_d=kl2.groupby(['coin','bucket']).agg(vol=('volume','sum'),taker=('taker_buy_volume','sum')).reset_index()
    d=oi_d.merge(kl_d,on=['coin','bucket'],how='outer')
    idx=pd.MultiIndex.from_product([coins,dates],names=['coin','bucket'])
    d=d.set_index(['coin','bucket']).reindex(idx).reset_index().sort_values(['coin','bucket'])
    g=d.groupby('coin',sort=False); logoi=np.log(d.oi.clip(lower=1e-9)); d['_logoi']=logoi
    g=d.groupby('coin',sort=False)
    for k in (1,3,7): d[f'oi_chg{k}']=logoi-g['_logoi'].shift(k)
    d['log_top_pos']=np.log(d.top_pos.clip(lower=1e-6)); g=d.groupby('coin',sort=False)
    d['top_pos_chg3']=d.log_top_pos-g['log_top_pos'].shift(3)
    d['log_acct_ratio']=np.log(d.acct.clip(lower=1e-6))
    for k in (1,3,7):
        tv=g['taker'].rolling(k,min_periods=k).sum().reset_index(level=0,drop=True)
        vv=g['vol'].rolling(k,min_periods=k).sum().reset_index(level=0,drop=True)
        d[f'taker_imb{k}']=2*tv/vv.replace(0,np.nan)-1
    d['date']=d.bucket+pd.Timedelta(days=1)
    panel=panel.merge(d[['date','coin','oi']+EXTRA[:-1]],on=['date','coin'],how='left')
    panel['log_oi_dollar']=np.log((panel.oi*panel.close).clip(lower=1e-9))-panel.log_dollar30
    for c in rm.CORE+EXTRA:
        grp=panel.groupby('date')[c]; med=grp.transform('median')
        mad=(panel[c]-med).abs().groupby(panel.date).transform('median')
        scale=(1.4826*mad).replace(0,np.nan).fillna(grp.transform('std')).replace(0,np.nan)
        panel[f'{c}_z']=((panel[c]-med)/scale).clip(-3,3).fillna(0)
    returns=daily[['coin','bucket','day_ret','funding_sum']].rename(columns={'bucket':'date','day_ret':'ret_day'})
    returns['funding_sum']=returns.funding_sum.fillna(0)
    return panel.sort_values(['coin','date']),returns

def prepare(df):
    df=df.copy()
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
    return df

def weights_k(day,k):
    d=day.dropna(subset=['score_ridge','vol_pred']).sort_values('score_ridge')
    if len(d)<2*k: return {}
    shorts,longs=d.head(k),d.tail(k); w={}
    for side,sign in [(longs,1),(shorts,-1)]:
        rel=(side.vol_pred.median()/side.vol_pred).clip(0.3,2.0)
        for coin,wi in zip(side.coin,0.5*rel/rel.sum()): w[coin]=sign*float(wi)
    return w

def simulate(test,ret_map,horizon,k):
    dates=sorted(test.date.unique()); cohorts=[{} for _ in range(horizon)]; prev={}; rows=[]
    by_date={d:grp for d,grp in test.groupby('date')}
    for i,date in enumerate(dates):
        day=by_date[date]; target=weights_k(day,k)
        beta_map=dict(zip(day.coin,day.beta90.fillna(1.0)))
        lb=sum(w*beta_map.get(c,1) for c,w in target.items() if w>0)/0.5 if target else 1
        sb=sum(-w*beta_map.get(c,1) for c,w in target.items() if w<0)/0.5 if target else 1
        L=float(np.clip(sb/(lb+sb),0.25,0.75)) if lb+sb>0 else 0.5; S=1-L
        scaled={c:(w*(L/0.5) if w>0 else w*(S/0.5)) for c,w in target.items()}
        if i==0: cohorts=[dict(scaled) for _ in range(horizon)]
        else: cohorts[i%horizon]=scaled
        w={}
        for cd in cohorts:
            for c,wi in cd.items(): w[c]=w.get(c,0)+wi/horizon
        turnover=sum(abs(w.get(c,0)-prev.get(c,0)) for c in set(w)|set(prev))
        pnl=0.0
        for c,wi in w.items():
            ret,fund=ret_map.get((date,c),(np.nan,0.0))
            pnl+=wi*(np.exp(ret if pd.notna(ret) else 0)-1-fund)
        rows.append(dict(date=date,pnl=pnl-turnover*rm.FRICTION,fee=turnover*rm.FRICTION))
        prev=w
    return pd.DataFrame(rows)

def run(coins,label):
    panel,returns=build_panel(coins); df=prepare(panel)
    print(label,'coins/day by year')
    cnt=df.dropna(subset=['close']).groupby([df.date.dt.year,'date']).coin.nunique()
    print(cnt.groupby(level=0).median().to_string())
    ret_map={(r.date,r.coin):(r.ret_day,r.funding_sum) for r in returns.itertuples()}
    feats=rm.CORE+EXTRA; usable=df.dropna(subset=['rv7','mom7']).copy()
    for horizon in (3,5):
        tests={}
        for year in (2022,2023,2024,2025,2026):
            ts=pd.Timestamp(f'{year}-01-01')
            train=usable[(usable.date<=ts-pd.Timedelta(days=horizon))&usable[f'y{horizon}'].notna()&(usable.date>='2020-09-01')]
            test=usable[usable.date.dt.year==year].copy()
            Xtr=train[[f'{c}_z' for c in feats]].values; Xte=test[[f'{c}_z' for c in feats]].values
            mu,sd=Xtr.mean(0),Xtr.std(0); sd[sd==0]=1
            m=Ridge(alpha=10).fit((Xtr-mu)/sd,train[f'y{horizon}'].values)
            test['score_ridge']=m.predict((Xte-mu)/sd); tests[year]=test
        for k in (3,4):
            yearly={}; all_d=[]
            for y in tests:
                d=simulate(tests[y],ret_map,horizon,k); all_d.append(d)
                yearly[y]=round(((1+d.pnl).prod()-1)*100,1)
            d=pd.concat(all_d); eq=(1+d.pnl).cumprod()
            print(f'{label} horizon{horizon}d top{k}: compounded {((eq.iloc[-1]-1)*100):.1f}% '
                  f'maxDD {(((eq/eq.cummax())-1).min()*100):.1f}% sharpe {d.pnl.mean()/d.pnl.std()*np.sqrt(365):.2f} '
                  f'fees {d.fee.sum()*100:.1f}pp yearly {yearly}')
    df.to_parquet(f'data_extra/user13_panel_{label}.parquet',index=False)
    return df

if __name__=='__main__':
    run(BASE+['HYPER'],'HYPER')
    run(BASE+['HYPE'],'HYPE')
