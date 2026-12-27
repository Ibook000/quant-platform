import sys; sys.path.insert(0,'.'); sys.path.insert(0,'../volatility_model')
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import rank_model as rm
from largecap_oi_taker_variant import EXTRA
from residual_label_variant import build_returns, simulate_beta_neutral
from sklearn.linear_model import Ridge

for f in font_manager.findSystemFonts():
    if 'NotoSansCJK' in f:
        font_manager.fontManager.addfont(f)
plt.rcParams['font.family']='Noto Sans CJK SC'
plt.rcParams['axes.unicode_minus']=False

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
returns=build_returns(df)
feats=rm.CORE+EXTRA
usable=df.dropna(subset=['rv7','mom7']).copy()
series={}
for label_col,variant,neutral in [('y','旧考题',False),('y_resid','换考题',False),
                                  ('y_resid','换考题+仓位配平',True)]:
    frames=[]
    for year in (2022,2023,2024,2025,2026):
        ts=pd.Timestamp(f'{year}-01-01')
        train=usable[(usable.date<=ts-pd.Timedelta(days=3))&usable[label_col].notna()&(usable.date>='2020-09-01')]
        test=usable[usable.date.dt.year==year].copy()
        Xtr=train[[f'{c}_z' for c in feats]].values; Xte=test[[f'{c}_z' for c in feats]].values
        mu,sd=Xtr.mean(0),Xtr.std(0); sd[sd==0]=1
        m=Ridge(alpha=10).fit((Xtr-mu)/sd,train[label_col].values)
        test['score_ridge']=m.predict((Xte-mu)/sd)
        daily=(simulate_beta_neutral(test,returns) if neutral
               else rm.simulate(test,returns,'score_ridge','staggered3','invvol'))
        frames.append(daily)
    d=pd.concat(frames).sort_values('date')
    series[variant]=d.set_index('date')['pnl']
    print(variant,'total %',round(((1+d.pnl).prod()-1)*100,1),
          'maxDD %',round((((1+d.pnl).cumprod()/(1+d.pnl).cumprod().cummax())-1).min()*100,1))
pnl=pd.DataFrame(series)
mkt=df.groupby('date')['ret_next1'].median().rename('大盘(中位数币)')
btc=df[df.coin=='BTC'].set_index('date')['ret_next1'].rename('只买BTC')
pnl=pnl.join(mkt).join(btc).loc['2022-01-01':'2026-12-24']
pnl.to_csv('results/residual_daily_pnl.csv')
equity=(1+pnl.fillna(0)).cumprod()*100
dd=equity/equity.cummax()-1
yearly=pnl.groupby(pnl.index.year).apply(lambda x: ((1+x).prod()-1)*100)
yearly.to_csv('results/residual_yearly_returns.csv')
print(yearly.round(1).to_string())
# rolling beta 180d vs market
betas_roll={}
for c in ['旧考题','换考题+仓位配平']:
    x=pnl['大盘(中位数币)']; y=pnl[c]
    cov=(x*y).rolling(180).mean()-x.rolling(180).mean()*y.rolling(180).mean()
    var=(x*x).rolling(180).mean()-x.rolling(180).mean()**2
    betas_roll[c]=cov/var
betas_roll=pd.DataFrame(betas_roll)

fig,axes=plt.subplots(2,2,figsize=(16,11))
fig.suptitle('大市值选币模型：旧考题 vs 换考题（2022-2026回测，含手续费和资金费）',fontsize=17)
ax=axes[0,0]
for c,color in [('旧考题','#c0392b'),('换考题','#e67e22'),('换考题+仓位配平','#2471a3')]:
    ax.plot(equity.index,equity[c],label=f"{c}（终值{equity[c].iloc[-1]:.0f}）",color=color,lw=2)
ax.plot(equity.index,equity['只买BTC'],label=f"只买BTC（终值{equity['只买BTC'].iloc[-1]:.0f}）",color='gray',ls='--',lw=1.2)
ax.set_title('1. 100万假装交易，钱变成多少'); ax.set_ylabel('金额（起点=100）'); ax.legend(); ax.grid(alpha=.3)
ax=axes[0,1]
for c,color in [('旧考题','#c0392b'),('换考题+仓位配平','#2471a3')]:
    ax.fill_between(dd.index,dd[c]*100,0,color=color,alpha=.35,label=c)
    ax.plot(dd.index,dd[c]*100,color=color,lw=1.2)
ax.set_title('2. 从最高点最多跌多少（回撤）'); ax.set_ylabel('%'); ax.legend(); ax.grid(alpha=.3)
ax=axes[1,0]
yrs=yearly.index.astype(str); x=np.arange(len(yrs)); w=.38
ax.bar(x-w/2,yearly['旧考题'],w,label='旧考题',color='#c0392b')
ax.bar(x+w/2,yearly['换考题+仓位配平'],w,label='换考题+仓位配平',color='#2471a3')
for i,v in enumerate(yearly['旧考题']): ax.text(i-w/2,v+(1 if v>=0 else -2.5),f'{v:.0f}%',ha='center',fontsize=10)
for i,v in enumerate(yearly['换考题+仓位配平']): ax.text(i+w/2,v+(1 if v>=0 else -2.5),f'{v:.0f}%',ha='center',fontsize=10)
ax.axhline(0,color='black',lw=.8); ax.set_xticks(x,yrs)
ax.set_title('3. 每年赚多少（2022熊市，2023-2024牛市）'); ax.set_ylabel('%'); ax.legend(); ax.grid(alpha=.3,axis='y')
ax=axes[1,1]
for c,color in [('旧考题','#c0392b'),('换考题+仓位配平','#2471a3')]:
    ax.plot(betas_roll.index,betas_roll[c],label=c,color=color,lw=1.8)
ax.axhline(0,color='black',lw=.8)
ax.set_title('4. 对大盘的敏感度（越接近0越不靠赌方向，负数=看空大盘）')
ax.set_ylabel('敏感度'); ax.legend(); ax.grid(alpha=.3)
plt.tight_layout(rect=[0,0,1,.96])
plt.savefig('results/residual_chart.png',dpi=130)
print('saved results/residual_chart.png')
