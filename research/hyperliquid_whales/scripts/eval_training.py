import pandas as pd, numpy as np, json, os
BASE=os.path.expanduser('~/workspace/quant_platform_github/research/hyperliquid_whales')
df=pd.read_csv(f'{BASE}/training_set.csv',parse_dates=['date']).sort_values(['coin','date'])
for c in ['net_ratio','open_ratio']:
    df[c+'_3d']=df.groupby('coin')[c].transform(lambda s:s.rolling(3).mean())
df=df.dropna(subset=['net_ratio_3d','ret1','ret3','ret5'])
print('rows',len(df),'days',df.date.nunique(),df.date.min(),df.date.max())
res={}
for feat in ['net_ratio','open_ratio','net_ratio_3d','open_ratio_3d','n_traders']:
    res[feat]={}
    for h in [1,3,5]:
        res[feat][f'ret{h}']=round(float(df[feat].corr(df[f'ret{h}'])),4)
    print(feat,res[feat])
# per coin open_ratio_3d vs ret3
for coin,g in df.groupby('coin'):
    print(coin,len(g),'open3d-ret3 corr',round(g.open_ratio_3d.corr(g.ret3),4),'net-ret1',round(g.net_ratio.corr(g.ret1),4))
# Ridge time split
feats=['net_ratio','open_ratio','net_ratio_3d','open_ratio_3d','log_gross','n_traders']
def ridge(X,y,lam=10.0):
    Xm,Xs=X.mean(0),X.std(0)+1e-9; Xn=(X-Xm)/Xs; ym=y.mean()
    w=np.linalg.solve(Xn.T@Xn+lam*np.eye(X.shape[1]),Xn.T@(y-ym))
    return lambda X2: ym+((X2-Xm)/Xs)@w, w
for split in ['2025-07-01','2026-01-01']:
    tr=df[df.date<split]; te=df[df.date>=split]
    for h in [1,3,5]:
        pred,w=ridge(tr[feats].values,tr[f'ret{h}'].values)
        p=pred(te[feats].values); y=te[f'ret{h}'].values
        acc=(np.sign(p)==np.sign(y)).mean(); ic=np.corrcoef(p,y)[0,1]
        # sign strategy return per trade minus fee 0.03%*2
        strat=np.sign(p)*y-0.0006
        print(f'split {split} h{h} train{len(tr)} test{len(te)} acc{acc:.3f} IC{ic:.3f} strat_mean{strat.mean()*100:.3f}% win{(strat>0).mean():.3f}')
json.dump(res,open(f'{BASE}/correlation_v2.json','w'),indent=1)
