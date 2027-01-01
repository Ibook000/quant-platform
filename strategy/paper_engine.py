"""Paper trading engine: user 16-coin universe, $1000, 5d horizon,
top4/bottom4, beta-neutral, 5 staggered cohorts, daily decisions.
Downloads latest apilot monthly files, rebuilds panel, processes any
new decision dates, updates paper/state.json and paper/dashboard.json.
No real orders. Friction 0.03%, funding included.
"""
import sys, os, json, subprocess
BASE=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0,BASE); sys.path.insert(0,os.path.join(os.path.dirname(BASE),'volatility_model'))
os.chdir(BASE)
import numpy as np, pandas as pd
import rank_model as rm
import user_universe_variant as u
from largecap_oi_taker_variant import EXTRA
from sklearn.linear_model import Ridge

COINS=u.BASE+['HYPE','BCH','LINK','NEAR']
STATE='paper/state.json'; DASH='paper/dashboard.json'
START_EQUITY=1000.0; HORIZON=5; TOPK=4

def download_latest():
    today=pd.Timestamp.now(tz='Asia/Shanghai').tz_localize(None)
    months=[str(p) for p in pd.period_range(today-pd.DateOffset(months=1),today,freq='M')]
    targets=[('kline','../supertrend_cross_section_robustness/data/kline_1h_crypto'),
             ('oi','data_extra/oi_recent'),
             ('funding','data_extra/live/funding')]
    for series,dest in targets:
        os.makedirs(dest,exist_ok=True)
        for m in months:
            path=f'{dest}/{m}.parquet'
            url=f'https://data.alphapilot.tech/{series}/1h/crypto/{m}.parquet'
            subprocess.run(['curl','-sS','-m','180','-o',path+'.tmp',url],check=True)
            os.replace(path+'.tmp',path)
    print('downloaded months',months)

def target_for(day):
    target=u.weights_k(day,TOPK)
    beta_map=dict(zip(day.coin,day.beta90.fillna(1.0)))
    lb=sum(w*beta_map.get(c,1) for c,w in target.items() if w>0)/0.5
    sb=sum(-w*beta_map.get(c,1) for c,w in target.items() if w<0)/0.5
    L=float(np.clip(sb/(lb+sb),0.25,0.75)) if lb+sb>0 else 0.5; S=1-L
    scaled={c:(w*(L/0.5) if w>0 else w*(S/0.5)) for c,w in target.items()}
    return cap_weights(scaled,0.15),L,S

def cap_weights(scaled,cap=0.15):
    out=dict(scaled)
    for sign in (1,-1):
        side={c:w for c,w in out.items() if (w>0)==(sign>0)}
        gross=sum(abs(w) for w in side.values())
        if not side or gross==0: continue
        w={c:abs(v) for c,v in side.items()}
        for _ in range(20):
            over={c:v-cap for c,v in w.items() if v>cap}
            if not over: break
            excess=sum(over.values())
            for c in over: w[c]=cap
            under=[c for c in w if w[c]<cap]
            if not under: break
            room=sum(cap-w[c] for c in under)
            for c in under: w[c]+=excess*(cap-w[c])/room if room>0 else 0
        scale=gross/sum(w.values()) if sum(w.values())>0 else 1
        for c,v in w.items(): out[c]=sign*v*min(scale,1.0)
    return out

def main():
    download_latest()
    today=pd.Timestamp.now(tz='Asia/Shanghai').tz_localize(None).normalize()
    panel,returns=u.build_panel(COINS,end_date=str((today+pd.Timedelta(days=1)).date()))
    df=u.prepare(panel)
    ret_map={(r.date,r.coin):(r.ret_day,r.funding_sum) for r in returns.itertuples()}
    usable=df.dropna(subset=['rv7','mom7']).copy()
    # only decision dates with all 16 coins scored
    counts=usable.groupby('date').coin.nunique()
    valid_dates=sorted(d for d in counts[counts>=16].index if d<=today)
    latest=valid_dates[-1]
    if os.path.exists(STATE):
        state=json.load(open(STATE))
    else:
        state=dict(start_equity=START_EQUITY,equity=START_EQUITY,cohorts=None,
                   prev_weights={},last_decision=None,day_index=0,
                   history=[],trades=[],ranking=[],positions=[],
                   start_date=None,long_gross=None,short_gross=None)
    feats=rm.CORE+EXTRA
    todo=[d for d in valid_dates if state['last_decision'] is None or d>pd.Timestamp(state['last_decision'])]
    if state['last_decision'] is None:
        todo=[latest]  # start today, no backfill
    for date in todo:
        day=usable[usable.date==date].copy()
        train=usable[(usable.date<=date-pd.Timedelta(days=HORIZON))&usable.y5.notna()&(usable.date>='2020-09-01')]
        Xtr=train[[f'{c}_z' for c in feats]].values; Xte=day[[f'{c}_z' for c in feats]].values
        mu,sd=Xtr.mean(0),Xtr.std(0); sd[sd==0]=1
        age=(train.date.max()-train.date).dt.days.values; sw=0.5**(age/730)
        m=Ridge(alpha=10).fit((Xtr-mu)/sd,train.y5.values,sample_weight=sw)
        day['score_ridge']=m.predict((Xte-mu)/sd)
        scaled,L,S=target_for(day)
        if state['cohorts'] is None:
            state['cohorts']=[dict(scaled) for _ in range(HORIZON)]
            state['start_date']=str(date.date())
        else:
            state['cohorts'][state['day_index']%HORIZON]=scaled
        w={}
        for cd in state['cohorts']:
            for c,wi in cd.items(): w[c]=w.get(c,0)+wi/HORIZON
        prev=state['prev_weights']
        turnover=sum(abs(w.get(c,0)-prev.get(c,0)) for c in set(w)|set(prev))
        fee=turnover*rm.FRICTION
        # PnL for previous decision day is now known; settle it before fee
        pnl=None
        if state['last_decision'] is not None:
            prev_date=pd.Timestamp(state['last_decision'])
            pnl=0.0
            for c,wi in prev.items():
                ret,fund=ret_map.get((prev_date,c),(np.nan,0.0))
                pnl+=wi*(np.exp(ret if pd.notna(ret) else 0)-1-fund)
            state['equity']*= (1+pnl)
            state['history'].append(dict(date=str(prev_date.date()),pnl_pct=round(pnl*100,4),
                                         equity=round(state['equity'],2)))
        state['equity']*=(1-fee)
        trades=[dict(date=str(date.date()),coin=c,from_pct=round(prev.get(c,0)*100,2),
                     to_pct=round(w.get(c,0)*100,2),
                     amount=round((w.get(c,0)-prev.get(c,0))*state['equity'],2))
                for c in sorted(set(w)|set(prev)) if abs(w.get(c,0)-prev.get(c,0))>0.0005]
        state['trades']=(state['trades']+trades)[-200:]
        price=dict(zip(day.coin,day.close)); score=dict(zip(day.coin,day.score_ridge))
        state['positions']=[dict(coin=c,weight_pct=round(wi*100,2),
                                 amount=round(wi*state['equity'],2),
                                 side='long' if wi>0 else 'short',
                                 price=float(price.get(c,np.nan)),score=round(float(score.get(c,0)),4))
                            for c,wi in sorted(w.items(),key=lambda x:-x[1]) if abs(wi)>0.0005]
        state['ranking']=[dict(coin=r.coin,score=round(float(r.score_ridge),4),
                               beta90=round(float(r.beta90),3),price=float(r.close))
                          for r in day.sort_values('score_ridge',ascending=False).itertuples()]
        state['prev_weights']=w; state['last_decision']=str(date.date())
        state['day_index']+=1; state['long_gross']=round(L,4); state['short_gross']=round(S,4)
        state['last_fee_pct']=round(fee*100,4); state['last_turnover']=round(turnover,4)
        print(date.date(),'equity',round(state['equity'],2),'fee%',round(fee*100,3),
              'positions',len(state['positions']))
    if not state['history']:
        state['history']=[dict(date=state['start_date'],pnl_pct=0.0,equity=round(state['equity'],2))]
    json.dump(state,open(STATE,'w'),ensure_ascii=False,indent=1)
    dash=dict(updated_at=pd.Timestamp.now(tz='Asia/Shanghai').strftime('%Y-%m-%d %H:%M'),
              start_date=state['start_date'],last_decision=state['last_decision'],
              start_equity=state['start_equity'],equity=round(state['equity'],2),
              total_return_pct=round((state['equity']/state['start_equity']-1)*100,2),
              long_gross=state['long_gross'],short_gross=state['short_gross'],
              history=state['history'],positions=state['positions'],
              ranking=state['ranking'],trades=state['trades'][-50:],
              coins=COINS)
    try:
        from position_pnl import enrich_paper
        enrich_paper(dash)  # per-position floating PnL vs latest price
    except Exception as e:
        print('position pnl skipped:', e)
    json.dump(dash,open(DASH,'w'),ensure_ascii=False,indent=1)
    print(json.dumps({k:dash[k] for k in ['updated_at','last_decision','equity','total_return_pct']},ensure_ascii=False))

if __name__=='__main__':
    main()
