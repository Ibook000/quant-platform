"""每日存真人方向型账户仓位快照（本地运行，不上传GitHub）。
用法: python3 daily_snapshot.py  # 建议 cron 每天 08:00 Asia/Shanghai
输出: snapshots/snapshot_YYYY-MM-DD.json（逐户仓位）+ snapshots/daily_net.csv 追加一行汇总
"""
import urllib.request, json, csv, os, time, datetime
BASE=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
def post(p):
    for a in range(6):
        try:
            req=urllib.request.Request('https://api.hyperliquid.xyz/info',data=json.dumps(p).encode(),headers={'Content-Type':'application/json','User-Agent':'Mozilla/5.0'})
            with urllib.request.urlopen(req,timeout=60) as r: return json.load(r)
        except Exception: time.sleep(min(5*2**a,60))
    return None
rows=list(csv.DictReader(open(f'{BASE}/human_traders_v2.csv')))
today=datetime.date.today().isoformat(); snap={}
for r in rows:
    st=post({'type':'clearinghouseState','user':r['address']})
    if not st: continue
    poss=[]
    for ap in st.get('assetPositions',[]):
        p=ap['position']
        if float(p['szi'])==0: continue
        poss.append(dict(coin=p['coin'],szi=float(p['szi']),value=float(p['positionValue']),
                         entry=float(p['entryPx']) if p.get('entryPx') else None,upnl=float(p.get('unrealizedPnl',0))))
    snap[r['address']]=poss; time.sleep(0.5)
os.makedirs(f'{BASE}/snapshots',exist_ok=True)
json.dump(snap,open(f'{BASE}/snapshots/snapshot_{today}.json','w'))
# 汇总: 每币净仓位
from collections import defaultdict
net=defaultdict(float)
for poss in snap.values():
    for p in poss: net[p['coin']]+= abs(p['value']) if p['szi']>0 else -abs(p['value'])
path=f'{BASE}/snapshots/daily_net.csv'; new=not os.path.exists(path)
with open(path,'a',newline='') as f:
    w=csv.writer(f)
    if new: w.writerow(['date','coin','net_usd','n_accounts'])
    for coin,v in sorted(net.items(),key=lambda x:-abs(x[1])): w.writerow([today,coin,round(v),len(snap)])
print(today,'accounts',len(snap),'coins',len(net))
