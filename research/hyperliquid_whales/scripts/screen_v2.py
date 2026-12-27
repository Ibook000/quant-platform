import urllib.request, json, csv, os, time
from concurrent.futures import ThreadPoolExecutor, as_completed
BASE=os.path.expanduser('~/workspace/quant_platform_github/research/hyperliquid_whales')
cands=list(csv.DictReader(open(f'{BASE}/candidates_v2.csv')))
cands=[c for c in cands if float(c['turnover_7d'])<2][:700]
out_path=f'{BASE}/screen_v2_raw.json'
done=json.load(open(out_path)) if os.path.exists(out_path) else {}
def fetch(addr):
    for attempt in range(6):
        try:
            req=urllib.request.Request('https://api.hyperliquid.xyz/info',
                data=json.dumps({'type':'clearinghouseState','user':addr}).encode(),
                headers={'Content-Type':'application/json','User-Agent':'Mozilla/5.0'})
            with urllib.request.urlopen(req,timeout=30) as r: st=json.load(r)
            poss=[]
            for ap in st.get('assetPositions',[]):
                p=ap['position']; szi=float(p['szi'])
                if szi==0: continue
                poss.append(dict(coin=p['coin'],szi=szi,value=float(p['positionValue']),
                    entry=float(p['entryPx']) if p.get('entryPx') else None,
                    upnl=float(p.get('unrealizedPnl',0)),lev=p.get('leverage',{}).get('value')))
            return addr,poss
        except Exception as e:
            time.sleep(min(2**attempt,20))
    return addr,None
todo=[c['address'] for c in cands if c['address'] not in done]
print('todo',len(todo),'already',len(done),flush=True)
n=0
with ThreadPoolExecutor(max_workers=5) as ex:
    for fut in as_completed([ex.submit(fetch,a) for a in todo]):
        addr,poss=fut.result(); n+=1
        if poss is not None: done[addr]=poss
        if n%50==0:
            json.dump(done,open(out_path,'w')); print(n,'/',len(todo),'saved',len(done),flush=True)
json.dump(done,open(out_path,'w'))
print('FINISH',len(done))
