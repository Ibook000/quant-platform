import urllib.request, json, csv, os, time
from concurrent.futures import ThreadPoolExecutor, as_completed
BASE=os.path.expanduser('~/workspace/quant_platform_github/research/hyperliquid_whales')
rows=list(csv.DictReader(open(f'{BASE}/human_traders_v2.csv')))
addrs=[r['address'] for r in rows]
def post(payload):
    for attempt in range(8):
        try:
            req=urllib.request.Request('https://api.hyperliquid.xyz/info',data=json.dumps(payload).encode(),
                headers={'Content-Type':'application/json','User-Agent':'Mozilla/5.0'})
            with urllib.request.urlopen(req,timeout=60) as r: return json.load(r)
        except Exception:
            time.sleep(min(3*2**attempt,60))
    return None
def fetch(addr):
    out=f'{BASE}/fills/{addr}.json'
    if os.path.exists(out) and os.path.getsize(out)>10: return addr,'cached'
    fills=[]; start=1672531200000; end=int(time.time()*1000); seen=set()
    for page in range(6):
        data=post({'type':'userFillsByTime','user':addr,'startTime':start,'endTime':end})
        if data is None: return addr,'FAILED'
        if not data: break
        for f in data:
            if f.get('tid') not in seen: seen.add(f.get('tid')); fills.append(f)
        if len(data)<2000: break
        start=max(f['time'] for f in data)+1
        time.sleep(0.3)
    fills.sort(key=lambda f:f['time'])
    if fills: json.dump(fills,open(out,'w'))
    pf=post({'type':'portfolio','user':addr})
    if pf: json.dump(pf,open(f'{BASE}/fills/{addr}_portfolio.json','w'))
    return addr,len(fills)
os.makedirs(f'{BASE}/fills',exist_ok=True)
# clean empty caches
for fn in os.listdir(f'{BASE}/fills'):
    p=f'{BASE}/fills/{fn}'
    if os.path.getsize(p)<=10: os.remove(p)
n=0
with ThreadPoolExecutor(max_workers=3) as ex:
    for fut in as_completed([ex.submit(fetch,a) for a in addrs]):
        n+=1; print(n,fut.result(),flush=True)
print('DONE',n)
