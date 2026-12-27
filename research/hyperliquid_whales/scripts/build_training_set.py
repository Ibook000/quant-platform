import subprocess, json, csv, os, time, datetime
from collections import defaultdict
BASE=os.path.expanduser('~/workspace/quant_platform_github/research/hyperliquid_whales')
def post(payload):
    for a in range(8):
        r=subprocess.run(['curl','-s','--max-time','60','-X','POST','https://api.hyperliquid.xyz/info','-H','Content-Type: application/json','-d',json.dumps(payload)],capture_output=True,text=True)
        try:
            d=json.loads(r.stdout)
            if d is not None: return d
        except Exception: pass
        time.sleep(min(5*2**a,60))
    return None
# prices daily
prices={}
for coin in ['BTC','ETH','HYPE','SOL']:
    d=post({'type':'candleSnapshot','req':{'coin':coin,'interval':'1d','startTime':1704067200000,'endTime':int(time.time()*1000)}})
    prices[coin]={datetime.datetime.fromtimestamp(c['t']/1000,datetime.timezone.utc).date().isoformat():float(c['c']) for c in d}
    print(coin,len(prices[coin]),min(prices[coin]),max(prices[coin])); time.sleep(1)
json.dump(prices,open(f'{BASE}/prices_daily.json','w'))
# aggregate fills A tier
rows=[r for r in csv.DictReader(open(f'{BASE}/human_traders_v2.csv')) if r['tier'].startswith('A')]
# per coin per day: net buy usd (side B +, A -), open net (Open Long +, Open Short -), gross, n traders
agg=defaultdict(lambda: dict(net=0.0,open_net=0.0,gross=0.0,traders=set(),fills=0))
coverage=[]
for r in rows:
    p=f"{BASE}/fills/{r['address']}.json"
    if not os.path.exists(p): continue
    fills=json.load(open(p))
    rp=f"{BASE}/fills/{r['address']}_recent.json"
    if os.path.exists(rp):
        seen={f.get('tid') for f in fills}
        fills+= [f for f in json.load(open(rp)) if f.get('tid') not in seen]
    if fills:
        coverage.append((r['address'],len(fills),
          datetime.datetime.fromtimestamp(min(f['time'] for f in fills)/1000).date().isoformat(),
          datetime.datetime.fromtimestamp(max(f['time'] for f in fills)/1000).date().isoformat()))
    for f in fills:
        coin=f['coin']
        if coin.startswith('@') or ':' in coin: continue
        day=datetime.datetime.fromtimestamp(f['time']/1000,datetime.timezone.utc).date().isoformat()
        usd=float(f['px'])*float(f['sz'])
        a=agg[(coin,day)]; a['gross']+=usd; a['fills']+=1; a['traders'].add(r['address'])
        a['net']+= usd if f['side']=='B' else -usd
        if f['dir']=='Open Long': a['open_net']+=usd
        elif f['dir']=='Open Short': a['open_net']-=usd
with open(f'{BASE}/coverage_v2.csv','w',newline='') as fh:
    w=csv.writer(fh); w.writerow(['address','fills','start','end']); w.writerows(coverage)
print('coverage accounts',len(coverage),'total fills',sum(c[1] for c in coverage))
# training rows for coins with prices + top coins by gross
from collections import Counter
gross_coin=Counter()
for (coin,day),a in agg.items(): gross_coin[coin]+=a['gross']
print('top coins',gross_coin.most_common(12))
out=[]
for coin in ['BTC','ETH','HYPE','SOL']:
    days=sorted(prices[coin])
    for i,day in enumerate(days):
        a=agg.get((coin,day))
        if not a or a['gross']==0: continue
        row=dict(coin=coin,date=day,net_ratio=a['net']/a['gross'],open_ratio=a['open_net']/a['gross'],
                 log_gross=round(__import__('math').log10(a['gross']),3),n_traders=len(a['traders']),fills=a['fills'])
        for h in [1,3,5]:
            row[f'ret{h}']= round(prices[coin][days[i+h]]/prices[coin][day]-1,6) if i+h<len(days) else ''
        out.append(row)
with open(f'{BASE}/training_set.csv','w',newline='') as fh:
    w=csv.DictWriter(fh,fieldnames=list(out[0].keys()));w.writeheader();w.writerows(out)
from collections import Counter as C
print('train rows',len(out),C(r['coin'] for r in out))
print('date range',min(r['date'] for r in out),max(r['date'] for r in out))
