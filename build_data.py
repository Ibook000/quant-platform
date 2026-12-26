#!/usr/bin/env python3
"""Build data.json for GitHub Pages quant platform.

Add a strategy: append an entry to registry.json (id/name/status/since/desc/
total/sharpe/maxdd/fees/yearly) and add its weekly equity curve under the same
id in ~/workspace/relative_strength_model/paper/strategy_curves.json, then run
deploy.py. No HTML changes needed.
"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "strategy"))
from position_pnl import enrich_paper, fetch_prices
BASE = os.path.expanduser("~/workspace/relative_strength_model")
curves = json.load(open(f"{BASE}/paper/strategy_curves.json"))
dash = json.load(open(f"{BASE}/paper/dashboard.json"))
reg = json.load(open(os.path.join(HERE, "registry.json")))

strategies = []
for s in reg["strategies"]:
    s = dict(s)
    s["curve"] = curves.get(s["id"], [])
    s["annual"] = round(((1 + s["total"]/100) ** 0.2 - 1) * 100, 1) if s.get("total") is not None and s["total"] > -100 else None
    strategies.append(s)

path = os.path.join(HERE, "data.json")
papers = {}; btc_daily = []
try:
    old = json.load(open(path)); papers = old.get("papers", {}); btc_daily = old.get("btc_daily", [])
except Exception:
    pass
# per-position floating PnL vs latest Binance price (entry = rebalance price)
_prices = fetch_prices([p["coin"] for p in dash.get("positions", [])] +
                       [p["coin"] for v in papers.values()
                        for p in v.get("positions", [])])
enrich_paper(dash, _prices)
for _v in papers.values():
    enrich_paper(_v, _prices)
out = {"updated_at": dash.get("updated_at"), "paper_strategy_id": reg.get("paper_strategy_id"),
       "strategies": strategies, "paper": dash, "papers": papers, "btc_daily": btc_daily}
json.dump(out, open(path, "w"), ensure_ascii=False)
print("wrote", path, os.path.getsize(path), len(strategies), "strategies")
