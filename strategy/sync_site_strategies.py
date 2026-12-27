#!/usr/bin/env python3
"""Refresh the strategy list inside data.json from registry.json + strategy_curves.json.

The site reads strategy names, stats and backtest curves from data.json.
Those used to reach the repo only because the local deploy.py uploaded a
data.json built by build_data.py. deploy.py no longer uploads data.json (the
ledgers are computed only by GitHub Actions), so Actions runs this first and
rebuilds the `strategies` section itself.

Only `strategies` and `paper_strategy_id` are rewritten. The paper sections
(`paper`, `papers`), `btc_daily` and `updated_at` are left untouched, so the
ledgers are never affected. Curves come from strategy_curves.json; a strategy
without an entry there keeps the curve already in data.json.
"""
import json, os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def annual_return(total):
    if total is None or total <= -100:
        return None
    return round(((1 + total / 100) ** 0.2 - 1) * 100, 1)


def main():
    data_path = os.path.join(ROOT, "data.json")
    data = json.load(open(data_path))
    reg = json.load(open(os.path.join(ROOT, "registry.json")))
    curves_path = os.path.join(ROOT, "strategy_curves.json")
    curves = json.load(open(curves_path)) if os.path.exists(curves_path) else {}
    old = {s["id"]: s for s in data.get("strategies", [])}

    strategies = []
    for s in reg["strategies"]:
        s = dict(s)
        s["curve"] = curves.get(s["id"], old.get(s["id"], {}).get("curve", []))
        s["annual"] = annual_return(s.get("total"))
        strategies.append(s)

    new_id = reg.get("paper_strategy_id", data.get("paper_strategy_id"))
    if strategies == data.get("strategies") and new_id == data.get("paper_strategy_id"):
        print("strategies unchanged")
        return
    data["strategies"] = strategies
    data["paper_strategy_id"] = new_id
    json.dump(data, open(data_path, "w"), ensure_ascii=False)
    print("strategies refreshed from registry.json:", len(strategies))


if __name__ == "__main__":
    main()
