#!/usr/bin/env python3
"""Binance USD-M futures executor for the paper strategies.

Reads target weights from paper_state_supertrend.json (or --source model
for the 16-coin model dashboard) and reconciles exchange positions to
those weights with market orders.

Safety:
- Defaults to Binance Futures TESTNET and dry-run (no orders).
- Real orders require --execute; mainnet requires --mainnet AND
  env BINANCE_MAINNET_CONFIRM=yes.
- Keys come from env BINANCE_API_KEY / BINANCE_API_SECRET only
  (GitHub Actions secrets). Never hardcode or commit keys.
- Risk caps: per-symbol weight cap, gross cap, min notional skip.
"""
import argparse, hashlib, hmac, json, os, sys, time, urllib.parse, urllib.request

TESTNET = "https://testnet.binancefuture.com"
SYMBOL = {"PEPE": "1000PEPEUSDT"}  # Binance lists PEPE as 1000PEPE
MAINNET = "https://fapi.binance.com"


class Binance:
    def __init__(self, base, key, secret):
        self.base, self.key, self.secret = base, key, secret

    def _call(self, method, path, params=None, signed=False):
        params = dict(params or {})
        if signed:
            params["timestamp"] = int(time.time() * 1000)
            params["recvWindow"] = 10000
            qs = urllib.parse.urlencode(params)
            params["signature"] = hmac.new(
                self.secret.encode(), qs.encode(), hashlib.sha256).hexdigest()
        qs = urllib.parse.urlencode(params)
        req = urllib.request.Request(f"{self.base}{path}?{qs}", method=method)
        if self.key:
            req.add_header("X-MBX-APIKEY", self.key)
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.loads(r.read() or b"{}")
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"{method} {path} -> {e.code} {e.read().decode()[:300]}")

    def account(self):
        return self._call("GET", "/fapi/v2/account", signed=True)

    def positions(self):
        rows = self._call("GET", "/fapi/v2/positionRisk", signed=True)
        return {(r["symbol"], r.get("positionSide", "BOTH")): float(r["positionAmt"])
                for r in rows if abs(float(r["positionAmt"])) > 0}

    def hedge_mode(self):
        return bool(self._call("GET", "/fapi/v1/positionSide/dual",
                               signed=True).get("dualSidePosition"))

    def prices(self):
        rows = self._call("GET", "/fapi/v1/ticker/price")
        return {r["symbol"]: float(r["price"]) for r in rows}

    def filters(self):
        info = self._call("GET", "/fapi/v1/exchangeInfo")
        out = {}
        for s in info["symbols"]:
            f = {x["filterType"]: x for x in s["filters"]}
            out[s["symbol"]] = dict(
                step=float(f["LOT_SIZE"]["stepSize"]),
                min_qty=float(f["LOT_SIZE"]["minQty"]),
                min_notional=float(f.get("MIN_NOTIONAL", {}).get("notional", 5)))
        return out

    def order(self, symbol, side, qty, position_side=None):
        params = dict(symbol=symbol, side=side, type="MARKET", quantity=qty)
        if position_side:
            params["positionSide"] = position_side
        return self._call("POST", "/fapi/v1/order", params, signed=True)


def target_weights(source):
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if source == "supertrend":
        state = json.load(open(os.path.join(root, "paper_state_supertrend.json")))
        return dict(state["prev_weights"])
    data = json.load(open(os.path.join(root, "data.json")))
    return {p["coin"]: p["weight_pct"] / 100 for p in data["paper"]["positions"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["supertrend", "model"], default="supertrend")
    ap.add_argument("--execute", action="store_true", help="actually place orders")
    ap.add_argument("--mainnet", action="store_true")
    ap.add_argument("--capital", type=float, default=0,
                    help="USDT capital to size against (0 = account balance)")
    ap.add_argument("--max-weight", type=float, default=0.20)
    ap.add_argument("--max-gross", type=float, default=1.0)
    args = ap.parse_args()

    if args.mainnet and os.environ.get("BINANCE_MAINNET_CONFIRM") != "yes":
        sys.exit("mainnet blocked: set BINANCE_MAINNET_CONFIRM=yes to confirm")
    base = MAINNET if args.mainnet else TESTNET
    key = os.environ.get("BINANCE_API_KEY", "")
    secret = os.environ.get("BINANCE_API_SECRET", "")
    if args.execute and not (key and secret):
        sys.exit("BINANCE_API_KEY / BINANCE_API_SECRET env not set")
    bn = Binance(base, key, secret)

    weights = target_weights(args.source)
    gross = sum(abs(w) for w in weights.values())
    if gross > args.max_gross:
        scale = args.max_gross / gross
        weights = {c: w * scale for c, w in weights.items()}
    weights = {c: max(-args.max_weight, min(args.max_weight, w))
               for c, w in weights.items()}
    print("target weights:", {c: round(w, 4) for c, w in sorted(weights.items())})

    prices, filters = bn.prices(), bn.filters()
    capital = args.capital
    current = {}
    if key and secret:
        acct = bn.account()
        balance = float(acct["totalWalletBalance"])
        print(f"account balance: {balance:.2f} USDT ({'mainnet' if args.mainnet else 'testnet'})")
        if not capital:
            capital = balance
        current = bn.positions()
        print("current positions:", current)
    if not capital:
        capital = 1000.0
        print("no keys: sizing against 1000 USDT for dry-run display")

    hedge = bn.hedge_mode() if (key and secret) else False
    print("position mode:", "hedge" if hedge else "one-way")
    plan = []
    symbols = {SYMBOL.get(c, c + "USDT") for c in weights} | {s for s, _ in current}
    for sym in sorted(symbols):
        coin = next((c for c, s2 in SYMBOL.items() if s2 == sym), sym[:-4])
        price = prices.get(sym)
        if not price:
            print("skip (no price):", sym); continue
        target_qty = weights.get(coin, 0) * capital / price
        if hedge:
            cur_long = current.get((sym, "LONG"), 0.0)
            cur_short = current.get((sym, "SHORT"), 0.0)
            legs = [("LONG", max(target_qty, 0) - cur_long),
                    ("SHORT", min(target_qty, 0) - cur_short)]
        else:
            legs = [(None, target_qty - current.get((sym, "BOTH"), 0.0))]
        f = filters.get(sym, dict(step=0.001, min_qty=0.001, min_notional=5))
        for pos_side, diff in legs:
            steps = int(abs(diff) / f["step"])
            qty = round(steps * f["step"], 8)
            if qty < f["min_qty"] or qty * price < max(f["min_notional"], 50):
                continue
            plan.append((sym, "BUY" if diff > 0 else "SELL", qty, qty * price, pos_side))
    for sym, side, qty, notional, pos_side in plan:
        print(f"{'ORDER' if args.execute else 'DRY-RUN'} {side} {qty} {sym} "
              f"{pos_side or ''} (~{notional:.2f} USDT)")
        if args.execute:
            res = bn.order(sym, side, qty, pos_side)
            print("  ->", res.get("orderId"), res.get("status"))
    if not plan:
        print("already at target, nothing to do")
    if key and secret and args.execute:
        print("positions after:", bn.positions())


if __name__ == "__main__":
    main()
