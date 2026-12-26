"""Per-position floating PnL for paper accounts.

Position `price` in the engines is the decision-day close the position was
sized at, so it serves as the entry (rebalance) price. Floating PnL is
marked against the latest Binance spot price:

    qty      = amount / entry_price          (signed: short is negative)
    pnl_usd  = qty * (current - entry)       (short gains when price falls)
    pnl_pct  = sign * (current / entry - 1) * 100

Daily PnL is settled into equity by the engines at each rebalance, so this
floating figure is only since the last rebalance and never double-counts
settled PnL. Display-only: no trading logic or ledger values change.
"""
import json, urllib.parse, urllib.request
from datetime import datetime
from zoneinfo import ZoneInfo

TICKER = "https://data-api.binance.vision/api/v3/ticker/price"


def fetch_prices(coins):
    """Latest USDT spot prices for coins; {} on any failure (display only)."""
    coins = sorted({c for c in coins if c})
    if not coins:
        return {}
    symbols = json.dumps([c + "USDT" for c in coins], separators=(",", ":"))
    url = TICKER + "?symbols=" + urllib.parse.quote(symbols)
    try:
        with urllib.request.urlopen(url, timeout=20) as r:
            rows = json.load(r)
        return {row["symbol"][:-4]: float(row["price"]) for row in rows}
    except Exception as e:
        print("position_pnl: price fetch failed:", e)
        return {}


def enrich_positions(positions, prices=None):
    """Add entry/current price, qty and floating PnL to each position."""
    if prices is None:
        prices = fetch_prices([p.get("coin") for p in positions])
    out = []
    for p in positions:
        p = dict(p)
        entry = p.get("entry_price") or p.get("price")
        current = prices.get(p.get("coin"))
        p["entry_price"] = entry
        p["current_price"] = current
        if entry and current:
            qty = p["amount"] / entry
            pnl = qty * (current - entry)
            p["qty"] = round(qty, 8)
            p["pnl_usd"] = round(pnl, 2)
            p["pnl_pct"] = round((1 if p["amount"] >= 0 else -1)
                                 * (current / entry - 1) * 100, 2)
            p["value_usd"] = round(p["amount"] + pnl, 2)
        else:
            p["qty"] = p["pnl_usd"] = p["pnl_pct"] = p["value_usd"] = None
        out.append(p)
    return out


def enrich_paper(dash, prices=None):
    """Enrich one paper account dict in place; returns it."""
    if not dash or not dash.get("positions"):
        return dash
    dash["positions"] = enrich_positions(dash["positions"], prices)
    pnls = [p["pnl_usd"] for p in dash["positions"] if p["pnl_usd"] is not None]
    dash["floating_pnl_usd"] = round(sum(pnls), 2) if pnls else None
    dash["price_updated_at"] = datetime.now(ZoneInfo("Asia/Shanghai")).strftime(
        "%Y-%m-%d %H:%M")
    return dash
