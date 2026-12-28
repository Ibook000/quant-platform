#!/usr/bin/env python3
"""Create/update GitHub repo quant-platform and enable Pages. Uses custom.github credential.

Ledgers are computed only by GitHub Actions (.github/workflows/daily-update.yml):
paper_state.json, paper_state_supertrend.json and data.json are never uploaded
from here. Local curve updates go to strategy_curves.json, and Actions rebuilds
the strategy list in data.json from registry.json + strategy_curves.json.
"""
import base64, json, os, subprocess, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
API = os.path.expanduser("~/workspace/custom-connectors/custom.github/bin/github_api.py")
OWNER, REPO = "Ibook000", "quant-platform"
LEDGER_FILES = {"data.json", "paper_state.json", "paper_state_supertrend.json"}
# Code files whose remote copy may have been fixed by someone else; warn before overwriting.
WATCHED_PREFIXES = ("strategy/", ".github/workflows/")
SYNC_RECORD = os.path.join(HERE, ".deploy_sync.json")  # local only, not uploaded

def call(method, path, body=None):
    args = ["python3", API, method, path]
    if body is not None:
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump(body, f); args.append(f.name)
    out = subprocess.run(args, capture_output=True, text=True).stdout
    status, _, payload = out.partition("\n")
    try: data = json.loads(payload)
    except Exception: data = payload
    return int(status), data

def refresh_curves():
    """Copy the local engine's backtest curves into strategy_curves.json, if present."""
    src = os.path.join(HERE, "..", "relative_strength_model", "paper", "strategy_curves.json")
    if not os.path.exists(src):
        return
    curves = json.load(open(src))
    dst = os.path.join(HERE, "strategy_curves.json")
    if os.path.exists(dst) and json.load(open(dst)) == curves:
        return
    with open(dst, "w") as f:
        json.dump(curves, f, ensure_ascii=False, indent=1); f.write("\n")
    print("strategy_curves.json refreshed from local engine")

def remote_blob(fname):
    """(status, blob sha or None)."""
    st, cur = call("GET", f"/repos/{OWNER}/{REPO}/contents/{fname}")
    return st, (cur.get("sha") if st == 200 and isinstance(cur, dict) else None)

def upload(fname, record):
    path = os.path.join(HERE, fname)
    content = base64.b64encode(open(path, "rb").read()).decode()
    st, remote_sha = remote_blob(fname)
    watched = fname.startswith(WATCHED_PREFIXES)
    if watched and remote_sha:
        local_sha = subprocess.run(["git", "hash-object", path], capture_output=True,
                                   text=True).stdout.strip()
        synced = record.get(fname)
        if local_sha != remote_sha and synced and remote_sha != synced:
            print(f"WARNING: remote {fname} changed since the last deploy sync and differs "
                  f"from the local copy; uploading will overwrite the remote version. "
                  f"Check the remote file (git pull) before continuing.")
        elif local_sha != remote_sha and not synced:
            print(f"WARNING: remote {fname} differs from the local copy; uploading will "
                  f"overwrite the remote version. Check the remote file (git pull) first.")
    body = {"message": f"update {fname}", "content": content}
    if st == 200: body["sha"] = remote_sha
    st, res = call("PUT", f"/repos/{OWNER}/{REPO}/contents/{fname}", body)
    print(fname, st)
    if watched and st in (200, 201) and isinstance(res, dict):
        sha = (res.get("content") or {}).get("sha")
        if sha: record[fname] = sha
    return st in (200, 201)

if __name__ == "__main__":
    # build_data.py still rebuilds the local data.json for local preview; it is not uploaded.
    subprocess.run(["python3", os.path.join(HERE, "build_data.py")], check=True)
    refresh_curves()
    st, res = call("GET", f"/repos/{OWNER}/{REPO}")
    if st == 404:
        st, res = call("POST", "/user/repos", {"name": REPO, "public": True,
            "description": "量化策略广场：监督学习相对强弱策略回测与模拟盘", "auto_init": False})
        print("create repo", st)
    files = ["index.html", "README.md", "registry.json", "strategy_curves.json",
             "build_data.py", "deploy.py",
             "strategy/rank_model.py", "strategy/user_universe_variant.py",
             "strategy/largecap_oi_taker_variant.py", "strategy/paper_engine.py",
             "strategy/vol_model.py", "strategy/update_github.py", "strategy/supertrend_paper.py",
             "strategy/position_pnl.py", "strategy/sync_site_strategies.py",
             ".github/workflows/daily-update.yml",
             "strategy/binance_executor.py", ".github/workflows/trade-testnet.yml"]
    import glob as _glob
    files += ["requirements.txt", "css/style.css"] + sorted(
        os.path.relpath(p, HERE) for p in _glob.glob(os.path.join(HERE, "js", "*.js"))) + sorted(
        os.path.relpath(p, HERE) for p in _glob.glob(os.path.join(HERE, "research", "**", "*"), recursive=True)
        if os.path.isfile(p)
        # whitelist: only these research dirs go to GitHub; everything else
        # (hyperliquid_whales, btc_shortterm, future local research) stays local
        and any(d in p for d in ("/research/relative_strength/", "/research/volatility/",
                                 "/research/funding_arb/", "/research/pairs_trading/",
                                 "/research/onchain_factors/", "/research/README.md"))
        and os.path.getsize(p) < 5_000_000)
    files = [f for f in files if f not in LEDGER_FILES]  # ledgers: GitHub Actions only
    try:
        record = json.load(open(SYNC_RECORD))
    except Exception:
        record = {}
    ok = all([upload(f, record) for f in files if os.path.exists(os.path.join(HERE, f))])
    json.dump(record, open(SYNC_RECORD, "w"), indent=1)
    st, res = call("GET", f"/repos/{OWNER}/{REPO}/pages")
    if st == 404:
        st, res = call("POST", f"/repos/{OWNER}/{REPO}/pages",
                       {"source": {"branch": "main", "path": "/"}})
        print("enable pages", st, json.dumps(res)[:300])
    else:
        print("pages", st, res.get("html_url") if isinstance(res, dict) else res)
    print("OK" if ok else "FAILED", f"https://{OWNER.lower()}.github.io/{REPO}/")
