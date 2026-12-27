#!/usr/bin/env python3
"""Create/update GitHub repo quant-platform and enable Pages. Uses custom.github credential."""
import base64, json, os, subprocess, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
API = os.path.expanduser("~/workspace/custom-connectors/custom.github/bin/github_api.py")
OWNER, REPO = "Ibook000", "quant-platform"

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

def sync_paper_state():
    """Local engine state is the source deploy uploads; never ship a stale copy.

    GitHub Actions advances the repo's paper_state.json on the same 08:13
    schedule. Without this sync deploy.py re-uploaded the old local
    paper_state.json and could roll the repo state back a day.
    Returns the local last_decision (or None).
    """
    local_engine = os.path.join(HERE, "..", "relative_strength_model",
                                "paper", "state.json")
    target = os.path.join(HERE, "paper_state.json")
    if not os.path.exists(local_engine):
        return None
    engine = json.load(open(local_engine))
    current = json.load(open(target)) if os.path.exists(target) else {}
    if str(engine.get("last_decision")) >= str(current.get("last_decision")):
        json.dump(engine, open(target, "w"), ensure_ascii=False, indent=1)
        print("paper_state synced from local engine:",
              engine.get("last_decision"), round(engine.get("equity", 0), 2))
    return engine.get("last_decision")

def state_stamp(state):
    """(last_decision, history length) — enough to tell which ledger is newer."""
    if not isinstance(state, dict) or not state.get("last_decision"):
        return None
    return (str(state["last_decision"]), len(state.get("history") or []))

def repo_state_stamp(fname):
    st, cur = call("GET", f"/repos/{OWNER}/{REPO}/contents/{fname}")
    if st != 200:
        return None
    try:
        return state_stamp(json.loads(base64.b64decode(cur["content"])))
    except Exception:
        return None

def local_state_stamp(fname):
    try:
        return state_stamp(json.load(open(os.path.join(HERE, fname))))
    except Exception:
        return None

def stale_files(files):
    """Drop ledger files the repo has already advanced past the local copy.

    Both paper ledgers advance in two places at 08:13 (local cron and
    GitHub Actions). Guarding only paper_state.json left the SuperTrend
    ledger exposed: if the local SuperTrend step failed while Actions
    succeeded, deploy would upload the stale local state (and data.json,
    which embeds its dashboard) over the newer repo copy. data.json is
    dropped whenever either ledger is stale locally, since it embeds both.
    """
    drop = set()
    for fname in ("paper_state.json", "paper_state_supertrend.json"):
        local, remote = local_state_stamp(fname), repo_state_stamp(fname)
        if local and remote and remote > local:
            print(f"repo {fname} {remote} newer than local {local}; "
                  f"skipping {fname} and data.json")
            drop.update((fname, "data.json"))
    return [f for f in files if f not in drop]

def upload(fname):
    content = base64.b64encode(open(os.path.join(HERE, fname), "rb").read()).decode()
    st, cur = call("GET", f"/repos/{OWNER}/{REPO}/contents/{fname}")
    body = {"message": f"update {fname}", "content": content}
    if st == 200: body["sha"] = cur["sha"]
    st, res = call("PUT", f"/repos/{OWNER}/{REPO}/contents/{fname}", body)
    print(fname, st)
    return st in (200, 201)

if __name__ == "__main__":
    subprocess.run(["python3", os.path.join(HERE, "build_data.py")], check=True)
    st, res = call("GET", f"/repos/{OWNER}/{REPO}")
    if st == 404:
        st, res = call("POST", "/user/repos", {"name": REPO, "public": True,
            "description": "量化策略广场：监督学习相对强弱策略回测与模拟盘", "auto_init": False})
        print("create repo", st)
    files = ["index.html", "data.json", "README.md", "registry.json",
             "build_data.py", "deploy.py",
             "strategy/rank_model.py", "strategy/user_universe_variant.py",
             "strategy/largecap_oi_taker_variant.py", "strategy/paper_engine.py",
             "strategy/vol_model.py", "strategy/update_github.py", "strategy/supertrend_paper.py",
             "strategy/position_pnl.py",
             "paper_state_supertrend.json",
             "paper_state.json", ".github/workflows/daily-update.yml",
             "strategy/binance_executor.py", ".github/workflows/trade-testnet.yml"]
    import glob as _glob
    files += ["requirements.txt", "css/style.css"] + sorted(
        os.path.relpath(p, HERE) for p in _glob.glob(os.path.join(HERE, "js", "*.js"))) + sorted(
        os.path.relpath(p, HERE) for p in _glob.glob(os.path.join(HERE, "research", "**", "*"), recursive=True)
        if os.path.isfile(p) and "hyperliquid_whales" not in p)  # local-only per user
    sync_paper_state()
    files = stale_files(files)
    ok = all([upload(f) for f in files])
    st, res = call("GET", f"/repos/{OWNER}/{REPO}/pages")
    if st == 404:
        st, res = call("POST", f"/repos/{OWNER}/{REPO}/pages",
                       {"source": {"branch": "main", "path": "/"}})
        print("enable pages", st, json.dumps(res)[:300])
    else:
        print("pages", st, res.get("html_url") if isinstance(res, dict) else res)
    print("OK" if ok else "FAILED", f"https://{OWNER.lower()}.github.io/{REPO}/")
