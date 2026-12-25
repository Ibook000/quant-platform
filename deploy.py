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
             "strategy/vol_model.py", "strategy/update_github.py",
             "paper_state.json", ".github/workflows/daily-update.yml"]
    import glob as _glob
    files += ["requirements.txt"] + sorted(
        os.path.relpath(p, HERE) for p in _glob.glob(os.path.join(HERE, "research", "**", "*"), recursive=True)
        if os.path.isfile(p))
    ok = all([upload(f) for f in files])
    st, res = call("GET", f"/repos/{OWNER}/{REPO}/pages")
    if st == 404:
        st, res = call("POST", f"/repos/{OWNER}/{REPO}/pages",
                       {"source": {"branch": "main", "path": "/"}})
        print("enable pages", st, json.dumps(res)[:300])
    else:
        print("pages", st, res.get("html_url") if isinstance(res, dict) else res)
    print("OK" if ok else "FAILED", f"https://{OWNER.lower()}.github.io/{REPO}/")
