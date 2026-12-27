"""BTC 5m/15m next-bar up/down predictability + prediction-market breakeven.

Data: Binance Vision public monthly spot klines BTCUSDT 5m (2024-01..2026-11),
15m resampled from 5m. Label: next bar close > next bar open (Polymarket-style
up/down window). Features use only data up to current bar close.
Train < 2026-01-01, test 2026 (time split, no shuffling).
"""
import io, json, os, urllib.request, zipfile
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, accuracy_score
import lightgbm as lgb

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data"); os.makedirs(DATA, exist_ok=True)
COLS = ["ts","open","high","low","close","vol","close_ts","qvol","trades","taker_buy_vol","taker_buy_qvol","ignore"]

def load_5m():
    frames = []
    for y in (2024, 2025, 2026):
        for m in range(1, 13):
            if y == 2026 and m > 11: continue
            fn = os.path.join(DATA, f"BTCUSDT-5m-{y}-{m:02d}.csv")
            if not os.path.exists(fn):
                url = f"https://data.binance.vision/data/spot/monthly/klines/BTCUSDT/5m/BTCUSDT-5m-{y}-{m:02d}.zip"
                raw = urllib.request.urlopen(url, timeout=60).read()
                with zipfile.ZipFile(io.BytesIO(raw)) as z:
                    name = z.namelist()[0]
                    open(fn, "wb").write(z.read(name))
            d = pd.read_csv(fn, header=None)
            if str(d.iloc[0,0]).lower().startswith("open"):  # header row in newer files
                d = d.iloc[1:]
            d.columns = COLS[:len(d.columns)]
            frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    for c in COLS: df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["ts","close"]).drop_duplicates("ts").sort_values("ts")
    # ts may be microseconds in newer files
    df["ts"] = np.where(df["ts"] > 1e14, df["ts"]//1000, df["ts"])
    df["dt"] = pd.to_datetime(df["ts"], unit="ms", utc=True)
    return df.reset_index(drop=True)

def resample(df, rule):
    g = df.set_index("dt").resample(rule)
    out = pd.DataFrame({
        "open": g["open"].first(), "high": g["high"].max(), "low": g["low"].min(),
        "close": g["close"].last(), "vol": g["vol"].sum(), "qvol": g["qvol"].sum(),
        "trades": g["trades"].sum(), "taker_buy_vol": g["taker_buy_vol"].sum(),
    }).dropna().reset_index()
    return out

def rsi(close, n=14):
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1/n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1/n, adjust=False).mean()
    return 100 - 100/(1 + up/dn.replace(0, np.nan))

def make_features(df):
    d = df.copy()
    d["ret"] = np.log(d["close"]/d["open"])
    d["ret_cc"] = np.log(d["close"]/d["close"].shift(1))
    f = pd.DataFrame(index=d.index)
    for k in (1,2,3,6,12):
        f[f"ret_sum{k}"] = d["ret_cc"].rolling(k).sum()
    f["ret_last"] = d["ret"]
    f["rsi14"] = rsi(d["close"])
    f["rsi_dev"] = f["rsi14"] - 50
    f["vol_z"] = (np.log1p(d["vol"]) - np.log1p(d["vol"]).rolling(48).mean()) / np.log1p(d["vol"]).rolling(48).std()
    f["taker_ratio"] = d["taker_buy_vol"] / d["vol"].replace(0, np.nan)
    f["taker_ratio_6"] = d["taker_buy_vol"].rolling(6).sum() / d["vol"].rolling(6).sum()
    f["range_pct"] = (d["high"]-d["low"])/d["close"]
    f["volatility_12"] = d["ret_cc"].rolling(12).std()
    f["volatility_48"] = d["ret_cc"].rolling(48).std()
    f["dist_ma48"] = d["close"]/d["close"].rolling(48).mean() - 1
    f["body_ratio"] = (d["close"]-d["open"]).abs()/(d["high"]-d["low"]).replace(0, np.nan)
    hour = d["dt"].dt.hour + d["dt"].dt.minute/60
    f["hour_sin"] = np.sin(2*np.pi*hour/24); f["hour_cos"] = np.cos(2*np.pi*hour/24)
    y = (d["close"].shift(-1) > d["open"].shift(-1)).astype(float)
    y[d["close"].shift(-1) == d["open"].shift(-1)] = np.nan
    return f, y, d

def session_stats(df, y):
    d = df.copy(); d["up"] = y; d["absret"] = (np.log(d["close"]/d["open"])).abs()
    h = d["dt"].dt.hour  # UTC; Asia 00-08, Europe 08-13, US 13-21, late 21-24
    d["session"] = pd.cut(h, [-1,7,12,20,23], labels=["Asia(UTC0-8)","Europe(8-13)","US(13-21)","Late(21-24)"])
    return d.groupby("session", observed=True).agg(n=("up","size"), up_rate=("up","mean"),
            mean_abs_move_pct=("absret", lambda s: s.mean()*100)).round(4).to_dict("index")

def evaluate(name, df):
    f, y, d = make_features(df)
    ok = f.notna().all(axis=1) & y.notna()
    f, y, dt = f[ok], y[ok], d.loc[ok, "dt"]
    train = dt < "2026-01-01"; test = ~train
    res = {"bars": int(len(df)), "samples": int(len(y)),
           "period": [str(df["dt"].min()), str(df["dt"].max())],
           "up_rate_all": round(float(y.mean()),4),
           "up_rate_test2026": round(float(y[test].mean()),4),
           "sessions": session_stats(d, y)}
    # continuation baseline on test: predict same direction as current bar
    cur_up = (d["close"] > d["open"])[ok]
    res["continuation_acc_test"] = round(float((cur_up[test].astype(float) == y[test]).mean()),4)
    res["reversal_acc_test"] = round(1-res["continuation_acc_test"],4)
    res["always_up_acc_test"] = res["up_rate_test2026"]
    # single feature AUC on test
    aucs = {}
    for c in f.columns:
        try: aucs[c] = round(float(roc_auc_score(y[test], f.loc[test, c])),4)
        except Exception: pass
    res["single_feature_auc_test"] = dict(sorted(aucs.items(), key=lambda kv: -abs(kv[1]-.5)))
    models = {
        "logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=0.1)),
        "lightgbm": lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=15,
                                       min_child_samples=200, reg_lambda=5, subsample=0.8,
                                       colsample_bytree=0.8, verbose=-1),
    }
    res["models"] = {}
    for mn, model in models.items():
        model.fit(f[train], y[train])
        p = model.predict_proba(f[test])[:,1]
        pred = (p > .5).astype(float)
        # calibration bins
        bins = pd.cut(p, [0,.45,.48,.5,.52,.55,1])
        cal = pd.DataFrame({"bin": bins, "y": y[test].values}).groupby("bin", observed=True)["y"].agg(["mean","size"])
        # selective: only trade when |p-.5| in top decile
        conf = np.abs(p-.5); thr = np.quantile(conf, .9); sel = conf >= thr
        res["models"][mn] = {
            "acc_test": round(float(accuracy_score(y[test], pred)),4),
            "auc_test": round(float(roc_auc_score(y[test], p)),4),
            "calibration": {str(k): {"actual_up_rate": round(float(v["mean"]),4), "n": int(v["size"])} for k,v in cal.iterrows()},
            "top_decile_conf_acc": round(float(accuracy_score(y[test][sel], pred[sel])),4),
            "top_decile_n": int(sel.sum()),
        }
    # ridge regression on next return sign
    yret = np.log(d["close"].shift(-1)/d["open"].shift(-1))[ok]
    rg = make_pipeline(StandardScaler(), Ridge(alpha=10)).fit(f[train], yret[train])
    pr = rg.predict(f[test])
    res["models"]["ridge_sign"] = {"acc_test": round(float(((pr>0).astype(float)==y[test]).mean()),4),
                                   "auc_test": round(float(roc_auc_score(y[test], pr)),4)}
    return res

if __name__ == "__main__":
    df5 = load_5m()
    df15 = resample(df5, "15min")
    out = {"5m": evaluate("5m", df5), "15m": evaluate("15m", df15)}
    # breakeven: buy at price q (incl. spread/fees), win pays 1 -> need acc > q
    out["breakeven"] = {f"buy_price_{q}": {"need_win_rate": q, "ev_per_dollar_at_51pct": round(0.51/q-1,4),
                        "ev_per_dollar_at_52pct": round(0.52/q-1,4), "ev_per_dollar_at_55pct": round(0.55/q-1,4)}
                        for q in (0.50,0.51,0.52,0.53,0.55)}
    json.dump(out, open(os.path.join(HERE,"results.json"),"w"), indent=2, ensure_ascii=False, default=str)
    print(json.dumps(out, indent=2, ensure_ascii=False, default=str))
