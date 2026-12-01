#!/usr/bin/env python3
"""Resumable driver for matched_fpr.py: processes ONE device per invocation, caches
per-device JSON in ~/state5/mfp_cache/, and merges the cache into matched_fpr.json when
all devices are present. Logic identical to FINAL_SUBMISSION/experiment_artifacts/matched_fpr.py.

Usage: python matched_fpr_run.py <Device> [more devices...]
       python matched_fpr_run.py --aggregate
"""
import glob, json, os, sys
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import SGDOneClassSVM
from sklearn.kernel_approximation import Nystroem
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

HOME = os.path.expanduser("~"); DATA = os.path.join(HOME, "nbaiot")
ST = os.path.join(HOME, "state5"); CACHE = os.path.join(ST, "mfp_cache")
os.makedirs(CACHE, exist_ok=True)
W = 11
BUDGETS = [0.01, 0.0145]
DEVICES = ["Danmini_Doorbell", "Ecobee_Thermostat", "Ennio_Doorbell",
           "Philips_B120N10_Baby_Monitor", "Provision_PT_737E_Security_Camera",
           "Provision_PT_838_Security_Camera", "Samsung_SNH_1011_N_Webcam",
           "SimpleHome_XCS7_1002_WHT_Security_Camera", "SimpleHome_XCS7_1003_WHT_Security_Camera"]

def win_med(z, w=W):
    k = len(z) // w
    return np.median(z[:k * w].reshape(k, w), axis=1)

def run_device(dev):
    z = np.load(os.path.join(DATA, dev + ".npz")); d = {k: z[k] for k in z.files}
    rng = np.random.RandomState(42); ben = d["benign"].copy(); rng.shuffle(ben)
    n = len(ben); ntr, nva = int(.6 * n), int(.2 * n)
    scaler = StandardScaler().fit(ben[:ntr])
    Xtr, Xva, Xte = (scaler.transform(a) for a in (ben[:ntr], ben[ntr:ntr + nva], ben[ntr + nva:]))
    m = {"IF": IsolationForest(n_estimators=200, max_samples=1024, random_state=42, n_jobs=-1).fit(Xtr),
         "OCSVM": make_pipeline(Nystroem(gamma=0.1, n_components=100, random_state=42),
                                SGDOneClassSVM(nu=0.05, random_state=42)).fit(Xtr),
         "AE": MLPRegressor(hidden_layer_sizes=(48, 8, 48), max_iter=120, random_state=42).fit(Xtr, Xtr)}
    def scores(X):
        return np.column_stack([-m["IF"].decision_function(X), -m["OCSVM"].decision_function(X),
                                np.mean((X - m["AE"].predict(X)) ** 2, axis=1)])
    Sva = scores(Xva); mu, sd = Sva.mean(0), Sva.std(0) + 1e-9
    zstd = lambda X: (scores(X) - mu) / sd
    rules = ["IF", "OCSVM", "AE", "max", "mean"]
    col = {"IF": 0, "OCSVM": 1, "AE": 2}
    wva = {r: win_med(zstd(Xva)[:, col[r]].ravel() if r in col else
                      (zstd(Xva).max(1) if r == "max" else zstd(Xva).mean(1))) for r in rules}
    wte = {r: win_med(zstd(Xte)[:, col[r]].ravel() if r in col else
                      (zstd(Xte).max(1) if r == "max" else zstd(Xte).mean(1))) for r in rules}
    atk = {r: [] for r in rules}
    for lbl, X in sorted(d.items()):
        if lbl == "benign": continue
        Z = zstd(X)
        for r in rules:
            s = Z[:, col[r]] if r in col else (Z.max(1) if r == "max" else Z.mean(1))
            atk[r].append(win_med(s))
    if not any(atk[r] for r in rules):
        print(dev, "SKIP: no attack data (benign-only device)", flush=True); return
    atk = {r: np.concatenate(v) for r, v in atk.items()}
    row = {"budgets": {}, "attack_labels": [k for k in sorted(d) if k != "benign"]}
    for b in BUDGETS:
        entry = {}
        for r in rules:
            thr = float(np.quantile(wva[r], 1 - b))
            fpr = float((wte[r] > thr).mean())
            tdr = float((atk[r] > thr).mean())
            entry[r] = {"thr": round(thr, 4), "fpr_achieved": round(fpr, 4), "tdr": round(tdr, 4)}
        thr_max = np.quantile(wva["max"], 1 - b); thr_mean = np.quantile(wva["mean"], 1 - b)
        c_max, c_mean = atk["max"] > thr_max, atk["mean"] > thr_mean
        entry["overlap"] = {"n_attack_windows": int(len(c_max)),
                            "caught_max_missed_mean": int((c_max & ~c_mean).sum()),
                            "caught_mean_missed_max": int((c_mean & ~c_max).sum()),
                            "caught_both": int((c_max & c_mean).sum()),
                            "missed_both": int((~c_max & ~c_mean).sum())}
        row["budgets"][str(b)] = entry
    json.dump(row, open(os.path.join(CACHE, dev + ".json"), "w"), indent=1)
    print(dev, json.dumps({b: {r: v["tdr"] for r, v in e.items() if r != "overlap"}
                           for b, e in row["budgets"].items()}), flush=True)

def aggregate():
    per_dev = {}
    for dev in DEVICES:
        p = os.path.join(CACHE, dev + ".json")
        if os.path.exists(p):
            per_dev[dev] = json.load(open(p))
    agg = {}
    for b in BUDGETS:
        bs = str(b); tot = {"caught_max_missed_mean": 0, "caught_mean_missed_max": 0, "n": 0}
        for dev, row in per_dev.items():
            o = row["budgets"][bs]["overlap"]
            for k in ("caught_max_missed_mean", "caught_mean_missed_max"):
                tot[k] += o[k]
            tot["n"] += o["n_attack_windows"]
        agg[bs] = {**{k: tot[k] for k in ("caught_max_missed_mean", "caught_mean_missed_max")},
                   "n_attack_windows": tot["n"],
                   "pct_caught_max_missed_mean": round(tot["caught_max_missed_mean"] / max(tot["n"], 1), 4),
                   "pct_caught_mean_missed_max": round(tot["caught_mean_missed_max"] / max(tot["n"], 1), 4)}
    out = {"protocol": "identical to matched_fpr.py; thresholds on benign validation per rule at matched window-FPR budget; TDR on all attack windows",
           "W": W, "budgets": BUDGETS,
           "data_note": "public N-BaIoT feature release (Zenodo 3673877, min-max scaled): benign subsample seeded rs=42 <=15k; Mirai systematic stride <=15k; per-device z-standardisation on validation",
           "cost_note": "max/mean fusion cost = sum of 3 component scorings + argmax/mean; components cost 1/3 of fusion",
           "per_device": per_dev, "aggregate_overlap": agg}
    json.dump(out, open(os.path.join(ST, "matched_fpr.json"), "w"), indent=1)
    print(json.dumps(agg, indent=1))

if sys.argv[1:] == ["--aggregate"]:
    aggregate()
else:
    for dev in sys.argv[1:]:
        run_device(dev)
