#!/usr/bin/env python3
"""Chronological vs shuffled benign-split check (Reviewer 1, Major 1).
Trains the exact ZETA-IoT ensemble on Danmini_Doorbell benign traffic under
(a) the paper's shuffled 60/20/20 split and (b) a strictly chronological split,
and reports window-level false-positive rates on the held-out benign test part.
"""
import json, time
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import SGDOneClassSVM
from sklearn.kernel_approximation import Nystroem
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

W = 11
df = pd.read_csv(r"C:\Users\Arif\Desktop\IOTr Research Project\ZETA_revision\nbaiot_data\Danmini_benign.csv")
ben = df.values.astype(np.float32)
n = len(ben)
ntr, nva = int(.6 * n), int(.2 * n)

def win_med(z, w=W):
    k = len(z) // w
    return np.median(z[:k * w].reshape(k, w), axis=1)

def run(mode):
    b = ben.copy()
    if mode == "shuffled":
        rng = np.random.RandomState(42)
        rng.shuffle(b)
    # chronological: keep original capture order
    Xtr_raw, Xva_raw, Xte_raw = b[:ntr], b[ntr:ntr + nva], b[ntr + nva:]
    scaler = StandardScaler().fit(Xtr_raw)
    Xtr, Xva, Xte = (scaler.transform(a) for a in (Xtr_raw, Xva_raw, Xte_raw))
    t0 = time.time()
    m = {
        "IF": IsolationForest(n_estimators=200, max_samples=1024, random_state=42, n_jobs=-1).fit(Xtr),
        "OCSVM": make_pipeline(Nystroem(gamma=0.1, n_components=100, random_state=42),
                               SGDOneClassSVM(nu=0.05, random_state=42)).fit(Xtr),
        "AE": MLPRegressor(hidden_layer_sizes=(48, 8, 48), max_iter=120, random_state=42).fit(Xtr, Xtr),
    }
    train_s = round(time.time() - t0, 1)
    def scores(X):
        return np.column_stack([-m["IF"].decision_function(X),
                                -m["OCSVM"].decision_function(X),
                                np.mean((X - m["AE"].predict(X)) ** 2, axis=1)])
    Sva = scores(Xva)
    mu, sd = Sva.mean(0), Sva.std(0) + 1e-9
    fuse = lambda X: ((scores(X) - mu) / sd).max(1)
    zva, zte = fuse(Xva), fuse(Xte)
    wva, wte = win_med(zva), win_med(zte)
    thr_i = float(np.quantile(zva, 0.99))
    thr_w = float(np.quantile(wva, 0.99))
    return {
        "mode": mode, "n_train": len(Xtr), "n_val": len(Xva), "n_test": len(Xte),
        "train_time_s": train_s,
        "thr_instance": round(thr_i, 4), "thr_window": round(thr_w, 4),
        "fpr_instance": round(float((zte > thr_i).mean()), 4),
        "fpr_window": round(float((wte > thr_w).mean()), 4),
        "n_test_windows": len(wte),
        "val_window_score_q99": round(float(np.quantile(wva, 0.99)), 4),
        "test_window_score_median": round(float(np.median(wte)), 4),
        "test_window_score_max": round(float(np.max(wte)), 4),
    }

import sys
mode = sys.argv[1]
res = run(mode)
path = rf"C:\Users\Arif\Desktop\IOTr Research Project\ZETA_revision\chrono_check_{mode}.json"
json.dump(res, open(path, "w"), indent=1)
print(json.dumps(res, indent=1))
