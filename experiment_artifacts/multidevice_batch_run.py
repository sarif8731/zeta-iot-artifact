#!/usr/bin/env python3
"""Resumable driver for multidevice_batch.py: `train` phase pickles each per-device
ensemble to ~/state5/md_models/<dev>.pkl (skip if present); `bench` phase loads all
models and runs the interleaved multi-device benchmark. Logic identical to
FINAL_SUBMISSION/experiment_artifacts/multidevice_batch.py.

Usage: python multidevice_batch_run.py train <Device> [more...]
       python multidevice_batch_run.py bench [BATCH_SIZE] [N_SNAPSHOTS_PER_DEVICE]
"""
import glob, json, os, pickle, sys, time, tracemalloc
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import SGDOneClassSVM
from sklearn.kernel_approximation import Nystroem
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

HOME = os.path.expanduser("~"); DATA = os.path.join(HOME, "nbaiot")
ST = os.path.join(HOME, "state5"); MD = os.path.join(ST, "md_models")
os.makedirs(MD, exist_ok=True)
DEVICES = ["Danmini_Doorbell", "Ecobee_Thermostat", "Ennio_Doorbell",
           "Philips_B120N10_Baby_Monitor", "Provision_PT_737E_Security_Camera",
           "Provision_PT_838_Security_Camera", "Samsung_SNH_1011_N_Webcam",
           "SimpleHome_XCS7_1002_WHT_Security_Camera", "SimpleHome_XCS7_1003_WHT_Security_Camera"]

def scores_of(m, X):
    return np.column_stack([-m["IF"].decision_function(X), -m["OCSVM"].decision_function(X),
                            np.mean((X - m["AE"].predict(X)) ** 2, axis=1)])

def train_one(dev):
    p = os.path.join(MD, dev + ".pkl")
    if os.path.exists(p):
        print(dev, "cached", flush=True); return
    z = np.load(os.path.join(DATA, dev + ".npz")); d = {k: z[k] for k in z.files}
    rng = np.random.RandomState(42); ben = d["benign"].copy(); rng.shuffle(ben)
    Xtr = StandardScaler().fit(ben[:int(.6 * len(ben))]).transform(ben[:int(.6 * len(ben))])
    m = {"IF": IsolationForest(n_estimators=200, max_samples=1024, random_state=42, n_jobs=-1).fit(Xtr),
         "OCSVM": make_pipeline(Nystroem(gamma=0.1, n_components=100, random_state=42),
                                SGDOneClassSVM(nu=0.05, random_state=42)).fit(Xtr),
         "AE": MLPRegressor(hidden_layer_sizes=(48, 8, 48), max_iter=120, random_state=42).fit(Xtr, Xtr)}
    pickle.dump(m, open(p, "wb"))
    print(dev, "trained", flush=True)

def bench(B=4096, N_PER_DEV=20000):
    devs = DEVICES
    # memory accounting via tracemalloc (OS-level RSS tooling is unreliable in some
    # sandboxes, so we report in-process allocated bytes, attributed to models/data)
    tracemalloc.start()
    alloc0, _ = tracemalloc.get_traced_memory()
    models, held = {}, {}
    t0 = time.time()
    for dev in devs:
        z = np.load(os.path.join(DATA, dev + ".npz")); d = {k: z[k] for k in z.files}
        rng = np.random.RandomState(42); ben = d["benign"].copy(); rng.shuffle(ben)
        scaler = StandardScaler().fit(ben[:int(.6 * len(ben))])
        models[dev] = pickle.load(open(os.path.join(MD, dev + ".pkl"), "rb"))
        held[dev] = scaler.transform(ben[int(.8 * len(ben)):int(.8 * len(ben)) + N_PER_DEV])
    alloc_models, _ = tracemalloc.get_traced_memory()
    train_s = round(time.time() - t0, 1)
    serialized_MB = round(sum(os.path.getsize(os.path.join(MD, dev + ".pkl")) for dev in devs) / 1e6, 1)

    d0 = devs[0]
    Xb = held[d0][:B]
    t0 = time.time()
    for _ in range(20):
        scores_of(models[d0], Xb)
    single_ms = (time.time() - t0) / 20 * 1000

    queues = {dev: [] for dev in devs}
    t0 = time.time()
    wait_samples = 0
    # round-robin interleave at snapshot granularity: 1 arrival per device in turn,
    # so each per-device queue must accumulate a full batch while others are served
    for i in range(N_PER_DEV):
        for dev in devs:
            q = queues[dev]
            q.append(held[dev][i])
            if len(q) >= B:
                batch = np.asarray(q[:B]); del q[:B]
                wait_samples += len(q)  # snapshots still queued behind this batch
                scores_of(models[dev], batch)
    wall = time.time() - t0
    total = (N_PER_DEV // B) * B * len(devs)
    alloc_end, peak_py = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    out = {"batch_size": B, "snapshots_per_device": N_PER_DEV, "n_devices": len(devs),
           "devices": devs, "train_time_all_s": train_s,
           "single_model": {"batch_ms_mean": round(single_ms, 3),
                            "ms_per_snapshot": round(single_ms / B, 5),
                            "snapshots_per_s": int(B / (single_ms / 1000))},
           "multidevice": {"wall_s": round(wall, 2), "total_snapshots": total,
                           "ms_per_snapshot": round(wall / total * 1000, 5),
                           "snapshots_per_s": int(total / wall),
                           "queued_snapshots_total": wait_samples,
                           "models_plus_data_alloc_MB": round((alloc_models - alloc0) / 1e6, 1),
                           "serialized_MB_total": serialized_MB,
                           "replay_peak_alloc_MB": round((peak_py - alloc_models) / 1e6, 1)},
           "memory_note": "in-process allocated bytes via tracemalloc, attributed to model+data "
                          "load vs replay; per-device in-RAM ensemble ~ models_plus_data_alloc_MB/9",
           "note": "round-robin interleave; queues drain when a full batch accumulates. "
                   "Compare snapshots_per_s: single-model vs multi-device dispatch."}
    json.dump(out, open(os.path.join(ST, "multidevice_batch.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))

if sys.argv[1] == "train":
    for dev in sys.argv[2:]:
        train_one(dev)
else:
    bench(*(int(x) for x in sys.argv[2:]))
