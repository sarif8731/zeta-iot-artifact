"""Build per-device npz files from the public N-BaIoT feature release (NBaIoT_data.mat,
Zenodo 3673877, min-max scaled benign + Mirai captures) following the paper's subsample
protocol: benign seeded random choice <=15k (prep_npz.py), attack systematic stride <=15k
(extract_rars.py). Output: ~/nbaiot/<Device>.npz with keys 'benign' and 'mirai'.
"""
import os
import numpy as np
from scipy.io import loadmat

MAT = r"C:\Users\Arif\Desktop\IOTr Research Project\ZETA_revision\nbaiot_data\NBaIoT_data.mat"
OUT = os.path.expanduser(r"~/nbaiot")
os.makedirs(OUT, exist_ok=True)
CAP = 15000

DEVICES = ["Danmini_Doorbell", "Ecobee_Thermostat", "Ennio_Doorbell",
           "Philips_B120N10_Baby_Monitor", "Provision_PT_737E_Security_Camera",
           "Provision_PT_838_Security_Camera", "Samsung_SNH_1011_N_Webcam",
           "SimpleHome_XCS7_1002_WHT_Security_Camera", "SimpleHome_XCS7_1003_WHT_Security_Camera"]

mat = loadmat(MAT)
normal = [np.asarray(c, dtype=np.float32) for c in mat["normal_data"].ravel()]
attack = [np.asarray(c, dtype=np.float32) for c in mat["attack_data"].ravel()]

rng = np.random.RandomState(42)  # shared across devices, mirrors prep_npz.py
for i, dev in enumerate(DEVICES):
    arrs = {}
    ben = normal[i]
    if len(ben) > CAP:
        ben = ben[rng.choice(len(ben), CAP, replace=False)]
    arrs["benign"] = ben
    atk = attack[i]
    if atk.size:
        if len(atk) > CAP:  # systematic stride, mirrors extract_rars.py
            step = len(atk) / CAP
            atk = atk[np.floor(np.arange(CAP) * step).astype(int)]
        arrs["mirai"] = atk
    path = os.path.join(OUT, dev + ".npz")
    np.savez_compressed(path, **arrs)
    print(dev, {k: v.shape for k, v in arrs.items()}, flush=True)
print("NPZ DONE")
