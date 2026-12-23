"""2-D histograms of predicted against simulator values (seed 0, clean S1 test).
Reads the repo's trained checkpoints; writes CSVs only."""
import sys, csv, json, time
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
import importlib.util
spec = importlib.util.spec_from_file_location("leg", ROOT / "scripts/10_legacy_style_figures.py")
leg = importlib.util.module_from_spec(spec); spec.loader.exec_module(leg)
from s175 import data as sdata
from s175.columns import OUTPUT_COLS, FEATURE_COLS, CLASS_VALID, CLASS_ALL_NEG
from s175.metrics import clamp_physical, r2
from s175.splits import load_split
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results" / "figure_data"
torch.set_num_threads(14)
dev = torch.device("cpu")
arr, _ = sdata.load(leg.RAW, cache_dir=leg.CACHE_DIR)
X, Y = sdata.split_xy(arr); cls = sdata.feasibility(Y, strict=False)
te = load_split(leg.SPLIT_DIR, "S1_random").test
srows = np.load(ROOT / "results/evaluation/screening_rows.npy")
ins = np.zeros(len(X), bool); ins[srows] = True; te = te[~ins[te]]
print("test rows", len(te), flush=True)
run = leg.RUNS / "v3_masked_peroutput/S1_random/seed_0"
reg, ck = leg.load_component(run, "regressor", dev)
c1, k1 = leg.load_component(run, "clf1", dev); c2, k2 = leg.load_component(run, "clf2", dev)
xs, ys = leg.Scaler(ck["x_scaler"]), leg.Scaler(ck["y_scaler"])
t0 = time.time()
ysc, p1, p2 = leg.predict_all((reg, c1, c2), X, te, xs, dev, chunk=500_000)
print("inference s", round(time.time() - t0), flush=True)
yp = clamp_physical(ys.inverse(ysc)); yt = np.asarray(Y[te]); ct = cls[te]
H = {}
for i, c in enumerate(OUTPUT_COLS):
    d = (ct == CLASS_VALID) if c == "fuel" else (ct != CLASS_ALL_NEG)
    t, p = yt[d, i].astype(np.float64), yp[d, i].astype(np.float64)
    lo, hi = min(t.min(), p.min()), max(t.max(), p.max())
    h, ex, ey = np.histogram2d(t, p, bins=150, range=[[lo, hi], [lo, hi]])
    H[c + "_counts"] = h; H[c + "_edges"] = ex; H[c + "_r2"] = np.array(r2(t, p)); H[c + "_n"] = np.array(len(t))
    print(c, len(t), float(r2(t, p)), flush=True)
np.savez_compressed(OUT / "pred_true_hist2d.npz", **H); print("done", flush=True)
