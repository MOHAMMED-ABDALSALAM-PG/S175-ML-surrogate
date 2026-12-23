"""Summaries behind the residual and sea-state figures (seed 0, clean S1 test).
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
Xte = np.asarray(X[te])
hs = Xte[:, FEATURE_COLS.index("Hs")]
print("features", FEATURE_COLS)
summ, hist, byhs, bychi = [], [], [], []
Q = [0.5, 1, 5, 10, 25, 50, 75, 90, 95, 99, 99.5]
for i, c in enumerate(OUTPUT_COLS):
    d = (ct == CLASS_VALID) if c == "fuel" else (ct != CLASS_ALL_NEG)
    t, p = yt[d, i].astype(np.float64), yp[d, i].astype(np.float64); r = p - t
    pos = t > 1e-6; sd = t.std(); rng = t.max() - t.min()
    row = dict(output=c, n=int(d.sum()), mae=np.abs(r).mean(), rmse=np.sqrt((r**2).mean()),
               r2=r2(t, p), sd=sd, range=rng, rel_mae_pct_sd=100*np.abs(r).mean()/sd,
               mean_res=r.mean(), over_pos_pct=100*np.mean(r[pos] > 0), n_pos=int(pos.sum()),
               exact_zero_pct=100*np.mean(r == 0))
    for q, v in zip(Q, np.percentile(r, Q)): row[f"q{q:g}"] = v
    for q, v in zip(Q, np.percentile(r / sd, Q)): row[f"zq{q:g}"] = v
    summ.append(row)
    lo, hi = np.percentile(r / sd, [0.05, 99.95]); m = max(-lo, hi)
    h, e = np.histogram(r / sd, bins=241, range=(-m, m), density=True)
    for a, b, v in zip(e[:-1], e[1:], h): hist.append(dict(output=c, lo=a, hi=b, density=v))
    hsd = hs[d]
    for lev in np.unique(hsd):
        mm = hsd == lev; rr = r[mm]
        byhs.append(dict(output=c, hs=float(lev), n=int(mm.sum()), mae=np.abs(rr).mean(),
                         mae_pct_range=100*np.abs(rr).mean()/rng, mae_pct_sd=100*np.abs(rr).mean()/sd,
                         mean_res=rr.mean(), p95_abs=np.percentile(np.abs(rr), 95)))
    print(c, {k: (round(v, 6) if isinstance(v, float) else v) for k, v in row.items() if k in ("n","mae","r2","rel_mae_pct_sd","over_pos_pct")}, flush=True)
def dump(rows, name):
    with open(OUT / name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
dump(summ, "residual_summary.csv"); dump(hist, "residual_hist_sd.csv"); dump(byhs, "error_by_hs.csv")
print("done")
