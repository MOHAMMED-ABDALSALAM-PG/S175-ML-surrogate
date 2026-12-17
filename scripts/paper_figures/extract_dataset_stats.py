"""Dataset analysis of the full S175 factorial table (shaft generator off).
Reads the same cache used for training; writes CSV summaries only."""
import sys, csv, json
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "src"))
from s175 import data as sdata
RAW = Path("/home/macierz/mohabdal/S175_shaft_gen_off.txt")  # raw simulator table, as in scripts/01_prepare.py
from s175.columns import OUTPUT_COLS, FEATURE_COLS, CLASS_VALID, CLASS_FUEL_ONLY, CLASS_ALL_NEG
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results" / "figure_data" / "dataset"
arr, meta = sdata.load(RAW, cache_dir=ROOT / "data/cache")
X, Y = sdata.split_xy(arr)
N = len(X); CH = 4_000_000
cls = np.empty(N, np.int8)
for s in range(0, N, CH):
    cls[s:s+CH] = sdata.feasibility(np.asarray(Y[s:s+CH]), strict=True)
cnt = {k: int((cls == v).sum()) for k, v in [("valid", CLASS_VALID), ("fuel_only", CLASS_FUEL_ONLY), ("all_neg", CLASS_ALL_NEG)]}
print("rows", N, cnt, {k: round(100*v/N, 4) for k, v in cnt.items()}, flush=True)
json.dump(dict(rows=N, source_sha256=meta.source_sha256 if hasattr(meta, "source_sha256") else None, **cnt),
          open(OUT / "dataset_counts.json", "w"), indent=1)
# feasibility share by every input level and by input pairs
Xi = {}
for j, c in enumerate(FEATURE_COLS):
    col = np.empty(N, np.float32)
    for s in range(0, N, CH): col[s:s+CH] = X[s:s+CH, j]
    Xi[c] = col
rows = []
for c in FEATURE_COLS:
    lv, inv = np.unique(Xi[c], return_inverse=True)
    for k, v in enumerate(lv):
        m = inv == k; n = int(m.sum()); cc = cls[m]
        rows.append(dict(input=c, level=float(v), n=n, valid=float((cc == CLASS_VALID).mean()),
                         fuel_only=float((cc == CLASS_FUEL_ONLY).mean()), all_neg=float((cc == CLASS_ALL_NEG).mean())))
with open(OUT / "feasibility_by_level.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
pairs = [("EngRPM", "PD"), ("Hs", "Chi"), ("Hs", "Vwind"), ("Hs", "Tp"), ("draft", "EngRPM")]
rows = []
for a, b in pairs:
    la, ia = np.unique(Xi[a], return_inverse=True); lb, ib = np.unique(Xi[b], return_inverse=True)
    key = ia * len(lb) + ib
    tot = np.bincount(key, minlength=len(la)*len(lb))
    v = np.bincount(key[cls == CLASS_VALID], minlength=len(tot)); fo = np.bincount(key[cls == CLASS_FUEL_ONLY], minlength=len(tot))
    an = np.bincount(key[cls == CLASS_ALL_NEG], minlength=len(tot))
    for k in range(len(tot)):
        rows.append(dict(a=a, b=b, a_level=float(la[k // len(lb)]), b_level=float(lb[k % len(lb)]), n=int(tot[k]),
                         valid=v[k]/tot[k], fuel_only=fo[k]/tot[k], all_neg=an[k]/tot[k]))
with open(OUT / "feasibility_by_pair.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print("feasibility tables done", flush=True)
# output summaries on defined rows + histograms (full pass)
summ, hist = [], []
for i, c in enumerate(OUTPUT_COLS):
    col = np.empty(N, np.float32)
    for s in range(0, N, CH): col[s:s+CH] = Y[s:s+CH, i]
    d = (cls == CLASS_VALID) if c == "fuel" else (cls != CLASS_ALL_NEG)
    v = col[d].astype(np.float64)
    q = np.percentile(v, [0, 1, 5, 25, 50, 75, 95, 99, 100])
    summ.append(dict(output=c, n=len(v), mean=v.mean(), sd=v.std(), min=q[0], p1=q[1], p5=q[2], p25=q[3], median=q[4],
                     p75=q[5], p95=q[6], p99=q[7], max=q[8], zero_pct=100*np.mean(v == 0)))
    h, e = np.histogram(v, bins=120, range=(q[0], q[8]))
    for a, b, k in zip(e[:-1], e[1:], h): hist.append(dict(output=c, lo=a, hi=b, count=int(k)))
    print(c, summ[-1]["n"], round(summ[-1]["mean"], 4), flush=True)
for name, rr in [("output_summary.csv", summ), ("output_hist.csv", hist)]:
    with open(OUT / name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rr[0])); w.writeheader(); w.writerows(rr)
# Spearman correlations on a seeded uniform sample of fully valid rows
rng = np.random.default_rng(0)
idx = np.sort(rng.choice(np.flatnonzero(cls == CLASS_VALID), 2_000_000, replace=False))
S = np.concatenate([np.asarray(X[idx]), np.asarray(Y[idx])], axis=1).astype(np.float64)
from scipy.stats import rankdata
R = np.apply_along_axis(rankdata, 0, S); C = np.corrcoef(R, rowvar=False)
names = FEATURE_COLS + OUTPUT_COLS
with open(OUT / "spearman_valid_2M.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow([""] + names)
    for n, r in zip(names, C): w.writerow([n] + [f"{x:.4f}" for x in r])
print("done", flush=True)
