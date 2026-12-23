"""Histograms of each output on a square-root scale of its range (defined cases of the full table)."""
import sys, csv
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "src"))
from s175 import data as sdata
RAW = Path("/home/macierz/mohabdal/S175_shaft_gen_off.txt")  # raw simulator table, as in scripts/01_prepare.py
from s175.columns import OUTPUT_COLS, CLASS_VALID, CLASS_ALL_NEG
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results" / "figure_data" / "dataset"
arr, _ = sdata.load(RAW, cache_dir=ROOT / "data/cache")
X, Y = sdata.split_xy(arr); N = len(Y); CH = 4_000_000
cls = np.empty(N, np.int8)
for s in range(0, N, CH): cls[s:s+CH] = sdata.feasibility(np.asarray(Y[s:s+CH]), strict=True)
rows = []
for i, c in enumerate(OUTPUT_COLS):
    col = np.empty(N, np.float32)
    for s in range(0, N, CH): col[s:s+CH] = Y[s:s+CH, i]
    d = (cls == CLASS_VALID) if c == "fuel" else (cls != CLASS_ALL_NEG)
    v = col[d].astype(np.float64); lo, hi = v.min(), v.max()
    z = np.sqrt((v - lo) / (hi - lo))
    h, e = np.histogram(z, bins=100, range=(0, 1))
    for a, b, k in zip(e[:-1], e[1:], h): rows.append(dict(output=c, lo=a, hi=b, count=int(k)))
    print(c, flush=True)
with open(OUT / "output_hist_sqrt.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print("done")
