"""Test R^2 per output and evaluation regime (seed 0), as reported in the per-regime R^2 table of the paper.
Reads results/evaluation/all_runs_clean.json and writes results/tables/r2_regimes.csv; the lowest R^2 of each
regime is printed."""
import csv, json
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; DATA = ROOT / "results" / "evaluation"
REG = ["S1_random", "S2_level_Hs", "S2_level_Chi", "S2_level_Vwind", "S2_level_draft", "S3_block", "S4_corner"]
OUTS = ["speed", "power", "torque", "fuel", "lat_acc", "MSI", "roll", "slam", "green_water", "prop_emerg"]

if __name__ == "__main__":
    runs = json.load(open(DATA / "all_runs_clean.json"))
    R = {r["split"]: r["regressor"]["per_output"] for r in runs if r["seed"] == 0}
    out = ROOT / "results" / "tables"; out.mkdir(parents=True, exist_ok=True)
    with open(out / "r2_regimes.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["output"] + REG)
        for o in OUTS:
            w.writerow([o] + [f"{R[s][o]['R2']:.4f}" for s in REG])
    for s in REG:
        o = min(OUTS, key=lambda o: R[s][o]["R2"]); print(f"{s}: lowest R2 {R[s][o]['R2']:.4f} ({o})")
    print("written", out / "r2_regimes.csv")
