"""LaTeX table of test R^2 per output (rows, grouped) and evaluation regime (columns), seed 0.
The lowest R^2 in each regime is set in bold. Reads results/evaluation/all_runs_clean.json and writes results/tables/table_r2_regimes.tex."""
import json
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; DATA = ROOT / "results" / "evaluation"
REG = ["S1_random", "S2_level_Hs", "S2_level_Chi", "S2_level_Vwind", "S2_level_draft", "S3_block", "S4_corner"]
GROUPS = [("Propulsion", [("speed", "Ship speed"), ("power", "Brake power"), ("torque", "Brake torque"), ("fuel", "Fuel consumption")]),
          ("Motions", [("lat_acc", "Lateral acceleration RMS"), ("MSI", "Motion sickness incidence"), ("roll", "Roll RMS")]),
          ("Event probabilities", [("slam", "Slamming probability"), ("green_water", "Green water probability"), ("prop_emerg", "Propeller emergence probability")])]

def table():
    runs = json.load(open(DATA / "all_runs_clean.json"))
    R = {r["split"]: r["regressor"]["per_output"] for r in runs if r["seed"] == 0}
    outs = [o for _, g in GROUPS for o, _ in g]
    low = {s: min(outs, key=lambda o: R[s][o]["R2"]) for s in REG}
    L = [r"\begin{table*}[ht]", r"\centering",
         r"\caption{Test $R^2$ per output and evaluation regime (seed 0); the lowest value in each regime is in bold.}",
         r"\label{tab:r2regime}", r"\footnotesize", r"\setlength{\tabcolsep}{5pt}", r"\begin{adjustbox}{max width=\textwidth}",
         r"\begin{tabular}{l" + "c" * 7 + "}", r"\toprule",
         r" & & \multicolumn{3}{c}{Unseen environmental levels} & \multicolumn{3}{c}{Unseen loading and joint regions} \\",
         r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
         r"Output & Random split & $H_s$ & $\chi$ & $V_{\mathrm{wind}}$ & Draft level & Block & Corner \\", r"\midrule"]
    for k, (gname, g) in enumerate(GROUPS):
        if k: L.append(r"\addlinespace")
        L.append(r"\multicolumn{8}{l}{\textit{" + gname + r"}} \\")
        for o, name in g:
            cells = [(r"\textbf{%.4f}" if low[s] == o else "%.4f") % R[s][o]["R2"] for s in REG]
            L.append(r"\quad " + name + " & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", r"\end{table*}"]
    return "\n".join(L)

if __name__ == "__main__":
    out = ROOT / "results" / "tables"; out.mkdir(parents=True, exist_ok=True)
    (out / "table_r2_regimes.tex").write_text(table() + "\n"); print("written", out / "table_r2_regimes.tex")
