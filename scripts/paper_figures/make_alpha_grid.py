"""Loss-weight grid figure (Times, shared palette) from results/alpha_grid/selection.json."""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_results_figures as M
SP = [1.0, 1.5, 2.0, 3.0, 5.0]; OT = [1.5, 1.0, 0.8, 0.67, 0.5, 0.33]
sel = json.load(open(M.ROOT / "results" / "alpha_grid" / "selection.json"))
by = {(g["alpha_speed"], g["alpha_other"]): g for g in sel["grid"]}; pk = (sel["selected"]["alpha_speed"], sel["selected"]["alpha_other"])
safe = np.array([[min(int(s.split("/")[0]) for s in by[(a, b)]["safe_by_seed"]) for a in SP] for b in OT])
mae = np.array([[by[(a, b)]["mean_rel_MAE_sd_pct"] for a in SP] for b in OT])
fig, axes = plt.subplots(1, 2, figsize=(170 * M.MM, 64 * M.MM))
cm = LinearSegmentedColormap.from_list("t", ["white", M.TEAL, M.NAVY])
for ax, mat, lo, hi, f, lab, cbl in [(axes[0], safe, 0, 10, "{:.0f}", "(a)", "outputs on the conservative side\n(worst of five seeds)"),
                                     (axes[1], mae, np.floor(mae.min() * 10) / 10, np.ceil(mae.max() * 10) / 10, "{:.2f}", "(b)", "mean MAE (% of output SD)")]:
    im = ax.imshow(mat, cmap=cm, vmin=lo, vmax=hi, aspect="auto")
    for i in range(len(OT)):
        for j in range(len(SP)):
            ax.text(j, i, f.format(mat[i, j]), ha="center", va="center", fontsize=8, color="white" if (mat[i, j] - lo) / (hi - lo) > .66 else "black")
    ax.add_patch(Rectangle((SP.index(pk[0]) - .5, OT.index(pk[1]) - .5), 1, 1, fill=False, edgecolor="black", lw=2.2))
    ax.set_xticks(range(len(SP)), [f"{a:g}" for a in SP]); ax.set_yticks(range(len(OT)), [f"{a:g}" for a in OT])
    ax.set_xlabel("$\\alpha_{\\mathrm{speed}}$"); ax.set_ylabel("$\\alpha_{\\mathrm{other}}$"); ax.tick_params(length=0)
    for s in ax.spines.values(): s.set_visible(True)
    cb = fig.colorbar(im, ax=ax, fraction=.05, pad=.03); cb.set_label(cbl, fontsize=7.8); cb.ax.tick_params(labelsize=7.5)
    ax.text(-.2, 1.03, lab, transform=ax.transAxes, fontsize=9, fontweight="bold")
fig.subplots_adjust(left=.07, right=.95, bottom=.17, top=.92, wspace=.42)
M.save(fig, "fig_alpha_grid_v2"); print("ok", safe.tolist())
