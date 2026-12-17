"""Surrogate against simulator values (seed 0, primary test) from results/figure_data/pred_true_hist2d.npz (150x150 bins per output)."""
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, LinearSegmentedColormap
sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_results_figures as M
UNIT = {"speed": "kn", "power": "kW", "torque": "kNm", "lat_acc": "g", "MSI": "%", "roll": "deg", "slam": "%", "green_water": "%", "prop_emerg": "%", "fuel": "kg/nmi"}
H = np.load(M.DATA / "pred_true_hist2d.npz")
cm = LinearSegmentedColormap.from_list("d", ["#dfe9f1", M.TEAL, M.NAVY, "#1c2b3a"])
fig, axes = plt.subplots(2, 5, figsize=(170 * M.MM, 82 * M.MM))
vmax = max(H[o + "_counts"].max() for o in M.OUT)
for k, o in enumerate(M.OUT):
    ax = axes[k // 5][k % 5]; C = H[o + "_counts"].T; e = H[o + "_edges"]
    C = np.where(C > 0, C, np.nan)
    im = ax.pcolormesh(e, e, C, cmap=cm, norm=LogNorm(1, vmax), rasterized=True)
    ax.plot([e[0], e[-1]], [e[0], e[-1]], color=M.PINK, lw=.8, ls=(0, (3, 2)))
    ax.set_xlim(e[0], e[-1]); ax.set_ylim(e[0], e[-1]); ax.set_aspect("equal")
    ax.set_title(f"{M.LABEL[o]}\n({UNIT[o]})", fontsize=7.4, pad=3, linespacing=1.1)
    ax.text(.05, .93, f"$R^2$ = {float(H[o + '_r2']):.4f}", transform=ax.transAxes, fontsize=7.2, va="top")
    ax.xaxis.set_major_locator(plt.MaxNLocator(3)); ax.yaxis.set_major_locator(plt.MaxNLocator(3)); ax.tick_params(labelsize=6.8)
    for s in ("top", "right"): ax.spines[s].set_visible(True)
fig.supxlabel("simulator", fontsize=8, y=.03); fig.supylabel("surrogate", fontsize=8, x=.01)
fig.subplots_adjust(left=.06, right=.875, bottom=.11, top=.9, wspace=.5, hspace=.55)
cax = fig.add_axes([.905, .15, .012, .7]); cb = fig.colorbar(im, cax=cax); cb.set_label("cases per bin (log scale)", fontsize=7.6); cb.ax.tick_params(labelsize=7)
M.save(fig, "fig_pred_vs_true_v2"); print("ok")
