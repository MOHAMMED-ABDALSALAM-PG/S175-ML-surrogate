"""Confusion matrices (seed 0, primary test) and classifier false-negative rates across regimes, from all_runs_clean.json."""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_results_figures as M

RUNS = json.load(open(M.EVAL / "all_runs_clean.json"))
ORDER = [("S1_random", "Random split"), ("S2_level_Hs", "Unseen $H_s$ levels"), ("S2_level_Chi", "Unseen $\\chi$ levels"),
         ("S2_level_draft", "Unseen draft level"), ("S2_level_Vwind", "Unseen $V_{\\mathrm{wind}}$ levels"),
         ("S3_block", "Block holdout"), ("S4_corner", "Corner extrapolation")]

def matrix(ax, C, rows, cols, title, cmap):
    C = np.asarray(C, float); S = C / C.sum(1, keepdims=True)
    ax.imshow(S, cmap=cmap, vmin=0, vmax=1)
    for i in range(C.shape[0]):
        for j in range(C.shape[1]):
            ax.text(j, i - .1, f"{int(C[i, j]):,}", ha="center", va="center", fontsize=8.2, color="white" if S[i, j] > .6 else "black")
            ax.text(j, i + .2, f"{100 * S[i, j]:.2f}%", ha="center", va="center", fontsize=7, color="white" if S[i, j] > .6 else "0.25")
    ax.set_xticks(range(len(cols)), cols, fontsize=7.8); ax.set_yticks(range(len(rows)), rows, fontsize=7.8)
    ax.set_xlabel("predicted", fontsize=8); ax.set_ylabel("simulator", fontsize=8)
    ax.set_title(title, fontsize=8.4, pad=4)
    for s in ax.spines.values(): s.set_visible(True)
    ax.tick_params(length=0)

def confusion():
    r = next(x for x in RUNS if x["split"] == "S1_random" and x["seed"] == 0)
    a, b = r["clf1"], r["clf2"]
    fig = plt.figure(figsize=(170 * M.MM, 64 * M.MM))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.45], left=.135, right=.99, bottom=.2, top=.86, wspace=.62)
    blue = LinearSegmentedColormap.from_list("b", ["white", M.TEAL, M.NAVY]); pink = LinearSegmentedColormap.from_list("p", ["white", M.PINK, "#9b4a5a"])
    sage = LinearSegmentedColormap.from_list("g", ["white", M.SAGE, "#5d7f59"])
    ax = fig.add_subplot(gs[0, 0])
    matrix(ax, [[a["TN"], a["FP"]], [a["FN"], a["TP"]]], ["not compl.\ninfeasible", "completely\ninfeasible"], ["not compl.\ninfeasible", "completely\ninfeasible"],
           f"$C_1$: accuracy {a['accuracy']:.4f}", blue)
    ax.text(-.6, 1.08, "(a)", transform=ax.transAxes, fontsize=9, fontweight="bold")
    ax = fig.add_subplot(gs[0, 1])
    matrix(ax, [[b["TN"], b["FP"]], [b["FN"], b["TP"]]], ["fuel\ndefined", "fuel-only\ninfeasible"], ["fuel\ndefined", "fuel-only\ninfeasible"],
           f"$C_2$: accuracy {b['accuracy']:.4f}", pink)
    ax.text(-.5, 1.08, "(b)", transform=ax.transAxes, fontsize=9, fontweight="bold")
    e = r["end_to_end"]; ax = fig.add_subplot(gs[0, 2]); lab = ["fully\nvalid", "fuel-only\ninfeasible", "completely\ninfeasible"]
    matrix(ax, e["confusion_matrix_true_x_pred"], lab, lab, f"combined decision: accuracy {e['accuracy']:.4f}", sage)
    ax.text(-.36, 1.08, "(c)", transform=ax.transAxes, fontsize=9, fontweight="bold")
    M.save(fig, "fig_confusion")

def fnr():
    fig, axes = plt.subplots(1, 2, figsize=(170 * M.MM, 70 * M.MM), sharey=True)
    for ax, k, title, col in [(axes[0], "clf1", "$C_1$: completely infeasible", M.NAVY), (axes[1], "clf2", "$C_2$: fuel-only infeasible", M.PINK)]:
        for i, (sp, name) in enumerate(ORDER):
            rr = sorted([x for x in RUNS if x["split"] == sp], key=lambda x: x["seed"]); off = np.linspace(-.18, .18, len(rr)) if len(rr) > 1 else [0]
            for d, x in zip(off, rr):
                v = 100 * x[k]["false_negative_rate"]; lo, hi = (100 * c for c in x[k]["false_negative_rate_ci95"])
                ax.plot([i + d] * 2, [lo, hi], color="black", lw=1.6, zorder=2)
                ax.plot(i + d, v, marker="o", ms=5, mfc=col, mec="black", mew=.5, zorder=3)
        ax.axhline(1, color="black", lw=.7, ls=(0, (3, 2)))
        ax.set_yscale("log"); ax.set_ylim(.6, 15); ax.set_yticks([1, 2, 5, 10], ["1", "2", "5", "10"])
        ax.set_xticks(range(len(ORDER)), [o[1] for o in ORDER], rotation=35, ha="right", rotation_mode="anchor", fontsize=7.8)
        ax.set_title(title, fontsize=8.6, pad=4); ax.set_xlim(-.6, len(ORDER) - .4)
    axes[0].set_ylabel("test false-negative rate (%)"); axes[0].text(.02, 1.0 / 15 ** 0 * 1.05, "", transform=axes[0].transAxes)
    axes[0].text(len(ORDER) - .5, 1.07, "1% (recall 0.99 on validation)", ha="right", va="bottom", fontsize=7.4)
    for ax, t in zip(axes, "ab"): ax.text(-.12 if t == "a" else -.04, 1.04, f"({t})", transform=ax.transAxes, fontsize=9, fontweight="bold")
    fig.subplots_adjust(left=.075, right=.99, bottom=.3, top=.9, wspace=.08)
    M.save(fig, "fig_clf_fnr_v2")

if __name__ == "__main__":
    confusion(); fnr(); print("ok")
