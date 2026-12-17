"""Dataset analysis figure: feasibility structure, output distributions and input-output correlation.
Reads the CSV summaries in results/figure_data/dataset (computed from the full 126,153,720-case table)."""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import sys; sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_results_figures as M   # shared fonts, palette and labels

D = M.DATA / "dataset"; MM = M.MM
INL = {"draft": "draft", "trim": "trim", "EngRPM": "engine speed", "PD": "$P/D$", "Hs": "$H_s$", "Tp": "$T_p$",
       "Chi": "$\\chi$", "Vwind": "$V_{\\mathrm{wind}}$", "Theta_wind": "$\\theta_{\\mathrm{wind}}$"}

def rows(name): return list(csv.DictReader(open(D / name)))

def main():
    fig = plt.figure(figsize=(170 * MM, 140 * MM))
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.25], height_ratios=[1, 1.05], left=.075, right=.935, bottom=.13, top=.955, wspace=.3, hspace=.5)
    # (a) feasibility share over engine speed x P/D
    pr = [r for r in rows("feasibility_by_pair.csv") if r["a"] == "EngRPM" and r["b"] == "PD"]
    rpm = sorted({float(r["a_level"]) for r in pr}); pd = sorted({float(r["b_level"]) for r in pr})
    sub = gs[0, 0].subgridspec(1, 2, wspace=.08)
    for k, (key, title, cmap) in enumerate([("all_neg", "completely infeasible (%)", LinearSegmentedColormap.from_list("p", ["white", M.PINK, "#9b4a5a"])),
                                             ("fuel_only", "fuel-only infeasible (%)", LinearSegmentedColormap.from_list("t", ["white", M.TEAL, M.NAVY]))]):
        ax = fig.add_subplot(sub[0, k]); Z = np.zeros((len(rpm), len(pd)))
        for r in pr: Z[rpm.index(float(r["a_level"])), pd.index(float(r["b_level"]))] = 100 * float(r[key])
        ax.imshow(Z, cmap=cmap, vmin=0, vmax=100, origin="lower", aspect="auto")
        for i in range(len(rpm)):
            for j in range(len(pd)):
                ax.text(j, i, f"{Z[i, j]:.0f}", ha="center", va="center", fontsize=7, color="white" if Z[i, j] > 60 else "black")
        ax.set_xticks(range(len(pd)), [f"{v:.1f}" for v in pd]); ax.set_xlabel("$P/D$")
        ax.set_yticks(range(len(rpm)), [f"{v:.1f}" if k == 0 else "" for v in rpm])
        if k == 0: ax.set_ylabel("engine speed (rpm)")
        ax.set_title(title, fontsize=7.8, pad=3)
        for s in ax.spines.values(): s.set_visible(True)
        if k == 0: ax.text(-.42, 1.06, "(a)", transform=ax.transAxes, fontsize=9, fontweight="bold")
    # (b) feasibility share over significant wave height
    lv = [r for r in rows("feasibility_by_level.csv") if r["input"] == "Hs"]
    hs = np.array([float(r["level"]) for r in lv]); v = np.array([float(r["valid"]) for r in lv]) * 100
    f = np.array([float(r["fuel_only"]) for r in lv]) * 100; c = np.array([float(r["all_neg"]) for r in lv]) * 100
    ax = fig.add_subplot(gs[0, 1])
    ax.stackplot(hs, v, f, c, colors=[M.SAGE, M.TEAL, M.PINK], edgecolor="black", linewidth=.4, labels=["fully valid", "fuel-only infeasible", "completely infeasible"])
    ax.set_xlim(0, 10); ax.set_ylim(0, 100); ax.set_xlabel("significant wave height $H_s$ (m)"); ax.set_ylabel("share of cases (%)")
    ax.legend(loc="lower left", fontsize=7.3, framealpha=.85, frameon=True, edgecolor="none")
    ax.text(-.14, 1.04, "(b)", transform=ax.transAxes, fontsize=9, fontweight="bold")
    # (c) output distributions (violin from histogram, box from quantiles), each output scaled to its range
    summ = {r["output"]: r for r in rows("output_summary.csv")}; hist = {}
    for r in rows("output_hist_sqrt.csv"): hist.setdefault(r["output"], []).append((float(r["lo"]), float(r["hi"]), int(r["count"])))
    ax = fig.add_subplot(gs[1, 0]); cols = [M.NAVY] * 3 + [M.TEAL] * 3 + [M.PINK] * 3 + [M.NAVY]
    for k, o in enumerate(M.OUT):
        s = summ[o]; lo, hi = float(s["min"]), float(s["max"]); h = np.array(hist[o], float)
        mid = (h[:, 0] + h[:, 1]) / 2; cnt = h[:, 2].copy()
        if float(s["zero_pct"]) >= 1: cnt[0] = cnt[1]   # zero values are reported as a share above the violin
        cnt = np.convolve(cnt, np.array([1, 2, 3, 2, 1]) / 9, mode="same"); w = np.sqrt(cnt / cnt.max()) * .42
        ax.fill_betweenx(mid, k - w, k + w, color=cols[k], alpha=.6, lw=0)
        ax.plot(np.r_[k - w, (k + w)[::-1]], np.r_[mid, mid[::-1]], color="black", lw=.35)
        q = [np.sqrt((float(s[x]) - lo) / (hi - lo)) for x in ("p25", "median", "p75", "p5", "p95")]
        ax.plot([k, k], [q[3], q[4]], color="black", lw=.7)
        ax.add_patch(plt.Rectangle((k - .07, q[0]), .14, q[2] - q[0], facecolor="white", edgecolor="black", lw=.6, zorder=3))
        ax.plot([k - .07, k + .07], [q[1]] * 2, color="black", lw=1.0, zorder=4)
        z = float(s["zero_pct"])
        if z >= 1: ax.text(k, 1.01, f"{z:.0f}%", ha="center", va="bottom", fontsize=7.6)
    ax.text(len(M.OUT) - .4, 1.09, "share of zero values (excluded from violin width)", ha="right", va="bottom", fontsize=7.6)
    tv = [0, .05, .2, .5, 1]; ax.set_yticks(np.sqrt(tv), [f"{v:g}" for v in tv])
    ax.set_xticks(range(len(M.OUT)), [M.LABEL[o] for o in M.OUT], rotation=50, ha="right", rotation_mode="anchor", fontsize=7.8)
    ax.set_ylabel("value scaled to output range (sqrt axis)"); ax.set_ylim(0, 1.0); ax.set_xlim(-.6, len(M.OUT) - .4)
    ax.text(-.14, 1.04, "(c)", transform=ax.transAxes, fontsize=9, fontweight="bold")
    # (d) Spearman correlation inputs x outputs on fully valid cases
    with open(D / "spearman_valid_2M.csv") as fh:
        rr = list(csv.reader(fh))
    names = rr[0][1:]; C = np.array([[float(x) for x in r[1:]] for r in rr[1:]])
    ins = [n for n in names if n in INL]; ii = [names.index(n) for n in ins]; oo = [names.index(o) for o in M.OUT]
    ax = fig.add_subplot(gs[1, 1]); cmap = LinearSegmentedColormap.from_list("d", [M.NAVY, M.TEAL, "white", M.PINK, "#9b4a5a"])
    for a, i in enumerate(ii):
        for b, j in enumerate(oo):
            r = C[i, j]; ax.scatter(b, len(ii) - 1 - a, s=6 + 150 * abs(r), c=[r], cmap=cmap, vmin=-1, vmax=1, edgecolors="black", linewidths=.35)
    ax.set_xticks(range(len(oo)), [M.LABEL[o] for o in M.OUT], rotation=50, ha="right", rotation_mode="anchor", fontsize=7.8)
    ax.set_yticks(range(len(ii)), [INL[n] for n in ins][::-1]); ax.set_xlim(-.6, len(oo) - .4); ax.set_ylim(-.6, len(ii) - .4)
    for s in ("top", "right"): ax.spines[s].set_visible(True)
    ax.text(1.0, 1.02, "marker size increases with $|\\rho|$", transform=ax.transAxes, ha="right", va="bottom", fontsize=7.6)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(-1, 1)); cb = fig.colorbar(sm, ax=ax, fraction=.04, pad=.02)
    cb.set_label("Spearman $\\rho$", fontsize=7.5); cb.ax.tick_params(labelsize=7); cb.set_ticks([-1, -.5, 0, .5, 1])
    ax.text(-.14, 1.04, "(d)", transform=ax.transAxes, fontsize=9, fontweight="bold")
    M.save(fig, "fig_dataset")

if __name__ == "__main__":
    main(); print("ok")
