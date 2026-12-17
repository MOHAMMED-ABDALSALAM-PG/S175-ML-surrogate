"""Dataset structure figure (computed from the full 126,153,720-case table).
(a) class shares over engine speed x P/D, (b) class shares over Hs, (c) range-normalised output
percentiles and zero shares, (d) Spearman correlation between outputs and inputs on fully valid cases.
Reads the CSV summaries in results/figure_data/dataset."""
import csv, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_results_figures as M   # shared fonts, palette and labels

D = M.DATA / "dataset"; MM = M.MM; W, H = 174, 136
INS = ["draft", "trim", "EngRPM", "PD", "Hs", "Tp", "Chi", "Vwind", "Theta_wind"]
INL = {"draft": "draft", "trim": "trim", "EngRPM": "rpm", "PD": "$P/D$", "Hs": "$H_s$", "Tp": "$T_p$",
       "Chi": "$\\chi$", "Vwind": "$V_{\\mathrm{wind}}$", "Theta_wind": "$\\theta_{\\mathrm{wind}}$"}
OUTL = {"speed": "Ship speed", "power": "Brake power", "torque": "Brake torque", "lat_acc": "Lateral acc. RMS",
        "MSI": "Motion sickness incidence", "roll": "Roll RMS", "slam": "Slamming probability",
        "green_water": "Green water probability", "prop_emerg": "Propeller emergence prob.", "fuel": "Fuel consumption"}
FS, FN = 9, 8.5

def rows(name): return list(csv.DictReader(open(D / name)))
def ax_mm(fig, l, b, w, h): return fig.add_axes([l / W, b / H, w / W, h / H])
def letter(fig, x, y, s): fig.text(x / W, y / H, s, fontsize=11, fontweight="bold", va="top")

def main():
    plt.rcParams.update({"font.size": FS, "xtick.labelsize": FS, "ytick.labelsize": FS, "axes.linewidth": .5,
                         "xtick.major.width": .5, "ytick.major.width": .5})
    fig = plt.figure(figsize=(W * MM, H * MM))
    # ---------- (a) two heat maps, common 0-100% scale ----------
    pr = [r for r in rows("feasibility_by_pair.csv") if r["a"] == "EngRPM" and r["b"] == "PD"]
    rpm = sorted({float(r["a_level"]) for r in pr}); pd = sorted({float(r["b_level"]) for r in pr})
    for k, (key, title, c) in enumerate([("all_neg", "Completely\ninfeasible (%)", M.PINK), ("fuel_only", "Fuel-only\ninfeasible (%)", M.TEAL)]):
        ax = ax_mm(fig, 22 + k * 38, 85, 34, 34)
        Z = np.zeros((len(rpm), len(pd))); V = np.zeros_like(Z)
        for r in pr:
            i, j = rpm.index(float(r["a_level"])), pd.index(float(r["b_level"])); Z[i, j] = 100 * float(r[key]); V[i, j] = float(r["valid"])
        ax.imshow(Z, cmap=LinearSegmentedColormap.from_list("c", ["white", c, "#2d3e55" if k else "#8a3b4c"]), vmin=0, vmax=100, origin="lower", aspect="auto")
        for i in range(len(rpm)):
            for j in range(len(pd)):
                z = Z[i, j]; s = "0" if z == 0 else ("<1" if z < 1 else f"{z:.0f}")
                ax.text(j, i, s, ha="center", va="center", fontsize=FN, color="white" if z > 55 else "black")
        for x in np.arange(.5, len(pd) - 1, 1): ax.axvline(x, color="white", lw=.8)
        for y in np.arange(.5, len(rpm) - 1, 1): ax.axhline(y, color="white", lw=.8)
        for i in range(len(rpm)):          # outline operating points with no fully valid case
            for j in range(len(pd)):
                if V[i, j] == 0: ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fill=False, ec="black", lw=1.1, zorder=4))
        ax.set_xticks(range(len(pd)), [f"{v:.1f}" for v in pd]); ax.set_xlabel("$P/D$", labelpad=1)
        ax.set_yticks(range(len(rpm)), [f"{v:.1f}" for v in rpm] if k == 0 else [])
        if k == 0: ax.set_ylabel("Engine speed (rpm)")
        ax.set_title(title, fontsize=FS, pad=3, linespacing=1.05); ax.tick_params(length=0)
        for s in ax.spines.values(): s.set_visible(True); s.set_linewidth(.5)
    fig.text(22 / W, 76.5 / H, "black frame: no fully valid case", fontsize=FN, va="top")
    letter(fig, 2, 134, "(a)")
    # ---------- (b) stacked area over Hs, direct labels ----------
    lv = [r for r in rows("feasibility_by_level.csv") if r["input"] == "Hs"]
    hs = np.array([float(r["level"]) for r in lv]); v, f, c = (np.array([float(r[k]) for r in lv]) * 100 for k in ("valid", "fuel_only", "all_neg"))
    ax = ax_mm(fig, 116, 85, 54, 44)
    ax.stackplot(hs, v, f, c, colors=[M.SAGE, M.TEAL, M.PINK], edgecolor="black", linewidth=.35)
    ax.set_xlim(0, 10); ax.set_ylim(0, 100); ax.set_xticks(range(0, 11, 2)); ax.set_yticks(range(0, 101, 20))
    ax.set_xlabel("Significant wave height $H_s$ (m)", labelpad=1); ax.set_ylabel("Cases (%)")
    ax.text(3.0, 35, "fully valid", ha="center", va="center", fontsize=FS)
    ax.text(8.6, 49.1 + 15, "fuel-only\ninfeasible", ha="center", va="center", fontsize=FN, linespacing=1.0)
    ax.text(5.0, 92, "completely infeasible", ha="center", va="center", fontsize=FS)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    letter(fig, 101, 134, "(b)")
    # ---------- (c) output percentiles (square-root axis) + zero shares ----------
    summ = {r["output"]: r for r in rows("output_summary.csv")}; n = len(M.OUT); y = np.arange(n)[::-1]
    axc = ax_mm(fig, 40, 14, 34, 50); axz = ax_mm(fig, 77, 14, 12, 50)
    for yi, o in zip(y, M.OUT):
        s = summ[o]; lo, hi = float(s["min"]), float(s["max"]); q = {k: np.sqrt(max(float(s[k]) - lo, 0) / (hi - lo)) for k in ("p5", "p25", "median", "p75", "p95")}
        axc.plot([q["p5"], q["p95"]], [yi, yi], color="black", lw=.8, solid_capstyle="butt")
        axc.add_patch(plt.Rectangle((q["p25"], yi - .27), q["p75"] - q["p25"], .54, fc=M.LILAC, ec="black", lw=.5, zorder=3))
        axc.plot([q["median"]] * 2, [yi - .27, yi + .27], color="black", lw=1.4, zorder=4)
        z = float(s["zero_pct"])
        axz.barh(yi, z, height=.54, color=M.SAND, ec="black", lw=.5)
        axz.text(z + 2, yi, "0" if z == 0 else f"{z:.1f}", va="center", fontsize=FN)
    tv = [0, .05, .2, .5, 1]
    axc.set_xticks(np.sqrt(tv), [f"{t:g}" for t in tv]); axc.set_xlim(0, 1.02); axc.set_ylim(-.6, n - .4)
    axc.set_yticks(y, [OUTL[o] for o in M.OUT]); axc.tick_params(axis="y", length=0)
    axc.set_xlabel("Normalised output\n(square-root scale)", labelpad=1, linespacing=1.05)
    axz.set_xlim(0, 45); axz.set_ylim(-.6, n - .4); axz.set_yticks([]); axz.set_xticks([0, 20, 40])
    axz.set_xlabel("Zeros (%)", labelpad=1)
    for a in (axc, axz):
        for s in ("top", "right"): a.spines[s].set_visible(False)
        a.grid(axis="x", color="0.88", lw=.4); a.set_axisbelow(True)
    letter(fig, 2, 72, "(c)")
    # ---------- (d) Spearman heat map, outputs x inputs ----------
    with open(D / "spearman_valid_2M.csv") as fh: rr = list(csv.reader(fh))
    names = rr[0][1:]; C = np.array([[float(x) for x in r[1:]] for r in rr[1:]])
    R = np.array([[C[names.index(o), names.index(i)] for i in INS] for o in M.OUT])
    axd = ax_mm(fig, 96, 14, 74, 50)
    cm = LinearSegmentedColormap.from_list("d", [M.NAVY, "#a9c6d6", "white", "#ecc3cb", "#9b4a5a"])
    axd.imshow(R, cmap=cm, vmin=-1, vmax=1, aspect="auto")
    for a in range(n):
        for b in range(len(INS)):
            r = R[a, b]
            if abs(r) >= .5: axd.text(b, a, f"{r:.2f}".replace("0.", "."), ha="center", va="center", fontsize=FN, color="white" if abs(r) > .7 else "black")
    for x in np.arange(.5, len(INS) - 1, 1): axd.axvline(x, color="white", lw=.8)
    for yy in np.arange(.5, n - 1, 1): axd.axhline(yy, color="white", lw=.8)
    axd.set_xticks(range(len(INS)), [INL[i] for i in INS]); axd.xaxis.tick_top(); axd.tick_params(length=0)
    axd.set_yticks([])
    for s in axd.spines.values(): s.set_visible(True); s.set_linewidth(.5)
    cax = ax_mm(fig, 118, 5.5, 52, 2.4)
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap=cm, norm=plt.Normalize(-1, 1)), cax=cax, orientation="horizontal")
    cb.set_ticks([-1, -.5, 0, .5, 1]); cb.ax.tick_params(labelsize=FN, length=2); cb.outline.set_linewidth(.5)
    fig.text(116 / W, 6.7 / H, "Spearman $\\rho$", ha="right", va="center", fontsize=FS)
    letter(fig, 92, 72, "(d)")
    M.save(fig, "fig_dataset")

if __name__ == "__main__":
    main(); print("ok")
