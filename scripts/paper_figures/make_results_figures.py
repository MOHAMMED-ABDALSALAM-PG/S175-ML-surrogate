"""Results figures (residuals, error against wave height, R^2 across regimes).
Every number is read from results/figure_data and results/evaluation; nothing is typed by hand."""
import csv, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
DATA = ROOT / "results" / "figure_data"; EVAL = ROOT / "results" / "evaluation"; OUTDIR = ROOT / "figures"
for w in ("regular", "bold", "italic"):
    p = Path.home() / f".TinyTeX/texmf-dist/fonts/opentype/public/tex-gyre/texgyretermes-{w}.otf"
    if p.exists(): fm.fontManager.addfont(str(p))
plt.rcParams.update({"font.family": "serif", "font.serif": ["TeX Gyre Termes", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": .7, "xtick.major.width": .7, "ytick.major.width": .7, "xtick.major.size": 2.5,
    "ytick.major.size": 2.5, "xtick.labelsize": 8, "ytick.labelsize": 8, "pdf.fonttype": 42, "legend.frameon": False})
MM = 1 / 25.4
# palette (Nature Communications style)
PINK, TEAL, LILAC, SAGE, SAND, NAVY = "#D88C9A", "#6BA7B7", "#B9A7D6", "#A7C4A3", "#F2E1B6", "#4C6C9A"
OUT = ["speed", "power", "torque", "lat_acc", "MSI", "roll", "slam", "green_water", "prop_emerg", "fuel"]
LABEL = {"speed": "Ship speed", "power": "Brake power", "torque": "Brake torque", "lat_acc": "Lateral acc. RMS",
         "MSI": "Motion sickness", "roll": "Roll RMS", "slam": "Slamming prob.", "green_water": "Green water prob.",
         "prop_emerg": "Prop. emergence prob.", "fuel": "Fuel consumption"}
SAFE_UNDER = {"speed"}

def save(fig, name):
    fig.savefig(OUTDIR / f"{name}.pdf"); fig.savefig(OUTDIR / f"{name}.png", dpi=300); plt.close(fig)

def fig_residuals():
    rows = {r["output"]: r for r in csv.DictReader(open(DATA / "residual_summary.csv"))}
    fig = plt.figure(figsize=(170 * MM, 84 * MM))
    ax = fig.add_axes([.175, .25, .5, .69]); bx = fig.add_axes([.765, .25, .215, .69])
    n = len(OUT); y = np.arange(n)[::-1]
    lim = 1.08 * max(max(abs(float(rows[o]["zq0.5"])), abs(float(rows[o]["zq99.5"]))) for o in OUT) * 100
    for yi, o in zip(y, OUT):
        r = rows[o]; q = {k: float(r[k]) * 100 for k in r if k.startswith("zq")}
        if o in SAFE_UNDER: ax.add_patch(plt.Rectangle((-lim, yi - .42), lim, .84, color=SAGE, alpha=.35, lw=0))
        else: ax.add_patch(plt.Rectangle((0, yi - .42), lim, .84, color=SAGE, alpha=.35, lw=0))
        ax.plot([q["zq0.5"], q["zq99.5"]], [yi, yi], color="black", lw=.7, solid_capstyle="butt")
        ax.plot([q["zq5"], q["zq95"]], [yi, yi], color=NAVY, lw=2.6, solid_capstyle="butt")
        ax.add_patch(plt.Rectangle((q["zq25"], yi - .2), q["zq75"] - q["zq25"], .4, facecolor=TEAL, edgecolor="black", lw=.6, zorder=3))
        ax.plot([q["zq50"]] * 2, [yi - .2, yi + .2], color="black", lw=1.2, zorder=4)
        mean = float(r["mean_res"]) / float(r["sd"]) * 100
        ax.plot(mean, yi, marker="D", ms=3.6, mfc=PINK, mec="black", mew=.5, zorder=5)
    ax.axvline(0, color="black", lw=.7, ls=(0, (3, 2)))
    ax.set_xlim(-lim, lim); ax.set_ylim(-.6, n - .4)
    ax.set_yticks(y, [LABEL[o] for o in OUT]); ax.tick_params(axis="y", length=0)
    ax.set_xlabel("residual / output standard deviation (%)")
    ax.text(-lim, n - .25, "(a)", fontsize=9, ha="left", va="bottom", fontweight="bold")
    h = [Line2D([], [], color="black", lw=.7, label="0.5–99.5th pct."), Line2D([], [], color=NAVY, lw=2.6, label="5–95th pct."),
         plt.Rectangle((0, 0), 1, 1, facecolor=TEAL, edgecolor="black", lw=.6, label="25–75th pct."),
         Line2D([], [], color="black", lw=1.2, label="median"), Line2D([], [], marker="D", ls="", mfc=PINK, mec="black", mew=.5, ms=3.6, label="mean"),
         plt.Rectangle((0, 0), 1, 1, color=SAGE, alpha=.35, label="conservative side")]
    ax.legend(handles=h, ncol=6, loc="upper center", bbox_to_anchor=(.72, -.17), fontsize=8.2, handlelength=1.6, columnspacing=1.0)
    for yi, o in zip(y, OUT):
        v = float(rows[o]["over_pos_pct"]); good = (v < 50) if o in SAFE_UNDER else (v > 50)
        bx.plot([50, v], [yi, yi], color="black", lw=.6)
        bx.plot(v, yi, marker="o", ms=5, mfc=(SAGE if good else "white"), mec="black", mew=.7, zorder=3)
        bx.text(v + (2.5 if v >= 50 else -2.5), yi, f"{v:.1f}", va="center", ha="left" if v >= 50 else "right", fontsize=8)
    bx.axvline(50, color="black", lw=.7, ls=(0, (3, 2)))
    bx.set_xlim(25, 92); bx.set_ylim(-.6, n - .4); bx.set_yticks(y, [""] * n); bx.tick_params(axis="y", length=0)
    bx.set_xticks([30, 50, 70, 90]); bx.set_xlabel("over-predicted cases (%)")
    bx.text(25, n - .25, "(b)", fontsize=9, ha="left", va="bottom", fontweight="bold")
    save(fig, "fig_residuals")

def fig_error_hs():
    data = {}
    for r in csv.DictReader(open(DATA / "error_by_hs.csv")):
        data.setdefault(r["output"], []).append((float(r["hs"]), float(r["mae_pct_range"])))
    fig, axs = plt.subplots(2, 5, figsize=(170 * MM, 70 * MM), sharex=True, sharey=True)
    ymax = 1.12 * max(v for o in OUT for _, v in data[o])
    for k, (ax, o) in enumerate(zip(axs.T.flat if False else axs.flat, OUT)):
        hs, v = np.array(sorted(data[o])).T
        ax.plot(hs, v, color=NAVY, lw=1.0)
        ax.plot(hs, v, ls="", marker="o", ms=2.2, mfc="white", mec=NAVY, mew=.6)
        i = int(np.argmax(v)); ax.plot(hs[i], v[i], marker="o", ms=3.2, mfc=PINK, mec="black", mew=.5, zorder=4)
        ax.text(.04, .95, LABEL[o], transform=ax.transAxes, fontsize=8.2, va="top")
        ax.text(.04, .80, f"max {v[i]:.3f}%", transform=ax.transAxes, fontsize=8, va="top", color="0.2")
        ax.set_ylim(0, ymax); ax.set_xlim(-.3, 10.3); ax.set_xticks([0, 2, 5, 8, 10])
    fig.supxlabel("significant wave height $H_s$ (m)", fontsize=8, y=.02)
    fig.supylabel("MAE / output range (%)", fontsize=8, x=.012)
    fig.subplots_adjust(left=.075, right=.99, bottom=.15, top=.98, wspace=.12, hspace=.14)
    save(fig, "fig_error_hs")

def fig_regimes():
    """Annotated heat map: test R^2 per output (rows, grouped) and evaluation regime (columns), seed 0;
    cell shade = 1 - R^2 on a log scale, column minimum in bold."""
    from matplotlib.colors import LinearSegmentedColormap, LogNorm
    runs = json.load(open(EVAL / "all_runs_clean.json"))
    R = {r["split"]: {o: r["regressor"]["per_output"][o]["R2"] for o in OUT} for r in runs if r["seed"] == 0}
    cols = [[("S1_random", "Random\nsplit")],
            [("S2_level_Hs", "Unseen\n$H_s$ levels"), ("S2_level_Chi", "Unseen\n$\\chi$ levels"), ("S2_level_Vwind", "Unseen\n$V_{\\mathrm{wind}}$ levels")],
            [("S2_level_draft", "Unseen\ndraft level"), ("S3_block", "Block\nholdout"), ("S4_corner", "Corner\nextrapolation")]]
    groups = [("Propulsion", ["speed", "power", "torque", "fuel"]), ("Motions", ["lat_acc", "MSI", "roll"]),
              ("Event probabilities", ["slam", "green_water", "prop_emerg"])]
    name = dict(LABEL, lat_acc="Lateral acceleration RMS", MSI="Motion sickness incidence", slam="Slamming probability",
                green_water="Green water probability", prop_emerg="Propeller emergence prob.")
    W, H = 174, 108; FS = 9
    cm = LinearSegmentedColormap.from_list("r2", ["white", SAND, PINK, "#9b4a5a"]); nrm = LogNorm(1e-4, 1e-1, clip=True)
    fig = plt.figure(figsize=(W * MM, H * MM)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")
    x0, cw, gap, rh, gh, y0 = 46, 17.4, 2.0, 6.0, 5.6, 13
    xs = []; x = x0
    for g in cols:
        for c in g: xs.append((x, c)); x += cw
        x += gap
    xend = x - gap
    for xc, (sp, lab) in xs: ax.text(xc + cw / 2, y0 - 1.2, lab, ha="center", va="bottom", fontsize=FS, linespacing=1.05)
    colmin = {sp: min(R[sp][o] for o in OUT) for _, (sp, _) in xs}
    y = y0
    for gname, outs in groups:
        ax.text(2, y + gh * .55, gname, fontsize=FS, fontweight="bold", va="center")
        ax.plot([2, xend], [y + gh, y + gh], color="0.55", lw=.5); y += gh
        for o in outs:
            ax.text(x0 - 2, y + rh / 2, name[o], ha="right", va="center", fontsize=FS)
            for xc, (sp, _) in xs:
                r2 = R[sp][o]; e = 1 - r2
                ax.add_patch(plt.Rectangle((xc, y), cw, rh, fc=cm(nrm(e)), ec="white", lw=1.0))
                ax.text(xc + cw / 2, y + rh / 2, f"{r2:.4f}", ha="center", va="center", fontsize=FS,
                        fontweight="bold" if r2 == colmin[sp] else "normal", color="white" if e > .03 else "black")
            y += rh
        y += 1.2
    cax = fig.add_axes([108 / W, 1 - (y + 4.6) / H, 62 / W, 2.4 / H])
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap=cm, norm=nrm), cax=cax, orientation="horizontal")
    cb.set_ticks([1e-4, 1e-3, 1e-2, 1e-1], labels=["$10^{-4}$", "$10^{-3}$", "$10^{-2}$", "$10^{-1}$"]); cb.minorticks_off()
    cb.ax.tick_params(labelsize=FS - .5, length=2); cb.outline.set_linewidth(.5)
    fig.text(105 / W, 1 - (y + 3.4) / H, "shade: $1-R^2$ (log scale)", ha="right", va="center", fontsize=FS)
    fig.text(2 / W, 1 - (y + 3.4) / H, "bold: lowest $R^2$ in each regime", ha="left", va="center", fontsize=FS)
    save(fig, "fig_regimes")

if __name__ == "__main__":
    fig_residuals(); fig_error_hs(); fig_regimes(); print("ok")
