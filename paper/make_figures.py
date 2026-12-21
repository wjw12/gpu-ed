"""Regenerate the manuscript figures from archived results.

uv run --no-project --with matplotlib --with numpy --with scipy python paper/make_figures.py
"""

import csv
import io
import sys
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "examples")]
import bath_convergence as bc  # noqa: E402

CONVERGENCE = ROOT / "benchmarks" / "results" / "2026-12-09-bath-convergence"
OUT = Path(__file__).resolve().parent / "figures"
RESULTS = OUT.parent / "stage_a" / "results"
LIGHT_GREEN, ORANGE, GREEN = "#88cfbd", "#da5a11", "#006650"
INK, GRAY = "#191919", "#565656"
plt.rcParams.update(
    {
        "font.size": 8,
        "axes.labelsize": 8,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5,
        "mathtext.fontset": "cm",
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": GRAY,
        "axes.linewidth": 0.7,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": "#e6e6e6",
        "grid.linewidth": 0.6,
        "legend.frameon": False,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
    }
)
ANTINODE = 2  # builder index of the (pi,0) irrep
ABOVE, BELOW = (0, 4, "center", "bottom"), (0, -4.5, "center", "top")
LEFT, RIGHT = (-4.5, 0, "right", "center"), (4.5, 0, "left", "center")
LABEL_AT = {
    "2222": ABOVE,
    "2224": BELOW,
    "4222": ABOVE,
    "2442": LEFT,
    "4224": RIGHT,
    "2444": BELOW,
    "4442": ABOVE,
    "2332": LEFT,
    "3333": LEFT,
    "3334": ABOVE,
    "4333": RIGHT,
}


def panel_label(ax, text):
    ax.text(-0.02, 1.04, text, transform=ax.transAxes, fontweight="bold", ha="right", va="bottom")


def offsets(recs):
    """Spread patterns of equal N_b horizontally within each family."""
    count, seen, xs = {}, {}, []
    for r in recs:
        count[r["nb"]] = count.get(r["nb"], 0) + 1
    for r in recs:
        seen[r["nb"]] = seen.get(r["nb"], -1) + 1
        xs.append(r["nb"] + 0.25 * (2 * seen[r["nb"]] - count[r["nb"]] + 1))
    return xs


def convergence():
    recs = bc.records(CONVERGENCE)
    by_nodes = {tuple(r["nodes"]): r for r in recs}
    curves = [  # reference first so the 12-bath dotted line stays visible on top of it
        ((4, 4, 4, 2), LIGHT_GREEN, "-", 2.6, r"$N_b=14$ (4442)"),
        ((2, 4, 4, 2), GREEN, (0, (1.0, 1.3)), 1.4, r"$N_b=12$ (2442)"),
        ((2, 2, 2, 2), ORANGE, (0, (4, 1.5)), 1.2, r"$N_b=8$ (2222)"),
    ]
    fig, axes = plt.subplots(
        1, 3, figsize=(7.4, 2.45), gridspec_kw={"wspace": 0.5, "width_ratios": [1.3, 1.1, 0.95]}
    )
    w = np.linspace(-1.5, 1.5, 1201)
    ax = axes[0]
    for nodes, color, ls, lw, label in curves:
        a = -bc.green(by_nodes[nodes], ANTINODE, w + 1j * bc.ETA)[:, 0, 0].imag / np.pi
        ax.plot(w, a, color=color, ls=ls, lw=lw, label=label)
    ax.set_xlim(w[0], w[-1])
    ax.set_ylim(0, 0.7)
    ax.set_yticks([0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    ax.set_xticks([-1.5, -1, -0.5, 0, 0.5, 1, 1.5], ["$-1.5$", "$-1$", "$-0.5$", "0", "0.5", "1", "1.5"])
    ax.set_xlabel(r"$\omega/t$")
    ax.set_ylabel(r"$tA_{(\pi,0)}(\omega)$")
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(
        handles[::-1],
        labels[::-1],
        loc="upper right",
        handlelength=1.7,
        borderaxespad=0.2,
        labelspacing=0.3,
    )

    styles = {
        2: dict(marker="o", color=ORANGE, mfc=ORANGE),
        3: dict(marker="o", color=GRAY, mfc="white"),
        4: dict(marker="s", color=GREEN, mfc=GREEN),
    }
    marker = dict(ms=4.2, mew=1.0, ls="none")
    for ax, f, ylabel, ylim, yticks in (
        (axes[1], lambda o: o["gap_2"][1], r"lowest $(\pi,0)$ pole $/\,t$", 0.48, [0, 0.1, 0.2, 0.3, 0.4]),
        (axes[2], lambda o: o["d_wave"], r"$d$-wave pair amplitude", 0.03, [0, 0.01, 0.02, 0.03]),
    ):
        for even in (True, False):
            sel = [r for r in recs if bc.is_even(r) == even]
            xs = offsets(sel)
            ys = [f(bc.observables(r)) for r in sel]
            for x, y, r in zip(xs, ys, sel):
                ax.plot(x, y, **marker, **styles[r["nodes"][ANTINODE]])
                if ax is not axes[1]:
                    continue
                tag = "".join(map(str, r["nodes"]))
                dx, dy, ha, va = LABEL_AT[tag]
                ax.annotate(
                    tag,
                    (x, y),
                    textcoords="offset points",
                    xytext=(dx, dy),
                    ha=ha,
                    va=va,
                    fontsize=7,
                    color=GRAY,
                )
        ax.set_xlabel(r"bath orbitals $N_b$")
        ax.set_ylabel(ylabel)
        ax.set_xticks([8, 10, 12, 14])
        ax.set_xticks([9, 11, 13], minor=True)
        ax.set_xlim(7.0, 15.0)
        ax.set_ylim(0, ylim)
        ax.set_yticks(yticks)
    axes[2].legend(
        [Line2D([], [], **marker, **style) for style in styles.values()],
        ["2 levels", "3 (1 at zero)", "4 levels"],
        title="Per antinode",
        title_fontsize=7.5,
        loc="center",
        handlelength=1,
        handletextpad=0.4,
        borderpad=0,
    )
    for ax, label in zip(axes, "abc"):
        panel_label(ax, f"({label})")
    fig.savefig(OUT / "convergence.pdf")
    plt.close(fig)


def matched_results():
    """Use only the six matched comparisons. No interpolation in cluster doping."""
    with (RESULTS / "extension" / "summary.csv").open() as src:
        data = {
            (float(r["target_p"]), int(float(r["beta_fit"])), int(r["Nb"])): r for r in csv.DictReader(src)
        }
    dopings = (0.12, 0.16, 0.20)
    assert set(data) == {(p, b, n) for p in dopings for b in (50, 100) for n in (8, 12)}
    archives = {}
    for path in RESULTS.rglob("*.zip"):
        with zipfile.ZipFile(path) as z:
            for name in z.namelist():
                if name.endswith("/spectra.npz"):
                    archives[name.split("/")[0]] = path

    fig, axes = plt.subplots(
        3, 3, sharey="row", figsize=(6.4, 3.95), gridspec_kw={"height_ratios": [1, 1, 1.14]}
    )
    fig.subplots_adjust(left=0.09, right=0.99, bottom=0.115, top=0.87, hspace=0.14, wspace=0.13)
    for j, p in enumerate(dopings):
        dos, antinode, weight = axes[:, j]
        for n, color, ls in [(8, ORANGE, (0, (4, 1.6))), (12, GREEN, "-")]:
            row = data[p, 100, n]
            run = row["run"]
            with zipfile.ZipFile(archives[run]) as z:
                with np.load(io.BytesIO(z.read(run + "/spectra.npz"))) as spectra:
                    w = spectra["omega"]
                    style = dict(lw=1.25, color=color, ls=ls, label=rf"$N_b={n}$")
                    dos.plot(w, spectra["dos0.05"], **style)
                    antinode.plot(w, spectra["antinode0.05"], **style)
                    poles, values = spectra["poles"], spectra["cumulative"]
                    np.testing.assert_allclose(values[-1], float(row["abs_psi"]), atol=1e-10)
                    last = np.r_[np.diff(poles) > 0, True]
                    weight.step(
                        np.r_[0, poles[last]], np.r_[0, values[last] / values[-1]], where="post", **style
                    )
        for ax in (dos, antinode):
            ax.axvline(0, zorder=1, c=GRAY, lw=0.65, ls=":")
            ax.set(xlim=(-0.33, 0.33), xticks=[-0.3, -0.15, 0, 0.15, 0.3])
        dos.tick_params(labelbottom=False)
        dos.set(ylim=(0, 0.28), yticks=[0, 0.1, 0.2])
        antinode.set(ylim=(0, 1.36), yticks=[0, 0.5, 1])
        antinode.set_xlabel(r"$\omega/t$", labelpad=1)
        dos.set_title(rf"$p_c={p:.2f}$", fontsize=9.5, pad=4)
        # Keep the first two rows aligned on their common frequency grid.
        box = weight.get_position()
        weight.set_position([box.x0, box.y0 - 0.112, box.width, box.height])
        weight.set(xlim=(0, 1.5), xticks=[0, 0.5, 1, 1.5], ylim=(-0.05, 1.95), yticks=[0, 0.5, 1, 1.5])
        weight.axhline(1, c=GRAY, lw=0.8, zorder=1, ls=":")
        weight.axvline(0.5, c=GRAY, lw=0.7, zorder=1, ls=":")
        weight.set_xlabel(r"$\Omega/t$", labelpad=1)
    for ax, label in zip(axes[:, 0], [r"$tN(\omega)$", r"$tA_X(\omega)$", r"$I_d(\Omega)/|\psi_d|$"]):
        ax.set_ylabel(label, fontsize=10, labelpad=3)
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="lower center",
        bbox_to_anchor=(0.52, 0.935),
        ncol=2,
        handlelength=2.3,
        columnspacing=1.8,
        handletextpad=0.45,
        borderaxespad=0,
        fontsize=8.5,
    )
    fig.savefig(OUT / "spectra.pdf")
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(6.35, 2.35))
    fig.subplots_adjust(left=0.08, right=0.99, bottom=0.19, top=0.80, wspace=0.39)
    styles = [(8, ORANGE, "s"), (12, GREEN, "o")]
    for j, (ax, key, title) in enumerate(
        zip(
            axes,
            ["gap_eta005", "abs_psi", None],
            [r"(a)  $\Delta_{\rm DOS}/t$", r"(b)  $10^2|\psi_d|$", "(c)  Reduction (%)"],
        )
    ):
        ax.set_title(title, loc="left", fontsize=9.5, pad=7)
        ax.set_xticks(range(3), [f"{p:.2f}" for p in dopings])
        ax.set_xlabel(r"Cluster doping $p_c$", labelpad=3)
        ax.set_xlim(-0.42, 2.42)
        ax.xaxis.grid(False)
        ax.set_ylim([(0.035, 0.19), (1.2, 2.05), (0, 40)][j])
        for i, p in enumerate(dopings):
            for k, (n, c, marker) in enumerate(styles):
                x = i + (-0.15 if k == 0 else 0.15)
                xs = (x - 0.073, x + 0.073)
                vals = []
                for beta in (50, 100):
                    if key:
                        value = float(data[p, beta, n][key]) * (100 if j == 1 else 1)
                    else:
                        obs = ("gap_eta005", "abs_psi")[k]
                        value = 100 * (1 - float(data[p, beta, 12][obs]) / float(data[p, beta, 8][obs]))
                    vals.append(value)
                color = c if key else ("#253d63", "#985993")[k]
                ax.plot(xs, vals, lw=1, color=color)
                for b, v in enumerate(vals):
                    ax.plot(
                        xs[b],
                        v,
                        ls="none",
                        marker=marker,
                        ms=4.55,
                        mec=color,
                        mfc="white" if b == 0 else color,
                        mew=1,
                    )

    def symbol(marker, color, filled):
        return Line2D(
            [], [], ls="none", marker=marker, ms=4.55, mec=color, mfc=color if filled else "white"
        )

    # Fill identifies the frequency grid in every panel, independently of marker shape.
    key = dict(
        handler_map={tuple: HandlerTuple(ndivide=None, pad=0.35)}, handlelength=2, handletextpad=0.55
    )
    fig.legend(
        [tuple(symbol(m, INK, filled) for m in ("s", "o")) for filled in (False, True)],
        ["Open (12 fit frequencies)", "Filled (24 fit frequencies)"],
        ncol=2,
        loc="lower center",
        bbox_to_anchor=(0.51, 0.95),
        fontsize=8.5,
        columnspacing=2.5,
        borderaxespad=0,
        **key,
    )
    for j, ax in enumerate(axes):
        colors = (ORANGE, GREEN) if j < 2 else ("#253d63", "#985993")
        handles = [
            tuple(symbol(m, c, filled) for filled in (False, True)) for m, c in zip(("s", "o"), colors)
        ]
        labels = [r"$N_b=8$", r"$N_b=12$"] if j < 2 else [r"$\Delta_{\rm DOS}$", r"$|\psi_d|$"]
        ax.legend(handles, labels, loc="lower left" if j < 2 else "upper left", borderaxespad=0.2, **key)
    fig.savefig(OUT / "pairing.pdf")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    convergence()
    matched_results()
