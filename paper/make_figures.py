"""Regenerate the manuscript figure from archived results.

uv run --no-project --with matplotlib --with numpy --with scipy python paper/make_figures.py
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "examples")]
import bath_convergence as bc  # noqa: E402

CONVERGENCE = ROOT / "benchmarks" / "results" / "2026-12-09-bath-convergence"
OUT = Path(__file__).resolve().parent / "figures"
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
LABEL_AT = {"2222": ABOVE, "2224": BELOW, "4222": ABOVE, "2442": LEFT, "4224": RIGHT, "2444": BELOW,
            "4442": ABOVE, "2332": LEFT, "3333": LEFT, "3334": ABOVE, "4333": RIGHT}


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
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.45),
                             gridspec_kw={"wspace": 0.5, "width_ratios": [1.3, 1.1, 0.95]})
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
    ax.legend(handles[::-1], labels[::-1], loc="upper right", handlelength=1.7, borderaxespad=0.2,
              labelspacing=0.3)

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
                ax.annotate(tag, (x, y), textcoords="offset points", xytext=(dx, dy), ha=ha, va=va,
                            fontsize=7, color=GRAY)
        ax.set_xlabel(r"bath orbitals $N_b$")
        ax.set_ylabel(ylabel)
        ax.set_xticks([8, 10, 12, 14])
        ax.set_xticks([9, 11, 13], minor=True)
        ax.set_xlim(7.0, 15.0)
        ax.set_ylim(0, ylim)
        ax.set_yticks(yticks)
    axes[2].legend([Line2D([], [], **marker, **style) for style in styles.values()],
                   ["2 levels", "3 (one at zero)", "4 levels"],
                   title="Per antinode", title_fontsize=7.5, loc="center",
                   handlelength=1, handletextpad=0.4, borderpad=0)
    for ax, label in zip(axes, "abc"):
        panel_label(ax, f"({label})")
    fig.savefig(OUT / "convergence.pdf")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    convergence()
