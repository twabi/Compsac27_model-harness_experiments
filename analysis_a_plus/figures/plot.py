"""Regenerate the Study A+ report figures from the adjacent CSV tables."""
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
TABLES = HERE.parent / "tables"
BLUE, RED, TEAL, DARK, LIGHT, VIOLET = (
    "#0F4D92",
    "#B64342",
    "#42949E",
    "#4D4D4D",
    "#CFCECE",
    "#9A4D8E",
)
DIVERGE = LinearSegmentedColormap.from_list("checks", [RED, "#F6CFCB", "white", "#cee3f4", BLUE])
ARMS = ("H0", "HF")
LEGEND = [
    Line2D([], [], marker=marker, color=c, ls="none", label=a, ms=9)
    for marker, c, a in zip(("o", "s"), (RED, BLUE), ARMS, strict=True)
]


def table(name):
    with (TABLES / f"{name}.csv").open() as f:
        return list(csv.DictReader(f))


ALL = table("effect_profiles")
NEW = [m for m in ALL if m["study"] == "A+"]
NAMES = [m["name"] for m in NEW]


def apply_publication_style():
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
            "font.size": 15,
            "axes.titlesize": 16,
            "axes.titleweight": "bold",
            "axes.linewidth": 1.7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.labelsize": 13,
            "ytick.labelsize": 14,
            "legend.fontsize": 13,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "figure.facecolor": "white",
        }
    )


def finalize_figure(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(
            HERE / f"{name}.{ext}",
            dpi=300,
            bbox_inches="tight",
            pad_inches=0.1,
            metadata={"CreationDate": None} if ext == "pdf" else {},
        )
    plt.close(fig)


def horizontal(ax, labels, limit):
    ax.set(
        yticks=range(len(labels)), yticklabels=labels, ylim=(len(labels) - 0.5, -0.5), xlim=limit
    )
    ax.grid(axis="x", color=LIGHT, alpha=0.45)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=8)


def primary():
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 4.7), layout="constrained", width_ratios=[1.1, 1])
    horizontal(a, [f"{m['name']}  ({m['index']})" for m in NEW], (-41, 53))
    horizontal(b, ["Middle", "Middle − lower", "Middle − upper"], (-50, 16))
    for ax in (a, b):
        ax.axvline(0, color=DARK, lw=1.2)
        ax.set_xlabel("Change in mean completeness (pp)")
    a.set_title("a   Models by external index", loc="left")
    b.set_title("b   Prespecified tests", loc="left")
    for y in (1.5, 3.5):
        a.axhline(y, color=LIGHT, lw=1)
    for i, m in enumerate(NEW):
        val = 100 * float(m["d_mu"])
        if m["ci_low"]:
            a.hlines(i, 100 * float(m["ci_low"]), 100 * float(m["ci_high"]), color=BLUE, lw=2.8)
        a.plot(val, i, "o", ms=9, mfc=BLUE if m["ci_low"] else "white", mec=BLUE, mew=2)
        a.annotate(
            f"{val:+.1f}" if val else "0.0",
            (val, i),
            xytext=(0, 9),
            textcoords="offset points",
            ha="center",
            fontsize=12,
            color=BLUE,
        )
    for i, t in enumerate(table("primary_contrasts")):
        val, lo, hi, cut = (100 * float(t[k]) for k in ("estimate", "low", "high", "cutoff"))
        b.vlines(cut, i - 0.25, i + 0.25, color=RED, lw=3)
        b.hlines(i, lo, hi, color=BLUE, lw=3)
        b.plot(val, i, "o", color=BLUE, ms=10)
        b.annotate(
            f"{val:+.2f}",
            (val, i),
            xytext=(0, 10),
            textcoords="offset points",
            ha="center",
            color=BLUE,
        )
        b.text(cut + 1.6, i + 0.23, f">{cut:g}", color=RED, fontsize=12)
    finalize_figure(fig, "01_primary")


def blocks():
    data = table("block_differences")
    fig, ax = plt.subplots(figsize=(14, 4.3), layout="constrained")
    mat = np.zeros((6, 20))
    for r in data:
        if r["study"] != "A+":
            continue
        i, j = NAMES.index(r["name"]), int(r["rep"]) - 1
        mat[i, j] = int(r["HF"]) - int(r["H0"])
        if r["replacement"] == "True":
            ax.plot(j + 0.34, i - 0.34, "^", ms=6, color=DARK)
        if r["name"] == "Inkling Small" and r["single_shared"] == "False":
            ax.plot(j, i + 0.31, "_", ms=16, mew=2, color=VIOLET)
    ax.imshow(mat, aspect="auto", vmin=-45, vmax=45, cmap=DIVERGE)
    for (i, j), v in np.ndenumerate(mat):
        ax.text(
            j,
            i,
            f"{int(v):+d}" if v else "0",
            ha="center",
            va="center",
            fontsize=12,
            color="white" if abs(v) >= 35 else DARK,
        )
    ax.set(yticks=range(6), yticklabels=NAMES, xticks=range(20), xticklabels=range(1, 21))
    ax.set_title("HF − H0 in checks passed, by scheduled block", loc="left", pad=12)
    ax.legend(
        handles=[
            Patch(color=RED, label="Loss"),
            Patch(color=BLUE, label="Gain"),
            Line2D(
                [], [], ls="", marker="_", ms=17, mew=2, color=VIOLET, label="Two HF fingerprints"
            ),
            Line2D([], [], ls="", marker="^", color=DARK, label="Replacement in pair"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.11),
        ncol=4,
    )
    finalize_figure(fig, "02_blocks")


def thresholds():
    data = table("thresholds")
    fig, axs = plt.subplots(2, 3, figsize=(13, 6), sharex=True, sharey=True, layout="constrained")
    for ax, name in zip(axs.flat, NAMES, strict=True):
        d = np.array([float(r["gain"]) * 100 for r in data if r["name"] == name])
        x = np.arange(1, 46)
        ax.axhline(0, color=DARK, lw=1)
        ax.bar(x, d, width=1, color=np.where(d > 0, BLUE, RED))
        ax.set(
            xlim=(0.5, 45.5),
            ylim=(-41, 36),
            xticks=[1, 9, 18, 27, 36, 45],
            yticks=[-40, -20, 0, 20],
        )
        ax.set_title(name, loc="left")
    fig.supxlabel("Minimum number of checks required")
    fig.supylabel("Change in success probability (pp)")
    finalize_figure(fig, "03_thresholds")


def categories():
    data = table("predicate_categories")
    fig, axs = plt.subplots(1, 4, figsize=(13, 4.6), layout="constrained")
    for ax, cat, title in zip(
        axs,
        ("session", "reach", "export", "prefer"),
        ("Sessions  /  9", "Reachability  /  21", "Export  /  11", "Preference  /  4"),
        strict=True,
    ):
        horizontal(ax, NAMES if ax == axs[0] else [""] * 6, (-4, 105))
        ax.set_title(title, pad=10)
        for i, n in enumerate(NAMES):
            v = [
                100 * float(r["pass_rate"]) for r in data if r["name"] == n and r["category"] == cat
            ]
            ax.plot(v, [i - 0.085, i + 0.085], lw=2, color=DARK)
            ax.plot(v[0], i - 0.085, "o", ms=8, color=RED)
            ax.plot(v[1], i + 0.085, "s", ms=8, color=BLUE)
        ax.set_xticks([0, 50, 100])
    fig.supxlabel("Mean share of checks passed (%)")
    axs[-1].legend(handles=LEGEND, bbox_to_anchor=(1.02, 0.5), loc="center left", handletextpad=0.2)
    finalize_figure(fig, "04_categories")


def resources():
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 5.3), layout="constrained", width_ratios=[1.5, 1])
    data = table("stop_reasons")
    labels = ["submitted", "length", "time limit", "command limit", "decision limit", "no tool"]
    colors = [BLUE, RED, "#E9A6A1", TEAL, VIOLET, LIGHT]
    y = np.array([i * 2.5 + j for i in range(6) for j in (0, 1)])
    a.set(
        yticks=y,
        yticklabels=[f"{n}    H0" if a == "H0" else "HF" for n in NAMES for a in ARMS],
        xticks=[0, 5, 10, 15, 20],
        xlabel="Episodes",
        ylim=(y[-1] + 0.7, -0.7),
        xlim=(0, 20),
    )
    left = np.zeros(12)
    for label, c in zip(labels, colors, strict=True):
        v = np.array([int(r["episodes"]) for r in data if r["stop"] == label])
        a.barh(y, v, left=left, color=c, height=0.83, label=label, edgecolor="white")
        left += v
    a.set_title("a   How runs ended", loc="left")
    a.legend(
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.48, -0.14),
        columnspacing=0.9,
        handlelength=1.1,
    )
    horizontal(b, NAMES, (-0.02, 0.6))
    b.set_title("b   Cost of 20 completed runs", loc="left")
    b.set_xlabel("Billed inference (USD)")
    for i, n in enumerate(NAMES):
        x = [float(r["total_cost"]) for r in table("resources") if r["name"] == n]
        b.plot(x, [i, i], color=DARK, lw=2)
        b.plot(x[0], i, "o", ms=9, color=RED)
        b.plot(x[1], i, "s", ms=9, color=BLUE)
    b.legend(handles=LEGEND, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
    finalize_figure(fig, "05_resources")


def curves():
    data = table("curve_fits")
    fig, axs = plt.subplots(1, 2, figsize=(13, 5.5), layout="constrained", sharey=True)
    offsets = {
        "Nemotron": (7, -2),
        "Inkling Mini": (-33, -21),
        "Luna": (9, -4),
        "Inkling Small": (-35, -55),
        "Ember": (-46, 12),
        "Kimi": (-14, -36),
        "GLM": (-42, -15),
        "DeepSeek": (-17, 24),
        "Qwen": (6, 5),
    }
    for ax, panel, title in zip(
        axs, ("six", "nine"), ("a   Study A+", "b   Pooled indexed models"), strict=True
    ):
        x = np.linspace(13, 44, 200)
        ax.set(
            xlim=(10, 47),
            ylim=(-24, 27),
            xticks=[13, 19, 24, 28, 37, 44],
            xlabel="Frozen Intelligence Index",
        )
        ax.set_title(title, loc="left")
        ax.grid(axis="y", color=LIGHT, alpha=0.5)
        for r in data:
            if r["panel"] == panel:
                a, b, c = (float(r[k]) for k in ("intercept", "linear", "quadratic"))
                d = int(r["degree"])
                ax.plot(
                    x,
                    100 * (a + b * x + c * x * x),
                    color=[DARK, TEAL, VIOLET][d],
                    ls=[":", "--", "-"][d],
                    lw=2,
                    label=["Constant", "Linear", "Quadratic"][d],
                )
        for m in ALL:
            if not m["index"] or (panel == "six" and m["study"] == "A"):
                continue
            new = m["study"] == "A+"
            xy = (float(m["index"]), 100 * float(m["d_mu"]))
            ax.plot(
                *xy,
                marker="o" if new else "s",
                color=BLUE if new else RED,
                ms=9,
                mec="white",
                zorder=5,
            )
            ax.annotate(
                m["name"],
                xy,
                xytext=offsets[m["name"]],
                textcoords="offset points",
                fontsize=12,
                bbox={"facecolor": "white", "alpha": 0.87, "pad": 0.6, "edgecolor": "none"},
            )
    axs[0].set_ylabel("Change in mean completeness (pp)")
    axs[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3)
    axs[1].legend(
        handles=[
            Line2D([], [], marker=m, ls="", label=label, color=c, ms=9)
            for m, label, c in (("o", "Study A+", BLUE), ("s", "Study A", RED))
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.13),
        ncol=2,
    )
    finalize_figure(fig, "06_curves")


def failures():
    data = table("failure_marginals")
    fig, ax = plt.subplots(figsize=(13, 5.4), layout="constrained")
    mat = np.array([int(r["failures"]) for r in data]).reshape(12, 45)
    cmap = LinearSegmentedColormap.from_list("failure", ["#F6F7F9", "#F6CFCB", "#E9A6A1", RED])
    im = ax.imshow(mat, aspect="auto", vmin=0, vmax=20, cmap=cmap)
    for y in range(2, 12, 2):
        ax.axhline(y - 0.5, color="white", lw=3)
    for x in (9, 30, 41):
        ax.axvline(x - 0.5, color=DARK, lw=1.1)
    ax.set_xticks(
        [4, 19, 35, 42.5], ["Sessions (9)", "Reachability (21)", "Export (11)", "Pref. (4)"]
    )
    ax.xaxis.tick_top()
    ax.set_yticks(range(12), [f"{n}   {a}" for n in NAMES for a in ARMS])
    ax.tick_params(length=0, pad=7)
    for spine in ax.spines.values():
        spine.set_visible(False)
    bar = fig.colorbar(im, ax=ax, shrink=0.85, pad=0.025, ticks=[0, 5, 10, 15, 20])
    bar.set_label("Failed runs out of 20", labelpad=10)
    finalize_figure(fig, "07_failures")


if __name__ == "__main__":
    apply_publication_style()
    for build in (primary, blocks, thresholds, categories, resources, curves, failures):
        build()
