#!/usr/bin/env python3
"""Publication-ready matplotlib figures for unified Study A (1,280 runs, 11 models).

Implements the exact visual language of `formalizations/unified/figures/` and
the `figures4papers` house style (`PALETTE`, `FigureStyle`,
`apply_publication_style`, `finalize_figure`).

Consumes `analysis/tables/*.csv` and `analysis/tables/summary_stats.json`
produced by `analysis/analyze_study_a.py`, and writes vector PDF + 300-DPI PNG
into `analysis/figures/`.

Usage:
    python3 analysis/figures/plot_study_a.py
"""
from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

# ---------------------------------------------------------------------------
# figures4papers + formalizations/unified/figures/fig_style.py house style
# ---------------------------------------------------------------------------
PALETTE = {
    "blue_main": "#0F4D92",
    "blue_secondary": "#3775BA",
    "green_1": "#DDF3DE",
    "green_2": "#AADCA9",
    "green_3": "#8BCF8B",
    "red_1": "#F6CFCB",
    "red_2": "#E9A6A1",
    "red_strong": "#B64342",
    "neutral": "#CFCECE",
    "neutral_dark": "#4D4D4D",
    "highlight": "#FFD700",
    "teal": "#42949E",
    "violet": "#9A4D8E",
    "amber": "#C97A1B",
    "slate": "#5B6F82",
    "olive": "#6B8E23",
    "plum": "#7A3E65",
    "coral": "#D96B52",
    "navy": "#1D3557",
}


@dataclass(frozen=True)
class FigureStyle:
    font_size: int = 11
    axes_linewidth: float = 1.5
    font_family: tuple[str, ...] = ("Arial", "Liberation Sans", "DejaVu Sans", "sans-serif")


def apply_publication_style(style: FigureStyle | None = None) -> None:
    st = style or FigureStyle()
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": list(st.font_family),
            "font.size": st.font_size,
            "axes.titlesize": st.font_size + 1,
            "axes.titleweight": "bold",
            "axes.labelsize": st.font_size,
            "axes.linewidth": st.axes_linewidth,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.labelsize": st.font_size - 1,
            "ytick.labelsize": st.font_size - 1,
            "legend.frameon": False,
            "legend.fontsize": st.font_size - 1.5,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def finalize_figure(
    fig: plt.Figure,
    out_path: Path | str,
    formats: list[str] | None = None,
    dpi: int = 300,
    close: bool = True,
    pad: float = 0.08,
) -> list[Path]:
    fmts = formats or ["pdf", "png"]
    base = Path(out_path)
    base.parent.mkdir(parents=True, exist_ok=True)
    saved = []
    for fmt in fmts:
        p = base.with_suffix(f".{fmt}")
        fig.savefig(p, dpi=dpi, bbox_inches="tight", pad_inches=pad)
        saved.append(p)
    if close:
        plt.close(fig)
    return saved


# ---------------------------------------------------------------------------
# Constants & helpers
# ---------------------------------------------------------------------------
HERE = Path(__file__).resolve().parents[1]
TABLES_DIR = HERE / "tables"
FIG_DIR = HERE / "figures"

M_CHECKS = 45
Q_LEVELS = np.arange(M_CHECKS + 1) / M_CHECKS

MODEL_ORDER = [
    "meta/muse-ember-1.1",
    "deepseek/deepseek-v4.1-flash-1214",
    "thinkingmachines/inkling-2-small",
    "moonshotai/kimi-k3.2-flash",
    "z-ai/glm-5.4",
    "qwen/qwen4-35b-a3b",
    "thinkingmachines/inkling-2-mini",
    "openai/gpt-6-luna",
    "google/gemma-4-26b-a4b-it",
    "nvidia/nemotron-3.5-super-vl",
    "ibm-granite/granite-4.2-8b",
]
FULL_GRID_MODELS = [
    "deepseek/deepseek-v4.1-flash-1214",
    "qwen/qwen4-35b-a3b",
    "google/gemma-4-26b-a4b-it",
]
MODEL_LABEL = {
    "meta/muse-ember-1.1": "Muse-Ember-1.1",
    "deepseek/deepseek-v4.1-flash-1214": "DeepSeek-V4.1",
    "thinkingmachines/inkling-2-small": "Inkling-2-Small*",
    "moonshotai/kimi-k3.2-flash": "Kimi-K3.2-Flash",
    "z-ai/glm-5.4": "GLM-5.4*",
    "qwen/qwen4-35b-a3b": "Qwen4-35B*",
    "thinkingmachines/inkling-2-mini": "Inkling-2-Mini",
    "openai/gpt-6-luna": "GPT-6-Luna",
    "google/gemma-4-26b-a4b-it": "Gemma-4-26B",
    "nvidia/nemotron-3.5-super-vl": "Nemotron-3.5-VL",
    "ibm-granite/granite-4.2-8b": "Granite-4.2-8B",
}
MODEL_COLORS = {
    "meta/muse-ember-1.1": PALETTE["navy"],
    "deepseek/deepseek-v4.1-flash-1214": PALETTE["blue_main"],
    "thinkingmachines/inkling-2-small": PALETTE["blue_secondary"],
    "moonshotai/kimi-k3.2-flash": PALETTE["slate"],
    "z-ai/glm-5.4": PALETTE["violet"],
    "qwen/qwen4-35b-a3b": PALETTE["teal"],
    "thinkingmachines/inkling-2-mini": PALETTE["plum"],
    "openai/gpt-6-luna": PALETTE["amber"],
    "google/gemma-4-26b-a4b-it": PALETTE["green_3"],
    "nvidia/nemotron-3.5-super-vl": PALETTE["olive"],
    "ibm-granite/granite-4.2-8b": PALETTE["red_strong"],
}
ARM_ORDER = [
    "H0",
    "I1",
    "I2",
    "I3",
    "I4",
    "I5",
    "G1",
    "G2",
    "I1+G1",
    "information",
    "control",
    "HF",
    "order",
    "all",
    "router",
    "inert",
]
ARM_LABELS = {
    "H0": "H0 (Ref)",
    "I1": "I1 (Table)",
    "I2": "I2 (Diag)",
    "I3": "I3 (Policy)",
    "I4": "I4 (Loss)",
    "I5": "I5 (Budget)",
    "G1": "G1 (AS Guard)",
    "G2": "G2 (Stop Gate)",
    "I1+G1": "I1+G1",
    "information": "Info (I1-I5)",
    "control": "Ctrl (G1-G2)",
    "HF": "HF (Full)",
    "order": "Order (I1)",
    "all": "WF: All",
    "router": "WF: Router",
    "inert": "Inert (A/A)",
}


def load_csv(name: str) -> list[dict]:
    with (TABLES_DIR / name).open() as f:
        return list(csv.DictReader(f))


def step_xy(F: np.ndarray, lo: float = -0.04, hi: float = 1.04) -> tuple[np.ndarray, np.ndarray]:
    """Exact right-continuous step plot matching fig_style.py (0 to 1 score axis)."""
    return np.concatenate([[lo], Q_LEVELS, [hi]]), np.concatenate([[0.0], F, [1.0]])


def draw_cdf_diff_panel(
    ax: plt.Axes,
    F_ref: np.ndarray,
    F_cand: np.ndarray,
    ep: dict,
    title: str,
    show_legend: bool = False,
    cand_label: str = r"$F_H$",
) -> None:
    """Formalization-exact CDF comparison panel (make_comparison.py style)."""
    xs, FR = step_xy(F_ref)
    _, FH = step_xy(F_cand)
    ax.fill_between(
        xs, FR, FH, where=FR >= FH, step="post", color=PALETTE["green_2"], alpha=0.9, label=r"$\Delta > 0$ (gain)"
    )
    ax.fill_between(
        xs, FR, FH, where=FR <= FH, step="post", color=PALETTE["red_2"], alpha=0.9, label=r"$\Delta < 0$ (loss)"
    )
    ax.step(xs, FR, where="post", color=PALETTE["neutral_dark"], lw=1.9, label=r"$F_{H_0}$")
    ax.step(xs, FH, where="post", color=PALETTE["blue_main"], lw=2.0, ls="--", label=cand_label)

    dmu = float(ep["delta_mu"])
    w1 = float(ep["W1"])
    gap = max(0.0, float(ep["mixing_gap"]))
    dp1 = float(ep["delta_p_100"])
    etype = ep["effect_type"]

    badge_col = (
        "#2E7D32"
        if etype == "positive"
        else (PALETTE["red_strong"] if etype == "negative" else (PALETTE["neutral_dark"] if etype == "null" else PALETTE["blue_main"]))
    )
    ax.text(
        0.03,
        0.96,
        f"{etype}\n"
        rf"$\Delta\mu={dmu:+.3f}$"
        "\n"
        rf"$W_1={w1:.3f}$, gap $={gap:.3f}$"
        "\n"
        rf"$\Delta p(1)={dp1:+.2f}$",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=8.2,
        color=badge_col,
        bbox=dict(facecolor="white", edgecolor=PALETTE["neutral"], alpha=0.92, boxstyle="round,pad=0.22"),
    )
    ax.set_title(title, fontsize=10.5)
    ax.set_xlim(-0.04, 1.04)
    ax.set_ylim(-0.03, 1.05)
    ax.set_xticks([0, 0.5, 1])
    ax.grid(True, linestyle="--", alpha=0.25)
    if show_legend:
        ax.legend(
            loc="center right",
            bbox_to_anchor=(0.98, 0.36),
            fontsize=8.0,
            handlelength=1.4,
            facecolor="white",
            framealpha=0.9,
        )


# ---------------------------------------------------------------------------
# Figure 1: H0 vs HF CDFs & Delta(q) across ALL 11 Models (3x4 grid + legend cell)
# ---------------------------------------------------------------------------
def plot_fig1_cdf_hf(summary: dict, ep_rows: list[dict]) -> None:
    ecdfs = summary["ecdfs"]
    ep_map = {(r["model"], r["arm"]): r for r in ep_rows}
    fig, axes = plt.subplots(3, 4, figsize=(15.5, 9.8), sharex=True, sharey=True)
    axes_flat = axes.flat

    for idx, m in enumerate(MODEL_ORDER):
        ax = axes_flat[idx]
        F0 = np.array(ecdfs[m]["H0"])
        Ff = np.array(ecdfs[m]["HF"])
        draw_cdf_diff_panel(
            ax,
            F0,
            Ff,
            ep_map[(m, "HF")],
            title=MODEL_LABEL[m],
            show_legend=False,
            cand_label=r"$F_{H_F}$",
        )
        if idx % 4 == 0:
            ax.set_ylabel(r"Empirical CDF  $\widehat{F}_H(q)$")
        if idx >= 8:
            ax.set_xlabel(r"quality score $q \in [0, 1]$")

    # 12th panel: Legend & 11-model summary card
    ax_leg = axes_flat[11]
    ax_leg.axis("off")
    handles = [
        Line2D([0], [0], color=PALETTE["neutral_dark"], lw=2.2, label=r"$F_{H_0}$ (Minimum Access)"),
        Line2D([0], [0], color=PALETTE["blue_main"], lw=2.2, ls="--", label=r"$F_{H_F}$ (Full Harness)"),
        Patch(facecolor=PALETTE["green_2"], edgecolor="none", label=r"$\Delta(q) > 0$ ($H_F$ gain)"),
        Patch(facecolor=PALETTE["red_2"], edgecolor="none", label=r"$\Delta(q) < 0$ ($H_F$ loss)"),
    ]
    ax_leg.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.02, 0.96), fontsize=9.8, frameon=False)
    et_c = Counter(ep_map[(m, "HF")]["effect_type"] for m in MODEL_ORDER)
    ax_leg.text(
        0.04,
        0.48,
        "11-Model Summary (440 runs)\n"
        f"• positive: {et_c['positive']}   • mixed: {et_c['mixed']}\n"
        f"• negative: {et_c['negative']}   • null: {et_c['null']}\n"
        "• * = mixed serving fingerprints\n"
        "• Ordered by baseline $H_0$ mean",
        transform=ax_leg.transAxes,
        va="top",
        ha="left",
        fontsize=9.2,
        color=PALETTE["neutral_dark"],
        bbox=dict(facecolor="#F8F9FA", edgecolor=PALETTE["neutral"], boxstyle="round,pad=0.45"),
    )

    fig.suptitle(
        r"Minimum ($H_0$) vs. Full Harness ($H_F$) Across All 11 Models: Empirical CDFs & $\Delta(q)=F_{H_0}(q)-F_{H_F}(q)$",
        fontsize=12.8,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    finalize_figure(fig, FIG_DIR / "fig1_cdf_comparisons_hf")


# ---------------------------------------------------------------------------
# Figure 2: 3x4 Grid of Key Candidate Arms vs H0 (I1, G1, I1+G1, WF: All)
# ---------------------------------------------------------------------------
def plot_fig2_cdf_key_arms(summary: dict, ep_rows: list[dict]) -> None:
    ecdfs = summary["ecdfs"]
    ep_map = {(r["model"], r["arm"]): r for r in ep_rows}
    key_arms = ["I1", "G1", "I1+G1", "all"]
    fig, axes = plt.subplots(len(FULL_GRID_MODELS), len(key_arms), figsize=(15.5, 9.6), sharex=True, sharey=True)

    for i, m in enumerate(FULL_GRID_MODELS):
        F0 = np.array(ecdfs[m]["H0"])
        for j, arm in enumerate(key_arms):
            ax = axes[i, j]
            Fa = np.array(ecdfs[m][arm])
            draw_cdf_diff_panel(
                ax,
                F0,
                Fa,
                ep_map[(m, arm)],
                title=f"{MODEL_LABEL[m]} — {ARM_LABELS[arm]}" if i == 0 else ARM_LABELS[arm],
                show_legend=(i == 0 and j == 0),
                cand_label=r"$F_H$",
            )
            if j == 0:
                ax.set_ylabel(f"{MODEL_LABEL[m]}\n" + r"$\widehat{F}(q)$")
            if i == len(FULL_GRID_MODELS) - 1:
                ax.set_xlabel(r"quality score $q \in [0, 1]$")

    fig.suptitle(
        r"Core 4-Arm & Workflow CDF Comparisons vs. $H_0$ (Green: $\Delta>0$ Gain, Red: $\Delta<0$ Loss)",
        fontsize=12.8,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    finalize_figure(fig, FIG_DIR / "fig2_cdf_key_arms")


# ---------------------------------------------------------------------------
# Figure 3: Effect Types Plane (Delta_mu vs W_1, All 53 comparisons, 11 models)
# ---------------------------------------------------------------------------
def plot_fig3_effect_types_plane(ep_rows: list[dict]) -> None:
    fig, ax = plt.subplots(figsize=(10.2, 6.2))
    lim = 0.42
    w = np.linspace(0, lim, 100)

    ax.fill_between(w, w, lim, color=PALETTE["blue_secondary"], alpha=0.11, lw=0)
    ax.fill_between(-w, w, lim, color=PALETTE["blue_secondary"], alpha=0.11, lw=0)
    ax.fill_between(w, 0, w, facecolor="white", edgecolor=PALETTE["neutral"], hatch="///", lw=0)
    ax.fill_between(-w, 0, w, facecolor="white", edgecolor=PALETTE["neutral"], hatch="///", lw=0)
    ax.plot(w, w, color=PALETTE["green_3"], lw=2.8, label=r"positive ($\Delta\mu = W_1$)")
    ax.plot(-w, w, color=PALETTE["red_strong"], lw=2.8, label=r"negative ($\Delta\mu = -W_1$)")
    ax.axvline(0, color=PALETTE["neutral"], lw=1.0, zorder=0)
    ax.plot(0, 0, "o", ms=7, color="black", zorder=5, clip_on=False)

    ax.text(0.0, lim * 0.90, "mixed\n" + r"$W_1 > |\Delta\mu|$", ha="center", fontsize=11.0, color=PALETTE["blue_main"])
    ax.text(lim * 0.70, lim * 0.14, "impossible\n(Prop. 2)", ha="center", fontsize=9.8, color=PALETTE["neutral_dark"])
    ax.text(-lim * 0.70, lim * 0.14, "impossible\n(Prop. 2)", ha="center", fontsize=9.8, color=PALETTE["neutral_dark"])

    annotate_targets = {
        ("nvidia/nemotron-3.5-super-vl", "HF"): ("Nemotron: HF", (-0.015, 0.052), "right"),
        ("google/gemma-4-26b-a4b-it", "I4"): ("Gemma: I4", (0.028, 0.020), "left"),
        ("qwen/qwen4-35b-a3b", "I3"): ("Qwen: I3", (-0.024, 0.048), "right"),
        ("qwen/qwen4-35b-a3b", "HF"): ("Qwen: HF", (0.042, -0.022), "left"),
        ("deepseek/deepseek-v4.1-flash-1214", "HF"): ("DeepSeek: HF", (0.012, 0.058), "left"),
        ("thinkingmachines/inkling-2-mini", "HF"): ("Inkling-Mini: HF", (-0.010, 0.088), "right"),
        ("openai/gpt-6-luna", "HF"): ("Luna: HF", (0.025, 0.052), "left"),
        ("google/gemma-4-26b-a4b-it", "HF"): ("Gemma: HF", (-0.022, 0.072), "right"),
        ("deepseek/deepseek-v4.1-flash-1214", "all"): ("DS: WF-All", (0.022, 0.018), "left"),
        ("qwen/qwen4-35b-a3b", "all"): ("Qwen: WF-All", (-0.036, 0.026), "right"),
        ("meta/muse-ember-1.1", "HF"): ("Ember: HF (null)", (0.055, 0.012), "left"),
    }

    plotted_models = set()
    for r in ep_rows:
        m = r["model"]
        arm = r["arm"]
        x, y = float(r["delta_mu"]), float(r["W1"])
        col = MODEL_COLORS[m]
        txt_col = "#2E7D32" if m == "google/gemma-4-26b-a4b-it" else col
        marker = "D" if arm == "HF" else ("s" if arm in ("all", "router") else "o")
        size = 78 if arm == "HF" else (62 if arm in ("all", "router") else 40)
        lbl = MODEL_LABEL[m] if m not in plotted_models else None
        plotted_models.add(m)
        ax.scatter(
            x, y, s=size, c=col, marker=marker, edgecolors="#1A1A1A", linewidths=0.7, zorder=6 if arm == "HF" else 5, label=lbl
        )
        if (m, arm) in annotate_targets:
            txt, (dx, dy), ha = annotate_targets[(m, arm)]
            ax.annotate(
                txt,
                xy=(x, y),
                xytext=(x + dx, y + dy),
                fontsize=8.4,
                color=txt_col,
                fontweight="bold" if arm == "HF" else "normal",
                ha=ha,
                arrowprops=dict(arrowstyle="-", color=txt_col, lw=0.8, alpha=0.75),
                zorder=8,
            )

    ax.set_xlim(-lim, lim)
    ax.set_ylim(0, lim)
    ax.set_xlabel(r"Mean Effect / Harness Lift  $\Delta\mu = \mu_H - \mu_{H_0}$")
    ax.set_ylabel(r"1-Wasserstein Distance  $W_1(F_{H_0}, F_H)$")
    ax.set_title(
        "Empirical Effect Types Across All 53 Comparisons & 11 Models (Diamond = HF, Square = Rigid Workflow)",
        pad=72,
    )
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.015), fontsize=8.3, ncol=4)
    fig.tight_layout()
    finalize_figure(fig, FIG_DIR / "fig3_effect_types_plane")


# ---------------------------------------------------------------------------
# Figure 4: Variance Bound Parabola Var(Q) <= mu(1-mu) (All 64 configurations)
# ---------------------------------------------------------------------------
def plot_fig4_variance_bound(dist_rows: list[dict]) -> None:
    fig, ax = plt.subplots(figsize=(9.8, 5.6))
    mu = np.linspace(0, 1, 201)
    bound = mu * (1 - mu)
    ax.fill_between(mu, 0, bound, color=PALETTE["blue_secondary"], alpha=0.11, lw=0)
    ax.plot(mu, bound, color=PALETTE["blue_main"], lw=2.3, label=r"Bound $\sigma^2 \leq \mu(1-\mu)$")

    by_ma = {(r["model"], r["arm"]): r for r in dist_rows}
    seen = set()
    for r in dist_rows:
        m, arm = r["model"], r["arm"]
        x, y = float(r["mu_H"]), float(r["sigma2_pop"])
        col = MODEL_COLORS[m]
        if arm == "H0":
            ax.scatter(x, y, s=85, facecolors="white", edgecolors=col, linewidths=2.0, zorder=6)
        elif arm == "HF":
            lbl = MODEL_LABEL[m] if m not in seen else None
            seen.add(m)
            ax.scatter(x, y, s=88, c=col, marker="D", edgecolors="#1A1A1A", linewidths=0.8, zorder=7, label=lbl)
            r0 = by_ma[(m, "H0")]
            x0, y0 = float(r0["mu_H"]), float(r0["sigma2_pop"])
            if abs(x - x0) + abs(y - y0) > 1e-4:
                ax.annotate(
                    "",
                    xy=(x, y),
                    xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="->", color=col, lw=1.6, shrinkA=5, shrinkB=5),
                    zorder=5,
                )
        else:
            ax.scatter(x, y, s=30, c=col, alpha=0.38, edgecolors="none", zorder=4)

    ax.text(0.50, 0.258, r"All-or-nothing boundary $\mu(1-\mu)$", ha="center", fontsize=9.8, color=PALETTE["blue_main"])
    ax.set_xlim(-0.02, 1.03)
    ax.set_ylim(-0.008, 0.288)
    ax.set_xlabel(r"Mean Quality  $\mu_H$")
    ax.set_ylabel(r"Population Variance  $\sigma_H^2 = \mathrm{Var}(Q_H)$")
    ax.set_title(
        r"Empirical $(\mu_H, \sigma_H^2)$ Across All 64 Configurations & 11 Models (Hollow = $H_0 \to$ Diamond = $H_F$)",
        pad=10,
    )
    ax.grid(True, linestyle="--", alpha=0.25)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8.8)
    fig.tight_layout()
    finalize_figure(fig, FIG_DIR / "fig4_variance_bound")


# ---------------------------------------------------------------------------
# Figure 5: Failed-Run Property-Vector Matrices + Marginal Failure Bars
# ---------------------------------------------------------------------------
def plot_fig5_failure_marginals(summary: dict) -> None:
    fvecs = summary["failed_vectors"]
    prop_ids = summary["prop_ids"]
    M = len(prop_ids)

    panels = [
        ("qwen/qwen4-35b-a3b", "H0", "Qwen4-35B* — $H_0$ Failed Runs"),
        ("qwen/qwen4-35b-a3b", "HF", "Qwen4-35B* — $H_F$ Failed Runs"),
        ("openai/gpt-6-luna", "H0", "GPT-6-Luna — $H_0$ Failed Runs"),
        ("openai/gpt-6-luna", "HF", "GPT-6-Luna — $H_F$ Failed Runs"),
    ]
    cat_bounds = [0, 9, 30, 41, 45]
    cat_names = ["Sessions (9)", "Reachability (21)", "Export (11)", "Pref (4)"]

    fig, axes = plt.subplots(2, 2, figsize=(16.0, 10.5))
    for ax, (m, arm, title) in zip(axes.flat, panels):
        mat = np.array(fvecs[m][arm], dtype=int)
        n_fail = mat.shape[0]
        for r in range(n_fail):
            y = n_fail - 1 - r
            for c in range(M):
                ok = mat[r, c] == 1
                ax.add_patch(
                    Rectangle(
                        (c, y),
                        1.0,
                        1.0,
                        facecolor=PALETTE["green_2"] if ok else PALETTE["red_strong"],
                        edgecolor="white",
                        lw=0.35,
                    )
                )
            ax.text(M + 0.5, y + 0.5, f"{mat[r].mean():.2f}", va="center", fontsize=7.5, color=PALETTE["neutral_dark"])

        for b in cat_bounds[1:-1]:
            ax.plot([b, b], [-5.2, n_fail], color="#1A1A1A", lw=1.2)
        for lo, hi, cname in zip(cat_bounds[:-1], cat_bounds[1:], cat_names):
            ax.text((lo + hi) / 2, n_fail + 0.35, cname, ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        ax.text(M + 0.5, n_fail + 0.35, r"$q$", ha="left", va="bottom", fontsize=8.5, fontweight="bold")

        zeros_rate = (mat == 0).mean(axis=0)
        base = -0.5
        scale = 4.5
        for c in range(M):
            h = scale * zeros_rate[c]
            ax.add_patch(
                Rectangle((c + 0.12, base - h), 0.76, h, facecolor=PALETTE["red_2"], edgecolor=PALETTE["red_strong"], lw=0.5)
            )
        ax.plot([0, M], [base, base], color=PALETTE["neutral_dark"], lw=0.9)
        ax.text(M + 0.5, base - scale * 0.5, "failure\nrate", va="center", fontsize=8, color=PALETTE["red_strong"])

        ax.set_xlim(-0.5, M + 4.0)
        ax.set_ylim(base - scale - 0.8, n_fail + 1.6)
        ax.axis("off")
        ax.set_title(f"{title}  (n = {n_fail}/20 failed runs)", fontsize=11.5, pad=6)

    fig.suptitle(
        r"Failure Distribution $\mathbb{P}(\Phi_H = \phi \mid S_H = 0)$: Qwen4-35B ($H_F$ Gain) vs. GPT-6-Luna ($H_F$ Loss)",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    finalize_figure(fig, FIG_DIR / "fig5_failure_marginals")


# ---------------------------------------------------------------------------
# Figure 6: Distributional Interaction Curves I_{ij}(q)
# ---------------------------------------------------------------------------
def plot_fig6_interactions(summary: dict, inter_rows: list[dict]) -> None:
    curves = summary["interaction_curves"]
    imap = {(r["model"], r["pair"]): r for r in inter_rows}
    fig, axes = plt.subplots(2, 3, figsize=(15.0, 6.8), sharex=True, sharey=True)

    pair_meta = [
        ("I1_x_G1", r"$I_{\mathrm{I1, G1}}(q) = \Delta_{\mathrm{I1+G1}} - \Delta_{\mathrm{I1}} - \Delta_{\mathrm{G1}}$"),
        ("Info_x_Ctrl", r"$I_{\mathrm{Info, Ctrl}}(q) = \Delta_{H_F} - \Delta_{\mathrm{Info}} - \Delta_{\mathrm{Ctrl}}$"),
    ]
    xs = np.concatenate([[-0.03], Q_LEVELS, [1.03]])

    for row_idx, (pair_key, row_label) in enumerate(pair_meta):
        for col_idx, m in enumerate(FULL_GRID_MODELS):
            ax = axes[row_idx, col_idx]
            I_q = np.array(curves[m][pair_key])
            ys = np.concatenate([[0.0], I_q, [0.0]])
            ax.axhline(0.0, color=PALETTE["neutral_dark"], lw=1.1, ls="--")
            ax.fill_between(xs, 0, ys, where=ys >= 0, step="post", color=PALETTE["green_2"], alpha=0.85)
            ax.fill_between(xs, 0, ys, where=ys <= 0, step="post", color=PALETTE["red_2"], alpha=0.85)
            ax.step(xs, ys, where="post", color=PALETTE["blue_main"], lw=2.0)

            ir = imap[(m, pair_key)]
            ax.text(
                0.03,
                0.95,
                rf"$\int I(q)\,dq = {float(ir['mean_interaction']):+.3f}$"
                "\n"
                rf"$I(1^-) = {float(ir['exact_success_interaction']):+.2f}$"
                "\n"
                rf"$\int |I|\,dq = {float(ir['L1_distributional_interaction']):.3f}$",
                transform=ax.transAxes,
                va="top",
                fontsize=8.8,
                bbox=dict(facecolor="white", edgecolor=PALETTE["neutral"], alpha=0.9, boxstyle="round,pad=0.25"),
            )
            if row_idx == 0:
                ax.set_title(MODEL_LABEL[m], fontsize=12)
            if col_idx == 0:
                ax.set_ylabel(row_label, fontsize=9.5)
            if row_idx == 1:
                ax.set_xlabel(r"quality score $q \in [0, 1]$")
            ax.set_xlim(-0.03, 1.03)
            ax.set_ylim(-0.68, 0.68)
            ax.set_xticks([0, 0.5, 1])
            ax.grid(True, linestyle="--", alpha=0.25)

    fig.suptitle(
        r"Distributional Feature Interactions $I_{ij}(q)$ (Eq. 15; Green = Synergy, Red = Interference)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    finalize_figure(fig, FIG_DIR / "fig6_interaction_curves")


# ---------------------------------------------------------------------------
# Figure 7: Assumption Probe (R1) -> Guard Mediation (G1) -> Outcome (mu_H) (11 Models)
# ---------------------------------------------------------------------------
def plot_fig7_assumption_spec_outcome(arm_rows: list[dict]) -> None:
    lookup = {(r["model"], r["arm"]): r for r in arm_rows}
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 6.4), sharey=True)
    y = np.arange(len(MODEL_ORDER))
    h = 0.36
    labels = [MODEL_LABEL[m] for m in MODEL_ORDER]

    panels = [
        (
            axes[0],
            "(a) Assumption Probe (R1)\nPooled Invalid AS Rate $\\widehat{r}_{R1}$ (%)",
            [float(lookup[(m, "H0")]["r1_invalid_rate"] or 0) * 100 for m in MODEL_ORDER],
            [float(lookup[(m, "HF")]["r1_invalid_rate"] or 0) * 100 for m in MODEL_ORDER],
            "Invalid Proposals (%)",
            35.0,
            "{:.1f}%",
        ),
        (
            axes[1],
            "(b) Guard Mediation (G1)\nEpisodes Dispatching Invalid AS (%)",
            [int(lookup[(m, "H0")]["invalid_dispatch_runs"]) / 20 * 100 for m in MODEL_ORDER],
            [int(lookup[(m, "HF")]["invalid_dispatch_runs"]) / 20 * 100 for m in MODEL_ORDER],
            "Episodes w/ Invalid Dispatch (%)",
            68.0,
            "{:.0f}%",
        ),
        (
            axes[2],
            "(c) Task Outcome\nMean Quality $\\mu_H$ (%)",
            [float(lookup[(m, "H0")]["mean_completeness"]) * 100 for m in MODEL_ORDER],
            [float(lookup[(m, "HF")]["mean_completeness"]) * 100 for m in MODEL_ORDER],
            "Mean Quality (%)",
            116.0,
            "{:.1f}%",
        ),
    ]

    for idx, (ax, title, v_h0, v_hf, xlabel, xmax, fmt) in enumerate(panels):
        b1 = ax.barh(
            y - h / 2, v_h0, height=h, color=PALETTE["neutral"], edgecolor=PALETTE["neutral_dark"], lw=0.9, label=r"$H_0$"
        )
        b2 = ax.barh(
            y + h / 2, v_hf, height=h, color=PALETTE["blue_main"], edgecolor="#082E58", lw=0.9, label=r"$H_F$"
        )
        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontweight="bold")
        ax.invert_yaxis()
        ax.set_xlabel(xlabel)
        ax.set_xlim(0, xmax)
        ax.set_title(title, fontsize=11.0)
        ax.grid(axis="x", linestyle="--", alpha=0.3)
        for rect, val in zip(b1, v_h0):
            if val > 0 or idx == 2:
                ax.text(
                    val + xmax * 0.014,
                    rect.get_y() + rect.get_height() / 2,
                    fmt.format(val),
                    va="center",
                    fontsize=8.0,
                    color=PALETTE["neutral_dark"],
                )
        for rect, val in zip(b2, v_hf):
            if val > 0 or idx == 2:
                ax.text(
                    val + xmax * 0.014,
                    rect.get_y() + rect.get_height() / 2,
                    fmt.format(val),
                    va="center",
                    fontsize=8.0,
                    color=PALETTE["blue_main"],
                    fontweight="bold",
                )
    axes[0].legend(loc="center right", fontsize=9.5)
    fig.suptitle(
        "Decoupling Assumption, Guard Mediation, and Outcome Across All 11 Models",
        fontsize=12.8,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    finalize_figure(fig, FIG_DIR / "fig7_assumption_spec_outcome")


# ---------------------------------------------------------------------------
# Figure 8: 16-Arm x 3-Model Heatmap + 11-Model H0 vs HF
# ---------------------------------------------------------------------------
def plot_fig8_model_arm_heatmap(arm_rows: list[dict]) -> None:
    lookup = {(r["model"], r["arm"]): r for r in arm_rows}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 7.2), gridspec_kw={"width_ratios": [1.15, 1.15]})

    mat = np.zeros((len(ARM_ORDER), len(FULL_GRID_MODELS)))
    perf_mat = np.zeros_like(mat, dtype=int)
    for i, arm in enumerate(ARM_ORDER):
        for j, m in enumerate(FULL_GRID_MODELS):
            r = lookup[(m, arm)]
            mat[i, j] = float(r["mean_completeness"])
            perf_mat[i, j] = int(r["perfect_count"])

    cmap = LinearSegmentedColormap.from_list("f4p_seq", ["#F6CFCB", "#FFFFFF", "#AADCA9", "#0F4D92"])
    im = ax1.imshow(mat, cmap=cmap, aspect="auto", vmin=0, vmax=1.0)
    ax1.set_xticks(range(len(FULL_GRID_MODELS)))
    ax1.set_xticklabels([MODEL_LABEL[m] for m in FULL_GRID_MODELS], fontweight="bold")
    ax1.set_yticks(range(len(ARM_ORDER)))
    ax1.set_yticklabels([ARM_LABELS[a] for a in ARM_ORDER])
    ax1.set_title(r"(a) Mean Quality $\mu_H$ & Exact Successes (16-Arm Grid)")
    for spine in ax1.spines.values():
        spine.set_visible(False)

    for i in range(len(ARM_ORDER)):
        for j in range(len(FULL_GRID_MODELS)):
            val = mat[i, j]
            pf = perf_mat[i, j]
            txt_color = "white" if val >= 0.80 else "#1A1A1A"
            ax1.text(
                j,
                i,
                f"{val:.3f} ({pf}/20)",
                ha="center",
                va="center",
                color=txt_color,
                fontsize=8.8,
                fontweight="bold" if ARM_ORDER[i] in ("H0", "HF") else "normal",
            )
    cbar = fig.colorbar(im, ax=ax1, fraction=0.04, pad=0.03)
    cbar.set_label(r"Mean Quality $\mu_H \in [0, 1]$")

    # Panel B: All 11 models H0 vs HF
    y = np.arange(len(MODEL_ORDER))
    h = 0.37
    h0_m = [float(lookup[(m, "H0")]["mean_completeness"]) for m in MODEL_ORDER]
    hf_m = [float(lookup[(m, "HF")]["mean_completeness"]) for m in MODEL_ORDER]
    h0_se = [float(lookup[(m, "H0")]["sd_score"]) / (45 * np.sqrt(20)) for m in MODEL_ORDER]
    hf_se = [float(lookup[(m, "HF")]["sd_score"]) / (45 * np.sqrt(20)) for m in MODEL_ORDER]
    h0_pf = [int(lookup[(m, "H0")]["perfect_count"]) for m in MODEL_ORDER]
    hf_pf = [int(lookup[(m, "HF")]["perfect_count"]) for m in MODEL_ORDER]

    b1 = ax2.barh(
        y - h / 2, h0_m, height=h, xerr=h0_se, color=PALETTE["neutral"], edgecolor=PALETTE["neutral_dark"], lw=0.9, capsize=2.5, label=r"$H_0$ (Minimum Access)"
    )
    b2 = ax2.barh(
        y + h / 2, hf_m, height=h, xerr=hf_se, color=PALETTE["blue_main"], edgecolor="#082E58", lw=0.9, capsize=2.5, label=r"$H_F$ (Full Harness)"
    )
    ax2.set_yticks(y)
    ax2.set_yticklabels([MODEL_LABEL[m] for m in MODEL_ORDER], fontweight="bold")
    ax2.invert_yaxis()
    ax2.set_xlim(0, 1.30)
    ax2.set_xlabel(r"Mean Quality $\mu_H$ (± SE, $n=20$)")
    ax2.set_title(r"(b) All 11 Models: Minimum ($H_0$) vs. Full Harness ($H_F$)")
    ax2.axvline(1.0, color=PALETTE["neutral_dark"], linestyle=":", lw=1.1, alpha=0.7)
    ax2.grid(axis="x", linestyle="--", alpha=0.3)
    ax2.legend(loc="lower right", fontsize=9.0)
    for rect, val, se, pf in zip(b1, h0_m, h0_se, h0_pf):
        ax2.text(
            val + se + 0.015,
            rect.get_y() + rect.get_height() / 2,
            f"{val:.2f} ({pf}/20)",
            va="center",
            fontsize=8.0,
            color=PALETTE["neutral_dark"],
        )
    for rect, val, se, pf in zip(b2, hf_m, hf_se, hf_pf):
        ax2.text(
            val + se + 0.015,
            rect.get_y() + rect.get_height() / 2,
            f"{val:.2f} ({pf}/20)",
            va="center",
            fontsize=8.0,
            color=PALETTE["blue_main"],
            fontweight="bold",
        )

    fig.tight_layout()
    finalize_figure(fig, FIG_DIR / "fig8_model_arm_heatmap")


# ---------------------------------------------------------------------------
# Figure 9: Two-Panel Forest Plot (11-Model HF-H0 + 10 Prespecified Primary)
# ---------------------------------------------------------------------------
def plot_fig9_primary_contrasts(contrast_rows: list[dict], hf_rows: list[dict]) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.2, 6.2), gridspec_kw={"width_ratios": [1.05, 1.0]})

    # Panel A: 11-model paired HF - H0
    y1 = np.arange(len(hf_rows))
    ax1.axvspan(-0.05, 0.05, color=PALETTE["green_1"], alpha=0.55, label=r"Material margin ($\pm 0.05$)")
    ax1.axvline(0.0, color=PALETTE["neutral_dark"], linestyle="--", lw=1.2)
    for i, r in enumerate(hf_rows):
        diff = float(r["delta_mu"])
        col = "#2E7D32" if diff > 0 else (PALETTE["red_strong"] if diff < 0 else PALETTE["neutral_dark"])
        if r["ci95_low"] != "":
            lo95, hi95 = float(r["ci95_low"]), float(r["ci95_high"])
            lob, hib = float(r["bonf11_low"]), float(r["bonf11_high"])
            ax1.plot([lob, hib], [i, i], color=col, lw=1.3, alpha=0.55, zorder=3)
            ax1.errorbar(
                diff, i, xerr=[[diff - lo95], [hi95 - diff]], fmt="o", color=col, ecolor=col, elinewidth=2.6, capsize=3.5, markersize=6.5, zorder=5
            )
            ax1.text(hib + 0.015, i, f"{diff:+.3f}", va="center", fontsize=8.4, color=col, fontweight="bold")
        else:
            ax1.plot(diff, i, "o", mfc="white", mec=col, mew=1.8, markersize=7, zorder=5)
            ax1.text(0.02, i, "0.000 (20/20 ceiling)", va="center", fontsize=8.2, color=PALETTE["neutral_dark"], style="italic")

    ax1.set_yticks(y1)
    ax1.set_yticklabels([MODEL_LABEL[r["model"]] for r in hf_rows], fontweight="bold")
    ax1.invert_yaxis()
    ax1.set_xlim(-0.56, 0.72)
    ax1.set_xlabel(r"Paired $\Delta\mu = \mu_{H_F} - \mu_{H_0}$ (Thick = 95% CI, Thin = Bonferroni-11 CI)")
    ax1.set_title("(a) Full vs. Minimum Harness Across All 11 Models")
    ax1.grid(axis="x", linestyle="--", alpha=0.25)
    ax1.legend(loc="lower left", fontsize=8.6)

    # Panel B: Original 10 prespecified Study A contrasts
    y2 = np.arange(len(contrast_rows))
    ax2.axvspan(-0.05, 0.05, color=PALETTE["green_1"], alpha=0.55)
    ax2.axvline(0.0, color=PALETTE["neutral_dark"], linestyle="--", lw=1.2)
    metric_colors = {"proposal": PALETTE["teal"], "dispatch": PALETTE["violet"], "quality": PALETTE["blue_main"]}
    seen = set()
    ytick_labels = []
    for i, r in enumerate(contrast_rows):
        m_short = MODEL_LABEL[r["model"]]
        metric = r["metric"]
        ytick_labels.append(f"{m_short} | {r['contrast']} ({metric})")
        diff = float(r["difference"])
        col = metric_colors[metric]
        lbl = f"Metric: {metric}" if metric not in seen else None
        seen.add(metric)
        if r["ci_low"] != "" and r["ci_high"] != "":
            lo, hi = float(r["ci_low"]), float(r["ci_high"])
            ax2.errorbar(
                diff, i, xerr=[[diff - lo], [hi - diff]], fmt="o", color=col, ecolor=col, elinewidth=2.2, capsize=4, markersize=6.5, label=lbl
            )
            ax2.text(hi + 0.015, i, f"{diff:+.3f} [{lo:+.2f}, {hi:+.2f}]", va="center", fontsize=8.2, color="#222222")
        else:
            ax2.plot(diff, i, "D", color=col, markersize=6.5, label=lbl)
            ax2.text(diff + 0.015, i, f"{diff:+.3f} (0/20 errors)", va="center", fontsize=8.2, color=PALETTE["neutral_dark"], style="italic")

    ax2.set_yticks(y2)
    ax2.set_yticklabels(ytick_labels, fontsize=8.8)
    ax2.invert_yaxis()
    ax2.set_xlim(-0.62, 0.68)
    ax2.set_xlabel("Candidate − Reference (Bonferroni-10 Family 95% CI)")
    ax2.set_title("(b) Prespecified Core-Grid Contrasts (10 Tests)")
    ax2.grid(axis="x", linestyle="--", alpha=0.25)
    ax2.legend(loc="upper left", fontsize=8.5)

    fig.tight_layout()
    finalize_figure(fig, FIG_DIR / "fig9_primary_contrasts_ci")


# ---------------------------------------------------------------------------
# Figure 10: Cost-Quality Tradeoff & Termination Reasons (All 11 Models)
# ---------------------------------------------------------------------------
def plot_fig10_cost_and_stops(arm_rows: list[dict], stop_rows: list[dict]) -> None:
    lookup = {(r["model"], r["arm"]): r for r in arm_rows}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.2, 6.2), gridspec_kw={"width_ratios": [1.05, 1.05]})

    for m in MODEL_ORDER:
        c0, s0 = float(lookup[(m, "H0")]["mean_cost_usd"]), float(lookup[(m, "H0")]["mean_completeness"])
        cf, sf = float(lookup[(m, "HF")]["mean_cost_usd"]), float(lookup[(m, "HF")]["mean_completeness"])
        col = MODEL_COLORS[m]
        ax1.scatter(c0, s0, s=78, facecolors="white", edgecolors=col, linewidths=2.0, zorder=4)
        ax1.scatter(cf, sf, s=84, color=col, edgecolors="#1A1A1A", linewidths=0.7, zorder=5, label=MODEL_LABEL[m])
        ax1.annotate(
            "", xy=(cf, sf), xytext=(c0, s0), arrowprops=dict(arrowstyle="->", color=col, lw=1.6, shrinkA=4, shrinkB=4), zorder=3
        )
    ax1.set_xscale("log")
    ax1.set_ylim(-0.04, 1.06)
    ax1.set_xlabel("Mean Inference Cost per Episode (USD, log scale)")
    ax1.set_ylabel(r"Mean Quality $\mu_H \in [0, 1]$")
    ax1.set_title(r"(a) Cost vs. Quality Shift (Hollow = $H_0 \to$ Solid = $H_F$)")
    ax1.grid(True, which="both", linestyle="--", alpha=0.25)
    ax1.legend(loc="lower right", fontsize=8.0, ncol=2)

    stop_keys = [
        ("submitted", "Submitted", PALETTE["blue_main"]),
        ("command_limit", "Command limit", PALETTE["teal"]),
        ("decision_limit", "Decision limit", PALETTE["green_3"]),
        ("length", "Output length", PALETTE["red_2"]),
        ("time_limit", "Time limit", PALETTE["red_strong"]),
        ("no_tool", "No tool call", PALETTE["neutral"]),
    ]
    by_model = defaultdict(lambda: defaultdict(int))
    totals = defaultdict(int)
    for r in stop_rows:
        m = r["model"]
        totals[m] += int(r["n"])
        for k, _, _ in stop_keys:
            by_model[m][k] += int(r[k])

    y = np.arange(len(MODEL_ORDER))
    left = np.zeros(len(MODEL_ORDER))
    for k, lbl, col in stop_keys:
        pcts = np.array([by_model[m][k] / totals[m] * 100 for m in MODEL_ORDER])
        ax2.barh(y, pcts, left=left, color=col, edgecolor="white", lw=0.6, label=lbl)
        left += pcts
    ax2.set_yticks(y)
    ax2.set_yticklabels([f"{MODEL_LABEL[m]} (n={totals[m]})" for m in MODEL_ORDER], fontsize=9.0)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 100)
    ax2.set_xlabel("Share of Completed Runs (%)")
    ax2.set_title("(b) Episode Termination Reasons Across All 11 Models")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, fontsize=8.5)

    fig.tight_layout()
    finalize_figure(fig, FIG_DIR / "fig10_cost_and_stops")


def main() -> None:
    apply_publication_style(FigureStyle(font_size=11, axes_linewidth=1.5))
    arm_rows = load_csv("arm_summary.csv")
    dist_rows = load_csv("distribution_summaries.csv")
    ep_rows = load_csv("effect_profiles.csv")
    inter_rows = load_csv("interactions.csv")
    contrast_rows = load_csv("primary_contrasts.csv")
    hf_rows = load_csv("hf_paired_contrasts.csv")
    stop_rows = load_csv("stop_reasons.csv")
    summary = json.loads((TABLES_DIR / "summary_stats.json").read_text())

    plot_fig1_cdf_hf(summary, ep_rows)
    plot_fig2_cdf_key_arms(summary, ep_rows)
    plot_fig3_effect_types_plane(ep_rows)
    plot_fig4_variance_bound(dist_rows)
    plot_fig5_failure_marginals(summary)
    plot_fig6_interactions(summary, inter_rows)
    plot_fig7_assumption_spec_outcome(arm_rows)
    plot_fig8_model_arm_heatmap(arm_rows)
    plot_fig9_primary_contrasts(contrast_rows, hf_rows)
    plot_fig10_cost_and_stops(arm_rows, stop_rows)
    print(f"Generated 10 unified 11-model figures (PDF + PNG) in {FIG_DIR}")


if __name__ == "__main__":
    main()
