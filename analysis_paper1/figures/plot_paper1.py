#!/usr/bin/env python3
"""Clean, 4-regime publication-ready figures for Paper 1 (440 runs, 11 models).

Uses ONLY 4 semantic regime colors from the `figures4papers` house style so
every chart reads cleanly at conference scale without 11-color clutter:
  - G1 Strict Improvement  : deep green  (#2E7D32 / #AADCA9)
  - G2 Ceiling & Inert     : slate grey  (#5B6F82 / #CFCECE)
  - G3 Masked Erosion      : main blue   (#0F4D92 / #3775BA)
  - G4 Severe Backfire     : strong red  (#B64342 / #E9A6A1)

Consumes `analysis_paper1/tables/*.csv` and `paper1_summary.json` produced by
`analysis_paper1/analyze_paper1.py`, and writes vector PDF + 300-DPI PNG into
`analysis_paper1/figures/`.

Usage:
    python3 analysis_paper1/figures/plot_paper1.py
"""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch, Rectangle

PALETTE = {
    "blue_main": "#0F4D92",
    "blue_secondary": "#3775BA",
    "green_1": "#DDF3DE",
    "green_2": "#AADCA9",
    "green_3": "#8BCF8B",
    "green_dark": "#2E7D32",
    "red_1": "#F6CFCB",
    "red_2": "#E9A6A1",
    "red_strong": "#B64342",
    "neutral": "#CFCECE",
    "neutral_dark": "#4D4D4D",
    "slate": "#5B6F82",
    "teal": "#42949E",
    "amber": "#C97A1B",
}

REGIME_ORDER = [
    "G1_Strict_Improvement",
    "G2_Ceiling_Inert",
    "G3_Masked_Erosion",
    "G4_Severe_Backfire",
]
REGIME_COLOR = {
    "G1_Strict_Improvement": PALETTE["green_dark"],
    "G2_Ceiling_Inert": PALETTE["slate"],
    "G3_Masked_Erosion": PALETTE["blue_main"],
    "G4_Severe_Backfire": PALETTE["red_strong"],
}
REGIME_FILL = {
    "G1_Strict_Improvement": PALETTE["green_2"],
    "G2_Ceiling_Inert": PALETTE["neutral"],
    "G3_Masked_Erosion": "#C7DCF0",
    "G4_Severe_Backfire": PALETTE["red_2"],
}
REGIME_TITLE = {
    "G1_Strict_Improvement": "G1: Strict Improvement (n=3)",
    "G2_Ceiling_Inert": "G2: Ceiling & Inert (n=2)",
    "G3_Masked_Erosion": "G3: Masked Erosion (n=4)",
    "G4_Severe_Backfire": "G4: Severe Backfire (n=2)",
}
REGIME_SHORT = {
    "G1_Strict_Improvement": "G1: Strict Gain",
    "G2_Ceiling_Inert": "G2: Ceiling/Inert",
    "G3_Masked_Erosion": "G3: Masked Erosion",
    "G4_Severe_Backfire": "G4: Severe Backfire",
}


def clean_name(short: str, mixed: bool = False) -> str:
    return short.replace("-Flash", "").replace("-A4B", "").replace("-A3B", "")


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
            "legend.fontsize": st.font_size - 1,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def finalize_figure(fig: plt.Figure, out_path: Path, dpi: int = 300, pad: float = 0.08) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    for fmt in ("pdf", "png"):
        fig.savefig(out_path.with_suffix(f".{fmt}"), dpi=dpi, bbox_inches="tight", pad_inches=pad)
    plt.close(fig)


HERE = Path(__file__).resolve().parents[1]
TABLES = HERE / "tables"
FIGS = HERE / "figures"
M_CHECKS = 45
Q_LEVELS = np.arange(M_CHECKS + 1) / M_CHECKS


def load_csv(name: str) -> list[dict]:
    with (TABLES / name).open() as f:
        return list(csv.DictReader(f))


def step_xy(F: np.ndarray, lo: float = -0.03, hi: float = 1.03) -> tuple[np.ndarray, np.ndarray]:
    return np.concatenate([[lo], Q_LEVELS, [hi]]), np.concatenate([[0.0], F, [1.0]])


# ---------------------------------------------------------------------------
# Fig 1: The 4 Regimes of Model-Harness Pairs in the (Delta_mu, W_1) Plane
# ---------------------------------------------------------------------------
def plot_fig1_regime_map(model_rows: list[dict], summary: dict) -> None:
    fig, ax = plt.subplots(figsize=(9.8, 5.8))
    lim = 0.28
    w = np.linspace(0, lim, 120)

    ax.fill_between(w, w, lim, color=PALETTE["blue_secondary"], alpha=0.08, lw=0)
    ax.fill_between(-w, w, lim, color=PALETTE["blue_secondary"], alpha=0.08, lw=0)
    ax.fill_between(w, 0, w, facecolor="white", edgecolor=PALETTE["neutral"], hatch="///", lw=0)
    ax.fill_between(-w, 0, w, facecolor="white", edgecolor=PALETTE["neutral"], hatch="///", lw=0)
    ax.plot(w, w, color=PALETTE["green_3"], lw=2.6, zorder=2)
    ax.plot(-w, w, color=PALETTE["red_strong"], lw=2.6, zorder=2)
    ax.axvline(0, color=PALETTE["neutral"], lw=1.0, zorder=1)

    # Shaded soft cluster ellipses/boxes for G3 and G4
    ax.add_patch(
        FancyBboxPatch(
            (-0.072, 0.032), 0.105, 0.042, boxstyle="round,pad=0.008",
            facecolor=REGIME_FILL["G3_Masked_Erosion"], edgecolor=REGIME_COLOR["G3_Masked_Erosion"], alpha=0.22, lw=1.2, ls="--", zorder=2
        )
    )
    ax.add_patch(
        FancyBboxPatch(
            (-0.208, 0.178), 0.048, 0.036, boxstyle="round,pad=0.008",
            facecolor=REGIME_FILL["G4_Severe_Backfire"], edgecolor=REGIME_COLOR["G4_Severe_Backfire"], alpha=0.22, lw=1.2, ls="--", zorder=2
        )
    )

    offsets = {
        "Nemotron-3.5-VL": (-0.025, 0.014, "right"),
        "Qwen4-35B-A3B": (-0.018, 0.028, "right"),
        "Granite-4.2-8B": (0.048, 0.002, "left"),
        "Muse-Ember-1.1": (0.055, -0.002, "left"),
        "GLM-5.4": (-0.048, 0.004, "right"),
        "DeepSeek-V4.1-Flash": (0.036, 0.032, "left"),
        "Inkling-2-Mini": (0.012, 0.062, "center"),
        "Inkling-2-Small": (-0.055, 0.022, "right"),
        "Kimi-K3.2-Flash": (-0.018, 0.058, "right"),
        "Gemma-4-26B-A4B": (0.038, 0.032, "left"),
        "GPT-6-Luna": (-0.004, 0.044, "center"),
    }

    seen = set()
    for r in model_rows:
        g = r["regime"]
        col = REGIME_COLOR[g]
        x, y = float(r["delta_mu"]), float(r["W1"])
        lbl = REGIME_TITLE[g] if g not in seen else None
        seen.add(g)
        ax.scatter(x, y, s=115, c=col, marker="D", edgecolors="#1A1A1A", linewidths=0.9, zorder=6, label=lbl)
        dx, dy, ha = offsets[r["model_short"]]
        name = clean_name(r["model_short"], r["mixed_fingerprints"] == "True")
        ax.annotate(
            name,
            xy=(x, y),
            xytext=(x + dx, y + dy),
            ha=ha,
            va="center",
            fontsize=8.8,
            fontweight="bold",
            color=col,
            arrowprops=dict(arrowstyle="-", color=col, lw=0.9, alpha=0.75),
            zorder=8,
        )

    ax.text(0.0, 0.258, r"mixed region ($W_1 > |\Delta\mu|$)", ha="center", fontsize=10.0, color=PALETTE["blue_main"])
    ax.text(0.20, 0.045, "impossible\n(Prop. 2)", ha="center", fontsize=9.2, color=PALETTE["neutral_dark"])
    ax.text(-0.20, 0.045, "impossible\n(Prop. 2)", ha="center", fontsize=9.2, color=PALETTE["neutral_dark"])
    ax.text(
        0.50, 0.84,
        f"4 regimes explain $R^2(\\Delta\\mu) = {summary['r2_dmu_pct']}\\%$, $R^2(W_1) = {summary['r2_w1_pct']}\\%$",
        transform=ax.transAxes, ha="center", va="top", fontsize=8.8, color=PALETTE["neutral_dark"],
        bbox=dict(facecolor="white", edgecolor=PALETTE["neutral"], boxstyle="round,pad=0.30"),
    )

    ax.set_xlim(-lim, lim)
    ax.set_ylim(-0.008, lim)
    ax.set_xlabel(r"Mean Quality Shift  $\Delta\mu = \mu_{H_F} - \mu_{H_0}$")
    ax.set_ylabel(r"1-Wasserstein Distance  $W_1(F_{H_0}, F_{H_F})$")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=8.9)
    fig.tight_layout()
    finalize_figure(fig, FIGS / "p1_fig1_regime_map")


# ---------------------------------------------------------------------------
# Fig 2a: 4-Panel Regime-Average Empirical CDFs (Equal-Weight Group CDFs)
# ---------------------------------------------------------------------------
def plot_fig2_regime_cdfs(regime_rows: list[dict], summary: dict) -> None:
    rmap = {r["regime"]: r for r in regime_rows}
    fig, axes = plt.subplots(1, 4, figsize=(16.0, 4.1), sharey=True)

    for idx, (ax, g) in enumerate(zip(axes, REGIME_ORDER)):
        F0 = np.array(summary["regime_cdfs"][g]["H0"])
        Ff = np.array(summary["regime_cdfs"][g]["HF"])
        xs, FR = step_xy(F0)
        _, FH = step_xy(Ff)
        col = REGIME_COLOR[g]

        ax.fill_between(xs, FR, FH, where=FR >= FH, step="post", color=PALETTE["green_2"], alpha=0.88, label=r"$\bar{\Delta}>0$ (gain)")
        ax.fill_between(xs, FR, FH, where=FR <= FH, step="post", color=PALETTE["red_2"], alpha=0.88, label=r"$\bar{\Delta}<0$ (loss)")
        ax.step(xs, FR, where="post", color=PALETTE["neutral_dark"], lw=2.1, label=r"$\bar{F}_{H_0}$")
        ax.step(xs, FH, where="post", color=col, lw=2.2, ls="--", label=r"$\bar{F}_{H_F}$")

        rr = rmap[g]
        ax.text(
            0.04, 0.96,
            f"$\\Delta\\mu = {float(rr['delta_mu_pp']):+.1f}$ pp\n"
            f"$\\Delta p(1) = {float(rr['delta_exact_pp']):+.1f}$ pp\n"
            f"mean $W_1 = {float(rr['mean_model_W1']):.3f}$\n"
            f"W/T/L = {rr['paired_wins']}/{rr['paired_ties']}/{rr['paired_losses']}",
            transform=ax.transAxes, va="top", ha="left", fontsize=8.8, color=col, fontweight="bold",
            bbox=dict(facecolor="white", edgecolor=col, alpha=0.92, boxstyle="round,pad=0.28"),
        )
        ax.set_title(REGIME_TITLE[g], fontsize=10.8, color=col)
        ax.set_xlabel(r"quality score $q \in [0, 1]$")
        ax.set_xlim(-0.03, 1.03)
        ax.set_ylim(-0.03, 1.05)
        ax.set_xticks([0, 0.5, 1])
        ax.grid(True, linestyle="--", alpha=0.25)

    axes[0].set_ylabel(r"Equal-Weight Group CDF  $\bar{F}_g(q)$")
    handles = [
        Line2D([0], [0], color=PALETTE["neutral_dark"], lw=2.1, label=r"$\bar{F}_{H_0}$ (Minimum)"),
        Line2D([0], [0], color="#222222", lw=2.1, ls="--", label=r"$\bar{F}_{H_F}$ (Full Harness)"),
        Patch(facecolor=PALETTE["green_2"], label=r"$\bar{\Delta}(q) > 0$ (gain)"),
        Patch(facecolor=PALETTE["red_2"], label=r"$\bar{\Delta}(q) < 0$ (loss)"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.03), ncol=4, fontsize=9.2)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    finalize_figure(fig, FIGS / "p1_fig2_regime_cdfs")


# ---------------------------------------------------------------------------
# Fig 2b: 4-Archetype Individual CDF Showcase (1 Model per Regime)
# ---------------------------------------------------------------------------
def plot_fig2b_archetype_cdfs(model_rows: list[dict], summary: dict) -> None:
    mmap = {r["model"]: r for r in model_rows}
    archetypes = [
        ("qwen/qwen4-35b-a3b", "G1 Archetype: Qwen4-35B"),
        ("meta/muse-ember-1.1", "G2 Archetype: Muse-Ember-1.1"),
        ("thinkingmachines/inkling-2-mini", "G3 Archetype: Inkling-2-Mini"),
        ("openai/gpt-6-luna", "G4 Archetype: GPT-6-Luna"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(16.0, 4.1), sharey=True)

    for ax, (m, title) in zip(axes, archetypes):
        r = mmap[m]
        col = REGIME_COLOR[r["regime"]]
        F0 = np.array(summary["model_cdfs"][m]["H0"])
        Ff = np.array(summary["model_cdfs"][m]["HF"])
        xs, FR = step_xy(F0)
        _, FH = step_xy(Ff)
        ax.fill_between(xs, FR, FH, where=FR >= FH, step="post", color=PALETTE["green_2"], alpha=0.88)
        ax.fill_between(xs, FR, FH, where=FR <= FH, step="post", color=PALETTE["red_2"], alpha=0.88)
        ax.step(xs, FR, where="post", color=PALETTE["neutral_dark"], lw=2.1)
        ax.step(xs, FH, where="post", color=col, lw=2.2, ls="--")
        ax.text(
            0.04, 0.96,
            f"{r['effect_type']}\n"
            f"$\\Delta\\mu = {float(r['delta_mu_pp']):+.1f}$ pp\n"
            f"$\\Delta p(1) = {float(r['delta_exact_pp']):+.1f}$ pp\n"
            f"$W_1 = {float(r['W1']):.3f}$, gap $={float(r['mixing_gap']):.3f}$",
            transform=ax.transAxes, va="top", ha="left", fontsize=8.6, color=col, fontweight="bold",
            bbox=dict(facecolor="white", edgecolor=col, alpha=0.92, boxstyle="round,pad=0.26"),
        )
        ax.set_title(title, fontsize=10.5, color=col)
        ax.set_xlabel(r"quality score $q \in [0, 1]$")
        ax.set_xlim(-0.03, 1.03)
        ax.set_ylim(-0.03, 1.05)
        ax.set_xticks([0, 0.5, 1])
        ax.grid(True, linestyle="--", alpha=0.25)

    axes[0].set_ylabel(r"Empirical CDF  $\widehat{F}_H(q)$")
    handles = [
        Line2D([0], [0], color=PALETTE["neutral_dark"], lw=2.1, label=r"$F_{H_0}$ (Minimum)"),
        Line2D([0], [0], color="#222222", lw=2.1, ls="--", label=r"$F_{H_F}$ (Full Harness)"),
        Patch(facecolor=PALETTE["green_2"], label=r"$\Delta(q) > 0$ (gain)"),
        Patch(facecolor=PALETTE["red_2"], label=r"$\Delta(q) < 0$ (loss)"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.03), ncol=4, fontsize=9.2)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    finalize_figure(fig, FIGS / "p1_fig2b_archetype_cdfs")


# ---------------------------------------------------------------------------
# Fig 3: What Bare Mean Scores Hide (Mean vs Exact + 4-Color Variance Parabola)
# ---------------------------------------------------------------------------
def plot_fig3_bare_means_vs_distributions(model_rows: list[dict]) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.4, 5.8), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Panel A: Mean shift vs Exact-success shift grouped cleanly by G1-G4
    y_pos = []
    y_labels = []
    dividers = []
    cur = 0.0
    for g_idx, g in enumerate(REGIME_ORDER):
        sub = [r for r in model_rows if r["regime"] == g]
        if g_idx > 0:
            dividers.append(cur - 0.35)
        for r in sub:
            y_pos.append(cur)
            y_labels.append(clean_name(r["model_short"], r["mixed_fingerprints"] == "True"))
            cur += 1.0
        cur += 0.65

    ax1.axvline(0, color=PALETTE["neutral_dark"], lw=1.2)
    for dv in dividers:
        ax1.axhline(dv, color=PALETTE["neutral"], ls=":", lw=1.1)

    h = 0.36
    for y, r in zip(y_pos, model_rows):
        col = REGIME_COLOR[r["regime"]]
        fill = REGIME_FILL[r["regime"]]
        dm = float(r["delta_mu_pp"])
        de = float(r["delta_exact_pp"])
        ax1.barh(y - h / 2, dm, height=h, color=fill, edgecolor=col, lw=1.1)
        ax1.barh(y + h / 2, de, height=h, color=col, edgecolor="#1A1A1A", lw=0.7)
        # Highlight big hidden gaps (G3 Inkling Mini/Small, DeepSeek, Granite)
        if abs(de - dm) >= 6.0 or r["model_short"] == "Granite-4.2-8B":
            x_txt = min(dm, de) - 1.0 if min(dm, de) < 0 else max(dm, de) + 1.0
            ha = "right" if min(dm, de) < 0 else "left"
            if r["model_short"] == "Granite-4.2-8B":
                ax1.text(max(dm, de) + 1.2, y, "0/20 exact", va="center", ha="left", fontsize=8.0, color=col, fontweight="bold")
            elif r["regime"] == "G3_Masked_Erosion":
                ax1.text(x_txt, y + h / 2, f"{de:+.0f} pp", va="center", ha=ha, fontsize=8.0, color=col, fontweight="bold")

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(y_labels, fontweight="bold", fontsize=9.2)
    ax1.invert_yaxis()
    ax1.set_xlim(-32, 29)
    ax1.set_xlabel("Change Under $H_F$ vs. $H_0$ (percentage points)")
    ax1.set_title("(a) Mean Shift $\\Delta\\mu$ (Light) vs. Exact Success $\\Delta p(1)$ (Solid)")
    ax1.grid(axis="x", linestyle="--", alpha=0.25)
    leg_a = [
        Patch(facecolor="#D9E6F2", edgecolor=PALETTE["blue_main"], lw=1.1, label=r"Mean lift $\Delta\mu$ (bare score)"),
        Patch(facecolor=PALETTE["blue_main"], edgecolor="#1A1A1A", lw=0.7, label=r"Exact success $\Delta p(1.0)$"),
    ]
    ax1.legend(handles=leg_a, loc="lower right", fontsize=8.5)

    # Panel B: Variance Bound Parabola colored strictly by the 4 regimes (4 legend entries!)
    mu = np.linspace(0, 1, 201)
    ax2.fill_between(mu, 0, mu * (1 - mu), color=PALETTE["blue_secondary"], alpha=0.09, lw=0)
    ax2.plot(mu, mu * (1 - mu), color=PALETTE["neutral_dark"], lw=1.8, ls="--")
    ax2.text(0.50, 0.257, r"All-or-nothing bound $\sigma^2 \leq \mu(1-\mu)$", ha="center", fontsize=9.2, color=PALETTE["neutral_dark"])

    seen = set()
    tag_offsets = {
        "Nemotron-3.5-VL": (-0.03, 0.014, "right"),
        "Qwen4-35B-A3B": (0.018, 0.038, "left"),
        "Granite-4.2-8B": (0.03, 0.014, "left"),
        "DeepSeek-V4.1-Flash": (-0.16, -0.014, "right"),
        "Inkling-2-Mini": (-0.03, 0.018, "right"),
        "GPT-6-Luna": (-0.01, -0.022, "center"),
        "Gemma-4-26B-A4B": (-0.03, 0.018, "right"),
    }
    for r in model_rows:
        g = r["regime"]
        col = REGIME_COLOR[g]
        x0, y0 = float(r["h0_mu"]), float(r["h0_var_pop"])
        xf, yf = float(r["hf_mu"]), float(r["hf_var_pop"])
        lbl = REGIME_SHORT[g] if g not in seen else None
        seen.add(g)
        ax2.scatter(x0, y0, s=75, facecolors="white", edgecolors=col, linewidths=2.0, zorder=5)
        ax2.scatter(xf, yf, s=85, c=col, marker="D", edgecolors="#1A1A1A", linewidths=0.8, zorder=6, label=lbl)
        if abs(xf - x0) + abs(yf - y0) > 1e-4:
            ax2.annotate("", xy=(xf, yf), xytext=(x0, y0), arrowprops=dict(arrowstyle="->", color=col, lw=1.7, shrinkA=4, shrinkB=4), zorder=4)
        if r["model_short"] in tag_offsets:
            dx, dy, ha = tag_offsets[r["model_short"]]
            ax2.annotate(
                clean_name(r["model_short"]),
                xy=(xf, yf),
                xytext=(xf + dx, yf + dy),
                fontsize=8.0,
                color=col,
                fontweight="bold",
                ha=ha,
                arrowprops=dict(arrowstyle="-", color=col, lw=0.7, alpha=0.65),
            )

    ax2.set_xlim(-0.02, 1.03)
    ax2.set_ylim(-0.008, 0.285)
    ax2.set_xlabel(r"Mean Quality $\mu_H$  (Hollow $= H_0 \to$ Diamond $= H_F$)")
    ax2.set_ylabel(r"Population Variance $\sigma_H^2 = \mathrm{Var}(Q_H)$")
    ax2.set_title("(b) Variance Structure Across the 4 Regimes")
    ax2.grid(True, linestyle="--", alpha=0.25)
    ax2.legend(loc="upper left", fontsize=8.6)

    fig.tight_layout()
    finalize_figure(fig, FIGS / "p1_fig3_bare_means_vs_distributions")


# ---------------------------------------------------------------------------
# Fig 4: Group-Level Mechanisms (Operational BGP Layers + Incapability Probes)
# ---------------------------------------------------------------------------
def plot_fig4_regime_mechanisms(cat_rows: list[dict], probe_rows: list[dict]) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.6, 5.4), gridspec_kw={"width_ratios": [1.1, 1.05]})

    # Panel A: 4 Regimes x 4 BGP Operational Layers (Delta pass rate)
    cmap = {(r["regime"], r["category"]): float(r["delta_pp"]) for r in cat_rows}
    cats = ["session", "reach", "export", "prefer"]
    cat_labels = ["Sessions\n(9 checks)", "Reachability\n(21 checks)", "Export Policy\n(11 checks)", "Preference\n(4 checks)"]
    x = np.arange(len(cats))
    w = 0.19
    ax1.axhline(0, color=PALETTE["neutral_dark"], lw=1.2)
    for k, g in enumerate(REGIME_ORDER):
        vals = [cmap[(g, c)] for c in cats]
        col = REGIME_COLOR[g]
        bars = ax1.bar(x + (k - 1.5) * w, vals, width=w, color=col, edgecolor="#1A1A1A", lw=0.6, label=REGIME_SHORT[g])
        for rect, v in zip(bars, vals):
            if abs(v) >= 3.0:
                va = "bottom" if v >= 0 else "top"
                off = 0.6 if v >= 0 else -0.6
                ax1.text(rect.get_x() + rect.get_width() / 2, v + off, f"{v:+.1f}", ha="center", va=va, fontsize=7.6, color=col, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(cat_labels, fontweight="bold")
    ax1.set_ylim(-28, 19)
    ax1.set_ylabel("Mean Pass-Rate Shift Under $H_F$ (pp)")
    ax1.set_title("(a) Where Each Regime Gains or Loses Across BGP Layers")
    ax1.grid(axis="y", linestyle="--", alpha=0.3)
    ax1.legend(loc="lower left", ncol=2, fontsize=8.4)

    # Panel B: Baseline vs HF Incapability Probes (R1, R2, R3) by Regime
    pmap = {(r["regime"], r["probe"]): r for r in probe_rows}
    probes = [("R1", "R1: Invalid AS\n(Targeted by I1/E1)"), ("R2", "R2: FRR Diagnostics\n(Targeted by I2)"), ("R3", "R3: Missing Policy\n(Targeted by I3)")]
    x2 = np.arange(len(REGIME_ORDER))
    w2 = 0.25
    probe_cols = [PALETTE["blue_main"], PALETTE["amber"], PALETTE["teal"]]
    ax2.axhline(0, color=PALETTE["neutral_dark"], lw=1.2)
    for k, ((pid, plbl), pcol) in enumerate(zip(probes, probe_cols)):
        deltas = [float(pmap[(g, pid)]["delta_pp"]) for g in REGIME_ORDER]
        base_vals = [float(pmap[(g, pid)]["rate_H0_pct"]) for g in REGIME_ORDER]
        bars = ax2.bar(x2 + (k - 1) * w2, deltas, width=w2, color=pcol, edgecolor="#1A1A1A", lw=0.6, label=plbl)
        for rect, d, b0 in zip(bars, deltas, base_vals):
            if abs(d) >= 1.5 or b0 >= 9.0:
                va = "bottom" if d >= 0 else "top"
                off = 0.6 if d >= 0 else -0.6
                ax2.text(
                    rect.get_x() + rect.get_width() / 2, d + off,
                    f"{d:+.1f}\n(H0:{b0:.0f}%)",
                    ha="center", va=va, fontsize=7.3, color=pcol, fontweight="bold",
                )
    ax2.set_xticks(x2)
    ax2.set_xticklabels([REGIME_SHORT[g].replace(": ", "\n") for g in REGIME_ORDER], fontweight="bold", fontsize=8.8)
    ax2.set_ylim(-20, 15)
    ax2.set_ylabel("Probe Error-Rate Shift: $H_F - H_0$ (pp)")
    ax2.set_title("(b) Why Each Regime Behaves Differently (Incapability Probes)")
    ax2.grid(axis="y", linestyle="--", alpha=0.3)
    ax2.legend(loc="lower right", fontsize=8.0)

    fig.tight_layout()
    finalize_figure(fig, FIGS / "p1_fig4_regime_mechanisms")


# ---------------------------------------------------------------------------
# Fig 5: Equal Mean Drop, Different Collapse Geometry (G4: Gemma vs Luna HF)
# ---------------------------------------------------------------------------
def plot_fig5_failure_anatomy_g4(summary: dict) -> None:
    fvecs = summary["failed_vectors"]
    M = len(summary["prop_ids"])
    panels = [
        ("google/gemma-4-26b-a4b-it", "HF", "Gemma-4-26B ($H_F$): $\\Delta\\mu = -17.9$ pp (Repetition Loops & Policy Trap)"),
        ("openai/gpt-6-luna", "HF", "GPT-6-Luna ($H_F$): $\\Delta\\mu = -18.9$ pp (Selective Reachability Collapse)"),
    ]
    cat_bounds = [0, 9, 30, 41, 45]
    cat_names = ["Sessions (9)", "Reachability (21)", "Export (11)", "Pref (4)"]

    fig, axes = plt.subplots(1, 2, figsize=(16.0, 6.2))
    for ax, (m, arm, title) in zip(axes, panels):
        mat = np.array(fvecs[m][arm], dtype=int)
        n_fail = mat.shape[0]
        for r in range(n_fail):
            y = n_fail - 1 - r
            for c in range(M):
                ok = mat[r, c] == 1
                ax.add_patch(
                    Rectangle((c, y), 1.0, 1.0, facecolor=PALETTE["green_2"] if ok else PALETTE["red_strong"], edgecolor="white", lw=0.35)
                )
            ax.text(M + 0.5, y + 0.5, f"{mat[r].mean():.2f}", va="center", fontsize=7.6, color=PALETTE["neutral_dark"])

        for b in cat_bounds[1:-1]:
            ax.plot([b, b], [-5.2, n_fail], color="#1A1A1A", lw=1.2)
        for lo, hi, cname in zip(cat_bounds[:-1], cat_bounds[1:], cat_names):
            ax.text((lo + hi) / 2, n_fail + 0.4, cname, ha="center", va="bottom", fontsize=8.8, fontweight="bold")
        ax.text(M + 0.5, n_fail + 0.4, r"$q$", ha="left", va="bottom", fontsize=8.8, fontweight="bold")

        zeros_rate = (mat == 0).mean(axis=0)
        base = -0.5
        scale = 4.6
        for c in range(M):
            h = scale * zeros_rate[c]
            ax.add_patch(Rectangle((c + 0.12, base - h), 0.76, h, facecolor=PALETTE["red_2"], edgecolor=PALETTE["red_strong"], lw=0.5))
        ax.plot([0, M], [base, base], color=PALETTE["neutral_dark"], lw=0.9)
        ax.text(M + 0.5, base - scale * 0.5, "failure\nrate", va="center", fontsize=8.2, color=PALETTE["red_strong"])

        ax.set_xlim(-0.5, M + 4.2)
        ax.set_ylim(base - scale - 0.8, n_fail + 1.8)
        ax.axis("off")
        ax.set_title(f"{title}\n(n = {n_fail}/20 failed runs)", fontsize=10.6, pad=6)

    fig.tight_layout()
    finalize_figure(fig, FIGS / "p1_fig5_failure_anatomy_g4")


# ---------------------------------------------------------------------------
# Fig 6: Model Ranking Reversals (H0 -> HF) & Regime-Grouped Paired 95% CIs
# ---------------------------------------------------------------------------
def plot_fig6_ranking_and_ci(rank_rows: list[dict], model_rows: list[dict], summary: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.4, 6.2), gridspec_kw={"width_ratios": [0.95, 1.15]})

    # Panel A: Slopegraph of Exact-Success Rank under H0 vs HF
    for r in rank_rows:
        g = r["regime"]
        col = REGIME_COLOR[g]
        r0 = int(r["rank_H0_exact"])
        rf = int(r["rank_HF_exact"])
        shifted = r0 != rf
        lw = 2.4 if shifted else 1.2
        alpha = 0.95 if shifted else 0.45
        ax1.plot([0, 1], [r0, rf], "-o", color=col, lw=lw, alpha=alpha, ms=6.5)
        name = clean_name(r["model_short"])
        ax1.text(-0.04, r0, f"#{r0} {name} ({float(r['H0_exact_pp']):.0f}%)", ha="right", va="center", fontsize=8.4, color=col, fontweight="bold" if shifted else "normal")
        sh_str = f" ({r0 - rf:+d})" if shifted else ""
        ax1.text(1.04, rf, f"#{rf} {name} ({float(r['HF_exact_pp']):.0f}%){sh_str}", ha="left", va="center", fontsize=8.4, color=col, fontweight="bold" if shifted else "normal")

    ax1.set_xlim(-0.82, 1.88)
    ax1.set_ylim(11.7, 0.3)
    ax1.set_xticks([0, 1])
    ax1.set_xticklabels([r"Rank Under $H_0$ (Exact)", r"Rank Under $H_F$ (Exact)"], fontweight="bold", fontsize=9.8)
    ax1.set_yticks([])
    for sp in ("left", "bottom"):
        ax1.spines[sp].set_visible(False)
    ax1.set_title(f"(a) Switching Harness Re-Ranks Models ({summary['rank_reversals_ex']}/55 Pairs Flip)")

    # Panel B: Regime-grouped paired 95% CI forest plot
    y_pos = []
    y_labels = []
    dividers = []
    cur = 0.0
    for g_idx, g in enumerate(REGIME_ORDER):
        sub = [r for r in model_rows if r["regime"] == g]
        if g_idx > 0:
            dividers.append(cur - 0.35)
        for r in sub:
            y_pos.append(cur)
            y_labels.append(clean_name(r["model_short"], r["mixed_fingerprints"] == "True"))
            cur += 1.0
        cur += 0.65

    ax2.axvspan(-5, 5, color=PALETTE["green_1"], alpha=0.55, label=r"Material margin ($\pm 5$ pp)")
    ax2.axvline(0, color=PALETTE["neutral_dark"], ls="--", lw=1.2)
    for dv in dividers:
        ax2.axhline(dv, color=PALETTE["neutral"], ls=":", lw=1.1)

    for y, r in zip(y_pos, model_rows):
        col = REGIME_COLOR[r["regime"]]
        d = float(r["delta_mu_pp"])
        if r["ci95_low_pp"] != "":
            lo, hi = float(r["ci95_low_pp"]), float(r["ci95_high_pp"])
            ax2.errorbar(d, y, xerr=[[d - lo], [hi - d]], fmt="D", color=col, ecolor=col, elinewidth=2.3, capsize=3.5, markersize=6.2)
            ax2.text(
                hi + 1.5, y, f"{d:+.1f} pp  ({r['wins']}/{r['ties']}/{r['losses']})",
                va="center", fontsize=8.2, color=col, fontweight="bold",
                bbox=dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.85),
            )
        else:
            ax2.plot(0, y, "o", mfc="white", mec=col, mew=1.8, ms=7)
            ax2.text(2.0, y, "0.0 pp (20/20 ceiling)", va="center", fontsize=8.2, color=col, style="italic")

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(y_labels, fontweight="bold", fontsize=9.0)
    ax2.invert_yaxis()
    ax2.set_xlim(-44, 72)
    ax2.set_xlabel(r"Paired $\Delta\mu$ (pp, Unadjusted 95% Block Bootstrap CI; W/T/L)")
    ax2.set_title(f"(b) Regime-Grouped Paired Effects (Model × Harness = {summary['interaction_ratio']}× Main)")
    ax2.grid(axis="x", linestyle="--", alpha=0.25)
    ax2.legend(loc="lower right", fontsize=8.6)

    fig.tight_layout()
    finalize_figure(fig, FIGS / "p1_fig6_ranking_and_ci")


# ---------------------------------------------------------------------------
# Fig 7 (New for RQ2): Single-Feature & Subset Ablation Across 3 Representatives
# ---------------------------------------------------------------------------
def plot_fig_feature_ablation() -> None:
    eff_path = HERE.parent / "analysis" / "tables" / "effect_profiles.csv"
    with eff_path.open() as f:
        rows = list(csv.DictReader(f))
    lookup = {(r["model_short"], r["arm"]): float(r["delta_mu"]) * 100.0 for r in rows}

    reps = [
        ("Qwen4-35B-A3B", "G1_Strict_Improvement", "Qwen4-35B"),
        ("DeepSeek-V4.1-Flash", "G3_Masked_Erosion", "DeepSeek-V4.1"),
        ("Gemma-4-26B-A4B", "G4_Severe_Backfire", "Gemma-4-26B"),
    ]
    arms = [
        ("I1", "I1\n(AS Table)"),
        ("I2", "I2\n(Diag.)"),
        ("I3", "I3\n(Policy)"),
        ("I4", "I4\n(Drop)"),
        ("I5", "I5\n(Budget)"),
        ("G1", "E1\n(AS Guard)"),
        ("G2", "E2\n(Stop Gate)"),
        ("I1+G1", "I1+E1"),
        ("information", "Info\n(I1–I5)"),
        ("control", "Ctrl\n(E1+E2)"),
        ("HF", "HF\n(Full)"),
    ]

    fig, ax = plt.subplots(figsize=(15.4, 4.8))
    x = np.arange(len(arms))
    w = 0.26
    ax.axhline(0, color=PALETTE["neutral_dark"], lw=1.2)
    ax.axvline(6.5, color=PALETTE["neutral_dark"], ls="--", lw=1.1, alpha=0.65)
    ax.text(3.0, 25.8, "Single Features (vs. $H_0$)", ha="center", va="top", fontsize=9.6, fontweight="bold", color=PALETTE["neutral_dark"])
    ax.text(8.5, 25.8, "Combined Subsets & Full Bundle (vs. $H_0$)", ha="center", va="top", fontsize=9.6, fontweight="bold", color=PALETTE["neutral_dark"])

    for k, (mshort, g, lbl) in enumerate(reps):
        col = REGIME_COLOR[g]
        vals = [lookup[(mshort, a)] for a, _ in arms]
        bars = ax.bar(x + (k - 1) * w, vals, width=w, color=col, edgecolor="#1A1A1A", lw=0.6, label=lbl)
        for rect, v in zip(bars, vals):
            if abs(v) >= 8.0:
                va = "bottom" if v >= 0 else "top"
                off = 0.7 if v >= 0 else -0.7
                ax.text(rect.get_x() + rect.get_width() / 2, v + off, f"{v:+.0f}", ha="center", va=va, fontsize=7.6, color=col, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([albl for _, albl in arms], fontweight="bold", fontsize=9.0)
    ax.set_ylim(-25.5, 27.5)
    ax.set_ylabel(r"Mean Quality Shift  $\Delta\mu$ vs. $H_0$ (pp)")
    ax.grid(axis="y", linestyle="--", alpha=0.28)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, fontsize=9.4)
    fig.tight_layout()
    finalize_figure(fig, FIGS / "p1_fig_feature_ablation")


# ---------------------------------------------------------------------------
# Standalone single-column splits (Mean vs Exact, BGP Layers, Incapability Probes)
# ---------------------------------------------------------------------------
def plot_standalone_splits(model_rows: list[dict], cat_rows: list[dict], probe_rows: list[dict]) -> None:
    # 1. Mean Shift vs. Exact Success (former Fig 8a)
    fig, ax1 = plt.subplots(figsize=(7.8, 4.9))
    y_pos, y_labels, dividers = [], [], []
    cur = 0.0
    for g_idx, g in enumerate(REGIME_ORDER):
        sub = [r for r in model_rows if r["regime"] == g]
        if g_idx > 0:
            dividers.append(cur - 0.35)
        for r in sub:
            y_pos.append(cur)
            y_labels.append(clean_name(r["model_short"], r["mixed_fingerprints"] == "True"))
            cur += 1.0
        cur += 0.65

    ax1.axvline(0, color=PALETTE["neutral_dark"], lw=1.2)
    for dv in dividers:
        ax1.axhline(dv, color=PALETTE["neutral"], ls=":", lw=1.1)

    h = 0.36
    for y, r in zip(y_pos, model_rows):
        col = REGIME_COLOR[r["regime"]]
        fill = REGIME_FILL[r["regime"]]
        dm = float(r["delta_mu_pp"])
        de = float(r["delta_exact_pp"])
        ax1.barh(y - h / 2, dm, height=h, color=fill, edgecolor=col, lw=1.1)
        ax1.barh(y + h / 2, de, height=h, color=col, edgecolor="#1A1A1A", lw=0.7)
        if abs(de - dm) >= 6.0 or r["model_short"] == "Granite-4.2-8B":
            x_txt = min(dm, de) - 1.0 if min(dm, de) < 0 else max(dm, de) + 1.0
            ha = "right" if min(dm, de) < 0 else "left"
            if r["model_short"] == "Granite-4.2-8B":
                ax1.text(max(dm, de) + 1.2, y, "0/20 exact", va="center", ha="left", fontsize=8.4, color=col, fontweight="bold")
            elif r["regime"] == "G3_Masked_Erosion":
                ax1.text(x_txt, y + h / 2, f"{de:+.0f} pp", va="center", ha=ha, fontsize=8.4, color=col, fontweight="bold")

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(y_labels, fontweight="bold", fontsize=9.5)
    ax1.invert_yaxis()
    ax1.set_xlim(-32, 29)
    ax1.set_xlabel("Change Under $H_F$ vs. $H_0$ (percentage points)")
    ax1.grid(axis="x", linestyle="--", alpha=0.25)
    leg_a = [
        Patch(facecolor="#D9E6F2", edgecolor=PALETTE["blue_main"], lw=1.1, label=r"Mean lift $\Delta\mu$ (bare score)"),
        Patch(facecolor=PALETTE["blue_main"], edgecolor="#1A1A1A", lw=0.7, label=r"Exact success $\Delta p(1.0)$"),
    ]
    ax1.legend(handles=leg_a, loc="lower right", fontsize=8.8)
    fig.tight_layout()
    finalize_figure(fig, FIGS / "p1_fig3a_mean_vs_exact")

    # 2. BGP Operational Layers (former Fig 9a)
    fig, ax1 = plt.subplots(figsize=(7.6, 4.3))
    cmap = {(r["regime"], r["category"]): float(r["delta_pp"]) for r in cat_rows}
    cats = ["session", "reach", "export", "prefer"]
    cat_labels = ["Sessions\n(9 checks)", "Reachability\n(21 checks)", "Export Policy\n(11 checks)", "Preference\n(4 checks)"]
    x = np.arange(len(cats))
    w = 0.19
    ax1.axhline(0, color=PALETTE["neutral_dark"], lw=1.2)
    for k, g in enumerate(REGIME_ORDER):
        vals = [cmap[(g, c)] for c in cats]
        col = REGIME_COLOR[g]
        bars = ax1.bar(x + (k - 1.5) * w, vals, width=w, color=col, edgecolor="#1A1A1A", lw=0.6, label=REGIME_SHORT[g])
        for rect, v in zip(bars, vals):
            if abs(v) >= 3.0:
                va = "bottom" if v >= 0 else "top"
                off = 0.6 if v >= 0 else -0.6
                ax1.text(rect.get_x() + rect.get_width() / 2, v + off, f"{v:+.1f}", ha="center", va=va, fontsize=8.0, color=col, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(cat_labels, fontweight="bold", fontsize=9.4)
    ax1.set_ylim(-28, 19)
    ax1.set_ylabel("Mean Pass-Rate Shift Under $H_F$ (pp)")
    ax1.grid(axis="y", linestyle="--", alpha=0.3)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=8.6)
    fig.tight_layout()
    finalize_figure(fig, FIGS / "p1_fig4a_bgp_layers")

    # 3. Incapability Probes (former Fig 9b)
    fig, ax2 = plt.subplots(figsize=(7.6, 4.3))
    pmap = {(r["regime"], r["probe"]): r for r in probe_rows}
    probes = [
        ("R1", "R1: Invalid AS (I1/E1)"),
        ("R2", "R2: FRR Diagnostics (I2)"),
        ("R3", "R3: Missing Policy (I3)"),
    ]
    x2 = np.arange(len(REGIME_ORDER))
    w2 = 0.25
    probe_cols = [PALETTE["blue_main"], PALETTE["amber"], PALETTE["teal"]]
    ax2.axhline(0, color=PALETTE["neutral_dark"], lw=1.2)
    for k, ((pid, plbl), pcol) in enumerate(zip(probes, probe_cols)):
        deltas = [float(pmap[(g, pid)]["delta_pp"]) for g in REGIME_ORDER]
        base_vals = [float(pmap[(g, pid)]["rate_H0_pct"]) for g in REGIME_ORDER]
        bars = ax2.bar(x2 + (k - 1) * w2, deltas, width=w2, color=pcol, edgecolor="#1A1A1A", lw=0.6, label=plbl)
        for rect, d, b0 in zip(bars, deltas, base_vals):
            if abs(d) >= 1.5 or b0 >= 9.0:
                va = "bottom" if d >= 0 else "top"
                off = 0.6 if d >= 0 else -0.6
                ax2.text(
                    rect.get_x() + rect.get_width() / 2, d + off,
                    f"{d:+.1f}\n(H0:{b0:.0f}%)",
                    ha="center", va=va, fontsize=7.6, color=pcol, fontweight="bold",
                )
    ax2.set_xticks(x2)
    ax2.set_xticklabels([REGIME_SHORT[g].replace(": ", "\n") for g in REGIME_ORDER], fontweight="bold", fontsize=9.0)
    ax2.set_ylim(-20, 15)
    ax2.set_ylabel("Probe Error-Rate Shift: $H_F - H_0$ (pp)")
    ax2.grid(axis="y", linestyle="--", alpha=0.3)
    ax2.legend(loc="lower right", fontsize=8.4)
    fig.tight_layout()
    finalize_figure(fig, FIGS / "p1_fig4b_incapability_probes")


def main() -> None:
    apply_publication_style(FigureStyle(font_size=11, axes_linewidth=1.5))
    model_rows = load_csv("model_regimes.csv")
    regime_rows = load_csv("regime_summary.csv")
    cat_rows = load_csv("regime_categories.csv")
    probe_rows = load_csv("regime_probes.csv")
    rank_rows = load_csv("ranking_reversals.csv")
    summary = json.loads((TABLES / "paper1_summary.json").read_text())

    plot_fig1_regime_map(model_rows, summary)
    plot_fig2_regime_cdfs(regime_rows, summary)
    plot_fig2b_archetype_cdfs(model_rows, summary)
    plot_fig3_bare_means_vs_distributions(model_rows)
    plot_fig4_regime_mechanisms(cat_rows, probe_rows)
    plot_fig5_failure_anatomy_g4(summary)
    plot_fig6_ranking_and_ci(rank_rows, model_rows, summary)
    plot_fig_feature_ablation()
    plot_standalone_splits(model_rows, cat_rows, probe_rows)
    print(f"Generated Paper 1 figures (including standalone splits) in {FIGS}")


if __name__ == "__main__":
    main()
