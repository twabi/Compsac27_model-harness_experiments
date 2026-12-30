#!/usr/bin/env python3
"""Publication-ready matplotlib figures for the 5 standalone cross-model angles.

Follows the exact `figures4papers` house style (`PALETTE`, `FigureStyle`,
`apply_publication_style`, `finalize_figure`). Consumes CSVs produced by
`analysis/angles/analyze_angles.py` and writes vector PDF + 300-DPI PNG into
`analysis/angles/figures/`.

Usage:
    python3 analysis/angles/figures/plot_angles.py
"""
from __future__ import annotations

import csv
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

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
    "teal": "#42949E",
    "violet": "#9A4D8E",
    "amber": "#C97A1B",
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


def finalize_figure(fig: plt.Figure, out_path: Path, dpi: int = 300, pad: float = 0.08) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    for fmt in ("pdf", "png"):
        fig.savefig(out_path.with_suffix(f".{fmt}"), dpi=dpi, bbox_inches="tight", pad_inches=pad)
    plt.close(fig)


HERE = Path(__file__).resolve().parents[1]
TABLES = HERE / "tables"
FIGS = HERE / "figures"


def load_csv(name: str) -> list[dict]:
    with (TABLES / name).open() as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------------------
# Angle 1: Ephemeral Context Injection & Prompt KV-Cache Collapse
# ---------------------------------------------------------------------------
def plot_angle1_cache_collapse() -> None:
    rows_11 = load_csv("a1_cache_hf_11models.csv")
    rows_16 = load_csv("a1_cache_16arms.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 6.2), gridspec_kw={"width_ratios": [1.15, 1.05]})

    # Panel A: All 11 models H0 vs HF prompt cache rate + cost % annotation
    rows_sorted = sorted(rows_11, key=lambda r: float(r["delta_cache_pp"]))
    y = np.arange(len(rows_sorted))
    h = 0.37
    cr0 = [float(r["cache_rate_H0"]) * 100 for r in rows_sorted]
    crf = [float(r["cache_rate_HF"]) * 100 for r in rows_sorted]
    costs = [float(r["cost_change_pct"]) for r in rows_sorted]
    labels = [r["model_short"].replace("-Flash", "").replace("-A4B", "").replace("-A3B", "") for r in rows_sorted]

    ax1.barh(y - h / 2, cr0, height=h, color=PALETTE["neutral"], edgecolor=PALETTE["neutral_dark"], lw=0.9, label=r"$H_0$ (No Ephemeral Injection)")
    ax1.barh(y + h / 2, crf, height=h, color=PALETTE["red_strong"], edgecolor="#7A2423", lw=0.9, label=r"$H_F$ (Ephemeral Injection)")
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontweight="bold")
    ax1.invert_yaxis()
    ax1.set_xlim(0, 134)
    ax1.set_xlabel("Cached Prompt Token Rate (%)")
    ax1.set_title("(a) Prompt Cache Hit Rate Collapses on 11 / 11 Models Under $H_F$", pad=24)
    ax1.grid(axis="x", linestyle="--", alpha=0.3)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=2, fontsize=8.6)

    for i, (v0, vf, cp) in enumerate(zip(cr0, crf, costs)):
        c_col = PALETTE["red_strong"] if cp > 0 else "#2E7D32"
        ax1.text(
            max(v0, vf) + 1.8,
            i,
            f"{vf - v0:+.1f} pp  (cost {cp:+.0f}%)",
            va="center",
            fontsize=8.2,
            color=c_col,
            fontweight="bold",
        )

    # Panel B: Causal 16-arm isolation on Qwen4-35B & Gemma-4-26B
    arm_order_causal = ["H0", "G1", "G2", "control", "inert", "I4", "I2", "I1", "I3", "I5", "I1+G1", "information", "HF", "order"]
    class_colors = {
        "no_injection": PALETTE["blue_main"],
        "conditional_ephemeral": PALETTE["teal"],
        "always_on_ephemeral": PALETTE["red_strong"],
    }
    by_ma = {(r["model_short"], r["arm"]): r for r in rows_16}
    x = np.arange(len(arm_order_causal))
    w = 0.38
    q_vals = [float(by_ma[("Qwen4-35B-A3B", a)]["cache_hit_rate"]) * 100 for a in arm_order_causal]
    g_vals = [float(by_ma[("Gemma-4-26B-A4B", a)]["cache_hit_rate"]) * 100 for a in arm_order_causal]
    q_cols = [class_colors[by_ma[("Qwen4-35B-A3B", a)]["injection_class"]] for a in arm_order_causal]

    ax2.bar(x - w / 2, q_vals, width=w, color=q_cols, edgecolor="#1A1A1A", lw=0.7, alpha=0.95)
    ax2.bar(x + w / 2, g_vals, width=w, color=q_cols, edgecolor="#1A1A1A", lw=0.7, alpha=0.45, hatch="///")
    ax2.axvline(4.5, color=PALETTE["neutral_dark"], ls="--", lw=1.1)
    ax2.axvline(6.5, color=PALETTE["neutral_dark"], ls="--", lw=1.1)
    ax2.text(2.0, 92, "No ephemeral\ninjection", ha="center", va="top", fontsize=8.5, color=PALETTE["blue_main"], fontweight="bold")
    ax2.text(5.5, 92, "Cond.", ha="center", va="top", fontsize=8.5, color=PALETTE["teal"], fontweight="bold")
    ax2.text(10.0, 92, "Always-on ephemeral\n(mutates prior turn)", ha="center", va="top", fontsize=8.5, color=PALETTE["red_strong"], fontweight="bold")

    ax2.set_xticks(x)
    ax2.set_xticklabels(arm_order_causal, rotation=38, ha="right", fontsize=8.8)
    ax2.set_ylim(0, 98)
    ax2.set_ylabel("Cached Prompt Token Rate (%)")
    ax2.set_title("(b) 16-Arm Causal Isolation (Solid = Qwen4-35B, Hatched = Gemma-4-26B)")
    ax2.grid(axis="y", linestyle="--", alpha=0.3)

    fig.suptitle(
        "Angle 1: Ephemeral Harness Context Injection Silently Breaks Prompt KV Caching (+47.4% Total Cost)",
        fontsize=12.6,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    finalize_figure(fig, FIGS / "fig_a1_cache_cost_tax")


# ---------------------------------------------------------------------------
# Angle 2: A/A Negative Control (inert) & Empirical Benchmark Noise Floor
# ---------------------------------------------------------------------------
def plot_angle2_inert_noise() -> None:
    inert_rows = load_csv("a2_inert_control.csv")
    fp_rows = load_csv("a2_false_positive_curve.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.4), gridspec_kw={"width_ratios": [0.95, 1.15]})

    # Panel A: Observed byte-identical inert - H0 differences with 95% paired CI
    y = np.arange(len(inert_rows))
    ax1.axvspan(-5, 5, color=PALETTE["green_1"], alpha=0.55, label=r"Material threshold ($\pm 5$ pp)")
    ax1.axvline(0, color=PALETTE["neutral_dark"], ls="--", lw=1.3)
    for i, r in enumerate(inert_rows):
        d = float(r["delta_mu_pp"])
        lo, hi = float(r["ci95_low_pp"]), float(r["ci95_high_pp"])
        p = float(r["perm_p_two_sided"])
        col = PALETTE["red_strong"] if i == len(inert_rows) - 1 else PALETTE["blue_main"]
        ax1.errorbar(d, i, xerr=[[d - lo], [hi - d]], fmt="o", color=col, ecolor=col, elinewidth=2.3, capsize=4, markersize=7.5)
        ax1.text(hi + 1.2, i, f"{d:+.1f} pp (p={p:.3f})", va="center", fontsize=8.8, color=col, fontweight="bold" if i == 3 else "normal")
    ax1.set_yticks(y)
    ax1.set_yticklabels([f"{r['model_short']}\n(N={r['n_blocks']})" for r in inert_rows], fontweight="bold")
    ax1.invert_yaxis()
    ax1.set_xlim(-50, 34)
    ax1.set_xlabel(r"Observed Shift: $\mathrm{Inert} - H_0$ (pp, Paired 95% CI)")
    ax1.set_title("(a) Byte-Identical A/A Control Shifts (True Effect = 0)", pad=22)
    ax1.grid(axis="x", linestyle="--", alpha=0.3)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.005), fontsize=8.8)

    # Panel B: Monte Carlo false-positive probability P(|Delta_mu| >= 10 pp) vs sample size N
    by_m = defaultdict(list)
    for r in fp_rows:
        by_m[r["model_short"]].append(r)

    styles = [
        ("DeepSeek-V4.1-Flash", PALETTE["blue_main"], "-o"),
        ("Qwen4-35B-A3B", PALETTE["teal"], "-s"),
        ("Gemma-4-26B-A4B", PALETTE["red_strong"], "-^"),
        ("Pooled (3 Models)", PALETTE["neutral_dark"], "--D"),
    ]
    for name, col, fmt in styles:
        sub = sorted(by_m[name], key=lambda r: int(r["sample_size_N"]))
        ns = [int(r["sample_size_N"]) for r in sub]
        p10 = [float(r["prob_ge_10pp"]) * 100 for r in sub]
        ax2.plot(ns, p10, fmt, color=col, lw=2.2, ms=6, label=name)

    ax2.axvspan(1, 5, color=PALETTE["red_1"], alpha=0.45, label="Typical literature N (1–5)")
    ax2.axvline(20, color=PALETTE["blue_secondary"], ls=":", lw=1.4, label="Study A (N=20)")
    ax2.set_xscale("log")
    ax2.set_xticks([1, 2, 3, 5, 10, 20, 50])
    ax2.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax2.set_ylim(0, 82)
    ax2.set_xlabel("Episodes per Arm (N, log scale)")
    ax2.set_ylabel(r"False-Positive Rate: $\Pr(|\widehat{\Delta\mu}| \geq 10\ \mathrm{pp})$ (%)")
    ax2.set_title("(b) Probability of Observing ≥10 pp Noise Swing on an Identical Harness")
    ax2.grid(True, which="both", linestyle="--", alpha=0.25)
    ax2.legend(loc="upper right", fontsize=8.5)

    fig.suptitle(
        "Angle 2: Byte-Identical A/A Control & Empirical Noise Floor of Agentic Harness Benchmarks",
        fontsize=12.6,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    finalize_figure(fig, FIGS / "fig_a2_inert_noise_floor")


# ---------------------------------------------------------------------------
# Angle 3: Target vs. Incidental Causal Pathways (Kitagawa Decomposition)
# ---------------------------------------------------------------------------
def plot_angle3_incidental_pathways() -> None:
    rows = load_csv("a3_incidental_pathways.csv")
    # Select the most informative rows (all 11 HF-H0 + DeepSeek WF:All + Gemma I4) sorted by total delta
    rows_sorted = sorted(rows, key=lambda r: float(r["total_delta_mu_pp"]), reverse=True)

    fig, ax = plt.subplots(figsize=(12.2, 6.6))
    y = np.arange(len(rows_sorted))
    h = 0.36
    pre = [float(r["pre_action_channel_pp"]) for r in rows_sorted]
    in_ep = [float(r["in_episode_channel_pp"]) for r in rows_sorted]
    tot = [float(r["total_delta_mu_pp"]) for r in rows_sorted]
    labels = [r["label"].replace("-Flash", "").replace("-A4B", "").replace("-A3B", "") for r in rows_sorted]

    ax.axvline(0, color=PALETTE["neutral_dark"], lw=1.2)
    ax.barh(y - h / 2, pre, height=h, color=PALETTE["amber"], edgecolor="#7E4A0D", lw=0.8, label="Pre-action channel (Turn-1 zero-cmd truncation)")
    ax.barh(y + h / 2, in_ep, height=h, color=PALETTE["blue_main"], edgecolor="#082E58", lw=0.8, label="In-episode channel (post-action execution quality)")
    ax.scatter(tot, y, color="#1A1A1A", marker="D", s=46, zorder=6, label=r"Net $\Delta\mu$ (exact sum)")

    for i, (t, pr, r_row) in enumerate(zip(tot, pre, rows_sorted)):
        x_pos = max(t, pr, float(r_row["in_episode_channel_pp"]), 0) + 1.2
        tag = ""
        if "Nemotron" in r_row["label"]:
            tag = "  (69% Turn-1 truncation; 0 G1 refusals)"
        elif "WF:All" in r_row["label"]:
            tag = "  (87% Turn-1 monologue crashes)"
        elif "DeepSeek" in r_row["label"] and "HF" in r_row["label"]:
            tag = "  (+4.9 pre-action offsets −3.4 in-episode)"
        ax.text(x_pos, i, f"{t:+.1f} pp{tag}", va="center", fontsize=8.3, color="#222222", fontweight="bold" if tag else "normal")

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontweight="bold", fontsize=9.0)
    ax.invert_yaxis()
    ax.set_xlim(-36, 48)
    ax.set_xlabel("Exact Kitagawa Quality-Change Decomposition (percentage points)")
    ax.set_title(
        "Angle 3: Target vs. Incidental Causal Pathways — Separating Turn-1 Truncation from In-Episode Execution",
        pad=28,
    )
    ax.grid(axis="x", linestyle="--", alpha=0.3)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=3, fontsize=8.6)
    fig.tight_layout()
    finalize_figure(fig, FIGS / "fig_a3_incidental_pathways")


# ---------------------------------------------------------------------------
# Angle 4: Proxy-Metric Inversion, Bundling Hierarchy & Variance Decomposition
# ---------------------------------------------------------------------------
def plot_angle4_proxy_and_bundling() -> None:
    proxy_rows = load_csv("a4_proxy_inversion.csv")
    hier_rows = load_csv("a4_bundling_hierarchy.csv")
    var_rows = load_csv("a4_variance_decomp.csv")

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(17.2, 5.8), gridspec_kw={"width_ratios": [1.05, 1.15, 0.9]})

    # Panel A: Proxy error reduction (best targeted proxy drop) vs actual Delta_mu
    ax1.axhline(0, color=PALETTE["neutral_dark"], ls="--", lw=1.1)
    ax1.axvline(0, color=PALETTE["neutral_dark"], ls="--", lw=1.1)
    ax1.axvspan(-40, 0, ymin=0.0, ymax=0.45, color=PALETTE["red_1"], alpha=0.35)
    ax1.text(-29, -21.2, "PROXY INVERSION\n(proxy improves,\noutcome drops)", ha="center", va="center", fontsize=8.0, color=PALETTE["red_strong"], fontweight="bold")

    offsets = {
        "GPT-6-Luna": (-13.0, -3.5),
        "Inkling-2-Small": (-17.5, -5.0),
        "Inkling-2-Mini": (-17.5, -1.0),
        "Muse-Ember-1.1": (-16.0, 3.5),
        "Granite-4.2-8B": (1.5, 3.0),
        "Qwen4-35B-A3B": (-14.5, 2.5),
        "Nemotron-3.5-VL": (-15.0, 1.5),
        "Gemma-4-26B-A4B": (2.5, -3.5),
        "GLM-5.4": (3.2, -1.0),
        "Kimi-K3.2-Flash": (3.0, -6.5),
        "DeepSeek-V4.1-Flash": (2.5, 4.2),
    }
    for r in proxy_rows:
        best_proxy = min(float(r["delta_r1_pp"]), float(r["delta_r2_pp"]), float(r["delta_r3_pp"]))
        dmu = float(r["delta_mu_pp"])
        inv = r["proxy_inversion"] == "True"
        col = PALETTE["red_strong"] if inv else (PALETTE["blue_main"] if dmu > 0 else PALETTE["neutral_dark"])
        ax1.scatter(best_proxy, dmu, s=78, color=col, edgecolor="#1A1A1A", lw=0.8, zorder=5)
        short = r["model_short"].replace("-Flash", "").replace("-A4B", "").replace("-A3B", "")
        dx, dy = offsets.get(r["model_short"], (1.0, 1.5))
        ax1.annotate(
            short,
            xy=(best_proxy, dmu),
            xytext=(best_proxy + dx, dmu + dy),
            fontsize=7.6,
            color=col,
            fontweight="bold" if inv else "normal",
            arrowprops=dict(arrowstyle="-", color=col, lw=0.7, alpha=0.65),
        )

    ax1.set_xlim(-42, 16)
    ax1.set_ylim(-25, 28)
    ax1.set_xlabel("Strongest Proxy Error Change $\\min(\\Delta\\widehat{r}_{R1},\\Delta\\widehat{r}_{R2},\\Delta\\widehat{r}_{R3})$ (pp)")
    ax1.set_ylabel(r"Actual Task Quality Change $\Delta\mu$ (pp)")
    ax1.set_title("(a) Proxy-Metric Inversion (8 / 11 Models)")
    ax1.grid(True, linestyle="--", alpha=0.25)

    # Panel B: 3-model pooled bundling hierarchy (exclude H0=0)
    order_b = ["I1", "I5", "G2", "order", "G1", "control", "I4", "I3", "HF", "I2", "information", "I1+G1", "inert", "router", "all"]
    hmap = {r["arm"]: r for r in hier_rows}
    tier_col = {
        "Single Info": PALETTE["blue_main"],
        "Single Info (Order)": PALETTE["blue_secondary"],
        "Single Guard": PALETTE["teal"],
        "Bundle": PALETTE["amber"],
        "Rigid Workflow": PALETTE["red_strong"],
        "A/A Control": PALETTE["neutral_dark"],
    }
    yb = np.arange(len(order_b))
    vals = [float(hmap[a]["pooled_delta_pp"]) for a in order_b]
    cols = [tier_col[hmap[a]["tier"]] for a in order_b]
    ax2.axvline(0, color=PALETTE["neutral_dark"], lw=1.1)
    ax2.barh(yb, vals, color=cols, edgecolor="#1A1A1A", lw=0.6)
    ax2.set_yticks(yb)
    ax2.set_yticklabels(order_b, fontsize=8.8, fontweight="bold")
    ax2.invert_yaxis()
    ax2.set_xlim(-22, 14)
    ax2.set_xlabel("Pooled 3-Model Shift vs. $H_0$ (pp, n=60/arm)")
    ax2.set_title("(b) Single Aids Beat Bundles & Rigid Workflows")
    ax2.grid(axis="x", linestyle="--", alpha=0.3)
    handles_b = [Patch(facecolor=c, label=t) for t, c in [("Single Info", PALETTE["blue_main"]), ("Single Guard", PALETTE["teal"]), ("Bundle", PALETTE["amber"]), ("Rigid WF", PALETTE["red_strong"]), ("Inert A/A", PALETTE["neutral_dark"])]]
    ax2.legend(handles=handles_b, loc="lower right", fontsize=7.8)

    # Panel C: Variance decomposition (Model x Arm vs Arm main effect)
    designs = ["11 models ×\n(H0, HF)", "3 models ×\n15 active arms", "3 models ×\n13 non-WF arms"]
    x3 = np.arange(len(designs))
    arm_p = [float(r["pct_arm_main"]) for r in var_rows]
    int_p = [float(r["pct_model_x_arm"]) for r in var_rows]
    ratios = [r["interaction_to_arm_ratio"] for r in var_rows]
    w3 = 0.36
    ax3.bar(x3 - w3 / 2, arm_p, width=w3, color=PALETTE["neutral"], edgecolor=PALETTE["neutral_dark"], lw=0.9, label="Arm main effect")
    ax3.bar(x3 + w3 / 2, int_p, width=w3, color=PALETTE["blue_main"], edgecolor="#082E58", lw=0.9, label="Model × Arm interaction")
    for i, (a, it, rt) in enumerate(zip(arm_p, int_p, ratios)):
        ax3.text(i + w3 / 2, it + 0.18, f"{it:.1f}%\n({rt}×)", ha="center", va="bottom", fontsize=8.3, color=PALETTE["blue_main"], fontweight="bold")
        ax3.text(i - w3 / 2, a + 0.12, f"{a:.2f}%", ha="center", va="bottom", fontsize=8.0, color=PALETTE["neutral_dark"])
    ax3.set_xticks(x3)
    ax3.set_xticklabels(designs, fontsize=8.6)
    ax3.set_ylim(0, 7.2)
    ax3.set_ylabel("Share of Total Score Variance (%)")
    ax3.set_title("(c) Interaction Dwarfs Main Arm Effect")
    ax3.grid(axis="y", linestyle="--", alpha=0.3)
    ax3.legend(loc="upper left", fontsize=8.4)

    fig.suptitle(
        "Angle 4: Proxy-Metric Inversion, Bundling Penalty, and Model × Harness Interaction Dominance",
        fontsize=12.6,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    finalize_figure(fig, FIGS / "fig_a4_proxy_inversion_and_bundling")


# ---------------------------------------------------------------------------
# Angle 5: Serving-Fingerprint Drift & Outcome-Metric Verdict Sensitivity
# ---------------------------------------------------------------------------
def plot_angle5_drift_and_metrics() -> None:
    drift_rows = load_csv("a5_fingerprint_drift.csv")
    metric_rows = load_csv("a5_metric_sensitivity.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.4, 5.8), gridspec_kw={"width_ratios": [0.95, 1.25]})

    # Panel A: Sign reversal under serving-fingerprint splits (Inkling-2-Small, Qwen4-35B, GLM-5.4)
    focus_models = ["Inkling-2-Small", "Qwen4-35B-A3B", "GLM-5.4"]
    sub_map = {(r["model_short"], r["subset"]): r for r in drift_rows}
    x = np.arange(len(focus_models))
    w = 0.25
    ax1.axhline(0, color=PALETTE["neutral_dark"], lw=1.2)
    for k, (sub_key, lbl, col) in enumerate([
        ("all_blocks", "All 20 blocks", PALETTE["neutral_dark"]),
        ("single_shared_fp", "Single shared fingerprint", PALETTE["blue_main"]),
        ("mixed_fp", "Mixed fingerprints in pair", PALETTE["red_strong"]),
    ]):
        vals = [float(sub_map[(m, sub_key)]["delta_mu_pp"]) if (m, sub_key) in sub_map else np.nan for m in focus_models]
        ns = [int(sub_map[(m, sub_key)]["n_blocks"]) if (m, sub_key) in sub_map else 0 for m in focus_models]
        bars = ax1.bar(x + (k - 1) * w, [v if not np.isnan(v) else 0 for v in vals], width=w, color=col, edgecolor="#1A1A1A", lw=0.7, label=lbl)
        for rect, v, n_b in zip(bars, vals, ns):
            if np.isnan(v):
                continue
            va = "bottom" if v >= 0 else "top"
            off = 0.6 if v >= 0 else -0.6
            ax1.text(rect.get_x() + rect.get_width() / 2, v + off, f"{v:+.1f}\n(n={n_b})", ha="center", va=va, fontsize=8.0, color=col, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(["Inkling-2-Small*\n(2 fps)", "Qwen4-35B*\n(2 fps)", "GLM-5.4*\n(3 fps)"], fontweight="bold")
    ax1.set_ylim(-16, 17)
    ax1.set_ylabel(r"Paired $H_F - H_0$ Gain (pp)")
    ax1.set_title("(a) Serving-Fingerprint Drift Flips Observed Effect Sign")
    ax1.grid(axis="y", linestyle="--", alpha=0.3)
    ax1.legend(loc="lower right", fontsize=8.4)

    # Panel B: Metric verdict conflict matrix across all 11 models
    cols_meta = [
        ("verdict_mean", r"Mean $\Delta\mu$"),
        ("verdict_exact", r"Exact $\Delta p(1)$"),
        ("verdict_Q05", r"Tail $\Delta Q_{05}$"),
        ("verdict_Q50", r"Median $\Delta Q_{50}$"),
        ("verdict_dom", r"Dominance $\mathcal{M}_{\mathrm{dom}}$"),
        ("verdict_cost", "Lower Cost"),
    ]
    code = {"gain": 1, "tie": 0, "loss": -1}
    fill = {1: PALETTE["green_2"], 0: "#EFEFEF", -1: PALETTE["red_2"]}
    txt_c = {1: "#1B5E20", 0: PALETTE["neutral_dark"], -1: PALETTE["red_strong"]}
    sym = {1: "GAIN", 0: "TIE", -1: "LOSS"}

    n_m = len(metric_rows)
    n_c = len(cols_meta)
    for i, r in enumerate(metric_rows):
        for j, (ckey, _) in enumerate(cols_meta):
            v = code[r[ckey]]
            ax2.add_patch(plt.Rectangle((j, n_m - 1 - i), 1, 1, facecolor=fill[v], edgecolor="white", lw=1.2))
            ax2.text(j + 0.5, n_m - 1 - i + 0.5, sym[v], ha="center", va="center", fontsize=8.2, fontweight="bold", color=txt_c[v])
        # Mark quality-metric conflict
        if r["verdict_conflict"] == "True":
            ax2.text(n_c + 0.12, n_m - 1 - i + 0.5, "CONFLICT", va="center", ha="left", fontsize=7.8, color=PALETTE["red_strong"], fontweight="bold")

    ax2.set_xlim(0, n_c + 1.15)
    ax2.set_ylim(0, n_m)
    ax2.set_xticks(np.arange(n_c) + 0.5)
    ax2.set_xticklabels([lbl for _, lbl in cols_meta], fontsize=8.6, fontweight="bold")
    ax2.set_yticks(np.arange(n_m) + 0.5)
    ax2.set_yticklabels([r["model_short"].replace("-Flash", "").replace("-A4B", "").replace("-A3B", "") for r in reversed(metric_rows)], fontsize=8.8, fontweight="bold")
    for sp in ax2.spines.values():
        sp.set_visible(False)
    ax2.tick_params(length=0)
    ax2.set_title("(b) Outcome-Metric Verdict Matrix ($H_F$ vs. $H_0$, 11 Models)")

    fig.suptitle(
        "Angle 5: Silent Serving Drift and Outcome-Metric Sensitivity Reverse Harness Decisions",
        fontsize=12.6,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    finalize_figure(fig, FIGS / "fig_a5_drift_and_metric_sensitivity")


def main() -> None:
    apply_publication_style(FigureStyle(font_size=11, axes_linewidth=1.5))
    plot_angle1_cache_collapse()
    plot_angle2_inert_noise()
    plot_angle3_incidental_pathways()
    plot_angle4_proxy_and_bundling()
    plot_angle5_drift_and_metrics()
    print(f"Generated 5 standalone angle figures (PDF + PNG) in {FIGS}")


if __name__ == "__main__":
    main()
