#!/usr/bin/env python3
"""Group-level 4-regime analysis pipeline for Paper 1 (440 H0/HF runs, 11 models).

Paper 1 thesis: "Implications of the Model-Harness Pair on Task Quality Outcomes."
Evaluates all 11 models under minimum access (H0) vs. full harness (HF) on the
45-predicate Gao-Rexford BGP task (N=20 paired blocks per model = 440 runs),
partitioning all 11 model-harness pairs into 4 formally defined behavioral regimes
from the distributional formalization (effect_type, W_1, mixing gap, Delta_mu):

  - G1: Strict Improvement   (effect_type == "positive", A^- = 0)
  - G2: Ceiling & Inert      (W_1 < 0.02 and Delta p(1) = 0)
  - G3: Masked Erosion       (0.02 <= W_1 <= 0.15 after excluding positive dominance)
  - G4: Severe Backfire      (W_1 > 0.15 and Delta_mu < -0.15)

Computes model-level and group-level tables in `analysis_paper1/tables/`:
  - model_regimes.csv       (11 models with regime, Delta profile, 95% CIs, ranks)
  - regime_summary.csv      (4 regimes: pooled Delta_mu, Delta_p1, W_1, R^2, cost)
  - regime_categories.csv   (4 regimes x 4 BGP layers: session/reach/export/prefer)
  - regime_probes.csv       (4 regimes x R1/R2/R3/C1/C2/C3 probes & terminations)
  - ranking_reversals.csv   (11-model ranks under H0 vs HF on Mean & Exact + Kendall tau)
  - variance_decomp.csv     (2-way Model x Harness ANOVA + 4-regime R^2)
  - paper1_summary.json     (regime-level & model-level CDFs + failed vectors for plotting)

Reads exclusively from read-only `results/study_a/` and `results/study_a_plus/main/`.

Usage:
    python3 analysis_paper1/analyze_paper1.py
"""
from __future__ import annotations

import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT_DIR = HERE / "tables"

sys.path.insert(0, str(ROOT / "analysis"))
from analyze_study_a import (  # noqa: E402
    CAT_MAX,
    CAT_ORDER,
    M_CHECKS,
    MODEL_ORDER,
    MODEL_SHORT,
    distribution_summary,
    effect_profile,
    extract_probe_counts,
    load_all_runs,
    paired_bootstrap_ci,
    predicate_category,
    real_fingerprints,
)

REGIME_ORDER = [
    "G1_Strict_Improvement",
    "G2_Ceiling_Inert",
    "G3_Masked_Erosion",
    "G4_Severe_Backfire",
]
REGIME_LABEL = {
    "G1_Strict_Improvement": "G1: Strict Improvement",
    "G2_Ceiling_Inert": "G2: Ceiling & Inert",
    "G3_Masked_Erosion": "G3: Masked Erosion & Trade-offs",
    "G4_Severe_Backfire": "G4: Severe Backfire",
}
REGIME_SHORT = {
    "G1_Strict_Improvement": "G1: Strict Gain",
    "G2_Ceiling_Inert": "G2: Ceiling / Inert",
    "G3_Masked_Erosion": "G3: Masked Erosion",
    "G4_Severe_Backfire": "G4: Severe Backfire",
}
REGIME_RULE = {
    "G1_Strict_Improvement": "positive dominance (A- = 0, Delta(q) >= 0)",
    "G2_Ceiling_Inert": "W_1 < 0.02 and Delta p(1) = 0",
    "G3_Masked_Erosion": "after excluding positive dominance (0.02 <= W_1 <= 0.15)",
    "G4_Severe_Backfire": "W_1 > 0.15 and Delta_mu < -0.15",
}


def classify_regime(ep: dict) -> str:
    """Deterministic formal rule assigning each (model, HF vs H0) pair to G1-G4."""
    if ep["effect_type"] == "positive":
        return "G1_Strict_Improvement"
    if ep["w1"] < 0.02 and abs(ep["d_p100"]) <= 1e-12:
        return "G2_Ceiling_Inert"
    if ep["w1"] > 0.15 and ep["d_mu"] < -0.15:
        return "G4_Severe_Backfire"
    if 0.02 <= ep["w1"] <= 0.15:
        return "G3_Masked_Erosion"
    raise ValueError(f"Unclassified effect profile: {ep}")


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in rows:
            w.writerow(row)


def kendall_tau(rank_a: dict[str, float], rank_b: dict[str, float], keys: list[str]) -> tuple[float, int, int]:
    concordant = 0
    discordant = 0
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            k1, k2 = keys[i], keys[j]
            prod = (rank_a[k1] - rank_a[k2]) * (rank_b[k1] - rank_b[k2])
            if prod > 0:
                concordant += 1
            elif prod < 0:
                discordant += 1
    total_pairs = len(keys) * (len(keys) - 1) // 2
    tau = (concordant - discordant) / total_pairs
    return tau, discordant, total_pairs


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    all_runs, _ = load_all_runs()
    runs = [r for r in all_runs if r["arm"] in ("H0", "HF")]
    assert len(runs) == 440, f"Expected 440 H0/HF runs across 11 models, got {len(runs)}"

    raw_prop_ids = [p["property_id"] for p in runs[0]["property_results"]]
    cat_rank = {c: i for i, c in enumerate(CAT_ORDER)}
    prop_ids = sorted(raw_prop_ids, key=lambda pid: (cat_rank[predicate_category(pid)], pid))

    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in runs:
        grouped[(r["model_version"], r["arm"])].append(r)

    # 1. Per-model formal profiles + deterministic regime assignment
    dist_map: dict[tuple[str, str], dict] = {}
    ep_map: dict[str, dict] = {}
    regime_of: dict[str, str] = {}
    regime_models: dict[str, list[str]] = {g: [] for g in REGIME_ORDER}
    failed_vectors: dict[str, dict[str, list[list[int]]]] = defaultdict(dict)

    for m in MODEL_ORDER:
        for arm in ("H0", "HF"):
            items = sorted(grouped[(m, arm)], key=lambda r: r["scoring"]["score"])
            scores = [int(r["scoring"]["score"]) for r in items]
            dist_map[(m, arm)] = distribution_summary(scores)
            fvecs = []
            for r in items:
                if int(r["scoring"]["score"]) < M_CHECKS:
                    pmap = {p["property_id"]: int(bool(p["satisfied"])) for p in r["property_results"]}
                    fvecs.append([pmap[pid] for pid in prop_ids])
            failed_vectors[m][arm] = fvecs

        ep = effect_profile(dist_map[(m, "H0")], dist_map[(m, "HF")])
        ep_map[m] = ep
        g = classify_regime(ep)
        regime_of[m] = g
        regime_models[g].append(m)

    # Sort models inside each regime by Delta_mu descending for clean visual reading
    for g in REGIME_ORDER:
        regime_models[g].sort(key=lambda m: -ep_map[m]["d_mu"])

    ordered_models = [m for g in REGIME_ORDER for m in regime_models[g]]
    assert len(ordered_models) == 11

    # Rankings under H0 vs HF (Mean & Exact)
    h0_mu = {m: dist_map[(m, "H0")]["mu"] for m in MODEL_ORDER}
    hf_mu = {m: dist_map[(m, "HF")]["mu"] for m in MODEL_ORDER}
    h0_ex = {m: dist_map[(m, "H0")]["p_100"] for m in MODEL_ORDER}
    hf_ex = {m: dist_map[(m, "HF")]["p_100"] for m in MODEL_ORDER}

    def dense_ranks(val_map: dict[str, float]) -> dict[str, int]:
        ordered = sorted(MODEL_ORDER, key=lambda m: (-val_map[m], -h0_mu[m], MODEL_SHORT[m]))
        return {m: idx + 1 for idx, m in enumerate(ordered)}

    rk_h0_mu = dense_ranks(h0_mu)
    rk_hf_mu = dense_ranks(hf_mu)
    rk_h0_ex = dense_ranks(h0_ex)
    rk_hf_ex = dense_ranks(hf_ex)

    # 2. model_regimes.csv
    model_rows = []
    for m_idx, m in enumerate(ordered_models):
        g = regime_of[m]
        d0, df = dist_map[(m, "H0")], dist_map[(m, "HF")]
        ep = ep_map[m]
        b0 = {r["block"]: r for r in grouped[(m, "H0")]}
        bf = {r["block"]: r for r in grouped[(m, "HF")]}
        blocks = sorted(b0)
        q_diffs = [(bf[b]["scoring"]["score"] - b0[b]["scoring"]["score"]) / M_CHECKS for b in blocks]
        boot = paired_bootstrap_ci(q_diffs, n_boot=10_000, seed=20261230 + m_idx, family_size=11)
        wins = sum(1 for x in q_diffs if x > 0)
        ties = sum(1 for x in q_diffs if x == 0)
        losses = sum(1 for x in q_diffs if x < 0)
        fps = sorted({fp for r in grouped[(m, "H0")] + grouped[(m, "HF")] for fp in real_fingerprints(r)})
        c0 = sum(float(r["metrics"]["cost_usd"]) for r in grouped[(m, "H0")])
        cf = sum(float(r["metrics"]["cost_usd"]) for r in grouped[(m, "HF")])

        model_rows.append(
            {
                "regime": g,
                "regime_short": REGIME_SHORT[g],
                "model": m,
                "model_short": MODEL_SHORT[m],
                "mixed_fingerprints": len(fps) > 1,
                "h0_mu": round(d0["mu"], 4),
                "hf_mu": round(df["mu"], 4),
                "delta_mu": round(ep["d_mu"], 4),
                "delta_mu_pp": round(ep["d_mu"] * 100, 2),
                "ci95_low_pp": round(boot["ci95_low"] * 100, 2) if boot["ci95_low"] is not None else "",
                "ci95_high_pp": round(boot["ci95_high"] * 100, 2) if boot["ci95_high"] is not None else "",
                "h0_var_pop": round(d0["var_pop"], 5),
                "hf_var_pop": round(df["var_pop"], 5),
                "h0_var_ratio": round(d0["var_bound_ratio"], 3),
                "hf_var_ratio": round(df["var_bound_ratio"], 3),
                "h0_exact": round(d0["p_100"], 4),
                "hf_exact": round(df["p_100"], 4),
                "delta_exact_pp": round(ep["d_p100"] * 100, 2),
                "delta_Q05_pp": round(ep["d_q05"] * 100, 2),
                "delta_Q50_pp": round(ep["d_q50"] * 100, 2),
                "W1": round(ep["w1"], 4),
                "mixing_gap": round(ep["mixing_gap"], 4),
                "effect_type": ep["effect_type"],
                "wins": wins,
                "ties": ties,
                "losses": losses,
                "cost_H0_usd": round(c0, 4),
                "cost_HF_usd": round(cf, 4),
                "cost_ratio": round(cf / c0, 2),
                "rank_H0_mu": rk_h0_mu[m],
                "rank_HF_mu": rk_hf_mu[m],
                "rank_H0_ex": rk_h0_ex[m],
                "rank_HF_ex": rk_hf_ex[m],
            }
        )
    write_csv(OUT_DIR / "model_regimes.csv", list(model_rows[0].keys()), model_rows)

    # 3. regime_summary.csv + equal-weight group CDFs
    regime_summary_rows = []
    regime_cdfs: dict[str, dict[str, list[float]]] = {}
    for g in REGIME_ORDER:
        ms = regime_models[g]
        F0_grp = np.mean([dist_map[(m, "H0")]["F"] for m in ms], axis=0)
        Ff_grp = np.mean([dist_map[(m, "HF")]["F"] for m in ms], axis=0)
        regime_cdfs[g] = {
            "H0": [round(float(x), 6) for x in F0_grp],
            "HF": [round(float(x), 6) for x in Ff_grp],
        }
        delta_grp = F0_grp - Ff_grp
        w1_grp = float(np.mean(np.abs(delta_grp[:-1])))
        dmu_grp = float(np.mean(delta_grp[:-1]))
        gap_grp = max(0.0, w1_grp - abs(dmu_grp))

        sub_rows = [r for r in model_rows if r["regime"] == g]
        h0_m = float(np.mean([r["h0_mu"] for r in sub_rows]))
        hf_m = float(np.mean([r["hf_mu"] for r in sub_rows]))
        h0_e = float(np.mean([r["h0_exact"] for r in sub_rows]))
        hf_e = float(np.mean([r["hf_exact"] for r in sub_rows]))
        mean_w1 = float(np.mean([r["W1"] for r in sub_rows]))
        mean_gap = float(np.mean([r["mixing_gap"] for r in sub_rows]))
        wins = sum(r["wins"] for r in sub_rows)
        ties = sum(r["ties"] for r in sub_rows)
        losses = sum(r["losses"] for r in sub_rows)
        mean_cost_ratio = float(np.mean([r["cost_ratio"] for r in sub_rows]))

        regime_summary_rows.append(
            {
                "regime": g,
                "regime_label": REGIME_LABEL[g],
                "formal_rule": REGIME_RULE[g],
                "n_models": len(ms),
                "n_runs": len(ms) * 40,
                "models": "; ".join(MODEL_SHORT[m] for m in ms),
                "mean_H0_pp": round(h0_m * 100, 2),
                "mean_HF_pp": round(hf_m * 100, 2),
                "delta_mu_pp": round((hf_m - h0_m) * 100, 2),
                "exact_H0_pp": round(h0_e * 100, 2),
                "exact_HF_pp": round(hf_e * 100, 2),
                "delta_exact_pp": round((hf_e - h0_e) * 100, 2),
                "mean_model_W1": round(mean_w1, 4),
                "mean_model_gap": round(mean_gap, 4),
                "pooled_cdf_W1": round(w1_grp, 4),
                "pooled_cdf_gap": round(gap_grp, 4),
                "paired_wins": wins,
                "paired_ties": ties,
                "paired_losses": losses,
                "mean_cost_ratio": round(mean_cost_ratio, 2),
            }
        )
    write_csv(OUT_DIR / "regime_summary.csv", list(regime_summary_rows[0].keys()), regime_summary_rows)

    # 4. regime_categories.csv (4 regimes x 4 BGP operational layers)
    cat_rows = []
    for g in REGIME_ORDER:
        ms = regime_models[g]
        for c in CAT_ORDER:
            p0s, pfs = [], []
            for m in ms:
                for arr, arm in [(p0s, "H0"), (pfs, "HF")]:
                    its = grouped[(m, arm)]
                    rate = np.mean(
                        [
                            sum(
                                p["satisfied"]
                                for p in r["property_results"]
                                if predicate_category(p["property_id"]) == c
                            )
                            / CAT_MAX[c]
                            for r in its
                        ]
                    )
                    arr.append(float(rate) * 100)
            cat_rows.append(
                {
                    "regime": g,
                    "regime_short": REGIME_SHORT[g],
                    "category": c,
                    "n_predicates": CAT_MAX[c],
                    "pass_H0_pp": round(float(np.mean(p0s)), 2),
                    "pass_HF_pp": round(float(np.mean(pfs)), 2),
                    "delta_pp": round(float(np.mean(pfs) - np.mean(p0s)), 2),
                }
            )
    write_csv(OUT_DIR / "regime_categories.csv", list(cat_rows[0].keys()), cat_rows)

    # 5. regime_probes.csv (4 regimes x incapability probes R1/R2/R3/C1/C2/C3 + stop shifts)
    probe_rows = []
    for g in REGIME_ORDER:
        ms = regime_models[g]
        for pid in ("R1", "R2", "R3", "C1", "C2", "C3"):
            r0s, rfs = [], []
            for m in ms:
                for arr, arm in [(r0s, "H0"), (rfs, "HF")]:
                    its = grouped[(m, arm)]
                    opps = sum(extract_probe_counts(r)[pid][0] for r in its)
                    errs = sum(extract_probe_counts(r)[pid][1] for r in its)
                    if opps > 0:
                        arr.append(errs / opps * 100)
            v0 = float(np.mean(r0s)) if r0s else 0.0
            vf = float(np.mean(rfs)) if rfs else 0.0
            probe_rows.append(
                {
                    "regime": g,
                    "regime_short": REGIME_SHORT[g],
                    "probe": pid,
                    "models_exposed_H0": len(r0s),
                    "models_exposed_HF": len(rfs),
                    "rate_H0_pct": round(v0, 2),
                    "rate_HF_pct": round(vf, 2),
                    "delta_pp": round(vf - v0, 2),
                }
            )
    write_csv(OUT_DIR / "regime_probes.csv", list(probe_rows[0].keys()), probe_rows)

    # 6. ranking_reversals.csv
    # Use raw values for strict reversals and tau-a. Ranks only order the display.
    tau_mu, rev_mu, tot_pairs = kendall_tau(h0_mu, hf_mu, MODEL_ORDER)
    tau_ex, rev_ex, _ = kendall_tau(h0_ex, hf_ex, MODEL_ORDER)
    tau_met, rev_met, _ = kendall_tau(hf_mu, hf_ex, MODEL_ORDER)
    rank_rows = []
    for m in sorted(MODEL_ORDER, key=lambda x: rk_h0_mu[x]):
        rank_rows.append(
            {
                "model": m,
                "model_short": MODEL_SHORT[m],
                "regime": regime_of[m],
                "regime_short": REGIME_SHORT[regime_of[m]],
                "H0_mean_pp": round(h0_mu[m] * 100, 1),
                "HF_mean_pp": round(hf_mu[m] * 100, 1),
                "rank_H0_mean": rk_h0_mu[m],
                "rank_HF_mean": rk_hf_mu[m],
                "shift_mean": rk_h0_mu[m] - rk_hf_mu[m],
                "H0_exact_pp": round(h0_ex[m] * 100, 1),
                "HF_exact_pp": round(hf_ex[m] * 100, 1),
                "rank_H0_exact": rk_h0_ex[m],
                "rank_HF_exact": rk_hf_ex[m],
                "shift_exact": rk_h0_ex[m] - rk_hf_ex[m],
            }
        )
    write_csv(OUT_DIR / "ranking_reversals.csv", list(rank_rows[0].keys()), rank_rows)

    # 7. variance_decomp.csv (4-regime R^2 + 2-way Model x Harness ANOVA)
    dmu_vals = [ep_map[m]["d_mu"] for m in MODEL_ORDER]
    grand_dmu = float(np.mean(dmu_vals))
    ss_tot_dmu = sum((v - grand_dmu) ** 2 for v in dmu_vals)
    ss_in_dmu = sum(
        sum((ep_map[m]["d_mu"] - float(np.mean([ep_map[k]["d_mu"] for k in ms]))) ** 2 for m in ms)
        for ms in regime_models.values()
    )
    r2_dmu = 1.0 - ss_in_dmu / ss_tot_dmu

    w1_vals = [ep_map[m]["w1"] for m in MODEL_ORDER]
    grand_w1 = float(np.mean(w1_vals))
    ss_tot_w1 = sum((v - grand_w1) ** 2 for v in w1_vals)
    ss_in_w1 = sum(
        sum((ep_map[m]["w1"] - float(np.mean([ep_map[k]["w1"] for k in ms]))) ** 2 for m in ms)
        for ms in regime_models.values()
    )
    r2_w1 = 1.0 - ss_in_w1 / ss_tot_w1

    # 2-way ANOVA across 440 H0/HF runs
    all_q = [r["scoring"]["score"] / M_CHECKS for r in runs]
    grand_q = float(np.mean(all_q))
    cell_q = {(m, a): float(np.mean([r["scoring"]["score"] / M_CHECKS for r in grouped[(m, a)]])) for m in MODEL_ORDER for a in ("H0", "HF")}
    m_q = {m: 0.5 * (cell_q[(m, "H0")] + cell_q[(m, "HF")]) for m in MODEL_ORDER}
    a_q = {a: float(np.mean([cell_q[(m, a)] for m in MODEL_ORDER])) for a in ("H0", "HF")}
    ss_tot_q = sum((v - grand_q) ** 2 for v in all_q)
    ss_m = 2 * 20 * sum((m_q[m] - grand_q) ** 2 for m in MODEL_ORDER)
    ss_a = 11 * 20 * sum((a_q[a] - grand_q) ** 2 for a in ("H0", "HF"))
    ss_ma = 20 * sum((cell_q[(m, a)] - m_q[m] - a_q[a] + grand_q) ** 2 for m in MODEL_ORDER for a in ("H0", "HF"))
    ss_e = sum((r["scoring"]["score"] / M_CHECKS - cell_q[(r["model_version"], r["arm"])]) ** 2 for r in runs)
    assert math.isclose(ss_m + ss_a + ss_ma + ss_e, ss_tot_q, abs_tol=1e-9)

    var_rows = [
        {"metric": "4_regime_R2_on_Delta_mu", "value": round(r2_dmu * 100, 2), "unit": "%"},
        {"metric": "4_regime_R2_on_W1", "value": round(r2_w1 * 100, 2), "unit": "%"},
        {"metric": "ANOVA_440_Model_Main", "value": round(ss_m / ss_tot_q * 100, 2), "unit": "%"},
        {"metric": "ANOVA_440_Harness_Main", "value": round(ss_a / ss_tot_q * 100, 2), "unit": "%"},
        {"metric": "ANOVA_440_Model_x_Harness", "value": round(ss_ma / ss_tot_q * 100, 2), "unit": "%"},
        {"metric": "ANOVA_440_Within_Episode_Noise", "value": round(ss_e / ss_tot_q * 100, 2), "unit": "%"},
        {"metric": "Interaction_to_Harness_Ratio", "value": round(ss_ma / ss_a, 2), "unit": "x"},
        {"metric": "Rank_Reversals_H0_vs_HF_Mean", "value": rev_mu, "unit": f"/{tot_pairs} pairs"},
        {"metric": "Kendall_Tau_H0_vs_HF_Mean", "value": round(tau_mu, 3), "unit": "tau"},
        {"metric": "Rank_Reversals_H0_vs_HF_Exact", "value": rev_ex, "unit": f"/{tot_pairs} pairs"},
        {"metric": "Kendall_Tau_H0_vs_HF_Exact", "value": round(tau_ex, 3), "unit": "tau"},
        {"metric": "Rank_Reversals_Mean_vs_Exact_HF", "value": rev_met, "unit": f"/{tot_pairs} pairs"},
    ]
    write_csv(OUT_DIR / "variance_decomp.csv", list(var_rows[0].keys()), var_rows)

    # 8. JSON bundle for plotting
    summary = {
        "n_runs": len(runs),
        "n_models": len(MODEL_ORDER),
        "regime_order": REGIME_ORDER,
        "regime_models": regime_models,
        "regime_cdfs": regime_cdfs,
        "model_cdfs": {
            m: {
                "H0": [round(float(x), 6) for x in dist_map[(m, "H0")]["F"]],
                "HF": [round(float(x), 6) for x in dist_map[(m, "HF")]["F"]],
            }
            for m in ordered_models
        },
        "prop_ids": prop_ids,
        "failed_vectors": failed_vectors,
        "r2_dmu_pct": round(r2_dmu * 100, 1),
        "r2_w1_pct": round(r2_w1 * 100, 1),
        "interaction_ratio": round(ss_ma / ss_a, 1),
        "rank_reversals_mu": rev_mu,
        "rank_reversals_ex": rev_ex,
        "rank_reversals_metric_hf": rev_met,
    }
    (OUT_DIR / "paper1_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Paper 1 grouped analysis complete: 440 runs, 11 models, 4 regimes.")
    print(f"  4-regime R^2: Delta_mu = {r2_dmu*100:.1f}%, W1 = {r2_w1*100:.1f}%")
    print(f"  Model x Harness / Harness main ratio = {ss_ma/ss_a:.1f}x")
    print(f"  Rank reversals: H0 vs HF Mean={rev_mu}/55, Exact={rev_ex}/55; Mean vs Exact under HF={rev_met}/55")


if __name__ == "__main__":
    main()
