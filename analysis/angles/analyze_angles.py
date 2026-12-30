#!/usr/bin/env python3
"""Deep sub-analysis of 5 standalone research angles across all 1,280 runs (11 models).

Produces clean, self-contained CSV tables in `analysis/angles/tables/`:
  Angle 1: Ephemeral Context Injection & Prompt KV-Cache Collapse
           - a1_cache_hf_11models.csv
           - a1_cache_16arms.csv
  Angle 2: A/A Negative Control (`inert`) & Empirical Benchmark Noise Floor
           - a2_inert_control.csv
           - a2_false_positive_curve.csv
  Angle 3: Target vs. Incidental Causal Pathways (Exact Kitagawa Decomposition)
           - a3_incidental_pathways.csv
  Angle 4: Proxy-Metric Inversion, Bundling Penalty & Variance Decomposition
           - a4_proxy_inversion.csv
           - a4_bundling_hierarchy.csv
           - a4_variance_decomp.csv
  Angle 5: Serving-Fingerprint Drift & Outcome-Metric Sensitivity
           - a5_fingerprint_drift.csv
           - a5_metric_sensitivity.csv

Usage:
    python3 analysis/angles/analyze_angles.py
"""
from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ANALYSIS_DIR = HERE.parent
OUT_DIR = HERE / "tables"

sys.path.insert(0, str(ANALYSIS_DIR))
from analyze_study_a import (  # noqa: E402
    ARM_ORDER,
    FULL_GRID_MODELS,
    M_CHECKS,
    MODEL_ORDER,
    MODEL_SHORT,
    distribution_summary,
    effect_profile,
    extract_probe_counts,
    load_all_runs,
    paired_bootstrap_ci,
    real_fingerprints,
)

INJECTION_CLASS = {
    "H0": "no_injection",
    "G1": "no_injection",
    "G2": "no_injection",
    "control": "no_injection",
    "inert": "no_injection",
    "all": "static_system_workflow",
    "router": "static_system_workflow",
    "I2": "conditional_ephemeral",
    "I4": "conditional_ephemeral",
    "I1": "always_on_ephemeral",
    "I3": "always_on_ephemeral",
    "I5": "always_on_ephemeral",
    "I1+G1": "always_on_ephemeral",
    "information": "always_on_ephemeral",
    "HF": "always_on_ephemeral",
    "order": "always_on_ephemeral",
}

ARM_TIER = {
    "H0": "Baseline",
    "I1": "Single Info",
    "I2": "Single Info",
    "I3": "Single Info",
    "I4": "Single Info",
    "I5": "Single Info",
    "order": "Single Info (Order)",
    "G1": "Single Guard",
    "G2": "Single Guard",
    "I1+G1": "Bundle",
    "information": "Bundle",
    "control": "Bundle",
    "HF": "Bundle",
    "all": "Rigid Workflow",
    "router": "Rigid Workflow",
    "inert": "A/A Control",
}


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in rows:
            w.writerow(row)


def run_angle1_caching(grouped: dict[tuple[str, str], list[dict]]) -> None:
    rows_11 = []
    for m in MODEL_ORDER:
        h0 = grouped[(m, "H0")]
        hf = grouped[(m, "HF")]
        pt0 = sum(r["metrics"]["token_usage"]["prompt_tokens"] for r in h0)
        ct0 = sum(r["metrics"]["token_usage"].get("cached_tokens", 0) for r in h0)
        ptf = sum(r["metrics"]["token_usage"]["prompt_tokens"] for r in hf)
        ctf = sum(r["metrics"]["token_usage"].get("cached_tokens", 0) for r in hf)
        c0 = sum(float(r["metrics"]["cost_usd"]) for r in h0)
        cf = sum(float(r["metrics"]["cost_usd"]) for r in hf)
        s0 = np.mean([r["scoring"]["score"] / M_CHECKS for r in h0])
        sf = np.mean([r["scoring"]["score"] / M_CHECKS for r in hf])
        ex0 = sum(r["scoring"]["score"] == M_CHECKS for r in h0)
        exf = sum(r["scoring"]["score"] == M_CHECKS for r in hf)
        cr0 = ct0 / pt0 if pt0 else 0.0
        crf = ctf / ptf if ptf else 0.0
        rows_11.append(
            {
                "model": m,
                "model_short": MODEL_SHORT[m],
                "prompt_tok_H0": round(pt0 / len(h0), 1),
                "prompt_tok_HF": round(ptf / len(hf), 1),
                "cache_rate_H0": round(cr0, 4),
                "cache_rate_HF": round(crf, 4),
                "delta_cache_pp": round((crf - cr0) * 100, 2),
                "cost_H0_usd": round(c0, 5),
                "cost_HF_usd": round(cf, 5),
                "cost_change_pct": round((cf / c0 - 1.0) * 100, 2),
                "delta_mu_pp": round((sf - s0) * 100, 2),
                "delta_exact_runs": exf - ex0,
            }
        )
    write_csv(OUT_DIR / "a1_cache_hf_11models.csv", list(rows_11[0].keys()), rows_11)

    rows_16 = []
    for m in FULL_GRID_MODELS:
        c_ref = sum(float(r["metrics"]["cost_usd"]) for r in grouped[(m, "H0")])
        for arm in ARM_ORDER:
            items = grouped[(m, arm)]
            pt = sum(r["metrics"]["token_usage"]["prompt_tokens"] for r in items)
            ct = sum(r["metrics"]["token_usage"].get("cached_tokens", 0) for r in items)
            cost = sum(float(r["metrics"]["cost_usd"]) for r in items)
            mu = float(np.mean([r["scoring"]["score"] / M_CHECKS for r in items]))
            rows_16.append(
                {
                    "model": m,
                    "model_short": MODEL_SHORT[m],
                    "arm": arm,
                    "injection_class": INJECTION_CLASS[arm],
                    "mean_prompt_tokens": round(pt / len(items), 1),
                    "mean_cached_tokens": round(ct / len(items), 1),
                    "cache_hit_rate": round(ct / pt, 4) if pt else 0.0,
                    "total_cost_usd": round(cost, 5),
                    "cost_ratio_vs_H0": round(cost / c_ref, 3),
                    "mean_quality": round(mu, 4),
                }
            )
    write_csv(OUT_DIR / "a1_cache_16arms.csv", list(rows_16[0].keys()), rows_16)


def run_angle2_inert_noise(grouped: dict[tuple[str, str], list[dict]]) -> None:
    inert_rows = []
    rng = np.random.default_rng(20261230)
    pooled_h0 = []
    pooled_in = []

    for m_idx, m in enumerate(FULL_GRID_MODELS):
        h0_map = {r["block"]: r["scoring"]["score"] for r in grouped[(m, "H0")]}
        in_map = {r["block"]: r["scoring"]["score"] for r in grouped[(m, "inert")]}
        blocks = sorted(h0_map)
        s0 = [h0_map[b] for b in blocks]
        si = [in_map[b] for b in blocks]
        pooled_h0.extend(s0)
        pooled_in.extend(si)

        diffs = [(si[i] - s0[i]) / M_CHECKS for i in range(len(blocks))]
        boot = paired_bootstrap_ci(diffs, n_boot=10_000, seed=20263000 + m_idx, family_size=3)
        ep = effect_profile(distribution_summary(s0), distribution_summary(si))

        # Exact paired sign-flip permutation p-value (two-sided, 20,000 draws)
        d_arr = np.asarray(diffs, dtype=float)
        obs = abs(float(d_arr.mean()))
        signs = rng.choice([-1.0, 1.0], size=(20_000, len(d_arr)))
        perm_p = float(np.mean(np.abs((signs * d_arr).mean(axis=1)) >= obs - 1e-12))

        inert_rows.append(
            {
                "model": m,
                "model_short": MODEL_SHORT[m],
                "n_blocks": len(blocks),
                "h0_mean_45": round(float(np.mean(s0)), 2),
                "inert_mean_45": round(float(np.mean(si)), 2),
                "delta_mu_pp": round(ep["d_mu"] * 100, 2),
                "ci95_low_pp": round(boot["ci95_low"] * 100, 2),
                "ci95_high_pp": round(boot["ci95_high"] * 100, 2),
                "h0_exact": sum(x == M_CHECKS for x in s0),
                "inert_exact": sum(x == M_CHECKS for x in si),
                "W1_pp": round(ep["w1"] * 100, 2),
                "perm_p_two_sided": round(perm_p, 4),
            }
        )

    # Add pooled 3-model row
    p_diffs = [(pooled_in[i] - pooled_h0[i]) / M_CHECKS for i in range(len(pooled_h0))]
    p_boot = paired_bootstrap_ci(p_diffs, n_boot=10_000, seed=20263999, family_size=1)
    p_ep = effect_profile(distribution_summary(pooled_h0), distribution_summary(pooled_in))
    d_arr = np.asarray(p_diffs, dtype=float)
    signs = rng.choice([-1.0, 1.0], size=(20_000, len(d_arr)))
    perm_p = float(np.mean(np.abs((signs * d_arr).mean(axis=1)) >= abs(float(d_arr.mean())) - 1e-12))
    inert_rows.append(
        {
            "model": "POOLED_3_MODELS",
            "model_short": "Pooled (3 Models)",
            "n_blocks": len(pooled_h0),
            "h0_mean_45": round(float(np.mean(pooled_h0)), 2),
            "inert_mean_45": round(float(np.mean(pooled_in)), 2),
            "delta_mu_pp": round(p_ep["d_mu"] * 100, 2),
            "ci95_low_pp": round(p_boot["ci95_low"] * 100, 2),
            "ci95_high_pp": round(p_boot["ci95_high"] * 100, 2),
            "h0_exact": sum(x == M_CHECKS for x in pooled_h0),
            "inert_exact": sum(x == M_CHECKS for x in pooled_in),
            "W1_pp": round(p_ep["w1"] * 100, 2),
            "perm_p_two_sided": round(perm_p, 4),
        }
    )
    write_csv(OUT_DIR / "a2_inert_control.csv", list(inert_rows[0].keys()), inert_rows)

    # Monte Carlo empirical false-positive curve from real identical-harness pools (H0 + inert)
    fp_rows = []
    n_grid = [1, 2, 3, 5, 10, 15, 20, 30, 50]
    n_trials = 20_000
    pools = {}
    for m in FULL_GRID_MODELS:
        vals = [
            r["scoring"]["score"] / M_CHECKS
            for r in grouped[(m, "H0")] + grouped[(m, "inert")]
        ]
        pools[MODEL_SHORT[m]] = np.asarray(vals, dtype=float)
    pools["Pooled (3 Models)"] = np.concatenate(list(pools.values()))

    for label, pool in pools.items():
        for n in n_grid:
            a = rng.choice(pool, size=(n_trials, n), replace=True).mean(axis=1)
            b = rng.choice(pool, size=(n_trials, n), replace=True).mean(axis=1)
            abs_d = np.abs(a - b)
            fp_rows.append(
                {
                    "model_short": label,
                    "sample_size_N": n,
                    "prob_ge_5pp": round(float(np.mean(abs_d >= 0.05)), 4),
                    "prob_ge_10pp": round(float(np.mean(abs_d >= 0.10)), 4),
                    "prob_ge_15pp": round(float(np.mean(abs_d >= 0.15)), 4),
                    "median_abs_diff_pp": round(float(np.median(abs_d) * 100), 2),
                    "p95_abs_diff_pp": round(float(np.quantile(abs_d, 0.95) * 100), 2),
                }
            )
    write_csv(OUT_DIR / "a2_false_positive_curve.csv", list(fp_rows[0].keys()), fp_rows)


def run_angle3_incidental_pathways(grouped: dict[tuple[str, str], list[dict]]) -> None:
    """Exact Kitagawa decomposition of Delta_mu into pre-action truncation vs post-action quality."""

    def decompose_pair(label: str, model: str, ref_arm: str, cand_arm: str) -> dict:
        ref = grouped[(model, ref_arm)]
        cand = grouped[(model, cand_arm)]

        def stats(items: list[dict]) -> tuple[int, float, float, float, int]:
            trunc = [
                r
                for r in items
                if r["metrics"]["termination_reason"] == "length"
                and r["metrics"]["turns_to_complete"] == 1
                and r["metrics"]["total_commands"] == 0
            ]
            active = [r for r in items if r not in trunc]
            # Verify all Turn-1 zero-cmd length crashes score 0
            assert all(r["scoring"]["score"] == 0 for r in trunc)
            p_act = len(active) / len(items)
            mu_act = float(np.mean([r["scoring"]["score"] / M_CHECKS for r in active])) if active else 0.0
            mu_all = float(np.mean([r["scoring"]["score"] / M_CHECKS for r in items]))
            sub_perfect = sum(
                1 for r in items if r["metrics"]["termination_reason"] == "submitted" and r["scoring"]["score"] == M_CHECKS
            )
            return len(trunc), p_act, mu_act, mu_all, sub_perfect

        t0, p0, m0, mu0, _ = stats(ref)
        t1, p1, m1, mu1, _ = stats(cand)
        d_mu = mu1 - mu0
        pre_action = (p1 - p0) * 0.5 * (m0 + m1)
        in_episode = 0.5 * (p0 + p1) * (m1 - m0)
        assert abs((pre_action + in_episode) - d_mu) < 1e-12

        # Check R1/G1 exposure under H0 & HF
        r1_err_ref = sum(extract_probe_counts(r)["R1"][1] for r in ref)
        g1_refusals_cand = sum(
            int((r["audit"]["counts"].get("mediation") or {}).get("calls_G1", 0)) for r in cand
        )
        return {
            "label": label,
            "model": model,
            "model_short": MODEL_SHORT[model],
            "ref_arm": ref_arm,
            "cand_arm": cand_arm,
            "trunc_ref": t0,
            "trunc_cand": t1,
            "p_active_ref": round(p0, 4),
            "p_active_cand": round(p1, 4),
            "mu_active_ref_pp": round(m0 * 100, 2),
            "mu_active_cand_pp": round(m1 * 100, 2),
            "total_delta_mu_pp": round(d_mu * 100, 2),
            "pre_action_channel_pp": round(pre_action * 100, 2),
            "in_episode_channel_pp": round(in_episode * 100, 2),
            "r1_errors_ref": r1_err_ref,
            "g1_refusals_cand": g1_refusals_cand,
        }

    rows = [decompose_pair(f"{MODEL_SHORT[m]} (HF vs H0)", m, "H0", "HF") for m in MODEL_ORDER]
    # Also include DeepSeek WF: All and Gemma WF: Router as classic workflow truncation cases
    rows.append(decompose_pair("DeepSeek (WF:All vs H0)", "deepseek/deepseek-v4.1-flash-1214", "H0", "all"))
    rows.append(decompose_pair("Gemma (I4 vs H0)", "google/gemma-4-26b-a4b-it", "H0", "I4"))
    write_csv(OUT_DIR / "a3_incidental_pathways.csv", list(rows[0].keys()), rows)


def run_angle4_proxy_and_bundling(grouped: dict[tuple[str, str], list[dict]]) -> None:
    # 4a. Proxy-metric inversion across all 11 models (H0 vs HF)
    proxy_rows = []
    for m in MODEL_ORDER:
        h0 = grouped[(m, "H0")]
        hf = grouped[(m, "HF")]

        def rate(items: list[dict], pid: str) -> float | None:
            opps = sum(extract_probe_counts(r)[pid][0] for r in items)
            errs = sum(extract_probe_counts(r)[pid][1] for r in items)
            return (errs / opps) if opps > 0 else None

        r1_0, r1_f = rate(h0, "R1"), rate(hf, "R1")
        r2_0, r2_f = rate(h0, "R2"), rate(hf, "R2")
        r3_0, r3_f = rate(h0, "R3"), rate(hf, "R3")
        inv0 = sum(int(((r["audit"]["counts"].get("dispatched") or {}).get("invalid", 0))) > 0 for r in h0)
        invf = sum(int(((r["audit"]["counts"].get("dispatched") or {}).get("invalid", 0))) > 0 for r in hf)
        mu0 = float(np.mean([r["scoring"]["score"] / M_CHECKS for r in h0]))
        muf = float(np.mean([r["scoring"]["score"] / M_CHECKS for r in hf]))
        ex0 = sum(r["scoring"]["score"] == M_CHECKS for r in h0) / len(h0)
        exf = sum(r["scoring"]["score"] == M_CHECKS for r in hf) / len(hf)

        dr1 = (r1_f - r1_0) * 100 if (r1_0 is not None and r1_f is not None) else 0.0
        dr2 = (r2_f - r2_0) * 100 if (r2_0 is not None and r2_f is not None) else 0.0
        dr3 = (r3_f - r3_0) * 100 if (r3_0 is not None and r3_f is not None) else 0.0
        dmu = (muf - mu0) * 100
        dex = (exf - ex0) * 100

        proxy_improved = (dr1 < -0.1) or (dr2 < -0.5) or (dr3 < -0.5) or (invf < inv0)
        outcome_worse_or_flat = (dmu <= 0.0) or (dex < 0.0)
        inversion = proxy_improved and outcome_worse_or_flat

        proxy_rows.append(
            {
                "model": m,
                "model_short": MODEL_SHORT[m],
                "r1_H0_pct": round((r1_0 or 0.0) * 100, 2),
                "r1_HF_pct": round((r1_f or 0.0) * 100, 2),
                "delta_r1_pp": round(dr1, 2),
                "inv_dispatch_H0": inv0,
                "inv_dispatch_HF": invf,
                "r2_H0_pct": round((r2_0 or 0.0) * 100, 2),
                "r2_HF_pct": round((r2_f or 0.0) * 100, 2),
                "delta_r2_pp": round(dr2, 2),
                "r3_H0_pct": round((r3_0 or 0.0) * 100, 2),
                "r3_HF_pct": round((r3_f or 0.0) * 100, 2),
                "delta_r3_pp": round(dr3, 2),
                "delta_mu_pp": round(dmu, 2),
                "delta_exact_pp": round(dex, 2),
                "proxy_improved": proxy_improved,
                "proxy_inversion": inversion,
            }
        )
    write_csv(OUT_DIR / "a4_proxy_inversion.csv", list(proxy_rows[0].keys()), proxy_rows)

    # 4b. Bundling hierarchy across 3 full-grid models (60 runs/arm)
    h0_3m = float(
        np.mean([r["scoring"]["score"] / M_CHECKS for m in FULL_GRID_MODELS for r in grouped[(m, "H0")]])
    )
    h0_ex = sum(r["scoring"]["score"] == M_CHECKS for m in FULL_GRID_MODELS for r in grouped[(m, "H0")])
    hier_rows = []
    for arm in ARM_ORDER:
        items = [r for m in FULL_GRID_MODELS for r in grouped[(m, arm)]]
        mu = float(np.mean([r["scoring"]["score"] / M_CHECKS for r in items]))
        ex = sum(r["scoring"]["score"] == M_CHECKS for r in items)
        cost = sum(float(r["metrics"]["cost_usd"]) for r in items)
        ds_mu = float(np.mean([r["scoring"]["score"] / M_CHECKS for r in grouped[(FULL_GRID_MODELS[0], arm)]]))
        qw_mu = float(np.mean([r["scoring"]["score"] / M_CHECKS for r in grouped[(FULL_GRID_MODELS[1], arm)]]))
        gm_mu = float(np.mean([r["scoring"]["score"] / M_CHECKS for r in grouped[(FULL_GRID_MODELS[2], arm)]]))
        hier_rows.append(
            {
                "arm": arm,
                "tier": ARM_TIER[arm],
                "pooled_mean_45": round(mu * M_CHECKS, 2),
                "pooled_delta_pp": round((mu - h0_3m) * 100, 2),
                "pooled_exact_60": ex,
                "delta_exact_60": ex - h0_ex,
                "pooled_cost_usd": round(cost, 4),
                "deepseek_pp": round(ds_mu * 100, 2),
                "qwen_pp": round(qw_mu * 100, 2),
                "gemma_pp": round(gm_mu * 100, 2),
            }
        )
    write_csv(OUT_DIR / "a4_bundling_hierarchy.csv", list(hier_rows[0].keys()), hier_rows)

    # 4c. Two-way ANOVA Sum-of-Squares Variance Decomposition
    def anova_2way(design_name: str, models: list[str], arms: list[str]) -> dict:
        cell_means = {}
        all_vals = []
        for m in models:
            for a in arms:
                vals = [r["scoring"]["score"] / M_CHECKS for r in grouped[(m, a)]]
                cell_means[(m, a)] = float(np.mean(vals))
                all_vals.extend(vals)
        grand = float(np.mean(all_vals))
        n_cell = len(grouped[(models[0], arms[0])])
        m_means = {m: float(np.mean([cell_means[(m, a)] for a in arms])) for m in models}
        a_means = {a: float(np.mean([cell_means[(m, a)] for m in models])) for a in arms}

        ss_total = sum((v - grand) ** 2 for v in all_vals)
        ss_model = len(arms) * n_cell * sum((m_means[m] - grand) ** 2 for m in models)
        ss_arm = len(models) * n_cell * sum((a_means[a] - grand) ** 2 for a in arms)
        ss_inter = n_cell * sum(
            (cell_means[(m, a)] - m_means[m] - a_means[a] + grand) ** 2 for m in models for a in arms
        )
        ss_error = sum(
            (r["scoring"]["score"] / M_CHECKS - cell_means[(m, a)]) ** 2
            for m in models
            for a in arms
            for r in grouped[(m, a)]
        )
        assert abs((ss_model + ss_arm + ss_inter + ss_error) - ss_total) < 1e-9
        return {
            "design": design_name,
            "n_runs": len(all_vals),
            "n_models": len(models),
            "n_arms": len(arms),
            "ss_total": round(ss_total, 4),
            "pct_model_main": round(ss_model / ss_total * 100, 2),
            "pct_arm_main": round(ss_arm / ss_total * 100, 2),
            "pct_model_x_arm": round(ss_inter / ss_total * 100, 2),
            "pct_within_episode_noise": round(ss_error / ss_total * 100, 2),
            "interaction_to_arm_ratio": round(ss_inter / ss_arm, 2) if ss_arm > 1e-12 else "",
        }

    active_15 = [a for a in ARM_ORDER if a != "inert"]
    no_wf_13 = [a for a in ARM_ORDER if a not in ("inert", "all", "router")]
    var_rows = [
        anova_2way("11 models x (H0, HF)", MODEL_ORDER, ["H0", "HF"]),
        anova_2way("3 full-grid models x 15 active arms", FULL_GRID_MODELS, active_15),
        anova_2way("3 full-grid models x 13 non-workflow arms", FULL_GRID_MODELS, no_wf_13),
    ]
    write_csv(OUT_DIR / "a4_variance_decomp.csv", list(var_rows[0].keys()), var_rows)


def run_angle5_drift_and_metrics(grouped: dict[tuple[str, str], list[dict]]) -> None:
    # 5a. Serving-fingerprint drift & block-split check
    drift_rows = []
    for m in MODEL_ORDER:
        h0_map = {r["block"]: r for r in grouped[(m, "H0")]}
        hf_map = {r["block"]: r for r in grouped[(m, "HF")]}
        blocks = sorted(h0_map)
        all_fps = sorted(
            {fp for b in blocks for r in (h0_map[b], hf_map[b]) for fp in real_fingerprints(r)}
        )
        if len(all_fps) <= 1:
            d_all = np.mean([(hf_map[b]["scoring"]["score"] - h0_map[b]["scoring"]["score"]) / M_CHECKS for b in blocks])
            drift_rows.append(
                {
                    "model": m,
                    "model_short": MODEL_SHORT[m],
                    "distinct_fingerprints": len(all_fps),
                    "subset": "all_blocks",
                    "n_blocks": len(blocks),
                    "h0_mean_45": round(float(np.mean([h0_map[b]["scoring"]["score"] for b in blocks])), 2),
                    "hf_mean_45": round(float(np.mean([hf_map[b]["scoring"]["score"] for b in blocks])), 2),
                    "delta_mu_pp": round(float(d_all * 100), 2),
                    "fingerprints_seen": "|".join(all_fps) if all_fps else "unreported",
                }
            )
        else:
            # Classify blocks into matched single-fingerprint vs mixed-fingerprint blocks
            same_fp = []
            mixed_fp = []
            for b in blocks:
                f0 = set(real_fingerprints(h0_map[b]))
                ff = set(real_fingerprints(hf_map[b]))
                union = f0 | ff
                if len(union) == 1:
                    same_fp.append(b)
                else:
                    mixed_fp.append(b)
            for sub_name, sub_blks in [("all_blocks", blocks), ("single_shared_fp", same_fp), ("mixed_fp", mixed_fp)]:
                if not sub_blks:
                    continue
                h0_m = float(np.mean([h0_map[b]["scoring"]["score"] for b in sub_blks]))
                hf_m = float(np.mean([hf_map[b]["scoring"]["score"] for b in sub_blks]))
                drift_rows.append(
                    {
                        "model": m,
                        "model_short": MODEL_SHORT[m],
                        "distinct_fingerprints": len(all_fps),
                        "subset": sub_name,
                        "n_blocks": len(sub_blks),
                        "h0_mean_45": round(h0_m, 2),
                        "hf_mean_45": round(hf_m, 2),
                        "delta_mu_pp": round((hf_m - h0_m) / M_CHECKS * 100, 2),
                        "fingerprints_seen": "|".join(all_fps),
                    }
                )
    write_csv(OUT_DIR / "a5_fingerprint_drift.csv", list(drift_rows[0].keys()), drift_rows)

    # 5b. Outcome-metric verdict sensitivity across all 11 models (H0 vs HF)
    def sign_lbl(val: float, eps: float = 1e-9) -> str:
        if val > eps:
            return "gain"
        if val < -eps:
            return "loss"
        return "tie"

    metric_rows = []
    for m in MODEL_ORDER:
        s0 = [r["scoring"]["score"] for r in grouped[(m, "H0")]]
        sf = [r["scoring"]["score"] for r in grouped[(m, "HF")]]
        ep = effect_profile(distribution_summary(s0), distribution_summary(sf))
        c0 = sum(float(r["metrics"]["cost_usd"]) for r in grouped[(m, "H0")])
        cf = sum(float(r["metrics"]["cost_usd"]) for r in grouped[(m, "HF")])

        v_mu = sign_lbl(ep["d_mu"])
        v_ex = sign_lbl(ep["d_p100"])
        v_q05 = sign_lbl(ep["d_q05"])
        v_q50 = sign_lbl(ep["d_q50"])
        v_dom = "gain" if ep["in_M_dom"] else ("loss" if ep["effect_type"] == "negative" else "tie")
        v_cost = sign_lbl(c0 - cf)  # positive = cheaper under HF

        quality_verdicts = {v_mu, v_ex, v_q05, v_q50, v_dom}
        has_conflict = ("gain" in quality_verdicts and "loss" in quality_verdicts) or (
            v_mu != v_ex
        )
        metric_rows.append(
            {
                "model": m,
                "model_short": MODEL_SHORT[m],
                "effect_type": ep["effect_type"],
                "delta_mu_pp": round(ep["d_mu"] * 100, 2),
                "delta_exact_pp": round(ep["d_p100"] * 100, 2),
                "delta_Q05_pp": round(ep["d_q05"] * 100, 2),
                "delta_Q50_pp": round(ep["d_q50"] * 100, 2),
                "verdict_mean": v_mu,
                "verdict_exact": v_ex,
                "verdict_Q05": v_q05,
                "verdict_Q50": v_q50,
                "verdict_dom": v_dom,
                "verdict_cost": v_cost,
                "verdict_conflict": has_conflict,
            }
        )
    write_csv(OUT_DIR / "a5_metric_sensitivity.csv", list(metric_rows[0].keys()), metric_rows)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    runs, _ = load_all_runs()
    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in runs:
        grouped[(r["model_version"], r["arm"])].append(r)

    run_angle1_caching(grouped)
    run_angle2_inert_noise(grouped)
    run_angle3_incidental_pathways(grouped)
    run_angle4_proxy_and_bundling(grouped)
    run_angle5_drift_and_metrics(grouped)
    print(f"Wrote all 5-angle sub-analysis CSV tables to {OUT_DIR}")


if __name__ == "__main__":
    main()
