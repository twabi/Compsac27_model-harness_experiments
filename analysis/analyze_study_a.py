#!/usr/bin/env python3
"""Reproducible analysis pipeline for unified Study A (1,280 completed BGP runs, 11 models).

Merges the initial 1,040-run Study A collection (5 models: 3 full 16-arm grids +
2 H0/HF pairs) with the 240-run Study A extension (6 additional H0/HF models)
under the identical Gao-Rexford BGP task, pinned FRR image, 45-predicate
evaluator, 30s settling rule, and measurement audit.

Computes EVERY formal summary defined in the unified formalization
(`harness_formalization.tex`: s01_distributions, s10_probing, s11_attribution,
s12_effects):
  - Empirical CDFs F_H(q) over q in {0, 1/45, ..., 1}
  - Distribution summaries: mean mu_H, variance sigma_H^2, variance bound ratio
    sigma_H^2 / (mu_H (1 - mu_H)), survival/success probabilities p_H(tau),
    and exact infimum quantiles F_H^{-1}(0.05), F_H^{-1}(0.50), F_H^{-1}(0.95)
  - Full effect profiles Delta_{H, H0} = (d_mu, d_var, d_p(1), d_Q05, d_Q50,
    d_Q95, W_1), signed area decomposition (A+, A-, mixing gap W_1 - |d_mu|),
    effect type (positive / negative / mixed / null), and viable model sets
    (M_dom, M_mu, M_tau1)
  - Distributional interaction curves I_{ij}(q) = Delta_{ij}(q) - Delta_i(q) - Delta_j(q)
    for both (I1, G1) and (Info, Ctrl) on all 3 full-grid models
  - Probing quantities u_j (exposure), v_j (run error rate), r_hat_j (pooled
    opportunity error rate) for R1, R2, R3, C1, C2, C3
  - Failure distribution vectors Phi_H | S_H = 0 and equal-score divergence
  - Paired-block bootstrap 95% CIs (unadjusted & Bonferroni-adjusted) for HF-H0
    across all 11 models, plus the 10 prespecified Study A primary contrasts
  - Stop reasons, costs, prompt caching, serving fingerprints, and replaced attempts

Reads exclusively from `../results/study_a/` and `../results/study_a_plus/main/`
(no private SQLite required; raw result folders remain read-only).

Usage:
    python3 analysis/analyze_study_a.py
"""
from __future__ import annotations

import csv
import json
import math
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
STUDY_A_DIR = ROOT / "results" / "study_a"
STUDY_A_RUNS = STUDY_A_DIR / "runs" / "bgp_gao_rexford"
STUDY_A_EXT_RUNS = ROOT / "results" / "study_a_plus" / "main" / "runs" / "bgp_gao_rexford"
PRIMARY_JSON = STUDY_A_DIR / "primary_analysis.json"
OUT_DIR = Path(__file__).resolve().parent / "tables"

M_CHECKS = 45
Q_LEVELS = np.arange(M_CHECKS + 1) / M_CHECKS  # 0/45, 1/45, ..., 45/45
EXPECTED_IMAGE = (
    "frrouting/frr@sha256:990e83490108b686fd6df3b1cafa6bdbb2714acb00eedb9a89693946f46f45ce"
)

# All 11 models ordered strictly by baseline H0 mean quality descending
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
ORIGINAL_5_MODELS = [
    "deepseek/deepseek-v4.1-flash-1214",
    "z-ai/glm-5.4",
    "qwen/qwen4-35b-a3b",
    "google/gemma-4-26b-a4b-it",
    "ibm-granite/granite-4.2-8b",
]
FULL_GRID_MODELS = [
    "deepseek/deepseek-v4.1-flash-1214",
    "qwen/qwen4-35b-a3b",
    "google/gemma-4-26b-a4b-it",
]
MODEL_SHORT = {
    "meta/muse-ember-1.1": "Muse-Ember-1.1",
    "deepseek/deepseek-v4.1-flash-1214": "DeepSeek-V4.1-Flash",
    "thinkingmachines/inkling-2-small": "Inkling-2-Small",
    "moonshotai/kimi-k3.2-flash": "Kimi-K3.2-Flash",
    "z-ai/glm-5.4": "GLM-5.4",
    "qwen/qwen4-35b-a3b": "Qwen4-35B-A3B",
    "thinkingmachines/inkling-2-mini": "Inkling-2-Mini",
    "openai/gpt-6-luna": "GPT-6-Luna",
    "google/gemma-4-26b-a4b-it": "Gemma-4-26B-A4B",
    "nvidia/nemotron-3.5-super-vl": "Nemotron-3.5-VL",
    "ibm-granite/granite-4.2-8b": "Granite-4.2-8B",
}
MODEL_COHORT = {
    m: ("core_16arm" if m in FULL_GRID_MODELS else ("core_pair" if m in ORIGINAL_5_MODELS else "ext_pair"))
    for m in MODEL_ORDER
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
STOP_ORDER = [
    "submitted",
    "decision limit",
    "command limit",
    "length",
    "time limit",
    "no tool",
]
CAT_ORDER = ["session", "reach", "export", "prefer"]
CAT_MAX = {"session": 9, "reach": 21, "export": 11, "prefer": 4}


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in rows:
            w.writerow(row)


def wilson_ci(successes: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    p = successes / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def ecdf_vector(int_scores: list[int]) -> np.ndarray:
    """Empirical CDF F_H(k/45) for k = 0..45 (length 46)."""
    arr = np.asarray(int_scores, dtype=int)
    return np.array([(arr <= k).mean() for k in range(M_CHECKS + 1)], dtype=float)


def quantile_inf(F: np.ndarray, u: float) -> float:
    """Exact infimum quantile F^{-1}(u) = inf{q : F(q) >= u} (Eq. 6)."""
    idx = int(np.searchsorted(F, u - 1e-12, side="left"))
    idx = min(idx, M_CHECKS)
    return float(Q_LEVELS[idx])


def survival_at(F: np.ndarray, tau: float) -> float:
    """p_H(tau) = 1 - F_H(tau^-) = P(Q_H >= tau) (Eq. 3-4)."""
    k_min = int(math.ceil(tau * M_CHECKS - 1e-12))
    if k_min <= 0:
        return 1.0
    if k_min > M_CHECKS:
        return 0.0
    return float(1.0 - F[k_min - 1])


def distribution_summary(int_scores: list[int]) -> dict:
    F = ecdf_vector(int_scores)
    q_vals = np.asarray(int_scores, dtype=float) / M_CHECKS
    mu = float(q_vals.mean())
    mu_cdf = float(np.mean(1.0 - F[:-1]))
    assert math.isclose(mu, mu_cdf, abs_tol=1e-12)
    var_pop = float(np.mean((q_vals - mu) ** 2))
    var_sample = float(np.var(q_vals, ddof=1)) if len(q_vals) > 1 else 0.0
    var_bound = mu * (1.0 - mu)
    return {
        "F": F,
        "mu": mu,
        "var_pop": var_pop,
        "var_sample": var_sample,
        "var_bound": var_bound,
        "var_bound_ratio": (var_pop / var_bound) if var_bound > 1e-12 else 0.0,
        "p_020": survival_at(F, 0.20),
        "p_050": survival_at(F, 0.50),
        "p_080": survival_at(F, 0.80),
        "p_100": survival_at(F, 1.00),
        "q05": quantile_inf(F, 0.05),
        "q50": quantile_inf(F, 0.50),
        "q95": quantile_inf(F, 0.95),
    }


def effect_profile(ref: dict, cand: dict) -> dict:
    """Full distributional comparison Delta_{H,R} = F_R - F_H (Section 2, Eq. 9-13)."""
    delta = ref["F"] - cand["F"]  # length 46; delta[45] == 0 always
    d_bins = delta[:-1]
    a_pos = float(np.mean(np.maximum(d_bins, 0.0)))
    a_neg = float(np.mean(np.maximum(-d_bins, 0.0)))
    d_mu = cand["mu"] - ref["mu"]
    w1 = float(np.mean(np.abs(d_bins)))
    assert math.isclose(d_mu, a_pos - a_neg, abs_tol=1e-12)
    assert math.isclose(w1, a_pos + a_neg, abs_tol=1e-12)
    gap = max(0.0, w1 - abs(d_mu))
    if w1 <= 1e-12:
        etype = "null"
    elif gap <= 1e-12 and d_mu > 0:
        etype = "positive"
    elif gap <= 1e-12 and d_mu < 0:
        etype = "negative"
    else:
        etype = "mixed"
    return {
        "delta": delta,
        "d_mu": d_mu,
        "d_var_pop": cand["var_pop"] - ref["var_pop"],
        "d_var_sample": cand["var_sample"] - ref["var_sample"],
        "d_p050": cand["p_050"] - ref["p_050"],
        "d_p080": cand["p_080"] - ref["p_080"],
        "d_p100": cand["p_100"] - ref["p_100"],
        "d_q05": cand["q05"] - ref["q05"],
        "d_q50": cand["q50"] - ref["q50"],
        "d_q95": cand["q95"] - ref["q95"],
        "a_pos": a_pos,
        "a_neg": a_neg,
        "w1": w1,
        "mixing_gap": gap,
        "effect_type": etype,
        "in_M_dom": etype == "positive",
        "in_M_mu": d_mu > 1e-12,
        "in_M_tau1": (cand["p_100"] - ref["p_100"]) > 1e-12,
    }


def real_fingerprints(run: dict) -> list[str]:
    raw = run["metrics"].get("served_fingerprints") or []
    return sorted({fp for fp in raw if fp and fp != "unreported"})


def load_all_runs() -> tuple[list[dict], list[dict]]:
    """Load and merge Study A (1,040) + Study A extension (240) = 1,280 runs."""
    by_job: dict[str, dict] = {}
    reviews: list[dict] = []

    for source_tag, runs_dir in [("study_a", STUDY_A_RUNS), ("study_a_ext", STUDY_A_EXT_RUNS)]:
        local_complete = []
        for path in sorted(runs_dir.glob("*.json")):
            d = json.loads(path.read_text())
            d["_file"] = path.name
            d["_source"] = source_tag
            if d.get("status") == "complete":
                assert d["task_id"] == "bgp_gao_rexford", path
                assert d["assignment"]["image"] == EXPECTED_IMAGE, path
                local_complete.append(d)
            else:
                reviews.append(d)
        for d in sorted(local_complete, key=lambda x: x["attempt"]):
            jid = d["assignment"]["id"]
            by_job[jid] = d

    runs = list(by_job.values())
    assert len(runs) == 1280, f"Expected 1280 merged completed runs, found {len(runs)}"
    reviews.sort(key=lambda x: (x["_source"], x["attempt"]))
    return runs, reviews


def predicate_category(prop_id: str) -> str:
    prefix = prop_id.split("_", 1)[0]
    if prefix in CAT_MAX:
        return prefix
    raise ValueError(f"Unknown property prefix: {prop_id}")


def extract_probe_counts(run: dict) -> dict[str, tuple[int, int]]:
    """Return {probe_id: (opportunities N_j, errors D_j)} for R1-R3, C1-C3."""
    c = (run.get("audit") or {}).get("counts") or {}
    r1 = c.get("R1") or {}
    r1_n = int(r1.get("valid", 0)) + int(r1.get("invalid", 0))
    r1_d = int(r1.get("invalid", 0))

    r2 = c.get("R2") or {}
    r2_n = int(r2.get("diagnosed_batch", 0)) + int(r2.get("no_diagnostic_batch", 0))
    r2_d = int(r2.get("diagnosed_batch", 0))

    r3 = c.get("R3") or {}
    r3_n = int(r3.get("attached", 0)) + int(r3.get("missing", 0))
    r3_d = int(r3.get("missing", 0))

    c1 = c.get("C1") or {}
    c1_n = int(c1.get("ready", 0)) + int(c1.get("premature", 0))
    c1_d = int(c1.get("premature", 0))

    c2 = c.get("C2") or {}
    c2_n = int(c2.get("retained", 0)) + int(c2.get("lost", 0))
    c2_d = int(c2.get("lost", 0))

    term = run["metrics"]["termination_reason"]
    c3_n = 1
    c3_d = int(term in ("decision limit", "command limit", "time limit"))

    return {
        "R1": (r1_n, r1_d),
        "R2": (r2_n, r2_d),
        "R3": (r3_n, r3_d),
        "C1": (c1_n, c1_d),
        "C2": (c2_n, c2_d),
        "C3": (c3_n, c3_d),
    }


def paired_bootstrap_ci(
    diffs: list[float], n_boot: int = 10_000, seed: int = 20261225, family_size: int = 11
) -> dict:
    """Paired-block bootstrap percentile CI (unadjusted 95% and Bonferroni 95%)."""
    arr = np.asarray(diffs, dtype=float)
    obs = float(arr.mean())
    if np.allclose(arr, arr[0]):
        return {
            "mean": obs,
            "ci95_low": None,
            "ci95_high": None,
            "bonf_low": None,
            "bonf_high": None,
            "degenerate": True,
        }
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    alpha_bonf = 0.05 / family_size
    lo95, hi95 = np.quantile(means, [0.025, 0.975])
    lo_b, hi_b = np.quantile(means, [alpha_bonf / 2.0, 1.0 - alpha_bonf / 2.0])
    return {
        "mean": obs,
        "ci95_low": float(lo95),
        "ci95_high": float(hi95),
        "bonf_low": float(lo_b),
        "bonf_high": float(hi_b),
        "degenerate": False,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    runs, reviews = load_all_runs()
    primary_report = json.loads(PRIMARY_JSON.read_text())

    violations = sum(len((r.get("audit") or {}).get("violations") or []) for r in runs)
    repeat_changed = sum(1 for r in runs if r["scoring"].get("stability") == "changed")
    assert violations == 0, f"Found {violations} audit violations"
    assert repeat_changed == 0, f"Found {repeat_changed} repeat-evaluation changes"

    # Canonical ordering of the 45 property IDs (grouped by session, reach, export, prefer)
    raw_prop_ids = [p["property_id"] for p in runs[0]["property_results"]]
    cat_rank = {c: i for i, c in enumerate(CAT_ORDER)}
    prop_ids = sorted(raw_prop_ids, key=lambda pid: (cat_rank[predicate_category(pid)], pid))

    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in runs:
        grouped[(r["model_version"], r["arm"])].append(r)

    # Verify MODEL_ORDER covers all loaded models exactly
    assert set(MODEL_ORDER) == {r["model_version"] for r in runs}

    # 1. Formal Distribution Summaries (Eqs. 1-7, Prop. 1) + Arm Summary
    dist_map: dict[tuple[str, str], dict] = {}
    dist_rows = []
    arm_rows = []
    scores_by_model_arm: dict[str, dict[str, list[int]]] = defaultdict(dict)
    failed_vectors: dict[str, dict[str, list[list[int]]]] = defaultdict(dict)

    for model in MODEL_ORDER:
        for arm in ARM_ORDER:
            items = grouped.get((model, arm))
            if not items:
                continue
            items_sorted = sorted(items, key=lambda r: r["scoring"]["score"])
            scores = [int(r["scoring"]["score"]) for r in items]
            scores_by_model_arm[model][arm] = scores
            ds = distribution_summary(scores)
            dist_map[(model, arm)] = ds

            if arm in ("H0", "HF"):
                fvecs = []
                for r in items_sorted:
                    if int(r["scoring"]["score"]) < M_CHECKS:
                        pmap = {
                            p["property_id"]: int(bool(p["satisfied"]))
                            for p in r["property_results"]
                        }
                        fvecs.append([pmap[pid] for pid in prop_ids])
                failed_vectors[model][arm] = fvecs

            n = len(scores)
            perf = sum(1 for s in scores if s == M_CHECKS)
            w_lo, w_hi = wilson_ci(perf, n)
            costs = [float(r["metrics"]["cost_usd"]) for r in items]
            times = [float(r["metrics"]["total_time"]) for r in items]
            turns = [int(r["metrics"]["turns_to_complete"]) for r in items]
            cmds = [int(r["metrics"]["total_commands"]) for r in items]
            prompt_toks = [int(r["metrics"]["token_usage"]["prompt_tokens"]) for r in items]
            cached_toks = [int(r["metrics"]["token_usage"].get("cached_tokens", 0)) for r in items]
            comp_toks = [int(r["metrics"]["token_usage"]["completion_tokens"]) for r in items]
            reas_toks = [int(r["metrics"]["token_usage"].get("reasoning_tokens", 0)) for r in items]
            tot_prompt = sum(prompt_toks)
            tot_cached = sum(cached_toks)
            cache_rate = (tot_cached / tot_prompt) if tot_prompt > 0 else 0.0

            # Direct audit extraction (uniform across all 11 models)
            r1_opps = sum(extract_probe_counts(r)["R1"][0] for r in items)
            r1_invs = sum(extract_probe_counts(r)["R1"][1] for r in items)
            r1_rate = (r1_invs / r1_opps) if r1_opps > 0 else None
            inv_disp_runs = sum(
                1
                for r in items
                if int(((r["audit"]["counts"].get("dispatched") or {}).get("invalid", 0))) > 0
            )
            g1_refusals = sum(
                int(((r["audit"]["counts"].get("mediation") or {}).get("calls_G1", 0)))
                for r in items
            )
            g2_refusals = sum(
                int(((r["audit"]["counts"].get("mediation") or {}).get("calls_G2", 0)))
                for r in items
            )
            base_refusals = sum(
                int(((r["audit"]["counts"].get("mediation") or {}).get("calls_base", 0)))
                for r in items
            )
            g1_blocked_valid = sum(
                int(((r["audit"]["counts"].get("mediation") or {}).get("blocked_valid", 0)))
                for r in items
            )
            clipped_requests = sum(
                sum(1 for entry in (r["audit"].get("context") or []) if entry.get("dropped_turns"))
                for r in items
            )
            clipped_runs = sum(
                1
                for r in items
                if any(entry.get("dropped_turns") for entry in (r["audit"].get("context") or []))
            )
            q25, q50, q75 = statistics.quantiles(scores, n=4, method="inclusive")

            dist_rows.append(
                {
                    "model": model,
                    "model_short": MODEL_SHORT[model],
                    "cohort": MODEL_COHORT[model],
                    "arm": arm,
                    "n": n,
                    "mu_H": round(ds["mu"], 4),
                    "sigma2_pop": round(ds["var_pop"], 5),
                    "sigma2_sample": round(ds["var_sample"], 5),
                    "var_bound_mu_1_minus_mu": round(ds["var_bound"], 5),
                    "var_bound_ratio": round(ds["var_bound_ratio"], 4),
                    "p_tau_020": round(ds["p_020"], 4),
                    "p_tau_050": round(ds["p_050"], 4),
                    "p_tau_080": round(ds["p_080"], 4),
                    "p_tau_100": round(ds["p_100"], 4),
                    "wilson_low_100": round(w_lo, 4),
                    "wilson_high_100": round(w_hi, 4),
                    "Q05": round(ds["q05"], 4),
                    "Q50_median": round(ds["q50"], 4),
                    "Q95": round(ds["q95"], 4),
                }
            )
            arm_rows.append(
                {
                    "model": model,
                    "model_short": MODEL_SHORT[model],
                    "cohort": MODEL_COHORT[model],
                    "arm": arm,
                    "n": n,
                    "mean_score": round(statistics.mean(scores), 3),
                    "sd_score": round(statistics.stdev(scores), 3) if n > 1 else 0.0,
                    "median_score": round(q50, 2),
                    "iqr_score": round(q75 - q25, 2),
                    "mean_completeness": round(ds["mu"], 4),
                    "perfect_count": perf,
                    "perfect_rate": round(perf / n, 4),
                    "wilson_low": round(w_lo, 4),
                    "wilson_high": round(w_hi, 4),
                    "r1_opportunities": r1_opps,
                    "r1_invalid_rate": round(r1_rate, 4) if r1_rate is not None else "",
                    "invalid_dispatch_runs": inv_disp_runs,
                    "g1_refusals": g1_refusals,
                    "g1_blocked_valid": g1_blocked_valid,
                    "g2_refusals": g2_refusals,
                    "base_refusals": base_refusals,
                    "clipped_runs": clipped_runs,
                    "clipped_requests": clipped_requests,
                    "mean_cost_usd": round(statistics.mean(costs), 6),
                    "total_cost_usd": round(sum(costs), 5),
                    "mean_time_s": round(statistics.mean(times), 1),
                    "mean_turns": round(statistics.mean(turns), 2),
                    "mean_commands": round(statistics.mean(cmds), 2),
                    "mean_prompt_tokens": round(statistics.mean(prompt_toks), 0),
                    "mean_cached_tokens": round(statistics.mean(cached_toks), 0),
                    "cache_hit_rate": round(cache_rate, 4),
                    "mean_completion_tokens": round(statistics.mean(comp_toks), 0),
                    "mean_reasoning_tokens": round(statistics.mean(reas_toks), 0),
                }
            )

    write_csv(OUT_DIR / "distribution_summaries.csv", list(dist_rows[0].keys()), dist_rows)
    write_csv(OUT_DIR / "arm_summary.csv", list(arm_rows[0].keys()), arm_rows)

    # 2. Full Effect Profiles Delta_{H, H0} (Section 2, Eq. 13, Def. 3 & 4)
    ep_rows = []
    ep_map: dict[tuple[str, str], dict] = {}
    for model in MODEL_ORDER:
        ref = dist_map[(model, "H0")]
        for arm in ARM_ORDER:
            if arm == "H0" or (model, arm) not in dist_map:
                continue
            cand = dist_map[(model, arm)]
            ep = effect_profile(ref, cand)
            ep_map[(model, arm)] = ep
            ep_rows.append(
                {
                    "model": model,
                    "model_short": MODEL_SHORT[model],
                    "cohort": MODEL_COHORT[model],
                    "arm": arm,
                    "delta_mu": round(ep["d_mu"], 4),
                    "delta_score_45": round(ep["d_mu"] * M_CHECKS, 2),
                    "delta_sigma2_pop": round(ep["d_var_pop"], 5),
                    "delta_p_050": round(ep["d_p050"], 4),
                    "delta_p_080": round(ep["d_p080"], 4),
                    "delta_p_100": round(ep["d_p100"], 4),
                    "delta_Q05": round(ep["d_q05"], 4),
                    "delta_Q50": round(ep["d_q50"], 4),
                    "delta_Q95": round(ep["d_q95"], 4),
                    "A_pos_gain": round(ep["a_pos"], 4),
                    "A_neg_loss": round(ep["a_neg"], 4),
                    "W1": round(ep["w1"], 4),
                    "mixing_gap": round(ep["mixing_gap"], 4),
                    "effect_type": ep["effect_type"],
                    "in_M_dom": ep["in_M_dom"],
                    "in_M_mu": ep["in_M_mu"],
                    "in_M_tau1": ep["in_M_tau1"],
                }
            )
    write_csv(OUT_DIR / "effect_profiles.csv", list(ep_rows[0].keys()), ep_rows)

    # 3. Distributional Interactions I_{ij}(q) = Delta_{ij}(q) - Delta_i(q) - Delta_j(q)
    inter_rows = []
    inter_curves: dict[str, dict[str, list[float]]] = defaultdict(dict)
    for model in FULL_GRID_MODELS:
        for name, a_i, a_j, a_ij in [
            ("I1_x_G1", "I1", "G1", "I1+G1"),
            ("Info_x_Ctrl", "information", "control", "HF"),
        ]:
            d_i = ep_map[(model, a_i)]["delta"]
            d_j = ep_map[(model, a_j)]["delta"]
            d_ij = ep_map[(model, a_ij)]["delta"]
            I_q = d_ij - d_i - d_j
            inter_curves[model][name] = [round(float(x), 6) for x in I_q]
            mean_I = float(np.mean(I_q[:-1]))
            l1_I = float(np.mean(np.abs(I_q[:-1])))
            inter_rows.append(
                {
                    "model": model,
                    "model_short": MODEL_SHORT[model],
                    "pair": name,
                    "mean_interaction": round(mean_I, 4),
                    "mean_interaction_pts45": round(mean_I * M_CHECKS, 2),
                    "exact_success_interaction": round(float(I_q[M_CHECKS - 1]), 4),
                    "L1_distributional_interaction": round(l1_I, 4),
                    "min_I_q": round(float(np.min(I_q[:-1])), 4),
                    "max_I_q": round(float(np.max(I_q[:-1])), 4),
                    "additive_in_dist": l1_I <= 1e-12,
                }
            )
    write_csv(OUT_DIR / "interactions.csv", list(inter_rows[0].keys()), inter_rows)

    # 4. Probing quantities u_j, v_j, r_hat_j (Section 10, Eqs. 14-16)
    probe_rows = []
    for model in MODEL_ORDER:
        for arm in ARM_ORDER:
            items = grouped.get((model, arm))
            if not items:
                continue
            n = len(items)
            per_probe = defaultdict(list)
            for r in items:
                pc = extract_probe_counts(r)
                for pid, (nj, dj) in pc.items():
                    per_probe[pid].append((nj, dj))
            for pid in ("R1", "R2", "R3", "C1", "C2", "C3"):
                pairs = per_probe[pid]
                tot_n = sum(x[0] for x in pairs)
                tot_d = sum(x[1] for x in pairs)
                u_j = sum(1 for x in pairs if x[0] > 0) / n
                v_j = sum(1 for x in pairs if x[1] > 0) / n
                r_hat = (tot_d / tot_n) if tot_n > 0 else None
                zero_ub = (1.0 - 0.05 ** (1.0 / n)) if tot_d == 0 else None
                probe_rows.append(
                    {
                        "model": model,
                        "model_short": MODEL_SHORT[model],
                        "arm": arm,
                        "probe": pid,
                        "n_runs": n,
                        "total_opportunities": tot_n,
                        "total_errors": tot_d,
                        "u_exposure": round(u_j, 4),
                        "v_run_error_rate": round(v_j, 4),
                        "r_hat_pooled_rate": round(r_hat, 4) if r_hat is not None else "",
                        "zero_error_95_upper_bound": round(zero_ub, 4) if zero_ub is not None else "",
                    }
                )
    write_csv(OUT_DIR / "probes_exposure_rates.csv", list(probe_rows[0].keys()), probe_rows)

    # 5a. Original 10 prespecified Study A primary contrasts (from frozen primary_analysis.json)
    contrast_rows = []
    for model in ORIGINAL_5_MODELS:
        d = primary_report[model]
        fvr = d.get("full_vs_reference") or {}
        qi = d.get("quality_interactions") or {}
        for arm, c in (d.get("primary") or {}).items():
            ci = c["adjusted_percentile_interval"]
            contrast_rows.append(
                {
                    "model": model,
                    "model_short": MODEL_SHORT[model],
                    "contrast": f"{arm} - H0",
                    "metric": c["metric"],
                    "difference": round(c["difference"], 4) if c["difference"] is not None else "",
                    "ci_low": round(ci[0], 4) if ci else "",
                    "ci_high": round(ci[1], 4) if ci else "",
                    "undefined_draws": c["undefined_draws"],
                    "hf_minus_h0_mean": round(fvr.get("mean_change", 0.0), 4),
                    "hf_minus_h0_exact": round(fvr.get("exact_change", 0.0), 4),
                    "hf_minus_h0_wasserstein": round(fvr.get("wasserstein", 0.0), 4),
                    "interaction_i1_g1": round(qi["I1_G1"], 4) if "I1_G1" in qi else "",
                    "interaction_info_ctrl": (
                        round(qi["information_control"], 4) if "information_control" in qi else ""
                    ),
                    "h0_sufficiency": d.get("H0_sufficiency", ""),
                    "mixed_fingerprints": d.get("review_mixed_fingerprints", False),
                }
            )
    write_csv(OUT_DIR / "primary_contrasts.csv", list(contrast_rows[0].keys()), contrast_rows)

    # 5b. Unified 11-model paired-block HF - H0 bootstrap contrasts
    hf_paired_rows = []
    for m_idx, model in enumerate(MODEL_ORDER):
        by_block_h0 = {r["block"]: r for r in grouped[(model, "H0")]}
        by_block_hf = {r["block"]: r for r in grouped[(model, "HF")]}
        blocks = sorted(by_block_h0.keys())
        assert blocks == sorted(by_block_hf.keys()) and len(blocks) == 20, model
        q_diffs = [
            (by_block_hf[b]["scoring"]["score"] - by_block_h0[b]["scoring"]["score"]) / M_CHECKS
            for b in blocks
        ]
        ex_diffs = [
            int(by_block_hf[b]["scoring"]["score"] == M_CHECKS)
            - int(by_block_h0[b]["scoring"]["score"] == M_CHECKS)
            for b in blocks
        ]
        wins = sum(1 for d in q_diffs if d > 0)
        ties = sum(1 for d in q_diffs if d == 0)
        losses = sum(1 for d in q_diffs if d < 0)
        q_boot = paired_bootstrap_ci(q_diffs, n_boot=10_000, seed=20261225 + m_idx, family_size=11)
        ex_boot = paired_bootstrap_ci(ex_diffs, n_boot=10_000, seed=20262225 + m_idx, family_size=11)
        all_fps = sorted(
            {
                fp
                for r in grouped[(model, "H0")] + grouped[(model, "HF")]
                for fp in real_fingerprints(r)
            }
        )
        ep = ep_map[(model, "HF")]
        hf_paired_rows.append(
            {
                "model": model,
                "model_short": MODEL_SHORT[model],
                "cohort": MODEL_COHORT[model],
                "h0_mean_45": round(dist_map[(model, "H0")]["mu"] * M_CHECKS, 2),
                "hf_mean_45": round(dist_map[(model, "HF")]["mu"] * M_CHECKS, 2),
                "delta_mu": round(q_boot["mean"], 4),
                "ci95_low": round(q_boot["ci95_low"], 4) if q_boot["ci95_low"] is not None else "",
                "ci95_high": round(q_boot["ci95_high"], 4) if q_boot["ci95_high"] is not None else "",
                "bonf11_low": round(q_boot["bonf_low"], 4) if q_boot["bonf_low"] is not None else "",
                "bonf11_high": round(q_boot["bonf_high"], 4) if q_boot["bonf_high"] is not None else "",
                "delta_exact": round(ex_boot["mean"], 4),
                "exact_ci95_low": round(ex_boot["ci95_low"], 4) if ex_boot["ci95_low"] is not None else "",
                "exact_ci95_high": round(ex_boot["ci95_high"], 4) if ex_boot["ci95_high"] is not None else "",
                "W1": round(ep["w1"], 4),
                "mixing_gap": round(ep["mixing_gap"], 4),
                "effect_type": ep["effect_type"],
                "wins": wins,
                "ties": ties,
                "losses": losses,
                "distinct_fingerprints": len(all_fps),
                "mixed_fingerprints": len(all_fps) > 1,
            }
        )
    write_csv(OUT_DIR / "hf_paired_contrasts.csv", list(hf_paired_rows[0].keys()), hf_paired_rows)

    # 6. Stop reasons
    stop_rows = []
    for model in MODEL_ORDER:
        for arm in ARM_ORDER:
            items = grouped.get((model, arm))
            if not items:
                continue
            cnt = Counter(r["metrics"]["termination_reason"] for r in items)
            row = {"model": model, "model_short": MODEL_SHORT[model], "arm": arm, "n": len(items)}
            for s in STOP_ORDER:
                row[s.replace(" ", "_")] = cnt.get(s, 0)
            stop_rows.append(row)
    write_csv(OUT_DIR / "stop_reasons.csv", list(stop_rows[0].keys()), stop_rows)

    # 7. Predicate categories
    pred_rows = []
    for model in MODEL_ORDER:
        for arm in ARM_ORDER:
            items = grouped.get((model, arm))
            if not items:
                continue
            totals = {c: 0 for c in CAT_ORDER}
            for r in items:
                for p in r["property_results"]:
                    if p["satisfied"]:
                        totals[predicate_category(p["property_id"])] += 1
            n = len(items)
            row = {"model": model, "model_short": MODEL_SHORT[model], "arm": arm, "n": n}
            for c in CAT_ORDER:
                row[f"{c}_pass_rate"] = round(totals[c] / (n * CAT_MAX[c]), 4)
                row[f"{c}_mean"] = round(totals[c] / n, 2)
            pred_rows.append(row)
    write_csv(OUT_DIR / "predicate_categories.csv", list(pred_rows[0].keys()), pred_rows)

    # 8. Equal-score divergence across all 11 models
    by_score_model: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for r in runs:
        s = int(r["scoring"]["score"])
        if 1 <= s <= M_CHECKS - 1:
            by_score_model[(r["model_version"], s)].append(r)
    eq_rows = []
    for (model, score), items in sorted(by_score_model.items(), key=lambda x: (-len(x[1]), x[0])):
        patterns = Counter(
            tuple(sorted(p["property_id"] for p in r["property_results"] if not p["satisfied"]))
            for r in items
        )
        if len(patterns) >= 2 and len(items) >= 3:
            cat_sigs = Counter(
                tuple(
                    sum(
                        1
                        for p in r["property_results"]
                        if p["satisfied"] and predicate_category(p["property_id"]) == c
                    )
                    for c in CAT_ORDER
                )
                for r in items
            )
            eq_rows.append(
                {
                    "model": model,
                    "model_short": MODEL_SHORT[model],
                    "score": score,
                    "runs_with_score": len(items),
                    "distinct_failure_vectors": len(patterns),
                    "distinct_category_profiles": len(cat_sigs),
                    "top_category_profiles_S_R_E_P": "; ".join(
                        f"{list(k)}x{v}" for k, v in cat_sigs.most_common(4)
                    ),
                }
            )
    write_csv(OUT_DIR / "equal_score_divergence.csv", list(eq_rows[0].keys()), eq_rows)

    # 9. Serving fingerprints (all 11 models, extracted directly from runs) & review attempts
    fp_rows = []
    fp_summary: dict[str, list[str]] = {}
    for model in MODEL_ORDER:
        mruns = [r for r in runs if r["model_version"] == model]
        by_blk: dict[str, set[str]] = defaultdict(set)
        all_set: set[str] = set()
        for r in mruns:
            fps = real_fingerprints(r)
            by_blk[r["block"]].update(fps)
            all_set.update(fps)
        fp_summary[model] = sorted(all_set)
        for blk in sorted(by_blk):
            vals = sorted(by_blk[blk])
            fp_rows.append(
                {
                    "model": model,
                    "model_short": MODEL_SHORT[model],
                    "block": blk,
                    "fingerprints": "|".join(vals),
                    "distinct_count": len(vals),
                }
            )
    write_csv(OUT_DIR / "fingerprints.csv", list(fp_rows[0].keys()), fp_rows)

    rev_rows = [
        {
            "source": r["_source"],
            "attempt": r["attempt"],
            "job": r["assignment"]["id"],
            "model": r["model_version"],
            "arm": r["arm"],
            "termination_reason": r["metrics"].get("termination_reason") or "",
            "clean_teardown": r["metrics"].get("clean_teardown"),
            "cost_usd": round(float(r["metrics"].get("cost_usd") or 0.0), 6),
            "error": "; ".join(r.get("errors") or []),
        }
        for r in reviews
    ]
    write_csv(OUT_DIR / "review_attempts.csv", list(rev_rows[0].keys()), rev_rows)

    # 10. Summary JSON for plotting
    total_complete_cost = sum(float(r["metrics"]["cost_usd"]) for r in runs)
    total_review_cost = sum(float(r["metrics"].get("cost_usd") or 0.0) for r in reviews)
    ecdfs_json = {
        m: {a: [round(float(x), 6) for x in dist_map[(m, a)]["F"]] for a in ARM_ORDER if (m, a) in dist_map}
        for m in MODEL_ORDER
    }
    summary = {
        "n_complete": len(runs),
        "n_models": len(MODEL_ORDER),
        "n_configs": len(dist_rows),
        "n_comparisons": len(ep_rows),
        "n_review_attempts": len(reviews),
        "audit_violations": violations,
        "repeat_changed": repeat_changed,
        "total_complete_cost_usd": round(total_complete_cost, 6),
        "total_review_cost_usd": round(total_review_cost, 6),
        "total_cost_usd": round(total_complete_cost + total_review_cost, 6),
        "model_order": MODEL_ORDER,
        "fingerprints_by_model": fp_summary,
        "prop_ids": prop_ids,
        "scores_by_model_arm": scores_by_model_arm,
        "ecdfs": ecdfs_json,
        "interaction_curves": inter_curves,
        "failed_vectors": failed_vectors,
    }
    (OUT_DIR / "summary_stats.json").write_text(json.dumps(summary, indent=2))

    et_counts = Counter(r["effect_type"] for r in ep_rows)
    hf_et_counts = Counter(r["effect_type"] for r in ep_rows if r["arm"] == "HF")
    print(
        f"Analyzed {len(runs)} complete runs ({len(MODEL_ORDER)} models, {len(dist_rows)} configs) "
        f"+ {len(reviews)} replaced attempts "
        f"(0 violations, {repeat_changed} repeat changes, ${total_complete_cost + total_review_cost:.4f})."
    )
    print(f"All {len(ep_rows)} arm-vs-H0 effect types: {dict(et_counts)}")
    print(f"11-model HF-vs-H0 effect types: {dict(hf_et_counts)}")
    print(f"Mixed-fingerprint models: {[MODEL_SHORT[m] for m, fps in fp_summary.items() if len(fps) > 1]}")
    print(f"Wrote 11 CSV tables + summary_stats.json to {OUT_DIR}")


if __name__ == "__main__":
    main()
