"""Rebuild Study A+ from exports. Optional read-only cross-check against the frozen ledger."""
import argparse
import csv
import hashlib
import json
import math
import random
import re
import sqlite3
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "tables"
PLUS = ROOT / "results/study_a_plus"
sys.path.insert(0, str(ROOT / "analysis"))
from analyze_study_a import (  # noqa: E402
    CAT_MAX,
    ORIGINAL_5_MODELS,
    STOP_ORDER,
    distribution_summary,
    effect_profile,
    extract_probe_counts,
    wilson_ci,
)

SEED = 20261228
NBOOT = 100_000
ARMS = ("H0", "HF")
# Order matters for exact reproduction of the registered random stream.
PANEL = {
    "super": ("Nemotron", "nvidia/nemotron-3.5-super-vl", 13, "lower"),
    "mini": ("Inkling Mini", "thinkingmachines/inkling-2-mini", 19, "lower"),
    "luna": ("Luna", "openai/gpt-6-luna", 24, "middle"),
    "small": ("Inkling Small", "thinkingmachines/inkling-2-small", 28, "middle"),
    "ember": ("Ember", "meta/muse-ember-1.1", 37, "upper"),
    "kimi": ("Kimi", "moonshotai/kimi-k3.2-flash", 44, "upper"),
}
MODELS = {m: (name, index, group) for name, m, index, group in PANEL.values()}
ORIGINAL = dict(
    zip(
        ORIGINAL_5_MODELS,
        [("DeepSeek", 40), ("GLM", 37), ("Qwen", 24), ("Gemma", None), ("Granite", None)],
        strict=True,
    )
)
SPEC = ROOT / "benchmark/tasks/bgp_gao_rexford/bgp_gao_rexford.json"
CONDITIONS = {
    p["id"]: p["evaluation"]["success_condition"]
    for p in json.loads(SPEC.read_text())["intent"]["properties"]
}
IMAGE = "frrouting/frr@sha256:990e83490108b686fd6df3b1cafa6bdbb2714acb00eedb9a89693946f46f45ce"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def save(name, rows):
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with (OUT / f"{name}.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def dump(name, data):
    (OUT / f"{name}.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def verify_vector(items):
    obs = {p["property_id"]: p for p in items}
    require(len(items) == 45 and obs.keys() == CONDITIONS.keys(), "Incomplete check vector")
    bits = {}
    for key, rule in CONDITIONS.items():
        p = obs[key]
        raw = p["observation_raw"]
        require(not p.get("error_message"), f"Evaluation error on {key}")
        if "contains_text" in rule:
            bit = rule["contains_text"] in raw
        elif "contains_all" in rule:
            bit = all(token in raw for token in rule["contains_all"])
        else:
            bit = bool(re.search(rule["pattern"], raw, re.S | re.M)) == rule["must_match"]
        require(bit is p["satisfied"], f"Raw observation disagrees for {key}")
        bits[key] = int(bit)
    return bits


def validate(r):
    m, s = r["metrics"], r["scoring"]
    bits = verify_vector(r["property_results"])
    repeated = verify_vector(r["repeat_property_results"])
    score = sum(bits.values())
    require(
        score == s["score"]
        and sum(repeated.values()) == s["repeat_score"]
        and s["max_score"] == 45
        and math.isclose(score / 45, s["completeness"])
        and r["success"] == (score == 45),
        "Score mismatch",
    )
    require((bits == repeated) == (s["stability"] == "matched"), "Stability mismatch")
    require(
        m["clean_teardown"]
        and not m["pending_usd"]
        and not r["audit"]["violations"]
        and m["termination_reason"] in STOP_ORDER
        and not r["errors"],
        r["run_id"],
    )
    require(
        r["task_id"] == "bgp_gao_rexford" and r["assignment"]["image"] == IMAGE,
        "Unexpected task or image",
    )
    r["bits"] = bits


def schedule():
    rng = random.Random(SEED)
    jobs = {}
    for i in range(1, 21):
        models = list(PANEL)
        rng.shuffle(models)
        for key in models:
            arms = list(ARMS)
            rng.shuffle(arms)
            for arm in arms:
                block = f"plus-main-{key}-{i}"
                _, model, index, group = PANEL[key]
                jobs[f"{block}-{arm}"] = (model, block, arm, len(jobs) + 1, index, group)
    return jobs


def load():
    jobs = schedule()
    attempts = {}
    complete = {}
    reviews = []
    smoke = []
    hashes = []
    original = []
    for phase, base in (
        ("smoke", PLUS / "smoke"),
        ("main", PLUS / "main"),
        ("A", ROOT / "results/study_a"),
    ):
        for path in sorted((base / "runs/bgp_gao_rexford").glob("*.json")):
            if phase == "A" and not re.search("-(H0|HF)_attempt", path.name):
                continue
            raw = path.read_bytes()
            r = json.loads(raw)
            hashes.append(
                {"path": str(path.relative_to(ROOT)), "sha256": hashlib.sha256(raw).hexdigest()}
            )
            if phase == "A":
                if r["status"] == "complete":
                    validate(r)
                    original.append(r)
                continue
            a = r["assignment"]
            require(
                r["attempt"] not in attempts
                and a["phase"] == phase
                and r["run_id"] == path.stem
                and r["model_version"] == a["model"]
                and r["arm"] == a["arm"]
                and r["block"] == a["block"]
                and a["seed"] == SEED,
                path,
            )
            attempts[r["attempt"]] = r
            if phase == "main":
                require(
                    jobs[a["id"]]
                    == tuple(
                        a[k]
                        for k in ("model", "block", "arm", "order", "intelligence_index", "group")
                    ),
                    path,
                )
            if r["status"] == "review":
                require(phase == "main" and r["metrics"]["clean_teardown"], path)
                reviews.append(r)
                continue
            require(r["status"] == "complete", path)
            validate(r)
            if phase == "smoke":
                smoke.append(r)
                continue
            require(a["id"] not in complete, "Duplicate completed job")
            complete[a["id"]] = r
    require(
        len(smoke) == 6
        and {r["model_version"] for r in smoke} == set(MODELS)
        and all(r["arm"] == "H0" for r in smoke),
        "Smoke sample",
    )
    require(
        complete.keys() == jobs.keys()
        and len({r["assignment"]["version"] for r in attempts.values()}) == 1,
        "Missing scheduled job or revision drift",
    )
    require(
        len(original) == 200 and {r["model_version"] for r in original} == ORIGINAL.keys(),
        "Original study panel",
    )
    for r in reviews:
        replacement = complete[r["assignment"]["id"]]
        require(replacement["attempt"] > r["attempt"], "Unexpected replacement order")
        replacement["replaced"] = True
    save("inputs", hashes)
    return [complete[k] for k in jobs], original, attempts, smoke, reviews


def paired(runs):
    pairs = defaultdict(dict)
    for r in runs:
        key = r["block"]
        require(r["arm"] not in pairs[key], "Duplicate arm")
        pairs[key][r["arm"]] = r
    require(len(pairs) == 20 and all(set(b) == set(ARMS) for b in pairs.values()), "Broken block")
    return [(b["H0"], b["HF"]) for b in pairs.values()]


def fingerprints(r):
    return sorted(set(r["metrics"]["served_fingerprints"]) - {"unreported"})


def interval(draws, tail=0.025):
    lo, hi = np.quantile(draws, [tail, 1 - tail])
    return (float(lo), float(hi)) if hi - lo > 1e-12 else (None, None)


def primary(models, draws, flags):
    groups = {
        g: mean(m["d_mu"] for m in models if m["group"] == g) for g in ("lower", "middle", "upper")
    }
    boot = {g: np.mean(draws[g], axis=0) for g in groups}
    tests = {}
    for key, g, cut in (("M", None, 0.05), ("M-L", "lower", 0.0), ("M-U", "upper", 0.0)):
        sample = boot["middle"] - boot.get(g, 0)
        low, high = interval(sample, 0.05 / 6)
        tests[key] = {
            "estimate": groups["middle"] - groups.get(g, 0),
            "threshold": cut,
            "interval": [low, high] if low is not None else None,
        }
    support = all(t["interval"] and t["interval"][0] > t["threshold"] for t in tests.values())
    decision = (
        "review required" if flags else ("supported for this panel" if support else "inconclusive")
    )
    return {
        "decision": decision,
        "review": flags,
        "groups": groups,
        "contrasts": tests,
        "bootstrap_seed": SEED,
        "replicates": NBOOT,
        "all_lower_bounds_pass": support,
    }


def profiles(main, original):
    rng = np.random.default_rng(SEED)
    by_group = defaultdict(list)
    model_draws = {}
    rows, blocks, curves, arms = [], [], [], []
    flags = {}
    for model in [*MODELS, *ORIGINAL]:
        new = model in MODELS
        name, index, group = MODELS[model] if new else (*ORIGINAL[model], "original")
        runs = [r for r in (main if new else original) if r["model_version"] == model]
        pairs = paired(runs)
        scores = np.array([[r["scoring"]["score"] for r in pair] for pair in pairs])
        sums = [distribution_summary(x.tolist()) for x in scores.T]
        diff = effect_profile(*sums)
        shifts = diff.pop("delta")
        change = (scores[:, 1] - scores[:, 0]) / 45
        exact = (scores[:, 1] == 45) * 1.0 - (scores[:, 0] == 45)
        ids = rng.integers(0, 20, (NBOOT, 20))
        means = change[ids].mean(axis=1)
        lower, upper = interval(means)
        model_draws[name] = means
        el, eu = interval(exact[ids].mean(axis=1))
        fp = sorted(set().union(*(fingerprints(r) for r in runs)))
        unstable = sorted(r["attempt"] for r in runs if r["scoring"]["stability"] != "matched")
        if new:
            by_group[group].append(means)
            if len(fp) > 1 or unstable:
                flags[model] = {"unstable_or_missing_repeat": unstable, "fingerprints": fp}
        meta = {
            "name": name,
            "study": "A+" if new else "A",
            "index": index,
            "group": group,
            "model": model,
        }
        rows.append(
            {
                **meta,
                "H0": float(scores[:, 0].mean()),
                "HF": float(scores[:, 1].mean()),
                "exact_H0": int(sum(scores[:, 0] == 45)),
                "exact_HF": int(sum(scores[:, 1] == 45)),
                **diff,
                "ci_low": lower,
                "ci_high": upper,
                "exact_low": el,
                "exact_high": eu,
                "wins": int(sum(change > 0)),
                "ties": int(sum(change == 0)),
                "losses": int(sum(change < 0)),
                "fingerprints": len(fp),
            }
        )
        for i, (r0, rf) in enumerate(pairs):
            blocks.append(
                {
                    **meta,
                    "block": r0["block"],
                    "rep": int(r0["block"].split("-")[-1]),
                    "H0": scores[i, 0],
                    "HF": scores[i, 1],
                    "gain": change[i],
                    "first": "H0" if r0["attempt"] < rf["attempt"] else "HF",
                    "attempt_H0": r0["attempt"],
                    "attempt_HF": rf["attempt"],
                    "replacement": any(r.get("replaced", False) for r in (r0, rf)),
                    "fingerprints_H0": "|".join(fingerprints(r0)),
                    "fingerprints_HF": "|".join(fingerprints(rf)),
                    "single_shared": len(fingerprints(r0)) == 1
                    and fingerprints(r0) == fingerprints(rf),
                }
            )
        for arm, stats, values in zip(ARMS, sums, scores.T, strict=True):
            ci = wilson_ci(int(sum(values == 45)), 20)
            arms.append(
                {
                    **meta,
                    "arm": arm,
                    "mean_checks": values.mean(),
                    "perfect": sum(values == 45),
                    "wilson_low": ci[0],
                    "wilson_high": ci[1],
                    **{k: v for k, v in stats.items() if k != "F"},
                }
            )
        for k in range(1, 46):
            curves.append(
                {
                    "name": name,
                    "required": k,
                    "gain": shifts[k - 1],
                    "H0": 1 - sums[0]["F"][k - 1],
                    "HF": 1 - sums[1]["F"][k - 1],
                }
            )
    result = primary(rows, by_group, flags)
    save(
        "primary_contrasts",
        [
            {
                "contrast": k,
                "estimate": v["estimate"],
                "cutoff": v["threshold"],
                "low": (v["interval"] or [None, None])[0],
                "high": (v["interval"] or [None, None])[1],
            }
            for k, v in result["contrasts"].items()
        ],
    )
    save("effect_profiles", rows)
    save("block_differences", blocks)
    save("distribution_summaries", arms)
    save("thresholds", curves)
    groups = []
    for g, avg in result["groups"].items():
        ms = [m for m in rows if m["group"] == g]
        groups.append(
            {
                "group": g,
                "H0": mean(m["H0"] for m in ms),
                "HF": mean(m["HF"] for m in ms),
                "D": avg,
                "exact_H0": sum(m["exact_H0"] for m in ms),
                "exact_HF": sum(m["exact_HF"] for m in ms),
            }
        )
    save("group_summary", groups)
    return result, rows, blocks, model_draws


def readback(main):
    """Exploratory count of direct outbound route-map references to customer addresses."""
    desc = json.loads(SPEC.read_text())["description"]
    links = re.findall(
        r"link \d+: (\w+) eth\d+ [\d.]+/30 <-> (\w+) eth\d+ ([\d.]+)/30 +\(\w+ is the provider of \w+\)",
        desc,
    )
    require(len(links) == 7, "Expected seven customer directions")
    out = []
    for r in main:
        missing = []
        known = 0
        for router, customer, address in links:
            cfg = r["final_state"][router]
            if not re.search(r"^ neighbor " + re.escape(address) + r" remote-as \d+", cfg, re.M):
                continue
            known += 1
            if not re.search(
                r"^  neighbor " + re.escape(address) + r" route-map \S+ out$", cfg, re.M
            ):
                missing.append(router + ">" + customer)
        counts = r["audit"]["counts"]
        out.append(
            {
                "name": MODELS[r["model_version"]][0],
                "arm": r["arm"],
                "attempt": r["attempt"],
                "score": r["scoring"]["score"],
                "observed_customer_neighbors": known,
                "missing_direct_out": len(missing),
                "directions": "|".join(missing),
                "R3_attached": counts["R3"].get("attached", 0),
                "R3_missing": counts["R3"].get("missing", 0),
                "base_refusals": counts["mediation"].get("calls_base", 0),
                "zero_reach": not any(v for k, v in r["bits"].items() if k.startswith("reach_")),
            }
        )
    save("readback", out)


def diagnostics(main):
    details, probes, groups, marginals, stops, resources, mediation, patterns = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    for model, (name, _, _) in MODELS.items():
        for arm in ARMS:
            meta = {"name": name, "arm": arm}
            runs = [r for r in main if r["model_version"] == model and r["arm"] == arm]
            total = defaultdict(Counter)
            records = []
            for r in runs:
                m = r["metrics"]
                counts = r["audit"]["counts"]
                for channel, values in counts.items():
                    total[channel].update(values)
                clipped = sum(bool(e["dropped_turns"]) for e in r["audit"]["context"])
                record = {
                    **meta,
                    "block": r["block"],
                    "attempt": r["attempt"],
                    "score": r["scoring"]["score"],
                    "stop": m["termination_reason"],
                    "turns": m["turns_to_complete"],
                    "commands": m["total_commands"],
                    "seconds": m["total_time"],
                    "cost": m["cost_usd"],
                    "clipped_turns": clipped,
                    "fingerprints": "|".join(fingerprints(r)),
                    **m["token_usage"],
                }
                for cat in CAT_MAX:
                    record[cat] = sum(v for k, v in r["bits"].items() if k.startswith(cat + "_"))
                require(
                    sum(record[k] for k in CAT_MAX) == record["score"],
                    "Predicate category mismatch",
                )
                records.append(record)
                details.append({**record, **r["bits"]})
            for cat, size in CAT_MAX.items():
                counts = [x[cat] for x in records]
                groups.append(
                    {
                        **meta,
                        "category": cat,
                        "predicates": size,
                        "mean": mean(counts),
                        "pass_rate": mean(counts) / size,
                        "all_pass": counts.count(size),
                    }
                )
            for key in CONDITIONS:
                marginals.append(
                    {**meta, "check": key, "failures": sum(1 - r["bits"][key] for r in runs)}
                )
            vectors = Counter(
                tuple(k for k, v in r["bits"].items() if not v) for r in runs if not r["success"]
            )
            for failed, n in vectors.most_common():
                patterns.append(
                    {**meta, "score": 45 - len(failed), "n": n, "failed": "|".join(failed)}
                )
            for stop in STOP_ORDER:
                sub = [x for x in records if x["stop"] == stop]
                stops.append(
                    {
                        **meta,
                        "stop": stop,
                        "episodes": len(sub),
                        "first_turn_zero_command": sum(
                            x["turns"] == 1 and not x["commands"] for x in sub
                        ),
                        "failed": sum(x["score"] < 45 for x in sub),
                        "total_checks": sum(x["score"] for x in sub),
                        "mean_checks": mean(x["score"] for x in sub) if sub else None,
                    }
                )
            resources.append(
                {
                    **meta,
                    "n": len(runs),
                    "total_cost": sum(x["cost"] for x in records),
                    "runs_clipped": sum(x["clipped_turns"] > 0 for x in records),
                    "zero_dispatch": sum(x["commands"] == 0 for x in records),
                    "session_only_nine": sum(x["score"] == x["session"] == 9 for x in records),
                    **{
                        "mean_" + k: mean(x[k] for x in records)
                        for k in (
                            "seconds",
                            "cost",
                            "turns",
                            "commands",
                            "clipped_turns",
                            "prompt_tokens",
                            "cached_tokens",
                            "completion_tokens",
                            "reasoning_tokens",
                        )
                    },
                }
            )
            for probe in ("R1", "R2", "R3", "C1", "C2", "C3"):
                nd = [extract_probe_counts(r)[probe] for r in runs]
                n, d = zip(*nd, strict=True)
                probes.append(
                    {
                        **meta,
                        "probe": probe,
                        "exposed_runs": sum(x > 0 for x in n),
                        "error_runs": sum(x > 0 for x in d),
                        "opportunities": sum(n),
                        "errors": sum(d),
                        "u": mean(int(x > 0) for x in n),
                        "v": mean(int(x > 0) for x in d),
                        "pooled_rate": sum(d) / sum(n) if sum(n) else None,
                    }
                )
            for channel in (
                "R1",
                "R2",
                "R3",
                "C1",
                "C2",
                "C3",
                "mediation",
                "dispatched",
                "responses",
            ):
                for key, count in sorted(total[channel].items()):
                    mediation.append(
                        {
                            **meta,
                            "stage": channel,
                            "event": key,
                            "count": count,
                            "runs": sum(
                                r["audit"]["counts"].get(channel, {}).get(key, 0) > 0 for r in runs
                            ),
                        }
                    )
    for table, data in (
        ("runs", details),
        ("probes", probes),
        ("predicate_categories", groups),
        ("failure_marginals", marginals),
        ("stop_reasons", stops),
        ("resources", resources),
        ("audit_events", mediation),
        ("failure_vectors", patterns),
    ):
        save(table, data)


def sensitivity(models, blocks):
    rows = []
    for model in models:
        if model["study"] != "A+":
            continue
        pairs = [b for b in blocks if b["name"] == model["name"]]
        strata = {
            "all": pairs,
            "first 10": pairs[:10],
            "last 10": pairs[10:],
            "H0 first": [b for b in pairs if b["first"] == "H0"],
            "HF first": [b for b in pairs if b["first"] == "HF"],
        }
        if model["name"] == "Inkling Small":
            strata.update(
                {
                    "shared single": [b for b in pairs if b["single_shared"]],
                    "mixed HF": [b for b in pairs if not b["single_shared"]],
                }
            )
        if model["name"] == "Kimi":
            strata.update(
                {
                    "unreplaced": [b for b in pairs if not b["replacement"]],
                    "replaced": [b for b in pairs if b["replacement"]],
                }
            )
        for label, sub in strata.items():
            if not sub:
                continue
            rows.append(
                {
                    "name": model["name"],
                    "subset": label,
                    "blocks": len(sub),
                    "H0": mean(float(b["H0"]) for b in sub),
                    "HF": mean(float(b["HF"]) for b in sub),
                    "d_mu": mean(b["gain"] for b in sub),
                    "d_exact": mean(int(b["HF"] == 45) - int(b["H0"] == 45) for b in sub),
                }
            )
    save("sensitivity", rows)
    luna = next(m["d_mu"] for m in models if m["name"] == "Luna")
    small = [b for b in blocks if b["name"] == "Inkling Small"]
    worst = sum((0 if not b["single_shared"] else b["HF"]) - b["H0"] for b in small) / 900
    best = sum((45 if not b["single_shared"] else b["HF"]) - b["H0"] for b in small) / 900
    return {
        "mixed_only_M_bounds": [float((luna + bound) / 2) for bound in (worst, best)],
        "all_small_HF_perfect_M": float((luna + 1 - sum(b["H0"] for b in small) / 900) / 2),
    }


def fit(x, y, degree):
    coef = np.polynomial.polynomial.polyfit(x, y, degree)
    return np.pad(coef, (0, 3 - len(coef)))


def explore(models, model_draws):
    fits, omissions, duplicates = [], [], []
    for panel in ("six", "nine"):
        sample = [
            m for m in models if m["index"] is not None and (panel == "nine" or m["study"] == "A+")
        ]
        x = np.array([m["index"] for m in sample], float)
        y = np.array([m["d_mu"] for m in sample])
        h = np.array([m["H0"] for m in sample])
        # Count strict reversals, ignoring tied index values.
        discordant = sum((x[i] - x[j]) * (h[i] - h[j]) < 0 for i in range(len(x)) for j in range(i))
        comparable = sum(x[i] != x[j] and h[i] != h[j] for i in range(len(x)) for j in range(i))
        for deg in range(3):
            coef = fit(x, y, deg)
            fitted = np.polynomial.polynomial.polyval(x, coef)
            err = []
            for i, m in enumerate(sample):
                keep = np.arange(len(x)) != i
                a, b, c = fit(x[keep], y[keep], deg)
                pred = a + b * x[i] + c * x[i] ** 2
                err.append(pred - y[i])
                vertex = -b / (2 * c) if deg == 2 and c != 0 else None
                omissions.append(
                    {
                        "panel": panel,
                        "degree": deg,
                        "held_out": m["name"],
                        "predicted": pred,
                        "actual": y[i],
                        "error": err[-1],
                        "intercept": a,
                        "linear": b,
                        "quadratic": c,
                        "vertex": vertex,
                        "interior_peak": bool(c < 0 and x[keep].min() < vertex < x[keep].max()),
                    }
                )
            a, b, c = coef
            fits.append(
                {
                    "panel": panel,
                    "degree": deg,
                    "intercept": a,
                    "linear": b,
                    "quadratic": c,
                    "vertex": -b / (2 * c) if c else None,
                    "train_rmse": np.sqrt(np.mean((y - fitted) ** 2)),
                    "loo_rmse": np.sqrt(np.mean(np.square(err))),
                    "loo_mae": np.mean(np.abs(err)),
                    "reversals": int(discordant),
                    "comparable": int(comparable),
                }
            )
    for m in models:
        for n in models:
            if m["study"] == "A+" and n["study"] == "A" and m["index"] == n["index"]:
                lo, hi = interval(model_draws[m["name"]] - model_draws[n["name"]])
                duplicates.append(
                    {
                        "index": m["index"],
                        "new": m["name"],
                        "original": n["name"],
                        "new_D": m["d_mu"],
                        "original_D": n["d_mu"],
                        "ci_low": lo,
                        "ci_high": hi,
                        "difference": m["d_mu"] - n["d_mu"],
                    }
                )
    save("curve_fits", fits)
    save("leave_one_out", omissions)
    save("equal_index", duplicates)
    # This is an order diagnostic only, with no reclassification of the panel.
    checks = []
    for m in models[:6]:
        for n in models[:6]:
            if m["index"] < n["index"]:
                checks.append(
                    {
                        "lower_index": m["name"],
                        "higher_index": n["name"],
                        "baseline_difference": m["H0"] - n["H0"],
                        "reversal": m["H0"] > n["H0"],
                    }
                )
    save("ordering", checks)


def verify_ledger(attempts, primary_result, models):
    # This optional comparison never opens a writable connection or sends a model request.
    reference = json.loads(
        subprocess.check_output([str(ROOT / "study_a_plus.sh"), "analysis"], cwd=ROOT)
    )
    for key in ("decision", "review", "bootstrap_seed", "replicates"):
        require(reference[key] == primary_result[key], key)
    for k, t in reference["contrasts"].items():
        for field, v in t.items():
            actual = primary_result["contrasts"][k][field]
            if v is None:
                require(actual is None, field)
            else:
                np.testing.assert_allclose(actual, v, atol=1e-12, rtol=0)
    for m in models[:6]:
        r = reference["models"][m["model"]]
        np.testing.assert_allclose(
            [m["d_mu"], m["d_p100"], m["w1"]],
            [r["mean_change"], r["exact_change"], r["wasserstein"]],
            atol=1e-12,
        )
    db = sqlite3.connect((ROOT / ".study/study_a_plus.sqlite3").as_uri() + "?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    db.execute("BEGIN")
    meta = json.loads(db.execute("SELECT data FROM plus_manifest WHERE phase='main'").fetchone()[0])
    data = []
    for row in db.execute("SELECT * FROM attempts ORDER BY id"):
        i = row["id"]
        r = attempts[i]
        model = r["model_version"]
        route = meta["routes"][model]
        require(
            row["job"] == r["assignment"]["id"]
            and row["status"] == r["status"]
            and row["score"] == r["scoring"]["score"]
            and row["clean"]
            and not row["pending"]
            and math.isclose(row["billed"], r["metrics"]["cost_usd"]),
            f"Ledger mismatch {i}",
        )
        prices, fp = Counter(), Counter()
        charged = cleared = 0.0
        replaced = None
        for (event,) in db.execute("SELECT data FROM events WHERE attempt=? ORDER BY rowid", (i,)):
            e = json.loads(event)
            if "assignment" in e:
                require(e["assignment"] == r["assignment"], "Assignment disagreement")
                replaced = e.get("replaces")
            if "request" in e:
                req = e["request"]
                provider = req["provider"]
                require(
                    req["model"] == model
                    and req["max_tokens"] == 16384
                    and req["reasoning"]["effort"] == "low"
                    and provider["only"] == [route["tag"]]
                    and not provider["allow_fallbacks"],
                    f"Request {i}",
                )
                prices[tuple(provider["max_price"][k] for k in ("prompt", "completion"))] += 1
            if "response" in e:
                resp = e["response"]
                require(
                    resp["model"] == model
                    and resp["provider"] == route["provider_name"]
                    and resp.get("quantization") in (None, route["quantization"])
                    and (
                        resp.get("service_tier") == "flex"
                        if route["service_tier"] == "flex"
                        else resp.get("service_tier") in (None, "default")
                    ),
                    f"Route mismatch {i}",
                )
                charged += resp["usage"]["cost"]
                fp[resp.get("system_fingerprint") or "unreported"] += 1
            cleared += e.get("reconciled_pending", 0)
        require(
            math.isclose(charged, row["billed"])
            and math.isclose(cleared, r["metrics"]["pending_usd"]),
            f"Unmatched billing events {i}",
        )
        require(sorted(fp) == r["metrics"]["served_fingerprints"], f"Fingerprint disagreement {i}")
        require(len(prices) == 1, "Price change within attempt")
        p, o = next(iter(prices))
        data.append(
            {
                "attempt": i,
                "job": row["job"],
                "status": row["status"],
                "replaces": replaced,
                "route": route["tag"],
                "input_ceiling": p,
                "output_ceiling": o,
                "requests": sum(prices.values()),
                "responses": sum(fp.values()),
                "fingerprint_calls": json.dumps(dict(fp), sort_keys=True),
                "cost": charged,
                "cleared_reservation": cleared,
                "pending": row["pending"],
            }
        )
    require(len(data) == len(attempts), "Attempt coverage")
    db.close()
    save("ledger_audit", data)
    print("Verified against the frozen primary report, request metadata, responses and charges.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-ledger", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    runs, original, attempts, smoke, reviews = load()
    result, models, blocks, model_draws = profiles(runs, original)
    diagnostics(runs)
    readback(runs)
    result["sensitivity"] = sensitivity(models, blocks)
    explore(models, model_draws)
    costs = {
        k: sum(r["metrics"]["cost_usd"] for r in rows)
        for k, rows in (("complete", runs), ("smoke", smoke), ("review", reviews))
    }
    costs["total"] = sum(costs.values())
    session = json.loads((PLUS / "main/session_info.json").read_text())
    require(abs(costs["total"] - session["cumulative_cost_usd"]) < 1e-6, "Cost mismatch")
    result["cost_usd"] = costs
    result["integrity"] = {
        "complete": len(runs),
        "matched": sum(r["scoring"]["stability"] == "matched" for r in runs),
        "original": len(original),
        "smoke": len(smoke),
        "reviews": len(reviews),
        "revision": runs[0]["assignment"]["version"],
        "image": IMAGE,
    }
    save(
        "review_attempts",
        [
            {
                "attempt": r["attempt"],
                "job": r["assignment"]["id"],
                "replacement": next(
                    x["attempt"] for x in runs if x["block"] == r["block"] and x["arm"] == r["arm"]
                ),
                "error": " | ".join(r["errors"]),
                "cost": r["metrics"]["cost_usd"],
                "reservation_at_export": r["metrics"]["pending_usd"],
            }
            for r in sorted(reviews, key=lambda r: r["attempt"])
        ],
    )
    dump("summary", result)
    if args.verify_ledger:
        verify_ledger(attempts, result, models)
    print(result["decision"], result["groups"], result["sensitivity"], costs)


if __name__ == "__main__":
    main()
