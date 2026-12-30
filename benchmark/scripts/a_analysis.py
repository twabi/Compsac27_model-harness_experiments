"""Read-only primary analyses on Study A blocks, never pilot assignments."""
import json
import math
import random
import sqlite3
from collections import defaultdict
from statistics import NormalDist, mean, quantiles


def distribution(reference, candidate):
    """Integer scores include threshold ties at 45. CDF shifts are reference minus candidate."""

    def cdf(values, k):
        return sum(x <= k for x in values) / len(values)

    delta = [cdf(reference, k) - cdf(candidate, k) for k in range(45)]
    difference = (mean(candidate) - mean(reference)) / 45
    exact = candidate.count(45) / len(candidate) - reference.count(45) / len(reference)
    if not math.isclose(sum(delta) / 45, difference, abs_tol=1e-12) or not math.isclose(
        delta[-1], exact, abs_tol=1e-12
    ):
        raise ValueError("Score distribution identity failed")
    return {
        "mean_change": difference,
        "exact_change": exact,
        "wasserstein": mean(map(abs, delta)),
        "cdf_shift": delta,
    }


def wilson(success, n):
    if not n:
        return None
    z = NormalDist().inv_cdf(0.975)
    p = success / n
    center = p + z * z / (2 * n)
    radius = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [
        max(0, (center - radius) / (1 + z * z / n)),
        min(1, (center + radius) / (1 + z * z / n)),
    ]


def effect(blocks, arm, metric):
    def evaluate(name):
        values = [b[name] for b in blocks]
        if metric == "proposal":
            opportunities = sum(v["opportunities"] for v in values)
            return sum(v["invalid"] for v in values) / opportunities if opportunities else None
        return mean(v[metric] for v in values)

    a, b = evaluate(arm), evaluate("H0")
    return None if a is None or b is None else a - b


def primary(blocks, contrasts, policy):
    """Use identical resamples across contrasts within a model. Withhold degenerate intervals."""
    rng = random.Random(policy["bootstrap_seed"])
    draws = defaultdict(list)
    for _ in range(policy["replicates"]):
        sample = rng.choices(blocks, k=len(blocks))
        for arm, metric in contrasts:
            draws[arm].append(effect(sample, arm, metric))
    results = {}
    for arm, metric in contrasts:
        values = [v for v in draws[arm] if v is not None]
        undefined = len(draws[arm]) - len(values)
        interval = None
        if not undefined and values and not math.isclose(min(values), max(values), abs_tol=1e-12):
            # 95% family coverage target, ten two-sided primary contrasts.
            cuts = quantiles(values, n=400, method="inclusive")
            interval = [cuts[0], cuts[-1]]
        results[arm] = {
            "metric": metric,
            "difference": effect(blocks, arm, metric),
            "undefined_draws": undefined,
            "adjusted_percentile_interval": interval,
        }
    return results


def analyze(db):
    db.row_factory = sqlite3.Row
    manifest = json.loads(db.execute("SELECT data FROM manifest").fetchone()[0])
    policy = manifest["policy"]
    grouped = defaultdict(lambda: defaultdict(dict))
    for row in manifest["rows"]:
        if row["phase"] != "main":
            raise ValueError("Main assignments only")
        block = grouped[row["model"]][row["block"]]
        block[row["arm"]] = None
        attempt = db.execute(
            "SELECT * FROM attempts WHERE job=? ORDER BY id DESC LIMIT 1", (row["id"],)
        ).fetchone()
        if not attempt or attempt["status"] != "complete":
            continue
        if not attempt["clean"] or attempt["pending"] or attempt["version"] != row["version"]:
            raise ValueError("Unresolved attempt or version change")
        event = db.execute(
            "SELECT data FROM events WHERE attempt=? AND json_type(data,'$.audit')='object'",
            (attempt["id"],),
        ).fetchone()
        audit = json.loads(event[0])["audit"]
        if audit["violations"]:
            raise ValueError("Contract violation")
        counts = audit["counts"]
        r1 = counts["R1"]
        block[row["arm"]] = {
            "stability": next(iter(counts.get("stability", {})), "unavailable"),
            "versions": json.loads(event[0]).get("served_fingerprints", []),
            "quality": attempt["score"] / 45,
            "score": attempt["score"],
            "invalid": r1.get("invalid", 0),
            "opportunities": r1.get("valid", 0) + r1.get("invalid", 0),
            "dispatch": int(counts["dispatched"].get("invalid", 0) > 0),
            "eligible": counts["mediation"].get("eligible_parsable", 0),
            "eligible_invalid": counts["mediation"].get("invalid_eligible", 0),
            "guarded_invalid": counts["mediation"].get("invalid_G1", 0),
            "base_invalid": counts["mediation"].get("invalid_base", 0),
            "clipped": sum(bool(c["dropped_turns"]) for c in audit["context"]),
        }
    report = {}
    for model, by_id in grouped.items():
        blocks = list(by_id.values())
        cells = {}
        for arm in blocks[0]:
            observed = [b[arm] for b in blocks if b[arm] is not None]
            total = sum(v["quality"] for v in observed)
            n = len(observed)
            missing = len(blocks) - n
            opportunities = sum(v["opportunities"] for v in observed)
            successes = sum(v["score"] == 45 for v in observed)
            cells[arm] = {
                "observed": n,
                "repeat_changed": sum(v["stability"] == "changed" for v in observed),
                "repeat_unavailable": sum(v["stability"] == "unavailable" for v in observed),
                "clipped_requests": sum(v["clipped"] for v in observed),
                "eligible_declarations": sum(v["eligible"] for v in observed),
                "eligible_invalid": sum(v["eligible_invalid"] for v in observed),
                "invalid_blocked_by_guard": sum(v["guarded_invalid"] for v in observed),
                "invalid_blocked_by_base": sum(v["base_invalid"] for v in observed),
                "unavailable": missing,
                "mean_bounds": [total / len(blocks), (total + missing) / len(blocks)],
                "perfect": successes,
                "wilson": wilson(successes, n),
                "exposed_runs": sum(v["opportunities"] > 0 for v in observed),
                "invalid_runs": sum(v["invalid"] > 0 for v in observed),
                "invalid_dispatch_runs": sum(v["dispatch"] for v in observed),
                "exposure": sum(v["opportunities"] > 0 for v in observed) / n if n else None,
                "run_error_rate": sum(v["invalid"] > 0 for v in observed) / n if n else None,
                "opportunities": opportunities,
                "invalid_rate": sum(v["invalid"] for v in observed) / opportunities
                if opportunities
                else None,
            }
        fingerprints = {
            block: sorted({f for v in contents.values() if v for f in v["versions"]})
            for block, contents in by_id.items()
        }
        result = {
            "arms": cells,
            "fingerprints": fingerprints,
            "review_mixed_fingerprints": len(
                {f for versions in fingerprints.values() for f in versions}
            )
            > 1,
        }
        report[model] = result
        if result["review_mixed_fingerprints"]:
            result[
                "interpretation"
            ] = "Pooled estimates are descriptive pending serving-version review"
        if any(c["unavailable"] for c in cells.values()):
            continue
        contrasts = (
            [("I1", "proposal"), ("G1", "dispatch"), ("I1+G1", "quality")]
            if len(cells) == 16
            else ([("HF", "quality")] if model.startswith("z-ai/") else [])
        )
        if contrasts:
            result["primary"] = primary(
                blocks,
                contrasts,
                {**policy, "bootstrap_seed": str(policy["bootstrap_seed"]) + model},
            )
        result["H0_sufficiency"] = (
            "supported" if cells["H0"]["wilson"][0] >= policy["p_star"] else "unresolved"
        )
        result["full_vs_reference"] = distribution(
            [b["H0"]["score"] for b in blocks], [b["HF"]["score"] for b in blocks]
        )
        if len(cells) == 16:

            def interaction(left, right, both, metric, blocks=blocks):
                changes = [effect(blocks, k, metric) for k in (left, right, both)]
                return changes[2] - changes[1] - changes[0]

            result["quality_interactions"] = {
                "I1_G1": interaction("I1", "G1", "I1+G1", "quality"),
                "information_control": interaction("information", "control", "HF", "quality"),
            }
        if result["review_mixed_fingerprints"]:
            result["H0_sufficiency"] = "pending review"
        if model.startswith("z-ai/"):
            interval = result["primary"]["HF"]["adjusted_percentile_interval"]
            d = policy["margin"]
            result["material_effect"] = "inconclusive"
            if interval and not result["review_mixed_fingerprints"]:
                low, high = interval
                if low > d:
                    result["material_effect"] = "benefit"
                elif high < -d:
                    result["material_effect"] = "harm"
                elif low >= -d and high <= d:
                    result["material_effect"] = "equivalent"
    return report


def read_report(path):
    if not path.exists():
        raise SystemExit("No Study A ledger")
    db = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)
    db.execute("BEGIN")
    try:
        return analyze(db)
    finally:
        db.close()
