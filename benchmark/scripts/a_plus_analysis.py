"""Read-only primary test for Study A+. Excludes smoke and all original Study A data."""
import json
import sqlite3
from collections import defaultdict
from statistics import mean

import numpy as np
import study_a_plus as plus
from a_analysis import distribution
from study import latest


def analyze(db, draws=100_000):
    manifest = db.execute("SELECT data FROM plus_manifest WHERE phase='main'").fetchone()
    rows = plus.schedule("main")
    if not manifest or json.loads(manifest[0])["rows"] != rows:
        raise SystemExit("No matching frozen Study A+ main manifest.")
    blocks = defaultdict(lambda: defaultdict(dict))
    missing = []
    for r in rows:
        if not plus.done(db, r):
            missing.append(r["id"])
            continue
        last = latest(db, r["id"])
        blocks[r["model"]][r["block"]][r["arm"]] = (last["score"], last["id"])
    if missing:
        return {"decision": "incomplete", "missing": missing}

    rng = np.random.default_rng(plus.SEED)
    models = {}
    flags = {}
    group_draws = defaultdict(list)
    group_effects = defaultdict(list)
    for model, (group, index, *_) in plus.BY_MODEL.items():
        pairs = list(blocks[model].values())
        h0, hf = ([b[arm][0] for b in pairs] for arm in ("H0", "HF"))
        ids = [v[1] for b in pairs for v in b.values()]
        fingerprints = set()
        unstable = []
        for attempt in ids:
            evidence = db.execute(
                "SELECT json_extract(data,'$.response.system_fingerprint'),"
                "json_extract(data,'$.stability') FROM events WHERE attempt=? AND "
                "(json_type(data,'$.response')='object' OR json_type(data,'$.stability')='text')",
                (attempt,),
            )
            stable = False
            for fingerprint, stability in evidence:
                if fingerprint:
                    fingerprints.add(fingerprint)
                if stability == "matched":
                    stable = True
            if not stable:
                unstable.append(attempt)
        if unstable or len(fingerprints) > 1:
            flags[model] = {
                "unstable_or_missing_repeat": unstable,
                "fingerprints": sorted(fingerprints),
            }
        effect = distribution(h0, hf)
        models[model] = {
            "group": group,
            "index": index,
            "mean_checks": [mean(h0), mean(hf)],
            "perfect_runs": [h0.count(45), hf.count(45)],
            **effect,
        }
        delta = (np.asarray(hf) - np.asarray(h0)) / 45.0
        group_draws[group].append(rng.choice(delta, (draws, 20)).mean(axis=1))
        group_effects[group].append(effect["mean_change"])

    estimates = {g: mean(values) for g, values in group_effects.items()}
    samples = {g: np.mean(values, axis=0) for g, values in group_draws.items()}
    tests = {}
    tail = 0.05 / 6
    for name, reference, cutoff in (
        ("M", None, 0.05),
        ("M-L", "lower", 0.0),
        ("M-U", "upper", 0.0),
    ):
        estimate = estimates["middle"] - estimates.get(reference, 0)
        sample = samples["middle"] - samples.get(reference, 0)
        low, high = map(float, np.quantile(sample, [tail, 1 - tail]))
        tests[name] = {
            "estimate": estimate,
            "threshold": cutoff,
            "interval": [low, high] if high - low > 1e-12 else None,
        }
    decision = "inconclusive"
    if flags:
        decision = "review required"
    elif all(t["interval"] and t["interval"][0] > t["threshold"] for t in tests.values()):
        decision = "supported for this panel"
    return {
        "decision": decision,
        "review": flags,
        "groups": estimates,
        "contrasts": tests,
        "models": models,
        "bootstrap_seed": plus.SEED,
        "replicates": draws,
    }


if __name__ == "__main__":
    if not plus.LEDGER.exists():
        raise SystemExit("No Study A+ ledger yet.")
    with sqlite3.connect(plus.LEDGER.as_uri() + "?mode=ro", uri=True) as db:
        db.row_factory = sqlite3.Row
        db.execute("BEGIN")
        print(json.dumps(analyze(db), indent=2))
