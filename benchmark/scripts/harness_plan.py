"""Generate reviewable assignments only. No jobs, credentials or network access."""
import hashlib
import json
import random
from pathlib import Path

from interventions import ARMS
from study import PANEL, fingerprint
from validate_harness import IMAGE


def version():
    digest = hashlib.sha256(fingerprint().encode())
    for filename in (
        "interventions.py",
        "harness_loop.py",
        "harness_audit.py",
        "harness_plan.py",
        "validate_harness.py",
    ):
        digest.update(Path(__file__).with_name(filename).read_bytes())
    return digest.hexdigest()


def assignments(seed, pilot=True, repeats=None):
    if not pilot and (not isinstance(repeats, int) or isinstance(repeats, bool) or repeats < 1):
        raise ValueError("Specify positive main-study repeats")
    rng = random.Random(seed)
    phase = "pilot" if pilot else "main"
    revision = version()
    rows = []
    for repeat in range(1, (5 if pilot else repeats) + 1):
        models = list(PANEL)
        rng.shuffle(models)
        for key in models:
            full = key in ("qwen", "deepseek", "google")
            if pilot and not full and repeat > 2:
                continue
            arms = list(ARMS) if full and not pilot else ["H0", "HF"]
            rng.shuffle(arms)
            block = f"{phase}-{key}-{repeat}"
            for arm in arms:
                rows.append(
                    {
                        "id": f"{block}-{arm}",
                        "block": block,
                        "order": len(rows) + 1,
                        "instance": "bgp_gao_rexford",
                        "phase": phase,
                        "seed": seed,
                        "model": PANEL[key],
                        "arm": arm,
                        "image": IMAGE,
                        "version": revision,
                    }
                )
    return rows


def remaining_blocks(rows, records):
    """Resume only completed assignments from an identical manifest prefix."""
    if len(records) > len(rows):
        raise ValueError("Unexpected assignment")
    for row, record in zip(rows, records, strict=False):
        if record["assignment"] != row or record["status"] != "complete" or not record["clean"]:
            raise ValueError("Review changed, interrupted or incomplete assignment")
    return rows[len(records) :]


if __name__ == "__main__":
    for row in assignments(20261224):
        print(json.dumps(row))
