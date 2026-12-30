"""Check study manifests using the benchmark environment, without requesting inference."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "benchmark/scripts"), str(ROOT / "benchmark/src")]
import study_a
import study_a_plus


def check(source, plan):
    expected = {a["id"]: a for a in plan}
    for path in sorted((ROOT / "results" / source).glob("**/runs/*/*.json")):
        run = json.loads(path.read_bytes())
        if run["status"] == "complete":
            a = run["assignment"]
            if expected.pop(a["id"]) != a:
                raise ValueError(f"Assignment drift: {path}")
    if expected:
        raise ValueError(f"{len(expected)} unobserved assignments")
    print(source, len(plan), "assignments match, including version hashes.")


if __name__ == "__main__":
    check("study_a", study_a.schedule(20))
    check(
        "study_a_plus", study_a_plus.schedule("smoke") + study_a_plus.schedule("main")
    )
