"""Index every exported attempt and independently check Paper 1 against raw observations."""

import csv
import json
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis_a_plus"))
from analyze import validate, CONDITIONS
from analyze_study_a import MODEL_SHORT, FULL_GRID_MODELS, extract_probe_counts

OUT = ROOT / "paper/tables"
PAIR = {"H0", "HF"}
ABLATIONS = {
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
}
ALIASES = {
    "G1": "E1",
    "G2": "E2",
    "I1+G1": "I1+E1",
    "information": "Info",
    "control": "Ctrl",
}
SOURCES = ["study_a", "study_a_plus/main", "study_a_plus/smoke"]


def write(name, rows):
    with (OUT / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def enumerate_runs():
    index, selected = [], []
    completed, replaced = set(), set()
    for source in SOURCES:
        for path in sorted(
            (ROOT / "results" / source / "runs/bgp_gao_rexford").glob("*.json")
        ):
            r = json.loads(path.read_bytes())
            a, m, arm, model = (
                r["assignment"],
                r["metrics"],
                r["arm"],
                r["model_version"],
            )
            job = a["id"]
            check(
                a["model"] == model
                and a["arm"] == arm
                and a["block"] == r["block"]
                and path.stem == r["run_id"],
                path,
            )
            row = dict(
                source=source,
                model=MODEL_SHORT[model],
                arm=arm,
                paper_arm=ALIASES.get(arm, arm),
                block=r["block"],
                job=job,
                attempt=r["attempt"],
                status=r["status"],
                path=path.relative_to(ROOT).as_posix(),
            )
            if r["status"] == "review":
                replaced.add(job)
                row["cohort"] = "review"
            else:
                check(r["status"] == "complete" and job not in completed, path)
                completed.add(job)
                validate(
                    r
                )  # Evaluate both raw observation vectors using the task's 45 predicates.
                check(r["scoring"]["stability"] == "matched", path)
                if source.endswith("smoke"):
                    row["cohort"] = "smoke"
                elif arm in PAIR:
                    row["cohort"] = "paired"
                elif model in FULL_GRID_MODELS and arm in ABLATIONS:
                    row["cohort"] = "ablation"
                else:
                    check(arm in {"router", "order", "all", "inert"}, path)
                    row["cohort"] = "supplement"
                if row["cohort"] in {"paired", "ablation"}:
                    scores = Counter(
                        pid.split("_")[0] for pid, bit in r["bits"].items() if bit
                    )
                    detail = dict(
                        row,
                        score=r["scoring"]["score"],
                        cost_usd=m["cost_usd"],
                        stop=m["termination_reason"],
                        turns=m["turns_to_complete"],
                        invalid_dispatch=int(
                            r["audit"]["counts"]["dispatched"].get("invalid", 0) > 0
                        ),
                    )
                    for key in ("session", "reach", "export", "prefer"):
                        detail[key] = scores[key]
                    for key, (n, errors) in extract_probe_counts(r).items():
                        detail[key + "_n"], detail[key + "_errors"] = n, errors
                    detail["failed_ids"] = " ".join(
                        sorted(pid for pid, bit in r["bits"].items() if not bit)
                    )
                    selected.append(detail)
            index.append(row)
    check(replaced <= completed, "Unresolved review")
    counts = Counter(r["cohort"] for r in index)
    check(
        counts == dict(paired=440, ablation=600, supplement=240, smoke=6, review=22),
        counts,
    )
    write("attempts.csv", index)
    write("episodes.csv", selected)
    return selected


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["model"], r["paper_arm"]].append(r)
    check(len(groups) == 52, "Expected 52 paper cells")
    for (model, arm), cell in groups.items():
        blocks = {r["block"] for r in cell}
        check(
            len(blocks) == len(cell) == 20
            and blocks == {r["block"] for r in groups[model, "H0"]},
            (model, arm),
        )
    baseline, full = [[r for r in rows if r["arm"] == a] for a in ("H0", "HF")]
    pairs = {r["block"]: r["score"] for r in baseline}
    wins = sum(r["score"] > pairs[r["block"]] for r in full)
    ties = sum(r["score"] == pairs[r["block"]] for r in full)
    summary = {
        "selected": len(rows),
        "wins": wins,
        "ties": ties,
        "losses": len(full) - wins - ties,
    }
    for name, runs in (("H0", baseline), ("HF", full)):
        summary[name] = {
            "n": len(runs),
            "exact": sum(r["score"] == 45 for r in runs),
            "quality_pct": sum(r["score"] for r in runs) * 100 / (45 * len(runs)),
            "cost_usd": sum(r["cost_usd"] for r in runs),
            "invalid_dispatch_runs": sum(r["invalid_dispatch"] for r in runs),
        }
    summary["cost_increase_pct"] = (
        summary["HF"]["cost_usd"] / summary["H0"]["cost_usd"] - 1
    ) * 100
    summary["predicate_counts"] = dict(Counter(k.split("_")[0] for k in CONDITIONS))
    model_names = sorted({r["model"] for r in full})
    comparisons, patterns = [], []
    for m in model_names:
        for a in ("H0", "HF"):
            cell = groups[m, a]
            scores = sorted(r["score"] for r in cell)
            patterns.append(
                dict(
                    model=m,
                    arm=a,
                    scores=" ".join(map(str, scores)),
                    total=sum(scores),
                    exact=scores.count(45),
                    minimum=min(scores),
                    zero=scores.count(0),
                    length_at_zero=sum(
                        r["score"] == 0 and r["stop"] == "length" for r in cell
                    ),
                    first_turn_length=sum(
                        r["turns"] == 1 and r["stop"] == "length" for r in cell
                    ),
                    command_cap_incomplete=sum(
                        r["stop"] == "command limit" and r["score"] < 45 for r in cell
                    ),
                    only_sessions=sum(r["session"] == r["score"] == 9 for r in cell),
                    all_sessions=sum(r["session"] == 9 for r in cell),
                    invalid_dispatch=sum(r["invalid_dispatch"] for r in cell),
                    diagnosed_batches=sum(r["R2_errors"] for r in cell),
                )
            )
    write("model_counts.csv", patterns)
    cells = {(r["model"], r["arm"]): r for r in patterns}
    for m, n in combinations(model_names, 2):

        def diff(a, field):
            return cells[m, a][field] - cells[n, a][field]

        comparisons.append(
            dict(
                first=m,
                second=n,
                H0_sum_diff=diff("H0", "total"),
                HF_sum_diff=diff("HF", "total"),
                H0_exact_diff=diff("H0", "exact"),
                HF_exact_diff=diff("HF", "exact"),
                mean_flip=int(diff("H0", "total") * diff("HF", "total") < 0),
                exact_flip=int(diff("H0", "exact") * diff("HF", "exact") < 0),
                metric_flip=int(diff("HF", "total") * diff("HF", "exact") < 0),
            )
        )
    write("comparisons.csv", comparisons)
    for k in ("mean_flip", "exact_flip", "metric_flip"):
        summary[k] = sum(r[k] for r in comparisons)
    with (ROOT / "analysis/tables/hf_paired_contrasts.csv").open() as f:
        intervals = [r for r in csv.DictReader(f) if r["bonf11_low"]]
    summary["intervals"] = len(intervals)
    summary["cover_zero"] = sum(
        float(r["bonf11_low"]) <= 0 <= float(r["bonf11_high"]) for r in intervals
    )
    # Six Luna runs failed exactly the same checks. Check identity, not just totals.
    luna = [r for r in full if r["model"] == "GPT-6-Luna" and r["score"] == 22]
    check(
        len(luna) == 6
        and len({r["failed_ids"] for r in luna}) == 1
        and all(r["reach"] == 2 for r in luna),
        "Luna failure pattern",
    )
    check(
        [
            summary[k]
            for k in (
                "wins",
                "ties",
                "losses",
                "mean_flip",
                "exact_flip",
                "metric_flip",
                "intervals",
                "cover_zero",
            )
        ]
        == [65, 79, 76, 4, 4, 5, 10, 10],
        summary,
    )
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    summarize(enumerate_runs())
    print("Validated 1,308 attempts, 1,040 paper episodes, all raw checks and repeats.")
