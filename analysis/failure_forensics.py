#!/usr/bin/env python3
"""Forensic failure attribution across all 11 unified Study A models (1,280 completed runs).

Separates model-intrinsic failures (repetition loops, Turn-1 overthinking,
semantic BGP bugs) from harness/prerequisite failures (base-filter refusals,
G1/G2 refusal recovery, workflow refusals) and writes reproducible CSV tables
into `analysis/tables/`.

Usage:
    python3 analysis/failure_forensics.py
"""
from __future__ import annotations

import csv
import json
import re
from collections import Counter
from pathlib import Path

from analyze_study_a import MODEL_ORDER, MODEL_SHORT, load_all_runs

OUT_DIR = Path(__file__).resolve().parent / "tables"

# Exact base command whitelist regex from benchmark/scripts/smoke_bgp.py
PREFIX = re.compile(
    r"(?:show (?:ip|bgp|running-config|route-map|interface|version)|conf(?:igure)?|end|exit|"
    r"exit-address-family|do show (?:ip|bgp|running-config|route-map|interface|version)|"
    r"(?:no )?(?:router bgp|bgp|neighbor|network|address-family|route-map|match|set|"
    r"ip (?:prefix-list|community-list|as-path|access-list)|access-list|redistribute|"
    r"aggregate-address|description|clear bgp))(?: |$)",
    re.I,
)


def is_repetition_loop(txt: str) -> bool:
    if not txt or len(txt) < 2000:
        return False
    tail = txt[-1200:]
    for step in range(0, 600, 40):
        chunk = tail[step : step + 40]
        if len(chunk) == 40 and tail.count(chunk) >= 4:
            return True
    return False


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in rows:
            w.writerow(row)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    runs, _ = load_all_runs()
    assert len(runs) == 1280, f"Expected 1280 runs, got {len(runs)}"

    summary_rows = []
    rejection_rows = []

    for m in MODEL_ORDER:
        mruns = [r for r in runs if r["model_version"] == m]
        fails = [r for r in mruns if r["scoring"]["score"] < 45]
        len_runs = [r for r in fails if r["metrics"]["termination_reason"] == "length"]
        rep_loops = 0
        turn1_lengths = 0
        for r in len_runs:
            if r["metrics"]["turns_to_complete"] == 1 and r["metrics"]["total_commands"] == 0:
                turn1_lengths += 1
            rt = r["reasoning_trace"][-1] if r["reasoning_trace"] else {}
            txt = (rt.get("reasoning") or "") + (rt.get("content") or "")
            if is_repetition_loop(txt):
                rep_loops += 1

        resp_tot = Counter()
        med_tot = Counter()
        bad_lines = Counter()
        for r in mruns:
            resp_tot.update(r["audit"]["counts"].get("responses") or {})
            med_tot.update(r["audit"]["counts"].get("mediation") or {})
            for rt in r.get("reasoning_trace") or []:
                for tc in rt.get("tool_calls") or []:
                    fn = tc.get("function") or {}
                    if fn.get("name") == "exec_command":
                        try:
                            args = json.loads(fn.get("arguments") or "{}")
                            for line in args.get("lines") or []:
                                if (
                                    not isinstance(line, str)
                                    or not re.fullmatch(r"[ A-Za-z0-9./:_*^$+(),-]{1,320}", line)
                                    or not PREFIX.match(line.strip())
                                ):
                                    bad_lines[str(line).strip()[:65]] += 1
                        except Exception:
                            pass

        stop_c = Counter(r["metrics"]["termination_reason"] for r in fails)
        summary_rows.append(
            {
                "model": m,
                "model_short": MODEL_SHORT[m],
                "total_runs": len(mruns),
                "failed_runs": len(fails),
                "fail_submitted": stop_c["submitted"],
                "fail_command_limit": stop_c["command limit"],
                "fail_decision_limit": stop_c["decision limit"],
                "fail_length": len(len_runs),
                "fail_length_rep_loop": rep_loops,
                "fail_length_turn1_zero_cmd": turn1_lengths,
                "fail_time_limit": stop_c["time limit"],
                "fail_no_tool": stop_c["no tool"],
                "refusals_base": med_tot.get("calls_base", 0),
                "refusals_G1": med_tot.get("calls_G1", 0),
                "refusals_G2": med_tot.get("calls_G2", 0),
                "refusals_workflow": med_tot.get("calls_workflow", 0),
                "G1_valid_retry": resp_tot.get("G1_valid_retry_preserving_pairs", 0),
                "G1_ambiguous_batch": resp_tot.get("G1_ambiguous_batch", 0),
                "G2_action_before_stop": resp_tot.get("G2_action_before_stop", 0),
                "G2_no_action": resp_tot.get("G2_no_action", 0),
                "I2_repeated": resp_tot.get("I2_repeated", 0),
                "I2_other_lines": resp_tot.get("I2_other_lines", 0),
                "I2_no_retry": resp_tot.get("I2_no_retry", 0),
            }
        )
        for rank, (line_txt, cnt) in enumerate(bad_lines.most_common(8), start=1):
            rejection_rows.append(
                {
                    "model": m,
                    "model_short": MODEL_SHORT[m],
                    "rank": rank,
                    "rejected_line": line_txt,
                    "count": cnt,
                }
            )

    write_csv(OUT_DIR / "failure_forensics.csv", list(summary_rows[0].keys()), summary_rows)
    write_csv(OUT_DIR / "base_filter_rejections.csv", list(rejection_rows[0].keys()), rejection_rows)
    print(f"Wrote 11-model failure_forensics.csv and base_filter_rejections.csv to {OUT_DIR}")


if __name__ == "__main__":
    main()
