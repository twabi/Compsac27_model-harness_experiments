"""Reproduce the published results offline. This entry point never launches a lab or a model."""

import argparse
import hashlib
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def verify():
    listing = (ROOT / "inputs.sha256").read_text().splitlines()
    expected = set()
    for line in listing:
        digest, relative = line.split("  ", 1)
        path = ROOT / relative
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Modified release input: {relative}")
        expected.add(path)
    extra = set((ROOT / "results").rglob("*.json")) - expected
    if extra:
        raise ValueError(f"Unexpected results. Use a clean release copy: {extra.pop()}")
    print(f"Verified {len(listing)} release inputs.", flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--all",
        action="store_true",
        help="Also regenerate supplemental analyses and plots",
    )
    cli.add_argument(
        "--tables-only", action="store_true", help="Skip matplotlib and TikZ"
    )
    cli.add_argument(
        "--diagrams",
        action="store_true",
        help="Also compile the four standalone TikZ diagrams",
    )
    cli.add_argument(
        "--verify-only", action="store_true", help="Only validate input checksums"
    )
    args = cli.parse_args()
    if args.diagrams and args.tables_only:
        cli.error("Choose --diagrams or --tables-only")
    if not __debug__:
        cli.error("Run without -O so the original analysis assertions remain enabled")
    verify()
    if args.verify_only:
        return
    tasks = [
        "scripts/replay_primary.py",
        "analysis/analyze_study_a.py",
        "analysis_paper1/analyze_paper1.py",
        "scripts/audit.py",
        "scripts/check_table.py",
    ]
    if args.all:
        tasks += [
            "analysis/failure_forensics.py",
            "analysis/angles/analyze_angles.py",
            "analysis_a_plus/analyze.py",
            "analysis_a_plus/test_analysis.py",
        ]
    if not args.tables_only:
        tasks.append("analysis_paper1/figures/plot_paper1.py")
        if args.all:
            tasks += [
                "analysis/figures/plot_study_a.py",
                "analysis/angles/figures/plot_angles.py",
                "analysis_a_plus/figures/plot.py",
            ]
    with tempfile.TemporaryDirectory() as cache:
        env = dict(
            os.environ,
            MPLBACKEND="Agg",
            MPLCONFIGDIR=cache,
            PYTHONHASHSEED="0",
            SOURCE_DATE_EPOCH="1798588800",
            TZ="UTC",
        )
        for script in tasks:
            print(f"Running {script}", flush=True)
            subprocess.run(
                [sys.executable, "-B", script], cwd=ROOT, env=env, check=True
            )
        if args.diagrams:
            subprocess.run(
                ["bash", "paper/diagrams/build.sh"], cwd=ROOT, env=env, check=True
            )
    print("Reproduction complete. See paper/tables and analysis_paper1.")


if __name__ == "__main__":
    main()
