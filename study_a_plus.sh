#!/usr/bin/env bash
set -euo pipefail
umask 077
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
if (( $# > 1 )); then
    echo "Expected one Study A+ command." >&2
    exit 2
fi
case "${1:-status}" in
    -h|--help|help)
        echo 'Usage: ./study_a_plus.sh [status|plan|check|smoke|run|overnight|analysis]'
        echo 'Paid: smoke (6 H0 episodes), run (240 episodes), overnight (detached run).'
        echo 'Cumulative limit USD 15 including smoke and retries.'
        exit 0 ;;
    overnight)
        mkdir -p .study
        log="$PWD/.study/study_a_plus.log"
        nohup "$PWD/study_a_plus.sh" run </dev/null >>"$log" 2>&1 &
        pid=$!
        echo "Started Study A+ launcher PID $pid. Check $log and ./study_a_plus.sh status."
        exit 0 ;;
    status)
        if [[ -f .study/study_a_plus.sqlite3 ]]; then
            python3 -B - <<'PROGRESS'
import sqlite3
import time
with sqlite3.connect("file:.study/study_a_plus.sqlite3?mode=ro", uri=True) as db:
    row = db.execute("SELECT id,job,started FROM attempts WHERE status='started' ORDER BY id DESC LIMIT 1").fetchone()
    if row:
        attempt, job, started = row
        calls, last = db.execute(
            "SELECT count(json_extract(data,'$.response')),max(at) FROM events WHERE attempt=?",
            (attempt,),
        ).fetchone()
        now = time.time()
        print(f"{job} | {calls} model replies | {now-started:.0f}s elapsed | last event {now-(last or started):.0f}s ago")
PROGRESS
        fi ;;
    plan|check|smoke|run|analysis) ;;
    *) echo 'Unknown command. See ./study_a_plus.sh --help' >&2; exit 2 ;;
esac
cd benchmark
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
if [[ "${1:-}" == analysis ]]; then
    exec poetry run python -u scripts/a_plus_analysis.py
fi
if [[ "${1:-}" == run ]]; then
    exec poetry run python -u scripts/study_a_plus_runner.py
fi
exec poetry run python -u scripts/study_a_plus.py "${1:-status}"
