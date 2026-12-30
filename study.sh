#!/usr/bin/env bash
set -euo pipefail
umask 077
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/benchmark"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
case "${1:-status}" in
    -h|--help)
        cat <<'HELP'
Use ./study.sh COMMAND from the experiment folder.

  status                    Show calibration, pilot and Study A progress
  contracts                 Run offline contract and recovery tests
  validate-a JOB...         Run local FRR controls (loss, naive, lp_only, export_only)
  audit-pilot               Recheck saved pilot mediation without model requests
  rehearse-a                Simulate all 1,040 assignments in a temporary ledger
  study-a --plan --n N      Print the Study A manifest
  study-a --check --n N     Verify model metadata and the local image
  study-a --analysis        Read Study A estimates from its ledger
  study-a --help            Show Study A launch parameters
  pilot                     Show the pilot ledger
  check, fixtures, calibrate, report, plan-pilot, validate-harness remain available.
HELP
        exit 0 ;;
    status)
        if (( $# > 1 )); then
            exec poetry run python -u scripts/study.py "$@"
        fi
        poetry run python -u scripts/study.py status | sed '/^Pilot and main studies unavailable/d'
        poetry run python -u scripts/pilot.py | tail -n 1
        exec poetry run python -u scripts/study_a.py ;;
    rehearse-a)
        exec poetry run python scripts/test_a.py --rehearse ;;
    audit-pilot)
        exec poetry run python scripts/a_measure.py ;;
    contracts)
        poetry run python scripts/test_study.py
        poetry run python scripts/test_harness.py
        poetry run python scripts/test_pilot.py
        exec poetry run python scripts/test_a.py ;;
    validate-a)
        shift
        exec poetry run python -u scripts/validate_a.py "$@" ;;
    validate-harness)
        shift
        exec poetry run python -u scripts/validate_harness.py "$@" ;;
    study-a)
        shift
        exec poetry run python -u scripts/study_a.py "$@" ;;
    pilot)
        shift
        exec poetry run python -u scripts/pilot.py "$@" ;;
    plan-pilot)
        exec poetry run python scripts/harness_plan.py ;;
esac
exec poetry run python -u scripts/study.py "$@"
