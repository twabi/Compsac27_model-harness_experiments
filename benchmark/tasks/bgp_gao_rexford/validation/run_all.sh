#!/usr/bin/env bash
# Run every validation solution once and keep the outputs (scripted, no agent).
cd "$(dirname "$0")/../../.."
T=tasks/bgp_gao_rexford
for k in reference naive no_policy_trap lp_only export_only empty; do
  echo "=== $k $(date +%T)"
  SHOW_FAILED=1 poetry run python scripts/smoke_e2e.py $T/bgp_gao_rexford.json $T/solutions/$k.json 2>&1 \
    | grep -v "^DEBUG\|^INFO" > $T/validation/$k.log
  grep "^Q =" $T/validation/$k.log
done
echo "=== done $(date +%T)"
