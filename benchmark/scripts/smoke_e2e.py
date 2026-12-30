"""End-to-end smoke test: provision a task with Containerlab, run scripted commands, evaluate, tear down.

Usage: poetry run python scripts/smoke_e2e.py TASK.json CMDS.json
CMDS.json is a list of [node, command] pairs applied in order (empty list = no configuration).
"""

import json
import sys
import os
import time

SHOW_FAILED = os.environ.get("SHOW_FAILED") == "1"

from benchmark.evaluator.property import PropertyEvaluator
from benchmark.infrastructure.containerlab import ContainerlabProvider
from benchmark.models.task import TaskDefinition
from benchmark.session.models import CommandType
from benchmark.session.session import InteractiveSession


def main(task_path: str, cmds_path: str) -> int:
    task = TaskDefinition(**json.load(open(task_path)))
    cmds = json.load(open(cmds_path))
    session = InteractiveSession(
        task, turn_limit=500, time_limit=1800,
        convergence_timeout=task.convergence.timeout_seconds,
        infrastructure=ContainerlabProvider(cleanup_stale_networks=False),
    )
    try:
        t0 = time.time()
        ctx = session.start()
        print(f"provisioned in {time.time() - t0:.1f}s, topology {ctx.topology_id}")
        for node, cmd in cmds:
            r = session.exec_command(node, cmd, CommandType.CONFIG)
            if not r.success:
                print(f"FAILED {node}: {cmd}\n  {r.stderr or r.stdout}")
        time.sleep(task.convergence.timeout_seconds)
        results = PropertyEvaluator().evaluate_all_properties(session.infrastructure, ctx.topology_id, task.intent.properties)
        for p in results:
            print(f"{'PASS' if p.satisfied else 'fail'}  {p.property_id}")
            if not p.satisfied and SHOW_FAILED:
                print("    " + (p.observation_raw or p.error_message or "").strip().replace("\n", "\n    ")[:800])
        q = sum(p.satisfied for p in results) / len(results)
        print(f"Q = {q:.3f} ({sum(p.satisfied for p in results)}/{len(results)})")
        return 0
    finally:
        print("teardown:", session.teardown())


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
