"""Scripted validation only. No model endpoint or credential access."""
import argparse
import fcntl
import json
import os
import shlex
import time
from functools import partial

from harness_loop import dispatch_for, read_router, run
from study import (
    PANEL,
    STATE,
    TASK,
    InteractiveSession,
    PropertyEvaluator,
    TrackedLab,
    expected,
    preflight,
)

IMAGE = "frrouting/frr@sha256:990e83490108b686fd6df3b1cafa6bdbb2714acb00eedb9a89693946f46f45ce"


def choice(i, *args):
    calls = [
        {
            "id": f"call_{i}_{j}",
            "type": "function",
            "function": {"name": "exec_command" if a else "submit", "arguments": json.dumps(a)},
        }
        for j, a in enumerate(args)
    ]
    return {"message": {"role": "assistant", "tool_calls": calls}, "finish_reason": "tool_calls"}


def reference(arm):
    configs = [
        {"node": n, "lines": shlex.split(cmd)[2::2], "command_type": "config"}
        for n, cmd in json.loads((TASK / "solutions/reference.json").read_text())
    ]
    reads = [
        {"node": a["node"], "lines": ["show ip bgp summary"], "command_type": "read"}
        for a in configs
    ]
    if arm == "router":
        configs = [a for pair in zip(configs, reads, strict=True) for a in pair]
    elif arm == "all":
        configs += reads
    return iter(choice(i, arg) for i, arg in enumerate([*configs, {}]))


def validate(arm, log):
    task = preflight()
    for node in task.topology.nodes:
        node.image = IMAGE
    lab = TrackedLab(log)
    session = InteractiveSession(
        task, infrastructure=lab, turn_limit=50, time_limit=600, convergence_timeout=30
    )
    try:
        ctx = session.start()
        script = reference(arm)
        read = partial(read_router, session, ctx)
        stop = run(
            task,
            next(iter(PANEL.values())),
            arm,
            lambda raw: next(script),
            dispatch_for(session),
            read,
            lambda: session.get_session_status().time_remaining,
            log,
        )
        log(stop=stop)
        time.sleep(30)
        for node in ctx.nodes:
            log(router=node, readback=read(node, "vtysh -c 'show running-config'"))
        for repeat in range(2):
            checks = PropertyEvaluator().evaluate_all_properties(
                lab, ctx.topology_id, task.intent.properties
            )
            vector = {p.property_id: p.satisfied for p in checks}
            log(checks=[p.model_dump(mode="json") for p in checks], score=sum(vector.values()))
            print(arm, stop, repeat, sum(vector.values()), flush=True)
            if (
                len(checks) != 45
                or vector != expected("reference")
                or any(p.error_message for p in checks)
            ):
                raise RuntimeError("Final checks failed")
        if stop != "submitted":
            raise RuntimeError(stop)
    finally:
        if not session.teardown():
            raise RuntimeError("Check lab cleanup")
        log(clean=True)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("arms", nargs="+", choices=["H0", "HF", "all", "router"])
    STATE.mkdir(mode=0o700, exist_ok=True)
    with (STATE / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for arm in parser.parse_args().arms:
            path = STATE / f"validation-{arm}-{time.time_ns()}.jsonl"
            print(path, flush=True)
            with path.open("x") as f:

                def log(**event):
                    print(json.dumps({"at": time.time(), **event}), file=f, flush=True)

                log(arm=arm, image=IMAGE, source="scripted reference")
                validate(arm, log)
            from harness_audit import audit

            report = audit(path)
            if report["R3"].get("attached") != 36 or report["C1"].get("ready") != 1:
                raise RuntimeError("Missing attachments or session evidence")
            print(json.dumps(report))
