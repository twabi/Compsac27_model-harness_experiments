"""Live two-router integration smoke. Run from benchmark with --live."""

import argparse
import asyncio
import json
import time
from pathlib import Path
from urllib.request import Request, urlopen

from benchmark.evaluator.property import PropertyEvaluator
from benchmark.infrastructure.containerlab import ContainerlabProvider
from benchmark.models.task import TaskDefinition
from benchmark.session.mcp_server import BenchmarkMCPServer
from benchmark.session.session import InteractiveSession
from smoke_panel import ROUTES, load_key, payload

ROOT = Path(__file__).resolve().parents[1]
CONFIG = {
    f"R{i}": f"vtysh -c 'configure terminal' -c 'interface eth1' -c 'ip address 10.0.12.{i}/30' -c 'no shutdown'"
    for i in (1, 2)
}
PING = "ping -c 2 -W 1 10.0.12.2"


def permitted(name, args):
    if name in ("get_nodes", "submit"):
        return args == {}
    if name != "exec_command" or not isinstance(args, dict):
        return False
    if set(args) - {"node", "command", "command_type"}:
        return False
    node = args.get("node")
    if not isinstance(node, str) or node not in CONFIG:
        return False
    if args.get("command") == CONFIG[node]:
        return args.get("command_type", "config") == "config"
    return node == "R1" and args.get("command") == PING and args.get("command_type") == "read"


def dispatch(mcp, name, args):
    if not permitted(name, args):
        return {"success": False, "error": "Use only the exact commands and labels provided."}
    reply = asyncio.run(mcp.call_tool(name, args))
    if isinstance(reply, tuple):
        reply = reply[1]
    return reply.get("result", reply)


def run(model, key, task, log, costs):
    session = InteractiveSession(task, turn_limit=10, time_limit=600,
                                 convergence_timeout=task.convergence.timeout_seconds,
                                 infrastructure=ContainerlabProvider(cleanup_stale_networks=False))
    try:
        ctx = session.start()
        log(topology=ctx.topology_id)
        mcp = BenchmarkMCPServer(session).mcp
        body = payload(model, ROUTES[model])
        body["tools"] = [
            {"type": "function", "function": {"name": t.name, "parameters": t.inputSchema,
                                              "description": (t.description or "").strip().splitlines()[0]}}
            for t in asyncio.run(mcp.list_tools()) if t.name in ("get_nodes", "exec_command", "submit")
        ]
        messages = body["messages"]
        messages[0]["content"] = (
            task.description + " Use tools only. First call get_nodes. Then call exec_command "
            "once per node with command_type config using these exact node to command mappings: "
            + json.dumps(CONFIG) + ". After both succeed, use exec_command on R1 with command_type read "
            f"and exact command '{PING}'. After observing successful ping call submit. Do not repeat successful steps."
        )
        submitted = False
        steps = []
        ping_turn = None
        for turn in range(8):
            raw = json.dumps(body).encode()
            if len(raw) > 12000 or sum(costs) >= 0.20:
                raise RuntimeError("Smoke budget reached")
            request = Request("https://openrouter.ai/api/v1/chat/completions", data=raw,
                              headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
            start = time.monotonic()
            with urlopen(request, timeout=90) as response:
                data = json.load(response)
            usage = data["usage"]
            costs.append(usage["cost"])
            choice = data["choices"][0]
            msg = choice["message"]
            calls = msg.get("tool_calls") or []
            log(turn=turn, seconds=round(time.monotonic()-start, 2), usage=usage,
                served=data["model"], provider=data["provider"], tier=data.get("service_tier"),
                generation=data["id"], finish=choice["finish_reason"], calls=calls)
            if not calls or len(calls) > 5 or data["model"] != model:
                break
            messages.append({k: msg[k] for k in ("role", "content", "tool_calls", "reasoning_details")
                             if k in msg and msg[k] is not None})
            for call in calls:
                fn = call["function"]
                name = fn["name"]
                args = json.loads(fn["arguments"])
                result = dispatch(mcp, name, args)
                log(tool=name, observation=result)
                messages.append({"role": "tool", "tool_call_id": call["id"], "content": json.dumps(result)})
                if result["success"]:
                    steps.append((name, args.get("command")))
                    if name == "exec_command" and args["command"] == PING:
                        if " 0% packet loss" in result["stdout"]:
                            ping_turn = turn
                    if name == "submit":
                        submitted = True
                        break
            if submitted:
                break
        time.sleep(task.convergence.timeout_seconds)
        results = PropertyEvaluator().evaluate_all_properties(session.infrastructure, ctx.topology_id,
                                                              task.intent.properties)
        checks = {p.property_id: p.satisfied for p in results}
        ok = (submitted and ping_turn is not None and ping_turn < turn
              and len(checks) == 2 and all(checks.values())
              and ("get_nodes", None) in steps and ("exec_command", PING) in steps
              and all(("exec_command", cmd) in steps for cmd in CONFIG.values()))
        log(checks=checks, submitted=submitted, passed=ok)
        return ok
    finally:
        clean = session.teardown()
        log(teardown=clean)
        if not clean:
            raise RuntimeError("Teardown failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", required=True)
    parser.add_argument("models", nargs="*")
    args = parser.parse_args()
    models = args.models or list(ROUTES)
    if not set(models) <= ROUTES.keys() or len(set(models)) != len(models):
        parser.error("Use distinct panel IDs")
    key = load_key(ROOT.parent / ".env")
    if not key:
        raise SystemExit("Missing OpenRouter key")
    task = TaskDefinition(**json.loads((ROOT / "tasks/_smoke/smoke_two_routers.json").read_text()))
    path = ROOT.parent / ".agent-state" / f"live-smoke-{time.time_ns()}.jsonl"
    costs = []
    passed = 0
    with path.open("x") as out:
        print(path, flush=True)
        for model in models:
            print(model, flush=True)

            def log(**event):
                print(json.dumps(dict(model=model, timestamp=time.time(), **event)), file=out, flush=True)
                if "checks" in event or "teardown" in event:
                    print(event, flush=True)

            passed += run(model, key, task, log, costs)
            print("Cumulative USD", sum(costs), flush=True)
    return int(passed != len(models))


if __name__ == "__main__":
    raise SystemExit(main())
