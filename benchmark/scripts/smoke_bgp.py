"""Single autonomous Qwen smoke, with in-process benchmark MCP tools."""
import argparse
import asyncio
import json
import re
import shlex
import time
from urllib.request import Request, urlopen

from benchmark.evaluator.property import PropertyEvaluator
from benchmark.infrastructure.containerlab import ContainerlabProvider
from benchmark.models.task import TaskDefinition
from benchmark.session.mcp_server import BenchmarkMCPServer
from benchmark.session.session import InteractiveSession
from smoke_live import ROOT
from smoke_panel import ROUTES, load_key, payload

MODEL = "qwen/qwen4-35b-a3b"
LIMIT = 0.098  # Reserve the cost of the initial length-limited attempt.
PREFIX = re.compile(
    r"(?:show (?:ip|bgp|running-config|route-map|interface|version)|conf(?:igure)?|end|exit|"
    r"exit-address-family|do show (?:ip|bgp|running-config|route-map|interface|version)|"
    r"(?:no )?(?:router bgp|bgp|neighbor|network|address-family|route-map|match|set|"
    r"ip (?:prefix-list|community-list|as-path|access-list)|access-list|redistribute|"
    r"aggregate-address|description|clear bgp))(?: |$)", re.I)


def command_for(args, nodes):
    lines = args["lines"]
    if (args["node"] not in nodes or args["command_type"] not in ("config", "read")
            or not isinstance(lines, list) or not 1 <= len(lines) <= 90):
        raise ValueError("Invalid target, label or batch size")
    parts = ["vtysh"]
    for line in lines:
        if (not isinstance(line, str) or not re.fullmatch(r"[ A-Za-z0-9./:_*^$+(),-]{1,320}", line)
                or not PREFIX.match(line.strip())):
            raise ValueError("Only FRR BGP configuration, policy and show lines allowed")
        parts.extend(["-c", line.strip()])
    return shlex.join(parts)


# Regular price ceilings per million tokens. Revalidate before calibration.
PRICES = {
    MODEL: ("PrimeIntellect", 0.03, 0.18),
    "deepseek/deepseek-v4.1-flash-1214": ("ModelRun", 0.035, 0.22),
    "google/gemma-4-26b-a4b-it": ("Chutes", 0.045, 0.16),
    "ibm-granite/granite-4.2-8b": ("CoreWeave", 0.06, 0.15),
    "z-ai/glm-5.4": ("PrimeIntellect", 1.20, 4.00),
}


def request_body(task, model=MODEL):
    body = payload(model, ROUTES[model])
    _, prompt, completion = PRICES[model]
    body["provider"]["max_price"] = {"prompt": prompt, "completion": completion}
    body["max_tokens"] = 16384
    body["reasoning"] = {"effort": "low"}
    body["tools"] = [{"type": "function", "function": {
        "name": "exec_command", "description": "Run a vtysh batch on one router. Each line becomes one -c argument in order. Start each configuration batch in privileged exec mode. Use only FRR BGP, route policy and show commands. No shell.",
        "parameters": {"type": "object", "properties": {
            "node": {"type": "string"}, "lines": {"type": "array", "items": {"type": "string"}, "maxItems": 90},
            "command_type": {"type": "string", "enum": ["read", "config"]}},
            "required": ["node", "lines", "command_type"]}}},
        {"type": "function", "function": {"name": "submit", "description": "End the session.",
        "parameters": {"type": "object", "properties": {}}}}]
    body["messages"][0]["content"] = task.description + "\nLimits: 50 exec_command batches including reads, 50 decisions, 600 seconds. Use tools to perform the task."
    return body


def solve(task, ctx, session, key, log, model=MODEL, limit=LIMIT):
    body = request_body(task, model)
    provider, prompt, completion = PRICES[model]
    mcp = BenchmarkMCPServer(session).mcp
    spend = 0
    commands = 0
    for turn in range(50):
        if not session.is_active or commands >= 50:
            return "session limit"
        raw = json.dumps(body).encode()
        reserve = ((len(raw) + 4096) * prompt + body["max_tokens"] * completion) / 1e6
        if spend + reserve > limit:
            return "cost guard"
        request = Request("https://openrouter.ai/api/v1/chat/completions", data=raw,
                          headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
        log(turn=turn, request=body, reserve=reserve)
        with urlopen(request, timeout=300) as response:
            data = json.load(response)
        log(response=data)
        spend += data["usage"]["cost"]
        if (data["model"] != model or data["provider"] != provider
                or (model == MODEL and data.get("service_tier") != "flex")):
            return "unexpected route"
        msg = data["choices"][0]["message"]
        calls = msg.get("tool_calls") or []
        print(turn, len(calls), "calls, cumulative USD", round(spend, 7), flush=True)
        if not calls:
            return data["choices"][0]["finish_reason"]
        body["messages"].append({k: msg[k] for k in ("role","content","tool_calls","reasoning_details")
                                 if msg.get(k) is not None})
        for call in calls:
            if not session.is_active or commands >= 50:
                return "session limit"
            fn = call["function"]
            name = fn["name"]
            try:
                args = json.loads(fn["arguments"])
                if name == "exec_command":
                    cmd = command_for(args, ctx.nodes)
                    params = dict(node=args["node"], command=cmd, command_type=args["command_type"])
                    commands += 1
                elif name == "submit" and args == {}:
                    params = {}
                else:
                    raise ValueError("Invalid tool request")
            except (KeyError, ValueError, TypeError) as exc:
                result = {"success": False, "error": str(exc)}
                log(refused=call, observation=result)
            else:
                log(dispatch=name, params=params)
                reply = asyncio.run(mcp.call_tool(name, params))
                if isinstance(reply, tuple):
                    reply = reply[1]
                result = reply.get("result", reply)
                log(observation=result)
                if name == "submit" and result["success"]:
                    return "submitted"
            body["messages"].append(dict(role="tool", tool_call_id=call["id"], content=json.dumps(result)))
    return "decision limit"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", required=True, action="store_true")
    parser.parse_args()
    key = load_key(ROOT.parent / ".env")
    if not key:
        raise SystemExit("Missing key")
    task = TaskDefinition(**json.loads((ROOT/"tasks/bgp_gao_rexford/bgp_gao_rexford.json").read_text()))
    session = InteractiveSession(task, turn_limit=50, time_limit=600,
                                 convergence_timeout=task.convergence.timeout_seconds,
                                 infrastructure=ContainerlabProvider(cleanup_stale_networks=False))
    path = ROOT.parent / ".agent-state" / f"bgp-smoke-{time.time_ns()}.jsonl"
    print(path, flush=True)
    with path.open("x") as out:
        def log(**event):
            print(json.dumps(dict(timestamp=time.time(), **event), default=str), file=out, flush=True)
        try:
            ctx = session.start()
            log(topology=ctx.topology_id)
            try:
                stop = solve(task, ctx, session, key, log)
            except Exception as exc:
                stop = type(exc).__name__
                log(error=stop, status=getattr(exc, "code", None))
                raise
            finally:
                log(stop=stop)
                print("Stop", stop, flush=True)
                time.sleep(task.convergence.timeout_seconds)
                checks = PropertyEvaluator().evaluate_all_properties(session.infrastructure, ctx.topology_id, task.intent.properties)
                log(checks=[p.model_dump(mode="json") if hasattr(p,"model_dump") else vars(p) for p in checks])
                print(sum(p.satisfied for p in checks), "/", len(checks))
        finally:
            clean = session.teardown()
            log(teardown=clean)
            print("Teardown", clean)
            if not clean:
                raise RuntimeError("Teardown failed")


if __name__ == "__main__":
    main()
