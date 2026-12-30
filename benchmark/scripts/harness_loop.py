"""Provider-independent decision loop with the benchmark's in-process MCP transport."""
import asyncio
import json
import re
import time

from benchmark.session.mcp_server import BenchmarkMCPServer
from interventions import WORKFLOW, Harness, losses


def dispatch_for(session):
    mcp = BenchmarkMCPServer(session).mcp

    def dispatch(name, params):
        reply = asyncio.run(mcp.call_tool(name, params))
        if isinstance(reply, tuple):
            reply = reply[1]
        return reply.get("result", reply)

    return dispatch


def read_router(session, ctx, node, command):
    container = session.infrastructure.get_node_container_name(ctx.topology_id, node)
    return session._executor.exec_on_node(container, command, timeout=5)


def session_state(stdout, stderr, code):
    matches = re.findall(r"^[ \t]*BGP state = (\w+)(?=,|$)", stdout or "", re.M)
    if code or stderr or len(matches) != 1:
        return None
    if matches[0] == "Established":
        return True
    if matches[0] in (
        "Idle",
        "Connect",
        "Active",
        "OpenSent",
        "OpenConfirm",
        "Clearing",
        "Deleted",
    ):
        return False


def sample(links, read, log, remaining):
    states = {}
    for link, (node, ip) in links.items():
        if remaining() <= 0:
            states[link] = None
            continue
        command = f"vtysh -c 'show ip bgp neighbors {ip}'"
        try:
            raw = read(node, command)
        except Exception as exc:
            raw = ("", type(exc).__name__, -1)
        states[link] = session_state(*raw)
        log(link=link, read=command, raw=raw, state=states[link], at=time.time())
    return states


def run(
    task, model, arm, decide, dispatch, read, remaining, log, clock=time.monotonic, sleep=time.sleep
):
    h = Harness(task, model, arm)
    commands = 0
    seen = set()
    changed = None
    before = {}

    def settled():
        return changed is None or clock() - changed >= task.convergence.timeout_seconds

    def measure(stop=False):
        nonlocal changed, before
        if not settled() and stop:
            sleep(max(0, min(remaining(), task.convergence.timeout_seconds - (clock() - changed))))
        if not settled() or remaining() <= 0:
            return {}
        states = sample(h.sessions, read, log, remaining)
        if changed is not None:
            lost = losses(before, states)
            log(comparison={"before": before, "after": states, "lost": lost})
            h.lost.extend(lost)
        changed = None
        before = states
        return states

    for turn in range(50):
        if remaining() <= 0:
            return "time limit"
        if changed is not None and settled():
            measure()
        if remaining() <= 0:
            return "time limit"
        try:
            raw = h.render(turn, commands, remaining())
        except ValueError:
            return "context limit"
        log(turn=turn, serialized=raw.decode(), commands=commands)
        if arm == "inert":
            log(private_counter=turn)
        h.feedback.clear()
        h.lost.clear()
        choice = decide(raw)
        log(choice=choice)
        if remaining() <= 0:
            return "time limit"
        if choice.get("finish_reason") in ("error", "length", "content_filter"):
            return choice["finish_reason"]
        msg = choice["message"]
        calls = msg.get("tool_calls") or []
        if not calls:
            return "no tool"
        h.body["messages"].append(
            {
                k: msg[k]
                for k in ("role", "content", "tool_calls", "reasoning_details")
                if msg.get(k) is not None
            }
        )
        for index, call in enumerate(calls):
            if remaining() <= 0:
                return "time limit"
            log(turn=turn, index=index, proposal=call)
            if (
                not isinstance(call, dict)
                or not isinstance(call.get("id"), str)
                or not call["id"]
                or call["id"] in seen
            ):
                return "invalid call id"
            seen.add(call["id"])
            try:
                fn = call["function"]
                args = json.loads(fn["arguments"])
                name = fn["name"]
                if name == "exec_command" and isinstance(args, dict):
                    params = h.prepare(args, log)
                elif name == "submit" and args == {}:
                    params = {}
                else:
                    raise ValueError("Invalid tool request")
            except (ValueError, TypeError, KeyError) as exc:
                result = {"success": False, "error": str(exc)}
                log(refused=call, observation=result)
            else:
                reason = None
                if name == "submit":
                    states = measure(stop=True)
                    confirmed = len(states) == 9 and all(states.values())
                    log(stop_evidence=states, confirmed=confirmed, gate="G2" in h.features)
                    if "G2" in h.features and not confirmed:
                        missing = [k for k in h.sessions if states.get(k) is not True]
                        reason = "G2 cannot confirm established sessions: " + ", ".join(missing)
                    if arm in WORKFLOW and len(h.verified) != 7:
                        reason = WORKFLOW[arm]
                elif params["command_type"] == "config" and settled():
                    measure()
                if remaining() <= 0:
                    return "time limit"
                if reason:
                    result = {"success": False, "error": reason}
                    log(refused=call, observation=result)
                else:
                    log(dispatch=name, params=params)
                    try:
                        result = dispatch(name, params)
                    except Exception as exc:
                        log(transport_error=type(exc).__name__)
                        return "missing acknowledgement"
                    log(observation=result)
                    if not isinstance(result, dict) or not isinstance(result.get("success"), bool):
                        return "missing acknowledgement"
                    if name == "submit":
                        if result.get("termination_reason") == "time_limit":
                            return "time limit"
                        if result["success"]:
                            return "submitted"
                        return "submit failure"
                    commands += 1
                    if params["command_type"] == "config":
                        changed = clock()
                    h.observe(args, result, log)
                    if commands >= 50:
                        return "command limit"
            h.body["messages"].append(
                {"role": "tool", "tool_call_id": call["id"], "content": json.dumps(result)}
            )
    return "decision limit"
