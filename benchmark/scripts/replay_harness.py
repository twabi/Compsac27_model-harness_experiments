"""Check current mediation against a successful, recorded scripted MCP interaction."""
import json
import re
import sys
from pathlib import Path

from harness_audit import audit
from harness_loop import run
from study import preflight


def replay(path):
    events = [json.loads(line) for line in Path(path).read_text().splitlines()]
    arm = next((e["arm"] for e in events if "arm" in e), Path(path).name.split("-")[1])
    requests = [e["serialized"] for e in events if "serialized" in e]
    model = json.loads(requests[0])["model"]
    choices = iter(e["choice"] for e in events if "choice" in e)
    reads = iter(e for e in events if "link" in e)
    replies = iter(e["observation"] for e in events if "observation" in e)
    seconds = iter(
        int(m.group(1))
        for raw in requests
        if (m := re.search(r'"seconds": (\d+)', json.loads(raw)["messages"][-1]["content"]))
    )
    remaining = [next(seconds, 600)]
    elapsed = [0]
    actual = []

    def decide(raw):
        remaining[0] = next(seconds, 600)
        return next(choices)

    def read(node, command):
        e = next(reads)
        if command != e["read"] or node != e["link"].split("-")[0]:
            raise ValueError("Observation mismatch")
        return e["raw"]

    stop = run(
        preflight(),
        model,
        arm,
        decide,
        lambda *_: next(replies),
        read,
        lambda: remaining[0],
        lambda **e: actual.append(e),
        lambda: elapsed[0],
        lambda t: elapsed.__setitem__(0, elapsed[0] + t),
    )
    actual.append({"stop": stop})
    keys = {
        "serialized",
        "proposal",
        "dispatch",
        "declarations",
        "diagnostics",
        "comparison",
        "link",
        "stop_evidence",
        "refused",
        "stop",
        "observation",
    }

    def selected(trace):
        return [{k: v for k, v in e.items() if k != "at"} for e in trace if keys.intersection(e)]

    if selected(actual) != selected(events):
        raise ValueError("Recorded and replayed interactions differ")
    return audit(path)


if __name__ == "__main__":
    for path in sys.argv[1:]:
        print(path, json.dumps(replay(path)))
