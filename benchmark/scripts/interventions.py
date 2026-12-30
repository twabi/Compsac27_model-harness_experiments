"""Fixed BGP interventions. Only public task text enters the renderer."""
import ipaddress
import json
import re
from copy import deepcopy

from smoke_bgp import command_for, request_body

INFO = ("I1", "I2", "I3", "I4", "I5")
CONTROL = ("G1", "G2")
ARMS = {
    "H0": (),
    **{k: (k,) for k in INFO + CONTROL},
    "I1+G1": ("I1", "G1"),
    "information": INFO,
    "control": CONTROL,
    "HF": INFO + CONTROL,
    "order": ("I1",),
    "all": (),
    "router": (),
    "inert": (),
}
WORKFLOW = {
    "all": "Configure all routers before any reads. Once reads start, only read. Read each router before submit.",
    "router": "Configure one router, then read it before moving on. A read closes that router. Finish all routers before submit.",
}
LINK = re.compile(r"link \d+: (\w+) eth\d+ ([\d.]+)/30 <-> (\w+) eth\d+ ([\d.]+)/30 +\((.+?)\)")
DIAG = re.compile(
    r"^%\s*(?:Unknown command|Ambiguous command|Command incomplete|Incomplete command|Invalid input detected)\b.*",
    re.I | re.M,
)


def topology(description):
    numbers = dict(re.findall(r"(\w+): AS (\d+),", description))
    pairs = {node: {} for node in numbers}
    checklist = []
    sessions = {}
    for a, x, b, y, relation in LINK.findall(description):
        if relation not in ("peers", f"{a} is the provider of {b}"):
            raise ValueError("Unrecognized relationship")
        sessions[f"{a}-{b}"] = (a, y)
        for node, peer, ip, role in ((a, b, y, "customer"), (b, a, x, "provider")):
            if relation == "peers":
                role = "peer"
            pairs[node][ip] = int(numbers[peer])
            export = "all used routes" if role == "customer" else "own and customer routes only"
            preference = {"customer": "high", "peer": "middle", "provider": "low"}[role]
            checklist.append(
                f"{node} from {peer} ({role}): import {preference} preference, export {export}."
            )
    if len(numbers) != 7 or len(sessions) != 9 or sum(map(len, pairs.values())) != 18:
        raise ValueError("Incomplete public topology")
    return pairs, sessions, checklist


def declarations(lines, pairs):
    rows = []
    for index, line in enumerate(lines):
        words = line.lower().split()
        if not words or words[0] != "neighbor":
            continue
        if len(words) >= 3 and words[2] in (
            "route-map",
            "activate",
            "description",
            "shutdown",
            "next-hop-self",
            "send-community",
            "soft-reconfiguration",
            "ebgp-multihop",
            "timers",
            "password",
            "maximum-prefix",
            "prefix-list",
            "filter-list",
            "distribute-list",
            "update-source",
        ):
            continue
        kind = "unsupported"
        if len(words) < 3 or words[2] == "remote-as":
            kind = "malformed"
            if len(words) == 4:
                try:
                    ip = str(ipaddress.IPv4Address(words[1]))
                    if words[3].isdecimal() and 1 <= int(words[3]) <= 4294967295:
                        kind = "valid" if pairs.get(ip) == int(words[3]) else "invalid"
                    elif words[3] in ("external", "internal"):
                        kind = "unsupported"
                except ValueError:
                    pass
        rows.append({"index": index, "line": line, "kind": kind})
    return rows


def diagnostics(result, lines):
    output = "\n".join(result.get(k) or "" for k in ("stdout", "stderr"))
    return [
        {
            "message": m.group(),
            "commands": [s for s in lines if s.strip() == m.group().partition(":")[2].strip()]
            or lines,
        }
        for m in DIAG.finditer(output)
    ]


def losses(before, after):
    return [k for k, v in before.items() if v is True and after.get(k) is False]


class Harness:
    def __init__(self, task, model, arm):
        self.arm = arm
        self.features = ARMS[arm]
        self.body = request_body(task, model)
        self.pairs, self.sessions, self.checklist = topology(task.description)
        self.configured = set()
        self.verified = set()
        self.feedback = []
        self.lost = []
        if arm in WORKFLOW:
            self.body["messages"][0]["content"] += (
                "\n" + WORKFLOW[arm] + " Use separate config and show batches."
            )

    def render(self, turn, commands, seconds, capacity=114688):
        body = deepcopy(self.body)
        messages = body["messages"]
        sections = {
            "I1": self.pairs,
            "I2": self.feedback,
            "I3": self.checklist,
            "I4": self.lost,
            "I5": {
                "decisions_including_this": 50 - turn,
                "batches": 50 - commands,
                "seconds": int(seconds),
            },
        }
        labels = {
            "I1": "Neighbor address to remote AS",
            "I2": "FRR parser diagnostics",
            "I3": "Policy checklist",
            "I4": "Established sessions lost",
            "I5": "Remaining budget",
        }
        additions = [
            labels[k] + ": " + json.dumps(sections[k])
            for k in INFO
            if k in self.features and sections[k]
        ]
        # Drop only complete older decision groups. Reserve the same room for both orders.
        while True:
            last = messages[-1]
            original = last["content"]
            parts = (
                [original, *additions]
                if self.arm == "order" or len(messages) == 1
                else [*additions, original]
            )
            last["content"] = "\n".join(parts)
            raw = json.dumps(body).encode()
            if len(raw) + 4096 <= capacity:
                return raw
            last["content"] = original
            boundary = next(
                (i for i in range(2, len(messages)) if messages[i]["role"] == "assistant"), None
            )
            if boundary is None:
                raise ValueError("context limit")
            del messages[1:boundary]

    def prepare(self, args, log):
        node = args["node"]
        if not isinstance(node, str) or node not in self.pairs:
            raise ValueError("Unknown target")
        lines = args["lines"]
        if not isinstance(lines, list) or not all(isinstance(s, str) for s in lines):
            raise ValueError("Expected command strings")
        rows = declarations(lines, self.pairs[node])
        log(node=node, declarations=rows)
        cmd = command_for(args, self.pairs)
        reads = [s.strip().lower().startswith(("show ", "do show ")) for s in lines]
        kind = "read" if all(reads) else "config"
        if args["command_type"] != kind:
            raise ValueError("Use config for any batch containing configuration")
        if "G1" in self.features and any(r["kind"] != "valid" for r in rows):
            log(
                guard="G1",
                blocked_valid=[r for r in rows if r["kind"] == "valid"],
                blocked_lines=lines,
            )
            raise ValueError(
                "G1 refused whole batch. Check neighbor IPv4 remote-as ASN declarations."
            )
        if self.arm in WORKFLOW:
            if any(reads) != all(reads):
                raise ValueError("Separate reads and configuration")
            if self.arm == "all":
                ok = len(self.configured) == 7 if all(reads) else not self.verified
            else:
                pending = self.configured - self.verified
                ok = (
                    node in pending
                    if all(reads)
                    else node not in self.verified and (not pending or node in pending)
                )
            if not ok:
                raise ValueError(WORKFLOW[self.arm])
        return {"node": node, "command": cmd, "command_type": kind}

    def observe(self, args, result, log):
        node = args["node"]
        messages = diagnostics(result, args["lines"])
        log(node=node, diagnostics=messages)
        self.feedback.extend(dict(node=node, **m) for m in messages)
        if result["success"] and not messages:
            (self.configured if args["command_type"] == "config" else self.verified).add(node)
