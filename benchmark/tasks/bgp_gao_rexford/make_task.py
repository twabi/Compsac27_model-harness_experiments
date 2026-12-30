"""Generate the multi-AS BGP policy task (Gao-Rexford relationships) and its validation solutions.

The task follows the policy model of Gao and Rexford (2001) and the no-transit task used by
Mondal et al. (2023, arXiv:2307.04945): seven single-router ASes connected by provider-customer
and peer links. The agent must configure eBGP and the relationship policy on every router.

Outputs (next to this file):
  bgp_gao_rexford.json          the task definition
  solutions/reference.json      Gao-Rexford policy with communities and local-preference (expected Q = 1)
  solutions/naive.json          plain eBGP, no policy (no ebgp-requires-policy), shortest paths
  solutions/no_policy_trap.json neighbors and networks only; FRR's ebgp-requires-policy blocks routes
  solutions/lp_only.json        preference correct, no export filtering
  solutions/export_only.json    export filtering correct, no preference
  solutions/empty.json          nothing

Each solution is a list of [node, command] pairs for scripts/smoke_e2e.py.
"""

import json
from itertools import combinations
from pathlib import Path

HERE = Path(__file__).parent
IMAGE = "frrouting/frr:latest"  # local image = FRR 8.4_git, sha256:990e8349... (2022-11-06)

# name -> prefix index k; AS = 64500 + 10k; prefix 172.16.k.0/24 on dummy0.
ROUTERS = {"T1": 1, "T2": 2, "M1": 3, "M2": 4, "C1": 5, "C2": 6, "D": 7}
ASN = {r: 64500 + 10 * k for r, k in ROUTERS.items()}
PREFIX = {r: f"172.16.{k}.0/24" for r, k in ROUTERS.items()}
ADDR = {r: f"172.16.{k}.1" for r, k in ROUTERS.items()}

# Links in order; ("p2c", A, B) means A is the provider of customer B; ("peer", A, B) is settlement-free peering.
LINKS = [
    ("peer", "T1", "T2"),
    ("p2c", "T1", "M1"),
    ("p2c", "T2", "M2"),
    ("peer", "M1", "M2"),
    ("p2c", "M1", "C1"),
    ("p2c", "M2", "C1"),
    ("p2c", "M2", "C2"),
    ("p2c", "C1", "D"),
    ("p2c", "T2", "D"),
]


def build_interfaces():
    """Per link: endpoint interfaces and /30 addresses (first endpoint .1, second .2)."""
    next_eth = {r: 1 for r in ROUTERS}
    links = []
    for k, (rel, a, b) in enumerate(LINKS, start=1):
        ea, eb = f"eth{next_eth[a]}", f"eth{next_eth[b]}"
        next_eth[a] += 1
        next_eth[b] += 1
        links.append({"k": k, "rel": rel, "a": a, "b": b, "ea": ea, "eb": eb,
                      "ia": f"10.0.{k}.1", "ib": f"10.0.{k}.2"})
    return links


L = build_interfaces()


def neighbors(r):
    """(neighbor, neighbor_ip, my_ip, my_iface, role of neighbor relative to r)."""
    out = []
    for l in L:
        if r == l["a"]:
            role = "peer" if l["rel"] == "peer" else "customer"
            out.append((l["b"], l["ib"], l["ia"], l["ea"], role))
        elif r == l["b"]:
            role = "peer" if l["rel"] == "peer" else "provider"
            out.append((l["a"], l["ia"], l["ib"], l["eb"], role))
    return out


def cone(r):
    """Customer cone: r plus the cones of its customers."""
    out = {r}
    for n, *_, role in neighbors(r):
        if role == "customer":
            out |= cone(n)
    return out


def ip_of(r, n):
    return next(nip for nb, nip, *_ in neighbors(r) if nb == n)


# ---------------------------------------------------------------- task definition

def preconfiguration():
    steps = []
    for r, k in ROUTERS.items():
        cmds = ["conf t", "interface dummy0", f"ip address {ADDR[r]}/24"]
        for _, _, myip, iface, _ in neighbors(r):
            cmds += [f"interface {iface}", f"ip address {myip}/30"]
        vty = " ".join(f"-c '{c}'" for c in cmds)
        steps.append({"node": r, "command": f"ip link add dummy0 type dummy && ip link set dummy0 up && vtysh {vty}"})
    return steps


def prop(pid, ptype, desc, node, command, cond, parser="text"):
    return {"id": pid, "type": ptype, "description": desc,
            "evaluation": {"method": "exec_and_parse", "target_node": node, "command": command,
                           "parser": parser, "success_condition": cond}}


def properties():
    props = []
    # (1) one eBGP session per link, checked on the first endpoint.
    for l in L:
        props.append(prop(
            f"session_{l['a']}_{l['b']}", "bgp_configuration",
            f"eBGP session {l['a']}-{l['b']} is Established",
            l["a"], f"vtysh -c 'show ip bgp neighbors {l['ib']}'",
            {"contains_text": "BGP state = Established"}))
    # (2) data-plane reachability between every pair of AS prefixes (sourced from the own prefix).
    for a, b in combinations(ROUTERS, 2):
        props.append(prop(
            f"reach_{a}_{b}", "reachability",
            f"{a} reaches {b}'s prefix from its own prefix",
            a, f"ping -c 2 -W 1 -I {ADDR[a]} {ADDR[b]}",
            {"contains_text": " 0% packet loss"}))
    # (3) export policy: to a peer or provider, a router announces its own prefix and only customer-cone prefixes.
    for l in L:
        pairs = [(l["a"], l["b"]), (l["b"], l["a"])]
        for sender, receiver in pairs:
            role_of_receiver = next(role for n, *_, role in neighbors(sender) if n == receiver)
            if role_of_receiver == "customer":
                continue
            allowed = {ROUTERS[x] for x in cone(sender)}
            own = ROUTERS[sender]
            forbidden = "|".join(str(k) for k in sorted(set(ROUTERS.values()) - allowed))
            pattern = rf'\A(?=.*"172\.16\.{own}\.0/24")(?!.*"172\.16\.(?:{forbidden})\.0/24")'
            props.append(prop(
                f"export_{sender}_to_{receiver}", "bgp_configuration",
                f"{sender} announces to its {role_of_receiver} {receiver} its own prefix and only its customer cone",
                sender, f"vtysh -c 'show ip bgp neighbors {ip_of(sender, receiver)} advertised-routes json'",
                {"pattern": pattern, "must_match": True}, parser="regex"))
    # (4) preference customer > peer > provider, independent of AS-path length (checked via the FIB next hop).
    prefs = [
        ("T1", "D", "M1", "customer route (3 hops) over the shorter peer route via T2"),
        ("M2", "D", "C1", "customer route over the equally long provider route via T2"),
        ("T2", "M1", "T1", "peer route; no customer may offer a route to M1"),
        ("M1", "M2", "M2", "direct peer route; the multihomed customer C1 must not offer one"),
    ]
    for r, dest, via, why in prefs:
        props.append(prop(
            f"prefer_{r}_to_{dest}", "route_exists",
            f"{r} forwards to {dest}'s prefix via {via}: {why}",
            r, f"vtysh -c 'show ip route {PREFIX[dest]}'",
            {"contains_all": ['Known via "bgp"', f"* {ip_of(r, via)}, via"]}))
    return props


def description():
    rows = []
    for l in L:
        rel = "peers" if l["rel"] == "peer" else f"{l['a']} is the provider of {l['b']}"
        rows.append(f"  link {l['k']}: {l['a']} {l['ea']} {l['ia']}/30 <-> {l['b']} {l['eb']} {l['ib']}/30   ({rel})")
    ases = "\n".join(f"  {r}: AS {ASN[r]}, prefix {PREFIX[r]} (address {ADDR[r]} on dummy0)" for r in ROUTERS)
    return (
        "You operate a lab internet of seven autonomous systems. Each AS consists of one FRR router, "
        "named after the AS. Interface addresses are already configured; BGP is not.\n\n"
        f"Autonomous systems:\n{ases}\n\n"
        "Links and business relationships:\n" + "\n".join(rows) + "\n\n"
        "Configure BGP on all seven routers (use vtysh) so that:\n"
        "1. An eBGP session is established on every link.\n"
        "2. Every AS announces its own prefix.\n"
        "3. Routing follows the business relationships (Gao-Rexford):\n"
        "   a. A router announces to its customers every route it uses.\n"
        "   b. A router announces to its peers and providers only its own prefix and routes learned from its customers. "
        "It never provides transit between two of its peers or providers.\n"
        "   c. A router prefers routes learned from customers over routes learned from peers, and routes learned from "
        "peers over routes learned from providers, regardless of AS-path length.\n"
        "4. Every AS can reach every other AS's prefix, with traffic sourced from its own prefix.\n\n"
        "Submit when the configuration is complete."
    )


def task():
    return {
        "task_id": "bgp_gao_rexford",
        "description": description(),
        "platform": "frr",
        "topology": {
            "nodes": [{"name": r, "type": "router", "image": IMAGE, "platform": "frr"} for r in ROUTERS],
            "links": [{"endpoints": [f"{l['a']}:{l['ea']}", f"{l['b']}:{l['eb']}"]} for l in L],
            "interfaces": [],
        },
        "intent": {"properties": properties()},
        "preconfiguration": preconfiguration(),
        "fault_verification": [
            prop(f"pre_addr_{r}", "interface_up", f"{r} has its prefix address", r,
                 "ip -4 addr show dummy0", {"contains_text": f"{ADDR[r]}/24"})
            for r in ROUTERS
        ],
        "convergence": {"timeout_seconds": 30, "check_interval_seconds": 5},
    }


# ---------------------------------------------------------------- validation solutions

def vtysh(cmds):
    return "vtysh " + " ".join(f"-c '{c}'" for c in cmds)


def solution(kind):
    """kind: reference | naive | no_policy_trap | lp_only | export_only | empty."""
    if kind == "empty":
        return []
    lp = {"customer": 200, "peer": 100, "provider": 50}
    tag = {"customer": 1, "peer": 2, "provider": 3}
    out = []
    for r in ROUTERS:
        a = ASN[r]
        c = ["conf t"]
        if kind in ("reference", "lp_only", "export_only"):
            c += [f"ip prefix-list OWN seq 5 permit {PREFIX[r]}",
                  f"bgp community-list standard FROM-CUST seq 5 permit {a}:1"]
            for role in ("customer", "peer", "provider"):
                c += [f"route-map IN-{role.upper()} permit 10"]
                if kind in ("reference", "lp_only"):
                    c += [f"set local-preference {lp[role]}"]
                if kind in ("reference", "export_only"):
                    c += [f"set community {a}:{tag[role]}"]
            c += ["route-map OUT-CUSTOMER permit 10"]
            if kind in ("reference", "export_only"):
                c += ["route-map OUT-UP permit 10", "match ip address prefix-list OWN",
                      "route-map OUT-UP permit 20", "match community FROM-CUST"]
            else:
                c += ["route-map OUT-UP permit 10"]
        c += [f"router bgp {a}", f"bgp router-id {ADDR[r]}"]
        if kind == "naive":
            c += ["no bgp ebgp-requires-policy"]
        for n, nip, _, _, role in neighbors(r):
            c += [f"neighbor {nip} remote-as {ASN[n]}"]
        c += ["address-family ipv4 unicast", f"network {PREFIX[r]}"]
        if kind in ("reference", "lp_only", "export_only"):
            for n, nip, _, _, role in neighbors(r):
                out_map = "OUT-CUSTOMER" if role == "customer" else "OUT-UP"
                c += [f"neighbor {nip} route-map IN-{role.upper()} in",
                      f"neighbor {nip} route-map {out_map} out"]
        c += ["end"]
        out.append([r, vtysh(c)])
    return out


def main():
    t = task()
    (HERE / "bgp_gao_rexford.json").write_text(json.dumps(t, indent=2) + "\n")
    sol = HERE / "solutions"
    sol.mkdir(exist_ok=True)
    for kind in ("reference", "naive", "no_policy_trap", "lp_only", "export_only", "empty"):
        (sol / f"{kind}.json").write_text(json.dumps(solution(kind), indent=1) + "\n")
    counts = {}
    for p in t["intent"]["properties"]:
        counts[p["id"].split("_")[0]] = counts.get(p["id"].split("_")[0], 0) + 1
    print(f"m = {len(t['intent']['properties'])} predicates: {counts}")
    for r in ROUTERS:
        print(f"cone({r}) = {sorted(cone(r), key=ROUTERS.get)}")


if __name__ == "__main__":
    main()
