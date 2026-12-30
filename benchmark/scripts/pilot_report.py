"""Read a consistent snapshot of the pilot without locking out the launcher."""
import json
import sqlite3
from collections import defaultdict
from statistics import mean, median, quantiles

from harness_audit import rescore
from pilot import LEDGER
from smoke_bgp import PRICES

CACHE = {"qwen": 0.0015, "deepseek": 0.001, "mistralai": 0.0125, "ibm-granite": 0.015, "z-ai": 0.22}


def summarize(db):
    db.row_factory = sqlite3.Row
    manifest = json.loads(db.execute("SELECT data FROM manifest").fetchone()[0])
    assignments = {r["id"]: r for r in manifest["rows"]}
    seen = set()
    for attempt in db.execute("SELECT * FROM attempts ORDER BY id"):
        row = assignments[attempt["job"]]
        model = row["model"]
        key = model.split("/")[0]
        prompt = cached = output = reasoning = calls = batches = refused = 0
        billed = 0
        checks = None
        stamps = set()
        for stamp, data in db.execute(
            "SELECT at,data FROM events WHERE attempt=? ORDER BY rowid", (attempt["id"],)
        ):
            event = json.loads(data)
            at = stamp
            if "response" in event:
                r = event["response"]
                u = r["usage"]
                calls += 1
                prompt += u["prompt_tokens"]
                cached += (u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
                output += u["completion_tokens"]
                reasoning += (u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
                billed += u["cost"]
                stamps.add(
                    (r["model"], r["provider"], r.get("service_tier"), r.get("system_fingerprint"))
                )
            if "checks" in event:
                checks = event["checks"]
            batches += event.get("dispatch") == "exec_command"
            refused += "refused" in event
        if abs(billed - attempt["billed"]) > 1e-8:
            raise ValueError("Ledger mismatch")
        if attempt["status"] != "complete":
            continue
        if (
            row["id"] in seen
            or not attempt["clean"]
            or attempt["pending"]
            or attempt["version"] != row["version"]
        ):
            raise ValueError("Duplicate, version mismatch or unresolved attempt")
        seen.add(row["id"])
        bits = rescore(checks)
        if (
            bits != {p["property_id"]: p["satisfied"] for p in checks}
            or sum(bits.values()) != attempt["score"]
        ):
            raise ValueError("Score mismatch")
        _, p, o = PRICES[model]
        regular = ((prompt - cached) * p + cached * CACHE[key] + output * o) / 1e6
        yield {
            "model": key,
            "arm": row["arm"],
            "calls": calls,
            "batches": batches,
            "refused": refused,
            "prompt": prompt,
            "cached": cached,
            "output": output,
            "reasoning": reasoning,
            "cost": billed,
            "regular": regular,
            "score": attempt["score"],
            "stop": attempt["stop"],
            "seconds": at - attempt["started"],
            "versions": stamps,
        }


def report():
    db = sqlite3.connect(LEDGER.as_uri() + "?mode=ro", uri=True)
    db.execute("BEGIN")
    groups = defaultdict(list)
    for row in summarize(db):
        groups[row["model"], row["arm"]].append(row)
    print(
        "model arm n score/45 perfect limits calls batches cache% reasoning meanUSD medianUSD p90USD regularUSD seconds fingerprints"
    )
    for (model, arm), rows in sorted(groups.items()):

        def avg(field, rows=rows):
            return mean(r[field] for r in rows)

        costs = [r["cost"] for r in rows]
        print(
            model,
            arm,
            len(rows),
            round(avg("score"), 2),
            sum(r["score"] == 45 for r in rows),
            sum(r["stop"].endswith("limit") for r in rows),
            avg("calls"),
            avg("batches"),
            round(100 * avg("cached") / avg("prompt"), 1),
            round(avg("reasoning")),
            round(mean(costs), 7),
            round(median(costs), 7),
            round(quantiles(costs, n=10, method="inclusive")[-1], 7) if len(rows) > 1 else None,
            round(avg("regular"), 7),
            round(avg("seconds")),
            len(set.union(*(r["versions"] for r in rows))),
        )
    print(
        "Attempts, billed, pending:",
        tuple(db.execute("SELECT count(*),sum(billed),sum(pending) FROM attempts").fetchone()),
    )
    if sum(map(len, groups.values())) == 38:
        for field in ("regular", "seconds"):
            rates = {
                m: mean(r[field] for (model, _), rows in groups.items() if model == m for r in rows)
                for m in CACHE
            }
            a = sum(
                rate * (40 if m in ("z-ai", "ibm-granite") else 320) for m, rate in rates.items()
            )
            b = rates["qwen"] * 360 + rates["deepseek"] * 480
            print(field, "N=20 scenario using mean of H0 and HF per model", "A", a, "B", b)
    db.close()


if __name__ == "__main__":
    report()
