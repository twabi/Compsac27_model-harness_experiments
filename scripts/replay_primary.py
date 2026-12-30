"""Recreate the original Study A report with the published exports and no private ledger."""

import json
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmark/scripts"))
from a_analysis import analyze

SOURCE = ROOT / "results/study_a"


def replay(db):
    # Only the fields consumed by a_analysis.analyze. No API requests or responses.
    db.executescript("""
        CREATE TABLE manifest(data TEXT);
        CREATE TABLE attempts(id INTEGER PRIMARY KEY, job TEXT UNIQUE, status TEXT,
                              clean INTEGER, pending REAL, version TEXT, score INTEGER);
        CREATE TABLE events(attempt INTEGER, data TEXT);
    """)
    rows = []
    for file in sorted((SOURCE / "runs/bgp_gao_rexford").glob("*.json")):
        run = json.loads(file.read_bytes())
        if run["status"] != "complete":
            continue
        a, m = run["assignment"], run["metrics"]
        rows.append(a)
        db.execute(
            "INSERT INTO attempts VALUES(?,?,?,?,?,?,?)",
            (
                run["attempt"],
                a["id"],
                run["status"],
                m["clean_teardown"],
                m["pending_usd"],
                a["version"],
                run["scoring"]["score"],
            ),
        )
        event = {"audit": run["audit"], "served_fingerprints": m["served_fingerprints"]}
        db.execute(
            "INSERT INTO events VALUES(?,?)", (run["attempt"], json.dumps(event))
        )
    if sorted(r["order"] for r in rows) != list(range(1, 1041)):
        raise ValueError("Incomplete or duplicate Study A assignments")
    # Bootstrap samples index the original randomized schedule, not filename order.
    manifest = {
        "rows": sorted(rows, key=lambda row: row["order"]),
        "policy": {
            "p_star": 0.80,
            "margin": 0.05,
            "bootstrap_seed": 20261225,
            "replicates": 10000,
        },
    }
    db.execute("INSERT INTO manifest VALUES(?)", (json.dumps(manifest),))
    return analyze(db)


if __name__ == "__main__":
    with sqlite3.connect(":memory:") as db:
        report = replay(db)
    baseline = json.loads((SOURCE / "primary_analysis.json").read_bytes())
    if report != baseline:
        changed = [
            (model, key)
            for model, d in report.items()
            for key in d
            if d[key] != baseline.get(model, {}).get(key)
        ]
        raise ValueError(f"Study A report drift: {changed}")
    print("Study A primary report matches the released JSON.")
