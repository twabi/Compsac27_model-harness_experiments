"""Check every numeric cell of the manuscript's Table II from integer pass counts."""

import csv
import re
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
OUT = PAPER / "tables"
NAMES = {
    "Qwen4-35B-A3B": "Qwen4-35B",
    "Gemma-4-26B-A4B": "Gemma-4-26B",
    "DeepSeek-V4.1-Flash": "DeepSeek-V4.1",
    "Kimi-K3.2-Flash": "Kimi-K3.2",
}
COLUMNS = [
    "H0_pct",
    "HF_pct",
    "change_pp",
    "H0_exact",
    "HF_exact",
    "exact_change_pp",
    "min_change_pp",
    "W1",
    "gap",
    "wins",
    "ties",
    "losses",
]


def compute(arms):
    x, y = arms["H0"], arms["HF"]
    if len(x) != 20 or x.keys() != y.keys():
        raise ValueError("Expected 20 matched blocks")
    a, b = list(x.values()), list(y.values())
    # Each empirical CDF step has width 1/45 and each run has weight 1/20.
    diff = [sum(i <= k for i in a) - sum(i <= k for i in b) for k in range(45)]
    distance = Fraction(sum(map(abs, diff)), 900)
    change = Fraction(sum(b) - sum(a), 900)
    kind = (
        "null"
        if distance == 0
        else (
            "positive"
            if distance == change
            else "negative" if distance == -change else "mixed"
        )
    )
    if kind == "positive":
        group = "G1"
    elif distance < Fraction(2, 100) and a.count(45) == b.count(45):
        group = "G2"
    elif Fraction(2, 100) <= distance <= Fraction(15, 100):
        group = "G3"
    elif distance > Fraction(15, 100) and change < Fraction(-15, 100):
        group = "G4"
    else:
        raise ValueError("Not covered by the observed regimes")
    vals = [
        Fraction(sum(a), 9),
        Fraction(sum(b), 9),
        100 * change,
        Fraction(a.count(45), 20),
        Fraction(b.count(45), 20),
        5 * (b.count(45) - a.count(45)),
        Fraction(100 * (min(b) - min(a)), 45),
        distance,
        distance - abs(change),
        sum(y[k] > x[k] for k in x),
        sum(y[k] == x[k] for k in x),
        sum(y[k] < x[k] for k in x),
    ]
    return group, kind, vals


def main():
    cells = defaultdict(lambda: defaultdict(dict))
    with (OUT / "episodes.csv").open() as f:
        for r in csv.DictReader(f):
            if r["cohort"] == "paired":
                name = NAMES.get(r["model"], r["model"])
                cells[name][r["arm"]][r["block"]] = int(r["score"])
    computed = {m: compute(v) for m, v in cells.items()}
    groups = defaultdict(list)
    out = []
    for line in (PAPER / "table2.tex").read_text().splitlines():
        if match := re.search(r"\\textbf\{(G[1-4]):", line):
            current = match[1]
        if not line.startswith("  & "):
            continue
        clean = line.replace(r"\emph{", "").replace("}", "").replace("$", "")
        fields = [s.strip() for s in clean.rstrip("\\").split("&")]
        name = fields[1]
        if "Group Mean" in name:
            if current not in name:
                raise ValueError(name)
            vals = [
                None if j == 6 else Fraction(sum(col), len(col)) if j < 9 else sum(col)
                for j, col in enumerate(zip(*groups[current], strict=True))
            ]
        else:
            group, kind, vals = computed.pop(name)
            if group != current or fields[11] != kind:
                raise ValueError((name, group, kind))
            groups[current].append(vals)
        printed = fields[2:11] + [s.strip() for s in fields[12].split("/")]
        for key, exact, text in zip(COLUMNS, vals, printed, strict=True):
            if exact is None and text == "--":
                continue
            precision = len(text.partition(".")[2])
            if abs(Fraction(text) - exact) > Fraction(1, 2 * 10**precision):
                raise ValueError((name, key, text, exact))
        out.append([current, name, fields[11], *printed])
    if len(out) != 15 or computed:
        raise ValueError("Table II row mismatch")
    with (OUT / "table2.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["regime", "model", "effect_type", *COLUMNS])
        writer.writerows(out)
    print("Table II matches the 440 paired runs at the displayed precision.")


if __name__ == "__main__":
    main()
