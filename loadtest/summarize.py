"""Turn Locust CSV output into one Markdown table."""

import csv
import os
import sys
from pathlib import Path

out = Path(sys.argv[1])
levels = sys.argv[2:]
cpu = os.cpu_count()

rows = [
    f"Closed loop (each user sends the next request as soon as the last returns), "
    f"one API container, one machine with {cpu} vCPUs shared by the API, Qdrant and Locust.",
    "",
    "| Concurrent users | Endpoint | Requests/s | p50 ms | p95 ms | p99 ms | Shed (503) | "
    "Server compute p50 / p95 ms |",
    "|---|---|---|---|---|---|---|---|",
]
for users in levels:
    stats = {r["Name"]: r for r in csv.DictReader(open(out / f"u{users}_stats.csv"))}
    fails = {}
    fpath = out / f"u{users}_failures.csv"
    if fpath.exists():
        for r in csv.DictReader(open(fpath)):
            fails[r["Name"]] = fails.get(r["Name"], 0) + int(r["Occurrences"])
    for name, compute in [("/search", "/search compute"), ("/ask", "/ask retrieval compute")]:
        s = stats.get(name)
        if not s:
            continue
        n = int(s["Request Count"]) + int(s["Failure Count"]) or 1
        shed = fails.get(name, 0) / n
        c = stats.get(compute, {})
        rows.append(
            f"| {users} | `{name}` | {float(s['Requests/s']):.1f} | {s['50%']} | {s['95%']} "
            f"| {s['99%']} | {shed:.1%} | {c.get('50%', '-')} / {c.get('95%', '-')} |"
        )
print("\n".join(rows))
