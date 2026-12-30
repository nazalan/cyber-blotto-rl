"""Check released held-out point estimates without third-party dependencies."""

import csv
import gzip
import math
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path
from statistics import mean

path = Path(__file__).parent / "results" / "primary_daily.csv.gz"
cells = defaultdict(dict)
dates = {date(2026, 5, 1) + timedelta(days=i) for i in range(240)}

with gzip.open(path, "rt", newline="") as src:
    for row in csv.DictReader(src):
        cell = (row["regime"], int(row["budget_d"]))
        key = (date.fromisoformat(row["date"]), int(row["seed"]))
        cost = float(row["defender_cost"])
        expected = float(row["gross_loss"]) + 0.05 * float(row["defender_turnover"])
        assert math.isclose(cost, expected, abs_tol=1e-12, rel_tol=0), row
        assert key not in cells[cell], (cell, key)
        cells[cell][key] = cost

assert set(cells) == {("R0", 20), ("R2", 20), ("R2", 35)}
baseline = cells[("R0", 20)]
seeds = {seed for _, seed in baseline}
assert len(seeds) == 20
assert set(baseline) == {(day, seed) for day in dates for seed in seeds}

for budget, expected in [(35, -0.019687606393988113), (20, 0.14973069180056642)]:
    hidden = cells[("R2", budget)]
    assert hidden.keys() == baseline.keys()
    delta = mean(hidden[key] - baseline[key] for key in baseline)
    assert math.isclose(delta, expected, abs_tol=1e-12, rel_tol=0), (budget, delta)
    print(f"R2 budget {budget} - R0 budget 20: {delta:+.9f}")

print("OK: 14,400 daily records, complete matched cells and point estimates.")
