"""Reproduce fourth-quarter growth and central-path annual summaries from the source archive."""

from collections import defaultdict
import argparse
import csv
import json
from math import fsum, isclose
from pathlib import Path
from statistics import median


DATA = Path(__file__).resolve().parents[1] / "data"


def records(data, name):
    with (data / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def three(values):
    return dict(median=median(values), minimum=min(values), maximum=max(values))


def verify_near(a, b):
    if not isclose(a, b, rel_tol=0.0, abs_tol=1e-8):
        raise ValueError(f"Aggregate verification mismatch: {a!r} and {b!r}")


def age_spending(data):
    by_key = defaultdict(list)
    for row in records(data, "five-run-sq2-quarterly-by-seed.csv"):
        if row["region"] != "United States":
            continue
        by_key[int(row["seed"]), row["quarter"][:4], int(row["shift_pp"])].append(row)
    seeds = sorted({seed for seed, _, _ in by_key})
    if len(seeds) != 5:
        raise ValueError("Expected five seeds")
    gaps = defaultdict(list)
    growth = defaultdict(list)
    for seed in seeds:
        for shift in (5, 10, 15):
            early = by_key[seed, "2026", shift]
            late = by_key[seed, "2030", shift]
            if len(early) != 4 or len(late) != 4:
                raise ValueError(f"Expected four quarterly values for {seed} and {shift}")
            old = fsum(float(row["aging_weighted_usd"]) for row in early)
            newer = fsum(float(row["aging_weighted_usd"]) for row in late)
            fixed = fsum(float(row["fixed_weighted_usd"]) for row in late)
            gaps[shift].append(100 * (newer - fixed) / fixed)
            growth[shift].append(100 * (newer / old - 1))
            if shift == 5:
                start = fsum(float(row["fixed_weighted_usd"]) for row in early)
                growth[0].append(100 * (fixed / start - 1))
    reported = records(data, "five-run-annual-national-summary.csv")
    for record in reported:
        shift = int(record["age_shift_pp"])
        summary = three(gaps[shift])
        for got, suffix in zip(("median", "minimum", "maximum"), ("median", "low", "high")):
            verify_near(summary[got], float(record[f"sq2_gap_pct_{suffix}"]))
    return dict(gap_pct={shift: three(values) for shift, values in gaps.items()},
                growth_pct={shift: three(values) for shift, values in growth.items()})


def paired_fuel(data):
    by_key = defaultdict(list)
    for row in records(data, "five-run-sq3-national-market.csv"):
        if row["period"].startswith("2030 "):
            by_key[int(row["seed"]), int(row["age_shift_pp"]), int(row["feedback"])].append(row)
    seeds = sorted({seed for seed, _, _ in by_key})
    if len(seeds) != 5 or len(by_key) != 40:
        raise ValueError("Expected five seeds and eight arms per seed")
    pairs = []
    for seed in seeds:
        def annual(shift, feedback):
            quarter_rows = by_key[seed, shift, feedback]
            if len({item["period"] for item in quarter_rows}) != 4 or len(quarter_rows) != 4:
                raise ValueError(f"Expected four quarterly values for {seed}, {shift}, {feedback}")
            return fsum(float(row["total_usd_per_cu"]) for row in quarter_rows)
        fixed_off, fixed_on = annual(0, 0), annual(0, 1)
        for shift in (0, 5, 10, 15):
            prescribed = 100 * (annual(shift, 0) - fixed_off) / fixed_off
            feedback = 100 * (annual(shift, 1) - fixed_on) / fixed_off
            pairs.append(dict(seed=seed, increase_65_plus_pp=shift, prescribed_gap_pct=prescribed,
                              feedback_gap_pct=feedback, feedback_addition_pp=feedback - prescribed))
    saved = {(int(row["seed"]), int(row["increase_65_plus_pp"])): row
             for row in records(data, "five-run-sq3-paired-table-inputs.csv")}
    for row in pairs:
        ref = saved[row["seed"], row["increase_65_plus_pp"]]
        for col in ("prescribed_gap_pct", "feedback_gap_pct", "feedback_addition_pp"):
            verify_near(row[col], float(ref[col]))
    table = []
    for expected in records(data, "five-run-sq3-table-4.csv"):
        shift = int(expected["increase_65_plus_pp"])
        subset = [row for row in pairs if row["increase_65_plus_pp"] == shift]
        result = dict(increase_65_plus_pp=shift, age_65_plus_share_pct=float(expected["age_65_plus_share_pct"]))
        for col in ("prescribed_gap_pct", "feedback_gap_pct", "feedback_addition_pp"):
            values = [row[col] for row in subset]
            verify_near(median(values), float(expected[col]))
            result[col] = three(values)
        table.append(result)
    return dict(runs=len(seeds), paired_rows=len(pairs), table_4=table)


def q4_growth(data):
    """Calculate same-quarter annual rates before taking medians across seeds."""
    rows = {
        (int(row["seed"]), int(row["quarter"][:4]), int(row["shift_pp"])): row
        for row in records(data, "sq2-quarterly-growth-by-seed.csv")
        if row["region"] == "United States" and row["quarter"].endswith("Q4")
    }
    seeds = sorted({key[0] for key in rows})
    if len(seeds) != 5 or len(rows) != 100:
        raise ValueError("Expected 5 seeds, 4 age mixes, and 5 fourth-quarter values")

    def rate(seed, year, shift):
        row = rows[seed, year, shift]
        if year == 2026:
            previous = row["origin_2025_q4_usd_per_cu"]
        else:
            previous = rows[seed, year - 1, shift]["spending_usd_per_cu"]
        return 100 * (float(row["spending_usd_per_cu"]) / float(previous) - 1)

    return [
        dict(year=year, increase_65_plus_pp=shift,
             growth_pct=three([rate(seed, year, shift) for seed in seeds]))
        for year in range(2026, 2031)
        for shift in (0, 5, 10, 15)
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    args = parser.parse_args()
    extracted = dict(sq2=age_spending(args.data), sq3=paired_fuel(args.data),
                     q4_year_over_year=q4_growth(args.data))
    print(json.dumps(extracted, indent=2))


if __name__ == "__main__":
    main()
