"""Rebuild the survey comparison and annual scenario contrasts from aggregates."""

from collections import defaultdict
import csv
from decimal import Decimal as D
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import sys


HISTORICAL = ("survey", "price_reference", "capped_reference", "uncapped_gemma", "archived_gemma")
FIXED = "S0_fixed_2025"


def rows(root, name):
    with (root / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def check(left, right):
    assert abs(D(left) - D(str(right))) <= D("1e-7"), (left, right)


def replay(root, receipt_name="receipt.json"):
    data = json.loads((root / receipt_name).read_text(encoding="utf-8"))
    assert data["model_calls"] == 0 and data["ce_2026_holdout_read"] is False
    for filename, digest in data["output_sha256"].items():
        assert sha256((root / filename).read_bytes()).hexdigest() == digest

    survey = rows(root, "h1-by-cell-quarter.csv")
    cells = {(r["quarter"], r["region"], r["age"]): r for r in survey}
    factors = rows(root, "anchor-scales.csv")
    assert len(survey) == len(cells) == 48 and len(factors) == 24
    assert len({(r["region"], r["age"]) for r in factors}) == 24
    assert sum(int(r["sample_households"]) for r in factors) == 500
    totals = {method: sum(D(r[method]) * D(r["target_weight"]) for r in survey) for method in HISTORICAL}
    categories = rows(root, "h1-by-category.csv")
    assert len({r["category"] for r in categories}) == len(categories) == 8
    for method, total in totals.items():
        check(total, data["matched_h1_usd"][method])
        check(total, sum(D(r[method]) for r in categories))
    changes = (totals["price_reference"] - totals["survey"], totals["uncapped_gemma"] - totals["price_reference"],
               totals["archived_gemma"] - totals["uncapped_gemma"])
    for name, value in zip(("reference_gap", "gemma_adjustment", "gemma_cap"), changes, strict=True):
        check(value, data["matched_h1_change_usd"][name])
    for factor in factors:
        cell = [cells[q, factor["region"], factor["age"]] for q in ("2025 Q1", "2025 Q2")]
        assert all(r["sample_households"] == factor["sample_households"] for r in cell)
        assert all(r["target_weight"] == factor["target_weight"] for r in cell)
        observed, gemma = (sum(D(r[k]) for r in cell) for k in ("survey", "archived_gemma"))
        check(observed / gemma, factor["region_age_scale"])
        check(totals["survey"] / totals["archived_gemma"], factor["national_scale"])
        assert D(factor["original"]) == 1

    forecasts = rows(root, "quarterly-replay.csv")
    identity = ("member", "scale", "arm", "scenario")

    def key(row):
        return tuple(row[k] for k in identity)

    lookup = {(*key(r), r["quarter"]): r for r in forecasts}
    assert len(forecasts) == len(lookup) == 2400
    annual = defaultdict(D)
    annual_quarters = defaultdict(set)
    for (*base, scenario, quarter), r in lookup.items():
        fixed = D(lookup[*base, FIXED, quarter]["spending_usd"])
        total = D(r["spending_usd"])
        check(fixed, r["fixed_age_spending_usd"])
        check(total - fixed, r["difference_usd"])
        if quarter[:4] == "2030":
            annual[*base, scenario] += total
            annual_quarters[*base, scenario].add(quarter)
    terminal = rows(root, "spending-2030.csv")
    assert len(terminal) == len({key(r) for r in terminal}) == len(annual) == 120
    assert all(len(periods) == 4 for periods in annual_quarters.values())
    effects = defaultdict(list)
    for r in terminal:
        *base, scenario = key(r)
        total, fixed = annual[*base, scenario], annual[*base, FIXED]
        check(total, r["spending_usd"])
        check(fixed, r["fixed_age_spending_usd"])
        check(total - fixed, r["difference_usd"])
        check(100 * (total / fixed - 1), r["difference_pct"])
        if scenario == "S10_pp_by_2030" and r["arm"] == "saved_adjustments":
            effects[r["scale"]].append(float(total - fixed))
    assert set(effects) == set(data["scale_order"]) and all(len(v) == 5 for v in effects.values())
    limits = rows(root, "cap-binding.csv")
    limit_keys = {(r["member"], r["scale"], r["arm"]) for r in limits}
    assert len(limits) == len(limit_keys) == 30 and limit_keys == {k[:3] for k in annual}
    assert all(0 <= int(r["caps"]) <= int(r["decisions"]) == 10000 for r in limits)
    assert sum(int(r["decisions"]) for r in limits) == data["deterministic_replay_rows"]
    return dict(historical_cells=len(cells), scales_checked=len(factors), paired_quarters=len(lookup),
                annual_comparisons=len(terminal), budget_check_rows=len(limits),
                h1_survey_usd=round(float(totals["survey"]), 2), h1_model_usd=round(float(totals["archived_gemma"]), 2),
                plus_10_annual_gap_usd={name: [round(x, 2) for x in (min(v), median(v), max(v))]
                                        for name, v in effects.items()})


if __name__ == "__main__":
    print(json.dumps(replay(Path(sys.argv[1])), indent=2))
