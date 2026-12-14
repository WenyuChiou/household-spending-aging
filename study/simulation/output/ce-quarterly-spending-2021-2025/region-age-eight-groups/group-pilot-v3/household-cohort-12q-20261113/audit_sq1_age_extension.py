"""Check real BLS intake and scoring coverage before any age-cohort expansion."""
import argparse
import csv
import json
import platform
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

from unittest.mock import patch

from prepare import amounts, ce, profile
from sample_warmup_cohort import INCOME_FIELDS, START, cents
from score_warmup import survey

ROOT = Path(__file__).resolve().parent
AGES = ("Under 35", "35-44", "55-64")
REGIONS = tuple(ce.REGIONS.values())
EXPECTED = {(region, age) for region in REGIONS for age in AGES}
QUARTERS = [ce.quarter(q) for q in range(2021 * 4, 2025 * 4 + 2)]
SCORED = QUARTERS[-10:]


def classify(row):
    age = ce.number(row, "AGE_REF")
    region = row["REGION"].strip()
    if age is None or age < 0 or region not in ("1", "2", "3", "4"):
        return None
    for low, high, label in ((0, 34, AGES[0]), (35, 44, AGES[1]), (55, 64, AGES[2])):
        if low <= age <= high:
            return int(region), label
    return None


def intake(path):
    digest = ce.hash_file(path)
    if digest != ce.PINS[19]:
        raise ValueError("Unexpected BLS CE 2019 archive")
    observed, eligible = defaultdict(dict), defaultdict(dict)
    with ZipFile(path) as archive:
        january = [r for r in ce.records(archive, "intrvw19/fmli201.csv")
                   if int(r["QINTRVYR"]) == 2020 and int(r["QINTRVMO"]) == 1 and classify(r)]
        dates = {r["NEWID"]: 2020 * 12 for r in january}
        if len(dates) != len(january):
            raise ValueError("Duplicate January interviews")
        values_by_quarter, present, _ = ce.grocery_records(
            archive, "intrvw19/mtbi201.csv", dates, dates)
        for row in january:
            ident = row["CUID"]
            region, age = classify(row)
            group = ce.REGIONS[region], age
            key = row["NEWID"], START
            values = amounts(row, "PQ", values_by_quarter.get(key, (0, 0)), key in present)
            weight = ce.number(row, "FINLWT21")
            if values is None or weight is None or weight <= 0:
                continue
            if ident in observed[group]:
                raise ValueError(f"Duplicate consumer unit in {group}")
            observed[group][ident] = weight, values
            candidate = profile(row, values, weight)
            if candidate is None or candidate["earners"] is None:
                continue
            eligible[group][ident] = {
                "reference_person_age": int(ce.number(row, "AGE_REF")),
                "household_size": candidate["people"],
                "earners": int(candidate["earners"]),
                "housing_tenure": candidate["housing_tenure"],
                "owned_vehicles": candidate["owned_vehicles"],
                "pretax_income_past_12_months_usd": cents(ce.number(row, "FINCBTXM")),
                **{field: None if (value := ce.number(row, code)) is None else cents(value)
                   for field, code in INCOME_FIELDS.items()},
                "pretax_income_bls_flag": row["FINCB_XM"].strip(),
            }
    return observed, eligible, digest


def run(out):
    observed, eligible, digest = intake(ROOT / "historic-ce-archives" / "ce19.zip")
    # Keep the original CE parsing, exclusions, grocery definition and weight.
    # The model and its imports are not used to generate any decisions.
    with patch.object(ce, "register_group", classify):
        truth, source_hashes = survey(ROOT / "source", QUARTERS)
    audit = []
    for region in REGIONS:
        for age in AGES:
            group = region, age
            counts = {q: len(truth[group, q]) for q in QUARTERS}
            eligible_count = len(eligible[group])
            audit.append(dict(
                region=region, age_group=age, jan_2020_complete_spending=len(observed[group]),
                jan_2020_eligible_profiles=eligible_count, initial_quota=25,
                scores_available=sum(counts[q] > 0 for q in SCORED),
                score_quarters=len(SCORED), min_score_bls_cus=min(counts[q] for q in SCORED),
                max_score_bls_cus=max(counts[q] for q in SCORED),
                min_plot_bls_cus=min(counts.values()),
                bls_q4_2022_cus=counts["2022 Q4"],
                meets_initial_quota=eligible_count >= 25,
            ))
    out.mkdir()
    with (out / "data-coverage.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(audit[0]))
        writer.writeheader()
        writer.writerows(audit)
    ready = all(r["meets_initial_quota"] and r["scores_available"] == r["score_quarters"]
                and r["min_plot_bls_cus"] > 0 for r in audit)
    receipt = dict(python=platform.python_version(), source_2019_sha256=digest,
                   evaluation_sha256=source_hashes, ready_with_original_window=ready,
                   code_sha256=ce.hash_file(Path(__file__)),
                   coverage_sha256=ce.hash_file(out / "data-coverage.csv"),
                   groups=len(audit), quarterly_truth_cells=len(audit)*len(QUARTERS),
                   missing_quota_groups=[r for r in audit if not r["meets_initial_quota"]],
                   model_calls=0, accessed_2026=False)
    with (out / "receipt.json").open("x", encoding="utf-8") as stream:
        json.dump(receipt, stream, indent=2)
    for row in audit:
        print(row)
    print(json.dumps(receipt))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    run(parser.parse_args().out)
