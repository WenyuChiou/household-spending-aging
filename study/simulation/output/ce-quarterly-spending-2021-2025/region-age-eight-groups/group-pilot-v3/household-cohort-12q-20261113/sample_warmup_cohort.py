"""Prepare the eight BLS starting groups and their four-quarter warm-up schedule."""
import argparse
from collections import Counter, defaultdict
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

sys.dont_write_bytecode = True
from prepare import KEYS, REGIONS, SEED, amounts, ce, profile, weighted_stats, write

START = 2019 * 4 + 3
WARMUP_END = 2020 * 4 + 3
END = 2025 * 4 + 3
PER_GROUP = 25
INCOME_FIELDS = {
    "wages_salary_past_12_months_usd": "FSALARYM",
    "social_security_or_railroad_past_12_months_usd": "FRRETIRM",
    "other_pension_past_12_months_usd": "RETSURVM",
    "ssi_past_12_months_usd": "FSSIXM",
    "self_employment_past_12_months_usd": "FSMPFRXM",
}


def cents(value):
    return Decimal(str(value)).quantize(Decimal(".01"), rounding=ROUND_HALF_UP)


def collect(archive_path):
    digest = ce.hash_file(archive_path)
    if digest != ce.PINS[19]:
        raise ValueError("The 2019 Interview archive does not match its verified SHA-256.")
    survey, pools = defaultdict(dict), defaultdict(dict)
    with ZipFile(archive_path) as archive:
        member = "intrvw19/fmli201.csv"
        rows = [row for row in ce.records(archive, member)
                if int(row["QINTRVYR"]) == 2020 and int(row["QINTRVMO"]) == 1
                and ce.register_group(row) is not None]
        dates = {row["NEWID"]: 2020 * 12 for row in rows}
        assert len(dates) == len(rows)
        groceries, present, _ = ce.grocery_records(archive, "intrvw19/mtbi201.csv", dates, dates)
        for row in rows:
            key = row["NEWID"], START
            values = amounts(row, "PQ", groceries.get(key, (0, 0)), key in present)
            weight = ce.number(row, "FINLWT21")
            if values is None or weight is None or weight <= 0:
                continue
            region, age = ce.register_group(row)
            group = ce.REGIONS[region], age
            identifier = row["CUID"]
            assert identifier not in survey[group]
            survey[group][identifier] = (weight, values)
            candidate = profile(row, values, weight)
            if candidate is None or candidate["earners"] is None:
                continue
            pools[group][identifier] = {
                "reference_person_age": int(ce.number(row, "AGE_REF")),
                "household_size": candidate["people"],
                "earners": int(candidate["earners"]),
                "housing_tenure": candidate["housing_tenure"],
                "owned_vehicles": candidate["owned_vehicles"],
                "pretax_income_past_12_months_usd": cents(ce.number(row, "FINCBTXM")),
                **{name: None if (value := ce.number(row, code)) is None else cents(value)
                   for name, code in INCOME_FIELDS.items()},
                "pretax_income_bls_flag": row["FINCB_XM"].strip(),
            }
    assert len(survey) == len(pools) == 8
    return survey, pools, digest


def shared_spending(records):
    weights, values = zip(*records.values(), strict=True)
    weights, values = np.array(weights), np.array(values)
    total = cents(weighted_stats(values[:, -1], weights)[1])
    means = np.average(values[:, :-1], axis=0, weights=weights)
    proportions = means / sum(means)
    spending = [cents(total * Decimal(str(share))) for share in proportions]
    spending[-1] += total - sum(spending)
    assert len(spending) == 8 and min(spending) >= 0 and sum(spending) == total
    return dict(zip(KEYS, spending, strict=True)), total


def sample(survey, pools):
    rng = np.random.default_rng(SEED)
    households, groups = [], []
    used = set()
    for region in REGIONS:
        for age in ce.AGES:
            group = region, age
            population, candidates = survey[group], pools[group]
            ids = sorted(candidates)
            weights = np.array([population[identifier][0] for identifier in ids])
            picks = rng.choice(len(ids), size=PER_GROUP, replace=False, p=weights / weights.sum())
            spending, total = shared_spending(population)
            profiles = []
            for number, pick in enumerate(picks, 1):
                identifier = ids[pick]
                assert identifier not in used
                used.add(identifier)
                profiles.append({
                    "sample_id": f"{region}-{age}-{number:02d}",
                    "region": region,
                    "age_group": age,
                    **candidates[identifier],
                })
            households.extend(profiles)
            tenure = Counter(row["housing_tenure"] for row in profiles)
            incomes = sorted(row["pretax_income_past_12_months_usd"] for row in profiles)
            groups.append({
                "region": region, "age_group": age, "observed_cus": len(population),
                "eligible_cus": len(candidates), "sampled_cus": len(profiles),
                **spending, "total": total,
                "owner_with_mortgage": tenure["owner with mortgage"],
                "owner_without_mortgage": tenure["owner without mortgage"],
                "renters": tenure["renter"],
                "other_tenure": len(profiles) - sum(tenure[x] for x in
                    ("owner with mortgage", "owner without mortgage", "renter")),
                "one_person": sum(row["household_size"] == 1 for row in profiles),
                "no_vehicle": sum(row["owned_vehicles"] == 0 for row in profiles),
                "with_wages": sum((row["wages_salary_past_12_months_usd"] or 0) > 0 for row in profiles),
                "with_social_security_or_railroad": sum(
                    (row["social_security_or_railroad_past_12_months_usd"] or 0) > 0 for row in profiles),
                "pretax_income_median_usd": incomes[PER_GROUP // 2],
            })
    assert len(households) == len(used) == 200
    return groups, households


def schedule():
    result = []
    for quarter in range(START + 1, END + 1):
        history = [ce.quarter(previous) if previous > START else None
                   for previous in range(quarter - 4, quarter)]
        phase = "warmup" if quarter <= WARMUP_END else "comparison"
        coverage = "shutdown_affected" if quarter in ce.AFFECTED else "ordinary"
        result.append({"quarter": ce.quarter(quarter), "phase": phase,
                       "prior_simulated_spending_quarters_oldest_first": history,
                       "bls_comparison_coverage": coverage if phase == "comparison" else None})
    assert [sum(item is not None for item in row["prior_simulated_spending_quarters_oldest_first"])
            for row in result[:5]] == [0, 1, 2, 3, 4]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    survey, pools, digest = collect(args.archive)
    groups, households = sample(survey, pools)
    timeline = schedule()
    args.output.mkdir()
    ce.write_csv(args.output / "group-starts-and-profile-summary.csv", groups)
    ce.write_csv(args.output / "sampled-households.csv", households)
    write(args.output / "quarterly-history-schedule.json", timeline)
    write(args.output / "sampling-receipt.json", {
        "archive_sha256": digest, "archive": str(args.archive.resolve()),
        "members": ["intrvw19/fmli201.csv", "intrvw19/mtbi201.csv"],
        "start_quarter": ce.quarter(START), "seed": SEED,
        "selection": "FINLWT21 proportional, without replacement within each region and age group",
        "n_households": len(households), "n_groups": len(groups), "n_per_group": PER_GROUP,
        "warmup_quarters": 4, "comparison_quarters": 20, "model_calls": 0,
    })
    for row in groups:
        print(row["region"], row["age_group"], row["sampled_cus"], "/", row["eligible_cus"],
              f"start=USD {row['total']}", flush=True)
    print("200 distinct BLS profiles; eight shared starting vectors; four warm-up and twenty comparison quarters.", flush=True)


if __name__ == "__main__":
    main()
