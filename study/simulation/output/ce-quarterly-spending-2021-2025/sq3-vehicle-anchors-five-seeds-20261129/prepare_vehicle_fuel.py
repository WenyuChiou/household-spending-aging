"""Calibrate gasoline participation and conditional use from vehicle counts and BLS CE."""
from collections import defaultdict
import csv
from hashlib import sha256, file_digest
from io import TextIOWrapper
import json
import math
from pathlib import Path
import sys
from zipfile import ZipFile

OUT = Path(__file__).resolve().parent
STUDY = OUT.parent
RUNNER = STUDY / "sq3-gasoline-gemma-v1"
sys.path[:0] = [str(RUNNER), str(STUDY / "sq2-age-composition-v1/forward-2030")]
import extend_spending as ext
from run_sq2 import select_profiles

SEEDS = (42, 1729, 4099, 8191, 16381)
REGIONS = dict(zip("1234", ("Northeast", "Midwest", "South", "West"), strict=True))
UCC = {"470111", "470113"}
TRAIN = [(y, q) for y in range(2021, 2024) for q in range(1, 5)]
CHECK = [(2024, q) for q in range(1, 5)] + [(2025, 1), (2025, 2)]
AUDIT = STUDY / "sq3-gasoline-alignment-v1/receipt.json"
MONTHLY_PRICE = STUDY / "sq3-gasoline-dynamic-pilot-v1/outputs/ce-gasoline-by-region-age.csv"
SUPPLY = STUDY / "sq3-gasoline-supply-response-v1/outputs/receipt.json"
FIXED = ext.rule.FIXED


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def write_json(name, value):
    path = OUT / name
    tmp = path.with_suffix(path.suffix + ".pending")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_rows(path, records):
    tmp = path.with_suffix(path.suffix + ".pending")
    with tmp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    tmp.replace(path)


def quarter_name(year, quarter):
    return f"{year} Q{quarter}"


def vehicle_band(vehicles):
    return min(2, int(vehicles))


def age_band(age):
    return "65+" if int(age) >= 65 else "Under 65"


def zip_rows(archive, name):
    with archive.open(name) as stream, TextIOWrapper(stream, encoding="utf-8-sig", newline="") as decoded:
        yield from csv.DictReader(decoded)


def market_prices(pins):
    assert sha(MONTHLY_PRICE) == pins[MONTHLY_PRICE.relative_to(STUDY).as_posix()]
    result = {}
    for row in rows(MONTHLY_PRICE):
        if row["row_type"] != "historical_survey":
            continue
        year, quarter = int(row["quarter"][:4]), int(row["quarter"][-1])
        if (year, quarter) not in TRAIN + CHECK:
            continue
        key = (year, quarter, row["region"])
        current = tuple(float(row[f"derived_regional_retail_usd_per_gal_m{n}"]) for n in range(1, 4))
        assert all(x > 0 for x in current)
        assert result.setdefault(key, current) == current
    assert len(result) == len(TRAIN + CHECK) * 4
    return result


def sources(pins):
    archive_info = load(AUDIT)
    assert set(archive_info["ce_uccs"]) == UCC
    monthly = market_prices(pins)
    zip_receipts = {}
    by_quarter = {}
    for year in range(2021, 2026):
        source = archive_info["ce_archives"][str(year)]
        path = Path(source["path"])
        assert sha(path) == source["sha256"]
        zip_receipts[str(year)] = source
        with ZipFile(path) as archive:
            names = {Path(name).name.lower(): name for name in archive.namelist()}
            for _, quarter in (k for k in TRAIN + CHECK if k[0] == year):
                int_year, int_month = (year, quarter * 3 + 1) if quarter < 4 else (year + 1, 1)
                assert int_year <= 2025
                suffix = f"{int_year % 100:02d}{(int_month - 1) // 3 + 1}"
                fmli = next(names[k] for k in (f"fmli{suffix}.csv", f"fmli{suffix}x.csv") if k in names)
                mtbi = names["mtbi" + Path(fmli).name.lower()[4:]]
                eligible = {}
                for row in zip_rows(archive, fmli):
                    if (int(row["QINTRVYR"]), int(row["QINTRVMO"])) != (int_year, int_month):
                        continue
                    weight, age = float(row["FINLWT21"] or 0), int(row["AGE_REF"] or 0)
                    region = REGIONS.get(row["REGION"].strip())
                    vehicles = row["VEHQ"].strip()
                    if not (math.isfinite(weight) and weight > 0 and age > 0 and region
                            and vehicles and float(vehicles) >= 0):
                        continue
                    assert row["NEWID"] not in eligible
                    eligible[row["NEWID"]] = (weight, age_band(age), vehicle_band(float(vehicles)), region)
                dollars = defaultdict(float)
                gallons = defaultdict(float)
                months = tuple(range(quarter * 3 - 2, quarter * 3 + 1))
                seen = set()
                for row in zip_rows(archive, mtbi):
                    ident = row["NEWID"]
                    if ident not in eligible or row["UCC"] not in UCC or int(row["REF_YR"]) != year:
                        continue
                    month = int(row["REF_MO"])
                    if month in months:
                        amount = float(row["COST"])
                        region = eligible[ident][3]
                        price = monthly[year, quarter, region][months.index(month)]
                        dollars[ident] += amount
                        gallons[ident] += amount / price
                        seen.add(month)
                assert seen == set(months) and eligible
                by_quarter[year, quarter] = [
                    (group, count, weight, dollars[ident] > 0,
                     max(0.0, gallons[ident]) if dollars[ident] > 0 else 0.0)
                    for ident, (weight, group, count, _region) in eligible.items()
                ]
    assert set(by_quarter) == set(TRAIN + CHECK)
    return by_quarter, zip_receipts


def empirical_summary(values):
    total_weight = math.fsum(w for w, _, _ in values)
    pos_weight = math.fsum(w for w, positive, _ in values if positive)
    volume = math.fsum(w * g for w, _, g in values)
    return {
        "n": len(values),
        "positive_n": sum(positive for _, positive, _ in values),
        "weight": total_weight,
        "probability": pos_weight / total_weight,
        "positive_gallons": volume / pos_weight if pos_weight else 0.0,
        "mean_gallons": volume / total_weight,
    }


def bin_calibration(observations):
    vehicle = defaultdict(list)
    blind = defaultdict(list)
    held = defaultdict(list)
    for year, quarter in TRAIN + CHECK:
        for age, count, weight, positive, gallons in observations[year, quarter]:
            trip = (weight, positive, gallons)
            if (year, quarter) in TRAIN:
                vehicle[age, count, quarter].append(trip)
                blind[age, quarter].append(trip)
            else:
                held[age, count, quarter].append(trip)
    fitted = {key: empirical_summary(data) for key, data in vehicle.items()}
    pooled = {key: empirical_summary(data) for key, data in blind.items()}
    actual = {key: empirical_summary(data) for key, data in held.items()}
    assert len(fitted) == len(actual) == 24 and set(fitted) == set(actual)
    estimates = []
    for (age, count, season), fit in sorted(fitted.items()):
        observed = actual[age, count, season]
        aggregate = pooled[age, season]
        estimates.append(dict(age=age, vehicles=count, season=season, train_n=fit["n"],
            train_positive_n=fit["positive_n"], p_buys=fit["probability"],
            mean_if_buys_gal=fit["positive_gallons"], train_mean_gal=fit["mean_gallons"],
            holdout_n=observed["n"], holdout_positive_n=observed["positive_n"],
            holdout_weight=observed["weight"], holdout_p_buys=observed["probability"],
            holdout_mean_gal=observed["mean_gallons"], vehicle_blind_p=aggregate["probability"],
            vehicle_blind_mean_gal=aggregate["mean_gallons"]))
    assert all(0 < r["p_buys"] <= 1 and r["mean_if_buys_gal"] > 0 for r in estimates)
    summary = {}
    for label, group in (("all", estimates), ("zero_vehicle", [r for r in estimates if r["vehicles"] == 0])):
        denom = math.fsum(r["holdout_weight"] for r in group)
        summary[label] = {
            "holdout_interviews": sum(r["holdout_n"] for r in group),
            "participation_error_with_vehicle_pp": 100 * math.fsum(
                r["holdout_weight"] * abs(r["p_buys"] - r["holdout_p_buys"]) for r in group) / denom,
            "participation_error_vehicle_blind_pp": 100 * math.fsum(
                r["holdout_weight"] * abs(r["vehicle_blind_p"] - r["holdout_p_buys"]) for r in group) / denom,
            "gallons_error_with_vehicle": math.fsum(
                r["holdout_weight"] * abs(r["train_mean_gal"] - r["holdout_mean_gal"]) for r in group) / denom,
            "gallons_error_vehicle_blind": math.fsum(
                r["holdout_weight"] * abs(r["vehicle_blind_mean_gal"] - r["holdout_mean_gal"]) for r in group) / denom,
        }
    return fitted, estimates, summary


def assign_reference(cohorts, profiles, fitted):
    strata = defaultdict(list)
    for ident, profile in profiles.items():
        vehicle_count = int(profile["owned_vehicles"])
        assert vehicle_count >= 0
        strata[age_band(profile["reference_person_age"]), vehicle_band(vehicle_count)].append(ident)
    draws = {}
    for ids in strata.values():
        ids.sort(key=lambda name: sha256(("vehicle-reference-order/2026/" + name).encode()).digest())
        draws.update({ident: (offset + 0.5) / len(ids) for offset, ident in enumerate(ids)})
    updated = []
    checks = []
    for quarter, group in cohorts.items():
        cells = defaultdict(list)
        for input_row in group:
            row = dict(input_row)
            ident = row["model_household"]
            profile = profiles[ident]
            vehicles = int(profile["owned_vehicles"])
            season = int(row["season"])
            fit = fitted[age_band(profile["reference_person_age"]), vehicle_band(vehicles), season]
            p, conditional = fit["probability"], fit["positive_gallons"]
            planned_gallons = conditional if draws[ident] < p else 0.0
            output = dict(row, owned_vehicles=vehicles, empirical_purchase_probability=p,
                          empirical_conditional_gallons=conditional, purchase_rank=draws[ident],
                          old_reference_gallons=float(row["reference_gallons"]))
            ceiling = float(row["saved_transport_dollars"]) / float(row["price_ref"])
            assert math.isfinite(ceiling) and ceiling >= 0
            cells[row["region"], row["reference_age"]].append((output, planned_gallons, ceiling))
        for cell, members in cells.items():
            # Preserve the existing survey-derived age/region mean where the
            # positivity assignments and observed transportation budgets allow it.
            target = math.fsum(float(row["anchor_gallons"]) for row, _, _ in members)
            maximum_total = math.fsum(cap for _, quantity, cap in members if quantity > 0)
            supported = min(target, maximum_total)
            hi = max((cap / g for _, g, cap in members if g > 0), default=0.0)
            lo = 0.0
            for _ in range(48):
                middle = (lo + hi) * 0.5
                if math.fsum(min(middle * g, cap) for _, g, cap in members) < supported:
                    lo = middle
                else:
                    hi = middle
            for row, plan, cap in members:
                reference = min(hi * plan, cap)
                base = reference * float(row["price_ref"])
                nongas = float(row["total_spending"]) - base
                budget = float(row["spending_cap"]) - nongas
                assert reference >= 0 and nongas >= -1e-9 and budget >= base - 1e-8
                row.update(reference_gallons=reference, frozen_nongas_dollars=max(0.0, nongas),
                           fuel_budget_dollars=max(0.0, budget),
                           unconstrained_reference_gallons=hi * plan,
                           allocation_capped=reference + 1e-8 < hi * plan,
                           positive_reference=int(reference > 0))
                updated.append(row)
            realized = math.fsum(row["reference_gallons"] for row, _, _ in members)
            assert math.isclose(realized, supported, abs_tol=1e-7)
            checks.append(dict(quarter=quarter, region=cell[0], age=cell[1],
                               target_gallons=target, budget_supported_gallons=supported, actual_gallons=realized,
                               shortfall_gallons=target-realized, scale=hi))
    by_key = {(r["quarter"], r["model_household"]): r for r in updated}
    output = [by_key[q, r["model_household"]] for q in ext.QUARTERS for r in cohorts[q]]
    assert len(output) == len(by_key) == 10000
    return output, checks


def main():
    assert not (OUT / "design.json").exists(), "Existing calibration retained"
    config, national, reference, _cohort, _, pins = ext.rule.pinned_inputs()
    shares, cohorts = ext.inputs()
    profiles = {person["sample_id"]: person for group in select_profiles().values() for person, _ in group}
    assert len(profiles) == 500 and sum(int(r["owned_vehicles"]) == 0 for r in profiles.values()) == 73
    assert set(profiles) == {r["model_household"] for r in cohorts[ext.QUARTERS[0]]}
    actual, archives = sources(pins)
    fitted, coefficients, check = bin_calibration(actual)
    prepared, calibration = assign_reference(cohorts, profiles, fitted)
    diagnostics = []
    for quarter in ext.QUARTERS:
        current = [r for r in prepared if r["quarter"] == quarter]
        no_car = [r for r in current if r["owned_vehicles"] == 0]
        positives = sum(r["positive_reference"] for r in no_car)
        assert 0 < positives < len(no_car) == 73
        weighted = math.fsum(r["reference_gallons"] * float(r[FIXED]) for r in current)
        assert 0 < weighted * national["reference_consumer_units"] / 1e9 < float(
            reference[quarter]["reference_product_supplied_billion_gal"])
        diagnostics.append(dict(quarter=quarter, profiles=len(current), no_vehicle=len(no_car),
            no_vehicle_with_positive_anchor=positives, baseline_weighted_gal_per_cu=weighted,
            no_vehicle_fuel_share_pct=100 * math.fsum(r["reference_gallons"] * float(r[FIXED]) for r in no_car) / weighted))
    for filename, results in (("vehicle-fuel-calibration.csv", coefficients),
                              ("vehicle-fuel-anchors.csv", prepared),
                              ("region-age-anchor-fit.csv", calibration),
                              ("fuel-anchor-summary.csv", diagnostics)):
        write_rows(OUT / filename, results)
    checks = dict(groups=check, training_interviews=sum(len(actual[q]) for q in TRAIN),
                  validation_interviews=sum(len(actual[q]) for q in CHECK),
                  age_region_periods_with_shortfall=sum(r["shortfall_gallons"] > 1e-7 for r in calibration))
    write_json("calibration.json", checks)
    data_paths = ("vehicle-fuel-calibration.csv", "vehicle-fuel-anchors.csv", "region-age-anchor-fit.csv",
                  "fuel-anchor-summary.csv", "calibration.json")
    write_json("design.json", {
        "study": "SQ3 temperature 0.7 vehicle-based gasoline starting quantities",
        "quarter_labels": list(ext.QUARTERS), "run_seeds": list(SEEDS), "temperature": 0.7,
        "ages": list(ext.SHIFTS), "feedback_modes": [0, 1], "profiles": len(profiles),
        "macro_path": "cbo", "model": ext.gemma.MODEL, "model_digest": ext.gemma.MODEL_DIGEST,
        "band": "pointwise median and minimum-to-maximum across five paired seeds",
        "gas_data_fit": [quarter_name(*q) for q in TRAIN], "gas_anchor_check": [quarter_name(*q) for q in CHECK],
        "ce_archive_sources": archives, "ce_interview_fields": ["VEHQ", "AGE_REF", "FINLWT21", "REGION"],
        "gasoline_uccs": sorted(UCC), "ce_2026_read": False, "forecast_decision_rows": 400000,
        "market_config": config, "national_config": national, "market_reference": reference,
        "source_prices_sha256": sha(MONTHLY_PRICE), "existing_market_code_sha256": sha(Path(ext.__file__)),
        "calibration_code_sha256": sha(Path(__file__)),
        "input_hashes": {name: sha(OUT / name) for name in data_paths},
        "arc_supply_sha256": sha(SUPPLY),
        "national_household_units": national["reference_consumer_units"],
        "live_model_calls": 0,
    })
    print(json.dumps(dict(**checks, calibration_anchor_first=diagnostics[0],
                          calibration_anchor_last=diagnostics[-1]), indent=2), flush=True)


if __name__ == "__main__":
    main()

