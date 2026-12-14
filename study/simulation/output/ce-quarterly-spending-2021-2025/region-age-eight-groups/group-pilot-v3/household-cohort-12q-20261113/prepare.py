"""Prepare 200 starting profiles and survey comparisons from verified BLS Interview releases."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE.parents[1]))
import build_v3 as ce

PILOT = HERE.parent / "purchase-signals-12q-20261113"
SEASONAL = HERE.parent / "seasonal-baseline-12q-20261113"
ORIGIN = 2022 * 4 + 1
ANCHOR = 2020 * 4 + 1
LAST = 2025 * 4 + 1
TURN = (2024 * 4 + 3, 2025 * 4, 2025 * 4 + 1)
REGIONS = tuple(ce.REGIONS.values())
MEASURES = ce.MEASURES
KEYS = MEASURES[:-1]
SEED = 42112
TENURE = {"1": "owner with mortgage", "2": "owner without mortgage",
          "3": "owner, mortgage status unknown", "4": "renter", "5": "no cash rent",
          "6": "student housing"}
SUBITEMS = {
    "housing": {"mortgage_interest": "MRTINT", "property_taxes": "PROPTX",
                "home_maintenance_repairs_insurance": "MRPINS", "rented_dwelling": "RENDWE",
                "other_lodging": "OTHLOD", "utilities": "UTIL", "household_operations": "HOUSOP",
                "house_furnishings_and_equipment": "HOUSEQ"},
    "transportation": {"new_cars_and_trucks": "CARTKN", "used_cars_and_trucks": "CARTKU",
                       "other_vehicles": "OTHVEH", "fuel": "GASMO", "vehicle_finance": "VEHFIN",
                       "vehicle_maintenance": "MAINRP", "vehicle_insurance": "VEHINS",
                       "rentals_leases_licenses": "VRNTLO", "public_and_other_transport": "PUBTRA"},
    "entertainment": {"fees_and_admissions": "FEEADM", "tv_audio_and_related": "TVRDIO",
                      "pets_toys_playgrounds": "PETTOY", "other_entertainment": "OTHENT"},
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    with path.open("x", encoding="utf-8") as file:
        json.dump(value, file, indent=2, ensure_ascii=False, allow_nan=False)
        file.write("\n")


def archives(root):
    return {year: path for year in range(19, 26) if (path := root / f"ce{year}.zip").is_file()}


def profile(row, spend, weight):
    income = ce.number(row, "FINCBTXM")
    age = ce.number(row, "AGE_REF")
    size = ce.number(row, "FAM_SIZE")
    vehicles = ce.number(row, "VEHQ")
    tenure = TENURE.get(row["CUTENURE"].strip())
    if (None in (income, age, size, vehicles, tenure) or income <= 0 or size < 1 or
            vehicles < 0 or spend[-1] <= 0 or min(spend[:-1]) < 0):
        return None
    return {"annual_pretax_income_2020": round(income), "age_2020": int(age),
            "people": int(size), "owned_vehicles": int(vehicles), "housing_tenure": tenure,
            "earners": ce.number(row, "NO_EARNR"), "reported_spend_2020_q2": list(spend[:-1]),
            "sample_weight": weight}


def scan(paths):
    full_quarter = defaultdict(dict)
    intake = defaultdict(dict)
    turns = defaultdict(list)
    sources = {}
    for release, path in sorted(paths.items()):
        digest = ce.hash_file(path)
        if digest != ce.PINS[release]:
            raise ValueError(f"Unexpected release hash for {path}: {digest}")
        sources[release] = {"name": path.name, "sha256": digest, "bytes": path.stat().st_size}
        with ZipFile(path) as archive:
            files = sorted(n for n in archive.namelist() if "/fmli" in n and n.endswith(".csv"))
            for name in files:
                stem = name.split("/")[-1][4:-4]
                if stem == "241x":
                    continue
                rows = [row for row in ce.records(archive, name)
                        if (g := ce.register_group(row)) and g[1] == "65+"]
                selected = {}
                for row in rows:
                    interview = int(row["QINTRVYR"]) * 12 + int(row["QINTRVMO"]) - 1
                    months = Counter(m // 3 for m in range(interview - 3, interview))
                    if set(months) & {ANCHOR, *range(ORIGIN, LAST + 1)}:
                        if row["NEWID"] in selected:
                            raise ValueError(f"Duplicate interview in {name}")
                        selected[row["NEWID"]] = (row, interview, months)
                if not selected:
                    continue
                groceries, present, _ = {}, set(), None
                if "GROCERPQ" not in rows[0]:
                    dates = {key: value[1] for key, value in selected.items()}
                    groceries, present, _ = ce.grocery_records(
                        archive, name.replace("/fmli", "/mtbi"), dates, dates)
                for key, (row, interview, months) in selected.items():
                    region = ce.REGIONS[int(row["REGION"])]
                    weight = ce.number(row, "FINLWT21")
                    if weight is None or weight <= 0:
                        raise ValueError(f"Invalid survey weight in {name}")
                    for q, count in months.items():
                        if (q != ANCHOR and not ORIGIN <= q <= LAST or
                                stem == "251" and q >= 2025 * 4 or
                                stem == "251x" and q < 2025 * 4):
                            continue
                        suffix = "CQ" if q == interview // 3 else "PQ"
                        values = amounts(row, suffix, groceries.get((key, q), (0, 0)), (key, q) in present)
                        if values is None:
                            continue
                        cuid = row["CUID"]
                        if count == 3:
                            records = full_quarter[q, region]
                            if cuid in records:
                                raise ValueError(f"Duplicate full-quarter CU: {region} {ce.quarter(q)}")
                            records[cuid] = (weight, values)
                            if q == ANCHOR and release == 20:
                                item = profile(row, values, weight)
                                if item is not None:
                                    intake[region][cuid] = item
                        if q in TURN and region == "West":
                            turns[q].append((cuid, count / 3, [ce.number(row, k, 0) for k in ce.WEIGHTS],
                                             values, subitems(row, suffix)))
        print(f"Checked {path.name} {digest}", flush=True)
    return full_quarter, intake, turns, sources


def amounts(row, suffix, grocery_costs, has_grocery):
    total = ce.number(row, "TOTEXP" + suffix)
    fields = [ce.number(row, key + suffix) for key in ce.FIELDS[:7] if key != "GROC"]
    if total is None or None in fields:
        return None
    grocery = ce.number(row, "GROCER" + suffix)
    if grocery is None:
        old = ce.number(row, "FDHOME" + suffix)
        if old is None or (not has_grocery and abs(grocery_costs[1] - old) > 0.05):
            return None
        grocery = grocery_costs[0]
        total += grocery - old
    values = [fields[0], float(grocery), *fields[1:]]
    return [*values, total - sum(values), total]


def subitems(row, suffix):
    result = {}
    for group, fields in SUBITEMS.items():
        components = {label: ce.number(row, code + suffix) for label, code in fields.items()}
        if None in components.values():
            raise ValueError(f"Missing published {group} component for {suffix}")
        result[group] = components
    return result


def plans():
    west = read(SEASONAL / "gemma-v2/design.json")
    west["signals"] = read(PILOT / "signal-inputs.json")
    by_region = {**read(PILOT / "regional-gemma/design.json")["plans"], "West": west}
    for region, plan in by_region.items():
        assert plan["origin"] == ce.quarter(ORIGIN) and len(plan["quarters"]) == len(plan["signals"]) == 12
        for q, job, signal in zip(range(ORIGIN + 1, LAST + 1), plan["quarters"], plan["signals"], strict=True):
            assert job["quarter"] == signal["quarter"] == ce.quarter(q)
            cutoff = job["cutoff"]
            assert cutoff == signal["cutoff"] == ce.qstart(q)
            assert all(signal[key]["release_date"] < cutoff for key in ("housing", "retail"))
            for component in job["components"].values():
                assert all(day < cutoff for day in component["cpi_release_dates"])
                assert all(ref["available_from"] < cutoff for ref in component["references"])
    return by_region


def setup_profiles(intake, by_region):
    rng = np.random.default_rng(SEED)
    result = {}
    profile_summary = []
    for region in REGIONS:
        pool = [v for _, v in sorted(intake[region].items())]
        weights = np.array([x["sample_weight"] for x in pool])
        if len(pool) < 50:
            raise ValueError(f"{region}: only {len(pool)} eligible starting CUs")
        selected = rng.choice(len(pool), size=50, replace=False, p=weights / weights.sum())
        typical = np.average([p["reported_spend_2020_q2"] for p in pool], weights=weights, axis=0)
        if np.any(typical <= 0):
            raise ValueError(f"{region}: nonpositive normalization")
        start = np.array([float(by_region[region]["start"][k]) for k in KEYS])
        profiles = []
        for i, pick in enumerate(selected, 1):
            sample = pool[pick]
            spend = np.array(sample["reported_spend_2020_q2"])
            # Rebase categories to the as-of 2022 Q2 anchor. Smooth half of the
            # category mix toward the group mix, keeping each CU's rebased total.
            rebased = spend / typical * start
            smooth = .5 * rebased + .5 * rebased.sum() * start / start.sum()
            profiles.append({**{k: v for k, v in sample.items() if k != "sample_weight"},
                             "id": f"{region}-{i:02}", "start_2022_q2": smooth.round(2).tolist(),
                             "factor": (smooth / start).tolist()})
        assert len({tuple(p["start_2022_q2"]) for p in profiles}) == 50
        result[region] = profiles
        incomes = [p["annual_pretax_income_2020"] for p in profiles]
        profile_summary.append({"region": region, "eligible": len(pool), "sampled": len(profiles),
                                "tenure": dict(Counter(p["housing_tenure"] for p in profiles)),
                                "one_person": sum(p["people"] == 1 for p in profiles),
                                "no_owned_vehicle": sum(p["owned_vehicles"] == 0 for p in profiles),
                                "income_2020_p25_median_p75": np.quantile(incomes, [.25, .5, .75]).tolist(),
                                "starting_usd_p25_median_p75": np.quantile(
                                    [sum(p["start_2022_q2"]) for p in profiles], [.25, .5, .75]).tolist()})
    return result, profile_summary


def weighted_stats(values, weights):
    order = np.argsort(values, kind="stable")
    sorted_values = values[order]
    cdf = np.cumsum(weights[order]) / sum(weights)
    return sorted_values[np.searchsorted(cdf, [.25, .5, .75])].tolist()


def survey_stats(full_quarter):
    rows = []
    for (q, region), records in sorted(full_quarter.items()):
        if not ORIGIN <= q <= LAST:
            continue
        weights, values = zip(*records.values(), strict=True)
        w, v = np.array(weights), np.array(values)
        for key, column in zip(MEASURES, v.T, strict=True):
            lo, mid, hi = weighted_stats(column, w)
            rows.append({"region": region, "quarter": ce.quarter(q), "measure": key,
                         "n": len(w), "effective_n": round(float(w.sum() ** 2 / (w @ w)), 2),
                         "p25": lo, "median": mid, "p75": hi,
                         "mean": round(float(np.average(column, weights=w)), 2)})
    return rows


def decompose(turns):
    with (HERE.parents[1] / "quarterly-spending.csv").open(encoding="utf-8-sig", newline="") as file:
        sealed = {r["quarter"]: r for r in csv.DictReader(file)
                  if r["region"] == "West" and r["age_group"] == "65+"}
    output = []
    prior = {}
    for q, records in sorted(turns.items()):
        quarter = ce.quarter(q)
        ids, months, weights, broad, components = zip(*records, strict=True)
        w = np.array(weights)
        den = np.array(months) @ w
        totals = np.array(broad).T @ w / den
        assert len(set(ids)) == int(sealed[quarter]["distinct_cuid_n"])
        assert len(ids) == int(sealed[quarter]["interview_n"])
        assert all(abs(float(sealed[quarter][k]) - a) <= .00501 for k, a in zip(MEASURES, totals[:, 0], strict=True))
        for group, fields in SUBITEMS.items():
            names = [*fields, "other_in_category", group]
            values = np.array([[*entry[group].values()] for entry in components])
            total = np.array(broad)[:, MEASURES.index(group)]
            matrix = np.column_stack([values, total - values.sum(axis=1), total])
            estimates = matrix.T @ w / den
            factor = 4 if q >= 2025 * 4 else 1
            se = np.sqrt(factor * np.mean((estimates[:, 1:] - estimates[:, :1]) ** 2, axis=1))
            assert abs(estimates[:-1, 0].sum() - estimates[-1, 0]) < 1e-6
            for j, (label, estimate, error) in enumerate(zip(names, estimates[:, 0], se, strict=True)):
                last = prior.get((group, label))
                positive = matrix[:, j] > 0
                output.append({"quarter": quarter, "category": group, "component": label,
                               "mean_usd": round(float(estimate), 2),
                               "change_usd": "" if last is None else round(float(estimate - last), 2),
                               "quarter_level_se_usd": round(float(error), 2),
                               "positive_interview_rows": int(positive.sum()),
                               "interview_rows": len(records), "unique_cus": len(set(ids))})
                prior[group, label] = estimate
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--comparison", choices=("full", "through-2024"))
    args = parser.parse_args()
    by_region = plans()
    paths = archives(args.raw)
    last_release = 25 if args.comparison == "full" else 24 if args.comparison else 20
    expected = set(range(20, last_release + 1))
    if missing := expected - set(paths):
        raise FileNotFoundError(f"Missing verified Interview archives: {sorted(missing)}")
    args.out.mkdir()
    actual, intake, turns, sources = scan({y: paths[y] for y in expected})
    if args.comparison:
        end = LAST if args.comparison == "full" else TURN[0]
        comparisons = [r for r in survey_stats(actual) if r["quarter"] <= ce.quarter(end)]
        assert len(comparisons) == (end - ORIGIN + 1) * 4 * 9
        details = decompose({q: records for q, records in turns.items() if q <= end})
        assert {r["quarter"] for r in details} == {ce.quarter(q) for q in TURN if q <= end}
        ce.write_csv(args.out / "bls-distribution.csv", comparisons)
        ce.write_csv(args.out / "west-turn-drivers.csv", details)
        print(f"Reconciled {len(details)} rows and {len(comparisons)} distribution rows", flush=True)
    else:
        profiles, summary = setup_profiles(intake, by_region)
        write(args.out / "profiles.json", profiles)
        write(args.out / "profiles-summary.json", summary)
        write(args.out / "plans.json", by_region)
        print(json.dumps(summary), flush=True)
    write(args.out / "source-releases.json", sources)


if __name__ == "__main__":
    main()
