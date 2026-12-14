"""Estimate fixed-price age-composition scenarios from published CE and saved paths."""

import csv
from collections import Counter, defaultdict
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sys
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


HERE = Path(__file__).resolve().parent
REGION_STUDY = HERE.parent / "region-age-eight-groups"
COHORT = REGION_STUDY / "group-pilot-v3" / "household-cohort-12q-20261113"
BUILDER = REGION_STUDY / "build_v3.py"
PATHS = COHORT / "quarterly-age-region-bands-and-fixes-v2" / "selected-household-paths.csv"
PATHS_SHA = "2978c19ab2dbfb8dc1749142239e60c3ecb4b91f53305d92cab455a86eb6fbc4"
BUILDER_SHA = "c9c6bf6a571e9dacfb17cdffa3ce6a0a326513e14f690a911e83d3d8889d701e"
AGES = ("Under 25", "25–34", "35–44", "45–54", "55–64", "65+")
KEYS = ("housing", "groceries", "food_away", "transportation",
        "healthcare", "insurance_pensions", "entertainment", "other")
LABELS = ("Housing", "Food at home", "Food away from home", "Transportation",
          "Healthcare", "Personal insurance & pensions", "Entertainment", "Other")
SHIFTS = (0, 5, 10, 15)
QUARTERS = tuple(f"2023 Q{q}" for q in range(1, 5))

# BLS annual reports, Table 12. The published inputs in each row are CU count in
# thousands, total USD/CU, and the seven named categories in KEYS order.
TABLES = {
    2023: (
        (6041, 49560, 17609, 3149, 2804, 10699, 1723, 5089, 1835),
        (21082, 71867, 25317, 5537, 4167, 12879, 3532, 10281, 3008),
        (23612, 90939, 30156, 7211, 4795, 15326, 5509, 13220, 4694),
        (22721, 97319, 29095, 7639, 5302, 17311, 6338, 14879, 4530),
        (23927, 83379, 25595, 6324, 3744, 14443, 7164, 11131, 3899),
        (37173, 60087, 21445, 4973, 2741, 9033, 8027, 3277, 2898),
    ),
    2022: (
        (6272, 46359, 16837, 3347, 2551, 9583, 1353, 4244, 2075),
        (20901, 67883, 24301, 5176, 3738, 12089, 3560, 9127, 2884),
        (22813, 86049, 28975, 6773, 4250, 15220, 5329, 12298, 4361),
        (22687, 91074, 28281, 6959, 4868, 15619, 6081, 13235, 4481),
        (24433, 78079, 24140, 5981, 3811, 13596, 6699, 10329, 3698),
        (36983, 57818, 20362, 4797, 2509, 8172, 7540, 3289, 2672),
    ),
}


def published_inputs(year):
    raw = np.array(TABLES[year], dtype=float)
    categories = raw[:, 2:]
    return raw[:, 0], np.column_stack((categories, raw[:, 1] - categories.sum(axis=1)))


def age_weights(counts, increase_pp, donor="45–54"):
    weights = counts / counts.sum()
    change = increase_pp / 100
    if donor == "45–54":
        weights[-3] -= change
    else:
        weights[:-1] *= 1 - change / weights[:-1].sum()
    weights[-1] += change
    assert np.isclose(weights.sum(), 1) and np.all(weights >= 0)
    return weights


def interview_age(value):
    if value is None or value < 0:
        return None
    return AGES[np.searchsorted([25, 35, 45, 55, 65], value, side="right")]


def load_interview(build):
    """Group reference-month expenditure and weight exposures by age and region."""
    sums = defaultdict(lambda: np.zeros((45, 9)))
    rows = Counter()
    source_members = []
    for release in (22, 23):
        path = COHORT / "source" / f"ce{release}.zip"
        assert build.hash_file(path) == build.PINS[release]
        with ZipFile(path) as archive:
            files = sorted(
                n for n in archive.namelist()
                if re.search(r"/fmli\d{3}\.csv$", n) and
                (release == 23 or n.endswith("fmli231.csv"))
            )
            for name in files:
                records = list(build.records(archive, name))
                source_members.append(name)
                dates = {r["NEWID"]: 12 * int(r["QINTRVYR"]) + int(r["QINTRVMO"]) - 1
                         for r in records}
                assert len(dates) == len(records)
                purchases, observed_grocery, _ = build.grocery_records(
                    archive, name.replace("/fmli", "/mtbi"), dates, dates
                )
                for record in records:
                    region = build.REGIONS.get(build.number(record, "REGION"), "Withheld")
                    age = interview_age(build.number(record, "AGE_REF"))
                    if age is None:
                        rows["invalid_age"] += 1
                        continue
                    identifier = record["NEWID"]
                    interview = dates[identifier]
                    exposures = Counter(m // 3 for m in range(interview - 3, interview))
                    weights = np.array([build.number(record, key, 0) for key in build.WEIGHTS])
                    assert weights[0] > 0 and np.all(weights >= 0)
                    for quarter, months in exposures.items():
                        if quarter // 4 != 2023:
                            continue
                        suffix = "CQ" if quarter == interview // 3 else "PQ"
                        total = build.number(record, "TOTEXP" + suffix)
                        old_food = build.number(record, "FDHOME" + suffix)
                        observed = [build.number(record, field + suffix)
                                    for field in build.FIELDS[:7] if field != "GROC"]
                        if total is None or old_food is None or None in observed:
                            rows["missing_summary"] += 1
                            continue
                        key = (identifier, quarter)
                        groceries, food_check = purchases.get(key, (0, 0))
                        if key not in observed_grocery and abs(food_check - old_food) > 0.05:
                            rows["unmatched_groceries"] += 1
                            continue
                        total += groceries - old_food
                        items = np.array([observed[0], groceries, *observed[1:]])
                        row = np.array([*items, total - sum(items), months / 3])
                        sums[build.quarter(quarter), age, region] += weights[:, None] * row
                        rows["included"] += 1
                        rows["included_withheld_region"] += region == "Withheld"
    assert len(source_members) == 5
    return sums, rows, source_members


def load_replay():
    cells = defaultdict(dict)
    with PATHS.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            q = row["quarter"]
            if q not in QUARTERS:
                continue
            key = q, row["age_group"].replace("-", "–"), row["region"]
            identifier = row["sample_id"]
            assert identifier not in cells[key]
            values = np.array([float(row[name]) for name in KEYS])
            assert np.all(np.isfinite(values)) and np.all(values >= 0)
            assert abs(sum(values) - float(row["total"])) <= 0.051
            cells[key][identifier] = values
    assert len(cells) == 32 and all(len(cell) == 25 for cell in cells.values())
    for age, region in {(age, region) for _, age, region in cells}:
        assert all(cells[q, age, region].keys() == cells[QUARTERS[0], age, region].keys()
                   for q in QUARTERS)
    return cells


def annual_profiles(survey, replay, regions):
    empirical = np.zeros((6, 45, 8))
    hybrid = np.zeros((6, 8))
    weights = []
    for age_idx, age in enumerate(AGES):
        for q in QUARTERS:
            blocks = [survey[q, age, region] for region in regions]
            pooled = sum(blocks)
            assert np.all(pooled[:, -1] > 0)
            means = pooled[:, :-1] / pooled[:, -1, None]
            empirical[age_idx] += means
            if age in ("45–54", "65+"):
                for region, block in zip(regions, blocks, strict=True):
                    weight = block[0, -1] / pooled[0, -1]
                    hybrid[age_idx] += weight * np.mean(list(replay[q, age, region].values()), axis=0)
                    weights.append(dict(quarter=q, age=age, region=region, weight=weight))
            else:
                hybrid[age_idx] += means[0]
    assert all(abs(sum(r["weight"] for r in weights if r["age"] == age and r["quarter"] == q)
                   - 1) < 1e-10 for q in QUARTERS for age in ("45–54", "65+"))
    return empirical, hybrid, weights


def check_survey_against_sq1(survey):
    path = REGION_STUDY / "quarterly-spending.csv"
    checked = 0
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["quarter"] not in QUARTERS:
                continue
            block = survey[row["quarter"], row["age_group"].replace("-", "–"), row["region"]][0]
            actual = block[:-1] / block[-1]
            expected = np.array([float(row[key]) for key in KEYS])
            assert np.allclose(actual, expected, rtol=0, atol=.006), row
            total = float(row["total"])
            assert abs(actual.sum() - total) <= .006
            checked += 1
    assert checked == 32
    return checked


def share(values):
    return 100 * values / values.sum(axis=-1, keepdims=True)


def run_scenarios(name, counts, profiles, donor="45–54"):
    rows = []
    scenarios = []
    base = np.tensordot(age_weights(counts, 0), profiles, axes=1)
    for shift in SHIFTS:
        weights = age_weights(counts, shift, donor)
        current = np.tensordot(weights, profiles, axes=1)
        exact_difference = weights - age_weights(counts, 0)
        assert np.allclose(current - base, np.tensordot(exact_difference, profiles, axes=1))
        assert np.allclose(share(current).sum(axis=-1), 100)
        delta = share(current) - share(base)
        assert np.allclose(delta.sum(axis=-1), 0)
        if current.ndim == 2:
            se = np.sqrt(np.mean((delta[1:] - delta[0])**2, axis=0))
            current, delta = current[0], delta[0]
        else:
            se = [None] * len(KEYS)
        scope = "Food at home" if name.startswith("Published") else "Groceries incl. nonfood"
        labels = (LABELS[0], scope, *LABELS[2:])
        for i, label in enumerate(labels):
            rows.append(dict(series=name, donor=donor, older_share_increase_pp=shift, category=label,
                             annual_usd_per_cu=float(current[i]), share_pct=float(share(current)[i]),
                             delta_pp=float(delta[i]), brr_se_pp=se[i]))
        scenarios.append(dict(series=name, donor=donor, older_share_increase_pp=shift,
                              annual_usd_per_cu=float(current.sum()),
                              baseline_age_45_54_pct=100*weights[-3], age_65_plus_pct=100*weights[-1],
                              other_age_groups_pct=100*(1 - weights[-3] - weights[-1])))
    return rows, scenarios


def chart(principal, out):
    order = sorted(LABELS, key=lambda label: next(r["delta_pp"] for r in principal
                    if r["older_share_increase_pp"] == 15 and r["category"] == label))
    fig, ax = plt.subplots(figsize=(11.8, 6.6), facecolor="white")
    fig.subplots_adjust(left=.25, right=.93, top=.80, bottom=.21)
    fig.text(.075, .93, "How would an older mix of households shift spending?",
             color="#163145", weight="bold", fontsize=20)
    fig.text(.075, .875, "U.S. consumer units · BLS 2023 spending profiles held fixed",
             color="#3e5b6b", fontsize=11)
    ys = np.arange(len(order))
    colors = ("#83b4bc", "#35828c", "#174e65")
    for j, (shift, color) in enumerate(zip(SHIFTS[1:], colors, strict=True)):
        lookup = {r["category"]: r["delta_pp"] for r in principal
                  if r["older_share_increase_pp"] == shift}
        bars = ax.barh(ys + (j - 1)*.24, [lookup[name] for name in order], height=.22,
                       color=color, label=f"65+ share +{shift} pp")
        if shift == 5:
            ax.bar_label(bars, labels=["≈0.00" if abs(lookup[name]) < .005 else f"{lookup[name]:+.2f}"
                                      for name in order],
                         padding=4, fontsize=8, color="#163145")
    ax.set_yticks(ys, order)
    ax.set_xlabel("Change in share of total spending (percentage points)", labelpad=10)
    ax.axvline(0, color="#526d7e", lw=.9)
    ax.grid(axis="x", color="#e4ebef", lw=.8)
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, labelcolor="#203948")
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.17), ncol=3, frameon=False)
    fig.text(.075, .034, "Each scenario transfers share from ages 45–54 to ages 65+. "
             "Labels show the +5 pp scenario.", color="#3e5b6b", fontsize=9)
    fig.savefig(out / "sq2-spending-shares.png", dpi=180)
    fig.savefig(out / "sq2-spending-shares.svg")
    plt.close(fig)


def main(out):
    assert hashlib.sha256(BUILDER.read_bytes()).hexdigest() == BUILDER_SHA
    spec = importlib.util.spec_from_file_location("ce_categories", BUILDER)
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    assert builder.hash_file(PATHS) == PATHS_SHA
    counts, published = published_inputs(2023)
    old_counts, old_published = published_inputs(2022)
    assert counts.sum() == 134556 and old_counts.sum() == 134089
    recon = {year: dict(reweighted_total_usd=float(age_weights(n, 0) @ profiles.sum(axis=1)),
                        published_all_units_usd=official)
             for year, n, profiles, official in (
                 (2023, counts, published, 77280), (2022, old_counts, old_published, 72967))}
    # The table's age-profile reconstruction and its all-CU estimate are different inputs.
    # Calculate every scenario from the same age-profile basis.
    survey, checks, source_members = load_interview(builder)
    sq1_cells_checked = check_survey_against_sq1(survey)
    replay = load_replay()
    empirical, hybrid, geographic = annual_profiles(survey, replay, list(builder.REGIONS.values()))
    programs = (("Published CE 2023", counts, published, "45–54"),
                ("Published CE 2022", old_counts, old_published, "45–54"),
                ("Published CE 2023 proportional donor", counts, published, "All under 65"),
                ("Interview CE 2023", counts, empirical, "45–54"),
                ("SQ1 replay plus Interview CE", counts, hybrid, "45–54"))
    rows, totals = [], []
    for program in programs:
        result, scenarios = run_scenarios(*program)
        rows.extend(result)
        totals.extend(scenarios)
    assert len(rows) == 160 and len(totals) == 20 and len(geographic) == 32
    principal = [r for r in rows if r["series"] == "Published CE 2023"]
    assert len(principal) == 32
    source_rows = []
    for year in TABLES:
        n, vectors = published_inputs(year)
        for age, count, values in zip(AGES, n, vectors, strict=True):
            source_rows.append(dict(year=year, age=age, consumer_units_thousands=int(count),
                                    total=int(sum(values)), **dict(zip(
                                        (KEYS[0], "food_at_home", *KEYS[2:]),
                                        map(int, values), strict=True))))
    out.mkdir()
    builder.write_csv(out / "published-table-12-inputs.csv", source_rows)
    builder.write_csv(out / "results.csv", rows)
    builder.write_csv(out / "scenario-totals.csv", totals)
    builder.write_csv(out / "within-age-region-weights.csv", geographic)
    chart(principal, out)
    summary = dict(
        python=sys.version.split()[0], numpy=np.__version__, matplotlib=matplotlib.__version__,
        source_urls={
            "2023": "https://www.bls.gov/opub/reports/consumer-expenditures/2023/home.htm",
            "2022": "https://www.bls.gov/opub/reports/consumer-expenditures/2022/home.htm",
            "food_definition": "https://www.bls.gov/cex/pumd/errata/errata-2023.htm",
            "brr": "https://www.bls.gov/cex/ce-standarderrors.htm",
        },
        input_sha256={
            "ce22.zip": builder.PINS[22], "ce23.zip": builder.PINS[23],
            "build_v3.py": BUILDER_SHA, "selected-household-paths.csv": PATHS_SHA,
            "quarterly-spending.csv": builder.hash_file(REGION_STUDY / "quarterly-spending.csv"),
            Path(__file__).name: builder.hash_file(Path(__file__)),
        }, interview_members=source_members, interview_quarter_contributions=dict(checks),
        replay_households=200, replay_household_quarters=sum(len(v) for v in replay.values()),
        sq1_interview_cells_reproduced=sq1_cells_checked,
        result_rows=len(rows), scenario_count=len(totals), replicate_weights=44,
        model_calls=0, opened_2026_holdout=False,
        published_total_reconciliation=recon,
        output_sha256={p.name: builder.hash_file(p) for p in sorted(out.iterdir())}
    )
    (out / "receipt.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
