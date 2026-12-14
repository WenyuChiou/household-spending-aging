"""Compare a completed single-household run with published BLS age groups."""

import argparse
import csv
import json
from collections import defaultdict
from decimal import Decimal
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from openpyxl import load_workbook

from run_quarters import CATEGORIES, QUARTERS, ROOT, read_json, sha

GROUPS = {"45–54": "45-54 years", "65–74": "65-74 years", "75+": "75 years and older"}
LABELS = {"total_usd": "Average annual expenditures", "housing": "Housing",
          "food_at_home": "Food at home", "food_away_from_home": "Food away from home",
          "transportation": "Transportation", "healthcare": "Healthcare",
          "personal_insurance_pensions": "Personal insurance and pensions",
          "entertainment": "Entertainment"}
NEAR_FLAT_PCT = 1.0


def survey_year(year):
    path = ROOT / "data" / "evaluation" / f"bls-age-ranges-{year}.xlsx"
    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        rows = list(workbook["Table 1300"].values)
    finally:
        workbook.close()
    headings = [" ".join(str(value).split()) for value in rows[2]]
    cols = {group: headings.index(label) for group, label in GROUPS.items()}
    def field(label, statistic, column):
        idx, = (i for i, row in enumerate(rows) if str(row[0]).strip() == label)
        row, = (row for row in rows[idx + 1:idx + 5] if str(row[0]).strip() == statistic)
        value = row[column]
        return float(value) if isinstance(value, (float, int)) else None
    result = {}
    for group, col in cols.items():
        values = {key: field(label, "Mean", col) for key, label in LABELS.items()}
        parts = [v for key, v in values.items() if key != "total_usd"]
        values["other"] = values["total_usd"] - sum(parts) if None not in parts else None
        values["total_se"] = field(LABELS["total_usd"], "SE", col)
        result[group] = values
    return result


def real_direction(percent):
    if abs(percent) < NEAR_FLAT_PCT:
        return "near-flat"
    return "up" if percent > 0 else "down"


def percent(new, old):
    return 100 * (new / old - 1)


def evaluate_followup(records, out):
    path = ROOT / "data" / "evaluation" / "pilot_followup_2021.csv"
    if records[0]["profile_id"] != "CE2020-PILOT-01" or "gasoline_usd" not in records[0]:
        return []
    totals = defaultdict(lambda: defaultdict(list))
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            year, month = row["month"].split("-")
            quarter = f"{year}-Q{(int(month)-1)//3 + 1}"
            totals[quarter][row["ucc"]].append((row["month"], Decimal(row["reported_usd"])))
    fields = {"210110": "fixed_rent_usd", "470111": "gasoline_usd", "540000": "prescription_drugs_usd"}
    checks = []
    for record in records:
        quarter = record["quarter"]
        if quarter not in totals:
            continue
        for ucc, key in fields.items():
            observed = totals[quarter][ucc]
            coverage = len({month for month, _ in observed})
            actual = sum(value for _, value in observed) if coverage == 3 else None
            predicted = Decimal(record[key])
            checks.append({"quarter": quarter, "item": key, "observed_months": coverage,
                           "reported_quarter_usd": str(actual) if actual is not None else None,
                           "prediction_usd": str(predicted),
                           "absolute_error_usd": str(abs(actual - predicted)) if actual is not None else None})
    with (out / "same-household-followup.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(checks[0]))
        writer.writeheader()
        writer.writerows(checks)
    return checks


def evaluate(run, out):
    complete = read_json(run / "complete.json")
    quarterly = run / "quarterly.csv"
    if sha(quarterly) != complete["quarterly_sha256"]:
        raise ValueError("Quarterly output differs from the completion receipt")
    with quarterly.open(newline="", encoding="utf-8") as stream:
        records = list(csv.DictReader(stream))
    if [row["quarter"] for row in records] != [f"{y}-Q{q}" for y, q in QUARTERS]:
        raise ValueError("Annual comparison requires all 20 quarters in sequence")
    if len({row["profile_id"] for row in records}) != 1:
        raise ValueError("Annual comparison requires exactly one household")
    out.mkdir(parents=True, exist_ok=False)
    market = read_json(ROOT / "data" / "market_history.json")
    cpi = defaultdict(list)
    for row in market["all_items"]["observations"]:
        cpi[int(row["period"][:4])].append(float(row["value"]))
    if [len(cpi[y]) for y in range(2021, 2026)] != [12, 12, 12, 12, 11]:
        raise ValueError("Unexpected all-items CPI coverage")
    price_factor = {y: mean(cpi[2024]) / mean(cpi[y]) for y in range(2021, 2026)}
    annual = defaultdict(lambda: defaultdict(float))
    for row in records:
        year = int(row["quarter"][:4])
        for key in (*CATEGORIES, "total_usd", "fixed_rent_usd", "resource_scenario_usd"):
            annual[year][key] += float(row[key]) * price_factor[year]
    observed = {year: survey_year(year) for year in annual}
    first = min(annual)
    initial_nonrent = annual[first]["total_usd"] - annual[first]["fixed_rent_usd"]
    comparisons = []
    for year in sorted(annual):
        h = annual[year]
        baseline = initial_nonrent + h["fixed_rent_usd"]
        for group in GROUPS:
            b = observed[year][group]
            start_b = observed[first][group]["total_usd"] * price_factor[first]
            for category in (*CATEGORIES, "total_usd"):
                actual = None if b[category] is None else b[category] * price_factor[year]
                item = {"year": year, "bls_age_group": group, "category": category,
                        "agent_real_usd": round(h[category], 2),
                        "bls_real_usd": None if actual is None else round(actual, 2)}
                if category == "total_usd":
                    item.update(agent_index_2021_100=round(100 * h[category] / annual[first][category], 4),
                                bls_index_2021_100=round(100 * actual / start_b, 4),
                                bls_standard_error_real_usd=round(b["total_se"] * price_factor[year], 2),
                                constant_real_nonrent_baseline_usd=round(baseline, 2),
                                baseline_index_2021_100=round(100 * baseline / annual[first][category], 4),
                                real_resources_usd=round(h["resource_scenario_usd"], 2))
                comparisons.append(item)
    fields = list(dict.fromkeys(key for row in comparisons for key in row))
    with (out / "annual-comparison.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(comparisons)

    primary = [row for row in comparisons if row["bls_age_group"] == "45–54"
               and row["category"] == "total_usd"]
    year_changes = []
    for older, newer in zip(primary, primary[1:]):
        model = percent(newer["agent_real_usd"], older["agent_real_usd"])
        survey = percent(newer["bls_real_usd"], older["bls_real_usd"])
        baseline = percent(newer["constant_real_nonrent_baseline_usd"],
                           older["constant_real_nonrent_baseline_usd"])
        year_changes.append({"year": newer["year"], "agent_pct": model, "bls_pct": survey,
                             "baseline_pct": baseline, "agent_direction": real_direction(model),
                             "bls_direction": real_direction(survey)})
    metrics = {
        "source": complete["source"], "profile_id": records[0]["profile_id"],
        "primary_group": "45–54", "direction_near_flat_band_pct": NEAR_FLAT_PCT,
        "matching_directions": sum(x["agent_direction"] == x["bls_direction"] for x in year_changes),
        "years_compared": len(year_changes),
        "agent_growth_mae_pp": mean(abs(x["agent_pct"] - x["bls_pct"]) for x in year_changes),
        "baseline_growth_mae_pp": mean(abs(x["baseline_pct"] - x["bls_pct"]) for x in year_changes),
        "agent_2021_to_2025_pct": percent(primary[-1]["agent_real_usd"], primary[0]["agent_real_usd"]),
        "bls_2021_to_2025_pct": percent(primary[-1]["bls_real_usd"], primary[0]["bls_real_usd"]),
        "quarterly_totals_distinct": len({row["total_usd"] for row in records}),
        "quarterly_category_distinct": {key: len({row[key] for row in records}) for key in CATEGORIES},
        "year_changes": year_changes, "run_csv_sha256": sha(quarterly),
        "same_household_followup": evaluate_followup(records, out),
        "survey_sha256": {y: sha(ROOT / "data/evaluation" / f"bls-age-ranges-{y}.xlsx") for y in annual},
    }
    (out / "trend-metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), layout="constrained")
    years = [r["year"] for r in primary]
    for key, color, label, style in (
        ("bls_index_2021_100", "#175786", "BLS age 45–54", "-"),
        ("agent_index_2021_100", "#b84b20", complete["source"], "-"),
        ("baseline_index_2021_100", "#646e76", "Constant real nonrent", "--"),
    ):
        axes[0].plot(years, [r[key] for r in primary], style, marker="o", color=color, label=label)
    axes[0].set(title="Annual real spending trend", ylabel="2021 = 100", xticks=years)
    axes[0].legend(frameon=False, fontsize=8)
    axes[1].plot(range(1, 21), [float(r["total_usd"]) for r in records], color="#b84b20", marker=".")
    axes[1].set(title="Single household by quarter", ylabel="Nominal USD",
                xticks=(1, 5, 9, 13, 17), xticklabels=[str(y) for y in years])
    for ax in axes:
        ax.grid(axis="y", alpha=.2)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(out / "spending-trends.png", dpi=180)
    plt.close(fig)
    print(json.dumps(metrics, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", required=True, type=Path)
    cli.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    evaluate(args.run, args.out)
