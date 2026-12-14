"""Propagate historical headline CPI forecast errors into nominal SQ2 spending."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from platform import python_version

import numpy as np
from openpyxl import load_workbook
from matplotlib.ticker import StrMethodFormatter

from report_sq2 import plt, weights, write_rows, YEARS
from run_sq2 import FUTURE, HERE, select_profiles, sha, sq1


HISTORICAL = HERE / "sources" / "spf-cpi-fan"
VINTAGES = tuple(range(2007, 2021))
SCENARIOS = ("S0_fixed_2025", "S5_pp_by_2030", "S10_pp_by_2030", "S15_pp_by_2030")
SCENARIO_LABELS = ("Fixed 2025 age mix", "+5 pp by 2030", "+10 pp by 2030", "+15 pp by 2030")
COLORS = ("#525a62", "#138092", "#3458a0", "#8a4085")


def spf_first_quarters(name, fields):
    book = load_workbook(HISTORICAL / name, read_only=True, data_only=True)
    try:
        records = book["Median_Level"].values
        names = next(records)
        positions = [names.index(field) for field in fields]
        assert names[:2] == ("YEAR", "QUARTER")
        years = [row for row in records if row[0] in VINTAGES and row[1] == 1]
        assert tuple(int(row[0]) for row in years) == VINTAGES
        return {int(row[0]): np.array([row[i] for i in positions], dtype=float) for row in years}
    finally:
        book.close()


def historical_paths():
    files = sq1.read(HISTORICAL / "receipt.json")
    assert all(sha(HISTORICAL/name) == entry["sha256"] for name, entry in files.items())
    annual = spf_first_quarters("Median_CPI_Level.xlsx", ("CPIA", "CPIB", "CPIC"))
    five = spf_first_quarters("Median_CPI5YR_Level.xlsx", ("CPI5YR",))
    q4 = defaultdict(dict)
    for r in sq1.rows(HISTORICAL / "CPIAUCSL.csv"):
        year, month, _ = r["observation_date"].split("-")
        if int(year) <= VINTAGES[-1]+4 and int(month) >= 10:
            assert month not in q4[int(year)]
            q4[int(year)][month] = float(r["CPIAUCSL"])
    assert sorted(q4) == list(range(VINTAGES[0]-1, VINTAGES[-1]+5))
    assert all(set(months) == {"10", "11", "12"} for months in q4.values())
    actual = {year: np.mean(tuple(months.values())) for year, months in q4.items()}
    details, quarterly_shocks = [], []
    for vintage, forecasts in annual.items():
        log_growth = np.log1p(forecasts / 100)
        year3 = log_growth.sum()
        year5 = 5*np.log1p(five[vintage][0] / 100)
        predicted = np.r_[np.cumsum(log_growth), (year3 + year5)/2, year5]
        actual_levels = np.array([actual[y] for y in range(vintage, vintage+5)]) / actual[vintage-1]
        log_shock = np.log(actual_levels) - predicted
        factors = np.exp(np.interp(np.arange(1, 21)/4, np.arange(6), np.r_[0, log_shock]))
        assert np.allclose(factors[3::4], actual_levels/np.exp(predicted))
        quarterly_shocks.append(factors)
        for i in range(5):
            details.append(dict(spf_q1_vintage=vintage, horizon_year=i+1, observed_q4_year=vintage+i,
                                predicted_level_ratio=np.exp(predicted[i]), observed_level_ratio=actual_levels[i],
                                observed_to_predicted=np.exp(log_shock[i]),
                                spf_year4_interpolated=(i == 3)))
    return np.stack(quarterly_shocks), details


def quarterly_point_paths():
    age_weights, region_weights, _ = weights()
    batch = HERE / "gemma-full-v1"
    report = HERE / "gemma-full-report-v1"
    result = sq1.read(report / "receipt.json")
    assert sha(batch / "completion.json") == result["batch_completion_sha256"]
    assert sha(report / "annual-scenario-totals.csv") == result["output_sha256"]["annual-scenario-totals.csv"]
    reference = {(r["scenario"], int(r["year"])): float(r["spending_nominal_usd_per_cu"])
                 for r in sq1.rows(report / "annual-scenario-totals.csv")}
    means = {age: np.zeros(20) for age in region_weights}
    for (region, age), entries in select_profiles().items():
        paths = []
        for person, _ in entries:
            ident = person["sample_id"]
            record = sq1.read(batch / f"{ident}.accepted.json")
            assert (record["id"], record["region"], record["age"]) == (ident, region, age)
            assert tuple(row["quarter"] for row in record["quarters"]) == FUTURE
            paths.append([sum(row["gemma"]) for row in record["quarters"][2:]])
        means[age] += np.asarray(paths).mean(axis=0)*region_weights[age][region]
    quarterly = {}
    for scenario in SCENARIOS:
        rows = []
        for year in YEARS:
            start = 4*YEARS.index(year)
            q = sum(means[age][start:start+4]*weight for age, weight in age_weights[scenario, year].items())
            assert abs(q.sum()-reference[scenario, year]) < 1e-7
            rows.extend(q)
        quarterly[scenario] = np.array(rows)
    return quarterly


def build(quarterly, shocks):
    ensemble, summary = [], []
    for scenario, point in quarterly.items():
        annual = (point*shocks).reshape(len(shocks), len(YEARS), 4).sum(axis=2)
        assert np.isfinite(annual).all() and np.all(annual > 0)
        for index, year in enumerate(YEARS):
            values = annual[:, index]
            bounds = np.quantile(values, [.10, .25, .50, .75, .90])
            summary.append(dict(scenario=scenario, year=year, cbo_path_usd=point[index*4:index*4+4].sum(),
                                p10=bounds[0], p25=bounds[1], p50=bounds[2], p75=bounds[3], p90=bounds[4]))
            ensemble.extend(dict(scenario=scenario, year=year, spf_q1_vintage=vintage,
                                 nominal_spending_usd_per_consumer_unit=value) for vintage, value in zip(VINTAGES, values, strict=True))
    return summary, ensemble


def draw(out, summary):
    plt.rcParams.update({"font.family": "Arial", "pdf.fonttype": 42})
    fig, axes = plt.subplots(2, 2, figsize=(9.3, 6.0), sharex=True, sharey=True, layout="constrained")
    for ax, code, label, color in zip(axes.flat, SCENARIOS, SCENARIO_LABELS, COLORS, strict=True):
        rows = [r for r in summary if r["scenario"] == code]
        col = lambda name: [r[name] for r in rows]
        ax.fill_between(YEARS, col("p10"), col("p90"), color=color, alpha=.17, linewidth=0,
                        label="10th–90th percentile")
        ax.fill_between(YEARS, col("p25"), col("p75"), color=color, alpha=.30, linewidth=0,
                        label="25th–75th percentile")
        ax.plot(YEARS, col("cbo_path_usd"), color=color, linewidth=1.65, label="CBO price path")
        ax.set_title(label, loc="left", fontsize=11)
        ax.set_xticks(YEARS)
        ax.yaxis.set_major_formatter(StrMethodFormatter("${x:,.0f}"))
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e7e9ed", linewidth=.7)
        ax.set_axisbelow(True)
    axes[0, 0].legend(loc="upper left", frameon=False, fontsize=8.5)
    fig.supylabel("Annual spending (nominal USD per consumer unit)", fontsize=11)
    fig.suptitle("Spending under alternative inflation paths", fontsize=14)
    for extension in ("png", "pdf"):
        fig.savefig(out / f"sq2-spending-inflation-fan.{extension}", dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    out = parser.parse_args().output
    shocks, inputs = historical_paths()
    point_paths = quarterly_point_paths()
    ranges, ensemble = build(point_paths, shocks)
    equal, _ = build(point_paths, np.ones_like(shocks))
    assert all(abs(r["p50"]-r["cbo_path_usd"]) < 1e-9 for r in equal)
    assert len(ranges) == 20 and len(ensemble) == len(ranges)*len(VINTAGES) and len(inputs) == 5*len(VINTAGES)
    out.mkdir()
    write_rows(out / "spf-historical-cpi-path-errors.csv", inputs)
    write_rows(out / "annual-inflation-ensemble.csv", ensemble)
    write_rows(out / "annual-inflation-fan.csv", ranges)
    draw(out, ranges)
    receipt = dict(python=python_version(), vintages=VINTAGES, scenario_years=len(ranges),
                   ensemble_rows=len(ensemble), model_calls=0, held_out_2026_ce_read=False,
                   method="Empirical SPF Q1 price-level error paths applied to fixed real SQ2 baskets",
                   source_receipt_sha256=sha(HISTORICAL / "receipt.json"),
                   output_sha256={p.name: sha(p) for p in sorted(out.iterdir())})
    sq1.write(out / "receipt.json", receipt)
    print(json.dumps({"receipt": receipt, "2030": [r for r in ranges if r["year"] == 2030]}, indent=2))


if __name__ == "__main__":
    main()
