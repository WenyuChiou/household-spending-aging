"""Aggregate completed SQ2 trajectories using CE region and scenario age weights."""

import argparse
from collections import defaultdict
import csv
from pathlib import Path
from platform import python_version

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np

from run_sq2 import FUTURE, HERE, prepare, add_seasonal_prices, select_profiles, sha, sq1, verify_trajectory


REFERENCE = "S0_fixed_2025"
YEARS = tuple(range(2026, 2031))
BOOTSTRAPS = 12000


def write_rows(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def weights():
    base = HERE.parent / "scenarios-2025-h1"
    import sys
    sys.path.insert(0, str(base))
    from compute_2025_scenarios import load, pin, survey_cells, verify_frozen_cells

    sq2 = load(HERE.parent / "calculate_sq2.py")
    pin(sq2.BUILDER, sq2.BUILDER_SHA)
    builder = load(sq2.BUILDER)
    regions = list(builder.REGIONS.values())
    cells, members, _ = survey_cells(sq2, builder, regions)
    verified = verify_frozen_cells(sq2, cells, regions)
    assert verified == 16
    assert tuple(sq2.KEYS) == tuple(sq1.KEYS)
    periods = ("2025 Q1", "2025 Q2")
    region_weight = {}
    for age in sq2.AGES:
        counts = {region: sum(cells[q, age, region][-1] for q in periods) for region in regions}
        assert all(value > 0 for value in counts.values())
        region_weight[age] = {region: count / sum(counts.values()) for region, count in counts.items()}
    ages = HERE / "annual-age-paths-v2" / "annual-age-weights.csv"
    age_receipt = sq1.read(ages.parent / "receipt.json")
    assert sha(ages) == age_receipt["output_sha256"][ages.name]
    by_scenario = defaultdict(dict)
    for row in sq1.rows(ages):
        if int(row["year"]) in YEARS:
            key = row["scenario"], int(row["year"])
            by_scenario[key][row["age"]] = float(row["weight"])
    assert len(by_scenario) == 25 and all(set(w) == set(region_weight) for w in by_scenario.values())
    assert all(abs(sum(w.values())-1) < 1e-12 for w in by_scenario.values())
    return by_scenario, region_weight, members


def cells_from_completed_run(batch, groups):
    receipt = sq1.read(batch / "completion.json")
    assert receipt["accepted_households"] == 500 and receipt["accepted_predictions"] == 500*len(FUTURE)
    prices, gas = prepare()
    add_seasonal_prices(prices)
    cells, counters = {}, defaultdict(int)
    for key, group in groups.items():
        trajectories = []
        for entry in group:
            record = verify_trajectory(entry, batch, prices, gas)
            rows = record["quarters"]
            counters["calls"] += sum(r["attempts"] for r in rows)
            counters["nonzero_adjustment_rows"] += sum(any(r["adjustments_pct"]) for r in rows)
            counters["cap_scaled_rows"] += sum(r["scaled"] for r in rows)
            sample = np.array([r["gemma"] for r in rows[2:]], dtype=float).reshape(len(YEARS), 4, -1)
            trajectories.append(sample.sum(axis=1))
        cells[key] = np.stack(trajectories)
    return cells, dict(counters)


def bootstrap_age_means(cells, region_weights, n_boot):
    rng = np.random.default_rng(20261114)
    means, bootstrap = {}, {}
    for age, weights_by_region in region_weights.items():
        observed = np.zeros((len(YEARS), 8))
        resampled = np.zeros((n_boot, len(YEARS), 8))
        for region, weight in weights_by_region.items():
            paths = cells[region, age]
            n = len(paths)
            counts = rng.multinomial(n, np.full(n, 1/n), size=n_boot) / n
            observed += weight*paths.mean(axis=0)
            resampled += weight*np.einsum("bi,iyc->byc", counts, paths, optimize=True)
        means[age], bootstrap[age] = observed, resampled
    return means, bootstrap


def comparisons(age_scenarios, means, bootstrap):
    totals, categories = [], []
    for (scenario, year), weights_by_age in age_scenarios.items():
        j = YEARS.index(year)
        base_ages = age_scenarios[REFERENCE, year]
        current = sum(weight*means[age][j] for age, weight in weights_by_age.items())
        base = sum(weight*means[age][j] for age, weight in base_ages.items())
        delta = current-base
        d_boot = sum((weight-base_ages[age])*bootstrap[age][:, j] for age, weight in weights_by_age.items())
        total, base_total = current.sum(), base.sum()
        lo, hi = np.percentile(d_boot.sum(axis=1), [2.5, 97.5])
        assert base_total > 0 and total > 0
        assert abs(delta.sum()-(total-base_total)) < 1e-8
        fixed = scenario == REFERENCE
        if fixed:
            assert delta.sum() == lo == hi == 0
        common = dict(year=year, scenario=scenario, share_65_plus_pct=weights_by_age["65+"]*100)
        totals.append(dict(**common, spending_nominal_usd_per_cu=total, difference_usd=delta.sum(),
                           difference_pct=100*delta.sum()/base_total,
                           diff_bootstrap_p025_usd=None if fixed else lo,
                           diff_bootstrap_p975_usd=None if fixed else hi))
        lows, highs = np.percentile(d_boot, [2.5, 97.5], axis=0)
        for i, category in enumerate(sq1.KEYS):
            categories.append(dict(**common, category=category, spending_nominal_usd_per_cu=current[i],
                                   difference_usd=delta[i], spending_share_pct=100*current[i]/total,
                                   share_difference_pp=100*(current[i]/total-base[i]/base_total),
                                   diff_bootstrap_p025_usd=None if fixed else lows[i],
                                   diff_bootstrap_p975_usd=None if fixed else highs[i]))
    return totals, categories


def draw(path, rows):
    plt.rcParams.update({"font.family": "Arial", "pdf.fonttype": 42})
    fig, axis = plt.subplots(figsize=(8.4, 4.6), layout="constrained")
    for change, color in zip((5, 10, 15), ("#207E90", "#3B5CA4", "#864087"), strict=True):
        values = sorted((row for row in rows if row["scenario"] == f"S{change}_pp_by_2030"),
                        key=lambda row: row["year"])
        assert tuple(row["year"] for row in values) == YEARS
        estimates = np.asarray([row["difference_usd"] for row in values])
        lo = np.asarray([row["diff_bootstrap_p025_usd"] for row in values])
        hi = np.asarray([row["diff_bootstrap_p975_usd"] for row in values])
        assert np.all(np.isfinite([lo, hi, estimates])) and np.all(lo < hi)
        band = axis.fill_between(YEARS, lo, hi, color=color, alpha=.38, linewidth=0)
        vertices = band.get_paths()[0].vertices
        for year, lower, upper in zip(YEARS, lo, hi, strict=True):
            assert np.isclose(vertices[vertices[:, 0] == year, 1].min(), lower, atol=1e-9, rtol=0)
            assert np.isclose(vertices[vertices[:, 0] == year, 1].max(), upper, atol=1e-9, rtol=0)
        axis.plot(YEARS, estimates, color=color, linewidth=.8, label=f"+{change} pp by 2030")
        if change == 15:
            detail = axis.inset_axes([.66, .795, .30, .12])
            detail.fill_between(YEARS, lo-estimates, hi-estimates, color=color, alpha=.38, linewidth=0)
            detail.axhline(0, color=color, linewidth=.8)
            detail.set(title="+15 pp · 95% band detail", xticks=[2026, 2030], yticks=[-8, 0, 8],
                       ylim=(-9, 9), ylabel="USD from estimate")
            detail.title.set_fontsize(8)
            detail.yaxis.label.set_fontsize(7)
            detail.tick_params(labelsize=7, length=2, pad=2)
            detail.spines[["top", "right"]].set_visible(False)
    axis.axhline(0, color="#45494D", linewidth=1, linestyle="--", label="Fixed 2025 age mix")
    axis.set_xticks(YEARS)
    axis.set_ylabel("Change in annual spending (USD per consumer unit)")
    axis.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{'−' if x < 0 else ''}${abs(x):,.0f}"))
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False)
    for extension in ("png", "pdf"):
        fig.savefig(path / f"sq2-annual-spending-difference.{extension}", dpi=300)
    plt.close(fig)


def redraw(source, output):
    totals = source / "annual-scenario-totals.csv"
    receipt = sq1.read(source / "receipt.json")
    assert sha(totals) == receipt["output_sha256"][totals.name]
    rows = sq1.rows(totals)
    assert len(rows) == 25
    for row in rows:
        row["year"] = int(row["year"])
        for field in ("difference_usd", "diff_bootstrap_p025_usd", "diff_bootstrap_p975_usd"):
            row[field] = float(row[field]) if row[field] else None
        if row["scenario"] == REFERENCE:
            assert row["difference_usd"] == 0
            assert row["diff_bootstrap_p025_usd"] is row["diff_bootstrap_p975_usd"] is None
    output.mkdir()
    draw(output, rows)
    result = dict(source_csv_sha256=sha(totals), source_receipt_sha256=sha(source / "receipt.json"),
                  python=python_version(), matplotlib=matplotlib.__version__,
                  rendered_scenarios=3, tested_interval_endpoints=30,
                  baseline_interval=None, model_calls=0, bootstrap_draws=receipt["bootstrap_draws"],
                  output_sha256={p.name: sha(p) for p in sorted(output.iterdir())})
    sq1.write(output / "receipt.json", result)
    print(result, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path, nargs="?")
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument("--check-weights", action="store_true")
    parser.add_argument("--redraw-only", action="store_true", help="Use saved totals and intervals from a completed report")
    args = parser.parse_args()
    if args.redraw_only:
        if not args.batch or not args.output:
            parser.error("Pass the saved report and new figure directory")
        redraw(args.batch, args.output)
        return
    age_scenarios, region_weights, members = weights()
    groups = select_profiles()
    assert set(groups) == {(region, age) for age, rm in region_weights.items() for region in rm}
    if args.check_weights:
        print(f"Checked {len(groups)} CE region-age cells and {len(age_scenarios)} year-scenario weights.")
        return
    if not args.batch or not args.output:
        parser.error("Pass batch and output paths")
    cells, counters = cells_from_completed_run(args.batch, groups)
    means, bootstrap = bootstrap_age_means(cells, region_weights, BOOTSTRAPS)
    totals, categories = comparisons(age_scenarios, means, bootstrap)
    assert len(totals) == 25 and len(categories) == 200
    out = args.output
    out.mkdir()
    write_rows(out/"annual-scenario-totals.csv", totals)
    write_rows(out/"annual-scenario-categories.csv", categories)
    write_rows(out/"regional-weights.csv", [dict(age=age, region=region, weight=weight, n=len(groups[region, age]))
               for age, rw in region_weights.items() for region, weight in rw.items()])
    draw(out, totals)
    sq1.write(out/"receipt.json", dict(counters=counters, trajectories=500, trajectory_quarters=len(FUTURE),
              forecast_quarters=20, bootstrap_draws=BOOTSTRAPS, ce_2025_archive_members=members,
              batch_completion_sha256=sha(args.batch/"completion.json"),
              output_sha256={p.name: sha(p) for p in out.iterdir()}))
    print(counters, [r for r in totals if r["year"] == 2030], flush=True)


if __name__ == "__main__":
    main()
