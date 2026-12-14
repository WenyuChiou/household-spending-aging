"""Verify the paired model results and rebuild the SQ2 and SQ3 figures."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator, PercentFormatter

from prepare_vehicle_fuel import OUT, SEEDS, ext, load, rows, sha, write_rows

REGIONS = ("Northeast", "Midwest", "South", "West", "United States")
MODES = ("one_way", "two_way", "feedback_difference")
COLORS = {5: "#255887", 10: "#16756a", 15: "#a34333"}
TOTAL = "total_usd_per_cu"
GAP = "change_pct_of_fixed_preset"


def read_verified_results(use_preliminary):
    if use_preliminary:
        folder = OUT / "preliminary-two-seeds"
        proof = load(folder / "receipt.json")
        seeds = tuple(proof["completed_seeds"])
        assert seeds == SEEDS[:2]
        markets, estimates = "market-paths.csv", "paired-forecasts-by-seed.csv"
        annual = proof["annual_2030"]
    else:
        folder = OUT
        proof = load(OUT / "results-verified.json")
        seeds = tuple(proof["seeds"])
        assert seeds == SEEDS and proof["verified"] is True
        assert proof["household_rows"] == 80_000 * len(seeds)
        assert proof["market_rows"] == 160 * len(seeds)
        assert proof["unique_llm_decisions"] == 46_000 * len(seeds)
        markets, estimates = "markets-across-seeds.csv", "spending-by-seed.csv"
        annual = proof["result_2030"]
    assert proof["ce_2026_read"] is False
    assert proof["temperature"] == .7 and proof["macro_path"] == "cbo"
    for name, digest in proof["outputs"].items():
        assert sha(folder / name) == digest, name
    market = {(int(r["seed"]), r["period"], int(r["age_shift_pp"]), int(r["feedback"])): r
              for r in rows(folder / markets)}
    gaps = {(int(r["seed"]), r["period"], r["metric"], int(r["age_shift_pp"]), r["comparison"]): r
            for r in rows(folder / estimates)}
    assert len(market) == 160 * len(seeds)
    assert len(gaps) == 600 * len(seeds)
    return seeds, market, gaps, annual


def regional_levels(seeds, market):
    cohort = {(r["quarter"], r["model_household"]): r
              for r in rows(OUT / "vehicle-fuel-anchors.csv")}
    design = load(OUT / "design.json")
    assert sha(OUT / "vehicle-fuel-anchors.csv") == design["input_hashes"]["vehicle-fuel-anchors.csv"]
    amounts = defaultdict(list)
    for seed in seeds:
        folder = OUT / f"seed-{seed}"
        receipt = load(folder / "receipt.json")
        path = folder / "households.csv"
        assert receipt["household_rows"] == 80_000
        assert sha(path) == receipt["artifacts"][path.name]
        for row in rows(path):
            q = row["quarter"]
            h = cohort[q, row["household"]]
            key = (seed, q, int(row["shift_pp"]), int(row["feedback"]))
            bill = float(row["gasoline_spending"]) + float(h["frozen_nongas_dollars"])
            amounts[key, h["region"]].append(bill * float(row["population_weight"]))
    level = {key: math.fsum(value) for key, value in amounts.items()}
    assert len(level) == 160 * len(seeds) * 4
    for key, record in market.items():
        level[key, "United States"] = math.fsum(level[key, region] for region in REGIONS[:4])
        assert math.isclose(level[key, "United States"], float(record[TOTAL]), abs_tol=1e-8)
    return level


def regional_bands(seeds, level, gaps):
    data = []
    for q in ext.QUARTERS:
        for region in REGIONS:
            for shift in ext.SHIFTS[1:]:
                paired = {m: [] for m in MODES}
                for seed in seeds:
                    base = level[(seed, q, 0, 0), region]
                    single = 100 * (level[(seed, q, shift, 0), region] - base) / base
                    coupled = 100 * (level[(seed, q, shift, 1), region] -
                                     level[(seed, q, 0, 1), region]) / base
                    for mode, value in zip(MODES, (single, coupled, coupled-single), strict=True):
                        if region == "United States":
                            expected = float(gaps[seed, q, TOTAL, shift, mode][GAP])
                            assert math.isclose(expected, value, abs_tol=1e-10)
                        paired[mode].append(value)
                for mode, values in paired.items():
                    data.append(dict(quarter=q, region=region, shift_pp=shift, comparison=mode,
                                     median=median(values), low=min(values), high=max(values)))
    assert len(data) == 900
    return data


def plot_regional(records, dest, basenames):
    result = {(r["quarter"], r["region"], int(r["shift_pp"]), r["comparison"]): r
              for r in records}
    plt.rcParams.update({"font.family": "Arial", "font.size": 12, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": "#a5b4c0",
                         "axes.labelcolor": "#1c2933", "pdf.fonttype": 42})
    total_gaps = [r for r in records if r["comparison"] in MODES[:2]]
    lower = math.floor(min(float(r["low"]) for r in total_gaps)) - .15
    upper = max(.35, max(float(r["high"]) for r in total_gaps) + .15)
    for mode, name in zip(MODES[:2], basenames, strict=True):
        fig = plt.figure(figsize=(10.65, 8.1))
        grid = fig.add_gridspec(3, 2, height_ratios=[1, 1, 1.12])
        axes = [fig.add_subplot(grid[i//2, i%2]) for i in range(4)]
        axes.append(fig.add_subplot(grid[2, :]))
        fig.subplots_adjust(left=.134, right=.983, bottom=.154, top=.955, wspace=.24, hspace=.43)
        for i, (ax, region) in enumerate(zip(axes, REGIONS, strict=True)):
            ax.axhline(0, color="#454f5b", lw=.85, zorder=1)
            for shift, color in COLORS.items():
                plot_data = [result[q, region, shift, mode] for q in ext.QUARTERS]
                xs = range(len(plot_data))
                lower_edge = [float(r["low"]) for r in plot_data]
                center = [float(r["median"]) for r in plot_data]
                upper_edge = [float(r["high"]) for r in plot_data]
                assert all(lo <= mid <= hi for lo, mid, hi in zip(lower_edge, center, upper_edge, strict=True))
                ax.fill_between(xs, lower_edge, upper_edge, color=color, alpha=.34, lw=0, zorder=2)
                for edge in (lower_edge, upper_edge):
                    ax.plot(xs, edge, color=color, lw=.45, alpha=.53, zorder=3)
                ax.plot(xs, center, color=color, lw=.75, zorder=4)
            ax.set_xlim(-.20, 19.30)
            ax.set_ylim(lower, upper)
            ax.set_title(f"({chr(ord('a')+i)}) {region}", loc="left",
                         fontsize=14, fontweight="bold", pad=5)
            ax.set_xticks(range(0, 20, 4), [str(y) for y in range(2026, 2031)])
            ax.tick_params(labelbottom=i >= 2, length=3.5, color="#7a8b9c")
            ax.yaxis.set_major_locator(MultipleLocator(2))
            ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
            ax.grid(axis="y", color="#dde6ec", linewidth=.75)
            ax.set_axisbelow(True)
        fig.supylabel("Spending difference from the fixed age mix (%)", x=.032, fontsize=14)
        fig.supxlabel("Year", y=.103, fontsize=13)
        handles = [(Patch(facecolor=color, alpha=.34, edgecolor="none"),
                    Line2D([0], [0], color=color, lw=1.2)) for color in COLORS.values()]
        fig.legend(handles, [f"+{s} pp" for s in COLORS],
                   handler_map={tuple: HandlerTuple(ndivide=1)},
                   loc="lower center", bbox_to_anchor=(.55, .034),
                   ncol=3, frameon=False, fontsize=12.5)
        for fmt in ("png", "pdf"):
            fig.savefig(dest / f"{name}.{fmt}", dpi=220)
        plt.close(fig)
    return [lower, upper]


def annual_details(seeds, market, gaps):
    # National results are weighted dollars per consumer unit.
    count = float(load(OUT / "design.json")["national_household_units"])
    gallons_scale = 1e9 / count
    records = []
    active = ext.QUARTERS[2:]
    for shift in ext.SHIFTS[1:]:
        for seed in seeds:
            part = defaultdict(list)
            for q in ext.QUARTERS:
                def change(age_shift):
                    preset, feedback = (market[seed, q, age_shift, m] for m in (0, 1))
                    p0, p1 = (float(r["retail_gasoline_price"]) for r in (preset, feedback))
                    q0, q1 = (float(r["gallons_billion"]) * gallons_scale for r in (preset, feedback))
                    return (p1-p0) * (q1+q0) / 2, (q1-q0) * (p1+p0) / 2
                a, b = change(shift), change(0)
                p, v = a[0]-b[0], a[1]-b[1]
                extra = float(gaps[seed, q, TOTAL, shift, "feedback_difference"]["change_vs_fixed_usd_per_cu"])
                assert math.isclose(p + v, extra, abs_tol=1e-8), (seed, q, shift, p, v, extra)
                if q in ext.QUARTERS[:2]:
                    assert abs(extra) < 1e-7
                if q.startswith("2030"):
                    part["price"].append(p)
                    part["quantity"].append(v)
            feedback_2030 = [market[seed, q, shift, 1]["historical_stock_position"]
                             for q in ext.QUARTERS if q.startswith("2030")]
            annual = gaps[seed, "2030", TOTAL, shift, "feedback_difference"]
            price = math.fsum(part["price"])
            quantity = math.fsum(part["quantity"])
            extra = float(annual["change_vs_fixed_usd_per_cu"])
            assert math.isclose(price + quantity, extra, abs_tol=1e-8)
            fuel_fixed = float(gaps[seed, "2030", "gasoline_usd_per_cu", 0, "two_way"]["level_usd_per_cu"])
            fuel_aging = float(gaps[seed, "2030", "gasoline_usd_per_cu", shift, "two_way"]["level_usd_per_cu"])
            total_fixed = float(gaps[seed, "2030", TOTAL, 0, "two_way"]["level_usd_per_cu"])
            months = [q for q in ext.QUARTERS if q.startswith("2030")]
            gallons_fixed = math.fsum(float(market[seed, q, 0, 1]["gallons_billion"]) for q in months)
            gallons_aging = math.fsum(float(market[seed, q, shift, 1]["gallons_billion"]) for q in months)
            records.append(dict(seed=seed, age_shift_pp=shift, price_usd_per_cu=price,
                                fixed_fuel_share_pct=100 * fuel_fixed / total_fixed,
                                fuel_spending_gap_pct=100 * (fuel_aging / fuel_fixed - 1),
                                fuel_quantity_gap_pct=100 * (gallons_aging / gallons_fixed - 1),
                                fuel_price_gap_pct=100 * (fuel_aging * gallons_fixed / (fuel_fixed * gallons_aging) - 1),
                                quantity_usd_per_cu=quantity, extra_usd_per_cu=extra,
                                extra_pp=float(annual[GAP]),
                                stock_above_2030=feedback_2030.count("above"),
                                stock_below_2030=feedback_2030.count("below")))
    quarterly = {shift: sum(all(float(gaps[seed, q, TOTAL, shift, "feedback_difference"][GAP]) < -1e-7
                                for seed in seeds) for q in active) for shift in ext.SHIFTS[1:]}
    growth = {}
    for shift in ext.SHIFTS:
        per_seed = []
        for seed in seeds:
            annual = [float(gaps[seed, str(y), TOTAL, shift, "one_way"]["level_usd_per_cu"])
                      for y in (2026, 2030)]
            per_seed.append(100 * (annual[1] / annual[0] - 1))
        growth[shift] = per_seed
    return records, quarterly, growth


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--prepare-two-run-preview", action="store_true")
    cfg = parser.parse_args()
    seeds, market, gaps, annual = read_verified_results(cfg.prepare_two_run_preview)
    level = regional_levels(seeds, market)
    data = regional_bands(seeds, level, gaps)
    details, quarterly, growth = annual_details(seeds, market, gaps)
    dest = cfg.output
    dest.mkdir(parents=True, exist_ok=True)
    names = ("sq2-preset-five-seeds", "sq3-feedback-five-seeds")
    if cfg.prepare_two_run_preview:
        names = ("sq2-preset-two-seeds", "sq3-feedback-two-seeds")
    axis = plot_regional(data, dest, names)
    write_rows(dest / "regional-total-spending-bands.csv", data)
    write_rows(dest / "2030-feedback-components-by-seed.csv", details)
    proof = dict(seeds=list(seeds), preliminary=cfg.prepare_two_run_preview,
                 rows=len(data), shared_total_spending_axis=axis,
                 annual_2030=annual, all_negative_active_quarters=quarterly, growth_from_2026=growth,
                 annual_components=details,
                 ce_2026_read=False, outputs={p.name: sha(p) for p in sorted(dest.iterdir())
                                             if p.suffix in (".png", ".pdf", ".csv")})
    (dest / "regional-figures.json").write_text(json.dumps(proof, indent=2)+"\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in proof.items() if k not in ("annual_2030", "annual_components")}),
          flush=True)


if __name__ == "__main__":
    main()
