"""Verify all five paired seeds and produce descriptive gasoline and total-spending bands."""
from collections import defaultdict
from contextlib import closing
import json
import math
from pathlib import Path
import sqlite3
from statistics import median

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from prepare_vehicle_fuel import OUT, SEEDS, FIXED, ext, load, rows, sha, write_json, write_rows
from run_vehicle_matched import make_request, validate_reply


def close(a, b, abs_tol=1e-8):
    assert math.isclose(float(a), float(b), rel_tol=1e-11, abs_tol=abs_tol), (a, b)


def replay_one(seed, design, anchors):
    """Bind every saved result to its raw seeded response, policy arm and market accounting."""
    directory = OUT / f"seed-{seed}"
    receipt = load(directory / "receipt.json")
    assert receipt["seed"] == seed and receipt["temperature"] == .7
    assert receipt["design_sha256"] == sha(OUT / "design.json")
    assert not receipt["ce_2026_read"]
    for name, digest in receipt["artifacts"].items():
        assert sha(directory / name) == digest, (seed, name)
    published_markets = {(r["quarter"], r["scenario"], int(r["feedback"])): r for r in rows(directory / "market.csv")}
    assert len(published_markets) == 160
    grouped_households = defaultdict(list)
    for row in rows(directory / "households.csv"):
        assert int(row["seed"]) == seed and row["source"] == "temperature_07_gemma"
        grouped_households[row["quarter"], int(row["shift_pp"]), int(row["feedback"])].append(row)
    assert len(grouped_households) == 160
    scale = float(design["national_household_units"]) / 1e9
    config, refs = design["market_config"], design["market_reference"]
    effect = float(config["price_coeff"])
    coefficients = config["supply_coefficients"]
    supply_slope = coefficients["refinery_blender"] + coefficients["imports"] - coefficients["exports"]
    quarter_sequence = ["2025 Q3", "2025 Q4", *ext.QUARTERS]
    saved = {}
    used = set()
    totals = []
    past = {}
    preset_reference = {}
    with closing(sqlite3.connect((directory / "decisions.sqlite").as_uri() + "?mode=ro", uri=True)) as ledger:
        query = ("SELECT d.key, d.request, d.gallons, d.proposed, a.reply, a.http_status, a.request "
                 "FROM decisions d JOIN attempts a ON a.id=d.final_attempt_id AND a.key=d.key "
                 "WHERE d.gallons IS NOT NULL AND a.error IS NULL")
        for key, request, gallons, proposed, raw, status, actual in ledger.execute(query):
            maximum = json.loads(request)["format"]["properties"]["gallons_x100"]["maximum"]
            prediction, outcome = validate_reply(status, raw, maximum)
            assert prediction == proposed and outcome == gallons
            expected_request, issued_request = json.loads(request), json.loads(actual)
            if issued_request != expected_request:
                assert issued_request["options"]["num_predict"] == 96
                issued_request["options"]["num_predict"] = expected_request["options"]["num_predict"]
                assert issued_request == expected_request
            saved[key] = request, gallons
        counts = ledger.execute("SELECT COUNT(*), COUNT(gallons) FROM decisions").fetchone()
        assert counts == (receipt["unique_llm_decisions"],) * 2 and len(saved) == counts[0]

    for mode in (0, 1):
        for shift in ext.SHIFTS:
            population = ext.name(shift)
            inventory = dict(config["initial_stocks_billion_gal"])
            histories = defaultdict(list)
            for index, q in enumerate(ext.QUARTERS):
                past_lag, following = quarter_sequence[index:index+2]
                signal = math.log(float(refs[past_lag]["total_stock_end_billion_gal"]) / inventory[past_lag])
                base_price = float(refs[q]["eia_retail_usd_per_gal"])
                pump = base_price * math.exp(effect * mode * signal)
                inflow = float(refs[q]["net_supply_billion_gal"]) + supply_slope * min(
                    float(config["positive_signal_cap"]), max(0.0, -signal)) * int(refs[q]["days"]) / 91
                hrows = grouped_households[q, shift, mode]
                assert len(hrows) == 500 and {r["household"] for r in hrows} == set(anchors[q])
                in_gallons, fuel_dollars, all_dollars, weights = [], [], [], []
                exclusions = float(refs[q]["reference_product_supplied_billion_gal"]) - scale * math.fsum(
                    float(h["reference_gallons"]) * float(h[FIXED]) for h in anchors[q].values()
                )
                check_requests = {}
                for row in hrows:
                    ident = row["household"]
                    anchor = anchors[q][ident]
                    key, body, _ = make_request(seed, anchor, q, pump, histories[ident])
                    assert key == row["request_key"] and body == saved[key][0]
                    used.add(key)
                    quantity = saved[key][1]
                    check_requests[ident] = key
                    bill = pump * quantity
                    assert 0 <= bill <= float(anchor["fuel_budget_dollars"]) + 1e-7
                    close(row["price"], pump)
                    close(row["gallons"], quantity)
                    close(row["gasoline_spending"], bill)
                    weight = float(anchor[population])
                    close(row["population_weight"], weight)
                    weights.append(weight)
                    in_gallons.append(weight * quantity)
                    fuel_dollars.append(weight * bill)
                    all_dollars.append(weight * (bill + float(anchor["frozen_nongas_dollars"])))
                    histories[ident].append((q, quantity, pump))
                if mode == 0 and shift == 0:
                    preset_reference[q] = check_requests
                if mode == 0:
                    assert check_requests == preset_reference[q], "One-way decisions must be shared within the same seed"
                close(math.fsum(weights), 1)
                market = published_markets[q, population, mode]
                close(market["retail_usd_per_gal"], pump)
                close(market["nonhousehold_gallons"], exclusions)
                close(market["net_supply"], inflow)
                household_total = scale * math.fsum(in_gallons)
                close(market["household_gallons_billion"], household_total)
                close(market["stock_start"], inventory[following])
                end = inventory[following] + inflow - household_total - exclusions
                assert end > 0
                close(market["stock_end"], end)
                inventory[q] = end
                history = config["seasonal_actual_inventory_bounds_2010_Q1_to_2023_Q3"][q[-2:]]
                position = "above" if end > history["max"] else "below" if end < history["min"] else "within"
                assert position == market["historical_stock_position"] and market["stock_signal_quarter"] == past_lag
                fuel = math.fsum(fuel_dollars)
                total = math.fsum(all_dollars)
                close(market[ext.BIND], fuel)
                totals.append(dict(seed=seed, period=q, age_shift_pp=shift, feedback=mode,
                                   total_usd_per_cu=total, total_usd_billion=total * scale,
                                   gasoline_usd_per_cu=fuel, gallons_billion=household_total,
                                   retail_gasoline_price=pump, inventory_end_billion_gal=end,
                                   historical_stock_position=position))
    assert used == set(saved) and len(totals) == 160
    print(json.dumps({"verified_seed": seed, "arms": 8, "quarters": 20,
                      "household_rows": receipt["household_rows"], "native_replies": len(used)}), flush=True)
    return totals, receipt


def differences(levels, seeds=SEEDS):
    current = {(r["seed"], r["period"], r["age_shift_pp"], r["feedback"]): r for r in levels}
    results = []
    for seed in seeds:
        for period in (*ext.QUARTERS, *(str(y) for y in range(2026, 2031))):
            periods = [period] if "Q" in period else [q for q in ext.QUARTERS if q.startswith(period)]
            for metric in ("total_usd_per_cu", "gasoline_usd_per_cu"):
                def spend(shift, mode):
                    return math.fsum(current[seed, q, shift, mode][metric] for q in periods)
                norm = spend(0, 0)
                assert norm > 0
                for shift in ext.SHIFTS:
                    off, on = spend(shift, 0), spend(shift, 1)
                    off_gap, on_gap = off - norm, on - spend(0, 1)
                    quantities = [("one_way", off, off_gap), ("two_way", on, on_gap),
                                  ("feedback_difference", on-off, on_gap-off_gap)]
                    for mode, level, delta in quantities:
                        results.append(dict(seed=seed, period=period, metric=metric, age_shift_pp=shift,
                            comparison=mode, level_usd_per_cu=level, change_vs_fixed_usd_per_cu=delta,
                            fixed_preset_base_usd_per_cu=norm, change_pct_of_fixed_preset=100 * delta / norm))
    assert len(results) == len(seeds) * 25 * 2 * 4 * 3
    return results


def bands(values, seeds=SEEDS):
    groups = defaultdict(list)
    for row in values:
        groups[row["period"], row["metric"], row["age_shift_pp"], row["comparison"]].append(row)
    records = []
    for (period, metric, shift, mode), group in groups.items():
        assert {r["seed"] for r in group} == set(seeds)
        result = dict(period=period, metric=metric, age_shift_pp=shift, comparison=mode, seeds=len(group))
        for name in ("level_usd_per_cu", "change_vs_fixed_usd_per_cu", "change_pct_of_fixed_preset"):
            data = [r[name] for r in group]
            result.update({f"{name}_median": median(data), f"{name}_low": min(data), f"{name}_high": max(data)})
        result["seeds_with_further_reduction"] = sum(r["change_vs_fixed_usd_per_cu"] < -1e-7 for r in group)
        result["seeds_with_increase"] = sum(r["change_vs_fixed_usd_per_cu"] > 1e-7 for r in group)
        records.append(result)
    assert len(records) == 25 * 2 * 4 * 3
    return records


def plot(records, dest=None):
    by_key = {(r["period"], r["metric"], r["age_shift_pp"], r["comparison"]): r for r in records}
    palette = {0: "#5b6875", 5: "#255887", 10: "#16756a", 15: "#a34333"}
    plt.rcParams.update({"font.family": "Arial", "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#a5b4c0", "axes.labelcolor": "#1c2933",
                         "xtick.color": "#1c2933", "ytick.color": "#1c2933", "font.size": 12})
    fig, axs = plt.subplots(2, 3, figsize=(14.0, 7.5), sharex=True, layout="constrained")
    columns = [("one_way", "Preset gasoline price"), ("two_way", "Gasoline price feedback"),
               ("feedback_difference", "Added effect of feedback")]
    period_x = range(len(ext.QUARTERS))
    for i, metric in enumerate(("total_usd_per_cu", "gasoline_usd_per_cu")):
        for j, (mode, title) in enumerate(columns):
            ax = axs[i, j]
            if i == 0:
                ax.set_title(title, fontsize=14, loc="left", pad=10)
            ax.axhline(0, color=palette[0], lw=1.0, alpha=.8)
            for shift in ext.SHIFTS[1:]:
                qrows = [by_key[q, metric, shift, mode] for q in ext.QUARTERS]
                metric_name = "change_pct_of_fixed_preset"
                ax.fill_between(period_x, [r[f"{metric_name}_low"] for r in qrows],
                                [r[f"{metric_name}_high"] for r in qrows], color=palette[shift], alpha=.23, lw=0)
                ax.plot(period_x, [r[f"{metric_name}_median"] for r in qrows], color=palette[shift], lw=2.2)
            ax.set_xticks(range(0, 20, 4), [str(y) for y in range(2026, 2031)])
            ax.set_xlim(0, 19)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
            ax.grid(axis="y", color="#dce4eb", linewidth=.75)
            ax.set_axisbelow(True)
        left_y = [axs[i, j].get_ylim() for j in (0, 1)]
        for j in (0, 1):
            axs[i, j].set_ylim(min(y[0] for y in left_y), max(y[1] for y in left_y))
        title = "Total spending" if i == 0 else "Gasoline spending"
        axs[i, 0].set_ylabel(f"{title} gap (%)")
        axs[i, 2].set_ylabel("Added gap (pp)")
    legend = [Line2D([0], [0], color=palette[0], lw=1.4, label="Fixed age mix")]
    legend.extend(Line2D([0], [0], color=palette[s], lw=2, label=f"+{s} pp") for s in ext.SHIFTS[1:])
    fig.legend(handles=legend, ncol=4, loc="outside lower center", frameon=False)
    dest = dest or OUT / "gasoline-and-total-spending-bands.png"
    fig.savefig(dest, dpi=240, bbox_inches="tight")
    plt.close(fig)
    return dest


def main():
    design = load(OUT / "design.json")
    execution = load(OUT / "run-completed.json")
    assert set(map(int, execution["seeds"])) == set(SEEDS) and not execution["ce_2026_read"]
    assert sha(OUT / "vehicle-fuel-anchors.csv") == design["input_hashes"]["vehicle-fuel-anchors.csv"]
    anchors = defaultdict(dict)
    for r in rows(OUT / "vehicle-fuel-anchors.csv"):
        anchors[r["quarter"]][r["model_household"]] = r
    aggregated, receipts = [], []
    for seed in SEEDS:
        values, receipt = replay_one(seed, design, anchors)
        aggregated.extend(values)
        receipts.append(receipt)
    assert len(aggregated) == 800
    results = differences(aggregated)
    grouped = bands(results)
    files = {"markets-across-seeds.csv": aggregated, "spending-by-seed.csv": results,
             "quarterly-and-annual-bands.csv": grouped}
    for name, data in files.items():
        write_rows(OUT / name, data)
    figure = plot(grouped)
    put_2030 = [r for r in grouped if r["period"] == "2030" and r["age_shift_pp"]]
    write_rows(OUT / "2030-spending-comparison.csv", put_2030)
    summary = {
        "verified": True,
        "ce_2026_read": False,
        "seeds": list(SEEDS),
        "temperature": .7,
        "macro_path": "cbo",
        "market_rows": len(aggregated),
        "household_rows": sum(r["household_rows"] for r in receipts),
        "unique_llm_decisions": sum(r["unique_llm_decisions"] for r in receipts),
        "local_chat_requests": sum(r["local_chat_requests"] for r in receipts),
        "budget_clips": sum(r["budget_clips"] for r in receipts),
        "historical_stock_flags": sum(r["historical_stock_position"] != "within" for r in aggregated),
        "result_2030": put_2030,
        "outputs": {name: sha(OUT / name) for name in (*files, figure.name, "2030-spending-comparison.csv")},
    }
    write_json("results-verified.json", summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "result_2030"}), flush=True)


if __name__ == "__main__":
    main()


