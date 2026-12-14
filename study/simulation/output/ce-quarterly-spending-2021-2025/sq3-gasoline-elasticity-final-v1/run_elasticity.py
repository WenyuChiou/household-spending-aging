"""Run the frozen SQ3 four arms at three deterministic household elasticities."""
from collections import defaultdict
import argparse
import calendar
from hashlib import sha256
from pathlib import Path
import math
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PRIOR = ROOT / "sq3-gasoline-dynamic-pilot-v1"
APPROVED = ROOT / "sq3-gasoline-supply-response-v1"
PREFLIGHT = ROOT / "sq3-gasoline-preflight-v1" / "preflight-audit.json"
sys.path.insert(0, str(APPROVED))
from fit_supply import hash_file, load_json, read_rows, write_json, write_rows

FIXED, AGING = "S0_fixed_2025", "S10_pp_by_2030"
ARMS = tuple((pop, feedback) for pop in (FIXED, AGING) for feedback in (0, 1))
ELASTICITIES = (-.25, -.14, -.43)
QUARTERS = tuple(f"{year} Q{quarter}" for year in range(2026, 2031) for quarter in range(1, 5))
KEYS = ("retail_usd_per_gal", "household_gallons_billion", "gasoline_spending_usd_per_cu")
BASE_FIELDS = ("reference_gallons", "frozen_nongas_dollars", "spending_cap", "fuel_budget_dollars", FIXED, AGING)


def check_close(x, y, tolerance=1e-9):
    if not math.isclose(float(x), float(y), abs_tol=tolerance, rel_tol=1e-12):
        raise ValueError((x, y))


def pinned_inputs():
    p = load_json(PREFLIGHT)
    assert p["preflight_status"] == "READY_CONDITIONAL_MECHANISM"
    assert p["model_calls"] == p["new_simulations"] == 0 and not p["ce_2026_read"]
    pins = p["files_verified"]

    def frozen(path):
        assert hash_file(path) == pins[path.relative_to(ROOT).as_posix()]
        return path

    receipt = load_json(frozen(APPROVED / "outputs" / "receipt.json"))
    pilot_receipt = load_json(frozen(PRIOR / "outputs" / "receipt.json"))
    assert receipt["demand_elasticity"] == ELASTICITIES[0]
    assert receipt["model_calls"] == 0 and not receipt["ce_2026_read"]
    reference = {r["quarter"]: r for r in read_rows(frozen(PRIOR / "outputs" / "national-gasoline-reference.csv"))}
    assert [r["quarter"] for r in reference.values() if r["row_type"] == "conditional_projection"] == list(QUARTERS)
    prior_state = receipt["initial_stocks_billion_gal"]
    assert set(prior_state) == {"2025 Q3", "2025 Q4"}
    for q, stock in prior_state.items():
        check_close(stock, reference[q]["total_stock_end_billion_gal"])

    cohorts = defaultdict(list)
    for x in read_rows(frozen(PRIOR / "outputs" / "household-gasoline-anchors.csv")):
        cohorts[x["quarter"]].append(x)
    assert len(cohorts) == 20 and all(len(h) == 500 for h in cohorts.values())
    identities = {frozenset((r["model_household"],r["region"],r["reference_age"]) for r in h)
                  for h in cohorts.values()}
    assert len(identities) == 1 and len(next(iter(identities))) == 500
    frozen_households = {}
    for quarter, hh in cohorts.items():
        for row in hh:
            check_close(row["price_ref"], reference[quarter]["eia_retail_usd_per_gal"])
        matrix = np.asarray([[float(h[k]) for k in BASE_FIELDS] for h in hh]).T
        check_close(math.fsum(matrix[4]), 1.)
        check_close(math.fsum(matrix[5]), 1.)
        frozen_households[quarter] = matrix
    predecessor = read_rows(frozen(APPROVED / "outputs" / "four-arm-market-results.csv"))
    assert len(predecessor) == 80
    return receipt, pilot_receipt, reference, frozen_households, predecessor, pins


def simulate(elasticity, config, pilot, reference, cohorts):
    start = config["initial_stocks_billion_gal"]
    states = ("2025 Q3", "2025 Q4", *QUARTERS)
    us_units = pilot["reference_consumer_units"]
    beta = config["price_coeff"]
    gamma = config["supply_coefficients"]
    coefficients = np.asarray([gamma[k] for k in ("refinery_blender", "imports", "exports")])
    bounds = config["seasonal_actual_inventory_bounds_2010_Q1_to_2023_Q3"]
    cap = config["positive_signal_cap"]
    history = {arm: dict(start) for arm in ARMS}
    output = []
    for i, q in enumerate(QUARTERS):
        prior, lag = states[i + 1], states[i]
        assert prior < q and lag < prior
        ref = reference[q]
        p0, out0, net0 = (float(ref[k]) for k in ("eia_retail_usd_per_gal",
                                                   "reference_product_supplied_billion_gal",
                                                   "net_supply_billion_gal"))
        stock0 = float(reference[lag]["total_stock_end_billion_gal"])
        days = int(ref["days"])
        demand0, nonfuel, cap_total, gas_budget, w0, w10 = cohorts[q]
        other_market = out0 - math.fsum(demand0 * w0) * us_units / 1e9
        assert p0 > 0 and other_market > 0
        for population, feedback in ARMS:
            stocks = history[population, feedback]
            pressure = math.log(stock0 / stocks[lag])
            supply_input = min(cap, max(0., -pressure))
            production, imports, exports = coefficients * supply_input * days / 91
            net = net0 + production + imports - exports
            price = p0 * math.exp(beta * pressure) if feedback else p0
            desired = demand0 * (price / p0) ** elasticity
            gallons = np.minimum(desired, gas_budget / price)
            spending = price * gallons
            assert np.all(gallons >= 0) and np.all(nonfuel + spending <= cap_total + 1e-7)
            weights = w0 if population == FIXED else w10
            household_use = math.fsum(weights * gallons) * us_units / 1e9
            market_use = household_use + other_market
            stock_start = stocks[prior]
            stock_end = stock_start + net - market_use
            assert np.isfinite(stock_end) and stock_end > 0 and price > 0 and net > 0
            stocks[q] = stock_end
            low, high = (bounds[q[-2:]][k] for k in ("min","max"))
            label = "above" if stock_end > high else "below" if stock_end < low else "within"
            output.append(dict(
                elasticity=elasticity, quarter=q, scenario=population, feedback=feedback, days=days,
                retail_usd_per_gal=price, household_gallons_billion=household_use,
                gasoline_spending_usd_per_cu=math.fsum(weights * spending),
                market_stock_start_billion_gal=stock_start, market_stock_end_billion_gal=stock_end,
                market_net_supply_billion_gal=net, market_gallons_billion=market_use,
                stock_signal_quarter=lag, price_stock_tightness=pressure,
                supply_signal_applied=supply_input, supply_signal_capped=int(-pressure > cap),
                historical_stock_lower_billion_gal=low, historical_stock_upper_billion_gal=high,
                historical_stock_position=label, budget_caps_n=int(np.sum(gallons+1e-8 < desired)),
            ))
    return output


def comparisons(rows):
    result = []
    annual = []
    for elasticity in ELASTICITIES:
        for feedback in (0, 1):
            index = {(r["quarter"],r["scenario"]): r for r in rows
                     if r["elasticity"] == elasticity and r["feedback"] == feedback}
            for q in QUARTERS:
                base, older = (index[q, s] for s in (FIXED,AGING))
                result.append(dict(elasticity=elasticity, feedback=feedback, quarter=q, days=older["days"],
                                   **{f"gap_{key}":older[key]-base[key] for key in KEYS}))
            year_rows = result[-4:]
            assert year_rows[0]["quarter"] == "2030 Q1" and sum(r["days"] for r in year_rows) == 365
            annual.append(dict(
                elasticity=elasticity, feedback=feedback, year=2030,
                price_gap_cents_per_gallon=100*math.fsum(r["days"]*r[f"gap_{KEYS[0]}"] for r in year_rows)/365,
                household_volume_gap_billion_gal=math.fsum(r[f"gap_{KEYS[1]}"] for r in year_rows),
                spend_gap_usd_per_cu=math.fsum(r[f"gap_{KEYS[2]}"] for r in year_rows),
            ))
    return result, annual


def sign(x):
    return 0 if abs(x) <= 1e-9 else 1 if x > 0 else -1


def plot_stocks(rows, bounds, initial, out):
    plt.rcParams.update({"font.family":"Arial","font.size":12,"axes.spines.top":False,
                         "axes.spines.right":False,"legend.frameon":False,"pdf.fonttype":42})
    figure, panels = plt.subplots(1, 2, figsize=(12.8, 4.65), sharey=True)
    colors = {-.25:"#1B5E99",-.14:"#B35E23",-.43:"#267C63"}
    lines = {-.25:"-",-.14:"--",-.43:"-."}
    x = np.arange(-1, 20)
    labels = ["Q4",*[q[-2:] for q in QUARTERS]]
    lower = [bounds[q]["min"] for q in labels]
    upper = [bounds[q]["max"] for q in labels]
    for feedback, ax in enumerate(panels):
        ax.fill_between(x,lower,upper,color="#E7EAEE",zorder=0)
        fixed = [r for r in rows if r["scenario"] == FIXED and r["feedback"] == feedback and r["elasticity"] == -.25]
        ax.plot(x,[initial,*[r["market_stock_end_billion_gal"] for r in fixed]],color="#7C838D",lw=1.4)
        plotted = ELASTICITIES if feedback else (ELASTICITIES[0],)
        for e in plotted:
            subset = [r for r in rows if r["scenario"] == AGING and r["feedback"] == feedback and r["elasticity"] == e]
            assert len(subset) == 20
            color = colors[e] if feedback else "#1B5E99"
            ax.plot(x,[initial,*[r["market_stock_end_billion_gal"] for r in subset]],color=color,
                    ls=lines[e],lw=2)
            flagged = [(i,r["market_stock_end_billion_gal"]) for i,r in enumerate(subset)
                       if r["historical_stock_position"] != "within"]
            if flagged:
                a,b = zip(*flagged, strict=True)
                ax.plot(a,b,ls="none",marker="o",mec=color,mfc="white",ms=4.2,zorder=5)
        outside_fixed = [(i,r["market_stock_end_billion_gal"]) for i,r in enumerate(fixed)
                         if r["historical_stock_position"] != "within"]
        if outside_fixed:
            a,b = zip(*outside_fixed, strict=True)
            ax.plot(a,b,ls="none",marker="o",mec="#7C838D",mfc="white",ms=4.2,zorder=5)
        ax.set_title(("External price · all elasticities overlap","With price feedback")[feedback],
                     loc="left",weight="bold",fontsize=13)
        ax.set_xticks([-1,3,7,11,15,19],[f"{y} Q4" for y in range(2025,2031)])
        ax.grid(axis="y",color="#E8EBEF",linewidth=.65)
        ax.set_axisbelow(True)
    panels[0].set_ylabel("Billion U.S. gallons")
    handles = [Patch(facecolor="#E7EAEE",label="EIA same-quarter historical range"),
               Line2D([],[],lw=1.6,color="#7C838D",label="Fixed age mix"),
               Line2D([],[],ls="none",marker="o",mec="#272E34",mfc="white",label="Outside historical range")]
    for e in ELASTICITIES:
        handles.append(Line2D([],[],color=colors[e],ls=lines[e],lw=2,
                              label=f"+10 pp mix · elasticity {e:.2f}".replace("-", "−")))
    figure.suptitle("U.S. gasoline inventories across demand assumptions", x=.07, y=.976,
                    ha="left",weight="bold",fontsize=20)
    figure.legend(handles=handles, ncol=3, loc="upper left",bbox_to_anchor=(.063,.90),fontsize=10)
    figure.subplots_adjust(left=.071,right=.981,bottom=.14,top=.718,wspace=.10)
    for ext in ("png","pdf"):
        figure.savefig(out / f"sq3-inventory-elasticity.{ext}",dpi=300)
    plt.close(figure)


def main(out):
    config,pilot,ref,cohorts,predecessor,pins = pinned_inputs()
    rows = [r for elasticity in ELASTICITIES for r in simulate(elasticity, config, pilot, ref, cohorts)]
    assert len(rows) == 240
    for now, old in zip(rows[:80],predecessor,strict=True):
        assert (now["quarter"],now["scenario"],now["feedback"]) == (old["quarter"],old["scenario"],int(old["feedback"]))
        for k in (*KEYS,"market_stock_start_billion_gal","market_stock_end_billion_gal",
                  "market_net_supply_billion_gal","market_gallons_billion"):
            check_close(now[k],old[k])
    by_key = {(r["elasticity"],r["quarter"],r["scenario"],r["feedback"]): r for r in rows}
    for r in rows:
        if r["feedback"] == 0 or r["scenario"] == FIXED:
            baseline = by_key[-.25,r["quarter"],r["scenario"],r["feedback"]]
            for key in (*KEYS,"market_stock_end_billion_gal"):
                check_close(r[key],baseline[key])
    pairs, annual = comparisons(rows)
    flags = [{k:r[k] for k in ("elasticity","quarter","scenario","feedback","historical_stock_position",
                               "market_stock_end_billion_gal","historical_stock_lower_billion_gal",
                               "historical_stock_upper_billion_gal")}
             for r in rows if r["historical_stock_position"]!="within"]
    directions = {}
    historic = {}
    for e in ELASTICITIES:
        history = {}
        for feedback in (0,1):
            age = [r for r in rows if r["elasticity"] == e and r["scenario"] == AGING and r["feedback"] == feedback]
            history[str(feedback)] = {
                "Q4_2030_stock":age[-1]["market_stock_end_billion_gal"],
                "above":[r["quarter"] for r in age if r["historical_stock_position"]=="above"],
                "below":[r["quarter"] for r in age if r["historical_stock_position"]=="below"],
                "after_2028_Q4_above":[r["quarter"] for r in age if r["quarter"] >= "2028 Q4" and r["historical_stock_position"]=="above"],
                "cap_binding":[r["quarter"] for r in age if r["supply_signal_capped"]],
            }
        historic[str(e)] = history
        b = {r["quarter"]:r for r in pairs if r["elasticity"] == e and r["feedback"] == 0}
        a = {r["quarter"]:r for r in pairs if r["elasticity"] == e and r["feedback"] == 1}
        directions[str(e)] = dict(
            quarter_gaps={k:[sign(a[q][f"gap_{k}"]) for q in QUARTERS] for k in KEYS},
            incremental_price_feedback={k:[sign(a[q][f"gap_{k}"]-b[q][f"gap_{k}"]) for q in QUARTERS] for k in KEYS},
        )
    out.mkdir()
    write_rows(out/"market-paths.csv",rows)
    write_rows(out/"quarterly-paired-gaps.csv",pairs)
    write_rows(out/"2030-comparison.csv",annual)
    write_rows(out/"historical-range-flags.csv",flags)
    plot_stocks(rows,config["seasonal_actual_inventory_bounds_2010_Q1_to_2023_Q3"],
                config["initial_stocks_billion_gal"]["2025 Q4"],out)
    receipt = dict(
        python=sys.version.split()[0], new_model_calls=0, gemma_calls=0, ce_2026_read=False,
        elasticities=ELASTICITIES, scientific_use="conditional mechanism comparison",
        households=500, quarters=20, arms_per_elasticity=4, household_calculations=120000,
        market_rows=len(rows), paired_rows=len(pairs), predecessor_80_rows_reproduced=True,
        same_start=config["initial_stocks_billion_gal"], history_range=config["seasonal_actual_inventory_bounds_2010_Q1_to_2023_Q3"],
        elasticity_only_varied=True, stock_comparison=historic, annual_2030=annual, signs=directions,
        any_direction_change=any(r!=directions[str(ELASTICITIES[0])] for r in directions.values()),
        input_preflight_sha256=hash_file(PREFLIGHT), code_sha256=hash_file(Path(__file__)),
        sources_verified={k:v for k,v in pins.items() if any(g in k for g in (
            "household-gasoline-anchors.csv","national-gasoline-reference.csv","four-arm-market-results.csv","/outputs/receipt.json"))},
        artifacts={p.name:hash_file(p) for p in out.iterdir()},
    )
    write_json(out/"receipt.json",receipt)
    print("120000 household calculations; 240 market rows; predecessor 80 market rows reproduced")
    print("Any quarterly change of direction:",receipt["any_direction_change"])
    for r in annual:
        print("2030",r)
    for e,h in historic.items():
        print("Stocks",e,h)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",required=True,type=Path)
    main(parser.parse_args().out)
