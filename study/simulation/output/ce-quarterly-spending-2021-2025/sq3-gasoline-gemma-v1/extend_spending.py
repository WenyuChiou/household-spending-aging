"""Extend the accepted Gemma SQ3 campaign to +5/+15 percentage-point aging."""
from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import math
from pathlib import Path
import sqlite3
import time

import run_gemma as gemma
from run_gemma import rule

HERE = Path(__file__).resolve().parent
BASE = HERE / "full-01"
WEIGHTS = HERE.parent / "sq2-age-composition-v1/forward-2030/annual-age-paths-v2"
BASE_SHA = "5e0705340e917ebe896cc9428bad7810550a6ae37e88bb5903b2023157a44f21"
QUARTERS = rule.QUARTERS
SHIFTS = (0, 5, 10, 15)
BIND = "gasoline_spending_usd_per_cu"


def name(shift):
    return f"S{shift}_pp_by_2030" if shift else rule.FIXED


def close(a, b, tolerance=1e-10):
    if not math.isclose(float(a), float(b), rel_tol=1e-12, abs_tol=tolerance):
        raise ValueError(f"Comparison mismatch: {a} vs {b}")


def inputs():
    assert rule.hash_file(BASE / "receipt.json") == BASE_SHA
    accepted = rule.load_json(BASE / "receipt.json")
    assert accepted["rule_only_arm_rows"] == 0 and accepted["ce_2026_read"] is False
    for filename in ("design.json", "household-decisions.csv", "market-paths.csv"):
        assert rule.hash_file(BASE / filename) == accepted["artifact_sha256"][filename]
    design = rule.load_json(BASE / "design.json")
    assert design["model_digest"] == gemma.MODEL_DIGEST and design["options"] == gemma.OPTIONS
    assert rule.hash_file(Path(gemma.__file__)) == design["source_hashes"]["run_gemma.py"]
    assert rule.hash_file(gemma.ANCHORS) == rule.load_json(rule.PREFLIGHT)["files_verified"][
        gemma.ANCHORS.relative_to(rule.ROOT).as_posix()]
    weight_receipt = rule.load_json(WEIGHTS / "receipt.json")
    ages = WEIGHTS / "annual-age-weights.csv"
    assert rule.hash_file(ages) == weight_receipt["output_sha256"][ages.name]
    shares = {(int(r["year"]), r["scenario"], r["age"]): float(r["weight"]) for r in rule.read_rows(ages)}
    rows = defaultdict(list)
    for h in rule.read_rows(gemma.ANCHORS):
        age, year = h["reference_age"], int(h["year"])
        base = float(h[rule.FIXED])
        for shift in (5, 10, 15):
            k = name(shift)
            calculated = base * shares[year, k, age] / shares[year, rule.FIXED, age]
            if shift == 10:
                close(calculated, h[k], 3e-15)
            else:
                h[k] = calculated
        rows[h["quarter"]].append(h)
    ids = set(design["modeled_households"])
    older_share = shares[2025, rule.FIXED, "65+"]
    for quarter in QUARTERS:
        cohort = rows[quarter]
        assert len(cohort) == 500 and {r["model_household"] for r in cohort} == ids
        for shift in SHIFTS:
            w = [float(r[name(shift)]) for r in cohort]
            assert all(x > 0 for x in w)
            close(math.fsum(w), 1)
            close(math.fsum(x for x, h in zip(w, cohort) if h["reference_age"] == "65+"),
                  older_share + (int(quarter[:4])-2025)*shift/500)
    return shares, rows


def external_spending(cohorts, saved_markets):
    external = {(r["quarter"], r["household"]): float(r["gasoline_spending"])
                for r in rule.read_rows(BASE / "household-decisions.csv")
                if r["scenario"] == rule.FIXED and r["feedback"] == "0"}
    assert len(external) == 10000
    values = {}
    for q in QUARTERS:
        for shift in SHIFTS:
            value = math.fsum(float(h[name(shift)]) * external[q, h["model_household"]] for h in cohorts[q])
            if shift in (0, 10):
                close(value, saved_markets[q, name(shift), 0][BIND])
            values[q, shift, 0] = value
    return values


def feedback(shift, config, inputs, refs, cohorts, cache, ledger, pool, port):
    stocks = dict(config["initial_stocks_billion_gal"])
    quarters = ("2025 Q3", "2025 Q4", *QUARTERS)
    histories = defaultdict(list)
    scale = inputs["reference_consumer_units"] / 1e9
    coefs = config["supply_coefficients"]
    net_coefficient = coefs["refinery_blender"] + coefs["imports"] - coefs["exports"]
    pop = name(shift)
    market, households = [], []
    reused = 0
    for index, q in enumerate(QUARTERS):
        lag, prior = quarters[index:index+2]
        ref = refs[q]
        pressure = math.log(float(refs[lag]["total_stock_end_billion_gal"]) / stocks[lag])
        price = float(ref["eia_retail_usd_per_gal"]) * math.exp(config["price_coeff"] * pressure)
        net = float(ref["net_supply_billion_gal"]) + net_coefficient * min(
            config["positive_signal_cap"], max(0., -pressure)) * int(ref["days"]) / 91
        cohort = cohorts[q]
        outside = float(ref["reference_product_supplied_billion_gal"]) - scale * math.fsum(
            float(h["reference_gallons"]) * float(h[rule.FIXED]) for h in cohort)
        cached, missing, keys = {}, {}, {}
        for h in cohort:
            ident = h["model_household"]
            key, body, maximum = gemma.request(h, q, price, histories[ident])
            keys[ident] = key
            candidate = cache.execute(
                "SELECT request,status,raw,gallons FROM decisions WHERE key=?", (key,)).fetchone()
            if candidate is None:
                missing[key] = body, maximum
            else:
                saved_body, status, raw, gallons = candidate
                if saved_body != body or gemma.validate(status, raw, maximum) != gallons:
                    raise ValueError("Invalid cached evidence")
                cached[key] = gallons
        if missing and port is None:
            raise ValueError(f"Offline +10 replay missed {len(missing)} accepted keys at {q}")
        arrived = gemma.decisions(port, ledger, pool, missing) if missing else {}
        purchases = []
        for h in cohort:
            ident = h["model_household"]
            key = keys[ident]
            gallons = cached[key] if key in cached else arrived[key]
            dollars = gallons * price
            weight = float(h[pop])
            if not 0 <= dollars <= float(h["fuel_budget_dollars"]) + 1e-7:
                raise ValueError("Fuel budget exceeded")
            histories[ident].append((q, gallons, price))
            purchases.append((gallons * weight, dollars * weight))
            households.append(dict(quarter=q, shift_pp=shift, household=ident, price=price, gallons=gallons,
                                   gasoline_spending=dollars, population_weight=weight,
                                   request_key=key, source="prior_gemma" if key in cached else "extension_gemma"))
        national = scale * math.fsum(g for g, _ in purchases)
        spending = math.fsum(s for _, s in purchases)
        closing_stock = stocks[prior] + net - outside - national
        if not math.isfinite(closing_stock) or closing_stock <= 0:
            raise ValueError(f"Nonpositive inventory at {q}, +{shift}: {closing_stock}")
        bounds = config["seasonal_actual_inventory_bounds_2010_Q1_to_2023_Q3"][q[-2:]]
        row = dict(quarter=q, scenario=pop, feedback=1, retail_usd_per_gal=price,
                   stock_start=stocks[prior], stock_end=closing_stock, net_supply=net,
                   household_gallons_billion=national, nonhousehold_gallons=outside,
                   gasoline_spending_usd_per_cu=spending, stock_signal_quarter=lag,
                   historical_stock_position="above" if closing_stock > bounds["max"] else (
                       "below" if closing_stock < bounds["min"] else "within"))
        stocks[q] = closing_stock
        market.append(row)
        reused += len(cached)
        if port is not None:
            print(gemma.encode(dict(quarter=q, shift_pp=shift, prior_replies=len(cached),
                                    extension_keys=len(arrived), spending=spending)), flush=True)
    return market, households, reused


def report(out, values, shares):
    targets = [dict(quarter=q, increment_pp=shift, oil_price_mode="Feedback" if fb else "External",
                    spending_usd_per_cu=values[q,shift,fb],
                    gap_vs_fixed_usd_per_cu=values[q,shift,fb] - values[q,0,fb])
               for fb in (0,1) for shift in SHIFTS for q in QUARTERS]
    rule.write_rows(out / "quarterly-spending.csv", targets)
    annual = []
    for shift in SHIFTS:
        total = {fb: math.fsum(values[q,shift,fb] for q in QUARTERS if q.startswith("2030")) for fb in (0,1)}
        fixed = {fb: math.fsum(values[q,0,fb] for q in QUARTERS if q.startswith("2030")) for fb in (0,1)}
        annual.append(dict(increase_pp=shift, share_65_plus_pct=100*shares[2030,name(shift),"65+"],
                           external_spending_usd_per_cu=total[0],
                           feedback_spending_usd_per_cu=total[1],
                           external_gap_vs_fixed_usd_per_cu=total[0]-fixed[0],
                           feedback_gap_vs_fixed_usd_per_cu=total[1]-fixed[1]))
    rule.write_rows(out / "2030-spending.csv", annual)
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "Arial", "axes.spines.top": False, "axes.spines.right": False,
                         "legend.frameon": False, "pdf.fonttype": 42})
    fig, panels = plt.subplots(1, 2, figsize=(11.5, 4.1), sharey=True, layout="constrained")
    for fb, ax in enumerate(panels):
        for shift, color in zip(SHIFTS, ("#626D7A", "#173E70", "#128374", "#AD4B22"), strict=True):
            ax.plot(range(20), [values[q,shift,fb] for q in QUARTERS], lw=1.8, color=color,
                    label=f"+{shift} pp" if shift else "Fixed age mix")
        ax.set_title("With price feedback" if fb else "External gasoline price")
        ax.set_xticks([0, 7, 15, 19], ["2026 Q1", "2027 Q4", "2029 Q4", "2030 Q4"])
        ax.grid(axis="y", alpha=.24)
    panels[0].set_ylabel("Quarterly gasoline spending (USD / consumer unit)")
    handles, labels = panels[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=4, loc="outside upper center")
    for suffix in ("png", "pdf"):
        fig.savefig(out / f"sq3-gemma-spending.{suffix}", dpi=300)
    plt.close(fig)
    return annual


def run(out, offline, port):
    shares, cohorts = inputs()
    config, model_input, refs, _, _, _ = rule.pinned_inputs()
    saved = {(r["quarter"],r["scenario"],int(r["feedback"])): r for r in rule.read_rows(BASE / "market-paths.csv")}
    values = external_spending(cohorts, saved)
    with closing(sqlite3.connect((BASE/"decisions.sqlite").as_uri()+"?mode=ro", uri=True)) as source:
        original, _, count = feedback(10, config, model_input, refs, cohorts, source, None, None, None)
        assert count == 10000
        for row in original:
            truth = saved[row["quarter"], name(10), 1]
            for field in ("stock_start", "stock_end", "net_supply", "retail_usd_per_gal", BIND,
                          "household_gallons_billion"):
                close(row[field], truth[field])
        print(gemma.encode(dict(offline_verified_quarters=20, reused_gemma_decisions=count,
                                external_2030={shift: math.fsum(values[q,shift,0] for q in QUARTERS[-4:])
                                               for shift in SHIFTS})), flush=True)
        if offline:
            return
        out.mkdir(exist_ok=True)
        assert not (out / "receipt.json").exists()
        design = dict(shifts_pp=list(SHIFTS), source_receipt_sha=BASE_SHA, gemma=gemma.MODEL,
                      age_weights_sha=rule.hash_file(WEIGHTS/"annual-age-weights.csv"),
                      runner_sha=rule.hash_file(Path(__file__)), ce_2026_read=False)
        pin = out/"design.json"
        if pin.exists():
            assert rule.load_json(pin) == design and (out/"decisions.sqlite").is_file()
        else:
            assert not any(out.iterdir())
            rule.write_json(pin, design)
        runtime = out / f"runtime-{time.time_ns()}"
        runtime.mkdir()
        gemma.wait_ready(port, runtime)
        all_market, all_households, prior = [], [], 0
        with closing(sqlite3.connect(out/"decisions.sqlite")) as ledger, ThreadPoolExecutor(
                max_workers=gemma.runtime.PARALLEL) as pool:
            ledger.execute("PRAGMA journal_mode=WAL")
            ledger.execute("CREATE TABLE IF NOT EXISTS decisions (key TEXT PRIMARY KEY, request TEXT NOT NULL,"
                           "status INTEGER, raw BLOB, gallons REAL)")
            for shift in (5, 15):
                market, households, reused = feedback(
                    shift, config, model_input, refs, cohorts, source, ledger, pool, port)
                prior += reused
                all_market.extend(market)
                all_households.extend(households)
                values.update({(r["quarter"],shift,1): r[BIND] for r in market})
            call_count = ledger.execute("SELECT COUNT(gallons) FROM decisions").fetchone()[0]
        assert len(all_households) == 20000 and len(all_market) == 40
        assert call_count == len({r["request_key"] for r in all_households if r["source"] == "extension_gemma"})
        values.update({(q, shift, 1): float(saved[q,name(shift),1][BIND]) for q in QUARTERS for shift in (0,10)})
        rule.write_rows(out/"feedback-households.csv", all_households)
        rule.write_rows(out/"feedback-market.csv", all_market)
        annual = report(out, values, shares)
        outputs = ("2030-spending.csv", "quarterly-spending.csv", "sq3-gemma-spending.png",
                   "sq3-gemma-spending.pdf", "feedback-households.csv", "feedback-market.csv", "design.json")
        rule.write_json(out/"receipt.json", dict(
            status="complete", model=gemma.MODEL, households=500, quarters=20, new_gemma_replies=call_count,
            reused_new_arm_rows=prior, rules_only_rows=0, ce_2026_read=False, annual=annual,
            artifact_sha256={file: rule.hash_file(out/file) for file in outputs}))
        print(gemma.encode(dict(status="complete", new_gemma_replies=call_count,
                                reused_new_arm_rows=prior, annual=annual)), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--port", type=int, default=11434)
    args = parser.parse_args()
    if not args.offline and args.out is None:
        parser.error("--out is required for model calls")
    run(args.out, args.offline, args.port)
