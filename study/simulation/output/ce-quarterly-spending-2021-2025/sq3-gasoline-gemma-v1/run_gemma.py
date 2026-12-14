"""Run Gemma household gasoline decisions inside the frozen SQ3 market loop."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from hashlib import sha256
import json
import math
from pathlib import Path
import sqlite3
import sys
import time

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
RULE = STUDY / "sq3-gasoline-elasticity-final-v1"
COHORT = STUDY / "region-age-eight-groups/group-pilot-v3/household-cohort-12q-20261113"
sys.path[:0] = [str(RULE), str(COHORT)]

import run_elasticity as rule
import simulate as runtime

MODEL = "gemma4:12b"
MODEL_DIGEST = "4eb23ef187e2c5462566d6a1d3bbbc2f1346d0b4327cbb66d58fffbcc9b2b05c"
OPTIONS = {**runtime.OPTIONS, "num_predict": 48}
PILOT = {"Northeast-45-54-01", "Midwest-35-44-01", "South-65+-01", "West-Under-35-01"}
ANCHORS = STUDY / "sq3-gasoline-dynamic-pilot-v1/outputs/household-gasoline-anchors.csv"


def encode(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def request(job, quarter, price, history):
    reference_price = float(job["price_ref"])
    maximum = math.floor(100 * float(job["fuel_budget_dollars"]) / price)
    past = "\n".join(f"{q}: {g:.2f} gallons at ${p:.4f}/gallon" for q, g, p in history[-4:])
    prompt = (
        f"Choose the U.S. gasoline purchases of one household during {quarter}. "
        f"Region: {job['region']}; reference person's age group: {job['reference_age']}.\n"
        f"Seasonal reference at ${reference_price:.4f}/gallon: "
        f"{float(job['reference_gallons']):.2f} gallons for the whole quarter. "
        f"Current price: ${price:.4f}/gallon. "
        f"Maximum available gasoline budget: ${float(job['fuel_budget_dollars']):.2f}.\n"
        f"Previous simulated purchases:\n{past or 'No prior simulated quarter.'}\n"
        "Start with typical driving needs for this season. Use the current quote and past purchases "
        "to decide whether to maintain, defer, or increase fuel use. Use the seasonal reference when "
        "there is no reason to adjust. The budget is a ceiling. Output just a JSON object with "
        f"gallons_x100, an integer giving total gallons times 100, from 0 to {maximum}."
    )
    payload = {
        "model": MODEL, "messages": [{"role": "user", "content": prompt}], "stream": False,
        "think": False, "keep_alive": "20m", "options": OPTIONS,
        "format": {"type": "object", "properties": {
            "gallons_x100": {"type": "integer", "minimum": 0, "maximum": maximum}
        }, "required": ["gallons_x100"], "additionalProperties": False},
    }
    body = encode(payload)
    key = sha256((job["model_household"] + "\n" + body).encode()).hexdigest()
    return key, body, maximum


def fetch(port, body):
    return runtime.ollama.request(port, "/api/chat", body.encode(), timeout=180)


def validate(status, raw, maximum):
    if status != 200:
        raise ValueError(f"HTTP {status}")
    response = json.loads(raw)
    if (response["model"] != MODEL or not response.get("done")
            or response.get("done_reason") != "stop"
            or response["prompt_eval_count"] >= OPTIONS["num_ctx"] - OPTIONS["num_predict"]):
        raise ValueError("Unbound, incomplete or truncated Gemma response")
    obj = json.loads(response["message"]["content"])
    amount = obj.get("gallons_x100") if isinstance(obj, dict) and set(obj) == {"gallons_x100"} else None
    if type(amount) is not int or not 0 <= amount <= maximum:
        raise ValueError("Gallons violate the output contract or spending ceiling")
    return amount / 100


def decisions(port, ledger, pool, jobs):
    accepted = {}
    batch = {}

    def flush():
        futures = {key: pool.submit(fetch, port, body) for key, (body, _) in batch.items()}
        errors = []
        for key, future in futures.items():
            try:
                status, raw = future.result()
                with ledger:
                    ledger.execute("UPDATE decisions SET status=?, raw=? WHERE key=?", (status, raw, key))
                gallons = validate(status, raw, batch[key][1])
                with ledger:
                    ledger.execute("UPDATE decisions SET gallons=? WHERE key=?", (gallons, key))
                accepted[key] = gallons
            except Exception as exc:
                errors.append((key, repr(exc)))
        if errors:
            raise RuntimeError(f"Unaccepted requests preserved in decisions.sqlite: {errors}")
        batch.clear()

    for key, (body, maximum) in jobs.items():
        prior = ledger.execute("SELECT request,status,raw,gallons FROM decisions WHERE key=?", (key,)).fetchone()
        if prior:
            saved_body, status, raw, gallons = prior
            if (saved_body != body or gallons is None or validate(status, raw, maximum) != gallons):
                raise RuntimeError(f"Unresolved prior request {key}. Inspect its evidence before retry.")
            accepted[key] = gallons
        else:
            with ledger:
                ledger.execute("INSERT INTO decisions(key,request) VALUES(?,?)", (key, body))
            batch[key] = (body, maximum)
            if len(batch) == runtime.PARALLEL:
                flush()
    if batch:
        flush()
    return accepted


def run(out, pilot_mode, port):
    config, inputs, reference, _, _, pins = rule.pinned_inputs()
    if rule.hash_file(ANCHORS) != pins[ANCHORS.relative_to(STUDY).as_posix()]:
        raise ValueError("Household anchor pin changed")
    cohort = defaultdict(list)
    for row in rule.read_rows(ANCHORS):
        cohort[row["quarter"]].append(row)
    ids = {row["model_household"] for row in cohort["2026 Q1"]}
    if not PILOT <= ids or len(ids) != 500:
        raise ValueError("Unexpected frozen cohort")
    modeled = PILOT if pilot_mode else ids
    quarters = rule.QUARTERS[:3] if pilot_mode else rule.QUARTERS
    stamp = {
        "model": MODEL, "model_digest": MODEL_DIGEST, "options": OPTIONS,
        "mode": "four-household-loop-pilot" if pilot_mode else "500-household-run",
        "ollama_port": port,
        "quarters": list(quarters), "modeled_households": sorted(modeled),
        "source_hashes": {
            path.name: rule.hash_file(path)
            for path in (Path(__file__), HERE / "report_gemma.py", RULE / "run_elasticity.py", rule.PREFLIGHT,
                         Path(runtime.__file__), Path(runtime.ollama.__file__))
        },
        "ce_2026_read": False,
    }
    out.mkdir(exist_ok=True)
    destination = out / "design.json"
    if destination.exists():
        if rule.load_json(destination) != stamp or not (out / "decisions.sqlite").is_file():
            raise ValueError("Existing design or ledger cannot be reused")
    else:
        if any(out.iterdir()):
            raise ValueError("Output folder conflicts with a prior run")
        rule.write_json(destination, stamp)
    if (out / "receipt.json").exists():
        raise ValueError("This simulation already has a terminal receipt")
    launch_dir = out / f"runtime-{time.time_ns()}"
    launch_dir.mkdir()
    with closing(sqlite3.connect(out / "decisions.sqlite")) as ledger:
        ledger.execute("PRAGMA journal_mode=WAL")
        ledger.execute(
            "CREATE TABLE IF NOT EXISTS decisions (key TEXT PRIMARY KEY, request TEXT NOT NULL, "
            "status INTEGER, raw BLOB, gallons REAL)"
        )
        ledger.commit()
        wait_ready(port, launch_dir)
        simulate(out, pilot_mode, modeled, quarters, config, inputs, reference, cohort, ledger, port)


def wait_ready(port, launch_dir):
    started = time.monotonic()
    while True:
        try:
            status, raw = runtime.ollama.request(port, "/api/version", timeout=3)
            if status == 200:
                break
        except OSError:
            pass
        if time.monotonic() - started > 40:
            raise RuntimeError("Ollama readiness limit reached")
        time.sleep(1)
    status, models = runtime.ollama.request(port, "/api/tags", timeout=15)
    if status != 200 or not any(
        r["name"] == MODEL and r["digest"] == MODEL_DIGEST for r in json.loads(models)["models"]
    ):
        raise RuntimeError("Installed Ollama model does not match its pinned digest")
    rule.write_json(launch_dir / "provider.json", {"server": json.loads(raw), "model_digest": MODEL_DIGEST})


def simulate(out, pilot, modeled, quarters, config, inputs, refs, cohort, ledger, port):
    market = {arm: dict(config["initial_stocks_billion_gal"]) for arm in rule.ARMS}
    histories = {arm: defaultdict(list) for arm in rule.ARMS}
    market_rows = []
    decision_rows = []
    qflags = config["seasonal_actual_inventory_bounds_2010_Q1_to_2023_Q3"]
    unit_scale = inputs["reference_consumer_units"] / 1e9
    gamma = config["supply_coefficients"]
    net_response = gamma["refinery_blender"] + gamma["imports"] - gamma["exports"]
    all_quarters = ("2025 Q3", "2025 Q4", *quarters)
    with ThreadPoolExecutor(max_workers=runtime.PARALLEL) as pool:
        for index, quarter in enumerate(quarters):
            lag, prior = all_quarters[index:index+2]
            ref = refs[quarter]
            baseline_price = float(ref["eia_retail_usd_per_gal"])
            households = cohort[quarter]
            nonhousehold = float(ref["reference_product_supplied_billion_gal"]) - unit_scale * math.fsum(
                float(h["reference_gallons"]) * float(h[rule.FIXED]) for h in households
            )
            days = int(ref["days"])
            settings, jobs, bindings = {}, {}, {}
            for arm, stocks in market.items():
                pop, feedback = arm
                pressure = math.log(float(refs[lag]["total_stock_end_billion_gal"]) / stocks[lag])
                price = baseline_price * math.exp(config["price_coeff"] * pressure) if feedback else baseline_price
                net = float(ref["net_supply_billion_gal"]) + net_response * min(
                    config["positive_signal_cap"], max(0., -pressure)) * days / 91
                settings[arm] = price, net
                for row in households:
                    ident = row["model_household"]
                    if ident in modeled:
                        key, body, maximum = request(row, quarter, price, histories[arm][ident])
                        jobs[key] = body, maximum
                        bindings[arm, ident] = key
            result = decisions(port, ledger, pool, jobs)
            for arm, (price, net) in settings.items():
                pop, feedback = arm
                uses, spends = [], []
                for row in households:
                    ident = row["model_household"]
                    ceiling = float(row["fuel_budget_dollars"])
                    key = bindings.get((arm, ident))
                    if key is not None:
                        gallons = result[key]
                        histories[arm][ident].append((quarter, gallons, price))
                    else:
                        assert pilot
                        gallons = min(float(row["reference_gallons"]) * (price / baseline_price)**-.25, ceiling/price)
                    dollars = gallons * price
                    if not (0 <= dollars <= ceiling + 1e-7):
                        raise ValueError("Household breached the spending cap")
                    weight = float(row[pop])
                    uses.append(gallons * weight)
                    spends.append(dollars * weight)
                    decision_rows.append(dict(quarter=quarter, scenario=pop, feedback=feedback,
                                              household=ident, request_key=key or "", price=price,
                                              gallons=gallons, gasoline_spending=dollars,
                                              budget=ceiling, weight=weight))
                household_use = math.fsum(uses) * unit_scale
                stock_start = market[arm][prior]
                stock_end = stock_start + net - nonhousehold - household_use
                if not math.isfinite(stock_end) or stock_end <= 0:
                    raise ValueError(f"Nonpositive inventory at {quarter} {arm}: {stock_end}")
                market[arm][quarter] = stock_end
                bounds = qflags[quarter[-2:]]
                position = "above" if stock_end > bounds["max"] else "below" if stock_end < bounds["min"] else "within"
                market_rows.append(dict(
                    quarter=quarter, scenario=pop, feedback=feedback, days=days,
                    retail_usd_per_gal=price, household_gallons_billion=household_use,
                    gasoline_spending_usd_per_cu=math.fsum(spends), stock_start=stock_start,
                    stock_end=stock_end, net_supply=net, nonhousehold_gallons=nonhousehold,
                    stock_signal_quarter=lag, historical_min=bounds["min"], historical_max=bounds["max"],
                    historical_stock_position=position,
                ))
            print(encode({"quarter_complete": quarter, "unique_decisions_this_quarter": len(jobs),
                          "model_households": len(modeled), "market_rows": market_rows[-4:]}), flush=True)
    publish(out, pilot, modeled, quarters, decision_rows, market_rows, ledger)


def publish(out, pilot, modeled, quarters, decision_rows, market_rows, ledger):
    from report_gemma import summarize
    expected = len(quarters) * len(rule.ARMS) * 500
    if len(decision_rows) != expected or len(market_rows) != len(quarters)*len(rule.ARMS):
        raise ValueError("Incomplete SQ3 outputs")
    applied = sum(bool(r["request_key"]) for r in decision_rows)
    if applied != len(modeled)*len(quarters)*len(rule.ARMS):
        raise ValueError("Incomplete LLM decision coverage")
    calls = ledger.execute("SELECT COUNT(*) FROM decisions WHERE gallons IS NOT NULL").fetchone()[0]
    if calls != len({r["request_key"] for r in decision_rows if r["request_key"]}):
        raise ValueError("Model evidence is incomplete or outside the campaign")
    rule.write_rows(out / "household-decisions.csv", decision_rows)
    rule.write_rows(out / "market-paths.csv", market_rows)
    artifacts = summarize(out, market_rows, pilot)
    artifacts += ["household-decisions.csv", "market-paths.csv", "design.json"]
    rule.write_json(out / "receipt.json", {
        "model": MODEL, "modeled_households": len(modeled), "quarters": list(quarters),
        "accepted_model_requests": calls, "applied_llm_arm_rows": applied,
        "all_arm_rows": expected, "rule_only_arm_rows": expected - applied,
        "ce_2026_read": False, "status": "pilot_complete" if pilot else "full_complete",
        "artifact_sha256": {name: rule.hash_file(out/name) for name in artifacts},
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--port", type=int, default=11434)
    arguments = parser.parse_args()
    run(arguments.out.resolve(), arguments.pilot, arguments.port)
