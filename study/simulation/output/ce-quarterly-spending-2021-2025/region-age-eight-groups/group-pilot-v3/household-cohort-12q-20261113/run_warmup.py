"""Run the 200-household quarterly spending backtest with local Gemma."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import hashlib
import json
from pathlib import Path
import time

from simulate import HERE, KEYS, MODEL, OPTIONS, PARALLEL, RUNTIME, compact, launch, ollama, read, write

INTAKE = HERE / "warmup-2020-intake"
CE = HERE.parents[1] / "quarterly-spending.csv"
MARKET = HERE.parents[4] / "experiments/ce-quarterly-spending/data/market_history.json"
SEASONAL = HERE.parent / "seasonal-baseline-12q-20261113/seasonal-source-data-v2.json"
CPI = ("all_items", "rent", "food_at_home", "food_away_from_home", "gasoline", "medical_care")
DATES_2019 = {"06": "2019-07-11", "07": "2019-08-13", "08": "2019-09-12",
              "09": "2019-10-10", "10": "2019-11-13", "11": "2019-12-11", "12": "2020-01-14"}
CE_AVAILABLE = {2019: "2022-03-11", 2020: "2022-03-11", 2021: "2022-09-08",
                2022: "2024-07-30", 2023: "2024-09-25", 2024: "2025-12-19"}
FORMAT = {"type": "array", "minItems": 8, "maxItems": 8,
          "items": {"type": "integer", "minimum": 0, "maximum": 1000000}}
ADJUST_FORMAT = {"type": "array", "minItems": 8, "maxItems": 8,
                 "items": {"type": "integer", "minimum": -100, "maximum": 150}}
CATEGORY_CPI = (0, 2, 3, 0, 5, 0, 0, 0)


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def group(row):
    return row["region"], row["age_group"]


def amounts(row):
    return [float(row[key]) for key in KEYS]


def release(quarter):
    year = int(quarter[:4])
    # Q4 can include interviews from the following annual file. Use the later release.
    return CE_AVAILABLE.get(year + int(quarter[-1] == "4"), "9999-01-01")


def setup():
    profiles = rows(INTAKE / "sampled-households.csv")
    starts = {group(r): amounts(r) for r in rows(INTAKE / "group-starts-and-profile-summary.csv")}
    schedule = read(INTAKE / "quarterly-history-schedule.json")
    market, old = read(MARKET), read(SEASONAL)["cpi_2019"]
    indexes = {}
    for key in CPI:
        indexes[key] = {f"2019-{m}": (d, float(old[key][m])) for m, d in DATES_2019.items()}
        indexes[key].update({r["period"]: (r["date"], float(r["value"]))
                             for r in market[key]["observations"] if r["date"]})
    observed = rows(CE)
    plans = {}
    for entry in schedule:
        quarter = entry["quarter"]
        cutoff = f"{quarter[:4]}-{3 * (int(quarter[-1]) - 1) + 1:02d}-01"
        eligible = [m for m in set.intersection(*(set(indexes[k]) for k in CPI))
                    if all(indexes[k][m][0] < cutoff for k in CPI)]
        months = sorted(eligible)[-6:]
        assert len(months) == 6
        prices = [(m, [indexes[k][m][1] for k in CPI]) for m in months]
        references = {}
        for key in starts:
            eligible_ce = [r for r in observed if group(r) == key and r["quarter"][-1] == quarter[-1]
                           and r["quarter"] < quarter and r["coverage_status"] == "ordinary"
                           and release(r["quarter"]) < cutoff]
            recent = max(eligible_ce, key=lambda r: r["quarter"], default=None)
            if recent:
                references[key] = (recent["quarter"], amounts(recent))
        plans[quarter] = {"cutoff": cutoff, "prices": prices, "references": references,
                          "history_slots": entry["prior_simulated_spending_quarters_oldest_first"]}
    assert len(profiles) == len({p["sample_id"] for p in profiles}) == 200
    assert len(starts) == 8 and len(plans) == 24
    assert all(sum(group(p) == key for p in profiles) == 25 for key in starts)
    return profiles, starts, plans


def prompt(profile, quarter, plan, start, history, cap):
    ref = plan["references"].get(group(profile))
    own = " | ".join(slot or "unavailable" for slot in plan["history_slots"])
    income = float(profile["pretax_income_past_12_months_usd"])
    wage = profile["wages_salary_past_12_months_usd"] or "unavailable"
    social = profile["social_security_or_railroad_past_12_months_usd"] or "unavailable"
    pension = profile["other_pension_past_12_months_usd"] or "unavailable"
    data = []
    for index, key in enumerate(KEYS):
        past = " | ".join("NA" if slot is None else str(history[slot][index])
                          for slot in plan["history_slots"])
        ref_value = f"{ref[1][index]:.2f}" if ref else "NA"
        data.append(f"{key.replace('_', ' ')} | {start[index]:.2f} | {past} | {ref_value}")
    table = "\n".join(data)
    prices = "\n".join(f"{m} | " + " | ".join(map(str, values)) for m, values in plan["prices"])
    return (
        f"Estimate this U.S. household's spending for {quarter} using information at {plan['cutoff']}. "
        f"{profile['region']}, reference age {profile['reference_person_age']} at the 2020 interview, "
        f"{profile['household_size']} people, {profile['earners']} earners, {profile['housing_tenure']}, "
        f"{profile['owned_vehicles']} owned vehicles. Starting 12-month pretax income USD {income:.2f}; "
        f"wages {wage}; Social Security or railroad benefits {social}; other pension {pension}. "
        "These are starting observations; current income and balances are unknown.\n"
        f"Nominal USD per quarter | shared 2019 Q4 starting spend | own {own} | "
        f"group BLS same-season reference {ref[0] if ref else 'unavailable'} (survey mean). "
        "Own history contains this household's earlier simulated amounts.\n"
        f"{table}\n"
        f"Published national CPI indexes, oldest first | {' | '.join(CPI)}\n{prices}\n"
        "Use the household's prior amounts or the shared start when history is empty. Consider season, "
        "income, recurring obligations and possible substitutions. Rent and gasoline cover only parts "
        "of their categories. Prices are indexes. Avoid unsupported one-time events. "
        f"Total spending cannot exceed USD {cap}. Return only eight whole-dollar, nonnegative "
        "amounts as an array in the category order above."
    )


def predict(port, body, cap, quarter, log):
    request = {"model": MODEL, "messages": [{"role": "user", "content": body}],
               "stream": False, "think": False, "keep_alive": "20m", "format": FORMAT, "options": OPTIONS}
    for attempt in (1, 2):
        values = None
        try:
            status, raw = ollama.request(port, "/api/chat", compact(request).encode(), timeout=150)
        except OSError as error:
            log.write(compact({"quarter": quarter, "attempt": attempt, "request": request,
                               "transport_error": repr(error)}) + "\n")
            log.flush()
            raise
        log.write(compact({"quarter": quarter, "attempt": attempt, "request": request,
                           "http": status, "raw": raw.decode(errors="replace")}) + "\n")
        log.flush()
        if status != 200:
            raise RuntimeError(f"{quarter}: HTTP {status}")
        response = json.loads(raw)
        if response.get("model") != MODEL or not response.get("done") or response.get("done_reason") != "stop":
            raise RuntimeError(f"{quarter}: unexpected model or incomplete response")
        if response["prompt_eval_count"] >= OPTIONS["num_ctx"] - OPTIONS["num_predict"]:
            raise RuntimeError(f"{quarter}: prompt exceeds the context reserve")
        try:
            values = json.loads(response["message"]["content"])
            if (isinstance(values, list) and len(values) == len(KEYS)
                    and all(type(x) is int and x >= 0 for x in values) and sum(values) <= cap):
                return values, attempt
        except (ValueError, TypeError):
            pass
        request["messages"][0]["content"] = (body + f"\nValidation failed. Return eight integer USD amounts "
                                            f"whose sum is at most {cap}.")
    # Accept a valid allocation over budget only through the recorded hard cap.
    if (isinstance(values, list) and len(values) == len(KEYS)
            and all(type(x) is int and x >= 0 for x in values) and sum(values) > cap):
        total = sum(values)
        return [x * cap // total for x in values], 3
    raise ValueError(f"{quarter}: model failed the eight-category format twice")


def adjust(port, body, cap, quarter, reference, log):
    body += ("\nA price-only reference preserves the shared starting basket at the latest published prices. "
             "The past simulated amounts describe this household. Use both to decide whether spending above "
             "or below the price-only reference makes sense in each category. Return eight signed whole "
             "percentage changes, in category order, from -100 to 150. "
             "For example, -10 means spend 10 percent less than the price-only reference. "
             "Use zero where the information does not support a change. "
             f"Price-only reference amounts in USD: {', '.join(f'{x:.2f}' for x in reference)}. "
             f"Resulting spending must total at most USD {cap}.")
    request = {"model": MODEL, "messages": [{"role": "user", "content": body}],
               "stream": False, "think": False, "keep_alive": "20m", "format": ADJUST_FORMAT, "options": OPTIONS}
    from simulate import infer, project
    deviations, attempts, result = infer(port, request, log, quarter)
    if result["prompt_eval_count"] >= OPTIONS["num_ctx"] - OPTIONS["num_predict"]:
        raise RuntimeError(f"{quarter}: prompt exceeds the context reserve")
    values, capped = project(reference, deviations, cap)
    return values, attempts, capped, deviations


def simulate(profile, starts, plans, out, port, price_reference):
    ident = profile["sample_id"]
    start = starts[group(profile)]
    cpi_origin = next(iter(plans.values()))["prices"][-1][1]
    history, results = {}, []
    with (out / f"{ident}.jsonl").open("x", encoding="utf-8", newline="\n") as log:
        for quarter, plan in plans.items():
            current = plan["prices"][-1][1]
            ratio = current[0] / cpi_origin[0]
            cap = int(max(1.25 * sum(start), float(profile["pretax_income_past_12_months_usd"]) / 4) * ratio)
            body = prompt(profile, quarter, plan, start, history, cap)
            if price_reference:
                reference = [round(value * current[k] / cpi_origin[k], 2)
                             for k, value in zip(CATEGORY_CPI, start, strict=True)]
                body = body.rsplit(" Total spending cannot exceed", 1)[0]
                output, attempt, capped, deviations = adjust(port, body, cap, quarter, reference, log)
            else:
                reference = [round(x * ratio, 2) for x in start]
                output, attempt = predict(port, body, cap, quarter, log)
                capped, deviations = attempt == 3, None
            history[quarter] = output
            results.append({"quarter": quarter, "gemma": output,
                            "fixed_rule": reference, "adjustments_pct": deviations,
                            "cap": cap, "attempts": min(attempt, 2), "scaled_to_cap": capped})
    temporary = out / f"{ident}.partial.json"
    write(temporary, {"profile": ident, "group": group(profile), "quarters": results})
    temporary.replace(out / f"{ident}.accepted.json")
    return ident


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--per-group", type=int, choices=(1, 25), default=25)
    parser.add_argument("--price-reference", action="store_true")
    parser.add_argument("--reuse", type=Path)
    args = parser.parse_args()
    profiles, starts, plans = setup()
    by_group = {key: [p for p in profiles if group(p) == key] for key in starts}
    queue = [items[index] for index in range(args.per_group) for items in by_group.values()]
    args.out.mkdir()
    inputs = [CE, MARKET, SEASONAL, Path(__file__), HERE / "simulate.py",
              *(INTAKE / name for name in ("sampled-households.csv", "group-starts-and-profile-summary.csv",
                                           "quarterly-history-schedule.json"))]
    write(args.out / "design.json", {"inputs": {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                                              for p in inputs}, "households": len(queue),
                                     "quarters": list(plans), "parallel": PARALLEL, "options": OPTIONS,
                                     "price_reference": args.price_reference,
                                     "metric": "group median MAE USD; adjacent-quarter change MAE and sign accuracy",
                                     "ce_primary_end": "2025 Q2", "ce_flagged_quarters": ["2025 Q3", "2025 Q4"]})
    if args.reuse:
        from shutil import copy2
        previous = read(args.reuse / "design.json")
        current = read(args.out / "design.json")
        assert all(previous[k] == current[k] for k in
                   ("inputs", "quarters", "options", "parallel", "price_reference"))
        reused = []
        for profile in queue:
            ident = profile["sample_id"]
            accepted = args.reuse / f"{ident}.accepted.json"
            if accepted.is_file():
                raw = args.reuse / f"{ident}.jsonl"
                assert [r["quarter"] for r in read(accepted)["quarters"]] == list(plans)
                for artifact in (accepted, raw):
                    copy2(artifact, args.out / artifact.name)
                    reused.append({"file": artifact.name, "sha256": hashlib.sha256(artifact.read_bytes()).hexdigest()})
        write(args.out / "reuse.json", {"source": str(args.reuse), "files": reused})
    pending = [p for p in queue if not (args.out / f"{p['sample_id']}.accepted.json").is_file()]
    server, port = launch(args.out)
    started = time.monotonic()
    failures = {}
    try:
        runtime, old = ollama.verify_runtime(server, port), read(RUNTIME)
        assert all(runtime[k] == old[k] for k in ("model", "digest", "details", "template_sha256", "server_version"))
        write(args.out / "runtime.json", runtime)
        for offset in range(0, len(pending), PARALLEL):
            with ThreadPoolExecutor(max_workers=PARALLEL) as pool:
                batch = {pool.submit(simulate, p, starts, plans, args.out, port, args.price_reference): p["sample_id"]
                         for p in pending[offset:offset + PARALLEL]}
                for future in as_completed(batch):
                    try:
                        print(f"{future.result()} accepted all 24 quarters", flush=True)
                    except Exception as error:
                        failures[batch[future]] = repr(error)
                        print(f"{batch[future]} failed: {error!r}", flush=True)
            if failures:
                break
    finally:
        if server.poll() is None:
            server.terminate()
        server.wait(timeout=12)
        write(args.out / "cleanup.json", {"pid": server.pid, "exit_code": server.returncode})
    completed = len(list(args.out.glob("*.accepted.json")))
    write(args.out / "completion.json", {"households": completed, "predictions": completed * len(plans),
                                         "failures": failures, "seconds": round(time.monotonic() - started, 2)})
    if completed != len(queue):
        raise RuntimeError(f"Only {completed} of {len(queue)} households completed.")


if __name__ == "__main__":
    main()
