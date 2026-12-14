"""Run a prospective, exogenous-price extension of the saved SQ1 Gemma trajectories."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
import shutil
import sys
import time


HERE = Path(__file__).resolve().parent
COHORT = HERE.parents[1] / "region-age-eight-groups" / "group-pilot-v3" / "household-cohort-12q-20261113"
sys.path.insert(0, str(COHORT))
import run_warmup as sq1
from simulate import infer, project

ORIGINAL = COHORT / "warmup-2020-gemma-reference-full-v2"
EXTENSION = COHORT / "sq1-age-extension-run-v1"
INDEX_PATH = HERE / "prepared" / "cbo-quarterly-indices.csv"
ANNUAL_PRICE_PATH = HERE / "prepared" / "price-path-annual.csv"
ANCHORS = ("2024 Q3", "2024 Q4", "2025 Q1", "2025 Q2")
FUTURE = ("2025 Q3", "2025 Q4", *(f"{y} Q{q}" for y in range(2026, 2031) for q in range(1, 5)))
PILOT = ("Northeast-45-54-01", "South-65+-01", "Midwest-35-44-01", "West-Under-35-01")
FIRST_PILOT_RUNNER = "cc53df393b6f2dca03dd3a13708eeb133a804c17367267fb60fbfb330521cc15"


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def age_bin(person):
    age = int(person["reference_person_age"])
    return next(label for cutoff, label in ((25, "Under 25"), (35, "25–34"), (45, "35–44"),
                                             (55, "45–54"), (65, "55–64"), (150, "65+")) if age < cutoff)


def select_profiles():
    main_sample = sq1.INTAKE / "sampled-households.csv"
    extra_sample = EXTENSION / "sampled-households.csv"
    assert sha(main_sample) == sq1.read(ORIGINAL / "design.json")["inputs"][str(main_sample)]
    assert sha(extra_sample) == sq1.read(EXTENSION / "design.json")["sample_sha256"]
    groups = {}
    for path, archive in ((main_sample, ORIGINAL), (extra_sample, EXTENSION)):
        for person in sq1.rows(path):
            cell = (person["region"], age_bin(person))
            groups.setdefault(cell, []).append((person, archive))
    assert len(groups) == 24 and sum(map(len, groups.values())) == 500
    return groups


def prepare():
    receipt = sq1.read(HERE / "prepared" / "receipt.json")
    assert all(sha(path) == receipt["output_sha256"][path.name] for path in (INDEX_PATH, ANNUAL_PRICE_PATH))
    prices = {r["quarter"].upper().replace("Q", " Q"): r for r in sq1.rows(INDEX_PATH)}
    assert prices["2025 Q2"]["estimate_type"] == "actual"
    assert all(prices[q]["estimate_type"] == "projected" for q in FUTURE)
    gas = {row["year"]: float(row["eia_gasoline_nominal_usd_per_gallon"]) for row in sq1.rows(ANNUAL_PRICE_PATH)}
    return prices, gas


def initial(person, archive):
    ident = person["sample_id"]
    path = archive / f"{ident}.accepted.json"
    record = sq1.read(path)
    assert record["profile"] == ident and tuple(record["group"]) == sq1.group(person)
    histories = {row["quarter"]: row for row in record["quarters"] if row["quarter"] in ANCHORS}
    assert tuple(histories) == ANCHORS
    for row in histories.values():
        assert len(row["gemma"]) == 8 and all(math.isfinite(v) and v >= 0 for v in row["gemma"])
        assert sum(row["gemma"]) <= row["cap"] + 1e-7
    return histories, sha(path)


def forecast_inputs(person, quarter, prices, gas, starts, previous):
    history = previous[-4:]
    calendar_index = FUTURE.index(quarter)
    previous_quarter = FUTURE[calendar_index - 1] if calendar_index else "2025 Q2"
    current, last = prices[quarter], prices[previous_quarter]
    seasonal_period = next(q for q in ANCHORS if q[-1] == quarter[-1])
    seasonal = starts[seasonal_period]["gemma"]
    seasonal_idx = prices[seasonal_period]
    levels = []
    for key, value in zip(sq1.KEYS, seasonal, strict=True):
        series = "cpiu_medical_price_index" if key == "healthcare" else "cpiu"
        # A forecast-vintage 2024 Q3/Q4 level is required for the two seasonal anchors.
        levels.append(round(value * float(current[series]) / float(seasonal_idx[series]), 2))
    cap = int(starts["2025 Q2"]["cap"] * float(current["cpiu"]) / float(prices["2025 Q2"]["cpiu"]))
    table = "\n".join(
        f"{key.replace('_', ' ')} | " + " | ".join(f"{row[index]:.2f}" for row in history) + f" | {levels[index]:.2f}"
        for index, key in enumerate(sq1.KEYS)
    )
    general = 100 * (float(current["cpiu"]) / float(last["cpiu"]) - 1)
    medical = 100 * (float(current["cpiu_medical_price_index"]) / float(last["cpiu_medical_price_index"]) - 1)
    wage = 100 * (float(current["eci_wages_salaries"]) / float(last["eci_wages_salaries"]) - 1)
    body = (
        f"Plan this US consumer unit's nominal spending for {quarter} under a fixed future scenario. "
        f"2020 survey profile: {person['region']}, reference person age {person['reference_person_age']}, "
        f"{person['household_size']} people, {person['earners']} earners, {person['housing_tenure']}, "
        f"{person['owned_vehicles']} owned vehicles. Then-observed annual pre-tax income "
        f"${person['pretax_income_past_12_months_usd']}, wages ${person['wages_salary_past_12_months_usd'] or 'unknown'}, "
        f"Social Security or railroad ${person['social_security_or_railroad_past_12_months_usd'] or 'unknown'}, "
        f"other pension ${person['other_pension_past_12_months_usd'] or 'unknown'}. "
        "The household characteristics are held fixed. Current household income is unknown.\n"
        f"External forecasts since prior quarter: general prices {general:+.3f}%, medical prices {medical:+.3f}%, "
        f"private wages {wage:+.3f}%. US annual gasoline forecast ${gas[quarter[:4]]:.2f}/gallon. "
        "General prices apply where a separate category index is unavailable. Gasoline is only part of transport. "
        "Private wage growth describes the broader market.\n"
        "Quarterly USD | own four simulated past quarters, oldest first | price-only same-season reference.\n"
        f"{table}\n"
        "The reference already includes price changes and season. Use the household profile and spending history "
        "to decide whether to adjust each amount. Consider recurring obligations and shifts across categories. "
        "Avoid unsupported events. Use zero where available signals support keeping the reference. "
        f"Total cannot exceed ${cap}. Return exactly eight integer percentage adjustments from -100 to 150 "
        "in table order as a JSON array. A value of -10 spends ten percent less than the reference."
    )
    return body, levels, cap


def trajectory(entry, out, prices, gas, port):
    person, archive = entry
    ident = person["sample_id"]
    starts, input_sha = initial(person, archive)
    history = [row["gemma"] for row in starts.values()]
    accepted = []
    with (out / f"{ident}.jsonl").open("x", encoding="utf-8", newline="\n") as log:
        for quarter in FUTURE:
            body, base, cap = forecast_inputs(person, quarter, prices, gas, starts, history)
            request = {"model": sq1.MODEL, "messages": [{"role": "user", "content": body}],
                       "stream": False, "think": False, "keep_alive": "20m", "format": sq1.ADJUST_FORMAT,
                       "options": sq1.OPTIONS}
            delta, attempts, response = infer(port, request, log, quarter)
            assert response["prompt_eval_count"] < sq1.OPTIONS["num_ctx"] - sq1.OPTIONS["num_predict"]
            values, scaled = project(base, delta, cap)
            assert len(values) == 8 and all(math.isfinite(v) and v >= 0 for v in values)
            assert sum(values) <= cap + 1e-7
            accepted.append(dict(quarter=quarter, price_only=base, adjustments_pct=delta, gemma=values,
                                 cap=cap, scaled=scaled, attempts=attempts,
                                 prompt_tokens=response["prompt_eval_count"], output_tokens=response["eval_count"]))
            history.append(values)
    sq1.write(out / f"{ident}.accepted.json", dict(id=ident, region=person["region"], age=age_bin(person),
              input_sha256=input_sha, quarters=accepted))
    return ident, sum(row["attempts"] for row in accepted)


def add_seasonal_prices(prices):
    backup = HERE / "sources" / "cbo-quarterly.csv"
    expected = sq1.read(HERE / "prepared" / "receipt.json")["source_sha256"][backup.name]
    assert sha(backup) == expected
    keys = {"cpiu", "cpiu_medical_price_index"}
    for period in ("2024 Q3", "2024 Q4"):
        values = {r["variable"]: r["value"] for r in sq1.rows(backup)
                  if r["date"] == period.replace(" ", "").lower() and r["variable"] in keys
                  and r["estimate_type"] == "actual"}
        assert set(values) == keys, (period, values)
        prices[period] = values


def verify_trajectory(entry, path, prices, gas):
    person, archive = entry
    ident = person["sample_id"]
    persisted = sq1.read(path / f"{ident}.accepted.json")
    starts, input_sha = initial(person, archive)
    assert persisted["id"] == ident and persisted["input_sha256"] == input_sha
    assert (persisted["region"], persisted["age"]) == (person["region"], age_bin(person))
    history = [row["gemma"] for row in starts.values()]
    raw = [json.loads(line) for line in (path / f"{ident}.jsonl").read_text(encoding="utf-8").splitlines()]
    cursor = 0
    for period, row in zip(FUTURE, persisted["quarters"], strict=True):
        body, baseline, cap = forecast_inputs(person, period, prices, gas, starts, history)
        assert period == row["quarter"] and baseline == row["price_only"] and cap == row["cap"]
        attempts = row["attempts"]
        assert attempts in (1, 2)
        for attempt, request in enumerate(raw[cursor:cursor+attempts], 1):
            assert request["id"] == period and request["attempt"] == attempt and request["status"] == 200
            prompt = request["request"]["messages"][0]["content"]
            assert prompt == (body if attempt == 1 else body +
                              "\nReturn a valid array with eight integers only. Each value must be between -100 and 150.")
            assert request["request"]["options"] == sq1.OPTIONS
        cursor += attempts
        answer = json.loads(raw[cursor-1]["raw"])
        assert answer["model"] == sq1.MODEL and answer["done"] and answer["done_reason"] == "stop"
        delta = json.loads(answer["message"]["content"])
        assert delta == row["adjustments_pct"] and len(delta) == 8
        assert all(type(d) is int and -100 <= d <= 150 for d in delta)
        values, scaled = project(baseline, delta, cap)
        assert values == row["gemma"] and scaled == row["scaled"] and sum(values) <= cap + 1e-7
        history.append(values)
    assert cursor == len(raw)
    return persisted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--mode", choices=("check", "pilot", "verify-pilot", "full"), required=True)
    parser.add_argument("--reuse-pilot", type=Path)
    args = parser.parse_args()
    groups = select_profiles()
    choices = [entry for entries in groups.values() for entry in entries]
    prices, gas = prepare()
    add_seasonal_prices(prices)
    pilot = [entry for entry in choices if entry[0]["sample_id"] in PILOT]
    selection = pilot if args.mode in ("pilot", "verify-pilot") else choices
    assert len(pilot) == len(PILOT)
    for person, archive in selection:
        starting, _ = initial(person, archive)
        history = [row["gemma"] for row in starting.values()]
        text, reference, cap = forecast_inputs(person, FUTURE[0], prices, gas, starting, history)
        assert len(reference) == 8 and cap > 0 and text
    if args.mode == "check":
        print(f"{len(selection)} starts in {len(groups)} region/age cells checked; {len(FUTURE)} future quarters", flush=True)
        return
    out = args.out
    reuse = args.reuse_pilot if args.mode == "full" else out if args.mode == "verify-pilot" else None
    if reuse:
        design = sq1.read(reuse / "design.json")
        assert design["mode"] == "pilot" and design["runner_sha256"] == FIRST_PILOT_RUNNER
        assert sq1.read(reuse / "completion.json")["accepted_households"] == len(pilot)
        for entry in pilot:
            record = verify_trajectory(entry, reuse, prices, gas)
            report = [r for r in record["quarters"] if r["quarter"].startswith("2030")]
            print(record["id"], round(sum(sum(r["gemma"]) for r in report), 2),
                  sum(any(r["adjustments_pct"]) for r in record["quarters"]), flush=True)
        if args.mode == "verify-pilot":
            print(f"Verified {len(pilot)*len(FUTURE)} saved forecasts against model replies, inputs and budget caps.", flush=True)
            return
    out.mkdir()
    reused = {}
    if reuse:
        for ident in PILOT:
            for extension in ("accepted.json", "jsonl"):
                name = f"{ident}.{extension}"
                shutil.copyfile(reuse / name, out / name)
                reused[name] = sha(out / name)
    sq1.write(out / "design.json", dict(python=sys.version.split()[0], mode=args.mode,
              runner_sha256=sha(Path(__file__)), source_sha256=sha(HERE / "sources" / "cbo-quarterly.csv"),
              prices_sha256=sha(INDEX_PATH), annual_prices_sha256=sha(ANNUAL_PRICE_PATH),
              profile_count=len(selection), expected_predictions=len(selection)*len(FUTURE),
              group_sizes={" / ".join(cell): len(entries) for cell, entries in groups.items()}, quarters=FUTURE,
              comparison_start="2026 Q1", initial_states="raw SQ1 trajectories through 2025 Q2",
              held_out_ce_2026_accessed=False, options=sq1.OPTIONS, categories=sq1.KEYS,
              reused_pilot_artifacts=reused))
    started = time.monotonic()
    proc, port = sq1.launch(out)
    accepted, calls = (len(pilot) if reuse else 0), 0
    try:
        runtime = sq1.ollama.verify_runtime(proc, port)
        expected = sq1.read(ORIGINAL / "runtime.json")
        for key in ("model", "digest", "details", "template_sha256", "server_version"):
            if runtime[key] != expected[key]:
                raise RuntimeError(f"Gemma runtime changed: {key}")
        sq1.write(out / "runtime.json", runtime)
        if reuse:
            original_runtime = sq1.read(reuse / "runtime.json")
            assert {k: v for k, v in runtime.items() if k != "pid"} == {
                k: v for k, v in original_runtime.items() if k != "pid"}
        status, payload = sq1.ollama.request(port, "/api/generate", sq1.compact({
            "model": sq1.MODEL, "keep_alive": "20m", "options": sq1.OPTIONS}).encode(), timeout=260)
        preload = json.loads(payload)
        sq1.write(out / "preload.json", preload)
        if status != 200 or preload.get("done_reason") != "load":
            raise RuntimeError(f"Gemma preload failed (HTTP {status})")
        queue = [entry for entry in selection if not reuse or entry[0]["sample_id"] not in PILOT]
        print(f"Gemma {runtime['server_version']} verified; {len(queue)} fresh households x {len(FUTURE)} quarters", flush=True)
        with ThreadPoolExecutor(max_workers=sq1.PARALLEL) as pool:
            for i in range(0, len(queue), sq1.PARALLEL):
                chunk = [pool.submit(trajectory, entry, out, prices, gas, port)
                         for entry in queue[i:i+sq1.PARALLEL]]
                errors = []
                for job in chunk:
                    try:
                        ident, count = job.result()
                    except Exception as error:
                        errors.append(error)
                    else:
                        accepted += 1
                        calls += count
                        print(f"{accepted}/{len(selection)} {ident}: {len(FUTURE)} quarters; {count} calls", flush=True)
                if errors:
                    raise ExceptionGroup("SQ2 batch failed", errors)
    finally:
        if proc.poll() is None:
            proc.terminate()
        proc.wait(timeout=15)
        sq1.write(out / "completion.json", dict(accepted_households=accepted,
                 accepted_predictions=accepted*len(FUTURE), accepted_trajectory_calls=calls, reused_households=len(pilot) if reuse else 0,
                 expected_households=len(selection), elapsed_seconds=round(time.monotonic()-started, 2),
                 ollama_pid=proc.pid, ollama_exit=proc.returncode))


if __name__ == "__main__":
    main()
