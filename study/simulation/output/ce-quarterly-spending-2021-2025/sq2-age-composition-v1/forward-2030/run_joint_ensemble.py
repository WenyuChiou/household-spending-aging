"""Rerun every SQ2 household on each joint price-and-income path."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
from pathlib import Path
from time import monotonic

from prepare_joint_paths import QUARTERS
from project_spending_fan import HISTORICAL
from report_sq2 import weights
from run_sq2 import HERE, ORIGINAL, FUTURE, PILOT, infer, prepare, project, select_profiles, sha, sq1
import numpy as np


ANCHOR_PERIODS = ("2025 Q1", "2025 Q2", "2025 Q3", "2025 Q4")
BASE = HERE / "gemma-full-v1"


@dataclass(frozen=True)
class Start:
    person: dict
    amounts: dict
    cap: int
    income: tuple
    saved_sha: str


def read_paths(source):
    receipt = sq1.read(source / "receipt.json")
    assert receipt["drivers_sha256"] == sha(source / "drivers.csv")
    paths = {name: {} for name in receipt["members"]}
    for row in sq1.rows(source / "drivers.csv"):
        name, quarter = row.pop("member"), row.pop("quarter")
        assert quarter not in paths[name]
        paths[name][quarter] = {key: float(value) for key, value in row.items()}
    assert len(paths) == 5 and all(tuple(rows) == QUARTERS for rows in paths.values())
    return paths, receipt


def starting_states(groups, driver_receipt):
    price, _ = prepare()
    q4 = price["2025 Q4"]
    old_cpi = [float(r["CPIAUCSL"]) for r in sq1.rows(HISTORICAL / "CPIAUCSL.csv")
               if r["observation_date"][:7] in ("2019-10", "2019-11", "2019-12")]
    assert len(old_cpi) == 3
    price_growth = float(q4["cpiu"]) / np.mean(old_cpi)
    wage_growth = float(q4["eci_wages_salaries"]) / driver_receipt["index_2019_q4_eci"]
    accepted = sq1.read(HERE / "gemma-full-report-v1" / "receipt.json")
    assert accepted["batch_completion_sha256"] == sha(BASE / "completion.json")
    states = {}
    for entries in groups.values():
        for person, archive in entries:
            ident = person["sample_id"]
            saved = BASE / f"{ident}.accepted.json"
            record = sq1.read(saved)
            assert record["id"] == ident and tuple(row["quarter"] for row in record["quarters"]) == FUTURE
            amounts = {row["quarter"]: row["gemma"] for row in record["quarters"][:2]}
            old = sq1.read(archive / f"{ident}.accepted.json")
            assert old["profile"] == ident
            amounts.update({r["quarter"]: r["gemma"] for r in old["quarters"] if r["quarter"] in ANCHOR_PERIODS[:2]})
            assert set(amounts) == set(ANCHOR_PERIODS)
            for vector in amounts.values():
                assert len(vector) == 8 and min(vector) >= 0 and np.isfinite(vector).all()
            total = max(0, float(person["pretax_income_past_12_months_usd"]))
            def read_income(column):
                return max(0, float(person[column] or 0))
            wages = read_income("wages_salary_past_12_months_usd")
            benefits = read_income("social_security_or_railroad_past_12_months_usd") + read_income("ssi_past_12_months_usd")
            if wages+benefits > total:
                scale = total/(wages+benefits)
                wages, benefits = wages*scale, benefits*scale
            other = max(0, total-wages-benefits)
            income = (round(wages*wage_growth, 2), round(benefits*price_growth, 2), round(other*price_growth, 2))
            cap = record["quarters"][1]["cap"]
            assert cap > 0 and sum(amounts["2025 Q4"]) <= cap + 1e-7
            states[ident] = Start(person, amounts, cap, income, sha(saved))
    assert len(states) == 500
    return states, price, [row["sample_id"] for rank in range(25) for entries in groups.values()
                           if rank < len(entries) for row, _ in [entries[rank]]]


def decision(start, quarter, driver, previous_driver, history, anchor_prices):
    wage, benefit, other = start.income
    income = (wage*driver["wage_ratio"], benefit*driver["benefit_ratio"], other)
    ratio = sum(income)/sum(start.income) if sum(start.income) else driver["cpi_ratio"]
    cap = max(1, int(start.cap*ratio))
    seasonal_key = ANCHOR_PERIODS[int(quarter[-1])-1]
    baseline = []
    for category, value in zip(sq1.KEYS, start.amounts[seasonal_key], strict=True):
        series = "cpiu_medical_price_index" if category == "healthcare" else "cpiu"
        factor = driver["medical_ratio"] if category == "healthcare" else driver["cpi_ratio"]
        baseline.append(round(value*float(anchor_prices["2025 Q4"][series])/float(anchor_prices[seasonal_key][series])*factor, 2))
    person = start.person
    table = "\n".join(f"{category.replace('_', ' ')} | " + " | ".join(f"{v[i]:.2f}" for v in history[-4:])
                      + f" | {baseline[i]:.2f}" for i, category in enumerate(sq1.KEYS))
    def change(key):
        return 100*(driver[key]/previous_driver[key]-1)
    body = (
        f"Decide spending for this US consumer unit in {quarter}. Use the information below. "
        f"Fixed profile: {person['region']}, reference age {person['reference_person_age']} at sampling, "
        f"{person['household_size']} people, {person['earners']} earners, {person['housing_tenure']}, {person['owned_vehicles']} vehicles.\n"
        f"Scenario annualized pretax income proxy in nominal USD: wages {income[0]:.2f}, indexed retirement/SSI {income[1]:.2f}, "
        f"other {income[2]:.2f}, total {sum(income):.2f}. Common starting total: {sum(start.income):.2f}. "
        f"Maximum spending this quarter: {cap}. It is a separate hard limit.\n"
        f"Changes from prior quarter: general prices {change('cpi_ratio'):+.3f}%, medical prices {change('medical_ratio'):+.3f}%, "
        f"market wages {change('wage_ratio'):+.3f}%. Annual gasoline forecast: ${driver['gas_usd_per_gallon']:.2f} per gallon.\n"
        f"Nominal USD by category | previous four simulated quarters, oldest first | same-season price-adjusted reference\n{table}\n"
        "The reference already reflects price changes. Consider how purchasing power, housing and routine obligations "
        "affect the budget. Change categories where the household would cut back, substitute, or defer a purchase. "
        "Keep a category at zero adjustment when the information supports its reference. "
        f"Return only eight integer percentage adjustments from -100 to 150 in the table order. Their implied spending must total at most {cap}."
    )
    return body, baseline, cap, [round(value, 2) for value in income]


def predict(member, ident, start, path, prices, port, out):
    saved = out / f"{ident}.accepted.json"
    history = [start.amounts[q] for q in ANCHOR_PERIODS]
    previous = {key: 1.0 for key in ("cpi_ratio", "medical_ratio", "wage_ratio")}
    rows = []
    with (out / f"{ident}.jsonl").open("x", encoding="utf-8", newline="\n") as log:
        for quarter, driver in path.items():
            body, reference, cap, income = decision(start, quarter, driver, previous, history, prices)
            payload = {"model": sq1.MODEL, "messages": [{"role": "user", "content": body}], "stream": False,
                       "think": False, "keep_alive": "20m", "format": sq1.ADJUST_FORMAT, "options": sq1.OPTIONS}
            delta, attempts, response = infer(port, payload, log, quarter)
            assert response["prompt_eval_count"] < sq1.OPTIONS["num_ctx"]-sq1.OPTIONS["num_predict"]
            selected, scaled = project(reference, delta, cap)
            assert min(selected) >= 0 and sum(selected) <= cap + 1e-7
            rows.append(dict(quarter=quarter, nominal_usd=selected, adjustment_pct=delta, attempts=attempts,
                             price_reference=reference, income_proxy=income, cap=cap, scaled=scaled))
            history.append(selected)
            previous = driver
    pending = saved.with_suffix(".partial")
    sq1.write(pending, dict(member=member, id=ident, anchor_sha256=start.saved_sha, quarters=rows))
    pending.replace(saved)
    return sum(r["attempts"] for r in rows)


def verify(member, ident, start, out, path, prices):
    saved = sq1.read(out / member / f"{ident}.accepted.json")
    assert (saved["member"], saved["id"], saved["anchor_sha256"]) == (member, ident, start.saved_sha)
    raw_rows = [json.loads(line) for line in (out / member / f"{ident}.jsonl").read_text(encoding="utf-8").splitlines()]
    history = [start.amounts[q] for q in ANCHOR_PERIODS]
    previous = {key: 1.0 for key in ("cpi_ratio", "medical_ratio", "wage_ratio")}
    cursor = 0
    for quarter, row in zip(QUARTERS, saved["quarters"], strict=True):
        prompt, reference, cap, income = decision(start, quarter, path[quarter], previous, history, prices)
        assert (quarter, reference, cap, income) == (row["quarter"], row["price_reference"], row["cap"], row["income_proxy"])
        assert 1 <= row["attempts"] <= 2
        assert raw_rows[cursor]["request"]["messages"][0]["content"] == prompt
        cursor += row["attempts"]
        reply = json.loads(raw_rows[cursor-1]["raw"])
        delta = json.loads(reply["message"]["content"])
        assert raw_rows[cursor-1]["status"] == 200 and reply["model"] == sq1.MODEL and reply["done_reason"] == "stop"
        assert row["adjustment_pct"] == delta and len(delta) == 8 and all(type(d) is int and -100 <= d <= 150 for d in delta)
        values, scaled = project(reference, delta, cap)
        assert (values, scaled) == (row["nominal_usd"], row["scaled"])
        assert sum(values) <= cap + 1e-7
        history.append(values)
        previous = path[quarter]
    assert cursor == len(raw_rows)
    return saved["quarters"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    paths, receipt = read_paths(args.paths)
    groups = select_profiles()
    starts, prices, queue = starting_states(groups, receipt)
    assert len(queue) == len(set(queue)) == len(starts)
    assert all(ident in starts for ident in PILOT)
    check = []
    last = {key: 1.0 for key in ("cpi_ratio", "medical_ratio", "wage_ratio")}
    for ident in queue:
        s = starts[ident]
        history = [s.amounts[q] for q in ANCHOR_PERIODS]
        args_all = [decision(s, QUARTERS[0], path[QUARTERS[0]], last, history, prices) for path in paths.values()]
        assert all(x[2] > 0 for x in args_all)
        if sum(s.income) > 0:
            check.append(len({tuple(x[3]) for x in args_all}) > 1)
    assert any(check)
    age_weights, region_weights, _ = weights()
    if args.preflight:
        print(len(starts), "households", len(paths), "paths", len(QUARTERS), "quarters", sum(check), "households with different starting-quarter income proxies")
        return
    out = args.output
    out.mkdir()
    for member in paths:
        (out/member).mkdir()
    sq1.write(out/"design.json", dict(members=list(paths), households=len(starts), quarter_list=QUARTERS,
              batch_expected=len(starts)*len(paths)*len(QUARTERS), driver_sha256=receipt["drivers_sha256"],
              runner_sha256=sha(Path(__file__)), model=sq1.MODEL, options=sq1.OPTIONS, ce_2026_holdout_read=False,
              start="shared saved 2025 Q4 history by household", scope="paired price-income scenario envelope"))
    proc, port = sq1.launch(out)
    initial_time = monotonic()
    completed, calls = 0, 0
    try:
        runtime = sq1.ollama.verify_runtime(proc, port)
        original = sq1.read(ORIGINAL/"runtime.json")
        assert {k: v for k, v in original.items() if k != "pid"} == {k: v for k, v in runtime.items() if k != "pid"}
        sq1.write(out/"runtime.json", runtime)
        status, payload = sq1.ollama.request(port, "/api/generate", sq1.compact({
            "model": sq1.MODEL, "keep_alive": "20m", "options": sq1.OPTIONS}).encode(), timeout=260)
        preload = json.loads(payload)
        sq1.write(out/"preload.json", preload)
        assert status == 200 and preload.get("done_reason") == "load"
        print("Verified same Gemma checkpoint and runtime. Starting 5 paths x 4 smoke-test households.", flush=True)
        with ThreadPoolExecutor(max_workers=sq1.PARALLEL) as pool:
            for phase in (PILOT, [i for i in queue if i not in PILOT]):
                for member, path in paths.items():
                    for i in range(0, len(phase), sq1.PARALLEL):
                        jobs = [(ident, pool.submit(predict, member, ident, starts[ident], path, prices, port, out/member))
                                for ident in phase[i:i+sq1.PARALLEL]]
                        for ident, job in jobs:
                            count = job.result()
                            verify(member, ident, starts[ident], out, path, prices)
                            calls += count
                            completed += 1
                        if completed % 20 == 0 or len(phase) == len(PILOT):
                            print(f"{completed}/{len(starts)*len(paths)} verified household paths | {member} | {calls} calls", flush=True)
                if phase is PILOT:
                    sq1.write(out/"pilot-completion.json", dict(verified_household_paths=completed, verified_quarters=completed*len(QUARTERS),
                             calls=calls, elapsed_seconds=round(monotonic()-initial_time, 2)))
    finally:
        if proc.poll() is None:
            proc.terminate()
        proc.wait(timeout=15)
        sq1.write(out/"simulation-completion.json", dict(verified_household_paths=completed, inference_calls=calls,
                 verified_quarters=completed*len(QUARTERS), expected_household_paths=len(starts)*len(paths),
                 elapsed_seconds=round(monotonic()-initial_time, 2), ollama_exit=proc.returncode))
    assert completed == len(starts)*len(paths)
    from summarize_joint_ensemble import summarize
    summarize(out, paths, groups, starts, prices, age_weights, region_weights, verify)


if __name__ == "__main__":
    main()
