"""Replay quarterly U.S. spending for one household with local Gemma."""

import argparse
import csv
from decimal import Decimal, ROUND_DOWN
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import time

ROOT = Path(__file__).resolve().parent
MODEL = "gemma4:12b"
CATEGORIES = ("housing", "food_at_home", "food_away_from_home", "transportation",
              "healthcare", "personal_insurance_pensions", "entertainment", "other")
PRICES = ("all_items", "food_at_home", "food_away_from_home", "rent", "gasoline", "medical_care")
ITEMS = {"210110": "rent", "470111": "gasoline", "540000": "prescription drugs"}
STARTUP_CATEGORIES = {
    "210110": "housing", "260111": "housing", "270102": "housing",
    "270211": "housing", "350110": "housing", "690114": "housing",
    "470111": "transportation", "500110": "transportation", "620114": "transportation",
    "540000": "healthcare", "440120": "other",
}
PAY_PERIODS_PER_YEAR = {"every two weeks": 26}
PRICE_BY_CATEGORY = {"food_at_home": "food_at_home", "food_away_from_home": "food_away_from_home",
                     "healthcare": "medical_care"}
SUBCATEGORIES = {"gasoline": "transportation", "prescription_drugs": "healthcare"}
SUBCATEGORY_UCCS = {"gasoline": "470111", "prescription_drugs": "540000"}
PEER_REFERENCE = ROOT / "data" / "peer_reference_one_person_2018_2019.json"
QUARTERS = tuple((year, quarter) for year in range(2021, 2026) for quarter in range(1, 5))
CENT = Decimal("0.01")
MAX_ATTEMPTS = 3


def read_json(path):
    return json.loads(path.read_bytes())


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def money(value):
    return Decimal(str(value)).quantize(CENT)


def known(series, cutoff):
    return sorted((row for row in series["observations"] if row["date"] < cutoff),
                  key=lambda row: row["period"])


def household_state(profile, market, cutoff):
    start_wages = known(market["wages"], "2021-01-01")[-1]
    latest_wages = known(market["wages"], cutoff)[-1]
    wage_factor = Decimal(latest_wages["value"]) / Decimal(start_wages["value"])
    start_rent = known(market["rent"], "2021-01-01")[-1]
    annual_rent_reference = known(market["rent"], f"{cutoff[:4]}-01-01")[-1]
    rent_factor = Decimal(annual_rent_reference["value"]) / Decimal(start_rent["value"])
    paycheck = Decimal(profile["gross_pay_usd"]) * wage_factor
    net_ratio = Decimal(profile["estimated_after_tax_12m_usd"]) / Decimal(profile["pretax_12m_usd"])
    if not 0 < net_ratio <= 1:
        raise ValueError("The wage-only income scenario requires a valid historical after-tax ratio")
    return {
        "paycheck": money(paycheck),
        "net_ratio": net_ratio,
        "resources": money(paycheck * PAY_PERIODS_PER_YEAR[profile["pay_frequency"]] * net_ratio / 4),
        "rent": money(Decimal(profile["observed_rent_usd"]) * rent_factor) * 3,
        "wage_release": latest_wages["date"],
        "rent_release": annual_rent_reference["date"],
    }


def starting_expenses(profile):
    expenses = dict.fromkeys(CATEGORIES, Decimal(0))
    observed_items = {ucc: name for name, ucc in SUBCATEGORY_UCCS.items()}
    items = dict.fromkeys(SUBCATEGORIES, Decimal(0))
    for row in profile["observations"]:
        ucc = row["ucc"]
        value = money(row["usd"])
        if ucc != "210110":
            expenses[STARTUP_CATEGORIES[ucc]] += value
        if ucc in observed_items:
            items[observed_items[ucc]] += value
    return expenses, items


def quarter_price_ratios(market, cutoff, previous_cutoff):
    ratios = {}
    for key in PRICES:
        current = known(market[key], cutoff)[-3:]
        previous = known(market[key], previous_cutoff)[-3:]
        ratios[key] = (sum(Decimal(row["value"]) for row in current) /
                       sum(Decimal(row["value"]) for row in previous))
    return ratios


def make_prompt(profile, market, year, quarter, previous, previous_items):
    cutoff = f"{year}-{3 * quarter - 2:02}-01"
    state = household_state(profile, market, cutoff)
    known_prices = {key: {r["period"]: r for r in known(market[key], cutoff)} for key in PRICES}
    months = sorted(set().union(*(rows.keys() for rows in known_prices.values())))[-6:]
    price_lines = []
    for month in months:
        values = [f'{r["value"]} ({r["date"]})' if (r := known_prices[key].get(month)) else "NA"
                  for key in PRICES]
        price_lines.append(" | ".join([month, *values]))
    changes = []
    for key, observations in known_prices.items():
        available = [Decimal(observations[month]["value"]) for month in months if month in observations]
        if len(available) >= 6:
            change = (sum(available[-3:]) / sum(available[:3]) - 1) * 100
            changes.append(f"{key} {change:+.2f}%")
    initial_expenses = initial_items = None
    if previous is not None:
        prior_cutoff = f"{year}-{3 * quarter - 5:02}-01" if quarter > 1 else f"{year-1}-10-01"
        prior_state = household_state(profile, market, prior_cutoff)
        last_nonrent = sum(previous.values()) - prior_state["rent"]
        ratios = quarter_price_ratios(market, cutoff, prior_cutoff)
        adjusted = Decimal(0)
        for category in CATEGORIES:
            amount = previous[category]
            if category == "housing":
                amount -= prior_state["rent"]
            if category == "transportation":
                gasoline = previous_items["gasoline_usd"]
                adjusted += gasoline * ratios["gasoline"]
                amount -= gasoline
            adjusted += amount * ratios[PRICE_BY_CATEGORY.get(category, "all_items")]
        reference = money(adjusted)
        gas_reference = money(previous_items["gasoline_usd"] * ratios["gasoline"])
        context = (f"Previous quarter available resources USD {prior_state['resources']}; "
                   f"rent USD {prior_state['rent']}; spending excluding rent USD {last_nonrent}.\n"
                   f"Previous gasoline USD {previous_items['gasoline_usd']}; prescription drugs "
                   f"USD {previous_items['prescription_drugs_usd']}. Holding usage fixed, the gasoline "
                   f"price change alone gives USD {gas_reference} for this quarter.")
        decision = (f"The price-only reference for non-rent spending is USD {reference}. "
                    "Choose a whole percent change from -100 to 100 relative to that reference. "
                    "A zero means the price-adjusted amount. Use a positive or negative value when "
                    "you expect changes in purchasing behavior beyond price changes. "
                    "The program limits the resulting amount to this quarter's available resources.")
    else:
        initial_expenses, initial_items = starting_expenses(profile)
        reference = sum(initial_expenses.values())
        room = state["resources"] - state["rent"] - reference
        if room < 0:
            raise ValueError("The starting rent and observed expenses exceed the available resources")
        context = ("Use the household's observed quarter as the starting budget. "
                   f"The program already reserves rent and USD {reference} of observed non-rent expenses.\n"
                   + "\n".join(f"{name} | {value}" for name, value in initial_expenses.items() if value)
                   + f"\nThe reserved amounts already include gasoline USD {initial_items['gasoline']} "
                   f"and prescription drugs USD {initial_items['prescription_drugs']}. "
                   "For the two item shares, use only additional spending in each parent category.")
        decision = (f"USD {room} remains after the observed expenses. Choose a whole percent "
                    "from 0 to 100 of that remainder for expenses missing from the observed history. "
                    "Assign weights only to this additional spending. The rest can stay unspent.")
    history = [
        f'{row["month"]} | {profile.get("item_labels", ITEMS)[row["ucc"]]} | {money(row["usd"])}'
        for row in profile["observations"]
    ]
    prior = [
        f"{name} | {previous[name]}" for name in CATEGORIES
    ] if previous else ["First quarter. Use the survey history above to initialize spending."]
    peer = read_json(PEER_REFERENCE)
    peer_rows = ["No peer reference supplied for this income group."]
    if len(profile["member_ages"]) == 1 and Decimal("15000") <= Decimal(profile["pretax_12m_usd"]) < Decimal("30000"):
        peer_rows = [f"{key} | {money(Decimal(value) / 4)}"
                     for key, value in peer["annual_nominal_usd"].items()]
        peer_rows.append(f"utilities (part of housing) | {money(Decimal(peer['utilities_annual_usd']) / 4)}")
    template = (ROOT / "prompt.en.txt").read_text(encoding="utf-8")
    prompt = template.format(
        profile_id=profile["profile_id"], year=year, quarter=quarter, cutoff=cutoff,
        age=profile["age"] + year - 2021, region=profile["region"],
        members=", ".join(str(age + year - 2021) for age in profile["member_ages"]),
        tenure=profile["tenure"], employment=profile["employment"],
        observed_at=profile["observed_at"], gross_pay=profile["gross_pay_usd"],
        pay_frequency=profile["pay_frequency"], pretax=profile["pretax_12m_usd"],
        net=profile["estimated_after_tax_12m_usd"], paycheck=state["paycheck"],
        resources=state["resources"], rent=state["rent"], wage_release=state["wage_release"],
        net_ratio=f"{state['net_ratio'] * 100:.2f}",
        discretionary=state["resources"] - state["rent"],
        rent_release=state["rent_release"], history="\n".join(history),
        prices="\n".join(price_lines), prior="\n".join(prior), context=context,
        changes="; ".join(changes), peer="\n".join(peer_rows),
        decision=decision, decision_label="spend_percent" if initial_expenses is not None else "change_percent",
        schema="\n".join(f"{name} | <weight> | <short reason>" for name in CATEGORIES),
    )
    return prompt, {**state, "nonrent_reference": reference, "initial_expenses": initial_expenses,
                    "initial_items": initial_items}


def parse_response(reply, initializing):
    lines = reply.strip().splitlines()
    if len(lines) != 11:
        raise ValueError(f"Expected 11 response lines, received {len(lines)}")
    label = "spend_percent" if initializing else "change_percent"
    number = r"100|[0-9]{1,2}" if initializing else r"[+-]?(?:100|[0-9]{1,2})"
    rate = re.fullmatch(rf"{label}\s*\|\s*({number})", lines[0].strip())
    if rate is None:
        raise ValueError(f"Use {label} with the whole-number range in the prompt")
    weights, reasons = {}, {}
    for category, line in zip(CATEGORIES, lines[1:9], strict=True):
        parts = [part.strip() for part in line.split("|")]
        if len(parts) != 3 or parts[0] != category or not parts[2]:
            raise ValueError(f"Invalid text row for {category}: {line!r}")
        if not re.fullmatch(r"100|[0-9]{1,2}", parts[1]):
            raise ValueError(f"Weight for {category} must be a whole number from 0 to 100")
        weights[category], reasons[category] = int(parts[1]), parts[2]
    shares = {}
    for category, line in zip(SUBCATEGORIES, lines[9:], strict=True):
        match = re.fullmatch(rf"{category}\s*\|\s*(100|[0-9]{{1,2}})", line.strip())
        if match is None:
            raise ValueError(f"Use {category} followed by its parent share from 0 to 100")
        shares[category] = int(match[1])
    return int(rate[1]), weights, reasons, shares


def settle_amounts(decision_pct, weights, state):
    available = state["resources"] - state["rent"]
    if available < 0:
        raise ValueError("Quarterly resources cannot cover fixed rent")
    reference = state["nonrent_reference"]
    initial = state["initial_expenses"]
    reserved = reference if initial is not None else Decimal(0)
    proposed = money(reserved + (available - reserved) * decision_pct / 100
                     if initial is not None else reference * (100 + decision_pct) / 100)
    target = min(available, proposed)
    to_allocate = target - reserved
    weight_total = sum(weights.values())
    if to_allocate and not weight_total:
        raise ValueError("Positive spending needs at least one positive category weight")
    exact = {name: to_allocate * weight / weight_total if weight_total else Decimal(0)
             for name, weight in weights.items()}
    amounts = {name: value.quantize(CENT, rounding=ROUND_DOWN) for name, value in exact.items()}
    remainder = int((to_allocate - sum(amounts.values())) / CENT)
    for name in sorted(CATEGORIES, key=lambda key: exact[key] - amounts[key], reverse=True)[:remainder]:
        amounts[name] += CENT
    if initial is not None:
        amounts = {name: amount + initial[name] for name, amount in amounts.items()}
    amounts["housing"] += state["rent"]
    if sum(amounts.values()) != target + state["rent"] or sum(amounts.values()) > state["resources"]:
        raise ArithmeticError("Spending must balance and stay within resources")
    return amounts, proposed


def item_amounts(amounts, shares, state):
    initial = state["initial_expenses"]
    if initial is None:
        return {name + "_usd": money(amounts[parent] * shares[name] / 100)
                for name, parent in SUBCATEGORIES.items()}
    return {name + "_usd": state["initial_items"][name]
            + money((amounts[parent] - initial[parent]) * shares[name] / 100)
            for name, parent in SUBCATEGORIES.items()}


def predict_quarter(out, period, prompt, state, port, options, cold):
    messages = [{"role": "user", "content": prompt}]
    for attempt in range(1, MAX_ATTEMPTS + 1):
        stem = period if attempt == 1 else f"{period}.attempt-{attempt}"
        body = json.dumps({"model": MODEL, "messages": messages, "stream": True,
                           "think": False, "keep_alive": "20m", "options": options})
        (out / f"{stem}.request.json").write_text(body, encoding="utf-8")
        status, raw = request(port, "/api/chat", body, timeout=240 if cold and attempt == 1 else 90,
                              stream_path=out / f"{stem}.response.jsonl")
        if status != 200:
            raise RuntimeError(f"{stem}: HTTP {status}")
        chunks = [json.loads(line) for line in raw.splitlines() if line]
        if (not chunks or any(chunk.get("error") for chunk in chunks)
                or chunks[-1].get("model") != MODEL or chunks[-1].get("done_reason") != "stop"):
            raise ValueError(f"{stem}: incomplete or unexpected model reply")
        reply = "".join(chunk.get("message", {}).get("content", "") for chunk in chunks)
        (out / f"{stem}.reply.txt").write_text(reply, encoding="utf-8")
        try:
            decision_pct, weights, reasons, shares = parse_response(reply, state["initial_expenses"] is not None)
            amounts, proposed = settle_amounts(decision_pct, weights, state)
        except ValueError as error:
            (out / f"{stem}.rejected.txt").write_text(str(error) + "\n", encoding="utf-8")
            print(f"{stem} rejected: {error}", flush=True)
            if attempt == MAX_ATTEMPTS:
                raise ValueError(f"{period}: all {MAX_ATTEMPTS} attempts rejected") from error
            correction = (
                f"Your proposed spending was rejected. {error} "
                "Reply with all 11 lines in the original format, including the two subcategory shares."
            )
            messages = [messages[0], {"role": "assistant", "content": reply},
                        {"role": "user", "content": correction}]
        else:
            return amounts, reasons, decision_pct, weights, shares, proposed, attempt


def request(port, route, payload=None, timeout=10, stream_path=None):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        connection.request("GET" if payload is None else "POST", route, payload,
                           {"Content-Type": "application/json"})
        response = connection.getresponse()
        if stream_path is not None:
            with stream_path.open("xb", buffering=0) as stream:
                for line in response:
                    stream.write(line)
            return response.status, stream_path.read_bytes()
        return response.status, response.read()
    finally:
        connection.close()


def checked_json(port, route, payload=None):
    status, body = request(port, route, payload)
    if status != 200:
        raise RuntimeError(f"{route}: HTTP {status}")
    return json.loads(body)


def launch(out, executable, cpu):
    with socket.socket() as reserved:
        reserved.bind(("127.0.0.1", 0))
        port = reserved.getsockname()[1]
    env = {**os.environ, "OLLAMA_HOST": f"127.0.0.1:{port}", "OLLAMA_NO_CLOUD": "1",
           "OLLAMA_NUM_PARALLEL": "1", "OLLAMA_CONTEXT_LENGTH": "4096",
           "OLLAMA_MAX_LOADED_MODELS": "1", "OLLAMA_NOPRUNE": "1"}
    if cpu:
        env.update(OLLAMA_LLM_LIBRARY="cpu_avx2", CUDA_VISIBLE_DEVICES="-1",
                   ROCR_VISIBLE_DEVICES="-1", HIP_VISIBLE_DEVICES="-1",
                   GGML_VK_VISIBLE_DEVICES="-1", OLLAMA_VULKAN="0")
    with (out / "ollama-server.log").open("xb", buffering=0) as log:
        process = subprocess.Popen([str(executable), "serve"], env=env, stdin=subprocess.DEVNULL,
                                   stdout=log, stderr=subprocess.STDOUT,
                                   creationflags=subprocess.CREATE_NO_WINDOW)
    return process, port


def verify_runtime(process, port):
    started = time.monotonic()
    while time.monotonic() - started < 40:
        if process.poll() is not None:
            raise RuntimeError(f"Ollama exited with {process.returncode}")
        try:
            status, body = request(port, "/api/version", timeout=2)
            if status == 200:
                version = json.loads(body)["version"]
                break
        except OSError:
            time.sleep(0.5)
    else:
        raise RuntimeError("Task-local Ollama did not start within 40 seconds")
    info = checked_json(port, "/api/show", json.dumps({"model": MODEL}))
    entry = next(row for row in checked_json(port, "/api/tags")["models"] if row["name"] == MODEL)
    return {"model": MODEL, "server_version": version, "digest": entry["digest"],
            "details": info["details"], "template_sha256": hashlib.sha256(
                info["template"].encode()).hexdigest(), "pid": process.pid}


def run(args):
    profile_path = args.profile.resolve()
    market_path = ROOT / "data" / "market_history.json"
    profile, market = read_json(profile_path), read_json(market_path)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    previous = None
    previous_items = None
    process = None
    source = "fixture" if args.fixture else MODEL
    options = {"temperature": 0, "seed": 42, "num_ctx": 3072, "num_predict": 320}
    if args.cpu:
        options["num_gpu"] = 0
    write_json(out / "inputs.json", {
        "source": source, "options": options, "profile": str(profile_path),
        "profile_sha256": sha(profile_path), "market_sha256": sha(market_path),
        "runner_sha256": sha(Path(__file__)), "prompt_sha256": sha(ROOT / "prompt.en.txt"),
        "peer_sha256": sha(PEER_REFERENCE),
        "requested_quarters": args.quarters,
    })
    try:
        if not args.fixture:
            process, port = launch(out, args.ollama_exe, args.cpu)
            write_json(out / "runtime.json", verify_runtime(process, port))
        fields = ("profile_id", "quarter", "quarter_start", "quarter_end", *CATEGORIES,
                  "total_usd", "unspent_usd", "resource_scenario_usd", "fixed_rent_usd",
                  "wage_release", "rent_release", "initial_spend_percent", "nonrent_change_percent",
                  "nonrent_reference_usd", "proposed_nonrent_usd", "budget_limited",
                  "gasoline_usd", "prescription_drugs_usd",
                  "attempts", "response_seconds")
        with (out / "quarterly.csv").open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for index, (year, quarter) in enumerate(QUARTERS[:args.quarters]):
                period = f"{year}-Q{quarter}"
                prompt, state = make_prompt(profile, market, year, quarter, previous, previous_items)
                (out / f"{period}.prompt.txt").write_text(prompt, encoding="utf-8")
                start = time.perf_counter()
                if args.fixture:
                    reply = "\n".join(["spend_percent | 65" if not index else "change_percent | 2",
                                       *(f"{name} | 10 | Fixture" for name in CATEGORIES),
                                       "gasoline | 40", "prescription_drugs | 20"])
                    (out / f"{period}.reply.txt").write_text(reply, encoding="utf-8")
                    decision_pct, weights, reasons, shares = parse_response(reply, index == 0)
                    amounts, proposed = settle_amounts(decision_pct, weights, state)
                    attempts = 1
                else:
                    amounts, reasons, decision_pct, weights, shares, proposed, attempts = predict_quarter(
                        out, period, prompt, state, port, options, cold=index == 0)
                total = sum(amounts.values())
                subcategory_amounts = item_amounts(amounts, shares, state)
                cutoff = f"{year}-{3 * quarter - 2:02}-01"
                end = f"{year}-{('03-31', '06-30', '09-30', '12-31')[quarter - 1]}"
                writer.writerow({"profile_id": profile["profile_id"], "quarter": period,
                                 "quarter_start": cutoff, "quarter_end": end, **amounts,
                                 "total_usd": total, "unspent_usd": state["resources"] - total,
                                 "resource_scenario_usd": state["resources"], "fixed_rent_usd": state["rent"],
                                 "wage_release": state["wage_release"], "rent_release": state["rent_release"],
                                 "initial_spend_percent": decision_pct if not index else "",
                                 "nonrent_change_percent": decision_pct if index else "",
                                 "nonrent_reference_usd": state["nonrent_reference"],
                                 "proposed_nonrent_usd": proposed,
                                 "budget_limited": int(proposed > state["resources"] - state["rent"]),
                                 **subcategory_amounts,
                                 "attempts": attempts,
                                 "response_seconds": round(time.perf_counter() - start, 3)})
                stream.flush()
                os.fsync(stream.fileno())
                write_json(out / f"{period}.reasons.json", {
                    "reasons": reasons, "nonrent_decision_pct": decision_pct,
                    "relative_weights": weights,
                    "subcategory_parent_shares": shares,
                    "accepted_attempt": attempts,
                })
                previous = amounts
                previous_items = subcategory_amounts
                print(f"{period} {source} USD {total} (resources {state['resources']})", flush=True)
    finally:
        if process is not None:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=4)
            write_json(out / "cleanup.json", {"owned_process_pid": process.pid, "exit_code": process.returncode})
    write_json(out / "complete.json", {"source": source, "quarters": args.quarters,
                                     "quarterly_sha256": sha(out / "quarterly.csv")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--profile", type=Path, default=ROOT / "data" / "pilot_household_expanded.json")
    parser.add_argument("--quarters", type=int, choices=range(1, 21), default=20)
    parser.add_argument("--fixture", action="store_true")
    parser.add_argument("--cpu", action="store_true", help="Force the isolated Ollama process to use CPU")
    parser.add_argument("--ollama-exe", type=Path, default=Path.home() /
                        "AppData/Local/Programs/Ollama/ollama.exe")
    run(parser.parse_args())
