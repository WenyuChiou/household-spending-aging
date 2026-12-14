"""Run independently prompted Gemma agents with paired household baselines."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

from prepare import HERE, KEYS, PILOT, REGIONS, read, write

PROJECT = next(p for p in HERE.parents if (p / "experiments/ce-quarterly-spending/run_quarters.py").is_file())
sys.path.insert(0, str(PROJECT / "experiments/ce-quarterly-spending"))
import run_quarters as ollama

MODEL = "gemma4:12b"
PARALLEL = 4
OPTIONS = {"temperature": 0, "seed": 42, "num_ctx": 2048, "num_predict": 96}
FORMAT = {"type": "array", "minItems": 8, "maxItems": 8,
          "items": {"type": "integer", "minimum": -100, "maximum": 150}}
RUNTIME = PILOT / "regional-gemma/runtime.json"


def compact(data):
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def launch(out):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    env = {**os.environ, "OLLAMA_HOST": f"127.0.0.1:{port}", "OLLAMA_NO_CLOUD": "1",
           "OLLAMA_NUM_PARALLEL": str(PARALLEL), "OLLAMA_CONTEXT_LENGTH": str(OPTIONS["num_ctx"]),
           "OLLAMA_MAX_LOADED_MODELS": "1", "OLLAMA_NOPRUNE": "1", "OLLAMA_VULKAN": "0",
           "CUDA_VISIBLE_DEVICES": "0"}
    exe = Path.home() / "AppData/Local/Programs/Ollama/ollama.exe"
    with (out / "ollama-server.log").open("xb", buffering=0) as log:
        proc = subprocess.Popen([str(exe), "serve"], env=env, stdin=subprocess.DEVNULL,
                                stdout=log, stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW)
    return proc, port


def spending(profile, job):
    return [round(float(job["baseline"][key]) * factor, 2)
            for key, factor in zip(KEYS, profile["factor"], strict=True)]


def prompt(region, profile, job, signal, previous, baseline, ceiling):
    retail, housing = signal["retail"], signal["housing"]
    home_key = "west_saar_thousands" if region == "West" else "regional_saar_thousands"
    homes = [housing[k][home_key] for k in ("prior_month", "latest_month")]
    amounts = "\n".join(
        f"{i+1} {key.replace('_', ' ')} | {last:.0f} | {now:.0f} | "
        f"{job['components'][key]['cpi_change_pct']}"
        for i, (key, last, now) in enumerate(zip(KEYS, previous, baseline, strict=True))
    )
    return (
        f"Estimate one U.S. {region} household's spending for {job['quarter']}, decided on {job['cutoff']}.\n"
        f"Profile from 2020 survey: reference age {profile['age_2020']}, "
        f"{profile['people']} people, {profile['earners']} earners, "
        f"{profile['housing_tenure']}, {profile['owned_vehicles']} owned vehicles, "
        f"annual pretax income ${profile['annual_pretax_income_2020']:,} in 2020. "
        "Current income is unknown.\n"
        "Quarterly nominal USD | prior simulated spend | current seasonal CPI baseline | latest CPI change (%).\n"
        f"{amounts}\n"
        "The baseline uses published BLS same-quarter history, adjusted for current prices and this profile. "
        "It already reflects season and prices. The prior quarter can indicate a persistent household change.\n"
        f"Only market reports released before the decision: U.S. vehicle dealer nominal sales three-month change "
        f"{retail['auto']['three_month_pct']}% and year-over-year {retail['auto']['three_month_annual_pct']}%; "
        f"regional new-home sales {homes[0]} to {homes[1]} thousand annualized; "
        f"U.S. hobby/sport/music/book store nominal sales three-month change "
        f"{retail['recreation']['three_month_pct']}% and year-over-year "
        f"{retail['recreation']['three_month_annual_pct']}%. "
        "Dealer and store revenues mix prices and quantities. Home sales do not measure household housing expense.\n"
        "Give a signed whole-number percent adjustment to each of the eight current baseline entries. "
        "Use the profile and relevant market evidence. Keep recurring obligations stable when warranted. "
        "Use zero when the evidence does not warrant changing that entry. "
        f"Each resulting entry must be nonnegative and the total must be at most ${ceiling:,.2f}. "
        "Return only a JSON array of exactly eight integers, in the table order."
    )


def infer(port, request, evidence, ident):
    raw_request = compact(request)
    for attempt in (1, 2):
        status, raw = ollama.request(port, "/api/chat", raw_request.encode("utf-8"), timeout=150)
        evidence.write(compact({"id": ident, "attempt": attempt, "request": request,
                                "status": status, "raw": raw.decode("utf-8", errors="replace")}) + "\n")
        evidence.flush()
        if status != 200:
            raise RuntimeError(f"{ident} HTTP {status}")
        response = json.loads(raw)
        if response.get("model") != MODEL or not response.get("done") or response.get("done_reason") != "stop":
            raise ValueError(f"Incomplete model result for {ident}")
        try:
            values = json.loads(response["message"]["content"])
            if not isinstance(values, list) or len(values) != 8 or any(
                    type(x) is not int or not -100 <= x <= 150 for x in values):
                raise ValueError("Expected eight signed integer percentages")
            return values, attempt, response
        except (ValueError, TypeError):
            if attempt == 2:
                raise
            request = {**request, "messages": [
                {"role": "user", "content": request["messages"][0]["content"] +
                 "\nReturn a valid array with eight integers only. Each value must be between -100 and 150."}
            ]}
            raw_request = compact(request)


def project(baseline, delta, ceiling):
    proposed = [round(x * (100 + d) / 100, 2) for x, d in zip(baseline, delta, strict=True)]
    if sum(proposed) <= ceiling + 1e-7:
        return proposed, False
    share = ceiling / sum(proposed)
    # Flooring cents keeps the projected total at or below the same paired ceiling.
    return [int(x * share * 100) / 100 for x in proposed], True


def trajectory(region, profile, plan, out, port, limit):
    previous = profile["start_2022_q2"]
    rows = []
    with (out / f"{profile['id']}.jsonl").open("x", encoding="utf-8", newline="\n") as log:
        for job, signal in list(zip(plan["quarters"], plan["signals"], strict=True))[:limit]:
            baseline = spending(profile, job)
            cap_ratio = float(job["ceiling"]) / sum(float(job["baseline"][k]) for k in KEYS)
            ceiling = round(sum(baseline) * cap_ratio, 2)
            assert ceiling >= sum(baseline)
            payload = {"model": MODEL, "messages": [{"role": "user", "content":
                       prompt(region, profile, job, signal, previous, baseline, ceiling)}],
                       "stream": False, "think": False, "keep_alive": "20m", "format": FORMAT, "options": OPTIONS}
            delta, attempts, result = infer(port, payload, log, job["quarter"])
            amounts, bound = project(baseline, delta, ceiling)
            assert len(amounts) == 8 and min(amounts) >= 0 and sum(amounts) <= ceiling + 1e-7
            rows.append({"region": region, "household": profile["id"], "quarter": job["quarter"],
                         "ceiling": ceiling, "baseline": baseline, "gemma": amounts,
                         "adjustments_pct": delta, "projected": bound, "attempts": attempts,
                         "prompt_tokens": result["prompt_eval_count"], "output_tokens": result["eval_count"]})
            previous = amounts
    write(out / f"{profile['id']}.accepted.json", rows)
    print(f"{profile['id']} accepted {len(rows)} quarters; "
          f"nonzero adjustments {sum(sum(bool(x) for x in row['adjustments_pct']) for row in rows)}", flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("intake", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    profiles = read(args.intake / "profiles.json")
    plans = read(args.intake / "plans.json")
    out = args.out
    out.mkdir()
    pins = {}
    for name in ("profiles.json", "plans.json", "source-releases.json"):
        pins[name] = hashlib.sha256((args.intake / name).read_bytes()).hexdigest()
    write(out / "design.json", {"intake_sha256": pins, "parallel": PARALLEL, "options": OPTIONS,
                               "smoke": args.smoke, "model": MODEL, "format": FORMAT,
                               "program_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
    server, port = launch(out)
    start = time.monotonic()
    try:
        current, old = ollama.verify_runtime(server, port), read(RUNTIME)
        assert all(current[k] == old[k] for k in ("model", "digest", "details", "template_sha256", "server_version"))
        write(out / "runtime.json", current)
        with ThreadPoolExecutor(max_workers=PARALLEL) as pool:
            batch = []
            for index in range(1 if args.smoke else 50):
                for region in REGIONS:
                    batch.append(pool.submit(trajectory, region, profiles[region][index], plans[region],
                                             out, port, 1 if args.smoke else 12))
            results = [row for future in batch for row in future.result()]
    finally:
        if server.poll() is None:
            server.terminate()
        server.wait(timeout=12)
        write(out / "cleanup.json", {"pid": server.pid, "exit_code": server.returncode})
    assert len(results) == (4 if args.smoke else 2400)
    write(out / "predictions.json", results)
    write(out / "complete.json", {"records": len(results), "seconds": round(time.monotonic() - start, 3),
                                 "predictions_sha256": hashlib.sha256((out / "predictions.json").read_bytes()).hexdigest()})
    print(f"Accepted {len(results)} real Gemma outputs", flush=True)


if __name__ == "__main__":
    main()
