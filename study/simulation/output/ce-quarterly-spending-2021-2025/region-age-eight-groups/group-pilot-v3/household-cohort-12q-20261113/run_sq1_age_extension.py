"""Extend SQ1 to twelve additional CE region and age cohorts."""
import argparse
import json
import platform
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from unittest.mock import patch

import numpy as np

import audit_sq1_age_extension as audit
import run_warmup as model
from prepare import SEED, ce, read, write
from sample_warmup_cohort import PER_GROUP, shared_spending

ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / "warmup-2020-gemma-reference-full-v2"
AUDIT = ROOT / "sq1-age-extension-data-audit-v1"
END = "2025 Q2"
OUT = ROOT / "sq1-age-extension-run-v1"


class Archives:
    def __truediv__(self, name):
        folder = "historic-ce-archives" if name == "ce19.zip" else "source"
        return ROOT / folder / name


def setup_extension(out):
    gate = read(AUDIT / "receipt.json")
    if not gate["ready_with_original_window"] or gate["groups"] != 12:
        raise ValueError("The BLS data check did not authorize twelve complete groups")
    if ce.hash_file(AUDIT / "data-coverage.csv") != gate["coverage_sha256"]:
        raise ValueError("Data coverage check does not match the receipt")
    original = read(ARCHIVE / "design.json")
    for filename, sha in original["inputs"].items():
        if ce.hash_file(Path(filename)) != sha:
            raise ValueError(f"Original SQ1 input changed: {filename}")
    if original["options"] != model.OPTIONS or original["parallel"] != model.PARALLEL or not original["price_reference"]:
        raise ValueError("Original SQ1 model settings do not match")
    _, _, original_plans = model.setup()

    observed, eligible, sha = audit.intake(ROOT / "historic-ce-archives" / "ce19.zip")
    rng = np.random.default_rng(SEED)
    profiles, starts, group_rows = [], {}, []
    for region in audit.REGIONS:
        for age in audit.AGES:
            group = region, age
            members = sorted(eligible[group])
            weights = np.array([observed[group][identifier][0] for identifier in members])
            selected = rng.choice(len(members), size=PER_GROUP, replace=False, p=weights / weights.sum())
            basket, total = shared_spending(observed[group])
            starts[group] = [float(value) for value in basket.values()]
            group_rows.append(dict(region=region, age_group=age, eligible=len(members),
                                   sampled=len(selected), **basket, total=total))
            for ordinal, idx in enumerate(selected, 1):
                profiles.append(dict(region=region, age_group=age,
                                     sample_id=f"{region}-{age.replace(' ', '-')}-{ordinal:02d}",
                                     **eligible[group][members[idx]]))
    ce.write_csv(out / "sampled-households.csv", profiles)
    ce.write_csv(out / "starting-baskets.csv", group_rows)
    # Use the original overlap-weighted CE estimates for the prompt reference.
    # Each future prompt only gets the last same-season mean released before its cutoff.
    with patch.object(ce, "register_group", audit.classify), patch.object(
            ce, "PINS", {year: value for year, value in ce.PINS.items() if year <= 23}), patch.object(
            ce, "END", 2023 * 4 + 3):
        observations, _, _, _, _ = ce.read_microdata(Archives())
    plans, vintages = {}, []
    for quarter, plan in original_plans.items():
        if quarter > END:
            break
        references = {}
        for region, age in starts:
            region_code = next(code for code, name in ce.REGIONS.items() if name == region)
            candidates = [i for i, group in observations if group == (region_code, age)
                          and ce.quarter(i)[-1] == quarter[-1] and ce.quarter(i) < quarter
                          and model.release(ce.quarter(i)) < plan["cutoff"]]
            if candidates:
                idx = max(candidates)
                values = observations[idx, (region_code, age)]
                weights = [record[2][0] for record in values]
                covered = sum(w * record[1] / 3 for w, record in zip(weights, values, strict=True))
                mean = np.asarray([record[3] for record in values]).T @ np.asarray(weights) / covered
                if not np.isfinite(mean).all():
                    raise ValueError(f"Nonfinite historical reference for {region}, {age}, {quarter}")
                references[region, age] = ce.quarter(idx), [round(float(v), 2) for v in mean[:-1]]
                vintages.append(dict(region=region, age_group=age, quarter=quarter, cutoff=plan["cutoff"],
                                     reference_quarter=ce.quarter(idx), published=model.release(ce.quarter(idx))))
        plans[quarter] = {**plan, "references": references}
    if len(profiles) != 300 or len(plans) != 22:
        raise ValueError("Unexpected twelve-group run shape")
    ce.write_csv(out / "prompt-reference-vintages.csv", vintages)
    write(out / "design.json", dict(
        households=len(profiles), groups=len(starts), quarters=list(plans), score_window=audit.SCORED,
        intake_archive_sha256=sha, original_design_sha256=ce.hash_file(ARCHIVE / "design.json"),
        data_audit_sha256=ce.hash_file(AUDIT / "receipt.json"), options=model.OPTIONS,
        starting_baskets_sha256=ce.hash_file(out / "starting-baskets.csv"),
        sample_sha256=ce.hash_file(out / "sampled-households.csv"), model=model.MODEL,
        source_sha256=ce.hash_file(Path(__file__)), python=platform.python_version(),
        method="Original Gemma price-reference routine with new BLS groups",
        accessed_2026=False,
    ))
    return profiles, starts, plans


def run(out):
    out.mkdir()
    profiles, starts, plans = setup_extension(out)
    started = time.monotonic()
    runtime_expected = read(ARCHIVE / "runtime.json")
    server, port = model.launch(out)
    complete = 0
    failures = {}
    try:
        runtime = model.ollama.verify_runtime(server, port)
        for key in ("model", "digest", "details", "template_sha256", "server_version"):
            if runtime[key] != runtime_expected[key]:
                raise ValueError(f"Model runtime differs from SQ1: {key}")
        write(out / "runtime.json", runtime)
        request = json.dumps({"model": model.MODEL, "keep_alive": "20m", "options": model.OPTIONS}).encode()
        status, payload = model.ollama.request(port, "/api/generate", request, timeout=260)
        preload = json.loads(payload)
        if status != 200 or preload.get("done_reason") != "load":
            raise RuntimeError("Gemma model preload failed")
        write(out / "preload.json", preload)
        print(f"Verified Gemma runtime. Starting {len(profiles)} households × {len(plans)} quarters.", flush=True)
        # Round-robin groups so any partial evidence reports an even stage of sampling.
        queue = [profiles[group * PER_GROUP + rank] for rank in range(PER_GROUP)
                 for group in range(len(audit.EXPECTED))]
        with ThreadPoolExecutor(max_workers=model.PARALLEL) as pool:
            for offset in range(0, len(queue), model.PARALLEL):
                block = queue[offset:offset + model.PARALLEL]
                batch = {pool.submit(model.simulate, profile, starts, plans, out, port, True): profile
                         for profile in block}
                for task in as_completed(batch):
                    try:
                        identifier = task.result()
                    except Exception as error:
                        identifier = batch[task]["sample_id"]
                        failures[identifier] = repr(error)
                        print(f"{identifier} failed: {error!r}", flush=True)
                    else:
                        complete += 1
                        print(f"{complete}/{len(queue)} {identifier} accepted {len(plans)} quarters", flush=True)
                if failures:
                    break
    finally:
        if server.poll() is None:
            server.terminate()
        server.wait(timeout=15)
        write(out / "cleanup.json", {"pid": server.pid, "exit_code": server.returncode})
        write(out / "completion.json", dict(accepted_households=complete,
                    expected_households=len(profiles), accepted_predictions=complete * len(plans),
                    expected_predictions=len(profiles) * len(plans), failures=failures,
                    elapsed_seconds=round(time.monotonic() - started, 2)))
    if complete != len(profiles):
        raise RuntimeError(f"Only {complete} of {len(profiles)} households completed")


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--output", type=Path, default=OUT)
    run(args.parse_args().output)
