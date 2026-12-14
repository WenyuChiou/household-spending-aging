"""Recompute SQ1 and SQ2 comparators from frozen trajectories without inference."""

from argparse import ArgumentParser
from collections import defaultdict
import csv
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
from statistics import mean, median
import sys

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
PILOT = BASE / "region-age-eight-groups" / "group-pilot-v3" / "household-cohort-12q-20261113"
FORWARD = BASE / "sq2-age-composition-v1" / "forward-2030"
HIST = PILOT / "warmup-2020-gemma-reference-full-v2"
HIST_SCORES = PILOT / "warmup-2020-gemma-reference-full-scores-v2"
COURSE = PILOT / "quarterly-spending-metrics-and-guidance-v1" / "quarterly-band-data.csv"
ENSEMBLE = FORWARD / "joint-ensemble-v1"
INPUTS = {}
METHODS = ("cpi_reference", "raw_gemma", "course_replay", "released_seasonal_mean",
           "released_seasonal_median")


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def pin(path, expect=None):
    digest = sha(path)
    if expect is not None and digest != expect:
        raise ValueError(f"Unexpected SHA-256 in {path}: {digest}")
    INPUTS[path.relative_to(BASE).as_posix() if path.is_relative_to(BASE) else str(path)] = digest
    return digest


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def require_close(left, right, label, tolerance=0.01000001):
    if not isclose(left, right, rel_tol=0, abs_tol=tolerance):
        raise ValueError(f"{label}: {left} differs from {right}")


def write_csv(path, values):
    with path.open("x", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=values[0].keys())
        writer.writeheader()
        writer.writerows(values)


def sign(value):
    return (value > 0.00001) - (value < -0.00001)


def score(rows_for_method):
    errors = [row["prediction_usd"] - row["observed_usd"] for row in rows_for_method]
    changes = [row for row in rows_for_method if row["actual_change_usd"] is not None]
    return dict(
        cells=len(errors),
        wape_pct=100 * sum(map(abs, errors)) / sum(row["observed_usd"] for row in rows_for_method),
        mae_usd=mean(map(abs, errors)),
        bias_usd=mean(errors),
        change_mae_usd=mean(abs(row["predicted_change_usd"] - row["actual_change_usd"]) for row in changes),
        direction_hits=sum(sign(row["predicted_change_usd"]) == sign(row["actual_change_usd"]) for row in changes),
        directions=len(changes),
        seasonal_references=sum(row["reference_quarter"] is not None for row in rows_for_method),
    )


def summarize_sq1(score_rows):
    results = []
    for start, label in (("2023 Q1", "course_window"), ("2021 Q1", "full_coverage")):
        for method in METHODS:
            scoped = [row for row in score_rows if row["method"] == method and row["quarter"] >= start]
            for region, age in sorted({(row["region"], row["age"]) for row in scoped}):
                data = [row for row in scoped if (row["region"], row["age"]) == (region, age)]
                results.append(dict(window=label, method=method, region=region, age=age, **score(data)))
            group_results = [row for row in results if row["window"] == label and row["method"] == method]
            aggregate = score(scoped)
            aggregate["wape_pct"] = mean(row["wape_pct"] for row in group_results)
            results.append(dict(window=label, method=method, region="ALL", age="ALL", **aggregate))
    return results


def sq1():
    import run_warmup as original
    from simulate import project

    design_path = HIST / "design.json"
    pin(design_path, "493be0e7f1b6fc6755a53101f3a1989d50f47fa1d6a43a32bb2812dacc57c5d3")
    design = read(design_path)
    for filename, recorded in design["inputs"].items():
        pin(Path(filename), recorded)
    pin(HIST / "completion.json")
    assert read(HIST / "completion.json")["predictions"] == 4800
    raw_path = HIST_SCORES / "quarterly-distributions.csv"
    pin(raw_path, "278d7ac716b16179e1aabe267786933fce36fab554b76fdd1e183af5f7b5af0a")
    pin(HIST_SCORES / "receipt.json", "a5528870175221e1cc709d5220509273eb3149940a1c7dc4769a6b8c066897db")
    pin(COURSE, "b21191f2918c33308096a7c994cec0d1592ac6db9115e8044ab26d063884821f")
    raw = {(row["region"], row["age_group"], row["quarter"]): row for row in rows(raw_path)
           if row["measure"] == "total"}
    course = {(row["region"], row["age_group"], row["quarter"]): row for row in rows(COURSE)}
    assert len(raw) == 192 and len(course) == 144
    profiles, _, plans = original.setup()
    sample_cells = defaultdict(list)
    decisions_changed = 0
    for profile in profiles:
        ident = profile["sample_id"]
        archived = HIST / f"{ident}.accepted.json"
        pin(archived)
        path = read(archived)
        assert path["profile"] == ident and tuple(path["group"]) == original.group(profile)
        assert [row["quarter"] for row in path["quarters"]] == design["quarters"]
        for row in path["quarters"]:
            verify, _ = project(row["fixed_rule"], row["adjustments_pct"], row["cap"])
            assert verify == row["gemma"]
            sample_cells[(*path["group"], row["quarter"])].append(row)
            decisions_changed += any(row["adjustments_pct"])
    assert len(sample_cells) == 192 and all(len(items) == 25 for items in sample_cells.values())
    assert decisions_changed == read(HIST_SCORES / "receipt.json")["raw_response_counts"]["quarters_with_gemma_adjustments"]
    predicted = {}
    for cell, sample in sample_cells.items():
        region, age, quarter = cell
        prices = plans[quarter]["prices"][-1][1]
        raw_row = raw[cell]
        fixed = median(sum(row["fixed_rule"]) for row in sample)
        gemma = median(sum(row["gemma"]) for row in sample)
        require_close(fixed, float(raw_row["fixed_rule_median"]), (cell, "fixed cents"))
        require_close(gemma, float(raw_row["gemma_median"]), (cell, "Gemma cents"))
        if cell not in course:
            continue
        course_row = course[cell]
        require_close(fixed, float(course_row["price_only_median"]), (cell, "reported reference"))
        require_close(float(raw_row["bls_median"]), float(course_row["bls_median"]), (cell, "target"))
        candidates = [
            t for r, a, t in course if (r, a) == (region, age) and t[-1] == quarter[-1]
            and t < quarter and original.release(t) < plans[quarter]["cutoff"]
        ]
        def reprice(amounts, ref_quarter, cpi_categories):
            if ref_quarter is None:
                return fixed
            reference = plans[ref_quarter]["prices"][-1][1]
            prices_updated = [round(amount * prices[k] / reference[k], 2)
                              for amount, k in zip(amounts, cpi_categories, strict=True)]
            return median(sum(project(prices_updated, [0] * len(amounts), row["cap"])[0]) for row in sample)

        mean_ref, mean_amounts = plans[quarter]["references"].get((region, age), (None, []))
        med_ref = max(candidates, default=None)
        med_amounts = [float(course[region, age, med_ref]["bls_median"])] if med_ref is not None else []
        predicted[cell] = {
            "cpi_reference": (fixed, None),
            "raw_gemma": (gemma, None),
            "course_replay": (float(course_row["llm_median"]), None),
            "released_seasonal_mean": (reprice(mean_amounts, mean_ref, original.CATEGORY_CPI), mean_ref),
            "released_seasonal_median": (reprice(med_amounts, med_ref, [0]), med_ref),
        }

    details = []
    for region, age in sorted({key[:2] for key in course}):
        previous = None
        for quarter in sorted(q for r, a, q in course if (region, age) == (r, a)):
            cell = region, age, quarter
            observed = float(course[cell]["bls_median"])
            for method, (value, ref) in predicted[cell].items():
                details.append(dict(
                    region=region, age=age, quarter=quarter, method=method, prediction_usd=value,
                    observed_usd=observed, observed_distinct_cus=int(course[cell]["bls_sample_n"]),
                    actual_change_usd=None if previous is None else observed - float(course[previous]["bls_median"]),
                    predicted_change_usd=None if previous is None else value - predicted[previous][method][0],
                    input_cutoff=plans[quarter]["cutoff"], reference_quarter=ref,
                    reference_available=None if ref is None else original.release(ref),
                ))
            previous = cell
    summary = summarize_sq1(details)
    folds = []
    for excluded in sorted({row["quarter"] for row in details if row["quarter"] >= "2023 Q1"}):
        reduced = [row for row in details if row["quarter"] != excluded]
        folds.extend(dict(excluded=excluded, **row) for row in summarize_sq1(reduced)
                     if row["window"] == "course_window" and row["region"] == "ALL")
    return details, summary, folds, decisions_changed


def sq2():
    import numpy as np
    import run_joint_ensemble as original
    import summarize_joint_ensemble as summary
    from report_sq2 import weights

    report = ENSEMBLE / "report"
    pinned_receipt = report / "receipt.json"
    pin(pinned_receipt, "d6e7699454fd411631c56a601714ee40034f88cabe1088c8519a28cfe272a53f")
    receipt = read(pinned_receipt)
    assert receipt["ce_2026_holdout_read"] is False
    pin(ENSEMBLE / "simulation-completion.json", receipt["completion_sha256"])
    pin(ENSEMBLE / "design.json")
    design = read(ENSEMBLE / "design.json")
    pin(Path(original.__file__), design["runner_sha256"])
    pin(Path(summary.__file__), "253d6528a5787f8eb1c4c01332d14d2b6ac9d17bd994b0e42afe5a1aefb2ffa1")
    age_receipt = FORWARD / "annual-age-paths-v2" / "receipt.json"
    pin(age_receipt, "ac3b487d982bd6990b27a92fcec67ccff0f89b92ca439d52d22d34011a5c70fd")
    age_path = age_receipt.with_name("annual-age-weights.csv")
    pin(age_path, read(age_receipt)["output_sha256"][age_path.name])
    for filename in ("quarterly-paired-path-totals.csv", "quarterly-paired-category-totals.csv"):
        pin(report / filename, receipt["output_sha256"][filename])
    groups = original.select_profiles()
    age_weights, region_weights, _ = weights()
    output = {"raw_gemma": {}, "zero_adjustment": {}}
    checks = 0
    match_amplitudes = []
    counts = defaultdict(int)
    diffs = []
    for member in receipt["members"]:
        dims = (len(design["quarter_list"]), len(original.sq1.KEYS))
        by_age = {arm: {age: np.zeros(dims) for age in region_weights} for arm in output}
        for (region, age), profiles in groups.items():
            observed = []
            controls = []
            for profile, _ in profiles:
                ident = profile["sample_id"]
                file = ENSEMBLE / member / f"{ident}.accepted.json"
                pin(file)
                archived = read(file)
                anchor_sha = pin(original.BASE / f"{ident}.accepted.json")
                assert (archived["member"], archived["id"], archived["anchor_sha256"]) == (member, ident, anchor_sha)
                assert [row["quarter"] for row in archived["quarters"]] == design["quarter_list"]
                actual = []
                matched_control = []
                for row in archived["quarters"]:
                    reference, cap = row["price_reference"], row["cap"]
                    check, scaled = original.project(reference, row["adjustment_pct"], cap)
                    assert (check, scaled) == (row["nominal_usd"], row["scaled"])
                    zero, zero_scaled = original.project(reference, [0] * len(reference), cap)
                    actual.append(check)
                    matched_control.append(zero)
                    counts["paths_with_predictions"] += 1
                    counts["original_inference_attempts"] += row["attempts"]
                    counts["nonzero_adjustments"] += any(row["adjustment_pct"])
                    counts["gemma_cap_scaled"] += scaled
                    counts["zero_adjustment_cap_scaled"] += zero_scaled
                observed.append(actual)
                controls.append(matched_control)
                counts["readback_household_paths"] += 1
            by_age["raw_gemma"][age] += region_weights[age][region] * np.mean(observed, axis=0)
            by_age["zero_adjustment"][age] += region_weights[age][region] * np.mean(controls, axis=0)

        fixed = summary.SCENARIOS[0]
        for arm, means in by_age.items():
            for scenario in summary.SCENARIOS:
                output[arm][member, scenario] = np.stack([
                    sum(weight * means[age][i] for age, weight in age_weights[scenario, int(q[:4])].items())
                    for i, q in enumerate(design["quarter_list"])
                ])
                if scenario == fixed:
                    continue
                delta = output[arm][member, scenario] - output[arm][member, fixed]
                for i, quarter in enumerate(design["quarter_list"]):
                    year = int(quarter[:4])
                    base_w, current_w = age_weights[fixed, year], age_weights[scenario, year]
                    before, after = base_w["65+"], current_w["65+"]
                    young = sum(base_w[age] * means[age][i] for age in means if age != "65+")/(1-before)
                    expected = (after-before) * (means["65+"][i] - young)
                    error = float(np.max(np.abs(expected-delta[i])))
                    if error > 0.00001:
                        raise ValueError(f"Aging decomposition differs for {arm}, {member}, {scenario}, {quarter}: {error}")
                    checks += len(expected)
                    match_amplitudes.append(error)
                    diffs.append(dict(method=arm, member=member, scenario=scenario, quarter=quarter,
                                      paired_delta_usd=float(delta[i].sum()), expected_usd=float(expected.sum())))
    assert counts["paths_with_predictions"] == 50000 and counts["readback_household_paths"] == 2500
    for computed_key, source_key in (("original_inference_attempts", "inference_calls"),
                                     ("nonzero_adjustments", "adjusted_quarters"),
                                     ("gemma_cap_scaled", "scaled_quarters")):
        assert counts[computed_key] == receipt[source_key]

    order = {quarter: index for index, quarter in enumerate(design["quarter_list"])}
    for row in rows(report / "quarterly-paired-path-totals.csv"):
        key = row["member"], row["scenario"]
        value = float(output["raw_gemma"][key][order[row["quarter"]]].sum())
        require_close(value, float(row["spending_usd"]), (key, row["quarter"]), 0.00001)
    for row in rows(report / "quarterly-paired-category-totals.csv"):
        key = row["member"], row["scenario"]
        category = original.sq1.KEYS.index(row["category"])
        value = output["raw_gemma"][key][order[row["quarter"]], category]
        require_close(value, float(row["spending_usd"]), (key, row["quarter"], row["category"]), 0.00001)
    final = []
    for member in receipt["members"]:
        for scenario in summary.SCENARIOS[1:]:
            reference = member, summary.SCENARIOS[0]
            case = member, scenario
            saved_gap, rule_gap = (float((arms[case][-4:, :] - arms[reference][-4:, :]).sum())
                                   for arms in output.values())
            final.append(dict(member=member, scenario=scenario, raw_gemma_annual_gap_usd=saved_gap,
                              zero_adjustment_annual_gap_usd=rule_gap, added_by_gemma_usd=saved_gap-rule_gap))
    return diffs, final, dict(counts=counts, identity_checks=checks, max_identity_abs_delta=max(match_amplitudes))


def main():
    args = ArgumentParser(description=__doc__)
    args.add_argument("--out", type=Path, required=True)
    out = args.parse_args().out.resolve()
    if out.exists():
        raise FileExistsError(out)
    sys.path[:0] = [str(FORWARD), str(PILOT)]
    pin(HERE / "PROTOCOL.md")
    pin(Path(__file__).resolve())
    s1_rows, s1_summary, s1_leaveouts, adjustments = sq1()
    s2_rows, s2_summary, evidence = sq2()
    out.mkdir()
    for filename, values in (("sq1-cells.csv", s1_rows), ("sq1-summary.csv", s1_summary),
                             ("sq1-quarter-sensitivity.csv", s1_leaveouts),
                             ("sq2-composition-identity.csv", s2_rows), ("sq2-2030-ablation.csv", s2_summary)):
        write_csv(out / filename, values)
    receipt = dict(
        python=sys.version.split()[0], new_model_calls=0, ce_2026_holdout_read=False,
        raw_sq1_household_quarters=4800, raw_sq1_nonzero_adjustments=adjustments, sq2=evidence,
        recorded_input_sha256=INPUTS,
        output_sha256={file.name: sha(file) for file in sorted(out.iterdir())},
    )
    (out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in receipt.items() if key != "recorded_input_sha256"}))
    print(json.dumps([row for row in s1_summary if row["window"] == "course_window" and row["region"] == "ALL"]))
    print(json.dumps([row for row in s2_summary if row["member"] == "cbo"]))


if __name__ == "__main__":
    main()
