"""Test two rule changes with fixed, archived Gemma responses."""
import argparse
from collections import defaultdict
import json
from math import exp, isfinite, log, sqrt
from pathlib import Path
from statistics import mean, median

from report_quarterly_variation import csv_rows, sha
from run_warmup import MARKET, group, read, release, setup
from score_warmup import csv_output
from simulate import project


METHODS = ("original", "dampen_season", "refresh_level", "both", "confirmed_damping")
START, END = "2023 Q1", "2025 Q2"


def quarter_prices(q, prices):
    month = int(q[-1]) * 3
    return [prices[f"{q[:4]}-{i:02d}"] for i in range(month - 2, month + 1)]


def released_quarter_change(q, prior, actual, prices, cutoff):
    for year in sorted({int(h[:4]) for h in actual if h < q}, reverse=True):
        after = f"{year} Q{q[-1]}"
        before = f"{year - (q[-1] == '1')} Q{prior[-1]}"
        if after >= q or after not in actual or before not in actual:
            continue
        samples = [quarter_prices(h, prices) for h in (before, after)]
        available = max(release(before), release(after), *(r["date"] for rs in samples for r in rs))
        if available >= cutoff:
            continue
        old, new = (float(actual[h]["bls_median"]) / mean(float(r["value"]) for r in rs)
                    for h, rs in zip((before, after), samples, strict=True))
        return (new / old - 1, before, after)
    return None


def gated_references(actual, prices, plans, references):
    """Use weaker single-year seasonality only when a released change supports it."""
    output = {}
    for g, a in actual.items():
        previous_real = None
        prior = None
        for q, plan in plans.items():
            ref = references[g, q]
            original, weakened = ref["seasonal"], ref["seasonal"]
            if len(ref["years"]) == 1:
                weakened = [round(cpi * sqrt(factor), 2)
                            for cpi, factor in zip(ref["cpi"], ref["factors"], strict=True)]
            latest_price = plan["prices"][-1][1][0]
            change = released_quarter_change(q, prior, a, prices, plan["cutoff"]) if prior and len(ref["years"]) == 1 else None
            soften = False
            if change and weakened != original:
                implied = [sum(x) / latest_price / previous_real - 1 for x in (original, weakened)]
                soften = abs(implied[1] - change[0]) < abs(implied[0] - change[0])
            adopted = weakened if soften else original
            previous_real = sum(adopted) / latest_price
            prior = q
            output[g, q] = (weakened, adopted, soften, " → ".join(change[1:]) if change else "")
    return output


def level_factors(actual, prices, plans, references):
    """Move 25% of the way toward the latest two released real Q4 ratios each quarter."""
    position = 0.0
    output = {}
    for q, plan in plans.items():
        decision = plan["cutoff"]
        eligible = []
        for h, row in actual.items():
            if h >= q or not h.endswith("Q4") or row["coverage"] != "ordinary":
                continue
            end = max(release(h), *(prices[f"{h[:4]}-{m}"]["date"] for m in (10, 11, 12)))
            if end >= decision:
                continue
            past_price = mean(float(prices[f"{h[:4]}-{m}"]["value"]) for m in (10, 11, 12))
            cpi_projection = sum(references[h]["cpi"])
            reference_price = plans[h]["prices"][-1][1][0]
            ratio = float(row["bls_median"]) / (cpi_projection * past_price / reference_price)
            if not isfinite(ratio) or ratio <= 0:
                raise ValueError(f"Invalid historical level ratio for {h}")
            eligible.append((h, ratio))
        recent = sorted(eligible)[-2:]
        if recent:
            target = median(log(ratio) for _, ratio in recent)
            position += (target - position) / 4
        output[q] = (exp(position), " / ".join(h for h, _ in recent))
    return output


def replay(source, plans, profiles, actual):
    values = defaultdict(list)
    caps = defaultdict(int)
    references = {}
    expected = {r["sample_id"]: group(r) for r in profiles}
    paths = sorted(source.glob("*.accepted.json"))
    if len(paths) != 200 or {p.name.removesuffix(".accepted.json") for p in paths} != set(expected):
        raise ValueError("Expected the original 200 household records")
    originals = {}
    for p in paths:
        record = read(p)
        identity = p.name.removesuffix(".accepted.json")
        cohort = expected[identity]
        if record["profile"] != identity or tuple(record["group"]) != cohort:
            raise ValueError(f"Household mismatch in {p.name}")
        if [r["quarter"] for r in record["quarters"]] != list(plans):
            raise ValueError(f"Quarter mismatch in {p.name}")
        for r in record["quarters"]:
            key = (cohort, r["quarter"])
            if references.setdefault(key, r["reference"]) != r["reference"]:
                raise ValueError(f"Baseline differs within {key}")
        originals[identity] = record["quarters"]
    prices = {r["period"]: r for r in read(MARKET)["all_items"]["observations"] if r["date"]}
    factors = {g: level_factors(a, prices, plans, {q: references[g, q] for q in plans})
               for g, a in actual.items()}
    gated = gated_references(actual, prices, plans, references)
    for identity, records in originals.items():
        cohort = expected[identity]
        for row in records:
            q, reference = row["quarter"], row["reference"]
            key = (cohort, q)
            level = factors[cohort][q][0]
            original = reference["seasonal"]
            damped, confirmed, _, _ = gated[key]
            for method, base in (
                ("original", original), ("dampen_season", damped),
                ("refresh_level", [round(x * level, 2) for x in original]),
                ("both", [round(x * level, 2) for x in damped]),
                ("confirmed_damping", confirmed),
            ):
                spend, capped = project(base, row["adjustments"], row["cap"])
                if method == "original" and (spend != row["gemma"] or capped != row["scaled_to_cap"]):
                    raise ValueError(f"Archived projection failed for {identity}, {q}")
                if q <= "2020 Q4" and spend != row["gemma"]:
                    raise ValueError(f"Warm-up changed for {identity}, {q}")
                values[key, method].append(sum(spend))
                caps[key, method] += capped
    return values, caps, factors, references, gated


def scores(cases):
    return {
        "group_quarters": len(cases),
        "level_mae_usd": round(mean(abs(r["level_error"]) for r in cases), 2),
        "bias_usd": round(mean(r["level_error"] for r in cases), 2),
        "change_mae_usd": round(mean(abs(r["change_error"]) for r in cases), 2),
        "direction_hits": sum(r["direction_match"] for r in cases),
        "decline_hits": sum(r["direction_match"] for r in cases if r["actual_change"] < 0),
        "actual_declines": sum(r["actual_change"] < 0 for r in cases),
        "capped_household_quarters": sum(r["capped_households"] for r in cases),
    }


def compare(source, selected, out):
    profiles, _, plans = setup()
    survey_path = source / "quarterly-distributions.csv"
    actual = defaultdict(dict)
    for r in csv_rows(survey_path):
        if r["measure"] == "total" and r["coverage"] == "ordinary":
            actual[group(r)][r["quarter"]] = r
    cases = {(group(r), r["quarter"]): r["selection"] for r in csv_rows(selected)}
    if len(cases) != 11 or sum("good" in t for t in cases.values()) != 3:
        raise ValueError("Expected eight diagnosed cases and the three retained controls")
    values, caps, factors, refs, gated = replay(source, plans, profiles, actual)
    sig = lambda x: (x > 0) - (x < 0)
    output = []
    for cohort, quarters in sorted(actual.items()):
        for i, q in enumerate(plans):
            if not START <= q <= END:
                continue
            prior = tuple(plans)[i - 1]
            now, old = quarters[q], quarters[prior]
            observed = float(now["bls_median"])
            observed_change = round(observed - float(old["bls_median"]), 2)
            selection = cases.get((cohort, q), "")
            for method in METHODS:
                window = values[(cohort, q), method]
                if len(window) != 25:
                    raise ValueError(f"Expected 25 households at {cohort}, {q}")
                estimate = round(median(window), 2)
                if method == "original" and estimate != float(now["seasonal_gemma_median"]):
                    raise ValueError(f"Archived group median mismatch for {cohort}, {q}")
                previous = round(median(values[(cohort, prior), method]), 2)
                change = round(estimate - previous, 2)
                output.append({
                    "region": cohort[0], "age_group": cohort[1], "quarter": q, "method": method,
                    "scope": "control" if "good" in selection else "diagnosed" if selection else "other",
                    "bls_n": int(now["bls_n"]), "actual": observed, "estimate": estimate,
                    "level_error": round(estimate - observed, 2), "actual_change": observed_change,
                    "estimate_change": change, "change_error": round(change - observed_change, 2),
                    "direction_match": sig(change) == sig(observed_change),
                    "capped_households": caps[(cohort, q), method],
                    "seasonal_years": " / ".join(map(str, refs[cohort, q]["years"])),
                    "released_transition_support": gated[cohort, q][3],
                    "confirmed_damping_used": method == "confirmed_damping" and gated[cohort, q][2],
                    "level_source_quarters": factors[cohort][q][1],
                    "available_level_factor": round(factors[cohort][q][0], 6),
                })
    metrics = []
    for name in ("all", "diagnosed", "control", "other"):
        represented = [r for r in output if name == "all" or r["scope"] == name]
        counts = {"all": 80, "diagnosed": 8, "control": 3, "other": 69}
        for method in METHODS:
            method_rows = [r for r in represented if r["method"] == method]
            if len(method_rows) != counts[name]:
                raise ValueError(f"Incorrect case count for {name}, {method}")
            metrics.append({"scope": name, "method": method, **scores(method_rows)})
    out.mkdir()
    csv_output(out / "case-comparison.csv", output)
    csv_output(out / "evaluation.csv", metrics)
    csv_output(out / "selected-case-comparison.csv", [r for r in output if r["scope"] != "other"])
    receipt = {
        "method": "Retrospective offline replay with the archived household adjustments, not a new inference",
        "rule": {"season": "square root of factor when the sole released year supplies seasonality",
                 "confirmation": "weaken only if closer to the latest released CPI-deflated quarter transition",
                 "level": "quarterly partial adjustment in log space toward real Q4 level ratios"},
        "households": len(profiles), "household_quarters": len(profiles) * len(plans),
        "paired_comparisons": len(output), "warmup_unchanged": True, "new_model_calls": 0,
        "input_sha256": {str(p): sha(p) for p in [survey_path, selected, MARKET, *sorted(source.glob("*.accepted.json"))]},
        "output_sha256": {p.name: sha(p) for p in out.glob("*.csv")},
    }
    with (out / "receipt.json").open("x", encoding="utf-8") as file:
        json.dump(receipt, file, indent=2)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("selected", type=Path)
    parser.add_argument("out", type=Path)
    compare(**vars(parser.parse_args()))
