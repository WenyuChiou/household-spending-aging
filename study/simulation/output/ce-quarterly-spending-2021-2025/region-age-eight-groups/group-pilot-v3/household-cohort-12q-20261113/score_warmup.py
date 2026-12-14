"""Compare complete quarterly Gemma paths with weighted BLS CE distributions."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np

from prepare import amounts, ce, weighted_stats
from run_warmup import ADJUST_FORMAT, CATEGORY_CPI, KEYS, MODEL, OPTIONS, group, prompt, setup
from simulate import project

MEASURES = (*KEYS, "total")
METHODS = ("gemma", "fixed_rule")
COLORS = {"bls": "#20334e", "gemma": "#bc4b08", "fixed_rule": "#527963"}
LABELS = {"bls": "BLS CE median", "gemma": "Gemma 4 12B median", "fixed_rule": "CPI-only reference"}
AGES = {"45-54": "45–54", "65+": "65+"}


def csv_output(path, rows):
    with path.open("x", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def survey(source, quarters):
    records = defaultdict(dict)
    sources = {}
    for release in range(21, 26):
        path = source / f"ce{release}.zip"
        digest = ce.hash_file(path)
        if digest != ce.PINS[release]:
            raise ValueError(f"BLS archive digest mismatch for {path.name}")
        sources[path.name] = digest
        with ZipFile(path) as archive:
            members = sorted(name for name in archive.namelist() if "/fmli" in name and name.endswith(".csv"))
            for name in members:
                stem = name.split("/")[-1][4:-4]
                if stem == "241x":
                    continue
                selected, dates = {}, {}
                for row in ce.records(archive, name):
                    cohort = ce.register_group(row)
                    month, year = int(row["QINTRVMO"]), int(row["QINTRVYR"])
                    if cohort is None or month not in (1, 4, 7, 10):
                        continue
                    interview = year * 12 + month - 1
                    quarter = ce.quarter(interview // 3 - 1)
                    if quarter not in quarters or (stem == "251x" and quarter < "2025 Q1"):
                        continue
                    ident = row["NEWID"]
                    if ident in selected:
                        raise ValueError(f"Duplicate interview in {name}")
                    selected[ident] = (row, quarter, (ce.REGIONS[cohort[0]], cohort[1]))
                    dates[ident] = interview
                if not selected:
                    continue
                grocery, present = {}, set()
                if "GROCERPQ" not in next(iter(selected.values()))[0]:
                    grocery, present, _ = ce.grocery_records(
                        archive, name.replace("/fmli", "/mtbi"), selected, dates)
                for ident, (row, quarter, cohort) in selected.items():
                    key = ident, dates[ident] // 3 - 1
                    values = amounts(row, "PQ", grocery.get(key, (0, 0)), key in present)
                    weight = ce.number(row, "FINLWT21")
                    if values is None or weight is None or weight <= 0:
                        continue
                    sample = records[cohort, quarter]
                    if row["CUID"] in sample:
                        raise ValueError(f"Duplicate consumer unit in {cohort}, {quarter}")
                    sample[row["CUID"]] = (weight, values)
        print(f"Verified observed spending archive {path.name} {digest}", flush=True)
    return records, sources


def replay_reference(path, profile, trajectory, start, plans):
    log = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    index = 0
    history = {}
    origin = next(iter(plans.values()))["prices"][-1][1]
    for row in trajectory:
        quarter = row["quarter"]
        plan = plans[quarter]
        current = plan["prices"][-1][1]
        reference = [round(value * current[k] / origin[k], 2)
                     for k, value in zip(CATEGORY_CPI, start, strict=True)]
        cap = int(max(1.25 * sum(start), float(profile["pretax_income_past_12_months_usd"]) / 4)
                  * (current[0] / origin[0]))
        if reference != row["fixed_rule"] or cap != row["cap"]:
            raise ValueError(f"Reference or budget mismatch for {path.name}, {quarter}")
        expected = prompt(profile, quarter, plan, start, history, cap).rsplit(" Total spending cannot exceed", 1)[0]
        final = None
        for number, call in enumerate(log[index:index + row["attempts"]], start=1):
            request = call["request"]
            response = json.loads(call["raw"])
            if (call["id"] != quarter or call["attempt"] != number or call["status"] != 200
                    or request["options"] != OPTIONS or request["format"] != ADJUST_FORMAT
                    or request["model"] != MODEL or request["think"] or request["stream"]
                    or not request["messages"][0]["content"].startswith(expected)
                    or response["model"] != MODEL or response["done_reason"] != "stop"
                    or not response["done"]
                    or response["prompt_eval_count"] >= OPTIONS["num_ctx"] - OPTIONS["num_predict"]):
                raise ValueError(f"Request or response mismatch for {path.name}, {quarter}")
            final = json.loads(response["message"]["content"]) if number == row["attempts"] else None
        if final != row["adjustments_pct"] or len(final) != 8 or any(
                type(x) is not int or not -100 <= x <= 150 for x in final):
            raise ValueError(f"Adjustment mismatch for {path.name}, {quarter}")
        output, capped = project(reference, final, cap)
        if output != row["gemma"] or capped != row["scaled_to_cap"]:
            raise ValueError(f"Accepted spending mismatch for {path.name}, {quarter}")
        history[quarter] = output
        index += row["attempts"]
    if index != len(log):
        raise ValueError(f"Unmatched request rows in {path.name}")


def predicted(run, profiles, starts, plans, per_group):
    selected = defaultdict(list)
    for profile in profiles:
        selected[group(profile)].append(profile["sample_id"])
    ids = {ident: cohort for cohort, members in selected.items() for ident in members[:per_group]}
    paths = [run / f"{ident}.accepted.json" for ident in sorted(ids)]
    profile_by_id = {profile["sample_id"]: profile for profile in profiles}
    design = json.loads((run / "design.json").read_bytes())
    replay = design.get("price_reference", False)
    if replay:
        for source, digest in design["inputs"].items():
            if hashlib.sha256(Path(source).read_bytes()).hexdigest() != digest:
                raise ValueError(f"Simulation input changed since the run: {source}")
    all_series = defaultdict(list)
    seen = set()
    attempts = defaultdict(int)
    for path in paths:
        response = json.loads(path.read_bytes())
        ident, cohort = response["profile"], tuple(response["group"])
        if ident in seen or ids.get(ident) != cohort or path.name != f"{ident}.accepted.json":
            raise ValueError(f"Invalid household identity in {path.name}")
        seen.add(ident)
        if [r["quarter"] for r in response["quarters"]] != list(plans):
            raise ValueError(f"Incomplete quarterly sequence in {path.name}")
        if replay:
            replay_reference(run / f"{ident}.jsonl", profile_by_id[ident], response["quarters"],
                             starts[cohort], plans)
        for row in response["quarters"]:
            attempts["calls"] += row["attempts"]
            attempts["retries"] += row["attempts"] - 1
            attempts["scaled_to_cap"] += int(row["scaled_to_cap"])
            if replay:
                attempts["quarters_with_gemma_adjustments"] += int(any(row["adjustments_pct"]))
                attempts["nonzero_category_adjustments"] += sum(bool(x) for x in row["adjustments_pct"])
            for method in METHODS:
                values = row[method]
                if len(values) != 8 or any(not np.isfinite(x) or x < 0 for x in values):
                    raise ValueError(f"Invalid spending record in {path.name}")
                if method == "gemma" and sum(values) > row["cap"]:
                    raise ValueError(f"Spending over cap in {path.name}")
                all_series[cohort, row["quarter"], method].append([*values, sum(values)])
    if len(seen) != 8 * per_group or any(len(a) != per_group for a in all_series.values()):
        raise ValueError(f"Expected {per_group} complete households in every group, got {len(seen)} total")
    attempts["household_trajectories_replayed"] = len(seen) if replay else 0
    return all_series, dict(attempts)


def distributions(groups, plans, models, observed):
    rows = []
    for region, age in groups:
        for quarter in plans:
            cohort = region, age
            sample = observed.get((cohort, quarter))
            coverage = ("warmup" if quarter < "2021 Q1" else
                        "missing" if not sample else "shutdown_affected" if quarter >= "2025 Q3" else "ordinary")
            if quarter >= "2021 Q1" and quarter <= "2025 Q2" and not sample:
                raise ValueError(f"Missing primary CE observations for {cohort}, {quarter}")
            stats = {}
            if sample:
                weights, values = zip(*sample.values(), strict=True)
                w, array = np.asarray(weights), np.asarray(values)
                stats["bls"] = np.array([weighted_stats(column, w) for column in array.T]).T
            for method in METHODS:
                array = models[cohort, quarter, method]
                stats[method] = np.percentile(array, [25, 50, 75], axis=0)
            for i, measure in enumerate(MEASURES):
                row = {"region": region, "age_group": age, "quarter": quarter, "measure": measure,
                       "coverage": coverage, "bls_n": len(sample) if sample else 0}
                for method in ("bls", *METHODS):
                    for j, name in enumerate(("p25", "median", "p75")):
                        row[f"{method}_{name}"] = round(float(stats[method][j, i]), 2) if method in stats else None
                rows.append(row)
    return rows


def metrics(rows):
    series = defaultdict(list)
    for row in rows:
        if row["coverage"] == "ordinary":
            series[row["region"], row["age_group"], row["measure"]].append(row)
    samples = defaultdict(lambda: ([], [], []))
    for (region, age, measure), values in series.items():
        for method in METHODS:
            observed = np.array([r["bls_median"] for r in values])
            predicted = np.array([r[f"{method}_median"] for r in values])
            err = np.abs(predicted - observed)
            p_change, o_change = np.diff(predicted), np.diff(observed)
            for key in ((region, age, measure, method), ("All groups", "All", measure, method)):
                absolute, changes, hits = samples[key]
                absolute.extend(err)
                changes.extend(np.abs(p_change - o_change))
                hits.extend(np.sign(p_change) == np.sign(o_change))
    return [{"region": r, "age_group": a, "measure": k, "method": method,
             "quarters": len(err), "transitions": len(hits), "level_mae_usd": round(float(np.mean(err)), 2),
             "change_mae_usd": round(float(np.mean(changes)), 2), "direction_hits": int(sum(hits)),
             "direction_accuracy_pct": round(100 * sum(hits) / len(hits), 2)}
            for (r, a, k, method), (err, changes, hits) in samples.items()]


def panel(ax, rows, title, show_reference=False):
    coverage = [row["coverage"] for row in rows]
    methods = ("bls", "fixed_rule", "gemma") if show_reference else ("bls", "gemma")
    for method in methods:
        x = np.arange(len(rows))
        mid = np.array([row[f"{method}_median"] if row[f"{method}_median"] is not None else np.nan for row in rows])
        low = np.array([row[f"{method}_p25"] if row[f"{method}_p25"] is not None else np.nan for row in rows])
        high = np.array([row[f"{method}_p75"] if row[f"{method}_p75"] is not None else np.nan for row in rows])
        gemma = method == "gemma"
        ax.plot(x, mid, color=COLORS[method], label=LABELS[method],
                linestyle=":" if method == "fixed_rule" else "-",
                linewidth=1.15 if method == "fixed_rule" else 2.0 if gemma else 1.6,
                marker="o" if method != "fixed_rule" else None, markersize=4.1 if gemma else 2.6,
                markerfacecolor="white" if gemma else COLORS[method], markeredgewidth=1.05,
                zorder=5 if gemma else 3)
        if method != "fixed_rule":
            ax.fill_between(x, low, high, color=COLORS[method], alpha=.20 if gemma else .12, zorder=2)
        if method == "bls":
            isolated = np.isfinite(mid) & ~np.r_[False, np.isfinite(mid[:-1])] & ~np.r_[np.isfinite(mid[1:]), False]
            ax.vlines(x[isolated], low[isolated], high[isolated], color=COLORS[method], alpha=.4)
    if "warmup" in coverage:
        ax.axvspan(-.4, coverage.count("warmup") - .5, color="#e5e9ef", alpha=.55)
    if "missing" in coverage:
        ax.axvspan(coverage.index("missing") - .5, len(rows) - .6, color="#f3e2a5", alpha=.32)
    ax.set_title(title, loc="left", fontsize=11, weight="bold")
    ax.set_xticks([0, 4, 8, 12, 16, 20], ["2020", "2021", "2022", "2023", "2024", "2025"], fontsize=8)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda amount, _: f"${amount / 1000:g}k"))
    ax.grid(axis="y", alpha=.22)
    ax.spines[["right", "top"]].set_visible(False)


def draw(out, data, groups, per_group):
    lookup = defaultdict(list)
    for row in data:
        lookup[row["region"], row["age_group"], row["measure"]].append(row)
    total_panels = [(lookup[region, age, "total"], f"{region} · {AGES[age]}") for region, age in groups]
    charts = [("total-spending", "Quarterly total household spending", total_panels, False),
              ("total-spending-with-cpi-reference", "Quarterly total spending and CPI-only reference",
               total_panels, True)]
    for region, age in groups:
        charts.append((f"{region.lower()}-{age.replace('+', 'plus')}-categories",
                       f"{region} · age {AGES[age]} · quarterly spending by category",
                       [(lookup[region, age, key], key.replace("_", " ").capitalize()) for key in KEYS],
                       False))
    for name, title, panels, show_reference in charts:
        fig, axes = plt.subplots(4, 2, figsize=(12, 10.4), sharex=True)
        for ax, (values, label) in zip(axes.flat, panels, strict=True):
            panel(ax, values, label, show_reference)
        handles, labels = axes.flat[0].get_legend_handles_labels()
        fig.suptitle(title, x=.10, y=.97, ha="left", fontsize=19, weight="bold")
        legend = dict(zip(labels, handles, strict=True))
        order = [LABELS[key] for key in ("bls", "gemma", "fixed_rule") if LABELS[key] in legend]
        fig.legend([legend[label] for label in order], order, loc="upper left",
                   bbox_to_anchor=(.092, .937), ncol=3, frameon=False)
        variation = (f"Bands: middle 50% of BLS and {per_group} Gemma households." if per_group > 1
                     else "Bands: middle 50% of BLS. One Gemma household per group.")
        fig.text(.10, .034, f"Nominal USD per quarter. Lines: medians. {variation} "
                 "Gray: warm-up. Gold: BLS collection gap or affected quarter.", fontsize=8.7)
        fig.subplots_adjust(left=.10, right=.97, top=.86, bottom=.081, hspace=.51, wspace=.23)
        fig.savefig(out / f"{name}.png", dpi=155, facecolor="white")
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--per-group", type=int, choices=range(1, 26), default=25, metavar="1–25")
    args = parser.parse_args()
    profiles, groups, plans = setup()
    model, accounting = predicted(args.run, profiles, groups, plans, args.per_group)
    observed, sources = survey(args.source, {q for q in plans if q >= "2021 Q1"})
    data = distributions(groups, plans, model, observed)
    scored = metrics(data)
    args.out.mkdir()
    csv_output(args.out / "quarterly-distributions.csv", data)
    csv_output(args.out / "metrics.csv", scored)
    draw(args.out, data, groups, args.per_group)
    with (args.out / "receipt.json").open("x", encoding="utf-8") as file:
        json.dump({"households_per_group": args.per_group, "accepted_predictions": 8 * args.per_group * 24,
                   "distribution_rows": len(data), "metric_rows": len(scored), "raw_response_counts": accounting,
                   "observed_source_sha256": sources, "primary_score_window": ["2021 Q1", "2025 Q2"],
                   "unscored_observed_coverage": {q: {r["coverage"] for r in data if r["quarter"] == q}.pop()
                                                 for q in ("2025 Q3", "2025 Q4")}},
                  file, indent=2)
    for row in scored:
        if row["region"] == "All groups" and row["measure"] == "total":
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
