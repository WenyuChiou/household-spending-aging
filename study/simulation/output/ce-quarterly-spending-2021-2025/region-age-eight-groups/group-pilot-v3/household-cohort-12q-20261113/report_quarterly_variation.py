"""Rebuild cohort quarterly medians and assess the saved Gemma backtest."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import FuncFormatter
import numpy as np

from run_warmup import KEYS, MARKET, group, read, release, setup
from score_warmup import csv_output

MEASURES = (*KEYS, "total")
LABELS = {
    "housing": "Housing", "groceries": "Groceries", "food_away": "Food away from home",
    "transportation": "Transportation", "healthcare": "Health care",
    "insurance_pensions": "Insurance and pension contributions", "entertainment": "Entertainment",
    "other": "Other spending",
}
METHODS = {"cpi": "CPI only", "seasonal": "Seasonal + CPI", "gemma": "Seasonal + Gemma"}
GEMMA, BLS = "#c05118", "#19395b"


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rebuild(source, selected, quarters):
    all_values = defaultdict(list)
    files = {}
    inputs = {r["sample_id"]: group(r) for r in selected}
    paths = sorted(source.glob("*.accepted.json"))
    if {p.name.removesuffix(".accepted.json") for p in paths} != set(inputs) or len(paths) != 200:
        raise ValueError("The saved run must contain every originally selected household exactly once")
    for path in paths:
        record = read(path)
        ident = path.name.removesuffix(".accepted.json")
        cohort = inputs[ident]
        if record["profile"] != ident or tuple(record["group"]) != cohort:
            raise ValueError(f"Household identifier mismatch in {path.name}")
        if [r["quarter"] for r in record["quarters"]] != quarters:
            raise ValueError(f"Incomplete quarterly sequence in {path.name}")
        for row in record["quarters"]:
            spend = row["gemma"]
            if len(spend) != len(KEYS) or any(not np.isfinite(x) or x < 0 for x in spend):
                raise ValueError(f"Invalid category spending in {path.name}")
            # Form each household's total before taking that quarter's cross-household quantiles.
            all_values[cohort, row["quarter"]].append([*spend, sum(spend)])
        files[path.name] = sha(path)
    if any(len(v) != 25 for v in all_values.values()) or len(all_values) != 8 * len(quarters):
        raise ValueError("Expected 25 households in each cohort and quarter")
    source_csv = source / "quarterly-distributions.csv"
    archived = {(group(r), r["quarter"], r["measure"]): r for r in csv_rows(source_csv)}
    result = defaultdict(list)
    for (cohort, quarter), spending in sorted(all_values.items()):
        quantiles = np.percentile(spending, [25, 50, 75], axis=0)
        for index, measure in enumerate(MEASURES):
            old = archived[cohort, quarter, measure]
            row = {"region": cohort[0], "age_group": cohort[1], "quarter": quarter,
                   "measure": measure, "coverage": old["coverage"], "gemma_n": len(spending),
                   "bls_n": int(old["bls_n"])}
            for i, name in enumerate(("p25", "median", "p75")):
                amount = round(float(quantiles[i, index]), 2)
                if amount != float(old[f"seasonal_gemma_{name}"]):
                    raise ValueError(f"Archive comparison failed for {cohort}, {quarter}, {measure}, {name}")
                row[f"gemma_{name}"] = amount
                value = old[f"bls_{name}"]
                row[f"bls_{name}"] = float(value) if value else None
            row["cpi_median"] = float(old["fixed_rule_median"])
            row["seasonal_median"] = float(old["seasonal_median"])
            result[cohort, measure].append(row)
    return result, files, source_csv


def panel(ax, rows, title):
    x = np.arange(len(rows))
    for key, label, color, marker, alpha in (
            ("bls", "BLS CE median + IQR", BLS, "s", .17),
            ("gemma", "Gemma median + IQR (25 households)", GEMMA, "o", .26)):
        low, mid, high = (np.array([r[f"{key}_{q}"] if r[f"{key}_{q}"] is not None else np.nan
                                   for r in rows]) for q in ("p25", "median", "p75"))
        typical = np.isfinite(mid) & np.array([r["coverage"] == "ordinary" or key == "gemma" for r in rows])
        ax.fill_between(x, low, high, where=typical, color=color, alpha=alpha, zorder=2)
        ax.plot(x, np.where(typical, mid, np.nan), label=label, color=color, marker=marker,
                markerfacecolor="white" if key == "gemma" else color, linewidth=1.7,
                markersize=4.2 if key == "gemma" else 3.0, zorder=4 if key == "gemma" else 3)
        if key == "bls":
            flagged = np.isfinite(mid) & ~typical
            ax.vlines(x[flagged], low[flagged], high[flagged], color=color, alpha=.62, zorder=2)
            ax.scatter(x[flagged], mid[flagged], edgecolors=color, facecolors="white", marker="s", zorder=3)
    ax.axvspan(17.5, 19.5, color="#e9cb70", alpha=.20, zorder=0)
    ax.set_xlim(-.35, 19.45)
    ax.set_xticks(np.arange(0, 20, 4), ["2021", "2022", "2023", "2024", "2025"])
    ax.set_xticks(x, minor=True)
    ax.tick_params(axis="x", which="minor", length=2.5, color="#727f89")
    ax.set_title(title, loc="left", fontsize=11, weight="bold")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v / 1000:g}k"))
    ax.grid(axis="y", alpha=.24)
    ax.spines[["top", "right"]].set_visible(False)


def figure(panels, title):
    fig, axes = plt.subplots(4, 2, figsize=(12, 10), sharex=True)
    for ax, (rows, label) in zip(axes.flat, panels, strict=True):
        panel(ax, rows, label)
    fig.suptitle(title, x=.095, y=.974, ha="left", fontsize=21, weight="bold")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(.088, .943), ncol=2, frameon=False)
    fig.text(.095, .034, "Nominal USD per household per quarter. Each point is a quarter. Bands span P25–P75.\n"
             "Gold marks the 2025 BLS collection disruption. The open blue square is the affected Q4 estimate.",
             fontsize=9, color="#35465b")
    fig.subplots_adjust(left=.095, right=.97, top=.865, bottom=.105, hspace=.45, wspace=.20)
    return fig


def score(panels, method, start):
    level, change, up, down = [], [], [], []
    pred_change, actual_change, width, width_bls = [], [], [], []
    identical = peak_hits = observed_peaks = predicted_peaks = 0
    for series in panels:
        rows = [r for r in series if r["coverage"] == "ordinary"]
        window = [r for r in rows if r["quarter"] >= start]
        estimates = [r[f"{method}_median"] for r in window]
        observed = [r["bls_median"] for r in window]
        forecast_peaks = {i for i in range(1, len(window) - 1) if estimates[i-1] < estimates[i] > estimates[i+1]}
        true_peaks = {i for i in range(1, len(window) - 1) if observed[i-1] < observed[i] > observed[i+1]}
        peak_hits += len(forecast_peaks & true_peaks)
        predicted_peaks += len(forecast_peaks)
        observed_peaks += len(true_peaks)
        for i, r in enumerate(rows):
            if r["quarter"] < start:
                continue
            estimate, observed = r[f"{method}_median"], r["bls_median"]
            model_width = r["gemma_p75"] - r["gemma_p25"] if method == "gemma" else 0
            observed_width = r["bls_p75"] - r["bls_p25"]
            width.append(model_width)
            width_bls.append(observed_width)
            level.append(estimate - observed)
            identical += estimate == r["seasonal_median"]
            if i == 0:
                continue
            previous = rows[i - 1]
            observed_delta = observed - previous["bls_median"]
            estimate_delta = estimate - previous[f"{method}_median"]
            hit = np.sign(estimate_delta) == np.sign(observed_delta)
            change.append(hit)
            pred_change.append(estimate_delta)
            actual_change.append(observed_delta)
            if observed_delta > 0:
                up.append(hit)
            elif observed_delta < 0:
                down.append(hit)
    a, b = np.array(actual_change), np.array(pred_change)
    return {"group_quarters": len(level), "transitions": len(change),
            "median_mae_usd": round(float(np.mean(np.abs(level))), 2),
            "signed_bias_usd": round(float(np.mean(level)), 2),
            "qoq_mae_usd": round(float(np.mean(np.abs(b-a))), 2),
            "direction_hits": int(sum(change)), "direction_pct": round(100 * float(np.mean(change)), 2),
            "rise_hits": int(sum(up)), "actual_rises": len(up),
            "decline_hits": int(sum(down)), "actual_declines": len(down),
            "balanced_direction_pct": round(50 * (sum(up) / len(up) + sum(down) / len(down)), 2)
            if up and down else None,
            "qoq_sd_usd": round(float(np.std(b)), 2), "bls_qoq_sd_usd": round(float(np.std(a)), 2),
            "same_quarter_peak_hits": peak_hits, "actual_peaks": observed_peaks, "predicted_peaks": predicted_peaks,
            "positive_iqr_quarters": sum(v > 0 for v in width),
            "mean_iqr_width_error_usd": round(float(np.mean(np.abs(np.array(width) - width_bls))), 2),
            "identical_to_seasonal_quarters": identical}


def historical_median_check(by_cohort, plan):
    """Offline sensitivity: update the level using the last released same-quarter cohort median."""
    index = {r["period"]: r for r in read(MARKET)["all_items"]["observations"] if r["date"]}
    results = []
    for cohort, series in by_cohort.items():
        for row in series:
            q = row["quarter"]
            decision = plan[q]
            old = [r for r in series if r["quarter"] < q and r["quarter"][-1] == q[-1]
                   and r["coverage"] == "ordinary" and release(r["quarter"]) < decision["cutoff"]]
            if not old:
                results.append({**row, "released_median": row["cpi_median"],
                                "historical_quarter": None, "available_from": None})
                continue
            latest = old[-1]
            year, season = latest["quarter"].split(" Q")
            months = [index[f"{year}-{m:02d}"] for m in range(3 * int(season) - 2, 3 * int(season) + 1)]
            available = max(release(latest["quarter"]), *(r["date"] for r in months))
            if available >= decision["cutoff"]:
                raise ValueError(f"Historical reference was not known before the decision: {latest['quarter']}")
            past = sum(float(r["value"]) for r in months) / 3
            recent = decision["prices"][-1][1][0]
            results.append({**row, "released_median": round(latest["bls_median"] * recent / past, 2),
                            "historical_quarter": latest["quarter"], "available_from": available})
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    profiles, starts, plan = setup()
    saved = read(args.source / "receipt.json")
    if (saved["households"], saved["per_group"], saved["predictions"]) != (200, 25, 4800):
        raise ValueError("A complete 200-household seasonal run is required")
    data, hashes, source_csv = rebuild(args.source, profiles, list(plan))
    cohorts = list(starts)
    shown = {k: [r for r in series if r["quarter"] >= "2021 Q1"] for k, series in data.items()}
    if any(len(series) != 20 for series in shown.values()):
        raise ValueError("The plot needs exactly 20 quarters from 2021 Q1 through 2025 Q4")
    total = {g: shown[g, "total"] for g in cohorts}
    args.out.mkdir()
    csv_output(args.out / "quarterly-median-and-iqr.csv", [r for series in shown.values() for r in series])
    matrix = []
    for start in ("2021 Q1", "2023 Q1"):
        for measure in MEASURES:
            scopes = [(("All groups", "All"), [shown[g, measure] for g in cohorts])]
            scopes += [(g, [shown[g, measure]]) for g in cohorts]
            for (region, age), series in scopes:
                for method, label in METHODS.items():
                    matrix.append({"window_start": start, "window_end": "2025 Q2", "region": region,
                                   "age_group": age, "measure": measure, "method": label,
                                   **score(series, method, start)})
    csv_output(args.out / "model-evaluation-matrix.csv", matrix)
    references = historical_median_check(total, plan)
    csv_output(args.out / "released-median-sensitivity-quarterly.csv", references)
    alternative = [[r for r in references if group(r) == g] for g in cohorts]
    start_alt = min(r["quarter"] for r in references if r["historical_quarter"])
    sensitivity = []
    for method, label in {**METHODS, "released": "Latest released same-quarter BLS median + CPI"}.items():
        sensitivity.append({"window_start": start_alt, "window_end": "2025 Q2", "method": label,
                            **score(alternative, method, start_alt)})
    for method, label in {**METHODS, "released": "Latest released same-quarter BLS median + CPI"}.items():
        if start_alt != "2023 Q1":
            sensitivity.append({"window_start": "2023 Q1", "window_end": "2025 Q2", "method": label,
                                **score(alternative, method, "2023 Q1")})
    csv_output(args.out / "released-median-sensitivity-metrics.csv", sensitivity)
    fig = figure([(total[g], f"{g[0]} · {g[1]}") for g in cohorts], "Quarterly total household spending, 2021–2025")
    fig.savefig(args.out / "quarterly-total-median-iqr.png", dpi=165, facecolor="white")
    plt.close(fig)
    with PdfPages(args.out / "quarterly-spending-by-category.pdf") as pdf:
        for g in cohorts:
            fig = figure([(shown[g, k], LABELS[k]) for k in KEYS],
                         f"{g[0]} · age {g[1]} · quarterly spending by category")
            pdf.savefig(fig)
            plt.close(fig)
    receipt = {"households": len(hashes), "quarterly_household_predictions_verified": 4800,
               "display_quarters": 20, "display_household_quarters": 4000, "metrics_rows": len(matrix),
               "source_distributions_sha256": sha(source_csv), "source_household_sha256": hashes,
               "source_market_sha256": sha(MARKET), "program_sha256": sha(Path(__file__)),
               "model_requests": 0}
    (args.out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    for row in matrix:
        if (row["window_start"], row["region"], row["measure"]) == ("2023 Q1", "All groups", "total"):
            print(json.dumps(row), flush=True)
    for row in sensitivity:
        print("Sensitivity", json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
