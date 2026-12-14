"""Compare rolling CE spending corrections trained on previously published quarters."""
import argparse
from collections import defaultdict
from math import exp, log
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np

from fit_quarterly_paths import START, END, evaluate
from report_quarterly_variation import csv_rows, sha
from run_warmup import CPI, group, release, setup, write
from score_warmup import csv_output


METHODS = ("original", "central", "last_published_same_quarter",
           "seasonal_level", "seasonal_cpi_level", "seasonal_cpi_change",
           "level_change_blend")


def load_paths(source, same, groups, quarters):
    replays = {(group(r), r["quarter"]): float(r["same_quarter"])
               for r in csv_rows(same)}
    data = {}
    for row in csv_rows(source):
        key = group(row), row["quarter"]
        if key in data:
            raise ValueError(f"Duplicate series record: {key}")
        data[key] = {k: float(row[k]) if row[k] else None
                     for k in ("actual", "original", "central")}
        data[key]["last_published_same_quarter"] = replays[key]
    if set(data) != {(g, q) for g in groups for q in quarters}:
        raise ValueError("Forecasts must cover the entire quarterly schedule")
    return data


def features(group_key, quarter, known, plan, groups):
    region, age = group_key
    season = int(quarter[-1])
    regions = sorted({g[0] for g in groups})
    ages = sorted({g[1] for g in groups})
    latest = [r for r in known if r["group"] == group_key]
    same = [r for r in latest if r["quarter"][-1] == quarter[-1]]
    prior = np.median([r["target_level"] for r in latest[-4:]]) if latest else 0.
    past_season = same[-1]["target_level"] if same else 0.
    indicators = [
        1., *(float(j == season) for j in range(1, 5)),
        *(float(r == region) for r in regions), *(float(a == age) for a in ages),
        *(float(g == group_key) for g in groups),
        *(float(r == region and j == season) for r in regions for j in range(1, 5)),
        *(float(a == age and j == season) for a in ages for j in range(1, 5)),
        4 * prior, 4 * np.clip(past_season, -.5, .5),
    ]
    prices = np.array([values for month, values in plan["prices"]])
    if prices.shape != (6, len(CPI)) or np.any(prices <= 0):
        raise ValueError(f"Invalid six-month CPI inputs for {quarter}")
    changes = 10 * np.log(prices[-3:].mean(axis=0) / prices[:3].mean(axis=0))
    return np.asarray(indicators), np.r_[indicators, changes]


def predict(known, target, design, observation):
    if not known:
        return 0.
    x = np.stack([r[design] for r in known])
    y = np.asarray([r[target] for r in known])
    regularization = 8 * np.eye(x.shape[1])
    regularization[0, 0] = 2
    coefficients = np.linalg.solve(x.T @ x + regularization, x.T @ y)
    return float(np.clip(observation @ coefficients, -.20, .20))


def run(data, groups, settings):
    history, paths, origins = [], defaultdict(list), []
    offsets = defaultdict(float)
    previous = None
    for q, plan in sorted(settings.items()):
        cutoff = plan["cutoff"]
        known = [r for r in history if r["target_level"] is not None
                 and r["available"] < cutoff]
        known_changes = [r for r in known if r["target_change"] is not None
                         and r["change_available"] < cutoff]
        for g in groups:
            row = data[g, q]
            cur = row["central"]
            indicators, market = features(g, q, known, plan, groups)
            seasonal_level = predict(known, "target_level", "indicators", indicators)
            market_level = predict(known, "target_level", "market", market)
            market_change = predict(known_changes, "target_change", "market", market)
            before = data[g, previous] if previous else None
            if before:
                offsets[g] = float(np.clip(.65 * offsets[g] + before["central"] * market_change, -.20 * cur, .20 * cur))
            from_level = cur * exp(seasonal_level)
            from_change = cur + offsets[g]
            paths[g].append({"region": g[0], "age_group": g[1], "quarter": q, **row,
                             "seasonal_level": from_level,
                             "seasonal_cpi_level": cur * exp(market_level),
                             "seasonal_cpi_change": from_change,
                             "level_change_blend": (from_level + from_change) / 2})
            actual = row["actual"]
            target_level = log(actual / cur) if actual is not None else None
            target_change = None
            if target_level is not None and before and before["actual"] is not None:
                target_change = ((actual - before["actual"]) - (cur - before["central"])) / before["central"]
            history.append({"group": g, "quarter": q, "available": release(q),
                            "change_available": max(release(q), release(previous)) if previous else release(q),
                            "target_level": target_level, "target_change": target_change,
                            "indicators": indicators, "market": market})
            origins.append({
                "region": g[0], "age_group": g[1], "quarter": q, "cutoff": cutoff,
                "training_levels": len(known), "training_changes": len(known_changes),
                "max_level_publication": max((r["available"] for r in known), default=""),
                "max_change_publication": max((r["change_available"] for r in known_changes), default=""),
                "first_cpi_month": plan["prices"][0][0], "last_cpi_month": plan["prices"][-1][0],
                "seasonal_level_log_correction": seasonal_level,
                "seasonal_cpi_level_log_correction": market_level,
                "seasonal_cpi_change_fraction": market_change,
            })
        previous = q
    return paths, origins


def figures(paths, out, start):
    for changes in (False, True):
        fig, axes = plt.subplots(4, 2, figsize=(12.7, 10.1))
        for (g, series), ax in zip(paths.items(), axes.flat, strict=True):
            included = [r for r in series if start <= r["quarter"] <= END]
            axes_data = included[1:] if changes else included
            x = range(len(axes_data))
            for key, label, color, style in (
                ("actual", "BLS CE", "#243d58", "-"),
                ("original", "Original Gemma", "#887598", ":"),
                ("central", "Current trend rule", "#8c98a4", "--"),
                ("seasonal_level", "Seasonal level correction", "#0f8576", "-"),
                ("seasonal_cpi_change", "Season and CPI, change", "#b87442", "-"),
                ("level_change_blend", "Equal-weight blend", "#457fa7", "--"),
            ):
                y = [r[key] for r in included]
                ax.plot(x, np.diff(y) if changes else y, color=color, linestyle=style,
                        linewidth=1.45, marker="o" if key == "actual" else None,
                        markersize=2.5, label=label)
            labels = [r["quarter"] for r in axes_data]
            ticks = sorted({0, len(labels)-1, *(i for i, q in enumerate(labels[:-2]) if q.endswith("Q1"))})
            ax.set_xticks(ticks, [labels[i] for i in ticks], fontsize=8)
            ax.set_title(f"{g[0]} · ages {g[1]}", loc="left", fontsize=11, weight="bold")
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{'-' if v < 0 else ''}${abs(v)/1000:g}k"))
            ax.spines[["top", "right"]].set_visible(False)
            if changes:
                ax.axhline(0, color="#a2aab2", linewidth=.7)
            ax.grid(axis="y", alpha=.23)
        fig.suptitle("Quarterly change in median spending" if changes else "Quarterly median household spending",
                     x=.08, y=.983, ha="left", fontsize=20, weight="bold")
        h, l = axes.flat[0].get_legend_handles_labels()
        fig.legend(h, l, loc="upper left", bbox_to_anchor=(.072, .944), ncol=3, frameon=False, fontsize=9)
        fig.subplots_adjust(left=.083, right=.986, top=.856, bottom=.063, hspace=.53, wspace=.25)
        fig.savefig(out / ("eight-group-quarterly-change.png" if changes else "eight-group-quarterly-level.png"),
                    dpi=150, facecolor="white")
        plt.close(fig)


def timing_diagnostic(paths):
    # All offsets use the same interior quarters. Shifted scores diagnose
    # alignment only, since the +1 estimate follows the target quarter.
    output = []
    for method in METHODS:
        for offset in (-1, 0, 1):
            pairs = []
            for series in paths.values():
                window = [r for r in series if "2022 Q4" <= r["quarter"] <= END]
                actual = np.diff([r["actual"] for r in window])
                forecast = np.diff([r[method] for r in window])
                pairs.extend(zip(actual[1:-1], forecast[1+offset:len(forecast)-1+offset], strict=True))
            a, f = np.asarray(pairs).T
            output.append({"method": method, "forecast_quarter_offset": offset, "matched_group_quarters": len(pairs),
                           "change_mae": float(np.mean(abs(a-f))), "change_correlation": float(np.corrcoef(a, f)[0,1])})
    return output


def main(source, same, cases, out):
    _, groups, settings = setup()
    data = load_paths(source, same, groups, settings)
    paths, origins = run(data, groups, settings)
    assert len(origins) == 192
    assert all(max(r["max_level_publication"], r["max_change_publication"]) < r["cutoff"] for r in origins)
    changed = {k: ({**r, "actual": r["actual"] * 1.73}
                   if k[1] >= "2024 Q2" and r["actual"] is not None else r)
               for k, r in data.items()}
    future, future_origins = run(changed, groups, settings)
    assert all(x == y for x, y in zip(origins, future_origins, strict=True) if x["quarter"] <= END)
    checks = 0
    for g in groups:
        for r, s in zip(paths[g], future[g], strict=True):
            if r["quarter"] <= END:
                assert all(r[m] == s[m] for m in METHODS)
                checks += len(METHODS)
    controls = {(group(r), r["quarter"]) for r in csv_rows(cases) if "good" in r["selection"]}
    summary, changes, group_scores = [], [], []
    for start in (START, "2024 Q4"):
        for method in METHODS:
            scores, detail = evaluate(paths, method, controls, start)
            summary.append(scores)
            changes.extend({"window_start": start, **r} for r in detail)
            if start == START:
                for g in groups:
                    score, _ = evaluate({g: paths[g]}, method, controls, start)
                    group_scores.append({"region": g[0], "age_group": g[1], **score})
            print(start, method, *(scores[k] for k in
                  ("level_mae", "change_mae_usd", "direction_hits", "change_corr",
                   "same_quarter_peaks", "large_moves_right_direction_and_half_size", "control_mae")))
    out.mkdir()
    csv_output(out / "quarterly-paths.csv", [r for series in paths.values() for r in series])
    csv_output(out / "quarterly-change-scores.csv", changes)
    csv_output(out / "metrics.csv", summary)
    csv_output(out / "cohort-metrics.csv", group_scores)
    csv_output(out / "information-cutoffs.csv", origins)
    csv_output(out / "timing-diagnostic.csv", timing_diagnostic(paths))
    figures(paths, out, "2021 Q1")
    write(out / "receipt.json", {"tested_period": [START, END],
          "candidate_forecast_count": 4 * len(origins), "unchanged_perturbation_checks": checks,
          "new_gemma_calls": 0, "inputs": {str(p): sha(p) for p in (source, same, cases)},
          "outputs": {p.name: sha(p) for p in sorted(out.iterdir())}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "same", "cases", "out"):
        parser.add_argument(name, type=Path)
    main(**vars(parser.parse_args()))
