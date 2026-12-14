"""Replay cohort spending paths using only CE and market inputs available at each origin."""
import argparse
from collections import defaultdict
from math import exp, log
from pathlib import Path
from statistics import mean, median, pstdev

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np

from compare_case_corrections import gated_references, quarter_prices
from report_quarterly_variation import csv_rows, sha
from run_warmup import MARKET, group, read, release, setup, write
from score_warmup import csv_output


START, END = "2023 Q1", "2025 Q2"
METHODS = ("original", "gated", "same_quarter", "season", "season_level", "season_level_market",
           "retained_shape_level", "retained_shape_level_market", "sign_preserving_level")
NAMES = {"original": "Original Gemma", "gated": "Previous seasonal revision", "same_quarter": "Last published same quarter",
         "season": "Pooled seasonality", "season_level": "Seasonality + level", "season_level_market": "Seasonality + level + market",
         "retained_shape_level": "Retained seasonal shape + level",
         "retained_shape_level_market": "Retained seasonal shape + level + market",
         "sign_preserving_level": "Seasonal path + gradual level correction"}


def inputs(survey_path):
    data = defaultdict(dict)
    for row in csv_rows(survey_path):
        if row["measure"] == "total":
            data[group(row)][row["quarter"]] = row
    return data


def published(rows, prices):
    output = []
    for g, path in rows.items():
        for q, r in path.items():
            if r["coverage"] != "ordinary":
                continue
            months = quarter_prices(q, prices)
            price = np.mean([float(m["value"]) for m in months])
            date = max(release(q), *(m["date"] for m in months))
            output.append((g, q, date, log(float(r["bls_median"]) / price)))
    return output


def seasonal_fit(records, groups):
    by_series = defaultdict(list)
    for g, q, _, value in records:
        by_series[g, q[:4]].append((int(q[-1]) - 1, value))
    known = defaultdict(list)
    # Remove a separate annual level in each cohort. Center both the data and
    # the quarter indicators so incomplete years can estimate within-year contrasts.
    for (g, _), series in by_series.items():
        index, levels = zip(*series)
        indicators = np.eye(4)[list(index)]
        centered_design = indicators - indicators.mean(axis=0)
        centered_level = np.array(levels) - np.mean(levels)
        known[g].extend(zip(centered_design, centered_level))
    a, y = zip(*(row for series in known.values() for row in series))
    a, y = np.asarray(a), np.asarray(y)
    pooled = np.linalg.solve(a.T @ a + 4 * np.eye(4), a.T @ y)
    out = {}
    for g in groups:
        ga, gy = zip(*known[g])
        ga, gy = np.asarray(ga), np.asarray(gy)
        out[g] = np.linalg.solve(ga.T @ ga + 2 * np.eye(4), ga.T @ gy + 2 * pooled)
    return out


def market_rates(path, west_path, plans):
    regional = read(path)
    if regional["signals_source_sha256"] != sha(west_path):
        raise ValueError("West and regional market source binding differs")
    values = {**regional["signals"], "West": read(west_path)}
    rates = {}
    for region, rows in values.items():
        for r in rows:
            cutoff = plans[r["quarter"]]["cutoff"]
            retail, housing = r["retail"], r["housing"]
            available = [retail["release_date"], housing["release_date"]]
            if r["cutoff"] != cutoff or max(available) >= cutoff:
                raise ValueError(f"Market signal arrives after the forecast for {region}")
            # Reduced sensitivities for imperfect market proxies. Each rate is
            # applied just to its spending category as a transitory deviation.
            signals = (float(housing["monthly_pct"]), float(retail["auto"]["three_month_pct"]),
                       float(retail["recreation"]["three_month_pct"]))
            rates[region, r["quarter"]] = ([np.clip(x, -20, 20) / 100 for x in signals], available)
    return rates


def predict(source, plans, starts, prices, actual, vintages, rates):
    references = {(tuple(r["group"]), r["quarter"]): r
                  for r in read(source / "seasonal-plan.json")}
    gated = gated_references({g: {q: r for q, r in series.items() if r["coverage"] == "ordinary"}
                             for g, series in actual.items()}, prices, plans, references)
    forecasts, origins = [], []
    state = {}
    level_gap = defaultdict(float)
    limited_offsets = defaultdict(float)
    previous_totals = {}
    for q, plan in plans.items():
        latest_price = plan["prices"][-1][1][0]
        window = [r for r in vintages if r[1] < q and r[2] < plan["cutoff"]]
        shapes = seasonal_fit(window, starts) if window else {}
        season = int(q[-1]) - 1
        for g in starts:
            row = actual[g][q]
            basket = gated[g, q][1]
            total = sum(basket)
            cpi_total = sum(references[g, q]["cpi"])
            own = sorted((r for r in window if r[0] == g), key=lambda r: r[1])
            same = [r for r in own if r[1][-1] == q[-1]]
            prior = state.get(g, log(cpi_total / latest_price))
            if own:
                shape = shapes[g]
                target = median(v - shape[int(h[-1])-1] for _, h, _, v in own[-6:])
                # Adjust the real level gradually when published information
                # differs. The next forecast inherits this level state.
                prior += 0.25 * (target - prior)
                seasonal = exp(shape[season] - shape[3])
                seasonal_amount = cpi_total * seasonal
                adjusted = exp(prior + shape[season]) * latest_price
            else:
                seasonal_amount = adjusted = total
            state[g] = prior
            if own:
                # Estimate a persistent gap in real dollars relative to the model
                # available for those past quarters. Keep the seasonal deviations.
                gaps = [exp(v) - sum(gated[g, h][1]) / plans[h]["prices"][-1][1][0]
                        for _, h, _, v in own[-8:]]
                gap = median(gaps)
                level_gap[g] += (gap - level_gap[g]) / 8
                base_change = total - previous_totals[g]
                margin = abs(base_change) * .25
                proposed = .25 * (gap * latest_price - limited_offsets[g])
                limited_offsets[g] += float(np.clip(proposed, -margin, margin))
            previous_totals[g] = total
            retained_shape_level = max(total + latest_price * level_gap[g], 0)
            sign_preserving_level = total + limited_offsets[g]
            (housing, vehicles, recreation), known = rates.get((g[0], q), ([0, 0, 0], []))
            shock = float((basket[0] * .10 * housing + basket[3] * .50 * vehicles
                           + basket[6] * .25 * recreation) / total)
            forecasts.append({
                "region": g[0], "age_group": g[1], "quarter": q, "coverage": row["coverage"],
                "actual": float(row["bls_median"]) if row["bls_median"] else None,
                "bls_q25": float(row["bls_p25"]) if row["bls_p25"] else None,
                "bls_q75": float(row["bls_p75"]) if row["bls_p75"] else None,
                "original": float(row["seasonal_gemma_median"]), "gated": total,
                "same_quarter": exp(same[-1][3]) * latest_price if same else total,
                "season": seasonal_amount, "season_level": adjusted, "season_level_market": adjusted * (1 + shock),
                "retained_shape_level": retained_shape_level,
                "retained_shape_level_market": retained_shape_level * (1 + shock),
                "sign_preserving_level": sign_preserving_level,
            })
            origins.append({
                "region": g[0], "age_group": g[1], "quarter": q, "cutoff": plan["cutoff"],
                "ce_quarters": len(own), "latest_ce_quarter": own[-1][1] if own else "",
                "latest_ce_publication": max(r[2] for r in own) if own else "",
                "max_pooled_ce_publication": max(r[2] for r in window) if window else "",
                "latest_cpi_month": plan["prices"][-1][0],
                "market_publications": " / ".join(known), "market_adjustment_pct": round(100*shock, 4),
                "retained_shape_level_gap_real": round(level_gap[g], 6),
                "sign_preserving_level_offset": round(limited_offsets[g], 2),
            })
    if len(forecasts) != 192:
        raise ValueError("Incomplete paths for eight cohorts")
    return forecasts, origins


def peaks(values, sign):
    return {i for i in range(1, len(values)-1) if sign * values[i-1] < sign * values[i] > sign * values[i+1]}


LARGE_USD = 2000

def summary(scope, method, rows):
    actual = [r["bls_change"] for r in rows]
    forecasts = [r["estimated_change"] for r in rows]
    directions = [(a > 0 and f > 0) or (a < 0 and f < 0) or a == f == 0
                  for a, f in zip(actual, forecasts, strict=True)]
    large = [i for i, x in enumerate(actual) if abs(x) >= LARGE_USD]
    return {"scope": scope, "method": method, "group_quarters": len(rows),
            "actual_median_absolute_change_usd": round(median(abs(x) for x in actual), 2),
            "forecast_median_absolute_change_usd": round(median(abs(x) for x in forecasts), 2),
            "actual_change_sd_usd": round(pstdev(actual), 2), "forecast_change_sd_usd": round(pstdev(forecasts), 2),
            "change_mae_usd": round(mean(abs(a - f) for a, f in zip(actual, forecasts, strict=True)), 2),
            "direction_hits": sum(directions),
            "decline_hits": sum(d for a, d in zip(actual, directions, strict=True) if a < 0),
            "actual_declines": sum(a < 0 for a in actual), "actual_large_moves": len(large),
            "large_moves_right_direction_and_half_size": sum(directions[i] and abs(forecasts[i]) >= .5 * abs(actual[i])
                                                              for i in large)}


def evaluate(paths, method, controls, start):
    changes, levels, groups = [], [], []
    exact_peak, observed_peak, exact_trough, observed_trough = 0, 0, 0, 0
    early, late, unmatched = 0, 0, 0
    for g, series in paths.items():
        window = [r for r in series if start <= r["quarter"] <= END]
        values, estimates = [[r[key] for r in window] for key in ("actual", method)]
        p, t = peaks(values, 1), peaks(values, -1)
        pp, tt = peaks(estimates, 1), peaks(estimates, -1)
        exact_peak += len(p & pp)
        exact_trough += len(t & tt)
        observed_peak += len(p)
        observed_trough += len(t)
        # Match exact peaks first. Remaining +/-1 assignments are one-to-one.
        remaining = pp - p
        for i in sorted(p - pp):
            nearby = sorted(j for j in remaining if abs(j-i) == 1)
            if nearby:
                j = nearby[0]
                remaining.remove(j)
                early += j < i
                late += j > i
            else:
                unmatched += 1
        for before, after in zip(series, series[1:]):
            q = after["quarter"]
            if not start <= q <= END:
                continue
            changes.append({
                "region": g[0], "age_group": g[1], "quarter": q, "method": method,
                "bls_change": after["actual"] - before["actual"],
                "estimated_change": after[method] - before[method],
                "control": (g, q) in controls,
            })
        levels.extend((a, f) for a, f in zip(values, estimates, strict=True))
        groups.append((g, values, estimates))
    a, b = np.asarray(levels).T
    s = summary("all", method, changes)
    centered = [(np.array(x)-np.mean(x), np.array(y)-np.mean(y)) for _, x, y in groups]
    ca, cb = [np.concatenate([pair[i] for pair in centered]) for i in (0, 1)]
    within = np.corrcoef(ca, cb)[0, 1]
    dd = np.array([(r["bls_change"], r["estimated_change"]) for r in changes]).T
    corr = np.corrcoef(dd)[0, 1]
    control = [r for r in changes if r["control"]]
    return {
        "window_start": start, **s, "level_mae": round(float(np.mean(abs(b-a))), 2),
        "level_bias": round(float(np.mean(b-a)), 2), "within_group_corr": round(float(within), 4),
        "change_corr": round(float(corr), 4), "same_quarter_peaks": exact_peak, "actual_peaks": observed_peak,
        "same_quarter_troughs": exact_trough, "actual_troughs": observed_trough,
        "peaks_early_one": early, "peaks_late_one": late, "peaks_unmatched": unmatched,
        "control_mae": round(float(np.mean([abs(r["estimated_change"] - r["bls_change"]) for r in control])), 2)
        if control else None,
    }, changes


def figures(paths, out, candidate):
    for change in (False, True):
        fig, axes = plt.subplots(4, 2, figsize=(13, 10))
        for (group_key, series), ax in zip(paths.items(), axes.flat, strict=True):
            if change:
                data = [r for r in series if "2022 Q4" <= r["quarter"] <= END]
                plotted = data[1:]
            else:
                data = [r for r in series if "2021 Q1" <= r["quarter"] <= END]
                plotted = data
            x = np.arange(len(plotted))
            if not change:
                ax.fill_between(x, [r["bls_q25"] for r in plotted], [r["bls_q75"] for r in plotted],
                                color="#486587", alpha=.12, label="BLS middle 50%")
            for method, name, color, style in (
                ("actual", "BLS CE", "#163854", "-"),
                ("original", NAMES["original"], "#9099a3", "--"),
                (candidate, NAMES[candidate], "#0b847a", "-"),
            ):
                values = np.asarray([r[method] for r in data])
                ax.plot(x, np.diff(values) if change else values, color=color, linestyle=style,
                        label=name, marker="o" if method == "actual" else None, markersize=2.8, linewidth=1.8)
            if change:
                ax.axhline(0, color="#abb3bc", linewidth=.7)
            ticks = [0, *[i for i, r in enumerate(plotted)
                          if 0 < i < len(x)-2 and r["quarter"].endswith(" Q1")], len(x)-1]
            ax.set_xticks(ticks, [plotted[i]["quarter"].replace("20", "'", 1) for i in ticks], fontsize=8)
            ax.set_title(f"{group_key[0]} · ages {group_key[1]}", loc="left", fontsize=11, weight="bold")
            ax.grid(axis="y", alpha=.22)
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v/1000:g}k"))
            ax.spines[["top", "right"]].set_visible(False)
        title = "Quarter-to-quarter change in group median (USD)" if change else "Quarterly median household spending (USD)"
        fig.suptitle(title, x=.075, y=.98, ha="left", fontsize=18, weight="bold")
        handles, labels = axes.flat[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(.069, .945), ncol=len(labels), frameon=False)
        fig.subplots_adjust(left=.075, right=.98, top=.875, bottom=.07, hspace=.48, wspace=.22)
        fig.savefig(out / ("eight-group-quarterly-changes.png" if change else "eight-group-spending-paths.png"),
                    dpi=155, facecolor="white")
        plt.close(fig)


def main(source, cases, signals, out):
    profiles, starts, plans = setup()
    survey = source / "quarterly-distributions.csv"
    actual = inputs(survey)
    prices = {r["period"]: r for r in read(MARKET)["all_items"]["observations"] if r["date"]}
    vintages = published(actual, prices)
    regional, west = signals / "regional-source-data.json", signals / "signal-inputs.json"
    rates = market_rates(regional, west, plans)
    paths_raw, origins = predict(source, plans, starts, prices, actual, vintages, rates)
    if any(r["latest_ce_publication"] >= r["cutoff"] or r["max_pooled_ce_publication"] >= r["cutoff"] for r in origins):
        raise ValueError("CE data used before release")
    control = {(group(r), r["quarter"]) for r in csv_rows(cases) if "good" in r["selection"]}
    cases_set = {(group(r), r["quarter"]) for r in csv_rows(cases)}
    paths = {g: [r for r in paths_raw if group(r) == g] for g in starts}
    for path in paths.values():
        for before, after in zip(path, path[1:]):
            chosen = after["sign_preserving_level"] - before["sign_preserving_level"]
            base = after["gated"] - before["gated"]
            if np.sign(chosen) != np.sign(base) or abs(chosen-base) > .25*abs(base) + 1e-8:
                raise ValueError("The level correction changed the seasonal direction or exceeded its margin")
    metrics, case_output = [], []
    for start in (START, "2024 Q4"):
        for method in METHODS:
            result, changes = evaluate(paths, method, control, start)
            metrics.append(result)
            if start == START:
                case_output.extend(r for r in changes if (group(r), r["quarter"]) in cases_set)
            print(result)
    out.mkdir()
    csv_output(out / "path-forecasts.csv", paths_raw)
    csv_output(out / "input-cutoffs.csv", origins)
    csv_output(out / "path-metrics.csv", metrics)
    csv_output(out / "selected-case-changes.csv", case_output)
    candidate = "sign_preserving_level"
    figures(paths, out, candidate)
    write(out / "receipt.json", {
        "candidate_in_charts": candidate, "candidate_chart_selection": "bounded level correction preserving seasonal direction",
        "source_sha256": {str(p.resolve()): sha(p) for p in (survey, source / "seasonal-plan.json", cases, regional, west, MARKET)},
        "forecasts": len(paths_raw), "groups": len(starts), "source_profiles": len(profiles), "new_model_calls": 0,
        "scope": "cohort-level retrospective forecast. CE release cutoff enforced; 2025 Q3/Q4 excluded from scoring.",
        "outputs": {p.name: sha(p) for p in out.iterdir()},
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "cases", "signals", "out"):
        parser.add_argument(name, type=Path)
    main(**vars(parser.parse_args()))
