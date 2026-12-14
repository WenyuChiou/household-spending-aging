"""Report the range across completed, paired Gemma price-income paths."""

import numpy as np
from matplotlib.ticker import FuncFormatter

from project_spending_fan import SCENARIOS, SCENARIO_LABELS
from report_sq2 import plt, write_rows, YEARS
from prepare_joint_paths import QUARTERS
from run_sq2 import sha, sq1


PUBLICATION_STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 12,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 1.6,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "figure.facecolor": "white",
}


def aggregate(out, paths, groups, starts, prices, age_weights, region_weights, verify):
    absolute = {}
    calls, adjusted, scaled, house_paths = 0, 0, 0, 0
    for member, driver in paths.items():
        means_by_age = {age: np.zeros((len(QUARTERS), 8)) for age in region_weights}
        for (region, age), entries in groups.items():
            local = []
            for person, _ in entries:
                ident = person["sample_id"]
                rows = verify(member, ident, starts[ident], out, driver, prices)
                assert tuple(row["quarter"] for row in rows) == QUARTERS
                local.append(np.asarray([row["nominal_usd"] for row in rows]))
                calls += sum(row["attempts"] for row in rows)
                adjusted += sum(any(row["adjustment_pct"]) for row in rows)
                scaled += sum(row["scaled"] for row in rows)
                house_paths += 1
            means_by_age[age] += np.mean(local, axis=0)*region_weights[age][region]
        for scenario in SCENARIOS:
            absolute[member, scenario] = np.stack([
                sum(weight*means_by_age[age][i] for age, weight in age_weights[scenario, int(quarter[:4])].items())
                for i, quarter in enumerate(QUARTERS)])
    return absolute, dict(inference_calls=calls, adjusted_quarters=adjusted, scaled_quarters=scaled,
                          verified_household_paths=house_paths)


def output_rows(absolute, members, periods, date_key):
    totals, details, bounds = [], [], []
    for scenario in SCENARIOS:
        amounts = np.stack([absolute[member, scenario] for member in members])
        pairs = np.stack([absolute[member, SCENARIOS[0]] for member in members])
        difference = amounts-pairs
        scenario_total, paired_total = amounts.sum(axis=2), pairs.sum(axis=2)
        delta_total = difference.sum(axis=2)
        assert scenario_total.shape == (len(members), len(periods))
        assert np.allclose(delta_total, scenario_total-paired_total)
        if scenario == SCENARIOS[0]:
            assert not delta_total.any()
        for j, period in enumerate(periods):
            period_key = {date_key: period}
            bounds.append(dict(scenario=scenario, **period_key, spending_cbo=scenario_total[0, j],
                               spending_low=scenario_total[:, j].min(), spending_high=scenario_total[:, j].max(),
                               paired_difference_cbo=delta_total[0, j], paired_difference_low=delta_total[:, j].min(),
                               paired_difference_high=delta_total[:, j].max()))
            for i, member in enumerate(members):
                keys = dict(member=member, scenario=scenario, **period_key)
                totals.append(dict(**keys, spending_usd=scenario_total[i, j],
                                   paired_base_usd=paired_total[i, j], paired_difference_usd=delta_total[i, j]))
                details.extend(dict(**keys, category=category, spending_usd=amounts[i, j, k],
                                    paired_difference_usd=difference[i, j, k]) for k, category in enumerate(sq1.KEYS))
    return totals, details, bounds


def draw(out, bounds, *, model_label=None, limits=None, stem="sq2-gemma-paired-spending"):
    # Adapt the figures4papers trend palette and use a dedicated legend area.
    colors = ("#4D4D4D", "#0F4D92", "#42949E", "#B64342")
    markers = (None, "o", "s", "^")
    labels = (SCENARIO_LABELS[0], *(f"65+ share {label}" for label in SCENARIO_LABELS[1:]))
    panels = (
        ("spending", "a  Quarterly spending", "Nominal US$ per consumer unit"),
        ("paired_difference", "b  Difference from fixed age mix", "Nominal US$ per consumer unit"),
    )
    series = [[row for row in bounds if row["scenario"] == scenario] for scenario in SCENARIOS]
    assert all(tuple(row["quarter"] for row in group) == QUARTERS for group in series)
    quarters = np.arange(len(QUARTERS))
    with plt.rc_context(PUBLICATION_STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(11.75, 4.75))
        fig.subplots_adjust(left=.095, right=.975, bottom=.12, top=.71, wspace=.30)
        for ax, (prefix, title, unit) in zip(axes, panels, strict=True):
            for index, (group, label, color, marker) in enumerate(zip(series, labels, colors, markers, strict=True)):
                center = [row[f"{prefix}_cbo"] for row in group]
                low = [row[f"{prefix}_low"] for row in group]
                high = [row[f"{prefix}_high"] for row in group]
                if index == 0 and prefix == "paired_difference":
                    assert not any((*low, *center, *high))
                    ax.axhline(0, color=color, linestyle="--", linewidth=1.35, zorder=2)
                    continue
                ax.fill_between(quarters, low, high, color=color, alpha=.13, linewidth=0, zorder=1)
                ax.plot(quarters, center, color=color, linewidth=2, marker=marker, markersize=3.1,
                        linestyle="--" if index == 0 else "-", label=label, zorder=3)
            ax.set_title(title, loc="left", fontsize=13, fontweight="bold", pad=10)
            ax.set_ylabel(unit, labelpad=9)
            ax.set_xticks(quarters[::4], [str(y) for y in YEARS])
            ax.set_xticks(quarters, minor=True)
            ax.set_xlim(-.35, len(QUARTERS) - .65)
            ax.tick_params(axis="both", which="major", length=5, width=1.3, pad=5)
            ax.tick_params(axis="x", which="minor", length=2.5, width=.8)
            ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{'−' if value < 0 else ''}${abs(value):,.0f}"))
            ax.grid(axis="y", color="#E5E5E5", linewidth=.65)
            ax.set_axisbelow(True)
            if limits is not None:
                ax.set_ylim(*limits[prefix])
        guide = fig.add_axes((.095, .786, .88, .185))
        guide.set_axis_off()
        if model_label:
            guide.text(0, 1, model_label, va="top", fontsize=18, fontweight="bold")
        handles, legend_labels = axes[0].get_legend_handles_labels()
        guide.legend(handles, legend_labels, loc="center left", bbox_to_anchor=(0, .48),
                     ncols=4, borderaxespad=0, borderpad=0, handlelength=2.1, columnspacing=1.7,
                     fontsize=10.5)
        guide.text(0, .02, "Lines show the central path. Bands span five price and income paths.",
                   va="bottom", fontsize=10, color="#4D4D4D")
        for ext in ("png", "pdf"):
            fig.savefig(out / f"{stem}.{ext}", dpi=300)
        plt.close(fig)


def summarize(out, paths, groups, starts, prices, age_weights, region_weights, verify):
    members = list(paths)
    assert members[0] == "cbo" and len(members) == 5
    accepted = sq1.read(out / "simulation-completion.json")
    absolute, counts = aggregate(out, paths, groups, starts, prices, age_weights, region_weights, verify)
    assert counts["inference_calls"] == accepted["inference_calls"]
    assert counts["verified_household_paths"] == accepted["verified_household_paths"] == 2500
    q_totals, q_categories, q_bounds = output_rows(absolute, members, QUARTERS, "quarter")
    assert (len(q_totals), len(q_categories), len(q_bounds)) == (400, 3200, 80)
    annual = {key: amounts.reshape(len(YEARS), 4, 8).sum(axis=1) for key, amounts in absolute.items()}
    totals, categories, bounds = output_rows(annual, members, YEARS, "year")
    assert (len(totals), len(categories), len(bounds)) == (100, 800, 20)
    report = out / "report"
    report.mkdir()
    write_rows(report / "quarterly-paired-path-totals.csv", q_totals)
    write_rows(report / "quarterly-paired-category-totals.csv", q_categories)
    write_rows(report / "quarterly-scenario-envelope.csv", q_bounds)
    write_rows(report / "paired-path-totals.csv", totals)
    write_rows(report / "paired-category-totals.csv", categories)
    write_rows(report / "annual-scenario-envelope.csv", bounds)
    draw(report, q_bounds, model_label="Gemma 4 12B")
    receipt = dict(counts, members=members, range="min and max across five deterministic scenarios",
                   quarterly_forecast_points=len(QUARTERS), figure_frequency="quarterly",
                   model=sq1.MODEL, ce_2026_holdout_read=False,
                   completion_sha256=sha(out / "simulation-completion.json"),
                   output_sha256={p.name: sha(p) for p in sorted(report.iterdir())})
    sq1.write(report / "receipt.json", receipt)
    print("Verified and rendered", receipt, [row for row in bounds if row["year"] == 2030], flush=True)
