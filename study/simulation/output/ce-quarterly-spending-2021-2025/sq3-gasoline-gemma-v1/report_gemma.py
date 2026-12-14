"""Summarize the paired SQ3 market paths from a completed model-driven run."""

import math

from run_elasticity import AGING, FIXED, write_rows
import matplotlib.pyplot as plt


SERIES = {
    "retail_usd_per_gal": "Retail price (USD/gal)",
    "household_gallons_billion": "Household use (billion gal)",
    "gasoline_spending_usd_per_cu": "Spending (USD/consumer unit)",
}


def summarize(out, rows, pilot):
    index = {(r["quarter"], r["scenario"], r["feedback"]): r for r in rows}
    quarters = sorted({r["quarter"] for r in rows})
    paired_rows, annual = [], []
    for feedback in (0, 1):
        paired = []
        for quarter in quarters:
            fixed, aging = (index[quarter, mix, feedback] for mix in (FIXED, AGING))
            paired.append({"quarter": quarter, "feedback": feedback, "days": fixed["days"],
                           **{key: aging[key] - fixed[key] for key in SERIES}})
        paired_rows.extend(paired)
        if not pilot:
            last_year = [row for row in paired if row["quarter"].startswith("2030")]
            assert len(last_year) == 4 and sum(r["days"] for r in last_year) == 365
            annual.append({
                "feedback": feedback, "year": 2030,
                "price_gap_cents_per_gallon": math.fsum(
                    100*r["retail_usd_per_gal"]*r["days"]/365 for r in last_year),
                "household_volume_gap_billion_gal": math.fsum(r["household_gallons_billion"] for r in last_year),
                "spend_gap_usd_per_cu": math.fsum(r["gasoline_spending_usd_per_cu"] for r in last_year),
            })
    write_rows(out / "quarterly-paired-gaps.csv", paired_rows)
    files = ["quarterly-paired-gaps.csv"]
    flags = [r for r in rows if r["historical_stock_position"] != "within"]
    if flags:
        write_rows(out / "historical-range-flags.csv", flags)
        files.append("historical-range-flags.csv")
    if annual:
        write_rows(out / "2030-comparison.csv", annual)
        files.append("2030-comparison.csv")
    files.extend(draw(out, index, quarters, pilot))
    return files


def draw(out, index, quarters, pilot):
    plt.rcParams.update({"font.family": "Arial", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "legend.frameon": False, "pdf.fonttype": 42})
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True)
    x = list(range(len(quarters)))
    reference = [index[q, FIXED, 0] for q in quarters]
    for ax, (key, label) in zip(axes.flat, [("stock_end", "Gasoline stocks (billion gal)"), *SERIES.items()]):
        if key == "stock_end":
            ax.fill_between(x, [r["historical_min"] for r in reference],
                            [r["historical_max"] for r in reference], color="#E4E7EB",
                            label="EIA historical same-quarter range")
        entries = [(FIXED, "#626D7A", "Fixed age mix"), (AGING, "#176996", "+10 pp by 2030")]
        for mix, color, legend in entries:
            for feedback, style in [(0, "--"), (1, "-")]:
                selected = [index[q, mix, feedback] for q in quarters]
                series = [r[key] for r in selected]
                ax.plot(x, series, style, lw=1.8, color=color,
                        label=legend + (" · feedback" if feedback else " · external price"))
                if key == "stock_end":
                    flagged = [i for i, r in enumerate(selected) if r["historical_stock_position"] != "within"]
                    ax.scatter(flagged, [series[i] for i in flagged], facecolors="white",
                               edgecolors=color, zorder=5, s=30)
        ax.set_ylabel(label)
        ax.grid(axis="y", alpha=.2)
    positions = x if pilot else [0, 3, 7, 11, 15, 19]
    for ax in axes[-1, :]:
        ax.set_xticks(positions, [quarters[i] for i in positions])
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, loc="upper center", bbox_to_anchor=(.5, .943))
    fig.suptitle("SQ3 · " + ("Gemma loop pilot (4 of 500 households)" if pilot else "Gemma 4:12B household decisions"))
    fig.subplots_adjust(top=.81, hspace=.22, wspace=.27)
    files = ["sq3-gemma-market.png", "sq3-gemma-market.pdf"]
    for filename in files:
        fig.savefig(out / filename, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return files
