"""Plot the original historical validation from the archived group-quarter data."""
from argparse import ArgumentParser
import csv
import json
from math import ceil, floor
from pathlib import Path
from statistics import mean

from plot_sq1_comparison import (
    AGES, BAND, BLACK, BLUE, REGIONS, RESULTS, SCORE_QUARTERS, STYLE, digest,
    font_manager, matplotlib, plt, read_cells, sign,
)
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

ORIGINAL = {"gemma": "LLM (Gemma)", "cpi": "CPI basket", "ridge": "Seasonal ridge"}
IQR_SHA = "dc8c45d532ab8dbe633ab52355b035f5fd02dc46f9625a1752d608ec9d61af74"
CURVES = {**STYLE, "gemma": {"color": BLUE, "linewidth": 1.65}}


def read_original(data):
    rows = read_cells(data, "sq1-benchmark-data.csv", "age", SCORE_QUARTERS)
    archived = data / "sq1-archived-gemma-iqr.csv"
    assert digest(archived) == IQR_SHA
    with archived.open(encoding="utf-8-sig", newline="") as source:
        archive_rows = list(csv.DictReader(source))
    iqr = {(row["region"], row["age"], row["quarter"]): row for row in archive_rows}
    assert len(archive_rows) == len(rows) == 80 and iqr.keys() == rows.keys()
    panels = {}
    errors = {method: [] for method in ORIGINAL}
    directions = dict.fromkeys(ORIGINAL, 0)
    nonzero = 0
    for region in REGIONS:
        for age in AGES:
            panel = {label: [] for label in ("bls", *ORIGINAL, "p25", "p75")}
            for quarter in SCORE_QUARTERS:
                key = region, age, quarter
                row, raw = rows[key], iqr[key]
                actual = float(row["bls_median_usd"])
                llm = float(row["gemma_median_usd"])
                lower, upper = [float(raw[f"gemma_p{p}_usd"]) for p in (25, 75)]
                assert (actual, llm, lower, upper) == (
                    float(raw["bls_usd"]), float(raw["gemma_usd"]),
                    float(row["gemma_p25_usd"]), float(row["gemma_p75_usd"]),
                )
                assert int(raw["simulated_profiles"]) == 25 and round(lower, 2) <= round(llm, 2) <= round(upper, 2)
                assert llm == float(row["cpi_median_usd"])
                nonzero += int(upper > lower)
                for label, value in (("bls", actual), ("p25", lower), ("p75", upper)):
                    panel[label].append(value)
                for method in ORIGINAL:
                    panel[method].append(float(row[f"{method}_median_usd"]))
                    directions[method] += int(sign(float(row[f"{method}_change_usd"])) ==
                                              sign(float(row["bls_change_usd"])))
            for method in ORIGINAL:
                differences = (abs(x-y) for x,y in zip(panel[method], panel["bls"], strict=True))
                errors[method].append(sum(differences) / sum(panel["bls"]))
            panels[region, age] = panel
    assert nonzero == 2
    scores = {method: (round(100 * mean(errors[method]), 2), directions[method]) for method in ORIGINAL}
    assert scores == {method: RESULTS[method] for method in ORIGINAL}
    return panels, scores, nonzero, {name: digest(data / name) for name in (
        "sq1-benchmark-data.csv", "sq1-archived-gemma-iqr.csv",
    )}


def draw(panels, output):
    arial = font_manager.findfont("Arial", fallback_to_default=False)
    plt.rcParams.update({
        "font.family": font_manager.FontProperties(fname=arial).get_name(), "font.size": 10.2,
        "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#91a1ae", "axes.linewidth": 0.65,
        "xtick.color": BLACK, "ytick.color": BLACK, "axes.labelcolor": BLACK, "axes.titlecolor": BLACK,
    })
    fig, axes = plt.subplots(2, 4, figsize=(8.75, 4.20), sharex=True, sharey="row")
    fig.subplots_adjust(left=.123, right=.993, bottom=.10, top=.815, wspace=.14, hspace=.19)
    quarters = range(len(SCORE_QUARTERS))
    ranges = {}
    for row, age in enumerate(AGES):
        values = [value / 1000 for region in REGIONS for series in panels[region, age].values() for value in series]
        lo, hi = floor(min(values) - .25), ceil(max(values) + .25)
        ranges[age] = [lo, hi]
        for column, region in enumerate(REGIONS):
            ax = axes[row, column]
            series = {name: [value / 1000 for value in values] for name, values in panels[region, age].items()}
            ax.fill_between(quarters, series["p25"], series["p75"], color=BAND, linewidth=0, zorder=1)
            for order, name in enumerate(("ridge", "gemma", "cpi", "bls"), 3):
                ax.plot(quarters, series[name], zorder=order, **CURVES[name])
            ax.set_xlim(-.20, len(SCORE_QUARTERS) - .80)
            ax.set_ylim(lo, hi)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
            ax.set_xticks([0, 4, 8], ["2023", "2024", "2025"])
            ax.tick_params(axis="both", length=2.4, width=.65, pad=2.7, labelsize=9.6)
            ax.tick_params(axis="y", labelleft=column == 0, left=column == 0)
            ax.grid(axis="y", color="#a8b6c3", linewidth=.5, alpha=.51)
            ax.set_axisbelow(True)
            if row == 0:
                ax.set_title(region, weight="bold", fontsize=11, pad=5.7)
        pos = axes[row, 0].get_position()
        fig.text(.062, (pos.y0 + pos.y1) / 2, ("(a) Ages 45–54", "(b) Ages 65+")[row],
                 va="center", ha="center", rotation=90, fontsize=10.8, weight="bold")
    fig.supylabel("Quarterly spending (thousands of USD per consumer unit)", x=.015, fontsize=10.7)
    llm_key = (Patch(facecolor=BAND, edgecolor="none"), Line2D([], [], **CURVES["gemma"]))
    legend = fig.legend(
        [Line2D([], [], **CURVES["bls"]), llm_key,
         Line2D([], [], **CURVES["cpi"]), Line2D([], [], **CURVES["ridge"])],
        ["BLS (observed)", "LLM (Gemma) + IQR", "CPI basket", "Seasonal ridge"],
        handler_map={tuple: HandlerTuple(ndivide=1)}, loc="upper center", bbox_to_anchor=(.5, .983),
        ncol=4, frameon=False, columnspacing=1.15, handlelength=1.90, fontsize=10.6,
    )
    fig.canvas.draw()
    extent = legend.get_window_extent(fig.canvas.get_renderer())
    assert .011 * fig.bbox.width <= extent.x0 < extent.x1 <= .989 * fig.bbox.width
    pdf = output / "sq1-historical-validation.pdf"
    png = output / "sq1-historical-validation.png"
    fig.savefig(pdf, metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(png, dpi=330)
    plt.close(fig)
    return ranges, arial, {name.name: digest(name) for name in (pdf, png)}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir()
    panels, scores, nonzero, inputs = read_original(args.source)
    bounds, font, hashes = draw(panels, args.output)
    verify = dict(sources=inputs, scores=scores, all_series_cells=80, iqr_nonzero_cells=nonzero,
                  ylimits_thousands=bounds, font=font, matplotlib=matplotlib.__version__, hashes=hashes)
    (args.output / "sq1-verification.json").write_text(json.dumps(verify, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(verify), flush=True)


if __name__ == "__main__":
    main()
