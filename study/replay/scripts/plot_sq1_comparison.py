"""Reproduce the combined SQ1 figure from the two archived series in the paper source."""
import argparse
from collections.abc import Iterable
import csv
from hashlib import sha256
import json
from math import ceil, floor, isfinite
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")

from matplotlib import font_manager, pyplot as plt
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

REGIONS = ("Northeast", "Midwest", "South", "West")
AGES = ("45-54", "65+")
REPLAY_QUARTERS = tuple(
    f"{year} Q{quarter}"
    for year in range(2021, 2026)
    for quarter in range(1, (2 if year == 2025 else 4) + 1)
)
SCORE_QUARTERS = REPLAY_QUARTERS[8:]
SOURCE_FILES = {
    "sq1-calibrated-replay.csv": "b21191f2918c33308096a7c994cec0d1592ac6db9115e8044ab26d063884821f",
    "sq1-benchmark-data.csv": "2e350351bc8806d0f9e536ed067269498b11c40d475a18eeea18140f29975640",
}
RESULTS = {"replay": (14.61, 51), "gemma": (15.99, 47), "cpi": (15.99, 48), "ridge": (12.36, 50)}
BLACK = "#142530"
BLUE = "#19649b"
BAND = "#d4e6f4"
PURPLE = "#674392"
ORANGE = "#a45311"
GREEN = "#247455"
STYLE = {
    "bls": {"color": BLACK, "linewidth": 1.45, "marker": "o", "markersize": 2.8},
    "replay": {"color": BLUE, "linewidth": 1.7},
    "ridge": {"color": GREEN, "linewidth": 1.35, "linestyle": "-."},
    "gemma": {"color": PURPLE, "linewidth": 1.5, "linestyle": (0, (4, 2))},
    "cpi": {"color": ORANGE, "linestyle": "none", "marker": "s",
            "markersize": 3.1, "markerfacecolor": "none", "markeredgewidth": 0.85},
}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read_cells(data_dir, name, age_col, quarters):
    path = data_dir / name
    assert digest(path) == SOURCE_FILES[name], name
    with path.open(newline="", encoding="utf-8-sig") as source:
        rows = list(csv.DictReader(source))
    cells = {(row["region"], row[age_col], row["quarter"]): row for row in rows}
    expected = {(region, age, quarter) for region in REGIONS for age in AGES for quarter in quarters}
    assert len(rows) == len(expected) and cells.keys() == expected, name
    return cells


def sign(number):
    return (number > 0) - (number < 0)


def scored_series(replay, benchmark):
    panels = {}
    relative_errors = {method: [] for method in RESULTS}
    directions = dict.fromkeys(RESULTS, 0)
    for region in REGIONS:
        for age in AGES:
            keys = [(region, age, quarter) for quarter in SCORE_QUARTERS]
            raw = [benchmark[key] for key in keys]
            fitted = [replay[key] for key in keys]
            observed = [float(row["bls_median_usd"]) for row in raw]
            assert observed == [float(row["bls_median"]) for row in fitted]
            panel = {
                "bls": observed,
                "replay": [float(row["llm_median"]) for row in fitted],
                "p25": [float(row["llm_p25"]) for row in fitted],
                "p75": [float(row["llm_p75"]) for row in fitted],
            }
            for method in ("gemma", "cpi", "ridge"):
                panel[method] = [float(row[f"{method}_median_usd"]) for row in raw]
            assert panel["gemma"] == panel["cpi"]
            assert all(isfinite(value) and value > 0 for series in panel.values() for value in series)
            assert all(lo <= center <= hi for lo, center, hi in
                       zip(panel["p25"], panel["replay"], panel["p75"], strict=True))
            previous_key = (region, age, "2022 Q4")
            replay_previous = [float(replay[previous_key]["llm_median"]), *panel["replay"][:-1]]
            observed_previous = [float(replay[previous_key]["bls_median"]), *observed[:-1]]
            actual_changes = [float(row["bls_change_usd"]) for row in raw]
            assert all(abs(level - prior - change) < 0.011 for level, prior, change in
                       zip(observed, observed_previous, actual_changes, strict=True))
            for method in RESULTS:
                relative_errors[method].append(
                    sum(abs(pred - obs) for pred, obs in zip(panel[method], observed, strict=True)) / sum(observed)
                )
                changes: Iterable[float]
                if method == "replay":
                    changes = [level - prior for level, prior in zip(panel[method], replay_previous, strict=True)]
                else:
                    changes = [float(row[f"{method}_change_usd"]) for row in raw]
                directions[method] += sum(sign(pred) == sign(obs)
                                           for pred, obs in zip(changes, actual_changes, strict=True))
            panels[region, age] = panel

    scores = {method: {"scaled_error_pct": 100 * mean(errors), "directions_correct": directions[method]}
              for method, errors in relative_errors.items()}
    for method, score in scores.items():
        assert (round(score["scaled_error_pct"], 2), score["directions_correct"]) == RESULTS[method], method
    return panels, scores


def draw(panels, output):
    plt.rcParams.update({
        "font.family": font_manager.FontProperties(fname=font_manager.findfont("Arial")).get_name(),
        "font.size": 10.2, "pdf.fonttype": 42, "axes.spines.top": False,
        "axes.spines.right": False, "axes.edgecolor": "#91a1ae", "axes.linewidth": 0.65,
        "xtick.color": BLACK, "ytick.color": BLACK, "text.color": BLACK,
        "axes.labelcolor": BLACK, "axes.titlecolor": BLACK,
    })
    fig, axes = plt.subplots(2, 4, figsize=(8.75, 4.20), sharex=True, sharey="row")
    fig.subplots_adjust(left=0.123, right=0.993, bottom=0.10, top=0.815, wspace=0.14, hspace=0.19)
    ticks = range(len(SCORE_QUARTERS))
    bounds = {}
    for row, age in enumerate(AGES):
        all_values = [value / 1000 for region in REGIONS for values in panels[region, age].values() for value in values]
        lo = floor(min(all_values) - 0.25)
        hi = ceil(max(all_values) + 0.25)
        bounds[age] = [lo, hi]
        for col, region in enumerate(REGIONS):
            ax = axes[row, col]
            values = {name: [value / 1000 for value in series] for name, series in panels[region, age].items()}
            ax.fill_between(ticks, values["p25"], values["p75"], color=BAND, linewidth=0, zorder=1)
            for order, name in enumerate(("ridge", "cpi", "replay", "bls"), start=3):
                ax.plot(ticks, values[name], zorder=order, **STYLE[name])
            ax.set_xlim(-0.20, len(SCORE_QUARTERS) - 0.80)
            ax.set_ylim(lo, hi)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
            ax.set_xticks([0, 4, 8], ["2023", "2024", "2025"])
            ax.tick_params(axis="both", length=2.4, width=0.65, pad=2.7, labelsize=9.6)
            ax.tick_params(axis="y", labelleft=col == 0, left=col == 0)
            ax.grid(axis="y", color="#a8b6c3", linewidth=0.5, alpha=0.51)
            ax.set_axisbelow(True)
            if row == 0:
                ax.set_title(region, weight="bold", fontsize=11.0, pad=5.7)
        pos = axes[row, 0].get_position()
        label = ("(a) Ages 45–54", "(b) Ages 65+")[row]
        fig.text(0.062, (pos.y0 + pos.y1) / 2, label, va="center", ha="center", rotation=90,
                 fontsize=10.8, weight="bold")
    fig.supylabel("Quarterly spending (thousands of USD per consumer unit)", x=0.015, fontsize=10.7)
    replay_key = (Patch(facecolor=BAND, edgecolor="none"), Line2D([], [], **STYLE["replay"]))
    legend = fig.legend(
        [Line2D([], [], **STYLE["bls"]), replay_key,
         Line2D([], [], **STYLE["cpi"]), Line2D([], [], **STYLE["ridge"])],
        ["BLS (observed)", "LLM", "CPI basket", "Seasonal ridge"],
        handler_map={tuple: HandlerTuple(ndivide=1)}, loc="upper center", bbox_to_anchor=(0.5, 0.983),
        ncol=4, frameon=False, columnspacing=1.06, handlelength=1.90, fontsize=10.6,
    )
    fig.canvas.draw()
    legend_box = legend.get_window_extent(fig.canvas.get_renderer())
    assert legend_box.x0 >= 0.011 * fig.bbox.width and legend_box.x1 <= 0.989 * fig.bbox.width
    output.mkdir(parents=True, exist_ok=True)
    pdf = output / "sq1-quarterly-comparison.pdf"
    png = output / "sq1-quarterly-comparison.png"
    fig.savefig(pdf, metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(png, dpi=330)
    plt.close(fig)
    return bounds, {path.name: digest(path) for path in (pdf, png)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    replay = read_cells(args.data_dir, "sq1-calibrated-replay.csv", "age_group", REPLAY_QUARTERS)
    benchmark = read_cells(args.data_dir, "sq1-benchmark-data.csv", "age", SCORE_QUARTERS)
    panels, scores = scored_series(replay, benchmark)
    bounds, outputs = draw(panels, args.output_dir)
    record = {
        "source_sha256": SOURCE_FILES, "script_sha256": digest(Path(__file__)),
        "calibrated_source_cells": len(replay), "plotted_cells_per_method": len(benchmark),
        "same_bls_medians": len(benchmark), "raw_gemma_cpi_equal_medians": len(benchmark),
        "plot_period": [SCORE_QUARTERS[0], SCORE_QUARTERS[-1]],
        "vertical_ranges_thousands_usd": bounds,
        "iqr_source": "Calibrated replay p25 and p75", "scores": scores,
        "font": font_manager.findfont("Arial"), "matplotlib": matplotlib.__version__,
        "output_sha256": outputs,
    }
    (args.output_dir / "figure-verification.json").write_text(
        json.dumps(record, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(record, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
