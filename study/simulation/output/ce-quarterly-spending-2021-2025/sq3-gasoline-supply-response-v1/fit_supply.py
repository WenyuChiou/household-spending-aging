"""Estimate lagged U.S. gasoline supply responses from pinned EIA history."""
from collections import defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from bs4 import BeautifulSoup

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PRIOR = ROOT / "sq3-gasoline-dynamic-pilot-v1"
ALIGNMENT = ROOT / "sq3-gasoline-alignment-v1"
BACKTEST = ROOT / "sq3-gasoline-feedback-backtest-v1"
FACT = 0.000042
SERIES = (
    "eia_refiner_blender_net_production_thousand_barrels",
    "eia_imports_thousand_barrels",
    "eia_exports_thousand_barrels",
)
COMPONENTS = ("refinery_blender", "imports", "exports", "net_of_trade")
NET_SIGNS = np.array([1., 1., -1.])
HIGH_UNIT = np.log(1.1)


def hash_file(path):
    return sha256(path.read_bytes()).hexdigest()


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def write_rows(path, rows):
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, ensure_ascii=False)
        stream.write("\n")


def qperiod(label):
    year, quarter = label.split(" Q")
    return int(year) * 4 + int(quarter) - 1


def label_for(q):
    return f"{q // 4} Q{q % 4 + 1}"


def days_in(q):
    import calendar
    year, season = divmod(q, 4)
    return sum(calendar.monthrange(year, 3 * season + month)[1] for month in (1, 2, 3))


def source_history():
    history_path = ALIGNMENT / "national-quarterly.csv"
    source_dir = PRIOR / "sources"
    stock_path = source_dir / "eia-total-gasoline-stocks.html"
    assert hash_file(history_path) == load_json(ALIGNMENT / "receipt.json")["sha256"][history_path.name]
    assert hash_file(stock_path) == load_json(source_dir / "source-receipt.json")["sources"][stock_path.name]["sha256"]
    stocks = {}
    page = BeautifulSoup(stock_path.read_bytes(), "html.parser")
    for row in page.find_all("tr"):
        cells = [cell.get_text(strip=True) for cell in row.find_all("td", recursive=False)]
        if not cells or cells[0] not in {str(y) for y in range(2007, 2026)}:
            continue
        assert len(cells) == 13
        for index, month in enumerate((3, 6, 9, 12)):
            key = int(cells[0]) * 4 + index
            assert key not in stocks
            stocks[key] = int(cells[month].replace(",", "")) * FACT
    history = {}
    for r in read_rows(history_path):
        period = qperiod(r["quarter"])
        assert period not in history
        rate_scale = FACT * 91 / days_in(period)
        comp = np.array([float(r[c]) * rate_scale for c in SERIES])
        match = float(r["eia_net_flow_before_balancing_adjustment_thousand_barrels"]) * rate_scale
        assert np.isclose(comp @ NET_SIGNS, match, rtol=0, atol=1e-9)
        history[period] = (comp, float(r["eia_product_supplied_thousand_barrels"]) * rate_scale)
    assert set(stocks) == set(range(qperiod("2007 Q1"), qperiod("2025 Q4") + 1))
    assert set(history) == set(range(qperiod("2010 Q1"), qperiod("2025 Q4") + 1))
    return history, stocks, {str(p): hash_file(p) for p in (stock_path, history_path)}


def regression(x, y, correct_lags=4):
    b, _, rank, _ = np.linalg.lstsq(x, y, rcond=None)
    assert rank == x.shape[1]
    residual = y - x @ b
    inverse = np.linalg.inv(x.T @ x)
    intervals = []
    for e in residual.T:
        scores = x * e[:, None]
        cross = scores.T @ scores
        for lag in range(1, correct_lags + 1):
            piece = scores[lag:].T @ scores[:-lag]
            cross += (1 - lag / (correct_lags + 1)) * (piece + piece.T)
        covariance = inverse @ cross @ inverse * len(x) / (len(x) - x.shape[1])
        intervals.append(1.96 * np.sqrt(np.maximum(0.0, np.diagonal(covariance))))
    return b, np.array(intervals).T


def fit_supply():
    history, stocks, provenance = source_history()
    fit_dates = tuple(range(qperiod("2010 Q3"), qperiod("2023 Q3") + 1))
    score_dates = tuple(range(qperiod("2024 Q1"), qperiod("2025 Q4") + 1))
    details, base, target, positive, negative = [], [], [], [], []
    for t in (*fit_dates, *score_dates):
        signal_period = t - 2
        recent_stock = stocks[signal_period]
        expected_stock = np.mean([stocks[signal_period - 4 * n] for n in (1, 2, 3)])
        e = np.log(recent_stock / expected_stock)
        comp_last, use_last = history[signal_period]
        comp_now, _ = history[t]
        base.append([1.0, *(float(t % 4 == s) for s in (1, 2, 3)),
                     (t - fit_dates[0]) / 4, *comp_last, use_last])
        target.append([*comp_now, comp_now @ NET_SIGNS])
        positive.append(max(e, 0.))
        negative.append(min(e, 0.))
        details.append(dict(quarter=label_for(t), split="fit" if t in fit_dates else "evaluation",
                            stock_signal_quarter=label_for(signal_period), total_stocks_billion_gal=recent_stock,
                            seasonal_stock_reference_billion_gal=expected_stock, log_stock_gap=e))
    base = np.asarray(base)
    target = np.asarray(target)
    full = np.column_stack([base, positive, negative])
    n = len(fit_dates)
    b0, _ = regression(base[:n], target[:n])
    b, halfwidth = regression(full[:n], target[:n])
    high = b[-2]
    assert np.isclose(high[:3] @ NET_SIGNS, high[3], atol=1e-8)
    lower, upper = (high - halfwidth[-2]) * HIGH_UNIT, (high + halfwidth[-2]) * HIGH_UNIT
    base_pred, full_pred = base[n:] @ b0, full[n:] @ b
    for i, detail in enumerate(details):
        for j, name in enumerate(COMPONENTS):
            detail[f"observed_{name}_billion_gal_per_91d"] = target[i, j]
            detail[f"no_inventory_{name}_prediction"] = (base[i] @ b0)[j]
            detail[f"with_inventory_{name}_prediction"] = (full[i] @ b)[j]
    descriptive = []
    high_fit = np.array(positive[:n]) > 0
    assert high_fit.any() and (~high_fit).any()
    for j, name in enumerate(COMPONENTS):
        observed = target[n:, j]
        descriptive.append(dict(
            component=name, observed_fit_high_quarters=int(high_fit.sum()),
            change_per_10pct_stock_excess_billion_gal_91d=float(high[j] * HIGH_UNIT),
            hac95_low=float(lower[j]), hac95_high=float(upper[j]),
            holdout_mae_without_inventory=float(np.mean(abs(base_pred[:, j] - observed))),
            holdout_mae_with_inventory=float(np.mean(abs(full_pred[:, j] - observed))),
        ))
    report = dict(
        scope="association with positive inventory deviations, 2-quarter lag, at common other covariates",
        unit="billion U.S. gallons per 91-day quarter",
        supply_stock_series="EIA total motor gasoline stocks including blending components",
        flow_series="EIA finished gasoline refinery/blender net production, imports and exports",
        controls=["intercept and quarter of year", "linear trend", "lag-two production, imports and exports",
                  "lag-two domestic product supplied", "separate hinge below normal"],
        inference="OLS with HAC four lags, normal 95% intervals",
        n_fit=n, n_holdout=len(score_dates), fit_first=label_for(fit_dates[0]), fit_last=label_for(fit_dates[-1]),
        holdout_first=label_for(score_dates[0]), holdout_last=label_for(score_dates[-1]),
        positive_log_gap_min=0.0, positive_log_gap_max=max(positive[:n]), positive_inventory_fit_quarters=int(high_fit.sum()),
        high_slopes_by_component={name: float(v) for name, v in zip(COMPONENTS, high, strict=True)},
        estimates=descriptive,
        source_sha256=provenance,
        source_series={
            "stock": "https://www.eia.gov/dnav/pet/hist/LeafHandler.ashx?n=PET&s=MGTSTUS1&f=M",
            "production": "https://www.eia.gov/dnav/pet/hist/LeafHandler.ashx?n=PET&s=MGFRPUS1&f=M",
            "imports": "https://www.eia.gov/dnav/pet/hist/LeafHandler.ashx?n=PET&s=MGFIMUS1&f=M",
            "exports": "https://www.eia.gov/dnav/pet/hist/LeafHandler.ashx?n=PET&s=MGFEXUS1&f=M",
            "use_proxy": "https://www.eia.gov/dnav/pet/hist/LeafHandler.ashx?n=PET&s=MGFUPUS1&f=M",
        },
    )
    return report, details, stocks


def main(out):
    report, details, _ = fit_supply()
    out.mkdir()
    write_json(out / "supply-fit.json", report)
    write_rows(out / "supply-quarter-fit.csv", details)
    print(json.dumps({k: v for k, v in report.items() if k not in ("source_sha256","source_series")}, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
