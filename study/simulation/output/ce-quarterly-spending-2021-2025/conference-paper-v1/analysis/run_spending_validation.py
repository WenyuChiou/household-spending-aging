"""Evaluate a release-constrained statistical baseline on the archived SQ1 cells."""

from argparse import ArgumentParser
from collections import defaultdict
import json
from math import exp, log
from pathlib import Path
from statistics import mean, median
import sys

import numpy as np

sys.dont_write_bytecode = True

from run_evidence_audit import BASE, HERE, HIST, INPUTS, PILOT, pin, read, rows, score, sha, write_csv


PAPER = HERE.parent
EARLIER = PAPER / "evidence-v1"
RIDGE_PENALTY = 4
START = "2023 Q1"
END = "2025 Q2"
RIDGE = "released_seasonal_ridge"


def feature(region, age, quarter, groups, ages):
    season = int(quarter[-1])
    return np.asarray([
        1.0,
        *((region, age) == group for group in groups),
        *(season == k for k in range(1, 5)),
        *(age == a and season == k for a in ages for k in range(1, 5)),
    ], dtype=float)


def fit_at_origin(eligible, groups, ages):
    matrix = np.stack([feature(r["region"], r["age"], r["quarter"], groups, ages) for r in eligible])
    target = np.asarray([log(r["observed_usd"]/r["prediction_usd"]) for r in eligible])
    penalty = RIDGE_PENALTY * np.eye(matrix.shape[1])
    penalty[0, 0] = 0.0
    return np.linalg.solve(matrix.T @ matrix + penalty, matrix.T @ target)


def spending_caps(hashes):
    cap_map = defaultdict(list)
    verified = 0
    for path, digest in hashes.items():
        file = BASE / path
        if file.parent != HIST or not file.name.endswith(".accepted.json"):
            continue
        pin(file, digest)
        source = read(file)
        region, age = source["group"]
        for row in source["quarters"]:
            if "2021 Q1" <= row["quarter"] <= END:
                cap = row["cap"]
                if cap <= 0:
                    raise ValueError(f"Invalid cap for {file}, {row['quarter']}")
                cap_map[region, age, row["quarter"]].append(cap)
        verified += 1
    assert verified == 200 and len(cap_map) == 144
    assert all(len(caps) == 25 for caps in cap_map.values())
    return cap_map


def calculate():
    sys.path.insert(0, str(PILOT))
    from run_warmup import release

    prior_receipt = EARLIER / "receipt.json"
    pin(prior_receipt, "bbeb72307f4699c01031dbfc66e5f4e30bad1a9612e679ccafff73b15bd975aa")
    prior = read(prior_receipt)
    assert prior["ce_2026_holdout_read"] is False
    cells = EARLIER / "sq1-cells.csv"
    pin(cells, prior["output_sha256"][cells.name])
    pin(PILOT / "run_warmup.py", prior["recorded_input_sha256"][(PILOT / "run_warmup.py").relative_to(BASE).as_posix()])
    caps = spending_caps(prior["recorded_input_sha256"])
    old_rows = rows(cells)
    for row in old_rows:
        row["observed_usd"] = float(row["observed_usd"])
        row["prediction_usd"] = float(row["prediction_usd"])
        for name in ("reference_quarter", "reference_available"):
            row[name] = row[name] or None
        for name in ("actual_change_usd", "predicted_change_usd"):
            row[name] = float(row[name]) if row[name] else None
    base = [row for row in old_rows if row["method"] == "cpi_reference"]
    groups = sorted({(row["region"], row["age"]) for row in base})
    ages = sorted({age for _, age in groups})
    quarters = sorted({row["quarter"] for row in base})
    assert len(base) == len(caps) == 144 and len(groups) == 8 and quarters[-1] == END
    details, origins, predictions = [], [], {}
    for q in quarters:
        cells_at_q = [row for row in base if row["quarter"] == q]
        cutoffs = {row["input_cutoff"] for row in cells_at_q}
        assert len(cutoffs) == 1
        cutoff = cutoffs.pop()
        eligible = [row for row in base if row["quarter"] < q and release(row["quarter"]) < cutoff]
        by_quarter = sorted({row["quarter"] for row in eligible})
        beta = fit_at_origin(eligible, groups, ages) if eligible else None
        origins.append(dict(
            target_quarter=q, input_cutoff=cutoff, training_cells=len(eligible),
            train_quarters="|".join(by_quarter), train_release_dates="|".join(release(t) for t in by_quarter),
            fallback=beta is None,
        ))
        if beta is not None and not np.isfinite(beta).all():
            raise ValueError(f"Non-finite fit at {q}")
        for row in cells_at_q:
            region, age = row["region"], row["age"]
            if beta is None:
                capped = row["prediction_usd"]
            else:
                correction = float(feature(region, age, q, groups, ages) @ beta)
                expected = row["prediction_usd"] * exp(correction)
                capped = median(min(expected, cap) for cap in caps[region, age, q])
            previous = predictions.get((region, age))
            predictions[region, age] = capped
            details.append(dict(
                **{k: v for k, v in row.items() if k not in
                   {"method", "prediction_usd", "predicted_change_usd", "reference_available", "reference_quarter"}},
                method=RIDGE, prediction_usd=capped,
                predicted_change_usd=None if previous is None else capped-previous,
                training_cells=len(eligible), reference_quarter=None, reference_available=None,
            ))
    return old_rows+details, details, origins


def metrics(all_rows, selected, window):
    summaries = []
    for method in sorted({r["method"] for r in all_rows}):
        data = [row for row in all_rows if row["method"] == method and row["quarter"] in selected]
        groups = {(row["region"], row["age"]) for row in data}
        assert len(groups) == 8 and len(data) == len(selected)*len(groups)
        overall = score(data)
        group_scores = [
            score([row for row in data if (row["region"], row["age"]) == group])
            for group in sorted(groups)
        ]
        overall["wape_pct"] = mean(row["wape_pct"] for row in group_scores)
        summaries.append(dict(window=window, method=method, **overall))
    return summaries


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out.resolve()
    if out.exists():
        raise FileExistsError(out)
    pin(Path(__file__).resolve())
    pin(HERE / "VALIDATION_PROTOCOL.md")
    combined, details, origins = calculate()
    primary = {row["quarter"] for row in details if START <= row["quarter"] <= END}
    assert len(primary) == 10
    main_score = metrics(combined, primary, "2023 Q1–2025 Q2")
    count = {r["method"]: r["seasonal_references"] for r in main_score}
    assert count["cpi_reference"] == count["raw_gemma"] == count[RIDGE] == 0
    assert count["released_seasonal_mean"] == 80 and count["released_seasonal_median"] == 72
    scored = main_score + metrics(combined, {q for q in primary if q < "2024 Q1"}, "2023")
    scored += metrics(combined, {q for q in primary if q >= "2024 Q1"}, "2024 Q1–2025 Q2")
    sensitivity = [
        entry
        for quarter in sorted(primary)
        for entry in metrics(combined, primary - {quarter}, f"Omit {quarter}")
    ]
    out.mkdir()
    for name, value in (
        ("spending-estimates.csv", details), ("training-origins.csv", origins),
        ("spending-comparison.csv", scored), ("spending-quarter-sensitivity.csv", sensitivity),
    ):
        write_csv(out / name, value)
    receipt = dict(
        python=sys.version.split()[0], numpy=np.__version__, penalty=RIDGE_PENALTY,
        scored_cell_count=80, ce_2026_holdout_read=False, new_model_calls=0,
        recorded_input_sha256=INPUTS,
        output_sha256={file.name: sha(file) for file in sorted(out.iterdir())},
    )
    (out / "receipt.json").write_text(json.dumps(receipt, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(main_score))
    print(json.dumps({k: v for k, v in receipt.items() if k != "recorded_input_sha256"}))


if __name__ == "__main__":
    main()
