"""Build annual SQ2 age weights with terminal shifts relative to 2025 CE."""

from decimal import Decimal
from itertools import groupby
import json
from pathlib import Path
import sys

from prepare_forward_inputs import HERE, OBSERVED, EXPECTED, URLS, read_csv, sha, write_csv


def main():
    output = HERE / "annual-age-paths-v2"
    source = HERE / "sources"
    observed_sha = sha(OBSERVED)
    assert observed_sha == EXPECTED[OBSERVED.name]
    source_sha = {name: sha(source / name) for name in URLS}
    assert all(digest == EXPECTED[name] for name, digest in source_sha.items())
    bridge_path = HERE / "prepared" / "household-weight-bridge.csv"
    bridge = read_csv(bridge_path)
    assert sha(bridge_path) == "fdf8b4e0dab7a309a067408f99cdfbe1f0fac33b112d890b51cc697942a5547f"
    weights = {row["age"]: Decimal(row["observed_age_weight_pct"]) / 100 for row in read_csv(OBSERVED)}
    total = sum(weights.values())
    assert abs(total - 1) < Decimal("1e-12")
    weights = {age: weight / total for age, weight in weights.items()}
    initial_older = weights["65+"]

    rows = []
    summary = []
    for year in range(2025, 2031):
        progress = Decimal(year - 2025) / 5
        standard = {}
        for end_shift in (0, 5, 10, 15):
            name = "S0_fixed_2025" if end_shift == 0 else f"S{end_shift}_pp_by_2030"
            applied_shift = progress * Decimal(end_shift)
            older = initial_older + applied_shift / 100
            standard[name] = (
                end_shift,
                {age: older if age == "65+" else value * (1 - older) / (1 - initial_older)
                 for age, value in weights.items()},
            )
        external = {}
        for row in bridge:
            start = Decimal(row["jchs_2025_households"])
            end = Decimal(row["jchs_2035_households"])
            growth = 1 + (end / start - 1) * Decimal(year - 2025) / 10
            external[row["age"]] = weights[row["age"]] * growth
        external_total = sum(external.values())
        standard["JCHS_linked_reference"] = (None, {age: weight / external_total for age, weight in external.items()})
        for scenario, (end_shift, by_age) in standard.items():
            assert abs(sum(by_age.values()) - 1) < Decimal("1e-24")
            assert all(0 < weight < 1 for weight in by_age.values())
            older_delta = (by_age["65+"] - initial_older) * 100
            if end_shift is not None:
                assert abs(older_delta - progress * end_shift) < Decimal("1e-24")
            if year == 2025:
                assert all(abs(by_age[age] - value) < Decimal("1e-24") for age, value in weights.items())
            shared = dict(year=year, scenario=scenario, target_2030_change_pp=end_shift,
                          change_from_2025_pp=f"{older_delta:.8f}", share_65_plus_pct=f"{by_age['65+'] * 100:.8f}")
            summary.append(shared)
            rows.extend(dict(**shared, age=age, weight=f"{value:.14f}") for age, value in by_age.items())

    output.mkdir()
    weight_path = output / "annual-age-weights.csv"
    summary_path = output / "annual-share-65-plus.csv"
    write_csv(weight_path, rows)
    write_csv(summary_path, summary)
    exported = read_csv(weight_path)
    assert len(exported) == 180 and len(read_csv(summary_path)) == 30
    for _, group in groupby(exported, key=lambda row: (row["year"], row["scenario"])):
        assert abs(sum(Decimal(row["weight"]) for row in group) - 1) < Decimal("4e-14")
    receipt = {
        "python": sys.version.split()[0], "script_sha256": sha(Path(__file__)),
        "input_sha256": {**source_sha, OBSERVED.name: observed_sha, bridge_path.name: sha(bridge_path)},
        "output_sha256": {path.name: sha(path) for path in (weight_path, summary_path)},
        "weight_rows": len(exported), "year_scenario_rows": len(summary),
        "model_calls": 0, "forecast_spending_rows": 0,
    }
    with (output / "receipt.json").open("x", encoding="utf-8") as file:
        file.write(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({**receipt, "2030": [row for row in summary if row["year"] == 2030]}, indent=2))


if __name__ == "__main__":
    main()
