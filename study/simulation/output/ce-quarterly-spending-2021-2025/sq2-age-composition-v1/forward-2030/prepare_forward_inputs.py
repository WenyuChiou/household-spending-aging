"""Prepare demographic weights and price inputs for a prospective SQ2 simulation."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
from openpyxl import load_workbook
import openpyxl

HERE = Path(__file__).resolve().parent
OBSERVED = HERE.parent / "scenarios-2025-h1" / "verified" / "age-profiles-and-weights.csv"
EXPECTED = {
    "harvard-jchs.xlsx": "73b9a876f79130e05ca08d70cad2b6370a146cfca8ed0a920b1f2fea4565a441",
    "cbo-calendar.csv": "6b54df40058d206247e78fadfe5ebd11e02ae29efd2f0e1a4a86b6767c9ca559",
    "cbo-quarterly.csv": "eda9f9eb6607461621504a973ff7609ef627ccfd02d8096219843efccf55ca7f",
    "cbo-schema.json": "87bef053e25289001d152b396307fdc49b3c5eb81cc7913190823ef199d16a51",
    "eia-aeo-table12.xlsx": "0c7168607ccff4ff3b0f101cf36a1ee30c7614549a18f9c5f3ef24bd85067442",
    OBSERVED.name: "1502ec8719a76773a6b11c498f0b48d529e2f1ce9d21af853c86d27ea67561cd",
}
URLS = {
    "harvard-jchs.xlsx": "https://www.jchs.harvard.edu/sites/default/files/media-files/2025-01/Harvard_JCHS_2024_HH_Projections_DataTables_0.xlsx",
    "cbo-calendar.csv": "https://raw.githubusercontent.com/US-CBO/cbo-data/main/data/economic/economic_projections/calendar_2026-02.csv",
    "cbo-quarterly.csv": "https://raw.githubusercontent.com/US-CBO/cbo-data/main/data/economic/economic_projections/quarterly_2026-02.csv",
    "cbo-schema.json": "https://raw.githubusercontent.com/US-CBO/cbo-data/main/data/economic/economic_projections/schema.json",
    "eia-aeo-table12.xlsx": "https://www.eia.gov/outlooks/aeo/excel/aeotab12.xlsx",
}
GROUPS = {
    "Under 25": ("Under 25",),
    "25–34": ("25_29", "30_34"),
    "35–44": ("35_39", "40_44"),
    "45–54": ("45_49", "50_54"),
    "55–64": ("55_59", "60_64"),
    "65+": ("65_69", "70_74", "75_79", "80_plus"),
}
YEARS = range(2025, 2031)
CPI_FIELDS = ("cpiu", "cpiu_medical_price_index", "eci_wages_salaries")
SHIFTS = (0, 5, 10, 15, 20)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def write_csv(path, rows):
    with path.open("x", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def extract_cbo(path, periods, fields):
    selected = [row for row in read_csv(path) if row["date"] in periods and row["variable"] in fields]
    source = {(row["date"], row["variable"]): (float(row["value"]), row["estimate_type"])
              for row in selected}
    assert len(source) == len(selected)
    assert len(source) == len(periods)*len(fields)
    result = {}
    for period in periods:
        entries = {field: source[period, field] for field in fields}
        expected = "actual" if period in {"2025q1", "2025q2"} else "projected"
        assert all(value > 0 and kind == expected for value, kind in entries.values()), period
        result[period] = dict(estimate_type=expected, **{field: value for field, (value, _) in entries.items()})
    return result


def read_gas(path):
    book = load_workbook(path, read_only=True, data_only=True)
    try:
        sheet = book["cb2026.d021826b"]
        assert sheet["F4"].value == "Counterfactual Baseline"
        assert "Nominal" in " ".join(str(sheet.cell(row,2).value) for row in range(62,68))
        assert sheet["A85"].value == "PPP000:nom_T_MotorGasol"
        cols = {sheet.cell(10, col).value: col for col in range(3,9)}
        assert list(cols) == list(YEARS)
        return {year: sheet.cell(85,col).value for year,col in cols.items()}
    finally:
        book.close()


def demographics(path):
    book = load_workbook(path, read_only=True, data_only=True)
    try:
        sheet = book["A-1_SummaryHHProjections"]
        assert sheet["L4"].value == "MAIN PROJECTION"
        assert (sheet["N6"].value, sheet["O6"].value) == (2025,2035)
        rows = {age:(start,end) for age, _, start, end in sheet.iter_rows(
            min_row=9, max_row=21, min_col=12, max_col=15, values_only=True)}
        assert set(rows) == {a for ages in GROUPS.values() for a in ages}
        assert abs(sum(v[0] for v in rows.values())-sheet["N7"].value) < .01
        assert abs(sum(v[1] for v in rows.values())-sheet["O7"].value) < .01
    finally:
        book.close()
    ce = {row["age"]:float(row["observed_age_weight_pct"])/100 for row in read_csv(OBSERVED)}
    assert set(ce) == set(GROUPS) and abs(sum(ce.values())-1) < 1e-12
    details = []
    for age, bins in GROUPS.items():
        start = sum(rows[key][0] for key in bins)
        end = sum(rows[key][1] for key in bins)
        mid = (start+end)/2
        growth = mid/start
        details.append(dict(age=age, jchs_2025_households=start, jchs_2035_households=end,
                            jchs_2030_linear_households=mid, jchs_2030_2025_ratio=growth,
                            ce_2025_h1_weight=ce[age], ce_forward_weight_unnormalized=ce[age]*growth))
    norm = sum(row["ce_forward_weight_unnormalized"] for row in details)
    for row in details:
        row["ce_forward_2030_base_weight"] = row["ce_forward_weight_unnormalized"]/norm
    return details


def age_scenarios(details):
    baseline = {r["age"]:r["ce_forward_2030_base_weight"] for r in details}
    older = baseline["65+"]
    rows = []
    for shift in SHIFTS:
        for age, base in baseline.items():
            desired = older + shift/100
            weight = desired if age == "65+" else base*(1-desired)/(1-older)
            assert 0 < weight < 1
            rows.append(dict(older_share_increase_pp=shift, age=age, weight=weight, weight_pct=100*weight))
        group = rows[-len(baseline):]
        assert abs(sum(r["weight"] for r in group)-1) < 1e-12
        assert abs(group[-1]["weight"] - older - shift/100) < 1e-12
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    src, out = args.source_dir, args.output_dir
    sources = {name: src/name for name in URLS}
    sources[OBSERVED.name] = OBSERVED
    for name, path in sources.items():
        assert sha(path) == EXPECTED[name], name
    annual = extract_cbo(sources["cbo-calendar.csv"], tuple(map(str,YEARS)),
                         (*CPI_FIELDS,"cpiu_pct_change","cpiu_medical_price_index_pct_change"))
    qperiods = tuple(f"{year}q{q}" for year in YEARS for q in range(1,5))
    quarterly = extract_cbo(sources["cbo-quarterly.csv"], qperiods, CPI_FIELDS)
    gas = read_gas(sources["eia-aeo-table12.xlsx"])
    categories = demographics(sources["harvard-jchs.xlsx"])
    scenarios = age_scenarios(categories)
    prices = [dict(year=year, **annual[str(year)], eia_gasoline_nominal_usd_per_gallon=gas[year])
              for year in YEARS]
    qrows = [dict(quarter=q, **values) for q,values in quarterly.items()]
    assert len(prices) == 6 and len(qrows) == 24 and len(scenarios) == 30
    out.mkdir()
    write_csv(out/"price-path-annual.csv", prices)
    write_csv(out/"cbo-quarterly-indices.csv", qrows)
    write_csv(out/"household-weight-bridge.csv", categories)
    write_csv(out/"scenario-age-weights.csv", scenarios)
    receipt = dict(python=sys.version.split()[0],openpyxl=openpyxl.__version__,source_sha256=EXPECTED,
                   source_urls=URLS, census_age_inputs="JCHS Table A-1 main series, count midpoint 2025–2035",
                   ce_2030_weights="2025 H1 CE weights × JCHS age-specific growth factors, renormalized",
                   model_calls=0, forecast_spending_rows=0,
                   output_sha256={p.name:sha(p) for p in sorted(out.iterdir())})
    (out/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(dict(receipt=receipt,price_2030=prices[-1],
                          share_65_plus_pct=[row["weight_pct"] for row in scenarios if row["age"]=="65+"]),
                     indent=2),flush=True)


if __name__ == "__main__":
    main()

