"""Select common price-and-income paths from CPI errors paired with real wage history."""

import argparse
from pathlib import Path
from urllib.request import urlopen

import numpy as np

from project_spending_fan import HISTORICAL, VINTAGES, historical_paths
from report_sq2 import write_rows
from run_sq2 import FUTURE, HERE, prepare, sha, sq1


ECI_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=ECIWAG&cosd=2006-10-01&coed=2024-12-31"
QUARTERS = FUTURE[2:]


def wage_data():
    source = HERE / "sources" / "eci-wages-2006-2024.csv"
    if not source.exists():
        with urlopen(ECI_URL, timeout=25) as response:
            raw = response.read(50_001)
        assert len(raw) <= 50_000 and raw.startswith(b"observation_date,ECIWAG")
        with source.open("xb") as stream:
            stream.write(raw)
    records = sq1.rows(source)
    q4 = {int(r["observation_date"][:4]): float(r["ECIWAG"]) for r in records if r["observation_date"][5:7] == "10"}
    assert tuple(q4) == tuple(range(2006, 2025)) and all(x > 0 for x in q4.values())
    return q4, sha(source)


def selected_members(price, real_wage):
    # Cover the terminal extremes of both drivers, then fill duplicate slots with the most
    # distinct remaining joint trajectory, scaled by the cross-vintage standard deviation.
    features = np.c_[np.log(price[:, 3::4]), np.log(real_wage[:, 3::4])]
    features /= features.std(axis=0)
    ids = list(dict.fromkeys(int(i) for i in (price[:, -1].argmin(), price[:, -1].argmax(),
                                              real_wage[:, -1].argmin(), real_wage[:, -1].argmax())))
    while len(ids) < 4:
        distance = np.linalg.norm(features[:, None] - features[ids][None, :], axis=2).min(axis=1)
        distance[ids] = -1
        ids.append(int(distance.argmax()))
    return sorted(ids)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    out = parser.parse_args().out
    price, real_cpi = historical_paths()
    q4, eci_sha = wage_data()
    # This is a historical real wage variation proxy, not an ECI forecast error.
    cpi_realized = np.asarray([r["observed_level_ratio"] for r in real_cpi]).reshape(len(VINTAGES), 5)
    eci_realized = np.asarray([[q4[y]/q4[v-1] for y in range(v, v+5)] for v in VINTAGES])
    real_wage_annual = np.log(eci_realized / cpi_realized)
    real_wage_annual -= np.median(real_wage_annual, axis=0)
    real_wage = np.exp([np.interp(np.arange(1, 21)/4, np.arange(6), np.r_[0, row]) for row in real_wage_annual])
    selected = selected_members(price, real_wage)
    prices, gas = prepare()
    anchor = prices["2025 Q4"]
    rows = []
    for member, p, w in [("cbo", np.ones(20), np.ones(20)), *(
            (f"spf-{VINTAGES[i]}", price[i], real_wage[i]) for i in selected)]:
        # 2026 published increase. From 2027 use last year's CPI-U as an explicit
        # proxy for COLA of the combined Social Security/railroad survey field.
        cola = 1.028
        last_year_end_cpi = 1.0
        last_q4 = 1.0
        for i, quarter in enumerate(QUARTERS):
            year = int(quarter[:4])
            cpi = float(prices[quarter]["cpiu"]) / float(anchor["cpiu"]) * p[i]
            medical = float(prices[quarter]["cpiu_medical_price_index"]) / float(anchor["cpiu_medical_price_index"]) * p[i]
            wage = float(prices[quarter]["eci_wages_salaries"]) / float(anchor["eci_wages_salaries"]) * p[i] * w[i]
            if i and i % 4 == 0:
                cola *= max(1, last_q4 / last_year_end_cpi)
                last_year_end_cpi = last_q4
            if quarter.endswith("Q4"):
                last_q4 = cpi
            rows.append(dict(member=member, quarter=quarter, cpi_ratio=cpi, medical_ratio=medical,
                             wage_ratio=wage, benefit_ratio=cola, gas_usd_per_gallon=gas[str(year)],
                             cpi_multiplier=p[i], real_wage_multiplier=w[i]))
    assert len(rows) == 100 and all(r["cpi_ratio"] > 0 and r["wage_ratio"] > 0 for r in rows)
    out.mkdir()
    write_rows(out / "drivers.csv", rows)
    receipt = dict(members=list(dict.fromkeys(r["member"] for r in rows)), rows=len(rows),
                   wage_url=ECI_URL, eci_sha256=eci_sha, index_2019_q4_eci=q4[2019],
                   price_error_source_receipt_sha256=sha(HISTORICAL / "receipt.json"),
                   drivers_sha256=sha(out / "drivers.csv"))
    sq1.write(out / "receipt.json", receipt)
    print(receipt, flush=True)
    for row in rows:
        if row["quarter"] == "2030 Q4":
            print(row, flush=True)


if __name__ == "__main__":
    main()
