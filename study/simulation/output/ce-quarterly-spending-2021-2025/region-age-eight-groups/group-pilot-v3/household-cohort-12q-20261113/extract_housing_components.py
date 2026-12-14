"""Reconcile FMLI housing components and audit adjacent-interview changes."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from audit_quarterly_survey import metadata
from prepare import SUBITEMS, TENURE
from report_quarterly_variation import csv_rows, sha
from run_warmup import group, release, write
from score_warmup import ce, csv_output, survey


COMPONENTS = tuple(SUBITEMS["housing"])
RECURRING = ("mortgage_interest", "rented_dwelling", "utilities")


def tenure(code):
    if code == "renter":
        return "renter"
    return "owner" if code.startswith("owner") else "other"


def main(source, audit, out):
    levels = csv_rows(audit / "survey-median-uncertainty.csv")
    quarters = {r["quarter"] for r in levels}
    records, hashes = survey(source, quarters)
    housing = {}

    def capture(key, row):
        g, q, ident = key
        values = [ce.number(row, stem + "PQ") for stem in SUBITEMS["housing"].values()]
        if any(v is None for v in values):
            raise ValueError(f"Missing housing subcomponent at {g}, {q}")
        original = records[g, q][ident][1][0]
        # The FMLI group was expanded after the old eight-field breakdown.
        # Preserve the explicit difference instead of allocating it to a field.
        housing[key] = (tenure(TENURE.get(row["CUTENURE"].strip(), "")),
                        np.asarray([*values, original - sum(values), original]))

    meta = metadata(source, records, capture=capture)
    keys = (*COMPONENTS, "other_housing_remainder", "total_housing")
    bill_idx = [keys.index(k) for k in RECURRING]
    donor_rows, drivers, residuals = [], [], []
    for (g, q), sample in sorted(records.items()):
        remainder = np.array([housing[g, q, i][1][-2] for i in sample])
        residuals.append({"region": g[0], "age_group": g[1], "quarter": q,
                          "n": len(sample), "over_one_usd": int(sum(abs(remainder) > 1)),
                          "largest_absolute_remainder": float(max(abs(remainder)))})
    for g in dict.fromkeys(g for g, _ in sorted(records)):
        timeline = sorted(q for cohort, q in records if cohort == g)
        for prev, q in zip(timeline, timeline[1:]):
            previous, current = records[g, prev], records[g, q]
            ids = sorted(i for i in previous.keys() & current.keys() if meta[g,q,i][0] - meta[g,prev,i][0] == 1)
            before, after = (np.asarray([housing[g,h,i][1] for i in ids]) for h in (prev,q))
            weights = np.asarray([(previous[i][0]+current[i][0])/2 for i in ids])
            differences = after - before
            mean = np.average(differences, axis=0, weights=weights)
            if not np.isclose(mean[:-1].sum(), mean[-1], atol=.001):
                raise ValueError("Housing components failed to reconcile")
            common = {"region": g[0], "age_group": g[1], "quarter": q, "prior": prev, "pairs": len(ids)}
            for j, label in enumerate(keys):
                leave_one_out = ((weights @ differences[:, j] - weights*differences[:, j])
                                 / (weights.sum()-weights))
                drivers.append({**common, "measure": label, "weighted_mean_change": round(float(mean[j]), 2),
                                "negative_weight_pct": round(float(100*weights[differences[:,j]<0].sum()/weights.sum()), 2),
                                "leave_one_low": round(float(min(leave_one_out)), 2),
                                "leave_one_high": round(float(max(leave_one_out)), 2)})
            first, last, weights = zip(*[
                (np.asarray(previous[i][1]), np.asarray(current[i][1]), weights[j])
                for j, i in enumerate(ids)], strict=True)
            first, last, weights = np.asarray(first), np.asarray(last), np.asarray(weights)
            for j, i in enumerate(ids):
                if min(first[j, -1], last[j, -1]) <= 0:
                    continue
                past_tenure, now_tenure = (housing[g,h,i][0] for h in (prev,q))
                if past_tenure != now_tenure:
                    continue
                bill_before = float(before[j,bill_idx].sum())
                bill_after = float(after[j,bill_idx].sum())
                # Save only normalized spending and generic housing status.
                # Omit address identifiers, exact ages, and dollar incomes.
                ratio = first[j,-1]
                donor_rows.append({**common, "available": max(release(q),release(prev)), "tenure": now_tenure,
                                   "weight": round(float(weights[j]),4), "bill_change": (bill_after-bill_before)/ratio,
                                   "other_housing_change": (differences[j,-1]-bill_after+bill_before)/ratio,
                                   **{f"{k}_change": (last[j,k_idx]-first[j,k_idx])/ratio
                                      for k_idx,k in enumerate(ce.MEASURES[:-1]) if k != "housing"}})
    if len(drivers) != 136 * len(keys):
        raise ValueError("Incomplete quarter series")
    out.mkdir()
    csv_output(out / "housing-drivers.csv", drivers)
    csv_output(out / "housing-component-reconciliation.csv", residuals)
    csv_output(out / "normalized-pairs.csv", donor_rows)
    write(out / "receipt.json", {"archives":hashes, "audit_input":sha(audit/"survey-median-uncertainty.csv"),
          "driver_rows":len(drivers), "donor_rows":len(donor_rows), "new_model_calls":0,
          "outputs": {p.name: sha(p) for p in out.iterdir()}})
    for r in drivers:
        if group(r) == ("Northeast","45-54") and r["quarter"] == "2025 Q1":
            print(r)
    print("Donor pairs", len(donor_rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "audit", "out"):
        parser.add_argument(name, type=Path)
    main(**vars(parser.parse_args()))
