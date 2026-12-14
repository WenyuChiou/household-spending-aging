"""Audit quarterly CE medians, overlapping observations, and sampling variability."""
import argparse
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from compare_case_corrections import START, END
from report_quarterly_variation import csv_rows, sha
from run_warmup import KEYS, group, write
from score_warmup import ce, csv_output, survey, weighted_stats


def metadata(source, records, capture=None):
    """Attach replicate weights and the interview sequence to accepted survey rows."""
    result = {}
    weight_fields = [f"WTREP{i:02d}" for i in range(1, 45)]
    for year in range(21, 26):
        with ZipFile(source / f"ce{year}.zip") as archive:
            names = [n for n in archive.namelist() if "/fmli" in n and n.lower().endswith(".csv")]
            for name in names:
                stem = Path(name).stem[4:]
                if stem == "241x":
                    continue
                for row in ce.records(archive, name):
                    cohort = ce.register_group(row)
                    month, interview_year = int(row["QINTRVMO"]), int(row["QINTRVYR"])
                    if cohort is None or month not in (1, 4, 7, 10):
                        continue
                    q = ce.quarter((interview_year * 12 + month - 1) // 3 - 1)
                    if stem == "251x" and q < "2025 Q1":
                        continue
                    g = (ce.REGIONS[cohort[0]], cohort[1])
                    ident = row["CUID"]
                    sample = records.get((g, q), {})
                    if ident not in sample or ce.number(row, "FINLWT21") != sample[ident][0]:
                        continue
                    key = (g, q, ident)
                    weight = np.asarray([ce.number(row, k) or 0 for k in weight_fields])
                    if key in result or int(row["NEWID"][:-1]) != int(ident) or np.any(weight < 0) or not np.any(weight):
                        raise ValueError(
                            f"Invalid metadata at {g} {q} {name}: duplicate={key in result}, "
                            f"ID-match={int(row['NEWID'][:-1]) == int(ident)}, negative={bool(np.any(weight < 0))}, "
                            f"positive-count={np.count_nonzero(weight > 0)}"
                        )
                    profile = tuple(row.get(k, "") for k in ("AGE_REF", "SEX_REF", "FAM_SIZE"))
                    result[key] = (int(row["NEWID"][-1]), profile, weight, year)
                    if capture is not None:
                        capture(key, row)
    if len(result) != sum(len(sample) for sample in records.values()):
        raise ValueError("Survey records and replicate weights did not reconcile")
    return result


def weighted_median(values, weight):
    if weight.sum() <= 0:
        raise ValueError("Weighted median requires positive total weight")
    return weighted_stats(np.asarray(values), weight)[1]


def summarize(values, weights, replicates, factor):
    estimate = weighted_median(values, weights)
    variants = [weighted_median(values, w) for w in replicates.T if w.sum() > 0]
    if len(variants) != 44:
        raise ValueError("Some replicate samples are empty")
    std = float(np.sqrt(factor * np.mean((np.asarray(variants) - estimate) ** 2)))
    return estimate, std


def audit(records, meta, archive):
    levels, arrays = {}, {}
    for (g, q), sample in sorted(records.items()):
        ids = sorted(sample)
        weights = np.asarray([sample[i][0] for i in ids])
        values = np.asarray([sample[i][1] for i in ids])
        entries = [meta[g, q, i] for i in ids]
        replicates = np.asarray([r[2] for r in entries])
        years = {r[3] for r in entries}
        if len(years) != 1:
            raise ValueError(f"Mixed replicate designs for {g} {q}")
        vintage = next(iter(years))
        fay = vintage >= 25
        if (fay and np.any(replicates <= 0)) or (not fay and np.all(replicates > 0)):
            raise ValueError(f"Replicate pattern inconsistent with archive design for {g} {q}")
        if values.shape != (len(ids), 9):
            raise ValueError("The source must contain eight categories and the total")
        level, error = summarize(values[:, -1], weights, replicates, 4 if fay else 1)
        old = archive[g, q]
        if (len(ids), round(level, 2)) != (int(old["bls_n"]), float(old["bls_median"])):
            raise ValueError(f"Original BLS series did not reconcile for {g} {q}")
        levels[g, q] = {"region": g[0], "age_group": g[1], "quarter": q, "n": len(ids),
                        "effective_n": round(float(weights.sum() ** 2 / (weights @ weights)), 2),
                        "median": level, "replicate_se": error, "weight_design": "Fay" if fay else "BRR",
                        "archive": f"ce{vintage}.zip",
                        **{f"{k}_median": weighted_median(values[:, i], weights) for i, k in enumerate(KEYS)}}
        arrays[g, q] = {ident: (weights[i], values[i], entries[i]) for i, ident in enumerate(ids)}
    changes = []
    for cohort in dict.fromkeys(g for g, _ in levels):
        chronology = sorted(q for k, q in levels if k == cohort)
        for previous, current in zip(chronology, chronology[1:]):
            if not START <= current <= END:
                continue
            a, b = arrays[cohort, previous], arrays[cohort, current]
            overlap = sorted(a.keys() & b.keys())
            common = [i for i in overlap if b[i][2][0] - a[i][2][0] == 1]
            if not common:
                raise ValueError(f"No adjacent-wave overlap in {cohort}, {current}")
            if len(common) != len(overlap):
                raise ValueError(f"Non-adjacent wave in quarterly overlap for {cohort}, {current}")
            weight = np.asarray([(a[i][0] + b[i][0]) / 2 for i in common])
            x, y = (np.asarray([sample[i][1] for i in common]) for sample in (a, b))
            matched = weighted_median(y[:, -1], weight) - weighted_median(x[:, -1], weight)
            t0, t1 = levels[cohort, previous], levels[cohort, current]
            delta = t1["median"] - t0["median"]
            # Covariance is not available across weight designs. The sum of
            # the two standard errors is an upper bound for the difference SE.
            upper_se = t0["replicate_se"] + t1["replicate_se"]
            # Sensitivity for replacement or composition changes within a CUID.
            similar = [j for j, i in enumerate(common)
                       if a[i][2][1][1:] == b[i][2][1][1:]
                       and a[i][2][1][0].isdigit() and b[i][2][1][0].isdigit()
                       and 0 <= int(b[i][2][1][0]) - int(a[i][2][1][0]) <= 1]
            stable_delta = weighted_median(y[similar, -1], weight[similar]) - weighted_median(x[similar, -1], weight[similar])
            changes.append({
                "region": cohort[0], "age_group": cohort[1], "prior": previous, "quarter": current,
                "prior_n": len(a), "current_n": len(b), "overlapping_n": len(common),
                "similar_profile_n": len(similar), "all_median_change": round(delta, 2),
                "overlap_median_change": round(matched, 2),
                "overlap_median_of_unit_changes": round(weighted_median(y[:, -1] - x[:, -1], weight), 2),
                "similar_profile_median_change": round(stable_delta, 2),
                "unmatched_and_reweighting_remainder": round(delta - matched, 2),
                "prior_se": round(t0["replicate_se"], 2), "current_se": round(t1["replicate_se"], 2),
                "conservative_difference_se": round(upper_se, 2),
                "outside_conservative_95pct_band": abs(delta) > 1.96 * upper_se,
                **{f"{k}_overlap_median_change": round(weighted_median(y[:, j], weight)
                    - weighted_median(x[:, j], weight), 2) for j, k in enumerate(KEYS)},
            })
    return list(levels.values()), changes


def main(source, baseline, out):
    archive = {(group(r), r["quarter"]): r for r in csv_rows(baseline)
               if r["measure"] == "total" and "2021 Q1" <= r["quarter"] <= END and r["coverage"] == "ordinary"}
    records, digest = survey(source, {q for _, q in archive})
    if set(records) != set(archive) or len(records) != 144:
        raise ValueError("Unexpected survey coverage")
    meta = metadata(source, records)
    levels, changes = audit(records, meta, archive)
    assert len(changes) == 80
    out.mkdir()
    csv_output(out / "survey-median-uncertainty.csv", levels)
    csv_output(out / "quarterly-overlap.csv", changes)
    write(out / "receipt.json", {
        "survey_archive_sha256": digest, "archived_comparison_sha256": sha(baseline),
        "replicates": 44, "brr_variant_by_archive": {"through_2024": "standard", "2025": "Fay factor 4"},
        "comparison": "conditional overlap diagnostics using averaged cross-sectional weights; not longitudinal survey weights",
        "validated_levels": len(levels), "group_changes": len(changes),
        "outputs": {p.name: sha(p) for p in out.iterdir()},
    })
    print(f"{len(meta)} sample rows, {len(levels)} levels, {len(changes)} changes.")
    for r in changes:
        if (r["region"], r["age_group"], r["quarter"]) in (("West", "45-54", "2024 Q2"),
                ("West", "45-54", "2024 Q3"), ("Northeast", "45-54", "2025 Q1")):
            print(r)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "baseline", "out"):
        parser.add_argument(name, type=Path)
    main(**vars(parser.parse_args()))
