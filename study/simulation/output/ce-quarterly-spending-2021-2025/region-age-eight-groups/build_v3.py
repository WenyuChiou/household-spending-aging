"""Build and plot CE Interview cohort means, without a model or person-level exports."""
import argparse
from collections import Counter, defaultdict
import csv
from datetime import date
import hashlib
import io
import json
import math
from pathlib import Path
import re
import sys
from zipfile import ZipFile

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

REGIONS = {1: "Northeast", 2: "Midwest", 3: "South", 4: "West"}
AGES = ("45-54", "65+")
MEASURES = ("housing", "groceries", "food_away", "transportation", "healthcare",
            "insurance_pensions", "entertainment", "other", "total")
LABELS = ("Housing", "Groceries", "Food away from home", "Transportation",
          "Healthcare", "Personal insurance & pensions", "Entertainment", "Other")
FIELDS = ("HOUS", "GROC", "FDAWAY", "TRANS", "HEALTH", "PERINS", "ENTERT", "OTHER", "TOTEXP")
WEIGHTS = ("FINLWT21", *(f"WTREP{i:02}" for i in range(1, 45)))
ORIGIN = 2021 * 4
START = 2019 * 4
END = 2025 * 4 + 3
AFFECTED = {2025 * 4 + 2, 2025 * 4 + 3}
PINS = {
    19: "fbdc4771cf2b32db495ddc550326d66ae6deae3f55d989efed1b70bccee7ed83",
    20: "de226eaf9b18eb4721e8aca385c94101b8061a74decc5b9f52667c29cf01ba8a",
    21: "9b449829fd10ee71227a3de044e6b6d67e568cc7c02a759dda14e4b0278697f0",
    22: "c99a2f47c0084b7a88812b34c56a1a288be2798ff010b2b59dcf87e072773e17",
    23: "97e9a17edeee28e77a3fd5a7d874e5f4b9034222be204e25b0d902f4c82235ac",
    24: "421ec90c2b8469c10f91eac27988f65f5d09fcfa9944e5069bb00b5460677f26",
    25: "d68d09c237cd14a1c6992f902f972662b40d283e63877e90932a17f5674c2038",
}

def number(row, name, default=None):
    raw = row.get(name, "").strip()
    if raw in ("", ".", "NA"):
        return default
    value = float(raw)
    if not math.isfinite(value):
        raise ValueError(f"Invalid numeric value: {name}")
    return value

def quarter(q):
    return f"{q // 4} Q{q % 4 + 1}"

def qstart(q):
    return date(q // 4, q % 4 * 3 + 1, 1).isoformat()

def hash_file(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()

def records(archive, name):
    with archive.open(name) as member:
        yield from csv.DictReader(io.TextIOWrapper(member, encoding="utf-8-sig"))

def grocery_records(archive, name, ids, dates):
    sums = defaultdict(lambda: np.zeros(2))
    present = set()
    codes = Counter()
    for row in records(archive, name):
        identifier, code = row["NEWID"], row["UCC"]
        if identifier not in ids or code not in {"790210", "190904", "790240"}:
            continue
        year, month = int(row["REF_YR"]), int(row["REF_MO"])
        ref_month = year * 12 + month - 1
        if not dates[identifier] - 3 <= ref_month < dates[identifier]:
            continue
        key = (identifier, ref_month // 3)
        cost = number(row, "COST")
        if cost is None:
            raise ValueError(f"Missing relevant MTBI cost in {name}")
        codes[code] += 1
        if code == "790210":
            present.add(key)
        if code in {"790210", "190904"}:
            sums[key][0] += cost
        if code in {"790240", "190904"}:
            sums[key][1] += cost
    return sums, present, codes

def register_group(row):
    age = number(row, "AGE_REF")
    raw_region = row["REGION"].strip()
    reg = int(raw_region) if raw_region in {"1", "2", "3", "4"} else None
    if age is None or reg not in REGIONS or age < 45 or 55 <= age < 65:
        return None
    return (int(reg), "45-54" if age <= 54 else "65+")

def read_microdata(root):
    grouped = defaultdict(list)
    initial = defaultdict(list)
    source_rows = []
    date_counts = Counter()
    checks = Counter()
    for release, expected in PINS.items():
        path = root / f"ce{release}.zip"
        actual = hash_file(path)
        if actual != expected:
            raise ValueError(f"SHA-256 mismatch for {path.name}")
        with ZipFile(path) as archive:
            files = sorted(n for n in archive.namelist()
                           if re.fullmatch(r"fmli\d{3}x?\.csv", n.split("/")[-1], re.I))
            for name in files:
                stem = name.split("/")[-1][4:-4]
                if stem == "241x":
                    continue
                rows = list(records(archive, name))
                month_counts = Counter()
                selected = {}
                dates = {}
                for row in rows:
                    y, m = int(row["QINTRVYR"]), int(row["QINTRVMO"])
                    group = register_group(row)
                    if row["REGION"].strip() not in {"1", "2", "3", "4"}:
                        checks["nonpublic_region_" + (row["REGION"].strip() or "blank")] += 1
                    month_counts[f"{y}-{m:02}"] += 1
                    if group is not None:
                        identifier = row["NEWID"]
                        if identifier in selected:
                            raise ValueError(f"Duplicate NEWID in {name}")
                        selected[identifier] = (row, group)
                        dates[identifier] = y*12+m-1
                date_counts.update(month_counts)
                groceries, grocery_ids, codes = {}, set(), Counter()
                if "GROCERPQ" not in rows[0]:
                    groceries, grocery_ids, codes = grocery_records(
                        archive, name.replace("/fmli", "/mtbi"), selected.keys(), dates)
                for identifier, (row, group) in selected.items():
                    interview = dates[identifier]
                    weights = np.array([number(row, key, 0) for key in WEIGHTS])
                    if weights[0] <= 0 or np.any(weights < 0):
                        raise ValueError(f"Invalid sample weight in {name}")
                    if release == 25 and np.any(weights[1:] == 0):
                        raise ValueError(f"Unexpected zero Fay weights in {name}")
                    if release < 25 and np.all(weights[1:] > 0):
                        raise ValueError(f"Unexpected all-positive old weights in {name}")
                    if interview // 3 in {ORIGIN-1, ORIGIN-3}:
                        initial[interview//3, group].append((weights[0], number(row, "FINCBTXM"),
                                                             number(row, "FINATXEM"), number(row, "FSALARYM")))
                    months_by_q = Counter(m//3 for m in range(interview-3, interview))
                    for q, nmonths in months_by_q.items():
                        if not START <= q <= END:
                            continue
                        if stem == "251" and q >= 2025*4:
                            continue
                        if stem == "251x" and q < 2025*4:
                            continue
                        suffix = "CQ" if q == interview // 3 else "PQ"
                        total = number(row, "TOTEXP" + suffix)
                        expenses = [number(row, key + suffix) for key in FIELDS[:7] if key != "GROC"]
                        if total is None or any(v is None for v in expenses):
                            checks["excluded_missing_summary"] += 1
                            continue
                        direct = number(row, "GROCER" + suffix)
                        if direct is None:
                            old = number(row, "FDHOME" + suffix)
                            values = groceries.get((identifier, q), np.zeros(2))
                            if old is None:
                                checks["excluded_missing_legacy_food_summary"] += 1
                                continue
                            if (identifier, q) not in grocery_ids and abs(values[1] - old) > 0.05:
                                checks["excluded_unreconciled_grocery"] += 1
                                continue
                            if abs(values[1] - old) > 0.05:
                                checks["legacy_food_control_diff"] += 1
                            grocery = values[0]
                            total += grocery - old
                            checks["grocery_mtbi"] += 1
                        else:
                            grocery = direct
                            checks["grocery_fmli"] += 1
                        vals = np.array([expenses[0], grocery, *expenses[1:], 0, total])
                        vals[-2] = total - vals[:-2].sum()
                        if vals[-2] < 0:
                            checks["negative_other_residual"] += 1
                        if not np.isclose(vals[:-1].sum(), total, atol=0.005, rtol=0):
                            raise ValueError("Eight components do not sum to total")
                        grouped[q, group].append((row["CUID"], nmonths, weights, vals,
                                                  number(row, "FINCBTXM"),
                                                  number(row, "FINATXEM"),
                                                  number(row, "FSALARYM"),
                                                  release))
                source_rows.append(dict(release=2000+release, member=name, interview_rows=len(rows),
                                        selected_interviews=len(selected), month_counts=dict(month_counts),
                                        grocery_ucc_counts=dict(codes)))
        print(f"Read release {2000+release} with SHA-256 {actual}", flush=True)
    return grouped, initial, source_rows, dict(date_counts), checks

def price_series(root, project):
    past = json.loads((root/"cpi-2019.json").read_text(encoding="utf-8"))
    p = project/"experiments/ce-quarterly-spending/data/market_history.json"
    archive = json.loads(p.read_text(encoding="utf-8"))["all_items"]
    assert archive["id"] == "CUUR0000SA0"
    release_dates_2019 = {"2019-12": "2020-01-14"}
    result = {f"{r['year']}-{r['period'][1:]}": (float(r["value"]), release_dates_2019.get(f"{r['year']}-{r['period'][1:]}"))
              for r in past if r["period"] != "M13"}
    for r in archive["observations"]:
        result[r["period"]] = (float(r["value"]), r["date"])
    return result, hash_file(p)

def write_csv(path, rows):
    with path.open("x", encoding="utf-8-sig", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def aggregate(grouped, initial, prices):
    rows, precision, income = [], [], []
    lookup = {}
    for q in range(START, END+1):
        for region in REGIONS:
            for age in AGES:
                records = grouped[q, (region, age)]
                ids, months, weights, values, gross, net, salary, release = zip(*records, strict=True)
                n = len(set(ids))
                months = np.array(months) / 3
                weights, values = np.array(weights), np.array(values)
                schemes = {y >= 25 for y in release}
                if len(schemes) != 1:
                    raise ValueError(f"Mixed BRR schemes: {quarter(q)}")
                den = months @ weights
                if np.any(den <= 0):
                    raise ValueError("Empty replicate denominator")
                estimates = (values.T @ weights) / den
                direct = np.average(values[:, -1] / months, weights=months * weights[:, 0])
                assert np.isclose(direct, estimates[-1, 0], atol=1e-9, rtol=0)
                assert np.allclose(estimates[:-1].sum(axis=0), estimates[-1], atol=1e-8, rtol=0)
                means = estimates[:, 0]
                factor = 4 if True in schemes else 1
                se = np.sqrt(factor * np.mean((estimates[:, 1:] - means[:, None])**2, axis=1))
                rse = 100 * se / np.abs(means)
                v = Counter()
                for key, weight in zip(ids, months * weights[:, 0], strict=True):
                    v[key] += weight
                kish = sum(v.values())**2/sum(x*x for x in v.values())
                yearmonth = [(m, w[0]) for m, w in zip(months, weights, strict=True)]
                assert sum(m*w for m,w in yearmonth) > 0
                def available_average(series):
                    ok = np.array([x is not None for x in series])
                    if not ok.any():
                        return None, 0
                    return round(float(np.average(np.array(series, dtype=float)[ok],
                                                  weights=(months*weights[:, 0])[ok])), 2), int(ok.sum())
                income_fields = {}
                for k, series in zip(("pretax", "estimated_aftertax", "salary_before_deductions"),
                                     (gross, net, salary), strict=True):
                    value, count = available_average(series)
                    income_fields[f"{k}_annual_usd"] = value
                    income_fields[f"{k}_interview_n"] = count
                qc = "shutdown_affected" if q in AFFECTED else "ordinary"
                phase = "extra_history" if q < ORIGIN-6 else "initialization" if q < ORIGIN else "holdout"
                key = {"quarter": quarter(q), "region": REGIONS[region], "age_group": age}
                row = {**key, "phase": phase, "coverage_status": qc, "interview_n": len(ids),
                       "distinct_cuid_n": n, "effective_n_kish": round(kish, 2),
                       "weighted_cu": round(den[0]), **dict(zip(MEASURES, map(lambda x: round(float(x), 2), means), strict=True)),
                       **income_fields}
                lookup[q, region, age] = row
                rows.append(row)
                for i, metric in enumerate(MEASURES):
                    precision.append({**key, "coverage_status": qc, "metric": metric, "interview_n": len(ids),
                                      "distinct_cuid_n": n, "effective_n_kish": round(kish, 2),
                                      "standard_error_usd": round(float(se[i]), 2),
                                      "rse_pct": round(float(rse[i]), 2),
                                      "rse_below_25_pct": bool(rse[i] < 25), "replicate_method": "Fay BRR" if factor == 4 else "BRR"})
                if q in {ORIGIN-1, ORIGIN-3}:
                    prestart = np.array(initial[q, (region, age)], dtype=float)
                    initial_fields = {}
                    for i, name in enumerate(("pretax", "estimated_aftertax", "salary_before_deductions"), 1):
                        valid = np.isfinite(prestart[:, i])
                        if not valid.any():
                            raise ValueError(f"No starting income for {key}: {name}")
                        initial_fields[f"{name}_annual_usd"] = round(float(np.average(
                            prestart[valid, i], weights=prestart[valid, 0])), 2)
                        initial_fields[f"{name}_interview_n"] = int(valid.sum())
                    income.append({"for_start": quarter(q+1), "interview_quarter": quarter(q),
                                   "region": key["region"], "age_group": key["age_group"], **initial_fields})
    for q in range(START, END+1):
        eligible = sorted((m, val) for m,(val,day) in prices.items() if day and day < qstart(q))[-3:]
        for region in REGIONS:
            for age in AGES:
                row = lookup[q, region, age]
                factors = []
                for tag, origin in (("cpi", ORIGIN), ("shifted_cpi", ORIGIN-2)):
                    base = sorted((m,val) for m,(val,day) in prices.items() if day and day < qstart(origin-1))[-3:]
                    valid = q >= origin and len(eligible) == len(base) == 3
                    scale = (sum(v for _,v in eligible)/sum(v for _,v in base)) if valid else None
                    factors.append((tag, scale))
                    for measure in MEASURES:
                        anchor = lookup[origin-1, region, age][measure]
                        row[f"{tag}_{measure}"] = round(anchor * scale, 2) if valid else None
                row["cpi_months_at_cutoff"] = "|".join(m for m,_ in eligible) if len(eligible) == 3 else ""
                row["cpi_primary_ratio"] = round(factors[0][1], 8) if factors[0][1] is not None else None
    return rows, precision, income, lookup

def fmt_dollar(value, _):
    return f"${value/1000:,.1f}k" if abs(value) < 5000 else f"${value/1000:,.0f}k"

def plot_panel(ax, data, metric, color):
    x = np.arange(len(data))
    actual = np.array([r[metric] for r in data])
    baseline = [np.nan if r[f"cpi_{metric}"] is None else r[f"cpi_{metric}"] for r in data]
    clean = [i for i,r in enumerate(data) if r["coverage_status"] == "ordinary"]
    bad = [i for i,r in enumerate(data) if r["coverage_status"] != "ordinary"]
    ax.plot(x[clean], actual[clean], color=color, linewidth=1.7, marker="o", markersize=2.2)
    if bad:
        ax.scatter(x[bad], actual[bad], s=23, edgecolors=color, facecolors="white", zorder=4)
    ax.plot(x, baseline, color=color, linewidth=1.45, linestyle=(0, (4, 2)), alpha=.76)
    ax.axvspan(-.5, 5.5, color="#dbeaf2", alpha=.52, lw=0)
    ax.axvspan(23.5, 25.5, color="#ffedc8", alpha=.6, lw=0)
    ax.set_xlim(-.35, 25.35)
    ax.set_xticks([2, 6, 10, 14, 18, 22], ["2020","2021","2022","2023","2024","2025"])
    ax.tick_params(axis="both", labelsize=8, color="#9bacb7")
    ax.yaxis.set_major_formatter(FuncFormatter(fmt_dollar))
    ax.grid(axis="y", alpha=.22)
    ax.spines[["top","right"]].set_visible(False)
    ax.spines[["bottom","left"]].set_color("#a3b2be")

def render(root, lookup):
    from matplotlib.lines import Line2D
    def decorate(fig, title, subtitle):
        fig.text(.065,.965,title,fontsize=23,weight="bold",color="#163145",va="top")
        fig.text(.065,.922,subtitle,fontsize=11,color="#425e70",va="top")
        fig.legend(handles=[Line2D([0],[0],color="#205d86",label="CE survey mean"),
                            Line2D([0],[0],color="#205d86",ls="--",label="CPI-only baseline"),
                            Line2D([0],[0],color="#205d86",marker="o",mfc="white",ls="None",
                                   label="Shutdown-affected estimate")],
                   loc="upper left",bbox_to_anchor=(.06,.902),ncol=3,frameon=False,fontsize=10)
        fig.text(.065,.031,"Blue shading = six initialization quarters. Amber = 2025 Q3–Q4 survey disruption. "
                           "Nominal USD per consumer unit.",fontsize=9,color="#425e70")
    def data(region, age):
        return [lookup[q,region,age] for q in range(ORIGIN-6, END+1)]
    fig, axs = plt.subplots(4,2,figsize=(14,12.5),facecolor="white")
    fig.subplots_adjust(left=.078,right=.972,top=.841,bottom=.085,hspace=.66,wspace=.2)
    decorate(fig,"Quarterly total spending","Four U.S. Census regions × two reference-person age groups")
    for i,region in enumerate(REGIONS):
        for j,age in enumerate(AGES):
            ax = axs[i,j]
            plot_panel(ax,data(region,age),"total","#205d86" if j==0 else "#9c4825")
            ax.set_title(f"{REGIONS[region]} · {age}",loc="left",fontsize=11,weight="bold")
    fig.savefig(root/"total-spending.png",dpi=160)
    plt.close(fig)
    for age in AGES:
        fig, axs = plt.subplots(8,4,figsize=(20,19),facecolor="white")
        fig.subplots_adjust(left=.067,right=.976,top=.86,bottom=.063,hspace=.65,wspace=.43)
        decorate(fig,"Quarterly spending by category",f"Reference-person age {age} · each panel has its own USD scale")
        for i,(metric,label) in enumerate(zip(MEASURES[:-1],LABELS,strict=True)):
            for j,region in enumerate(REGIONS):
                ax = axs[i,j]
                plot_panel(ax,data(region,age),metric,"#205d86" if age=="45-54" else "#9c4825")
                ax.set_title(f"{REGIONS[region]} · {label}" if i==0 else label,loc="left",fontsize=9,weight="bold")
                if i<7: ax.tick_params(axis="x",labelbottom=False)
        fig.savefig(root/("categories-"+age.replace("+","-plus")+".png"),dpi=155)
        plt.close(fig)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("project", type=Path)
    args = parser.parse_args()
    print(f"Python {sys.version.split()[0]}, numpy {np.__version__}, matplotlib {matplotlib.__version__}",flush=True)
    grouped, initial, sources, dates, checks = read_microdata(args.input_dir)
    prices, price_hash = price_series(args.input_dir, args.project)
    rows, precision, income, lookup = aggregate(grouped, initial, prices)
    assert len(rows) == 224 and len(precision) == 2016 and len(income) == 16
    root = args.output_dir
    root.mkdir()
    write_csv(root/"quarterly-spending.csv", rows)
    write_csv(root/"sample-and-precision.csv", precision)
    write_csv(root/"initial-income.csv", income)
    write_csv(root/"cpi-inputs.csv", [{"month": month, "index": value, "release_date": published}
                                      for month, (value, published) in sorted(prices.items())])
    render(root,lookup)
    records = [r for r in rows if r["phase"] != "extra_history"]
    ordinary = [r for r in records if r["coverage_status"]=="ordinary"]
    complete = [r for r in precision if r["coverage_status"]=="ordinary" and r["quarter"] not in {"2019 Q1","2019 Q2"}]
    summaries = {}
    for region in REGIONS.values():
        for age in AGES:
            selected = [r for r in ordinary if r["region"]==region and r["age_group"]==age]
            now = [r for r in complete if r["region"]==region and r["age_group"]==age]
            checks_per_measure = {m: sum(not r["rse_below_25_pct"] for r in now if r["metric"]==m) for m in MEASURES}
            summaries[f"{region} {age}"] = dict(n_min=min(r["distinct_cuid_n"] for r in selected),
                                              n_max=max(r["distinct_cuid_n"] for r in selected),
                                              effective_n_min=min(r["effective_n_kish"] for r in selected),
                                              rse_flags=checks_per_measure)
    metrics = dict(
        sources=[dict(release=2000+y, sha256=h) for y,h in PINS.items()], files=sources,
        market_history_sha256=price_hash, cpi_2019_sha256=hash_file(args.input_dir/"cpi-2019.json"),
        cpi_source="BLS national all-items unadjusted CPI-U CUUR0000SA0",
        counts=dict(primary_initialization=48, primary_holdout=160,
                    ordinary_primary_holdout=144, affected_primary_holdout=16,
                    shifted_initialization=48, shifted_holdout=160),
        data_checks=dict(checks), interview_month_counts=dates, summaries=summaries,
        all_rows=len(rows), all_precision_rows=len(precision),
        rse_flags_ordinary_primary=sum(not r["rse_below_25_pct"] for r in complete),
        max_total_rse_ordinary_primary=max(r["rse_pct"] for r in complete if r["metric"]=="total"),
        min_affected_n=min(r["distinct_cuid_n"] for r in records if r["coverage_status"]=="shutdown_affected"))
    (root/"source-and-checks.json").write_text(json.dumps(metrics,indent=2),encoding="utf-8")
    print(json.dumps({k:v for k,v in metrics.items() if k not in {"sources","files","interview_month_counts"}},indent=2),flush=True)

if __name__ == "__main__":
    main()
