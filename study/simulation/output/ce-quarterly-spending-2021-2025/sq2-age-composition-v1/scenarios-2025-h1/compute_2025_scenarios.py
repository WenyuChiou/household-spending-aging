"""Reweight verified SQ1 household paths under 2025 first-half age scenarios."""
import argparse
import csv
from collections import Counter, defaultdict
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sys
from zipfile import ZipFile

import fitz
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter
import numpy as np

HERE = Path(__file__).resolve().parent
SQ2 = HERE.parent
FROZEN = SQ2 / "calculate_sq2.py"
ARIAL = SQ2 / "comparison-v1" / "render_us_spending_arial.py"
QUARTERS = ("2025 Q1", "2025 Q2")
ACTIVE = ("45–54", "65+")
N_BOOT = 12000
SEED = 202501


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pin(path, hash_value):
    if sha(path) != hash_value:
        raise ValueError(f"Input hash mismatch: {path}")


def load(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def survey_cells(sq2, builder, regions):
    cells = defaultdict(lambda: np.zeros(9))
    n = Counter()
    members = []
    region_codes = {str(code): name for code, name in builder.REGIONS.items()}
    archive_name = "ce25.zip"
    path = sq2.COHORT / "source" / archive_name
    pin(path, builder.PINS[25])
    with ZipFile(path) as archive:
        for name in sorted(archive.namelist()):
            if not re.search(r"/fmli25(?:1x|2|3)\.csv$", name):
                continue
            members.append(name)
            for row in builder.records(archive, name):
                interview = int(row["QINTRVYR"])*12 + int(row["QINTRVMO"]) - 1
                months_by_quarter = Counter(month//3 for month in range(interview-3, interview))
                for period, months in months_by_quarter.items():
                    quarter = builder.quarter(period)
                    if quarter not in QUARTERS:
                        continue
                    age = sq2.interview_age(builder.number(row, "AGE_REF"))
                    if age is None:
                        n["missing_age"] += 1
                        continue
                    region = region_codes.get(row["REGION"].strip(), "Withheld")
                    suffix = "CQ" if period == interview//3 else "PQ"
                    fields = ("HOUS", "GROCER", "FDAWAY", "TRANS", "HEALTH", "PERINS", "ENTERT", "TOTEXP")
                    values = [builder.number(row, field+suffix) for field in fields]
                    if None in values:
                        n["missing_summary"] += 1
                        continue
                    *categories, total = values
                    weight = builder.number(row, "FINLWT21")
                    assert weight is not None and weight > 0
                    cells[quarter, age, region] += weight * np.array(
                        [*categories, total-sum(categories), months/3])
                    n["all"] += 1
                    n["region_withheld"] += region not in regions
    assert len(members) == 3
    return cells, members, n


def replay_rows(sq2, regions):
    rows = defaultdict(dict)
    pin(sq2.PATHS, sq2.PATHS_SHA)
    for row in csv_rows(sq2.PATHS):
        if row["quarter"] not in QUARTERS:
            continue
        key = row["quarter"], row["age_group"].replace("-", "–"), row["region"]
        assert key[1] in ACTIVE and key[2] in regions
        assert row["sample_id"] not in rows[key]
        values = np.array([float(row[category]) for category in sq2.KEYS])
        assert np.all(np.isfinite(values)) and np.all(values >= 0)
        assert abs(values.sum()-float(row["total"])) < .051
        rows[key][row["sample_id"]] = values
    assert len(rows) == 16 and all(len(group) == 25 for group in rows.values())
    for age in ACTIVE:
        for region in regions:
            assert rows[QUARTERS[0], age, region].keys() == rows[QUARTERS[1], age, region].keys()
    assert len({i for group in rows.values() for i in group}) == 200
    return rows


def assemble(sq2, survey, replay, regions):
    weights = np.array([sum(survey[q, age, region][-1] for q in QUARTERS
                            for region in (*regions, "Withheld")) for age in sq2.AGES])
    assert np.all(weights > 0)
    annual_profiles = np.zeros((2, len(sq2.AGES), 8))
    exposure = np.zeros_like(annual_profiles)
    samples = {}
    for a, age in enumerate(sq2.AGES):
        for j, q in enumerate(QUARTERS):
            observed = sum(survey[q, age, region] for region in (*regions, "Withheld"))
            assert observed[-1] > 0
            exposure[j, a] = observed[:-1] / observed[-1]
            if age not in ACTIVE:
                annual_profiles[j, a] = exposure[j, a]
                continue
            population = sum(survey[q, age, region][-1] for region in regions)
            assert population > 0
            for region in regions:
                region_weight = survey[q, age, region][-1] / population
                IDs = sorted(replay[q, age, region])
                matrix = np.array([replay[q, age, region][id_] for id_ in IDs])
                annual_profiles[j, a] += region_weight*matrix.mean(axis=0)
                samples.setdefault((a, region), []).append(region_weight*matrix)
    return weights, annual_profiles, samples, exposure


def verify_frozen_cells(sq2, survey, regions):
    frozen = sq2.REGION_STUDY / "quarterly-spending.csv"
    pin(frozen, "1d0cc2f8f87fe8303ca4fa0356e3035ec614fa6b0346f135186e424c86eb1469")
    checked = 0
    for row in csv_rows(frozen):
        if row["quarter"] not in QUARTERS or row["region"] not in regions:
            continue
        ar = survey[row["quarter"], row["age_group"].replace("-", "–"), row["region"]]
        assert ar[-1] > 0
        means = ar[:-1]/ar[-1]
        assert np.allclose(means, [float(row[k]) for k in sq2.KEYS], atol=.006, rtol=0), row
        assert abs(float(row["total"])-means.sum()) <= .006
        assert abs(float(row["weighted_cu"])-ar[-1]) <= .51
        checked += 1
    assert checked == 16
    return checked


def summarize(sq2, counts, quarterly, samples, observed):
    profiles = quarterly.sum(axis=0)
    rng = np.random.default_rng(SEED)
    boot = np.broadcast_to(profiles, (N_BOOT, *profiles.shape)).copy()
    for a, age in enumerate(sq2.AGES):
        if age not in ACTIVE:
            continue
        bands = []
        for (index, _), matrices in samples.items():
            if index != a:
                continue
            selections = rng.integers(0, 25, (N_BOOT, 25))
            family_paths = sum(matrices)
            bands.append(family_paths[selections].mean(axis=1))
        boot[:,a] = sum(bands)
    rows = []
    scenarios = []
    quarter_rows = []
    base = sq2.age_weights(counts, 0)
    benchmark = base @ observed.sum(axis=0)
    baseline = base @ profiles
    assert np.isfinite(profiles).all()
    assert np.allclose(profiles.sum(axis=1), quarterly.sum(axis=(0,2)))
    labels = (sq2.LABELS[0], "Groceries", *sq2.LABELS[2:])
    for shift in (0, 5, 10, 15):
        weights = sq2.age_weights(counts, shift)
        h1 = weights @ profiles
        q_values = np.einsum("a,qac->qc", weights, quarterly)
        boot_h1 = weights @ boot
        center = np.r_[h1, h1.sum()]
        boot_vals = np.column_stack((boot_h1, boot_h1.sum(axis=1)))
        lo, hi = np.quantile(boot_vals, [.025,.975], axis=0)
        assert np.allclose(q_values.sum(axis=0), h1)
        assert np.allclose(h1-baseline, shift/100*(profiles[-1]-profiles[3]))
        scenarios.append(dict(increase_pp=shift, age_45_54_pct=100*weights[3], age_65_plus_pct=100*weights[-1],
                              other_ages_pct=100*sum(np.delete(weights,[3,5])),
                              h1_usd_per_cu=center[-1], difference_vs_base_usd=center[-1]-baseline.sum()))
        for i, label in enumerate((*labels, "Total")):
            rows.append(dict(increase_pp=shift, category=label, h1_usd_per_cu=center[i],
                             difference_vs_base_usd=center[i]-np.r_[baseline, baseline.sum()][i],
                             share_pct=100*center[i]/center[-1], lower_95_usd=lo[i], upper_95_usd=hi[i]))
        for j, quarter in enumerate(QUARTERS):
            for category, value in zip((*labels, "Total"), np.r_[q_values[j], q_values[j].sum()], strict=True):
                quarter_rows.append(dict(increase_pp=shift, quarter=quarter, category=category, usd_per_cu=value))
    details = [dict(age=age, observed_age_weight_pct=100*w, **dict(zip(sq2.KEYS, v, strict=True)))
               for age,w,v in zip(sq2.AGES,base,profiles, strict=True)]
    return rows, scenarios, quarter_rows, details, benchmark


def draw(rows, scenarios, output):
    data = [row for row in rows if row["category"] == "Total"]
    fig, ax = plt.subplots(figsize=(8, 5.1), facecolor="white")
    fig.subplots_adjust(left=.14,right=.96,bottom=.20,top=.79)
    positions = np.arange(4)
    values = np.array([r["h1_usd_per_cu"] for r in data])
    lo,hi = (np.array([r[field] for r in data]) for field in ("lower_95_usd", "upper_95_usd"))
    ax.bar(positions, values, width=.49, color=["#a2b5c1","#cc7746","#cc7746","#cc7746"],zorder=3)
    ax.errorbar(positions, values, yerr=[values-lo, hi-values], fmt="none",
                ecolor="#25333d", elinewidth=.95, capsize=4,zorder=4)
    for x,value,top in zip(positions, values, hi, strict=True):
        ax.annotate(f"${value:,.0f}", (x, top), xytext=(0,6), textcoords="offset points",
                    ha="center", color="#193346", weight="bold",fontsize=11)
    labels = [("Baseline" if not s["increase_pp"] else f"+{s['increase_pp']} pp")
              + f"\n{s['age_65_plus_pct']:.1f}%" for s in scenarios]
    ax.set_xticks(positions, labels)
    ax.set_ylim(0, np.ceil(hi.max()/10000)*10000+2000)
    ax.yaxis.set_major_formatter(StrMethodFormatter("${x:,.0f}"))
    ax.set_ylabel("Spending per consumer unit (USD)",color="#213947",fontsize=11)
    ax.set_xlabel("Share of consumer units aged 65+",labelpad=10,color="#213947",fontsize=11)
    ax.grid(axis="y",color="#e7eef1",lw=.8)
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, colors="#213947", labelsize=10)
    fig.text(.14,.92,"U.S. spending under LLM scenarios",weight="bold",fontsize=19,color="#193346")
    fig.text(.14,.854,"2025 Q1–Q2",fontsize=11,color="#395464")
    for ext in ("png","pdf"):
        fig.savefig(output / f"sq2-2025-h1-llm.{ext}",dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    pin(FROZEN,"3d6ddf2fbaddae5ce39e58670eee48d00242ec1556214edae995a105f75e105c")
    pin(ARIAL,"caec8127145a4c603c7532d6bcde95ff0468cc964aeaebea839de931e9e9ff84")
    sq2 = load(FROZEN)
    pin(sq2.BUILDER,sq2.BUILDER_SHA)
    builder = load(sq2.BUILDER)
    fonts = load(ARIAL).apply_arial(Path("C:/Windows/Fonts"))
    regions = list(builder.REGIONS.values())
    survey, members, n = survey_cells(sq2,builder,regions)
    verified = verify_frozen_cells(sq2,survey,regions)
    replay = replay_rows(sq2,regions)
    counts, quarterly,samples, observed = assemble(sq2,survey,replay,regions)
    rows, scenarios, quarters, profiles, benchmark = summarize(sq2,counts,quarterly,samples,observed)
    out = args.output
    out.mkdir()
    assert len(rows) == 36 and len(quarters) == 72 and len(scenarios) == 4
    builder.write_csv(out/"category-levels.csv",rows)
    builder.write_csv(out/"scenario-totals.csv",scenarios)
    builder.write_csv(out/"quarterly-levels.csv",quarters)
    builder.write_csv(out/"age-profiles-and-weights.csv",profiles)
    draw(rows,scenarios,out)
    with fitz.open(out/"sq2-2025-h1-llm.pdf") as pdf:
        pdf_fonts = {f[3].split("+")[-1] for f in pdf[0].get_fonts()}
        assert pdf_fonts == {"ArialMT","Arial-BoldMT"} and len(pdf) == 1
        for f in pdf[0].get_fonts():
            assert pdf.extract_font(f[0])[3]
        for label in ("2025 Q1", "Q2", "Baseline", "+15 pp"):
            assert label in pdf[0].get_text(), label
    receipt = dict(python=sys.version.split()[0], numpy=np.__version__, matplotlib=matplotlib.__version__,
                   model_calls=0, survey_members=members, survey_counts=dict(n), quarter_coverage=QUARTERS,
                   reproduced_interview_cells=verified, households=200, household_quarters=400,
                   bootstrap_replicates=N_BOOT, bootstrap_seed=SEED, pdf_fonts=sorted(pdf_fonts),
                   weights_source="2025 H1 Interview reference-month exposure, FINLWT21, including region withheld",
                   observed_interview_baseline_h1_for_context_usd=float(benchmark.sum()),
                   source_sha256={p.name:sha(p) for p in (sq2.PATHS, sq2.BUILDER, ARIAL, FROZEN, Path(__file__),
                       sq2.REGION_STUDY/"quarterly-spending.csv", sq2.COHORT/"source"/"ce25.zip")},
                   output_sha256={p.name:sha(p) for p in out.iterdir()}, font_sha256=fonts)
    (out/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(dict(receipt=receipt, scenarios=scenarios),indent=2),flush=True)


if __name__ == "__main__":
    main()

