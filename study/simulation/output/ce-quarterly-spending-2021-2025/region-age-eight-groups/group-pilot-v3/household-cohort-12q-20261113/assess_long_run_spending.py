"""Audit long-run spending fit from verified quarterly cohort medians."""
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean
import sys

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np


REGIONS = ("Northeast", "Midwest", "South", "West")
AGES = ("65+", "45-54")
MODELS = ("central", "gemma", "reference")
FIELDS = ("actual", *MODELS)
START = "2021 Q1"
END = "2025 Q2"
GROWTH_START = "2022 Q2"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_paths(source):
    receipt = json.loads(source.with_name("receipt.json").read_text(encoding="utf-8"))
    assert sha(source) == receipt["outputs"][source.name]
    paths = defaultdict(list)
    with source.open(encoding="utf-8-sig", newline="") as inp:
        for r in csv.DictReader(inp):
            if r["coverage"] != "ordinary":
                continue
            assert r["households"] == "25" and int(r["bls_n"]) > 0
            group = r["region"], r["age_group"]
            paths[group].append({"quarter": r["quarter"], **{k: float(r[k]) for k in FIELDS}})
    expected = [f"{y} Q{q}" for y in range(2021, 2026) for q in range(1, 5)
                if START <= f"{y} Q{q}" <= END]
    assert set(paths) == {(r, a) for r in REGIONS for a in AGES}
    assert all([r["quarter"] for r in records] == expected for records in paths.values())
    return paths


def roll(paths):
    return {group: [{"quarter": rs[i]["quarter"],
                     **{k: mean(r[k] for r in rs[i-3:i+1]) for k in FIELDS}}
                    for i in range(3, len(rs))]
            for group, rs in paths.items()}


def slope(values):
    # Log-linear CAGR, with four equally spaced quarters per year.
    return 100 * np.expm1(4 * np.polyfit(np.arange(len(values)), np.log(values), 1)[0])


def score(paths, averages):
    scores = []
    for (region, age), rs in averages.items():
        initial = next(r for r in rs if r["quarter"] == GROWTH_START)
        final = rs[-1]
        for model in MODELS:
            errors = [r[model] - r["actual"] for r in rs]
            growth_actual = 100 * (final["actual"] / initial["actual"] - 1)
            growth_model = 100 * (final[model] / initial[model] - 1)
            whole_actual = 100 * (final["actual"] / rs[0]["actual"] - 1)
            whole_model = 100 * (final[model] / rs[0][model] - 1)
            # Also compare the first half of 2021 against the first half of 2025.
            raw = paths[region, age]
            h1_actual = 100 * (mean(r["actual"] for r in raw[-2:]) /
                               mean(r["actual"] for r in raw[:2]) - 1)
            h1_model = 100 * (mean(r[model] for r in raw[-2:]) /
                              mean(r[model] for r in raw[:2]) - 1)
            annual_actual = slope([r["actual"] for r in rs])
            annual_model = slope([r[model] for r in rs])
            scores.append({"region":region, "age_group":age, "method":model,
                           "windows":len(rs), "actual_first_4q_avg_usd":rs[0]["actual"],
                           "model_first_4q_avg_usd":rs[0][model],
                           "actual_final_4q_avg_usd":final["actual"],
                           "model_final_4q_avg_usd":final[model],
                           "final_error_usd":final[model]-final["actual"],
                           "final_error_pct":100 * (final[model] / final["actual"] - 1),
                           "rolling_level_mae_usd":mean(abs(e) for e in errors),
                           "rolling_level_bias_usd":mean(errors),
                           "actual_growth_3yr_pct":growth_actual, "model_growth_3yr_pct":growth_model,
                           "growth_3yr_gap_pp":growth_model-growth_actual,
                           "actual_growth_first_to_last_pct":whole_actual,
                           "model_growth_first_to_last_pct":whole_model,
                           "actual_2021h1_to_2025h1_pct":h1_actual,"model_2021h1_to_2025h1_pct":h1_model,
                           "actual_fitted_annual_pct":annual_actual,"model_fitted_annual_pct":annual_model})
    return scores


def table(path, rows):
    with path.open("x",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def plot(averages, output):
    fig, axes = plt.subplots(4,2,figsize=(11.7,9.8),sharex=True,sharey="row")
    for i,region in enumerate(REGIONS):
        for j,age in enumerate(AGES):
            ax=axes[i,j]
            rows=averages[region,age]
            x=list(range(len(rows)))
            for key,name,color,style in (
                ("actual","BLS CE","#223e64","-"),
                ("central","Current 25-household replay","#af4c1c","-"),
                ("gemma","Original Gemma 4 12B","#6f7d83","--"),
            ):
                ax.plot(x,[r[key] for r in rows],label=name,color=color,linestyle=style,
                        lw=2.1 if key=="actual" else 1.65)
            ax.set_title(f"{region}  ·  Ages {age.replace('-', '–')}",loc="left",fontsize=10.8,weight="bold")
            ax.set_xticks([0,4,8,12,14],["2021 Q4","2022 Q4","2023 Q4","2024 Q4","2025 Q2"])
            ax.tick_params(axis="both",labelsize=8)
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v,_: chr(36) + f"{v/1000:g}k"))
            ax.spines[["top","right"]].set_visible(False)
            ax.grid(axis="y",alpha=.23)
    fig.suptitle("U.S. household spending trends by region and age",x=.084,y=.983,ha="left",fontsize=20,weight="bold")
    h,l=axes[0,0].get_legend_handles_labels()
    fig.legend(h,l,loc="upper left",bbox_to_anchor=(.077,.947),ncol=3,frameon=False,fontsize=9.5)
    fig.text(.084,.028,"Each point averages four quarterly group medians. Nominal U.S. dollars per quarter.",
             fontsize=9,color="#43505a")
    fig.subplots_adjust(left=.086,right=.973,top=.868,bottom=.097,hspace=.43,wspace=.185)
    fig.savefig(output,dpi=155,facecolor="white")
    plt.close(fig)


def main(root,out):
    paths=read_paths(root/"quarterly-paths.csv")
    rolled=roll(paths)
    scores=score(paths,rolled)
    assert len(scores)==24 and all(r["windows"]==15 for r in scores)
    assert all(len(rows)==15 and rows[0]["quarter"]=="2021 Q4" and rows[-1]["quarter"]==END
               for rows in rolled.values())
    # Check every output mean via a second implementation.
    checks=0
    for group, rs in paths.items():
        for key in FIELDS:
            other=np.convolve(np.array([r[key] for r in rs]),np.ones(4)/4,mode="valid")
            actual=[r[key] for r in rolled[group]]
            np.testing.assert_allclose(actual,other,rtol=0,atol=1e-8)
            checks+=len(actual)
    out.mkdir()
    table(out/"four-quarter-average.csv",
          [{"region":region,"age_group":age,**r} for (region,age),rs in rolled.items() for r in rs])
    table(out/"long-trend-metrics.csv",scores)
    plot(rolled,out/"long-term-spending-trend.png")
    report={"python":sys.version.split()[0],"source_sha256":sha(root/"quarterly-paths.csv"),
            "rolling_value_checks":checks,"quarterly_observations":sum(map(len,paths.values())),
            "metric_rows":len(scores),"new_model_calls":0,
            "outputs":{p.name:sha(p) for p in sorted(out.iterdir())}}
    (out/"receipt.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(f"Python {report['python']}, {checks} rolling average cross-checks, {len(scores)} metric rows")
    for r in scores:
        print(r["age_group"],r["region"],r["method"],
              *(round(r[k],2) for k in ("actual_growth_3yr_pct","model_growth_3yr_pct",
                  "actual_2021h1_to_2025h1_pct","model_2021h1_to_2025h1_pct",
                  "rolling_level_mae_usd","final_error_usd","final_error_pct",
                  "actual_fitted_annual_pct","model_fitted_annual_pct",
                  "actual_final_4q_avg_usd","model_final_4q_avg_usd")))


if __name__=="__main__":
    main(*(Path(x) for x in sys.argv[1:]))
