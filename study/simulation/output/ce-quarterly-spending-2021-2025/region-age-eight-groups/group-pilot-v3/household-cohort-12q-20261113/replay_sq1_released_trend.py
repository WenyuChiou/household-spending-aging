"""Test a released CE spending-level update on the fixed SQ1 cohorts."""
from collections import defaultdict
from math import exp, log
from pathlib import Path
from statistics import mean, median
import sys

sys.dont_write_bytecode = True
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.ticker import FuncFormatter

from report_quarterly_variation import csv_rows, sha
from run_warmup import KEYS, MARKET, group, read, release, write
from simulate_housing_variability import budget
from fit_extended_ce_history import get_vintages, inflation
from replay_sq1_long_run import GROUPS, REFERENCE, REPLAY, ROOT, TARGETS, inputs, ordinal, table


METHODS = ("current", "price_rule", "categories_only", "released_level", "released_trend")
HIST = ROOT/"quarterly-historical-ce-v2/historic-quartiles.csv"
HIST_CPI = ROOT/"quarterly-historical-ce-v1/cpiaucns-2015-2020.csv"


def target_levels(vintage, settings, g, q):
    plan = settings[q]
    for_period = [(h, real, available) for h,(real, available) in sorted(vintage[g].items())
                  if h < q and available < plan["cutoff"] and not h.startswith("2020")]
    if len(for_period) < 4:
        return {}, for_period
    # Use the latest 8 available quarters for level and the most recent
    # eight exact same-season pairs for a less noisy, season-neutral slope.
    recent = for_period[-8:]
    past_by_period = {ordinal(h): real for h,real,_ in for_period}
    growth = [real-past_by_period[ordinal(h)-4] for h,real,_ in recent
              if ordinal(h)-4 in past_by_period]
    trend = float(np.clip(median(growth), -.12, .12)) if growth else 0.
    price = plan["prices"][-1][1][0]
    flat = exp(median(real for _,real,_ in recent))*price
    slope = exp(median(real + trend*(ordinal(q)-ordinal(h))/4 for h,real,_ in recent))*price
    return {"released_level": flat, "released_trend": slope},for_period


def replay(cohort, prior_paths, category_baskets, vintage):
    profiles, _, settings, values, _ = cohort
    household, paths, dates = [], [], []
    for (g,q), sample in sorted(values.items()):
        prev = prior_paths[g,q]
        stat = {k:v for k,v in prev.items() if k in ("region","age_group","quarter","households")}
        stat.update({k:float(prev[k]) if prev[k] else None for k in ("actual","price_rule")})
        targets, known = target_levels(vintage,settings,g,q)
        assert all(d<settings[q]["cutoff"] and h<q for h,_,d in known)
        old_median = float(prev["current"])
        arms = defaultdict(list)
        for identity,(base,cap) in sorted(sample.items()):
            categories = category_baskets[g,q,identity]
            for method in ("current",*METHODS[2:]):
                basket = base
                limit = cap
                if g in TARGETS and q >= "2021 Q1":
                    if method == "categories_only":
                        basket = categories
                    elif method in targets:
                        # Preserve within-group differences and the calibrated
                        # category mix. One shared level multiplier per cohort.
                        center = float(prev["categories_only"])
                        basket = budget(categories * targets[method]/center,cap)[0]
                assert np.isfinite(basket).all() and basket.min() >= 0 and basket.sum() <= limit+.02
                arms[method].append(float(basket.sum()))
                household.append({"region":g[0],"age_group":g[1],"quarter":q,"sample_id":identity,
                                  "method":method,"cap_usd":limit,**dict(zip(KEYS,map(float,basket),strict=True)),
                                  "total":float(basket.sum())})
        for m, estimates in arms.items():
            assert len(estimates)==25
            lo, mid, hi = np.quantile(estimates,(.25,.50,.75))
            stat.update({m:float(mid),f"{m}_p25":float(lo),f"{m}_p75":float(hi)})
        assert abs(stat["current"]-old_median)<.011
        assert abs(stat["categories_only"]-float(prev["categories_only"]))<.011
        paths.append(stat)
        if g in TARGETS:
            dates.append({"region":g[0],"age_group":g[1],"quarter":q,"cutoff":settings[q]["cutoff"],
                          "latest_spending_quarter":max((h for h,_,_ in known),default=""),
                          "latest_input_publication":max((d for _,_,d in known),default=""),
                          "known_quarters":len(known),"latest_level_usd":targets.get("released_level"),
                          "projected_level_usd":targets.get("released_trend")})
    assert len(paths)==192 and len(household)==19200 and len(profiles)==200
    return paths,household,dates


def score(paths, rule):
    bins = defaultdict(list)
    metrics,rolling = [],[]
    for row in paths:
        if row["actual"] is not None:
            bins[group(row)].append(row)
    for g, rows in bins.items():
        series = [{"region":g[0],"age_group":g[1],"quarter":r["quarter"],
                   **{m:mean(k[m] for k in rows[i-3:i+1]) for m in ("actual",*METHODS)}}
                  for i,r in enumerate(rows) if i>=3]
        assert len(series)==15 and series[-1]["quarter"]==rule["end"]
        rolling.extend(series)
        primary = [r for r in series if r["quarter"]>=rule["primary_start"]]
        late = [r for r in series if r["quarter"]>=rule["latest_start"]]
        assert len(primary)==10 and len(late)==3
        early = next(r for r in series if r["quarter"]==rule["growth_base"])
        end = series[-1]
        actual_growth = 100*(end["actual"]/early["actual"]-1)
        def nmae(window,key):
            return 100*sum(abs(r[key]-r["actual"]) for r in window)/sum(r["actual"] for r in window)
        for m in METHODS:
            model_growth = 100*(end[m]/early[m]-1)
            growth_error = abs(model_growth-actual_growth)
            current_nmae = nmae(primary,m)
            late_nmae = nmae(late,m)
            tolerance = (current_nmae<=rule["nmae_max_pct"] and late_nmae<=rule["latest_nmae_max_pct"]
                         and growth_error<=rule["growth_error_max_pp"])
            improvement = current_nmae <= min(nmae(primary,"current"),nmae(primary,"price_rule"))+1e-9
            metrics.append({"region":g[0],"age_group":g[1],"method":m,"primary_nmae_pct":current_nmae,
                            "late_nmae_pct":late_nmae,"bls_3yr_growth_pct":actual_growth,
                            "model_3yr_growth_pct":model_growth,"growth_error_pp":growth_error,
                            "bls_final_usd":end["actual"],"model_final_usd":end[m],
                            "tolerances_met":tolerance,"matches_or_beats_both_baselines":improvement,
                            "retrospective_gate":tolerance and improvement,"independent_validation":"not_run"})
    return metrics,rolling


def plot(rolling, root):
    fig,axes = plt.subplots(3,1,figsize=(10.6,8.4),sharex=True)
    variants = (("actual","BLS CE","#20395a","-"),
                ("current","Original replay","#858078","--"),
                ("categories_only","Category update","#00786e",":"),
                ("released_trend","CE trend with category mix","#ae4d1b","-"))
    for g,ax in zip(GROUPS,axes,strict=True):
        rs = [r for r in rolling if group(r)==g]
        for m,label,color,style in (variants if g in TARGETS else variants[:2]):
            ax.plot(range(len(rs)),[r[m] for r in rs],label=label,color=color,ls=style,
                    lw=2,marker="o" if m=="actual" else None,ms=3)
        ax.set_title(f"{g[0]} · ages {g[1].replace('-','–')}" + (" · fixed comparison" if g not in TARGETS else ""),
                     loc="left",weight="bold",fontsize=12)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v,_:chr(36)+f"{v/1000:g}k"))
        ax.set_xticks([0,4,8,12,14],["2021 Q4","2022 Q4","2023 Q4","2024 Q4","2025 Q2"])
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",alpha=.2)
    fig.suptitle("Long-run household spending",x=.094,y=.977,ha="left",fontsize=20,weight="bold")
    h,l = axes[0].get_legend_handles_labels()
    fig.legend(h,l,loc="upper left",bbox_to_anchor=(.084,.938),ncol=4,frameon=False,fontsize=9)
    fig.text(.095,.03,"Four-quarter average of group medians. Nominal U.S. dollars per quarter.",fontsize=9)
    fig.subplots_adjust(left=.095,right=.975,top=.844,bottom=.09,hspace=.43)
    fig.savefig(root,dpi=160,facecolor="white")
    plt.close(fig)


def main(prior,out):
    rule_path = ROOT/"sq1-long-trend-criteria.v1.json"
    qpath, hpath = (prior/f for f in ("quarterly-paths.csv","household-paths.csv"))
    receipt = read(prior/"receipt.json")
    assert all(sha(p)==receipt["outputs"][p.name] for p in (qpath,hpath))
    assert sha(HIST)==read(HIST.with_name("receipt.json"))["outputs"][HIST.name]
    cohort = inputs()
    old_paths = {(group(r),r["quarter"]):r for r in csv_rows(qpath)}
    category_baskets = {(group(r),r["quarter"],r["sample_id"]):np.array([float(r[k]) for k in KEYS])
                        for r in csv_rows(hpath) if r["method"]=="categories_only"}
    data = {(g,q): {"actual":r["actual"]} for (g,q),r in cohort[-1].items()}
    prices = inflation(HIST_CPI)
    vintage = get_vintages(data,HIST,prices)
    paths, household, dates = replay(cohort,old_paths,category_baskets,vintage)
    edit = {g:{q:(value + 2 if q >= "2023 Q4" else value,d) for q,(value,d) in seq.items()}
            for g,seq in vintage.items()}
    altered, later_household, later_dates = replay(cohort,old_paths,category_baskets,edit)
    assert (paths,household,dates)==(altered,later_household,later_dates)
    frozen = defaultdict(dict)
    for r in household:
        g = group(r)
        if g not in TARGETS or r["quarter"]<"2021 Q1":
            frozen[g,r["quarter"],r["sample_id"]][r["method"]] = tuple(r[k] for k in ("total","cap_usd",*KEYS))
    assert len(frozen)==3800 and all(len(v)==4 and len(set(v.values()))==1 for v in frozen.values())
    metrics, rolling = score(paths,read(rule_path))
    out.mkdir()
    for name,rows in (("quarterly-paths.csv",paths),("household-paths.csv",household),
                       ("four-quarter-average.csv",rolling),("sq1-metrics.csv",metrics),
                       ("information-cutoffs.csv",dates)):
        table(out/name,rows)
    plot(rolling,out/"four-quarter-spending.png")
    write(out/"receipt.json",{"households":200,"fixed_households_per_group":25,
          "new_gemma_calls":0,"preserved_household_quarters":len(frozen),
          "unavailable_ce_perturbation_matches":len(household),
          "inputs":{str(p):sha(p) for p in (rule_path,HIST,HIST_CPI,MARKET,REFERENCE,REPLAY,qpath,hpath)},
          "outputs":{p.name:sha(p) for p in sorted(out.iterdir())}})
    for r in metrics:
        if group(r) in GROUPS:
            print(r["region"],r["age_group"],r["method"],
                  *(round(r[k],2) for k in ("primary_nmae_pct","late_nmae_pct","model_3yr_growth_pct",
                                            "growth_error_pp","model_final_usd")),r["retrospective_gate"])
    print(len(household),"checked household forecasts;",len(frozen),"same start or unchanged quarters.")


if __name__=="__main__":
    main(*(Path(x) for x in sys.argv[1:]))
