"""Replay the original household cohort with income and category updates."""
from collections import defaultdict
from math import exp, log, floor
from pathlib import Path
from statistics import mean
import sys

sys.dont_write_bytecode = True
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.ticker import FuncFormatter

from assess_long_run_spending import read_paths, table
from diagnose_sq1_long_run import GROUPS, ROOT, REPLAY, REFERENCE
from report_quarterly_variation import csv_rows, sha
from run_warmup import KEYS, MARKET, group, read, release, setup, write
from simulate_housing_variability import budget

TARGETS = frozenset(GROUPS[:2])
METHODS = ("current", "price_rule", "income_only", "categories_only", "combined")
WAGE = "wages_salary_past_12_months_usd"
SOCIAL = "social_security_or_railroad_past_12_months_usd"
INCOME = "pretax_income_past_12_months_usd"
# Year of first regular payment, not the SSA effective December year.
COLA = {2020: .016, 2021: .013, 2022: .059, 2023: .087, 2024: .032, 2025: .025}
SSA = "https://www.ssa.gov/oact/COLA/autoAdj.html"
ECI = "https://www.bls.gov/bls/news-release/eci.htm"
PROPENSITY = .60


def ordinal(q):
    return int(q[:4]) * 4 + int(q[-1]) - 1


def known_wage(wages, cutoff):
    return max((r for r in wages if r["date"] and r["date"] < cutoff),
               key=lambda r: r["period"], default=None)


def income_schedule(settings, market):
    wages = market["wages"]["observations"]
    start = settings["2020 Q1"]["prices"][-1][1][0]
    first = next(q for q,p in sorted(settings.items()) if known_wage(wages,p["cutoff"]))
    first_plan = settings[first]
    first_wage = float(known_wage(wages,first_plan["cutoff"])["value"])
    initial_price_ratio = first_plan["prices"][-1][1][0] / start
    schedule = {}
    for q,p in sorted(settings.items()):
        cutoff = p["cutoff"]
        price = p["prices"][-1][1][0] / start
        wage = known_wage(wages,cutoff)
        years = [y for y in COLA if 2020 < y <= int(q[:4])]
        announcements = [f"{y-1}-11-01" for y in years]  # Conservative bound after October.
        assert all(d < cutoff for d in announcements)
        ss = float(np.prod([1 + COLA[y] for y in years]))
        schedule[q] = {"price_factor": price,
                       "wage_factor": initial_price_ratio * float(wage["value"]) / first_wage if wage else price,
                       "social_factor": ss, "latest_wage_release": wage["date"] if wage else "",
                       "latest_ssa_announcement_upper_bound": max(announcements,default=""),
                       "cutoff": cutoff}
    return schedule


def income_effect(profile, limits, price, start):
    initial = float(profile[INCOME])
    wage = min(initial,max(float(profile[WAGE] or 0),0))
    social = min(initial-wage,max(float(profile[SOCIAL] or 0),0))
    remainder = initial-wage-social
    estimate = wage*limits["wage_factor"] + social*limits["social_factor"] + remainder*price
    difference = (estimate-initial*price)/4
    updated_cap = floor(max(1.25*start*price,estimate/4))
    return difference,updated_cap


def category_targets(survey, settings):
    inputs = defaultdict(dict)
    for r in survey:
        g,q = group(r),r["quarter"]
        if g not in TARGETS or r["measure"]=="total":
            continue
        assert r["available"] == release(q)
        inputs[g].setdefault(q,{})[r["measure"]] = float(r["coherent_median_allocation"])
    result = {}
    for g, records in inputs.items():
        for q, plan in sorted(settings.items()):
            cutoff = plan["cutoff"]
            known = [h for h in sorted(records) if h<q and release(h)<cutoff][-8:]
            target = None
            if q >= "2021 Q1" and len(known)>=4:
                price = np.array([settings[h]["prices"][-1][1][0] for h in known])
                y = np.array([[records[h][k] for k in KEYS] for h in known]) / price[:,None]
                assert np.isfinite(y).all() and y.min()>0
                x = np.array([(ordinal(h)-ordinal(known[-1]))/4 for h in known])
                if len(known)>=6:
                    # Shrink the log slope using two years of ridge precision.
                    xc = x-x.mean()
                    logged = np.log(y)
                    slope = np.clip(xc @ logged/(xc @ xc + 2),-.15,.15)
                    lead = (ordinal(q)-ordinal(known[-1]))/4
                    center = np.exp(logged.mean(axis=0) + slope*(lead-x.mean()))
                else:
                    center = np.median(y,axis=0)
                target = center*plan["prices"][-1][1][0]
            result[g,q] = target, known
    return result


def inputs():
    profiles,starts,settings = setup()
    assert len(profiles)==200
    values = defaultdict(dict)
    original = read_paths(REFERENCE)
    ordinary = {(g,r["quarter"]):r for g,rs in original.items() for r in rs}
    for r in csv_rows(REPLAY):
        if r["method"]=="existing":
            g,q = group(r),r["quarter"]
            assert r["sample_id"] not in values[g,q]
            values[g,q][r["sample_id"]] = (np.array([float(r[k]) for k in KEYS]),float(r["cap"]))
    assert len(values)==192 and all(len(v)==25 for v in values.values())
    return profiles,starts,settings,values,ordinary


def run(data, survey, market):
    profiles,starts,settings,values,ordinary = data
    schedule = income_schedule(settings, market)
    categories = category_targets(survey,settings)
    groups = {g:[p for p in profiles if group(p)==g] for g in starts}
    paths, household, stamps = [],[],[]
    for (g,q),sample in sorted(values.items()):
        plan = schedule[q]
        price = plan["price_factor"]
        people = groups[g]
        base = np.stack([sample[p["sample_id"]][0] for p in people])
        target, known = categories.get((g,q),(None,[]))
        middle = np.median(base,axis=0)
        ratios = np.ones(len(KEYS))
        if target is not None:
            assert np.all(middle>0)
            ratios = np.clip(target/middle,.50,2.5)**.75
        values_by_method = defaultdict(list)
        deltas, cap_hits = [],0
        for i,p in enumerate(people):
            identity = p["sample_id"]
            existing, cap = sample[identity]
            resource, new_cap = 0.,cap
            if g in TARGETS and q >= "2021 Q1":
                resource,new_cap = income_effect(p,plan,price,sum(starts[g]))
            amount = existing.sum()
            assert amount>0
            impact = max(.2,1 + PROPENSITY*resource/amount)
            for method,basket,limit in (
                ("current",existing,cap),
                ("income_only",existing*impact,new_cap),
                ("categories_only",existing*ratios,cap),
                ("combined",existing*ratios*impact,new_cap),
            ):
                frozen = g not in TARGETS or q<"2021 Q1" or method=="current"
                predicted, capped = (existing,False) if frozen else budget(basket,limit)
                assert np.all(predicted>=0) and predicted.sum()<=limit+.02
                if frozen:
                    assert limit==cap and np.array_equal(predicted,existing)
                values_by_method[method].append(float(predicted.sum()))
                cap_hits += int(method=="combined" and capped)
                household.append({"region":g[0],"age_group":g[1],"quarter":q,"sample_id":identity,
                                  "method":method,"cap_usd":limit,"total":float(predicted.sum()),
                                  **dict(zip(KEYS,map(float,predicted),strict=True))})
            deltas.append(resource)
        observed = ordinary.get((g,q),{})
        row = {"region":g[0],"age_group":g[1],"quarter":q,"actual":observed.get("actual"),
               "price_rule":observed.get("reference"),"households":len(people)}
        for m,series in values_by_method.items():
            p25,mid,p75 = np.quantile(series,(.25,.5,.75))
            row.update({m:float(mid),f"{m}_p25":float(p25),f"{m}_p75":float(p75)})
        if observed:
            assert abs(row["current"]-observed["central"])<.011
        paths.append(row)
        if g in TARGETS:
            stamps.append({"region":g[0],"age_group":g[1],"quarter":q,**plan,
                           "training_quarters":len(known),"last_ce_quarter":max(known,default=""),
                           "last_ce_release":max((release(h) for h in known),default=""),
                           "median_resource_change_vs_cpi_usd":float(np.median(deltas)),
                           "combined_households_capped":cap_hits})
    assert len(household)==4*4800
    return paths,household,stamps


def comparisons(paths, rule):
    grouped = defaultdict(list)
    for r in paths:
        if r["actual"] is not None:
            grouped[group(r)].append(r)
    rolling, output = [],[]
    for g, rs in grouped.items():
        assert len(rs)==18
        series = [{"region":g[0],"age_group":g[1],"quarter":r["quarter"],
                   **{m:mean(h[m] for h in rs[i-3:i+1]) for m in ("actual",*METHODS)}}
                  for i,r in enumerate(rs) if i>=3]
        rolling.extend(series)
        primary = [r for r in series if r["quarter"]>=rule["primary_start"]]
        latest = [r for r in series if r["quarter"]>=rule["latest_start"]]
        assert len(primary)==10 and len(latest)==3 and series[-1]["quarter"]==rule["end"]
        first = next(r for r in series if r["quarter"]==rule["growth_base"])
        last = series[-1]
        def nmae(rows,m):
            return 100*sum(abs(r[m]-r["actual"]) for r in rows)/sum(r["actual"] for r in rows)
        for m in METHODS:
            actual_growth = 100*(last["actual"]/first["actual"]-1)
            model_growth = 100*(last[m]/first[m]-1)
            primary_score = nmae(primary,m)
            latest_score = nmae(latest,m)
            gap = abs(actual_growth-model_growth)
            passes = (primary_score<=rule["nmae_max_pct"] and latest_score<=rule["latest_nmae_max_pct"]
                      and gap<=rule["growth_error_max_pp"] and
                      primary_score<=min(nmae(primary,"current"),nmae(primary,"price_rule"))+1e-10)
            output.append({"region":g[0],"age_group":g[1],"method":m,"primary_nmae_pct":primary_score,
                           "late_nmae_pct":latest_score,"bls_3yr_growth_pct":actual_growth,
                           "model_3yr_growth_pct":model_growth,"growth_error_pp":gap,
                           "final_signed_error_usd":last[m]-last["actual"],
                           "final_bls_usd":last["actual"],"final_model_usd":last[m],
                           "retrospective_gate":passes,"new_validation":"not_run"})
    assert len(output)==40
    return rolling, output


def plot(rolling, destination):
    fig,axes = plt.subplots(3,1,figsize=(10.7,8.1),sharex=True)
    for g,ax in zip(GROUPS,axes,strict=True):
        series = [r for r in rolling if group(r)==g]
        x = range(len(series))
        methods = [("actual","BLS CE","#20395a","-"),("current","Current replay","#898179","--")]
        if g in TARGETS:
            methods.append(("combined","Income + category update","#b25019","-"))
        for m,label,color,style in methods:
            ax.plot(x,[r[m] for r in series],color=color,label=label,ls=style,lw=2,
                    marker="o" if m=="actual" else None,ms=3)
        ax.set_title(f"{g[0]} · ages {g[1].replace('-','–')}" + (" · frozen comparison" if g not in TARGETS else ""),
                     loc="left",weight="bold",fontsize=12)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v,_:chr(36)+f"{v/1000:g}k"))
        ax.set_xticks([0,4,8,12,14],["2021 Q4","2022 Q4","2023 Q4","2024 Q4","2025 Q2"])
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",alpha=.2)
    fig.suptitle("Long-run spending, original and revised",x=.095,y=.976,ha="left",fontsize=20,weight="bold")
    h,l = axes[0].get_legend_handles_labels()
    fig.legend(h,l,loc="upper left",bbox_to_anchor=(.087,.94),ncol=3,frameon=False)
    fig.text(.095,.033,"Each point averages four quarterly group medians. Nominal USD per quarter.",fontsize=9)
    fig.subplots_adjust(left=.097,right=.975,top=.851,bottom=.095,hspace=.43)
    fig.savefig(destination,dpi=160,facecolor="white")
    plt.close(fig)


def main(diagnosis,out):
    rulepath = ROOT/"sq1-long-trend-criteria.v1.json"
    rule = read(rulepath)
    survey_file = diagnosis/"survey-category-quarter.csv"
    assert sha(survey_file)==read(diagnosis/"receipt.json")["outputs"][survey_file.name]
    survey = csv_rows(survey_file)
    cohort = inputs()
    market = read(MARKET)
    paths,household,stamps = run(cohort,survey,market)
    altered = [{**r,"coherent_median_allocation": float(r["coherent_median_allocation"])*9}
               if r["quarter"]>="2023 Q4" else r for r in survey]
    other,more,again = run(cohort,altered,market)
    assert paths==other and household==more and stamps==again
    for r in stamps:
        assert all(r[f]<r["cutoff"] for f in ("latest_wage_release","last_ce_release",
                                              "latest_ssa_announcement_upper_bound"))
    grouped = defaultdict(dict)
    for r in household:
        grouped[group(r),r["quarter"],r["sample_id"]][r["method"]] = r
    assert len(grouped)==4800 and all(len(v)==4 for v in grouped.values())
    frozen = 0
    for (g,q,i),rs in grouped.items():
        if g not in TARGETS or q<"2021 Q1":
            assert all(r[k]==rs["current"][k] for r in rs.values() for k in ("total","cap_usd",*KEYS))
            frozen += 1
    rolled, scores = comparisons(paths,rule)
    out.mkdir()
    table(out/"household-paths.csv",household)
    table(out/"quarterly-paths.csv",paths)
    table(out/"four-quarter-average.csv",rolled)
    table(out/"sq1-metrics.csv",scores)
    table(out/"information-cutoffs.csv",stamps)
    plot(rolled,out/"four-quarter-spending.png")
    write(out/"receipt.json",{"households":len(cohort[0]),"frozen_household_quarters":frozen,
          "verified_unchanged_after_future_data_perturbation":len(household),"new_gemma_calls":0,
          "ssa_source":SSA,"eci_source":ECI,"cola_by_first_payment_year":COLA,
          "income_propensity_sensitivity_assumption":PROPENSITY,
          "inputs":{str(p):sha(p) for p in (REFERENCE,REPLAY,MARKET,survey_file,rulepath)},
          "outputs":{p.name:sha(p) for p in sorted(out.iterdir())}})
    for r in scores:
        if group(r) in GROUPS:
            print(r["region"],r["age_group"],r["method"],
                  *(round(r[k],2) for k in ("primary_nmae_pct","late_nmae_pct","bls_3yr_growth_pct",
                                            "model_3yr_growth_pct","final_signed_error_usd")),
                  r["retrospective_gate"])
    print(len(household),"checked household forecasts,",frozen,"frozen household quarters,",len(stamps),"cutoffs")


if __name__=="__main__":
    main(*(Path(x) for x in sys.argv[1:]))
