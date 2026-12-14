"""Replay the original household profiles with released housing and spending variation."""
import argparse
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np

from extract_housing_components import tenure
from fit_quarterly_paths import START, END, evaluate
from report_quarterly_variation import csv_rows, sha
from run_warmup import KEYS, group, read, release, setup, write
from score_warmup import csv_output


CENTRAL = "constrained_survey_trend"
PREDICTORS = ("original", "central", "pooled", "housing_split", "income_rank")
SHOCKS = ("bill_change", "other_housing_change", *(f"{k}_change" for k in KEYS[1:]))
POOLED_PERSISTENCE = np.full(len(KEYS), .35)
SPLIT_PERSISTENCE = np.array([.8, .1, *([.35]*(len(KEYS)-1))])


def quantile(values, weights, fractions):
    index = np.argsort(values, kind="stable")
    cdf = np.cumsum(weights[index])/weights.sum()
    return values[index[np.searchsorted(cdf, fractions)]]


def prepare_donors(data, q, cutoff):
    return [r for r in data if r["quarter"] < q and r["available"] < cutoff]


def reweight(donors, g, q, status, match_tenure):
    weights = np.asarray([float(r["weight"]) *
                          (3. if r["quarter"][-1] == q[-1] else 1.) *
                          (2. if r["region"] == g[0] else 1.) *
                          (2. if r["age_group"] == g[1] else 1.) *
                          (4. if match_tenure and r["tenure"] == status else 1.)
                          for r in donors], dtype=float)
    if not np.isfinite(weights).all() or weights.min() <= 0:
        raise ValueError("Donor weights must be positive and finite")
    return weights


def pool(donors, g, q, status, split):
    weight = reweight(donors, g, q, status, split)
    values = np.asarray([[float(r[k]) for k in SHOCKS] for r in donors])
    if not split:
        values = np.column_stack((values[:,0] + values[:,1], values[:,2:]))
    standardized = []
    for v in values.T:
        lo, mid, hi = quantile(v, weight, [.05,.5,.95])
        standardized.append(np.clip(v,lo,hi) - mid)
    return np.column_stack(standardized), weight/weight.sum()


def budget(basket, cap):
    amount = np.maximum(basket, 0)
    spent = amount.sum()
    rounded = np.round(amount,2)
    if rounded.sum() <= cap:
        return rounded, False
    return np.floor(amount * (cap / spent) * 100)/100, True


def estimate_level_spread(timeseries, q, cutoff):
    known = [r for h, r in sorted(timeseries.items()) if h < q and release(h) < cutoff
             and r["actual"] is not None and r["bls_q25"] is not None and r["bls_q25"] > 0]
    if not known:
        return None
    # Preserve the centre, use the older survey IQR to set the two quartiles.
    ratios = [np.log([r["bls_q25"]/r["actual"], r["bls_q75"]/r["actual"]]) for r in known[-8:]]
    return np.median(ratios, axis=0)


def simulate(data, donors, profiles, settings, observed, baseline, seed):
    ids = {g: sorted([r for r in profiles if group(r) == g], key=lambda r:r["sample_id"]) for g in observed}
    accepted = {}
    for p in profiles:
        history = read(data / f"{p['sample_id']}.accepted.json")
        if history["profile"] != p["sample_id"] or tuple(history["group"]) != group(p):
            raise ValueError("Archived profile or group identity does not match")
        if [r["quarter"] for r in history["quarters"]] != list(settings):
            raise ValueError("Archived quarterly trajectory did not reconcile")
        accepted[p["sample_id"]] = {r["quarter"]:r for r in history["quarters"]}
    trajectories, metrics, stamps = [], [], []
    states = {}
    rng = np.random.default_rng(seed)
    for q, plan in settings.items():
        sample = prepare_donors(donors, q, plan["cutoff"])
        available = max((r["available"] for r in sample), default="")
        for g, cohort in ids.items():
            fix = baseline[g,q]
            original_ref = np.asarray(accepted[cohort[0]["sample_id"]][q]["reference"]["seasonal"])
            anchor = original_ref * (fix / original_ref.sum())
            spread = estimate_level_spread(observed[g],q,plan["cutoff"])
            ordered = sorted(cohort,key=lambda p:float(p["pretax_income_past_12_months_usd"]))
            percentiles = {p["sample_id"]:(i+.5)/len(cohort) for i,p in enumerate(ordered)}
            cache = {}
            for split in (False, True):
                for status in ("renter","owner","other") if split else ("all",):
                    cache[split,status] = pool(sample,g,q,status,split) if sample else None
            values = defaultdict(list)
            for p in cohort:
                identity = p["sample_id"]
                original = accepted[identity][q]
                cap = float(original["cap"])
                central, cap_central = budget(anchor,cap)
                values["original"].append(sum(original["gemma"]))
                values["central"].append(float(central.sum()))
                if q <= "2020 Q4":
                    structural, cap_structural = np.asarray(original["gemma"]), original["scaled_to_cap"]
                elif spread is None:
                    structural, cap_structural = central, cap_central
                else:
                    z = np.interp(percentiles[identity],[0,.25,.50,.75,1],
                                  [1.8*spread[0],spread[0],0,spread[1],1.8*spread[1]])
                    structural, cap_structural = budget(anchor * np.exp(z),cap)
                values["income_rank"].append(float(structural.sum()))
                trajectories.append({"region":g[0],"age_group":g[1],"quarter":q,"sample_id":identity,
                                     "tenure":tenure(p["housing_tenure"]),"method":"income_rank",
                                     "cap":cap,"capped":cap_structural,"total":round(float(structural.sum()),2),
                                     **dict(zip(KEYS,structural,strict=True))})
                if sample:
                    draw = rng.random()
                for method, split, phi in (("pooled",False,POOLED_PERSISTENCE), ("housing_split",True,SPLIT_PERSISTENCE)):
                    residual = states.get((identity,method), np.zeros(len(phi)))
                    if q <= "2020 Q4":
                        spend = np.asarray(original["gemma"])
                        capped = original["scaled_to_cap"]
                    else:
                        if sample:
                            status = tenure(p["housing_tenure"]) if split else "all"
                            shocks, probability = cache[split,status]
                            selected = min(np.searchsorted(np.cumsum(probability),draw),len(probability)-1)
                            # Use a shared uniform for the two paired arms.
                            residual = phi*residual + shocks[selected]*fix
                        if split:
                            amount = anchor + np.r_[residual[0]+residual[1],residual[2:]]
                        else:
                            amount = anchor + residual
                        spend, capped = budget(amount,cap)
                    if spend.sum() > cap + .05 or not np.isfinite(spend).all():
                        raise ValueError(f"Invalid budget projection: {g}, {q}")
                    # Carry the constrained deviation, not rejected expenditure.
                    realised = spend-anchor
                    if split:
                        residual += np.r_[(realised[0]-residual[0]-residual[1])/2,
                                          (realised[0]-residual[0]-residual[1])/2,
                                          realised[1:]-residual[2:]]
                    else:
                        residual = realised
                    states[identity,method] = residual
                    values[method].append(float(spend.sum()))
                    if q <= "2020 Q4" and not np.allclose(spend,original["gemma"],atol=.011,rtol=0):
                        raise ValueError("Warm-up spending changed")
                    trajectories.append({"region":g[0],"age_group":g[1],"quarter":q,"sample_id":identity,
                                         "tenure":tenure(p["housing_tenure"]),"method":method,
                                         "cap":cap,"capped":capped,"total":round(float(spend.sum()),2),
                                         **dict(zip(KEYS,spend,strict=True))})
            actual = observed[g][q]
            if len(values["housing_split"]) != 25:
                raise ValueError("All 25 per cohort were required")
            metrics.append({"region":g[0],"age_group":g[1],"quarter":q,"actual":actual["actual"],
                            "bls_q25":actual["bls_q25"],"bls_q75":actual["bls_q75"],
                            **{k:float(np.median(v)) for k,v in values.items()},
                            **{f"{k}_{x}":float(np.quantile(v,p)) for k,v in values.items()
                               for x,p in (("q25",.25),("q75",.75))}})
            stamps.append({"region":g[0],"age_group":g[1],"quarter":q,"cutoff":plan["cutoff"],
                           "released_pairs":len(sample),"latest_pair_release":available})
    return trajectories, metrics, stamps


def graph(series, out):
    fig, axes = plt.subplots(4,2,figsize=(13,10))
    for (g, path),ax in zip(series.items(),axes.flat,strict=True):
        usable = [p for p in path if "2021 Q1" <= p["quarter"] <= END]
        x=np.arange(len(usable))
        for value, color, label in (("bls","#294c6d","BLS middle 50%"),
                                   ("income_rank","#d17431","Income-rank model middle 50%")):
            ax.fill_between(x,[r[f"{value}_q25"] for r in usable],[r[f"{value}_q75"] for r in usable],
                            color=color,alpha=.15,label=label)
        for value,color,label,style in (("actual","#294c6d","BLS CE","-"),("original","#878e96","Original Gemma","--"),
                                      ("income_rank","#ad531e","Income-rank model","-")):
            ax.plot(x,[r[value] for r in usable],label=label,color=color,linestyle=style,linewidth=1.7)
        ax.set_title(f"{g[0]} · ages {g[1]}",loc="left",weight="bold",fontsize=11)
        position=[0,4,8,12,len(x)-1]
        ax.set_xticks(position,[usable[i]["quarter"] for i in position],fontsize=8)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v,_: f"${v/1000:g}k"))
        ax.grid(axis="y",alpha=.2)
        ax.spines[["top","right"]].set_visible(False)
    fig.suptitle("Quarterly spending and household variation",x=.075,y=.982,ha="left",weight="bold",fontsize=18)
    h, l=axes.flat[0].get_legend_handles_labels()
    fig.legend(h,l,loc="upper left",bbox_to_anchor=(.07,.94),ncol=len(l),frameon=False,fontsize=9)
    fig.subplots_adjust(left=.075,right=.98,top=.865,bottom=.065,hspace=.49,wspace=.22)
    fig.savefig(out/"eight-group-housing-split.png",dpi=156,facecolor="white")
    plt.close(fig)


def main(source, trend, previous, housing, cases, out, seeds):
    profiles, _, settings=setup()
    path=[r for r in csv_rows(previous/"path-forecasts.csv")]
    observed=defaultdict(dict)
    for r in path:
        observed[group(r)][r["quarter"]]={k:float(r[k]) if r[k] else None for k in ("actual","bls_q25","bls_q75")}
    trend_file=trend/"quarterly-trend-forecasts.csv"
    donor_file=housing/"normalized-pairs.csv"
    central={(group(r),r["quarter"]):float(r[CENTRAL]) for r in csv_rows(trend_file)}
    donors=csv_rows(donor_file)
    checks=read(housing/"receipt.json")
    if sha(donor_file) != checks["outputs"]["normalized-pairs.csv"]:
        raise ValueError("Survey input changed")
    trajectories, distributions, stamps=simulate(source,donors,profiles,settings,observed,central,seeds[0])
    if len(trajectories) != 14400:
        raise ValueError("Expected 200 profiles x 24 quarters x 3")
    series=defaultdict(list)
    for r in distributions:
        series[group(r)].append(r)
    if any(r["latest_pair_release"] >= r["cutoff"] for r in stamps):
        raise ValueError("Unreleased donor entered the forecast")
    for r in distributions:
        if not (r["bls_q25"] is None or r["bls_q25"]<=r["actual"]<=r["bls_q75"]):
            raise ValueError("Invalid survey quantile ordering")
    controls={(group(r),r["quarter"]) for r in csv_rows(cases) if "good" in r["selection"]}
    summaries=[]
    for start in (START,"2024 Q4"):
        for method in PREDICTORS:
            result,_=evaluate(series,method,controls,start)
            scored=[r for r in distributions if start<=r["quarter"]<=END]
            iqr=np.array([r[f"{method}_q75"]-r[f"{method}_q25"] for r in scored])
            target=np.array([r["bls_q75"]-r["bls_q25"] for r in scored])
            result.update({"positive_iqr_quarters":int(sum(iqr>0)),"mean_iqr":float(iqr.mean()),"mean_bls_iqr":float(target.mean()),
                           "iqr_mae":float(np.mean(abs(iqr-target)))})
            summaries.append(result)
            print(start,method, *(result[k] for k in ("level_mae","change_mae_usd","direction_hits","same_quarter_peaks",
                                                     "large_moves_right_direction_and_half_size","mean_iqr","iqr_mae","control_mae")))
    sensitivity=[]
    draws=defaultdict(list)
    for seed in seeds:
        if seed == seeds[0]:
            comparison = series
        else:
            _, future, _ = simulate(source,donors,profiles,settings,observed,central,seed)
            comparison=defaultdict(list)
            for r in future:
                comparison[group(r)].append(r)
        for method in ("pooled","housing_split"):
            r, _ = evaluate(comparison,method,controls,START)
            sensitivity.append({"seed":seed,**r})
            print(seed,method,r["change_mae_usd"],r["large_moves_right_direction_and_half_size"],r["control_mae"])
            for g,path in comparison.items():
                for row in path:
                    draws[g,row["quarter"],method].append(row[method])
    ensemble=defaultdict(list)
    for g,path in series.items():
        for row in path:
            q=row["quarter"]
            unique={f"{method}_across_seeds":float(np.median(draws[g,q,method]))
                    for method in ("pooled","housing_split")}
            ensemble[g].append({**row,**unique})
    for method in ("pooled_across_seeds","housing_split_across_seeds"):
        evaluation,_=evaluate(ensemble,method,controls,START)
        sensitivity.append({"seed":"median_of_seed_medians",**evaluation})
        print("ensemble",method,evaluation["change_mae_usd"],evaluation["large_moves_right_direction_and_half_size"],
              evaluation["control_mae"])
    out.mkdir()
    csv_output(out/"forecasts.csv",distributions)
    csv_output(out/"household-trajectories.csv",trajectories)
    csv_output(out/"metrics.csv",summaries)
    csv_output(out/"input-cutoffs.csv",stamps)
    csv_output(out/"seed-sensitivity.csv",sensitivity)
    graph(series,out)
    write(out/"receipt.json",{"simulated_household_quarters":len(trajectories),"fresh_gemma":0,
          "seeds":seeds,"warmup_unchanged":True,"model":"paired empirical innovations and an income-ranked dispersion control",
          "housing_persistence":[.8,.1],"nonhousing_persistence":.35,
          "inputs":{str(p):sha(p) for p in (donor_file,trend_file,previous/"path-forecasts.csv",cases)},
          "outputs":{p.name:sha(p) for p in out.iterdir()}})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("source","trend","previous","housing","cases","out"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--seeds",type=int,nargs="+",default=[42112,35119,70041,91604,129214])
    main(**vars(parser.parse_args()))
