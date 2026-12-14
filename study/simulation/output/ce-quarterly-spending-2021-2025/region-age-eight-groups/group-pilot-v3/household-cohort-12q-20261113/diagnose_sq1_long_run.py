"""Reconcile the BLS comparison and diagnose long-run category and income gaps."""
from collections import defaultdict
from pathlib import Path
from statistics import mean
import sys

sys.dont_write_bytecode = True
import numpy as np

from audit_quarterly_survey import metadata, weighted_median
from report_quarterly_variation import csv_rows, sha
from run_warmup import INTAKE, KEYS, group, read, release, write
from score_warmup import ce, csv_output, survey

ROOT = Path(__file__).resolve().parent
REPLAY = ROOT / "quarterly-historical-household-fit-v2/household-paths.csv"
REFERENCE = ROOT / "quarterly-age-region-audit-v2/quarterly-paths.csv"
GROUPS = (("Northeast","45-54"),("Midwest","65+"),("South","65+"))
MEASURES = (*KEYS,"total")
BASE, END = "2022 Q2","2025 Q2"
INCOME_COLUMNS = {"income":"FINCBTXM","wages":"FSALARYM","social_rail":"FRRETIRM","pension":"RETSURVM"}
MF = (("2021 Q3","2022 Q2"),("2024 Q3","2025 Q2"))


def aggregate(source, reference):
    ordinary = {(group(r),r["quarter"]):r for r in csv_rows(reference) if r["coverage"]=="ordinary"}
    records, source_hashes = survey(source,{q for _,q in ordinary})
    income = {}
    def capture(key,row):
        income[key] = {k:ce.number(row,v) for k,v in INCOME_COLUMNS.items()}
    metadata(source,records,capture)
    assert ordinary.keys()==records.keys()
    spending = []
    income_rows = []
    for (g,q),sample in sorted(records.items()):
        if g not in GROUPS:
            continue
        ids = sorted(sample)
        w = np.array([sample[i][0] for i in ids])
        a = np.array([sample[i][1] for i in ids])
        assert np.allclose(a[:,:-1].sum(axis=1),a[:,-1],rtol=0,atol=.01)
        mid = weighted_median(a[:,-1],w)
        assert abs(mid-float(ordinary[g,q]["actual"])) < .01
        weighted = np.average(a,weights=w,axis=0)
        # The composition of the survey weighted mean allocates the total
        # median across categories without summing marginal medians.
        positive = np.maximum(weighted[:-1],0)
        assert abs(positive.sum()-weighted[-1])<.01
        typical = mid * positive / positive.sum()
        common = {"region":g[0],"age_group":g[1],"quarter":q,"n":len(ids),"available":release(q)}
        for i,k in enumerate(MEASURES):
            spending.append({**common,"measure":k,"weighted_mean":float(weighted[i]),
                             "weighted_median":weighted_median(a[:,i],w),
                             "coherent_median_allocation":float(typical[i]) if k!="total" else mid})
        for k in INCOME_COLUMNS:
            values = [income[g,q,i][k] for i in ids]
            mask = np.array([v is not None for v in values])
            vals = np.array([v for v in values if v is not None])
            income_rows.append({**common,"measure":k,"reporting_n":int(mask.sum()),
                                "reporting_weight_share":float(w[mask].sum()/w.sum()),
                                "weighted_mean":float(np.average(vals,weights=w[mask])) if len(vals) else "",
                                "weighted_median":weighted_median(vals,w[mask]) if len(vals) else ""})
    return spending,income_rows,source_hashes


def diagnostics(spending,income):
    profiles = {r["sample_id"]:r for r in csv_rows(INTAKE / "sampled-households.csv")}
    bins, caps = defaultdict(list), defaultdict(list)
    for r in csv_rows(REPLAY):
        g,q = group(r),r["quarter"]
        if r["method"]!="existing" or g not in GROUPS:
            continue
        assert group(profiles[r["sample_id"]])==g
        bins[g,q].append([float(r[k]) for k in MEASURES])
        caps[g,q].append(float(r["cap"])-float(r["total"]))
    assert all(len(x)==25 for x in bins.values())
    survey_lookup = {(group(r),r["quarter"],r["measure"]):r for r in spending}
    inc_lookup = {(group(r),r["quarter"],r["measure"]):r for r in income}
    deltas = []
    income_delta = []
    for g in GROUPS:
        periods = [[q for cohort,q in sorted(bins) if cohort==g and lo<=q<=hi] for lo,hi in MF]
        assert list(map(len,periods))==[4,4]
        for i,k in enumerate(MEASURES):
            actual = [mean(survey_lookup[g,q,k]["weighted_mean"] for q in qs) for qs in periods]
            model = [mean(np.mean(bins[g,q],axis=0)[i] for q in qs) for qs in periods]
            a,b = actual[1]-actual[0],model[1]-model[0]
            deltas.append({"region":g[0],"age_group":g[1],"measure":k,
                           "bls_early_4q":actual[0],"bls_late_4q":actual[1],
                           "model_early_4q":model[0],"model_late_4q":model[1],
                           "bls_growth_dollars":a,"model_growth_dollars":b,"growth_shortfall":a-b})
        for k in INCOME_COLUMNS:
            rows = [[inc_lookup[g,q,k] for q in qs] for qs in periods]
            def window_mean(rs, key):
                values = [float(r[key]) for r in rs if r[key] != ""]
                return mean(values) if len(values) == 4 else None
            med = [window_mean(rs,"weighted_median") for rs in rows]
            avg = [window_mean(rs,"weighted_mean") for rs in rows]
            income_delta.append({"region":g[0],"age_group":g[1],"measure":k,
                                 "median_early":med[0],"median_late":med[1],
                                 "median_growth_pct":100*(med[1]/med[0]-1) if None not in med and med[0]>0 else "",
                                 "mean_early":avg[0],"mean_late":avg[1],
                                 "mean_growth_pct":100*(avg[1]/avg[0]-1) if None not in avg and avg[0]>0 else "",
                                 "minimum_reporting_weight_share":min(r["reporting_weight_share"] for rs in rows for r in rs)})
    for g in GROUPS:
        x = [r["growth_shortfall"] for r in deltas if group(r)==g]
        assert abs(sum(x[:-1])-x[-1])<.03
    bound = [{"region":g[0],"age_group":g[1],"quarter":q,"households":len(headroom),
              "at_original_cap":sum(gap<=.01 for gap in headroom),
              "median_headroom":float(np.median(headroom))} for (g,q),headroom in sorted(caps.items())]
    return deltas, income_delta,bound


def main(out):
    target = ROOT / "source"
    for source in (REPLAY,REFERENCE):
        assert sha(source)==read(source.with_name("receipt.json"))["outputs"][source.name]
    spending, income, sources = aggregate(target,REFERENCE)
    deltas, incomes, caps = diagnostics(spending,income)
    out.mkdir()
    tables = {"survey-category-quarter.csv":spending,"survey-income-quarter.csv":income,
              "category-growth-gap.csv":deltas,"income-growth.csv":incomes,"budget-headroom.csv":caps}
    for filename,rows in tables.items():
        csv_output(out/filename,rows)
    write(out/"receipt.json",{"source_archives":sources,"category_rows":len(spending),
          "income_rows":len(income),"comparison_windows":MF,"new_gemma_calls":0,
          "inputs":{str(p.relative_to(ROOT)):sha(p) for p in (REPLAY,REFERENCE,INTAKE/"sampled-households.csv")},
          "outputs":{p.name:sha(p) for p in out.iterdir()}})
    for g in GROUPS:
        print(g, "category growth gaps",[(r["measure"],round(r["growth_shortfall"])) for r in deltas if group(r)==g])
        print(g, "BLS income trends",[(r["measure"],r["mean_growth_pct"],
                    r["median_growth_pct"]) for r in incomes if group(r)==g])
        print(g, "archived cases at cap",sum(r["at_original_cap"] for r in caps if group(r)==g),
              "of", sum(r["households"] for r in caps if group(r)==g))


if __name__=="__main__":
    main(Path(sys.argv[1]))
