"""Forecast spending using a longer history of the same CE Interview cohort measure."""
import argparse
from collections import defaultdict
import csv
from itertools import chain
from math import exp, log
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np

from compare_case_corrections import quarter_prices
from fit_quarterly_paths import START, END, evaluate
from fit_quarterly_residuals import load_paths, run
from report_quarterly_variation import csv_rows, sha
from run_warmup import MARKET, group, read, release, setup, write
from score_warmup import csv_output


CPI_URL = ("https://fred.stlouisfed.org/graph/fredgraph.csv"
           "?id=CPIAUCNS&cosd=2015-01-01&coed=2020-12-01")
METHODS = ("original","central","seasonal_level","recent_history","extended_history","extended_with_pandemic")


def inflation(file):
    if not file.exists():
        with urlopen(Request(CPI_URL,headers={"User-Agent":"Mozilla/5.0"}), timeout=15) as src:
            data=src.read(100_001)
        if not data.startswith(b"observation_date,CPIAUCNS") or len(data)>100_000:
            raise ValueError("Expected the monthly BLS CPI table from FRED")
        with file.open("xb") as target:
            target.write(data)
    with file.open(encoding="utf-8-sig",newline="") as src:
        values={r["observation_date"][:7]:float(r["CPIAUCNS"]) for r in csv.DictReader(src)}
    if len(values)!=72:
        raise ValueError("Expected 72 historical CPI observations")
    # Match the overlap with stored BLS releases. Historical, unadjusted CPI
    # is used only for older outcomes with conservative CE availability.
    contemporary={r["period"]:r for r in read(MARKET)["all_items"]["observations"]}
    common=values.keys() & contemporary.keys()
    assert len(common)>=12 and all(abs(values[m]-float(contemporary[m]["value"]))<.001 for m in common)
    return {**{k:{"value":v,"date":f"{str(int(k[:4])+1)}-01-31"} for k,v in values.items()},**contemporary}


def get_vintages(data, history, prices):
    values=defaultdict(dict)
    for row in csv_rows(history):
        g,q=group(row),row["quarter"]
        amount=float(row["median"])
        parts=quarter_prices(q,prices)
        published=max(row["available_no_earlier_than"],*(p["date"] for p in parts))
        values[g][q]=(log(amount/np.mean([float(p["value"]) for p in parts])),published)
    assert len(values)==8 and {len(s) for s in values.values()}=={24}
    for (g,q),row in data.items():
        if "2021 Q1"<=q<=END:
            parts=quarter_prices(q,prices)
            values[g][q]=(log(row["actual"]/np.mean([float(p["value"]) for p in parts])),
                          max(release(q),*(p["date"] for p in parts)))
    return values


def shapes(known, exclude_pandemic, include_history):
    rows=defaultdict(list)
    for (g,q),v in known.items():
        year=int(q[:4])
        if not include_history and year<2021:
            continue
        if exclude_pandemic and year==2020:
            continue
        rows[g,year].append((int(q[-1])-1,v))
    design=defaultdict(list)
    for (g,year),values in rows.items():
        i,x=zip(*values)
        x=np.asarray(x)
        z=np.eye(4)[list(i)]
        design[g].extend(zip(z-z.mean(axis=0),np.clip(x-x.mean(),-.25,.25),strict=True))
    if not design:
        return {}
    z,y=zip(*chain.from_iterable(design.values()),strict=True)
    z,y=np.asarray(z),np.asarray(y)
    pooled=np.linalg.solve(z.T@z+4*np.eye(4),z.T@y)
    fits={}
    for g, entries in design.items():
        z,y=zip(*entries)
        z,y=np.asarray(z),np.asarray(y)
        fits[g]=np.linalg.solve(z.T@z+6*np.eye(4),z.T@y+6*pooled)
    return fits


def build_paths(data, groups, plans, vintage):
    baseline,_=run(data,groups,plans)
    estimates=defaultdict(list)
    audit=[]
    same={g:{r["quarter"]:r for r in series} for g,series in baseline.items()}
    for q,plan in sorted(plans.items()):
        cutoff=plan["cutoff"]
        known={(g,h):v for g,series in vintage.items() for h,(v,d) in series.items()
               if h<q and d<cutoff}
        raw = {"recent_history":shapes(known,True,False), "extended_history":shapes(known,True,True),
               "extended_with_pandemic":shapes(known,False,True)}
        for g in groups:
            row=same[g][q]
            pa=plan["prices"][-1][1][0]
            methods={}
            for name, season in raw.items():
                training=[(h,v) for (cohort,h),v in known.items()
                          if cohort==g and (name!="recent_history" or h>="2021 Q1")]
                # Equal anchor across comparisons. Estimate the current level
                # using the released data, which keeps old nominal spending
                # from getting averaged directly with newer nominal spending.
                recent=sorted((h,v) for (cohort,h),v in known.items()
                              if cohort==g and h>="2021 Q1")[-8:]
                if q < "2021 Q1" or g not in season:
                    target=row["central"]
                else:
                    s=season[g]
                    if recent:
                        base = np.median([v-s[int(h[-1])-1] for h,v in recent])
                        target = exp(base+s[int(q[-1])-1])*pa
                    else:
                        target = row["central"]*exp(s[int(q[-1])-1]-s[-1])
                    target = .5*target+.5*row["central"]
                methods[name]=float(target)
                selected=[h for h,v in training if name=="extended_with_pandemic" or not h.startswith("2020")]
                audit.append({"region":g[0],"age_group":g[1],"quarter":q,"method":name,"as_of":cutoff,
                              "season_training_count":len(selected),
                              "earliest_training_quarter":min(selected,default=""),
                              "latest_training_release":max((vintage[g][h][1] for h in selected),default="")})
            estimates[g].append({**row,**methods})
    assert all(r["latest_training_release"]<r["as_of"] for r in audit)
    return estimates,audit


def main(history, prior, same, cases, cpi, out):
    _,groups,plans=setup()
    if read(history.with_name("receipt.json"))["outputs"][history.name]!=sha(history):
        raise ValueError("Historical CE series SHA mismatch")
    prices=inflation(cpi)
    data=load_paths(prior,same,groups,plans)
    vintage=get_vintages(data,history,prices)
    estimates,audit=build_paths(data,groups,plans,vintage)
    tested = {g:{q:((value+1.1 if q>="2024 Q2" else value), date)
                 for q,(value,date) in rows.items()} for g,rows in vintage.items()}
    future, dates=build_paths(data,groups,plans,tested)
    assert audit==dates
    checks=0
    for g in groups:
        for r,s in zip(estimates[g],future[g],strict=True):
            assert all(r[k]==s[k] for k in METHODS[3:])
            checks+=len(METHODS[3:])
    controls={(group(r),r["quarter"]) for r in csv_rows(cases) if "good" in r["selection"]}
    metrics,delta,details=[],[],[]
    for window in (START,"2024 Q4"):
        for method in METHODS:
            score,draw=evaluate(estimates,method,controls,window)
            metrics.append(score)
            delta.extend({"window_start":window,**r} for r in draw)
            print(window,method,*(score[k] for k in ("level_mae","change_mae_usd","direction_hits",
                      "same_quarter_peaks","large_moves_right_direction_and_half_size","control_mae")))
            for g in groups:
                individual,_=evaluate({g:estimates[g]},method,controls,window)
                details.append({"region":g[0],"age_group":g[1],**individual})
    out.mkdir()
    csv_output(out/"metrics.csv",metrics)
    csv_output(out/"group-metrics.csv",details)
    csv_output(out/"quarterly-change.csv",delta)
    csv_output(out/"quarterly-paths.csv",[r for rows in estimates.values() for r in rows])
    csv_output(out/"training-dates.csv",audit)
    write(out/"receipt.json",{"new_gemma_calls":0,"publication_checks":checks,
          "historic_source_quarters":len({r["quarter"] for r in csv_rows(history)}),
          "cpi_source":CPI_URL,
          "inputs":{str(p):sha(p) for p in (history,prior,same,cases,cpi,MARKET)},
          "outputs":{p.name:sha(p) for p in sorted(out.iterdir())}})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("history","prior","same","cases","cpi","out"):
        parser.add_argument(name,type=Path)
    main(**vars(parser.parse_args()))
