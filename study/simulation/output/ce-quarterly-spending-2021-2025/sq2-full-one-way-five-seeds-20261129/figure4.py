"""Generate and verify Figure 4 from the accepted full-spending runs."""
from collections import defaultdict
from csv import DictWriter
from hashlib import file_digest
import json
from math import floor, fsum, isclose
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator, PercentFormatter

REGIONS = ("Northeast", "Midwest", "South", "West", "United States")
SHIFTS = (5, 10, 15)
COLORS = {5: "#255887", 10: "#16756a", 15: "#a34333"}


def write_csv(path, records):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def aggregate(seeds, quarters, spending, weights):
    totals = defaultdict(list)
    for (seed, quarter, household), value in spending.items():
        region, age_weights = weights[quarter, household]
        for shift, weight in age_weights.items():
            totals[seed, quarter, region, shift].append(value * weight)
    levels = {key: fsum(terms) for key, terms in totals.items()}
    assert len(levels) == len(seeds) * len(quarters) * 4 * 4
    for seed in seeds:
        for quarter in quarters:
            for shift in (0,*SHIFTS):
                levels[seed, quarter, "United States", shift] = fsum(
                    levels[seed, quarter, region, shift] for region in REGIONS[:-1])
    paired = []
    bands = []
    for quarter in quarters:
        for region in REGIONS:
            for shift in SHIFTS:
                gaps = []
                for seed in seeds:
                    fixed = levels[seed, quarter, region, 0]
                    age = levels[seed, quarter, region, shift]
                    assert fixed > 0
                    gap = 100 * (age - fixed) / fixed
                    gaps.append(gap)
                    paired.append(dict(seed=seed, quarter=quarter, region=region, shift_pp=shift,
                                       fixed_weighted_usd=fixed, aging_weighted_usd=age, gap_pct=gap))
                bands.append(dict(quarter=quarter, region=region, shift_pp=shift,
                                  median=median(gaps), low=min(gaps), high=max(gaps), seeds=len(gaps)))
    assert len(bands) == 20 * 5 * 3
    return paired, bands, levels


def draw(quarterly, quarters, out):
    plt.rcParams.update({"font.family":"Arial", "font.size":12, "axes.spines.top":False,
                         "axes.spines.right":False, "axes.edgecolor":"#a5b4c0",
                         "axes.labelcolor":"#1c2933", "pdf.fonttype":42})
    values = {(r["quarter"],r["region"],r["shift_pp"]):r for r in quarterly}
    lower = min(-1.0, floor(min(r["low"] for r in quarterly)) - .15)
    upper = max(.35, max(r["high"] for r in quarterly) + .15)
    fig = plt.figure(figsize=(10.65,8.1))
    grid = fig.add_gridspec(3,2,height_ratios=[1,1,1.12])
    axes = [fig.add_subplot(grid[i//2,i%2]) for i in range(4)] + [fig.add_subplot(grid[2,:])]
    fig.subplots_adjust(left=.134,right=.983,bottom=.154,top=.955,wspace=.24,hspace=.43)
    xs = range(len(quarters))
    for i,(ax,region) in enumerate(zip(axes,REGIONS,strict=True)):
        ax.axhline(0,color="#454f5b",lw=.85,zorder=1)
        for shift,color in COLORS.items():
            rows = [values[q,region,shift] for q in quarters]
            low,mid,high = ([r[k] for r in rows] for k in ("low","median","high"))
            assert all(lo <= med <= hi for lo,med,hi in zip(low,mid,high,strict=True))
            ax.fill_between(xs,low,high,color=color,alpha=.34,lw=0,zorder=2)
            for edge in (low,high):
                ax.plot(xs,edge,color=color,lw=.45,alpha=.53,zorder=3)
            ax.plot(xs,mid,color=color,lw=.8,zorder=4)
        ax.set_xlim(-.2,19.3)
        ax.set_ylim(lower,upper)
        ax.set_title(f"({chr(ord('a')+i)}) {region}",loc="left",fontsize=14,fontweight="bold",pad=5)
        ax.set_xticks(range(0,20,4),[str(y) for y in range(2026,2031)])
        ax.tick_params(labelbottom=i>=2,length=3.5,color="#7a8b9c")
        ax.yaxis.set_major_locator(MultipleLocator(2 if upper-lower>=5 else 1))
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=100,decimals=0))
        ax.grid(axis="y",color="#dde6ec",linewidth=.75)
        ax.set_axisbelow(True)
    fig.supylabel("Spending difference from the fixed 2025 age mix (%)",x=.032,fontsize=14)
    fig.supxlabel("Year",y=.103,fontsize=13)
    handles=[(Patch(facecolor=color,alpha=.34,edgecolor="none"),
              Line2D([0],[0],color=color,lw=1.25)) for color in COLORS.values()]
    fig.legend(handles,[f"+{shift} pp" for shift in SHIFTS],
               handler_map={tuple:HandlerTuple(ndivide=1)},loc="lower center",
               bbox_to_anchor=(.55,.034),ncol=3,frameon=False,fontsize=12.5)
    for ext in ("png","pdf"):
        fig.savefig(out / f"figure-4-sq2-one-way-five-seeds.{ext}",dpi=220)
    plt.close(fig)


def report(seeds, quarters, spending, weights, out, design_sha):
    assert len(seeds) == 5 and len(set(seeds)) == 5 and len(spending) == 50000
    paired,bands,levels = aggregate(seeds,quarters,spending,weights)
    periods = [q for q in quarters if q.startswith("2030")]
    assert len(periods)==4
    annual=[]
    for shift in SHIFTS:
        sample=[]
        for seed in seeds:
            base = fsum(levels[seed,q,"United States",0] for q in periods)
            effect = fsum(levels[seed,q,"United States",shift] for q in periods)
            value = 100 * (effect-base) / base
            sample.append(value)
        annual.append(dict(shift_pp=shift, median=median(sample), low=min(sample), high=max(sample),
                           gaps_by_seed=dict(zip(seeds,sample,strict=True))))
    write_csv(out/"figure-4-quarterly-by-seed.csv",paired)
    write_csv(out/"figure-4-quarterly-bands.csv",bands)
    draw(bands,quarters,out)
    readback = [r for r in bands if r["region"]=="United States"]
    for row in readback:
        data = [t["gap_pct"] for t in paired if
                (t["quarter"],t["region"],t["shift_pp"]) ==
                (row["quarter"],row["region"],row["shift_pp"])]
        assert len(data)==5 and (min(data),median(data),max(data))==(row["low"],row["median"],row["high"])
    receipt = dict(
        status="verified", seeds=list(seeds), temperature=.7, macro_path="cbo", design_sha256=design_sha,
        accepted_decisions=len(spending), paired_national_2030=annual, band="pointwise min–max across five paired seeds",
        ce_2026_holdout_read=False, national_points=60, regions=list(REGIONS),
        files={p.name:sha(p) for p in out.glob("figure-4-*") if p.is_file()})
    tmp=out/"figure-receipt.pending"
    tmp.write_text(json.dumps(receipt,indent=2)+"\n",encoding="utf-8")
    tmp.replace(out/"figure-receipt.json")
    return receipt