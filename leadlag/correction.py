"""Exploratory one-day reversal correction. The evaluation period has been seen."""
import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests
from .peer import POOLS, DEST, YEARS, ROOT_OUT, REPS, WEIGHT, ic, shuffled
from .aligned import stream, ordered, strongest, links, neutral, nw


def adjusted(x,a,g,c,p):
    # A single coefficient for both universes, original and timing-aligned graphs.
    def z(u):
        return neutral(u,g,c)
    def all_flows(w):
        return z(np.column_stack([x@w,shuffled(w,x,p)]))
    up = all_flows(a)
    down = all_flows(a.T)
    # Each leg was already neutralized. Rescale without changing the net ranking.
    net = up-down
    net /= np.maximum(net.std(axis=0),1e-12)
    sym = z((x@(a+a.T))[:,None])
    own = z(-x[:,None])
    return np.column_stack([own,net[:,0],own+WEIGHT*net[:,0:1],
                            own-WEIGHT*net[:,0:1],own+WEIGHT*sym,
                            own+WEIGHT*net[:,1:]])


def collect(panel):
    rows = []
    for pool in POOLS:
        snapshots = []
        stocks = panel["stocks"]
        for date,t,ids,fields,label,g,c,_,y in stream(panel,pool,YEARS):
            h = fields["close"]
            rng = np.random.default_rng(t+63210)
            p = np.stack([rng.permutation(len(ids)) for _ in range(REPS)])
            for key,a in (("original",strongest(ordered(h),10)),
                          ("aligned",links(h,label)["top"])):
                x = adjusted(h[-1],a,g,c,p)
                v = ic(x,y)
                rows.append(dict(pool=pool,date=date,key=key,own=v[0],network=v[1],ic=v[2],
                                 reverse=v[3],symmetric=v[4],random=v[5:].mean()))
                snapshots.append(pd.DataFrame(dict(date=date,stock=stocks[ids],key=key,
                          own=x[:,0],network=x[:,1],score=x[:,2],y1=y)))
        pd.concat(snapshots,ignore_index=True).to_parquet(DEST/f"{pool}_correction.parquet",index=False)
    frame = pd.DataFrame(rows)
    frame.to_csv(DEST/"correction_daily.csv",index=False)
    return frame


def summarize(frame):
    result = []
    for (pool,key),g in frame.groupby(["pool","key"]):
        if set(g.date.dt.year)!=set(YEARS) or g.date.duplicated().any():
            raise ValueError("Incorrect test period")
        row = dict(pool=pool,key=key,days=len(g),**g.mean(numeric_only=True).to_dict())
        for year,part in g.groupby(g.date.dt.year):
            row[f"ic_{year}"] = part.ic.mean()
            row[f"delta_{year}"] = (part.ic-part.own).mean()
        for name,series in dict(ic=g.ic,delta=g.ic-g.own,vs_random=g.ic-g.random,
             vs_symmetric=g.ic-g.symmetric,vs_reverse=g.ic-g.reverse).items():
            se,t,p = nw(series,10)
            row.update({name:series.mean(),name+"_lo":series.mean()-1.96*se,
                name+"_hi":series.mean()+1.96*se,name+"_p":p,name+"_t":t})
        result.append(row)
    table = pd.DataFrame(result)
    for col in table.filter(regex="_p$"):
        table[col[:-2]+"_holm"] = multipletests(table[col],method="holm")[1]
    return table


def run():
    DEST.mkdir(exist_ok=True)
    with np.load(ROOT_OUT/"panel.npz") as panel:
        result = summarize(collect(panel))
    result.to_csv(DEST/"correction_summary.csv",index=False)
    print(result.T.to_string())


if __name__=="__main__":
    run()
