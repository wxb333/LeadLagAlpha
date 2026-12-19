"""Test whether the direction of volatility spillovers adds to standalone risk."""
import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from .peer import DEST, TRAIN, YEARS, POOLS, ROOT_OUT, samples, ic
from .network import neutral
from .signals import normalize
from .network_eval import daily_beta, nw, orthogonalize

PAIRS = ("daily","day_night","night_day")
MEASURES = ("in","out","balance")
BANDS = ("return","size")
KEYS = [f"{pair}.{band}.{metric}" for pair in PAIRS for band in BANDS for metric in MEASURES]


def pairs(h):
    r,d,n = h
    for pair,left,right in zip(PAIRS,(r[:-1],d[:-1],n),(r[1:],n[1:],d),strict=True):
        for band in BANDS:
            x,y = (left,right) if band=="return" else (abs(left),abs(right))
            yield pair+"."+band,x,y


def strength(x,y):
    """Excess pairwise association, then RMS of incoming and outgoing weights."""
    corr = abs(normalize(x).T@normalize(y))
    np.fill_diagonal(corr,0.)
    w = np.maximum(corr-corr.T,0.)
    square = w*w
    inc = np.sqrt(square.mean(0))
    out = np.sqrt(square.mean(1))
    return np.column_stack([inc,out,(inc-out)/np.maximum(inc+out,1e-12)])


def train(panel):
    rows = []
    for pool in POOLS:
        for date,_,_,h,_,g,c,_,y in samples(panel,pool,TRAIN):
            raw = np.column_stack([strength(a,b) for _,a,b in pairs(h)])
            rows.append([pool,date,*ic(neutral(raw,g,c),y)])
    frame = pd.DataFrame(rows,columns=["pool","date",*KEYS])
    frame.to_csv(DEST/"strength_dev.csv",index=False)
    return frame


def select(frame):
    if set(frame.pool)!=set(POOLS) or frame.duplicated(["pool","date"]).any():
        raise ValueError("Incorrect development panel")
    rows = []
    for pool,g in frame.groupby("pool"):
        means = g[KEYS].groupby(g.date.dt.year).mean()
        if set(means.index)!=set(TRAIN) or not np.isfinite(means).all().all():
            raise ValueError("Use 2020-2022 only")
        for k in KEYS:
            mean = g[k].mean()
            sign = 1 if mean>=0 else -1
            rows.append(dict(pool=pool,key=k,sign=sign,train_ic=abs(mean),
                             positive=int((means[k]*sign>0).sum()),selected=False,
                             **{str(y):means.loc[y,k]*sign for y in TRAIN}))
    table = pd.DataFrame(rows)
    for _,g in table.groupby("pool"):
        best = g.sort_values(["positive","train_ic"],ascending=False).index[0]
        table.loc[best,"selected"] = True
    return table


def evaluate(panel,table):
    rows = []
    for item in table[table.selected].itertuples():
        name,metric = item.key.rsplit(".",1)
        j = MEASURES.index(metric)
        snapshots = []
        stocks = panel["stocks"]
        for date,_,ids,h,_,g,c,controls,y in samples(panel,item.pool,YEARS):
            left,right = next((a,b) for k,a,b in pairs(h) if k==name)
            obs = strength(left,right)
            reverse = obs[:,1-j] if j<2 else -obs[:,2]
            symmetric = np.hypot(obs[:,0],obs[:,1]) if j<2 else np.zeros(len(ids))
            placebo = [strength(np.roll(left,i,axis=0),right)[:,j] for i in (10,20,30,40,50)]
            raw = np.column_stack([obs[:,j],reverse,symmetric,*placebo])
            score = item.sign*neutral(raw,g,c)
            true = score[:,0]
            own = neutral(np.column_stack([a.std(0) for a in h]+[abs(a).mean(0) for a in h]),g,c)
            risk = -own[:,0]
            extended = np.column_stack([controls,own,score[:,2]])
            pure = orthogonalize(true[:,None],extended,g)[:,0]
            ok = np.isfinite(y)
            beta = daily_beta(true[ok,None],y[ok],extended[ok],g[ok]).item()
            vals = ic(np.column_stack([score,pure,risk,risk+.25*true]),y)
            bins = np.array_split(np.argsort(true,kind="stable"),5)
            rows.append(dict(pool=item.pool,key=item.key,date=date,stocks=ok.sum(),
                ic=vals[0],reverse=vals[1],symmetric=vals[2],shifted=vals[3:8].mean(),
                pure=vals[-3],own=vals[-2],blend=vals[-1],beta=beta,
                **{f"q{i+1}":np.nanmean(y[idx]) for i,idx in enumerate(bins)}))
            snapshots.append(pd.DataFrame(dict(date=date,stock=stocks[ids],score=true,
                        adjusted=pure,risk=risk,y5=y)))
        pd.concat(snapshots,ignore_index=True).to_parquet(
            DEST/f"{item.pool}_strength.parquet",index=False)
    result = pd.DataFrame(rows)
    if not np.isfinite(result.select_dtypes("number")).all().all():
        raise ValueError("Missing scores")
    result.to_csv(DEST/"strength_daily.csv",index=False)
    return result


def summarize(frame):
    rows = []
    for (pool,key),g in frame.groupby(["pool","key"]):
        if set(g.date.dt.year)!=set(YEARS) or g.date.duplicated().any():
            raise ValueError("Incorrect evaluation period")
        row = dict(pool=pool,key=key,days=len(g),**g.mean(numeric_only=True).to_dict())
        for year,part in g.groupby(g.date.dt.year):
            row[f"ic_{year}"] = part.ic.mean()
        for name,series in dict(ic=g.ic,vs_shift=g.ic-g.shifted,vs_reverse=g.ic-g.reverse,
                vs_symmetric=g.ic-g.symmetric,pure=g.pure,beta=g.beta,delta=g.blend-g.own).items():
            se,t,p = nw(series,10)
            row.update({name:series.mean(),name+"_lo":series.mean()-1.96*se,
                        name+"_hi":series.mean()+1.96*se,name+"_t":t,name+"_p":p})
        rows.append(row)
    table = pd.DataFrame(rows)
    for col in table.filter(regex="_p$"):
        table[col[:-2]+"_holm"] = multipletests(table[col],method="holm")[1]
    return table


def run(reuse=False):
    DEST.mkdir(exist_ok=True)
    with np.load(ROOT_OUT/"panel.npz") as panel:
        dev = pd.read_csv(DEST/"strength_dev.csv",parse_dates=["date"]) if reuse else train(panel)
        table = select(dev)
        table.to_csv(DEST/"strength_screen.csv",index=False)
        result = summarize(evaluate(panel,table))
    result.to_csv(DEST/"strength_summary.csv",index=False)
    print(result.T.to_string())


if __name__=="__main__":
    run()
