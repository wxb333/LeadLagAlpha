"""Target the tradable next-open interval in the lag-one Signature estimator."""
import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from .peer import DEST, TRAIN, YEARS, POOLS, REPS, ROOT_OUT, samples, ic, shuffled
from .network import neutral
from .network_eval import daily_beta, nw, orthogonalize
from .signals import normalize
from .signature import strongest,ordered,OUT_SIG

FIELDS = ("close","intraday","night")
WEIGHTS = ("top","soft")
KEYS = [f"{k}.{w}" for k in FIELDS for w in WEIGHTS]


def history(close,opening):
    # 61 closes and opens through signal date t. The latest source is t-2.
    if len(close)!=61 or close.shape!=opening.shape:
        raise ValueError("Need 61 sessions")
    returns = close[1:]/close[:-1]-1
    day = close[1:]/opening[1:]-1
    night = opening[1:]/close[:-1]-1
    # index 0 in returns is t-59, earning open[t-57]/open[t-58]-1.
    label = opening[3:]/opening[2:-1]-1
    return dict(close=returns,intraday=day,night=night),label


def links(predictor,response):
    lag = normalize(predictor[:-2]).T@normalize(response)
    adv = abs(lag)-abs(lag.T)
    return dict(top=strongest(np.where(adv>0,lag,0.),10),
                soft=np.sign(lag)*np.maximum(adv,0.))


def project(a,x,group,cap):
    return neutral((x@a)[:,None],group,cap)[:,0]


def stream(panel,pool,years):
    op = panel["open"]
    close = panel["close"]
    trade = panel["tradestatus"]==1
    for date,t,ids,_,_,g,c,control,_ in samples(panel,pool,years):
        fields,label = history(close[t-60:t+1,ids],op[t-60:t+1,ids])
        y = np.where(trade[t+2,ids]&trade[t+1,ids],op[t+2,ids]/op[t+1,ids]-1,np.nan)
        yield date,t,ids,fields,label,g,c,control,y


def train(panel):
    rows = []
    for pool in POOLS:
        for date,_,_,fields,label,g,c,_,y in stream(panel,pool,TRAIN):
            scores = []
            for source in fields.values():
                for a in links(source,label).values():
                    scores.append(project(a,source[-1],g,c)-project(a.T,source[-1],g,c))
            rows.append([pool,date,*ic(np.column_stack(scores),y)])
    d = pd.DataFrame(rows,columns=["pool","date",*KEYS])
    d.to_csv(DEST/"aligned_dev.csv",index=False)
    return d


def select(frame):
    if set(frame.pool)!=set(POOLS) or frame.duplicated(["pool","date"]).any():
        raise ValueError("Incorrect development panel")
    a = frame.groupby(["pool",frame.date.dt.year])[KEYS].mean()
    if set(frame.date.dt.year)!=set(TRAIN) or len(a)!=6 or not np.isfinite(a).all().all():
        raise ValueError("Development years only")
    tab = frame.groupby("pool")[KEYS].mean().T.rename_axis(index="key",columns=None)
    tab["positive"] = (a>0).sum()
    tab["weaker"] = tab[list(POOLS)].min(axis=1)
    tab["selected"] = tab.index==tab.sort_values(["positive","weaker"],ascending=False).index[0]
    return tab.reset_index()


def evaluate(panel,screen):
    key = screen[screen.selected].key.item()
    feature,weight = key.split(".")
    old = pd.read_csv(OUT_SIG/"net_daily.csv",parse_dates=["date"])
    rows = []
    for pool in POOLS:
        snapshots = []
        stocks = panel["stocks"]
        for date,t,ids,fields,label,g,c,ctrl,y in stream(panel,pool,YEARS):
            h = fields[feature]
            x = h[-1]
            a = links(h,label)[weight]
            legacy = strongest(ordered(fields["close"]),10)
            plain = project(legacy,fields["close"][-1],g,c)-project(legacy.T,fields["close"][-1],g,c)
            inflow = project(a,x,g,c)
            outflow = project(a.T,x,g,c)
            flow = inflow-outflow
            symmetric = project(a+a.T,x,g,c)
            rng = np.random.default_rng(t+63210)
            p = np.stack([rng.permutation(len(ids)) for _ in range(REPS)])
            placebo = neutral(shuffled(a,x,p),g,c)-neutral(shuffled(a.T,x,p),g,c)
            extra = np.column_stack([ctrl,x,symmetric])
            pure = orthogonalize(flow[:,None],extra,g)[:,0]
            ok = np.isfinite(y)
            beta = daily_beta(flow[ok,None],y[ok],extra[ok],g[ok]).item()
            stats = ic(np.column_stack([flow,plain,inflow,outflow,symmetric,pure,-x,placebo]),y)
            rows.append(dict(pool=pool,date=date,key=key,stocks=ok.sum(),ic=stats[0],
                original=stats[1],incoming=stats[2],outgoing=stats[3],symmetric=stats[4],
                pure=stats[5],own=stats[6],shuffle=stats[7:].mean(),beta=beta))
            snapshots.append(pd.DataFrame(dict(date=date,stock=stocks[ids],score=flow,
                                               adjusted=pure,original=plain,y1=y)))
        pd.concat(snapshots,ignore_index=True).to_parquet(DEST/f"{pool}_aligned.parquet",index=False)
    d = pd.DataFrame(rows)
    prev = old[(old.label=="open1")&old.date.dt.year.isin(YEARS)].set_index(["pool","date"])
    np.testing.assert_allclose(prev.loc[d.set_index(["pool","date"]).index,"ic"],d.original,
                               rtol=0,atol=1e-10)
    d.to_csv(DEST/"aligned_daily.csv",index=False)
    return d


def summarize(d):
    rows = []
    for (pool,key),g in d.groupby(["pool","key"]):
        if set(g.date.dt.year)!=set(YEARS) or g.date.duplicated().any():
            raise ValueError("Invalid test period")
        row = dict(pool=pool,key=key,days=len(g),**g.mean(numeric_only=True).to_dict())
        for year,part in g.groupby(g.date.dt.year):
            row[f"ic_{year}"] = part.ic.mean()
        for name,s in dict(ic=g.ic,delta=g.ic-g.original,vs_random=g.ic-g.shuffle,
                           vs_symmetric=g.ic-g.symmetric,pure=g.pure,beta=g.beta).items():
            se,t,p = nw(s,10)
            row.update({name:s.mean(),name+"_lo":s.mean()-1.96*se,
                        name+"_hi":s.mean()+1.96*se,name+"_t":t,name+"_p":p})
        rows.append(row)
    table = pd.DataFrame(rows)
    for col in table.filter(regex="_p$"):
        table[col[:-2]+"_holm"] = multipletests(table[col],method="holm")[1]
    return table


def run(reuse=False):
    DEST.mkdir(exist_ok=True)
    with np.load(ROOT_OUT/"panel.npz") as panel:
        dev = pd.read_csv(DEST/"aligned_dev.csv",parse_dates=["date"]) if reuse else train(panel)
        table = select(dev)
        table.to_csv(DEST/"aligned_screen.csv",index=False)
        result = summarize(evaluate(panel,table))
    result.to_csv(DEST/"aligned_summary.csv",index=False)
    print(result.T.to_string())


if __name__=="__main__":
    run()
