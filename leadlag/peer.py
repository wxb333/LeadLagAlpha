"""Peer-only risk and return transmission. Inputs stop at the signal close."""
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from statsmodels.stats.multitest import multipletests

from .network import OUT, ROOT_OUT, POOLS, YEARS, inputs, neutral
from .signals import normalize
from .evaluate import split_dates
from .network_eval import CONTROLS, daily_beta, nw, orthogonalize

DEST = OUT/"peer"
TRAIN = (2020,2021,2022)
GRAPHS = ("daily","absolute","day_night","night_day")
FIELDS = ("ret5","day5","risk20","turn20")
SIDES = ("up","down","net")
KEYS = [f"{g}.{s}.{f}" for g in GRAPHS for s in SIDES for f in FIELDS]


def edges(r,day,night):
    # 60 full sessions before the signal day, split at the opening auction.
    z = normalize(r)
    kernel = np.maximum(z.T@z,0.)**2
    np.fill_diagonal(kernel,0.)
    for name,x,y in (("daily",r[:-1],r[1:]),
                     ("absolute",abs(r[:-1]),abs(r[1:])),
                     ("day_night",day[:-1],night[1:]),
                     ("night_day",night,day)):
        lag = normalize(x).T@normalize(y)
        yield name,kernel,np.maximum(lag-lag.T,0.)*kernel


def average(w,features):
    mass = w.sum(axis=0)
    return (w.T@features)/np.where(mass>1e-12,mass,np.inf)[:,None]


def sides(w,features):
    up = average(w,features)
    down = average(w.T,features)
    return np.column_stack((up,down,up-down))


def samples(panel,pool,years):
    cal = pd.Series(panel["dates"])
    clock = pd.DatetimeIndex(cal)
    sector = panel["industry"]
    active,b,op = inputs(panel,pool)
    close = panel["close"]
    for year in years:
        for date in split_dates(cal,year)[1]:
            t = clock.get_loc(date)
            ids = np.flatnonzero(active[t])
            sl = slice(t-60,t+1)
            r = b["ret1"][sl,ids]
            day = close[sl,ids]/op[sl,ids]-1
            night = op[sl,ids]/close[t-61:t,ids]-1
            if not np.isfinite(day+night+r).all():
                raise ValueError(date)
            group,cap = sector[t,ids],b["logcap"][t,ids]
            values = np.column_stack([b["ret5"][t,ids],day[-5:].mean(0),
                                      abs(r[-20:]).mean(0),b["turn20"][t,ids]])
            values = neutral(values,group,cap)
            history = (r[:-1],day[:-1],night[:-1])
            control = np.column_stack([b[k][t,ids] for k in CONTROLS])
            y = op[t+6,ids]/op[t+1,ids]-1
            yield date,t,ids,history,values,group,cap,control,y
        print(pool,year,flush=True)


def ic(x,y):
    good = np.isfinite(y)
    a = rankdata(np.column_stack([x,y])[good],axis=0)
    a -= a.mean(0)
    a /= np.maximum(np.linalg.norm(a,axis=0),1e-12)
    return a[:,:-1].T@a[:,-1]


def train(panel):
    rows = []
    for pool in POOLS:
        for date,_,_,h,v,g,c,_,y in samples(panel,pool,TRAIN):
            features = []
            for _,kernel,w in edges(*h):
                features.append(sides(w,v))
            peers = average(kernel,v)
            scores = neutral(np.column_stack([*features,peers]),g,c)
            rows.append([pool,date,*ic(np.column_stack([scores,v]),y)])
    frame = pd.DataFrame(rows,columns=["pool","date",*KEYS,
                          *["sync."+k for k in FIELDS],*["own."+k for k in FIELDS]])
    frame.to_csv(DEST/"dev.csv",index=False)
    return frame


def screen(frame):
    """One neighbor level and one directional spread shared between universes."""
    if set(frame.date.dt.year)!=set(TRAIN) or set(frame.pool)!=set(POOLS):
        raise ValueError("Development years and both pools required")
    if frame.duplicated(["pool","date"]).any():
        raise ValueError("Duplicate observation")
    annual = frame.groupby(["pool",frame.date.dt.year])[KEYS].mean()
    if len(annual)!=len(TRAIN)*len(POOLS) or not np.isfinite(annual).all().all():
        raise ValueError("Incomplete panel")
    means = frame.groupby("pool")[KEYS].mean().T
    rows = []
    for key in KEYS:
        graph,side,field = key.split(".")
        sign = 1 if means.loc[key].mean()>=0 else -1
        score = means.loc[key]*sign
        rows.append(dict(key=key,family="net" if side=="net" else "level",
                         sign=sign,positive=int((annual[key]*sign>0).sum()),
                         **score.to_dict(),weaker=score.min(),selected=False))
    table = pd.DataFrame(rows)
    # Prefer consistent annual signs, then maximize the weaker pool's mean IC.
    for _,block in table.groupby("family"):
        best = block.sort_values(["positive","weaker"],ascending=False).index[0]
        table.loc[best,"selected"] = True
    # Additional exploratory net spread: allow one adverse year across six.
    extra = table[(table.family=="net") & (table.positive>=5)]
    if not extra.empty:
        table.loc[extra.weaker.idxmax(),"selected"] = True
    return table


REPS = 20
WEIGHT = .25


def operator(w,side):
    def incoming(a):
        mass = a.sum(0)
        return a/np.where(mass>1e-12,mass,np.inf)
    if side=="up":
        return incoming(w)
    if side=="down":
        return incoming(w.T)
    if side=="net":
        return incoming(w)-incoming(w.T)
    raise ValueError(side)


def shuffled(a,x,p):
    # Each column is the projection after relabeling BOTH ends of every edge.
    u = x[np.argsort(p,axis=1)]@a
    return np.take_along_axis(u,p,axis=1).T


def evaluate(panel,selection,years=YEARS):
    rows = []
    for pool in POOLS:
        stocks = panel["stocks"]
        snapshots = []
        for date,t,ids,h,v,g,c,controls,y in samples(panel,pool,years):
            good = np.isfinite(y)
            rng = np.random.default_rng(30211+t)
            perms = np.stack([rng.permutation(len(v)) for _ in range(REPS)])
            own = -v[:,0]
            graphs = {name:w for name,kernel,w in edges(*h)}
            z = normalize(h[0])
            affinity = np.maximum(z.T@z,0.)**2
            np.fill_diagonal(affinity,0.)
            for item in selection[selection.selected].itertuples():
                graph,side,field = item.key.split(".")
                w = graphs[graph]
                x = v[:,FIELDS.index(field)]
                a = operator(w,side)
                # Keep the strongest same-pair information without time ordering.
                undirected = operator(w+w.T,"up").T@x
                synchronous = operator(affinity,"up").T@x
                raw = np.column_stack([a.T@x,operator(w.T,side).T@x,
                                       undirected,synchronous,shuffled(a,x,perms)])
                all_scores = item.sign*neutral(raw,g,c)
                true,reverse,symmetric,sync = all_scores[:,:4].T
                # For a symmetric graph the incoming minus outgoing flow is zero.
                no_direction = symmetric if side!="net" else np.zeros(len(v))
                enhanced = own[:,None]+WEIGHT*all_scores
                x_ic = np.column_stack([all_scores,enhanced,own,own+WEIGHT*no_direction])
                values = ic(x_ic,y)
                raw_ic,blend_ic = np.split(values[:-2],2)
                # Also condition on the same metric of the target, synchronous
                # peers, and symmetric connectivity. Redundancy handled by FWL.
                extra = np.column_stack([controls,own,v[:,FIELDS.index(field)],sync,symmetric])
                adjusted = orthogonalize(true[:,None],extra,g)[:,0]
                pure = ic(adjusted,y).item()
                beta = daily_beta(true[good,None],y[good],extra[good],g[good]).item()
                bins = np.array_split(np.argsort(true,kind="stable"),5)
                rows.append(dict(pool=pool,date=date,key=item.key,stocks=good.sum(),
                    ic=raw_ic[0],reverse=raw_ic[1],symmetric=raw_ic[2],sync=raw_ic[3],
                    shuffle=raw_ic[4:].mean(),pure=pure,beta=beta,
                    blend=blend_ic[0],blend_reverse=blend_ic[1],blend_shuffle=blend_ic[4:].mean(),
                    own=values[-2],blend_nodir=values[-1],
                    **{f"q{i+1}":np.nanmean(y[idx]) for i,idx in enumerate(bins)}))
                snapshots.append(pd.DataFrame(dict(date=date,stock=stocks[ids],key=item.key,
                    peer=true,own=own,blend=enhanced[:,0],adjusted=adjusted,y5=y)))
        pd.concat(snapshots,ignore_index=True).to_parquet(DEST/f"{pool}_scores.parquet",index=False)
    result = pd.DataFrame(rows)
    if not np.isfinite(result.select_dtypes("number")).all().all():
        raise ValueError("Incomplete scores")
    result.to_csv(DEST/"daily.csv",index=False)
    return result


def summarize(frame):
    records = []
    for (pool,key),g in frame.groupby(["pool","key"]):
        if set(g.date.dt.year)!=set(YEARS) or g.date.duplicated().any():
            raise ValueError("Bad evaluation period")
        row = dict(pool=pool,key=key,days=len(g),**g.mean(numeric_only=True).to_dict())
        for year,part in g.groupby(g.date.dt.year):
            row[f"ic_{year}"] = part.ic.mean()
            row[f"delta_{year}"] = (part.blend-part.own).mean()
        for name,s in dict(ic=g.ic,vs_random=g.ic-g.shuffle,vs_reverse=g.ic-g.reverse,
                           pure=g.pure,beta=g.beta,delta=g.blend-g.own,
                           vs_shuffled_blend=g.blend-g.blend_shuffle,
                           vs_nodir=g.blend-g.blend_nodir).items():
            se,t,p = nw(s,10)
            row.update({name:s.mean(),name+"_t":t,name+"_p":p,
                        name+"_lo":s.mean()-1.96*se,name+"_hi":s.mean()+1.96*se})
        records.append(row)
    table = pd.DataFrame(records)
    for col in table.filter(regex="_p$"):
        table[col[:-2]+"_holm"] = multipletests(table[col],method="holm")[1]
    return table


def run(reuse=False):
    DEST.mkdir(exist_ok=True)
    with np.load(ROOT_OUT/"panel.npz") as panel:
        dev = pd.read_csv(DEST/"dev.csv",parse_dates=["date"]) if reuse else train(panel)
        chosen = screen(dev)
        chosen.to_csv(DEST/"screen.csv",index=False)
        print(chosen[chosen.selected].to_string(index=False),flush=True)
        result = summarize(evaluate(panel,chosen))
    result.to_csv(DEST/"summary.csv",index=False)
    print(result[["pool","key","ic","pure","beta_t","own","blend","delta","delta_holm",
                  "vs_random_holm","vs_nodir_holm"]].round(5).to_string(index=False))


if __name__=="__main__":
    run()
