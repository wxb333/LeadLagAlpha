"""Fixed-rule stock selection with relabeled graphs and identical transaction costs."""
from collections import deque
import numpy as np
import pandas as pd

from .network import ROOT_OUT,POOLS,YEARS,inputs,neutral
from .signature import ordered,strongest
from .signature_opt import DEST,net,market_data,simulate_plan
from .replay import match

REPS = 99


def start_dates():
    """Delay the first annual entry 0-4 sessions, without changing the remaining dates."""
    from .signature_opt import plans,nw
    cap = int(pd.read_csv(DEST/"execution_screen.csv").query("selected").limit.unique().item())
    book = pd.read_csv(DEST/"book.csv")
    rows=[]
    with np.load(ROOT_OUT/"panel.npz") as panel:
        market = market_data(panel)
        for pool in POOLS:
            frame = pd.read_parquet(DEST/f"{pool}.parquet",columns=["date","stock","base","smooth5"])
            frame = frame[frame.date.dt.year.isin(YEARS)]
            frame["offset"] = frame.date.groupby(frame.date.dt.year).rank(method="dense")-1
            for k in ("base","smooth5"):
                for offset in range(5):
                    plan = plans(frame[frame.offset>=offset],k,*market[:2],[cap])[cap]
                    path,s = simulate_plan((*market,panel[pool+"_index"]),plan,1)
                    if offset==0:
                        ref=book.query("pool==@pool and signal==@k and limit==@cap and scenario=='normal'")
                        match(s["cagr"],ref.cagr.item())
                    active = (path.nav.pct_change()-path.benchmark.pct_change()).dropna()
                    _,t,p = nw(active,10)
                    rows.append(dict(pool=pool,signal=k,offset=offset,limit=cap,active_t=t,active_p=p,**s))
    result=pd.DataFrame(rows)
    result.to_csv(DEST/"starts.csv",index=False)
    print(result[["pool","signal","offset","cagr","excess_cagr","turnover","active_t"]].round(4).to_string(index=False))


def targets(x,active,prev,nstocks,cap,n=30):
    """Each row is one graph path. Retain top incumbents, then fill in rank order."""
    rank = np.argsort(-x,axis=1,kind="stable")
    if prev is None:
        return active[rank[:,:n]]
    held = np.zeros((len(x),nstocks),dtype=bool)
    row = np.arange(len(x))[:,None]
    held[row,prev] = True
    kept = held[row,active[rank]]
    kept &= kept.cumsum(axis=1)<=kept.sum(axis=1,keepdims=True)-cap
    fill = (~kept).cumsum(axis=1)<=n-kept.sum(axis=1,keepdims=True)
    return active[rank[kept|fill].reshape(len(x),n)]


def random_plans(panel,pool,cap):
    dates = pd.DatetimeIndex(panel["dates"])
    active,b,_ = inputs(panel,pool)
    count = len(panel["stocks"])
    sector = panel["industry"]
    days = pd.read_csv(DEST/f"{pool}_daily.csv",parse_dates=["date"]).date.drop_duplicates()
    days = pd.DatetimeIndex(days[days.dt.year.isin(YEARS)])
    trail = deque(maxlen=5)
    plans = dict(base={},smooth5={},equal={})
    for t in range(dates.get_loc(days[0])-4,dates.get_loc(days[-1])+1):
        ids = np.flatnonzero(active[t])
        h = b["ret1"][t-59:t+1,ids]
        w = strongest(ordered(h),10)
        rng = np.random.default_rng(202600+t)
        p = np.stack([np.arange(len(ids))]+[rng.permutation(len(ids)) for _ in range(REPS)])
        groups,caplog = sector[t,ids],b["logcap"][t,ids]
        raw = net(w,h[-1],groups,caplog,p)
        history = np.full((count,len(p)),np.nan)
        history[ids] = raw
        trail.append(history)
        if dates[t] not in days:
            continue
        mean = np.nanmean(np.stack([a[ids] for a in trail]),axis=0)
        for k,x in (("base",raw),("smooth5",neutral(mean,groups,caplog))):
            prev = plans[k].get(t)
            plans[k][t+1] = targets(x.T,ids,prev,count,cap)
        plans["equal"][t+1] = ids[None,:]
        if dates[t+1] not in days:
            for key in plans:
                plans[key][t+2] = np.empty((len(p),0),dtype=int)
        if dates[t-1].year!=dates[t].year:
            print(pool,dates[t].date(),flush=True)
    return plans


def run():
    cap = int(pd.read_csv(DEST/"execution_screen.csv").query("selected").limit.unique().item())
    book = pd.read_csv(DEST/"book.csv")
    rows,yearly = [],[]
    with np.load(ROOT_OUT/"panel.npz") as panel:
        market=market_data(panel)
        for pool in POOLS:
            plans = random_plans(panel,pool,cap)
            for name,plan in plans.items():
                for seed in range(1 if name=="equal" else REPS+1):
                    path,s = simulate_plan((*market,panel[pool+"_index"]),
                        {d:ids[seed] for d,ids in plan.items()},1)
                    rows.append(dict(pool=pool,signal=name,rep=seed,**s))
                    if seed==0:
                        ref=book.query("pool==@pool and signal==@name and limit==@cap and scenario=='normal'")
                        if name!="equal" and not ref.empty:
                            for field in ("turnover","cagr","ir","drawdown"):
                                match(s[field],ref[field].item())
                        nav,bench = 1.,1.
                        for y,g in path.groupby(path.date.dt.year):
                            end,index = g.nav.iloc[-1],g.benchmark.iloc[-1]
                            yearly.append(dict(pool=pool,signal=name,year=y,
                                net=end/nav-1,benchmark=index/bench-1,difference=end/nav-index/bench))
                            nav,bench = end,index
                sub = pd.DataFrame(rows).query("pool==@pool and signal==@name")
                print(pool,name,"CAGR",s["cagr"] if name=="equal" else sub.cagr.iloc[0],
                      "random mean",sub.cagr.iloc[1:].mean(),"rank",sub.cagr.rank(ascending=False).iloc[0],flush=True)
    pd.DataFrame(rows).to_csv(DEST/"placebo.csv",index=False)
    pd.DataFrame(yearly).to_csv(DEST/"years.csv",index=False)
    start_dates()


if __name__=="__main__":
    run()
