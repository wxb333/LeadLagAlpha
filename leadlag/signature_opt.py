"""Time-split improvements of signed net transmission, with execution kept separate."""
from collections import deque
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from statsmodels.stats.multitest import multipletests

from .network import ROOT_OUT,POOLS,YEARS,inputs,neutral,overlap
from .signals import normalize
from .evaluate import split_dates
from .signature import OUT_SIG,REPEATS,ordered,strongest
from .network_eval import CONTROLS,nw,daily_beta
from .network_book import performance
from .backtest import permissions,simulate,SCENARIOS
from .replay import rebuild,match

DEST = OUT_SIG/"optimization"
TRAIN = (2020,2021,2022)
NAMES = dict(base="原始净传导",stable5="5 日同向稳定边",stable20="20 日同向稳定边",
             margin="方向强度差",scaled="波动缩放",smooth3="3 日平滑",smooth5="5 日平滑")
CAPS = (1,3,6,30)


def stable(w,ids,old):
    # Persistence requires the same leader, follower AND response sign.
    a = overlap(ids,w,old)
    return w*(w*a>0)


def net(w,ret,sector,cap,p):
    inv = np.argsort(p,axis=1)
    x = ret[inv]
    incoming = np.take_along_axis(x@w,p,axis=1).T
    outgoing = np.take_along_axis(x@w.T,p,axis=1).T
    return neutral(incoming,sector,cap)-neutral(outgoing,sector,cap)


def smooth(trail,ids,n):
    # Each entry uses a full-calendar row indexed by permanent stock id.
    return np.nanmean(np.stack([x[ids] for x in list(trail)[-n:]]),axis=0)


def make_signals(h,ids,sector,cap,t,graphs,trail,total):
    w = strongest(ordered(h),10)
    if len(graphs)<20:
        graphs.append((ids,w))
        return None
    rng = np.random.default_rng(202600+t)
    p = np.stack([np.arange(len(ids))]+[rng.permutation(len(ids)) for _ in range(REPEATS)])
    today = h[-1]
    def flow(weights,source=today):
        return net(weights,source,sector,cap,p)
    base = flow(w)
    aligned = np.full((total,REPEATS+1),np.nan)
    aligned[ids] = base
    trail.append(aligned)
    old5,old20 = stable(w,ids,graphs[-5]),stable(w,ids,graphs[-20])
    # Keep the same edges but shrink each score by its competitor's magnitude.
    c = normalize(h[:-1]).T@normalize(h[1:])
    margin = np.sign(w)*np.maximum(abs(w)-abs(c.T),0.)
    scaled = today/np.maximum(h[-21:-1].std(axis=0),1e-8)
    graphs.append((ids,w))
    scores = dict(base=base,stable5=flow(old5),stable20=flow(old20),
                  margin=flow(margin),scaled=flow(w,scaled),
                  smooth3=neutral(smooth(trail,ids,3),sector,cap),
                  smooth5=neutral(smooth(trail,ids,5),sector,cap))
    count = np.count_nonzero(w)
    return scores,(np.count_nonzero(old5)/count,np.count_nonzero(old20)/count)


def build_pool(panel,pool):
    clock = pd.DatetimeIndex(panel["dates"])
    cal = pd.Series(clock)
    stocks = panel["stocks"]
    active,b,opening = inputs(panel,pool)
    industry = panel["industry"]
    graphs,trail = deque(maxlen=20),deque(maxlen=5)
    days = pd.DatetimeIndex(np.concatenate([split_dates(cal,y)[1] for y in (*TRAIN,*YEARS)]))
    start = clock.get_loc(days[0])
    rows,signals = [],[]
    for t in range(start-24,clock.get_loc(days[-1])+1):
        ids = np.flatnonzero(active[t])
        sector,cap = industry[t,ids],b["logcap"][t,ids]
        result = make_signals(b["ret1"][t-59:t+1,ids],ids,sector,cap,t,graphs,trail,len(stocks))
        if clock[t] not in days:
            continue
        scores,rates = result
        data = np.stack(list(scores.values()),axis=1)
        if not np.isfinite(data).all():
            raise ValueError("Invalid net flow")
        x = data[:,:,0]
        signals.append(pd.DataFrame(dict(date=clock[t],stock=stocks[ids],
                       **dict(zip(NAMES,x.T,strict=True)))))
        controls = np.column_stack([b[k][t,ids] for k in CONTROLS])
        for horizon in (1,5):
            y = opening[t+1+horizon,ids]/opening[t+1,ids]-1
            ok = np.isfinite(y)
            r = rankdata(np.column_stack([data.reshape(len(ids),-1),y])[ok],axis=0)
            r -= r.mean(0)
            r /= np.linalg.norm(r,axis=0)
            ic = (r[:,:-1].T@r[:,-1]).reshape(len(NAMES),REPEATS+1)
            beta = daily_beta(x[ok],y[ok],controls[ok],sector[ok])
            for j,k in enumerate(NAMES):
                rows.append(dict(date=clock[t],pool=pool,horizon=horizon,signal=k,
                    stocks=ok.sum(),ic=ic[j,0],random=ic[j,1:].mean(),beta=beta[j],
                    keep5=rates[0],keep20=rates[1]))
        if t==start or clock[t].year!=clock[t-1].year:
            print(pool,clock[t].date(),flush=True)
    daily = pd.DataFrame(rows)
    old = pd.read_csv(OUT_SIG/"net_daily.csv",parse_dates=["date"])
    for h in (1,5):
        prev = old[(old.pool==pool)&(old.label==f"open{h}")]
        new = daily[(daily.signal=="base")&(daily.horizon==h)]
        np.testing.assert_array_equal(new.date,prev.date)
        match(new[["ic","random","beta"]],prev[["ic","random","beta"]])
    daily.to_csv(DEST/f"{pool}_daily.csv",index=False)
    pd.concat(signals,ignore_index=True).to_parquet(DEST/f"{pool}.parquet",index=False)


def build():
    DEST.mkdir(parents=True,exist_ok=True)
    with np.load(ROOT_OUT/"panel.npz") as p:
        for pool in POOLS:
            build_pool(p,pool)


def select_signal(dev):
    """One rule for both universes, ranked only by the mean one-day development IC."""
    if set(dev.date.dt.year)!=set(TRAIN):
        raise ValueError("Use development data only")
    grid = dev[dev.horizon==1].groupby(["pool","signal"]).ic.mean().unstack("pool")
    grid = grid.loc[list(NAMES),list(POOLS)]
    if grid.isna().any().any():
        raise ValueError("Incomplete development screen")
    grid["mean_ic"] = grid.mean(axis=1)
    grid["selected"] = grid.index==grid.mean_ic.idxmax()
    return grid.reset_index()


def summarize(daily):
    rows=[]
    for (pool,h),g in daily.groupby(["pool","horizon"]):
        train = g[g.date.dt.year.isin(TRAIN)]
        test = g[g.date.dt.year.isin(YEARS)]
        base = test[test.signal=="base"].set_index("date").ic
        for k,group in test.groupby("signal"):
            f = group.set_index("date")
            pd.testing.assert_index_equal(f.index,base.index)
            row = dict(pool=pool,horizon=h,signal=k,days=len(f),
                       dev_ic=train.loc[train.signal==k,"ic"].mean(),
                       random=f.random.mean(),keep5=f.keep5.mean(),keep20=f.keep20.mean(),
                       **{str(y):f.ic[f.index.year==y].mean() for y in YEARS})
            for name,x in (("ic",f.ic),("beta",f.beta),("excess",f.ic-f.random),
                           ("delta",f.ic-base)):
                if name=="delta" and k=="base":
                    continue
                se,t,p = nw(x,4)
                row.update({name:x.mean(),name+"_t":t,name+"_p":p,
                            name+"_lo":x.mean()-1.96*se,name+"_hi":x.mean()+1.96*se})
            row["ic_t10"] = nw(f.ic,10)[1]
            rows.append(row)
    result = pd.DataFrame(rows)
    for name in ("ic","beta","excess","delta"):
        valid = result[name+"_p"].notna()
        result.loc[valid,name+"_holm"] = multipletests(result.loc[valid,name+"_p"],method="holm")[1]
    result.to_csv(DEST/"stats.csv",index=False)
    return result


def choose_names(ranked,held,limit,n=30):
    """Cap voluntary replacements of target names. Ineligible names always exit."""
    if len(ranked)<n or limit<1:
        raise ValueError("Invalid portfolio parameters")
    surviving = [i for i in ranked if i in held]
    keep = set(surviving[:max(0,len(surviving)-limit)])
    return np.array(sorted(keep)+[i for i in ranked if i not in keep][:n-len(keep)],dtype=int)


def plans(frame,signal,dates,stocks,caps):
    schedules = {limit:{} for limit in caps}
    for year,g in frame.groupby(frame.date.dt.year):
        held = {limit:set() for limit in caps}
        for d,f in g.groupby("date"):
            t = dates.get_loc(d)
            order = np.argsort(-f[signal].to_numpy(),kind="stable")
            ranked = stocks.get_indexer(f.stock)[order]
            if (ranked<0).any() or not np.isfinite(f[signal]).all() or dates[t+2].year!=year:
                raise ValueError("Invalid signal calendar")
            for limit in caps:
                ids = choose_names(ranked,held[limit],limit)
                held[limit] = set(ids)
                schedules[limit][t+1] = ids
        for limit in caps:
            schedules[limit][t+2] = np.array([],dtype=int)
    return schedules


def market_data(panel):
    dates,stocks = pd.DatetimeIndex(panel["dates"]),pd.Index(panel["stocks"])
    active = (panel["tradestatus"]==1)&(panel["open"]>0)
    buy,sell = permissions(stocks,panel["raw_open"],panel["preclose"],panel["is_st"],active)
    close = pd.DataFrame(np.where(active,panel["close"],np.nan)).ffill().fillna(0)
    op = np.where(active,panel["open"],close.shift(fill_value=0))
    return dates,stocks,op,close.to_numpy(),buy,sell


def simulate_plan(market,plan,scale,check=False):
    path,ledger = simulate(market,plan,scale,check)
    if check:
        dates,stocks,op,close,buy,sell,_ = market
        ix = dates.get_indexer(path.date)
        match(rebuild(ledger,dates[ix],stocks,op[ix],close[ix]),path.nav)
        i,j = dates.get_indexer(ledger.date),stocks.get_indexer(ledger.stock)
        if ((ledger.buy.gt(0)&~buy[i,j])|(ledger.sell.gt(0)&~sell[i,j])).any():
            raise ValueError("Invalid fill")
    stats = performance(path.nav.to_numpy(),path.benchmark.to_numpy())
    stats.update(turnover=(path.buy_frac+path.sell_frac).mean()/2,blocked=int(path.blocked.sum()))
    return path,stats


def select_cap(rows):
    if not rows.last_date.map(pd.Timestamp).dt.year.eq(TRAIN[-1]).all():
        raise ValueError("Execution tuning must end in 2022")
    grid = rows.groupby("limit").excess_cagr.mean()
    if set(grid.index)!=set(CAPS) or not np.isfinite(grid).all():
        raise ValueError("Incomplete execution screen")
    return int(grid.idxmax())


def tune_execution(panel,market,signal):
    dates,stocks = market[:2]
    end = dates.searchsorted(pd.Timestamp(year=YEARS[0],month=1,day=1))
    rows = []
    for pool in POOLS:
        f = pd.read_parquet(DEST/f"{pool}.parquet",columns=["date","stock",signal],
                            filters=[("date","<",pd.Timestamp("2023-01-01"))])
        dev_market = (dates[:end],stocks,*[x[:end] for x in market[2:]],panel[pool+"_index"][:end])
        for limit,plan in plans(f,signal,dates[:end],stocks,CAPS).items():
            path,stats = simulate_plan(dev_market,plan,1)
            rows.append(dict(pool=pool,signal=signal,limit=limit,last_date=path.date.iloc[-1],**stats))
    table = pd.DataFrame(rows)
    chosen = select_cap(table)
    table["selected"] = table.limit==chosen
    table.to_csv(DEST/"execution_screen.csv",index=False)
    return chosen


def evaluate_book(panel,market,signal,limit):
    dates,stocks = market[:2]
    rows,paths = [],[]
    old = pd.read_csv(OUT_SIG/"book.csv")
    for pool in POOLS:
        f = pd.read_parquet(DEST/f"{pool}.parquet")
        f = f[f.date.dt.year.isin(YEARS)]
        for k in dict.fromkeys(["base",signal]):
            for cap,plan in plans(f,k,dates,stocks,sorted({30,limit})).items():
                for case,scale in SCENARIOS.items():
                    path,stats = simulate_plan((*market,panel[pool+"_index"]),plan,scale,case=="normal")
                    if k=="base" and cap==30:
                        ref = old[(old.pool==pool)&(old.signal=="net_flow")&(old.scenario==case)].iloc[0]
                        for m in ("turnover","cagr","excess_cagr","ir","drawdown"):
                            match(stats[m],ref[m])
                    key=dict(pool=pool,signal=k,limit=cap,scenario=case,chosen=k==signal and cap==limit)
                    rows.append(dict(**key,**stats))
                    paths.append(path[["date","nav","benchmark","buy_frac","sell_frac","cost"]].assign(**key))
        print(pool,"cost checks complete",flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(DEST/"book.csv",index=False)
    pd.concat(paths,ignore_index=True).to_csv(DEST/"nav.csv",index=False)
    print(table[table.scenario=="normal"][["pool","signal","limit","cagr","excess_cagr","turnover","ir","drawdown"]].round(5).to_string(index=False))


def evaluate():
    daily = pd.concat([pd.read_csv(DEST/f"{pool}_daily.csv",parse_dates=["date"]) for pool in POOLS])
    screen = select_signal(daily[daily.date.dt.year.isin(TRAIN)])
    screen.to_csv(DEST/"signal_screen.csv",index=False)
    signal = screen.loc[screen.selected,"signal"].item()
    print(screen.round(6).to_string(index=False),flush=True)
    with np.load(ROOT_OUT/"panel.npz") as panel:
        market = market_data(panel)
        cap = tune_execution(panel,market,signal)
        print("Frozen:",signal,cap,flush=True)
        stats = summarize(daily)
        print(stats[stats.horizon==1][["pool","signal","ic","delta","delta_holm","ic_t","beta_t","excess_holm"]].round(5).to_string(index=False),flush=True)
        evaluate_book(panel,market,signal,cap)


if __name__=="__main__":
    build()
    evaluate()
