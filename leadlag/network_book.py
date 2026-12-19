"""Offset-neutral performance of five equal initial allocations and saved audit evidence."""
import json
import numpy as np
import pandas as pd
from .network import OUT,ROOT_OUT,FACTORS,YEARS,POOLS,HORIZONS
from .network_eval import PORTFOLIOS, SCORES, CONTROLS
from .backtest import permissions, schedule, simulate, metrics, SCENARIOS
from .replay import rebuild, match


def performance(nav,bm):
    """Compounded annual return spread; IR uses arithmetic daily active returns."""
    nav,bm = np.asarray(nav),np.asarray(bm)
    match([nav[0],bm[0]],[1,1])
    active = np.diff(nav)/nav[:-1]-np.diff(bm)/bm[:-1]
    annual = 252/len(active)
    cagr,index = nav[-1]**annual-1,bm[-1]**annual-1
    return dict(net=nav[-1]-1,index_net=bm[-1]-1,cagr=cagr,index_cagr=index,
                excess_cagr=cagr-index,relative_cagr=(nav[-1]/bm[-1])**annual-1,
                excess_arithmetic=active.mean()*252,ir=active.mean()/active.std(ddof=1)*np.sqrt(252),
                drawdown=(nav/np.maximum.accumulate(nav)-1).min())


def verify(pool,frame,panel,dates,stocks,op):
    i,j = dates.get_indexer(frame.date),stocks.get_indexer(frame.stock)
    if (i<0).any() or (j<0).any() or not panel[pool][i,j].all() or frame.duplicated(["date","stock"]).any():
        raise ValueError("Invalid stock-days")
    np.testing.assert_array_equal(frame.date.unique(),np.concatenate([dates[dates.year==y][:-6] for y in YEARS]))
    for h in HORIZONS:
        valid = i+h+1<len(dates)
        np.testing.assert_allclose(frame.loc[valid,f"y{h}"],op[i[valid]+h+1,j[valid]]/op[i[valid]+1,j[valid]]-1,
                                   atol=1e-12,rtol=0)
    daily = pd.read_csv(OUT/"daily_ic.csv",parse_dates=["date"])
    w = pd.read_csv(OUT/"weights.csv",parse_dates=["date","first","last"])
    w = w[w.pool==pool]
    if not (w["last"] < w.date).all() or (dates.get_indexer(w["last"])-dates.get_indexer(w["first"])!=251).any():
        raise ValueError("Lookahead or incomplete rolling history")
    match(w[FACTORS].abs().sum(axis=1),1.)
    for method in ("equal","dynamic","max_icir"):
        weights = w[w.method==method].set_index("date").loc[frame.date,FACTORS].to_numpy()
        match((weights*frame[FACTORS].to_numpy()).sum(axis=1),frame[method])
        if method=="dynamic":
            match((weights*frame[["pure_"+k for k in FACTORS]].to_numpy()).sum(axis=1),frame.orthogonal)
    slopes = pd.read_csv(OUT/"daily_slopes.csv",parse_dates=["date"])
    corr = frame.dropna(subset=["y5"]).groupby("date")[SCORES+["y5"]].corr(method="spearman")
    match(corr.xs("y5",level=1)[SCORES],daily[daily.pool==pool][SCORES])
    # Unit-scaled inputs must have zero within-sector means and log-cap projection.
    norm = frame.groupby(["date","sector"])[FACTORS].mean().abs().to_numpy().max()
    size = frame[FACTORS].mul(frame.logcap,axis=0).groupby(frame.date).mean().abs().to_numpy().max()
    if max(norm,size)>1e-7:
        raise ValueError(f"Failed neutralization {norm} {size}")
    for year in YEARS:
        d = frame.loc[frame.date.dt.year==year,"date"].min()
        sub = frame[(frame.date==d)&frame.y5.notna()]
        controls = sub[CONTROLS].to_numpy()
        controls = np.clip(controls,*np.percentile(controls,[1,99],axis=0))
        design = np.column_stack([pd.get_dummies(sub.sector,dtype=float),controls])
        for name in ["dynamic",*FACTORS]:
            x = sub[name].to_numpy()
            x = (x-x.mean())/x.std()
            b = np.linalg.lstsq(np.column_stack([x,design]),sub.y5,rcond=None)[0][0]
            match(b,slopes.loc[(slopes.pool==pool)&(slopes.date==d),name].item())
    return dict(pool=pool,observations=len(frame),missing=int(frame.y5.isna().sum()),
                max_industry_mean=float(norm),max_size_product=float(size))


def run():
    performance_rows,paths,offsets,ledgers,reports = [],[],[],[],[]
    with np.load(ROOT_OUT/"panel.npz") as p:
        dates,stocks = pd.DatetimeIndex(p["dates"]),pd.Index(p["stocks"])
        active = (p["tradestatus"]==1)&(p["open"]>0)
        buy,sell = permissions(stocks,p["raw_open"],p["preclose"],p["is_st"],active)
        close = pd.DataFrame(np.where(p["tradestatus"]==1,p["close"],np.nan)).ffill().fillna(0)
        op = np.where(active,p["open"],close.shift(fill_value=0))
        close = close.to_numpy()
        for pool in POOLS:
            f = pd.read_parquet(OUT/f"{pool}_scores.parquet")
            audit = verify(pool,f,p,dates,stocks,np.where(active,op,np.nan))
            market = dates,stocks,op,close,buy,sell,p[pool+"_index"]
            err = 0.
            for model in PORTFOLIOS:
                plans = [schedule(f[["date","stock",model]],model,dates,stocks,offset=k) for k in range(5)]
                for case,scale in SCENARIOS.items():
                    key = dict(pool=pool,model=model,scenario=case)
                    sleeves = []
                    for k,plan in enumerate(plans):
                        path,leg = simulate(market,plan,scale,case=="normal")
                        offsets.append(dict(**key,offset=k,**metrics(path)))
                        sleeves.append(path)
                        if case=="normal":
                            ii,jj = dates.get_indexer(leg.date),stocks.get_indexer(leg.stock)
                            if ((leg.buy.gt(0)&~buy[ii,jj])|(leg.sell.gt(0)&~sell[ii,jj])).any():
                                raise ValueError("Invalid execution")
                            rows = dates.get_indexer(path.date)
                            wealth = rebuild(leg,dates[rows],stocks,op[rows],close[rows])
                            match(wealth,path.nav)
                            err = max(err,abs(wealth-path.nav).max())
                            ledgers.append(leg.assign(**key,offset=k))
                    # Each sleeve starts with 20%. No inter-sleeve rebalancing or trade netting.
                    nav = np.mean([x.nav for x in sleeves],axis=0)
                    bm = sleeves[0].benchmark.to_numpy()
                    paths.append(pd.DataFrame(dict(**key,date=sleeves[0].date,nav=nav,benchmark=bm)))
                    performance_rows.append(dict(**key,**performance(nav,bm)))
            reports.append(dict(**audit,max_nav_error=err))
            print(reports[-1],flush=True)
    pd.DataFrame(performance_rows).to_csv(OUT/"performance.csv",index=False)
    pd.DataFrame(offsets).to_csv(OUT/"sleeves.csv",index=False)
    pd.concat(paths).to_csv(OUT/"nav.csv",index=False)
    pd.concat(ledgers).to_parquet(OUT/"trades.parquet",index=False)
    (OUT/"audit.json").write_text(json.dumps(reports,indent=2),encoding="utf-8")


if __name__=="__main__":
    run()
