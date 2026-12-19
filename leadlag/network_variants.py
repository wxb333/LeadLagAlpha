"""Fixed factor variants, tested against the original scores on matched stocks."""
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from statsmodels.stats.multitest import multipletests

from .network import OUT, ROOT_OUT, POOLS, YEARS, inputs, demean, direction, sparse, neutral
from .network_eval import nw, CONTROLS
from .evaluate import split_dates


PAIRS = (("periphery","reversal"),("periphery","gap5"),
         ("blend","reversal"),("blend","gap5"),("blend","low_rank"),
         ("burst","flow1"),("burst","volume_flow"),("smooth","low_rank"))
NAMES = list(dict.fromkeys(k for pair in PAIRS for k in pair))


def smooth_centrality(data):
    """Trailing 20 calendar sessions, aligned by stock, including the signal close."""
    panel = data.pivot(index="date",columns="stock",values="dynamic_leader_rank").sort_index()
    mean = panel.rolling(20,min_periods=1).mean()
    return -mean.to_numpy()[mean.index.get_indexer(data.date),mean.columns.get_indexer(data.stock)]


def turnover(now,old):
    return 1-len(now & old)/max(len(now),len(old))


def variants(raw_reversal, central, a, day_return, ratio, sector, cap):
    """All inputs are observable at the signal close. Keep inactive edge mass at zero."""
    w = a/np.where(a.sum(0)>0,a.sum(0),1.)
    burst = (day_return*(ratio>=1.5))@w
    tilt = 1.5-(rankdata(central)-.5)/len(central)
    reversal,periphery,burst = neutral(
        np.column_stack([raw_reversal,raw_reversal*tilt,burst]),sector,cap).T
    return dict(reversal=reversal,periphery=periphery,burst=burst,
                low_rank=-central,blend=(reversal-central)/2)


def evaluate(panel,pool):
    cal = pd.Series(panel["dates"])
    clock = pd.DatetimeIndex(cal)
    stocks = panel["stocks"]
    eligible,base,_ = inputs(panel,pool)
    signals = ["gap5","flow1","volume_flow","leader_rank"]
    cols = ["date","stock","y5","sector",*CONTROLS,*["dynamic_"+k for k in signals]]
    data = pd.read_parquet(OUT/f"{pool}_features.parquet",columns=cols)
    days = pd.DatetimeIndex(np.concatenate([split_dates(cal,y)[1] for y in range(2020,YEARS[-1]+1)]))
    data["smooth"] = smooth_centrality(data)
    np.testing.assert_array_equal(data.date.unique(),clock[clock.year>=2020])
    rows = []
    picks = {}
    for d,b in data.groupby("date"):
        t = clock.get_loc(d)
        ids = np.flatnonzero(eligible[t])
        np.testing.assert_array_equal(stocks[ids],b.stock)
        sector,cap = b.sector.to_numpy(),b.logcap.to_numpy()
        smooth = neutral(b[["smooth"]].to_numpy(),sector,cap)[:,0]
        picks[t] = {}
        for k,v in (("smooth",smooth),("low_rank",-b.dynamic_leader_rank.to_numpy())):
            picks[t][k] = set(ids[np.argsort(-v,kind="stable")[:int(np.ceil(len(ids)/5))]])
        if d not in days:
            continue
        z = demean(base["ret1"][t-60:t+1,ids],sector)
        a = sparse(direction(z[:-1]))
        x = variants(-z[-5:].sum(0),b.dynamic_leader_rank.to_numpy(),a,z[-1],
                     b.volume_shock.to_numpy(),sector,cap)
        x.update({k:b["dynamic_"+k].to_numpy() for k in signals[:-1]})
        x["smooth"] = smooth
        use = b.y5.notna().to_numpy()
        y = b.y5.to_numpy()[use]
        scores = np.column_stack([x[k] for k in NAMES])[use]
        ranks = rankdata(np.column_stack([scores,y]),axis=0)
        ic = np.corrcoef(ranks.T)[:-1,-1]
        if not np.isfinite(ic).all():
            raise ValueError(f"Undefined IC on {pool} {d}")
        row = dict(date=d,pool=pool,stocks=len(y),**dict(zip(NAMES,ic)))
        for k in picks[t]:
            row["turn5_"+k] = turnover(picks[t][k],picks[t-5][k]) if t-5 in picks else np.nan
        # Add the exact, already-neutralized reversal to the style controls.
        controls = b[CONTROLS].to_numpy()[use]
        for name,extra in (("periphery",["reversal","low_rank"]),
                           ("blend",["reversal"]),("burst",["flow1","volume_flow"]),
                           ("smooth",["low_rank"])):
            # Partial out the original components without clipping them a second time.
            c = np.clip(controls,*np.percentile(controls,[1,99],axis=0))
            design = np.column_stack([pd.get_dummies(sector[use],dtype=float),c,
                                      *[x[k][use] for k in extra]])
            feature = x[name][use]
            feature = (feature-feature.mean())/feature.std()
            res = feature-design@np.linalg.lstsq(design,feature,rcond=None)[0]
            row["beta_"+name] = res@y/(res@res)
        rows.append(row)
    return pd.DataFrame(rows)


def summarize(daily):
    results,slopes = [],[]
    for pool,data in daily.groupby("pool"):
        year = data.date.dt.year
        test = data[year.isin(YEARS)]
        for k,ref in PAIRS:
            diff = test[k]-test[ref]
            se,t,p = nw(diff,4)
            results.append(dict(pool=pool,signal=k,reference=ref,days=len(diff),
                ic=test[k].mean(),baseline=test[ref].mean(),delta=diff.mean(),
                low=diff.mean()-1.96*se,high=diff.mean()+1.96*se,nw4_t=t,p=p,
                early_delta=(data[k]-data[ref])[year<YEARS[0]].mean(),
                **{str(y):diff[test.date.dt.year==y].mean() for y in YEARS}))
        print(pool,test[["turn5_smooth","turn5_low_rank"]].mean().to_dict())
        for k in ("periphery","blend","burst","smooth"):
            b = test["beta_"+k]
            _,t,p = nw(b,4)
            slopes.append(dict(pool=pool,signal=k,beta=b.mean(),nw4_t=t,p=p))
    for path,rows in (("variants",results),("variant_slopes",slopes)):
        out = pd.DataFrame(rows)
        out["holm_p"] = multipletests(out.p,method="holm")[1]
        out.to_csv(OUT/(path+".csv"),index=False)
        print(out.round(5).to_string(index=False))


def run():
    with np.load(ROOT_OUT/"panel.npz") as panel:
        daily = pd.concat([evaluate(panel,pool) for pool in POOLS],ignore_index=True)
    test = daily[daily.date.dt.year.isin(YEARS)]
    for path,keys in (("daily_ic",["gap5","flow1","volume_flow"]),("overlap_daily",["reversal"])):
        base = pd.read_csv(OUT/(path+".csv"),parse_dates=["date"])
        np.testing.assert_array_equal(test[["date","pool"]],base[["date","pool"]])
        np.testing.assert_allclose(test[keys],base[keys],atol=1e-10,rtol=0)
    daily.to_csv(OUT/"variants_daily.csv",index=False)
    summarize(daily)


if __name__=="__main__":
    run()
