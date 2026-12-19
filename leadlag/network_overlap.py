"""Matched graph support, no-edges reversal and reception-factor ablations."""
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from .network import (OUT,ROOT_OUT,POOLS,inputs,demean,sparse,direction,neutral,FACTORS,RECEPTION)
from .network_eval import nw


def ic(x,y):
    return np.corrcoef(rankdata(x),rankdata(y))[0,1]


def run():
    daily,summary = [],[]
    original = [k for k in FACTORS if k not in RECEPTION]
    weights = pd.read_csv(OUT/"weights.csv",parse_dates=["date"]).query("method=='dynamic'")
    with np.load(ROOT_OUT/"panel.npz") as panel:
        dates, stocks, industry = pd.DatetimeIndex(panel["dates"]),panel["stocks"],panel["industry"]
        freeze = dates.searchsorted("2020-01-01")-5
        for pool in POOLS:
            valid,base,_ = inputs(panel,pool)
            # Restrict the linear IC weights and normalize again. Each factor's
            # historical mean IC is independent of the other factors in this rule.
            w = weights[weights.pool==pool].set_index("date")[original]
            w = w.div(w.abs().sum(axis=1),axis=0)
            def graph(t):
                ids = np.flatnonzero(valid[t])
                z = demean(base["ret1"][t-60:t+1,ids],industry[t,ids])
                return ids,sparse(direction(z[:-1])),z
            ref,edges,_ = graph(freeze)
            static = np.zeros((len(stocks),)*2)
            static[np.ix_(ref,ref)] = edges
            data = pd.read_parquet(OUT/f"{pool}_scores.parquet")
            log = pd.read_csv(OUT/f"{pool}_graphs.csv",parse_dates=["date"]).set_index(["date","graph"])
            for d,part in data.groupby("date"):
                t = dates.get_loc(d)
                ids,current,z = graph(t)
                np.testing.assert_array_equal(stocks[ids],part.stock)
                mask = current.sum(0)>0
                frozen = static[np.ix_(ids,ids)].sum(0)>0
                for name,has in [("dynamic",mask),("static",frozen)]:
                    np.testing.assert_allclose(has.mean(),log.loc[(d,name),"coverage"],atol=1e-12)
                labeled = part.y5.notna().to_numpy()
                matched = mask & frozen & labeled
                if matched.sum()<30:
                    raise ValueError("Small matched set")
                rev = neutral(-z[-5:].sum(0)[:,None],industry[t,ids],base["logcap"][t,ids])[:,0]
                y = part.y5.to_numpy()
                baseline = part[original].to_numpy()@w.loc[d].to_numpy()
                daily.append(dict(pool=pool,date=d,stocks=matched.sum(),
                    dynamic=ic(part.dynamic[matched],y[matched]),static=ic(part.static[matched],y[matched]),
                    full=ic(part.dynamic[labeled],y[labeled]),base12=ic(baseline[labeled],y[labeled]),
                    gap5=ic(part.gap5[labeled],y[labeled]),reversal=ic(rev[labeled],y[labeled])))
            frame = pd.DataFrame(daily).query("pool==@pool")
            for a,b in [("dynamic","static"),("gap5","reversal"),("full","base12")]:
                diff = frame[a]-frame[b]
                se,t,p = nw(diff,4)
                summary.append(dict(pool=pool,signal=a,reference=b,days=len(frame),
                    avg_stocks=frame.stocks.mean() if a=="dynamic" else data.y5.count()/len(frame),
                    ic=frame[a].mean(),reference_ic=frame[b].mean(),delta=diff.mean(),nw4_t=t,p=p,
                    low=diff.mean()-1.96*se,high=diff.mean()+1.96*se))
    pd.DataFrame(daily).to_csv(OUT/"overlap_daily.csv",index=False)
    result = pd.DataFrame(summary)
    result.to_csv(OUT/"overlap.csv",index=False)
    print(result.round(6).to_string(index=False))


if __name__=="__main__":
    run()
