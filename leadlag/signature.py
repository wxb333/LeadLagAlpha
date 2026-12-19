"""Directed ordered lag-one Signature networks, Cartea et al. (2026), E.2 and (18)-(19)."""
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from statsmodels.stats.multitest import multipletests

from .network import OUT, ROOT_OUT, POOLS, YEARS, inputs, neutral, demean, sparse
from .signals import area, normalize
from .evaluate import split_dates
from .network_eval import CONTROLS, daily_beta, nw

NAMES = dict(sig05="传导 5%",sig10="传导 10%",sig20="传导 20%",
             frozen="前日冻结图",residual="行业残差传导",balance="入边符号平衡",
             receive="绝对入强度",influence="绝对出强度",disparity="净输出强度",
             shock="领先股绝对波动",gap="相对波动偏离")
FACTORS = list(NAMES)
LABELS = ["close1","overnight","intraday","open1","open5"]
BASE = ["legacy","plain","no_sign","own_risk"]
REPEATS = 5
OUT_SIG = OUT/"signature"


def ordered(history):
    # E.2 fixes the orientation: stock i at s paired with stock j at s+1.
    lag = normalize(history[:-1]).T @ normalize(history[1:])
    return np.where(np.abs(lag)>np.abs(lag.T),lag,0.)


def strongest(matrix,percent):
    """Take ceil(kappa*(N-1)) by magnitude per target, keeping the signed scores."""
    k = (percent*(len(matrix)-1)+99)//100
    idx = np.argpartition(np.abs(matrix),-k,axis=0)[-k:]
    w = np.zeros_like(matrix)
    col = np.arange(len(w))
    w[idx,col] = matrix[idx,col]
    return w


def permuted_signals(mats,ret,risk,perms):
    """Reassign the entire graph, including signs, to the same day's names."""
    inv = np.argsort(perms,axis=1)
    def project(w,vec):
        # Equivalent to vec @ w[np.ix_(p,p)] for each permutation p.
        return np.take_along_axis(vec[inv]@w,perms,axis=1)
    main = mats[1]
    ab = np.abs(main)
    mass = ab.sum(0)
    outgoing = ab.sum(1)
    z = project(ab,risk)/np.where(mass[perms]>0,mass[perms],1.)
    return np.stack([*[project(w,ret) for w in mats[:4]],project(mats[4],mats[5]),
        (main.sum(0)/np.where(mass>0,mass,1.))[perms],mass[perms],outgoing[perms],
        (outgoing-mass)[perms],z,(z-risk)*(mass[perms]>0)],axis=2)


def signals(history,sector,seed):
    # 61 rows, ending at today's close. Main and frozen graphs use 60 rows each.
    today = history[-1]
    eps = demean(history[1:],sector)
    risk = demean(np.abs(history[-20:]).mean(0)[None,:],sector)[0]
    directed = ordered(history[1:])
    main = strongest(directed,10)
    mats = [strongest(directed,5),main,strongest(directed,20),
            strongest(ordered(history[:-1]),10),strongest(ordered(eps),10),eps[-1]]
    ids = np.arange(len(today))
    rng = np.random.default_rng(seed)
    perms = np.stack([ids]+[rng.permutation(ids) for _ in range(REPEATS)])
    batch = permuted_signals(mats,today,risk,perms)
    reverse = permuted_signals([w.T for w in mats[:5]]+[eps[-1]],today,risk,ids[None,:])[0]
    # Compare with the initial project's area score and with lag-one without direction selection.
    old = sparse(area(history[:-1]))
    old /= np.where(old.sum(0)>0,old.sum(0),1.)
    lag = normalize(history[1:-1]).T@normalize(history[2:])
    np.fill_diagonal(lag,0.)
    plain = strongest(lag,10)
    base = np.column_stack([today@old,today@plain,today@np.abs(main),-risk])
    return batch,reverse,base,main


def labels(op,close,t,ids):
    start = op[t+1,ids]
    return np.column_stack([close[t+1,ids]/close[t,ids]-1,
        start/close[t,ids]-1,close[t+1,ids]/start-1,
        op[t+2,ids]/start-1,op[t+6,ids]/start-1])


def generate(panel,pool):
    cal = pd.Series(panel["dates"])
    clock = pd.DatetimeIndex(cal)
    sector,stocks = panel["industry"],panel["stocks"]
    active,b,op = inputs(panel,pool)
    close = np.where(panel["tradestatus"]==1,panel["close"],np.nan)
    samples,edges = [],[]
    columns = [*FACTORS,*["rev_"+k for k in FACTORS],
               *[f"perm{j}_"+k for j in range(REPEATS) for k in FACTORS],*BASE]
    for year in range(2020,YEARS[-1]+1):
        days = split_dates(cal,year)[1]
        for d in days:
            t = clock.get_loc(d)
            ids = np.flatnonzero(active[t])
            groups = sector[t,ids]
            hist = b["ret1"][t-60:t+1,ids]
            batch,reverse,base,w = signals(hist,groups,202600+t)
            x = neutral(np.column_stack([batch[0],reverse,*batch[1:],base]),groups,b["logcap"][t,ids])
            if not np.isfinite(x).all():
                raise ValueError("Invalid factor")
            y = labels(op,close,t,ids)
            samples.append(pd.DataFrame(dict(date=d,stock=stocks[ids],sector=groups,
                **{k:b[k][t,ids] for k in CONTROLS},**dict(zip(columns,x.T,strict=True)),
                paper_raw=batch[0,:,1],**dict(zip(LABELS,y.T,strict=True)))))
            if d==days.iloc[0]:
                i,j = np.nonzero(w)
                edges.append(pd.DataFrame(dict(date=d,pool=pool,leader=stocks[ids[i]],
                    follower=stocks[ids[j]],weight=w[i,j],source_return=hist[-1,i])))
        print(pool,year,flush=True)
    pd.concat(samples,ignore_index=True).to_parquet(OUT_SIG/f"{pool}.parquet",index=False)
    pd.concat(edges,ignore_index=True).to_csv(OUT_SIG/f"{pool}_edges.csv",index=False)


def build():
    OUT_SIG.mkdir(parents=True,exist_ok=True)
    with np.load(ROOT_OUT/"panel.npz") as panel:
        for pool in POOLS:
            generate(panel,pool)


def daily_metrics(frame,pool):
    # All columns are computed before any future-return filtering.
    results = []
    n = len(FACTORS)
    cols = [*FACTORS,*["rev_"+k for k in FACTORS],
            *[f"perm{j}_"+k for j in range(REPEATS) for k in FACTORS],*BASE,"paper_raw"]
    for d,f in frame.groupby("date"):
        x = f[cols].to_numpy()
        c = f[CONTROLS].to_numpy()
        sector = f.sector.to_numpy()
        for name in LABELS:
            y = f[name].to_numpy()
            ok = np.isfinite(y)
            r = rankdata(np.column_stack([x[ok],y[ok]]),axis=0)
            r -= r.mean(0)
            r /= np.linalg.norm(r,axis=0)
            ic = r[:,:-1].T@r[:,-1]
            placebo = ic[2*n:(2+REPEATS)*n].reshape(REPEATS,n).mean(0)
            beta = daily_beta(x[ok,:n],y[ok],c[ok],sector[ok])
            groups = np.ceil(rankdata(x[ok,:n],axis=0)*5/ok.sum())
            avg = lambda g: ((groups==g)*y[ok,None]).sum(0)/(groups==g).sum(0)
            spread = avg(5)-avg(1)
            results.append(dict(date=d,pool=pool,label=name,stocks=ok.sum(),
                **dict(zip(FACTORS,ic[:n])),**dict(zip(BASE+["paper_raw"],ic[-len(BASE)-1:])),
                **{"rev_"+k:v for k,v in zip(FACTORS,ic[n:2*n])},
                **{"perm_"+k:v for k,v in zip(FACTORS,placebo)},
                **{"beta_"+k:v for k,v in zip(FACTORS,beta)},
                **{"spread_"+k:v for k,v in zip(FACTORS,spread)}))
    table = pd.DataFrame(results)
    if not np.isfinite(table.iloc[:,3:].to_numpy()).all():
        raise ValueError("Invalid ranks or regression")
    return table


def summarize(daily):
    results,comparisons = [],[]
    for (pool,label),g in daily.groupby(["pool","label"]):
        train = g[g.date.dt.year<YEARS[0]]
        test = g[g.date.dt.year.isin(YEARS)]
        for k in FACTORS:
            dev = train[k].mean()
            sign = 1 if dev>=0 else -1
            x = test[k]
            _,t,p = nw(x,4)
            _,bt,bp = nw(test["beta_"+k],4)
            results.append(dict(pool=pool,label=label,signal=k,days=len(x),dev_ic=dev,
                dev_consistent=bool((train[k].groupby(train.date.dt.year).mean()*sign>0).all()),
                ic=x.mean(),nw4_t=t,nw10_t=nw(x,10)[1],p=p,beta_t=bt,beta_p=bp,
                annual_hac=t*np.sqrt(252/len(x)),spread=test["spread_"+k].mean(),
                **{str(y):x[test.date.dt.year==y].mean() for y in YEARS}))
            refs = ["perm_"+k,"rev_"+k]
            if k=="sig10":
                refs.extend(["legacy","no_sign","plain","frozen"])
            if k=="gap":
                refs.append("own_risk")
            for ref in refs:
                diff = x-test[ref]
                se,stat,pvalue = nw(diff,4)
                comparisons.append(dict(pool=pool,label=label,signal=k,reference=ref,
                    baseline=test[ref].mean(),delta=diff.mean(),nw4_t=stat,p=pvalue,
                    low=diff.mean()-1.96*se,high=diff.mean()+1.96*se))
    stats = pd.DataFrame(results)
    pairs = pd.DataFrame(comparisons)
    for table,key in ((stats,"p"),(stats,"beta_p"),(pairs,"p")):
        table["holm_"+key] = multipletests(table[key],method="holm")[1]
    stats.to_csv(OUT_SIG/"summary.csv",index=False)
    pairs.to_csv(OUT_SIG/"comparisons.csv",index=False)
    print(stats.query("signal=='sig10' or holm_p<0.05")[
        ["pool","label","signal","dev_ic","ic","nw4_t","holm_p","beta_t","holm_beta_p"]].round(5).to_string(index=False))


def evaluate():
    parts = []
    for pool in POOLS:
        f = pd.read_parquet(OUT_SIG/f"{pool}.parquet")
        sample = pd.read_csv(OUT_SIG/f"{pool}_edges.csv",parse_dates=["date"])
        for d,e in sample.groupby("date"):
            block = f[f.date==d].set_index("stock")
            sums = (e.weight*e.source_return).groupby(e.follower).sum()
            np.testing.assert_allclose(sums.reindex(block.index,fill_value=0),block.paper_raw,
                                       rtol=0,atol=1e-10)
        part = daily_metrics(f,pool)
        part.to_csv(OUT_SIG/f"{pool}_daily.csv",index=False)
        parts.append(part)
        print(pool,len(part),flush=True)
    daily = pd.concat(parts,ignore_index=True)
    ref = pd.read_csv(OUT/"single_daily.csv",parse_dates=["date"])
    ref = ref[ref.signal=="gap_abs_20"].set_index("date")
    check = daily[(daily.pool=="zz500")&(daily.label=="open5")&daily.date.dt.year.isin(YEARS)].set_index("date")
    pd.testing.assert_index_equal(check.index,ref.index)
    np.testing.assert_allclose(ref.no_leader,check.own_risk,rtol=0,atol=1e-10)
    summarize(daily)


if __name__=="__main__":
    build()
    evaluate()
