"""Rolling residual lead-lag graphs and matched alternatives. Rows lead columns."""
from collections import deque
import networkx as nx
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from .data import OUT as ROOT_OUT, POOLS
from .signals import normalize, BASE

OUT = ROOT_OUT / "network"
KINDS = ("dynamic","random","static","undirected")
RECEPTION = ["in_strength","in_concentration","net_influence"]
FACTORS = ["flow1","flow5","volume_flow","gap1","gap5","gap20",
           "out_degree","out_strength","leader_rank","jaccard","cosine","persistent_flow",
           *RECEPTION]
HORIZONS = [1,2,3,5,10,20]
LAGS = [1,2,3]
YEARS = [2023,2024,2025]


def demean(x, sectors):
    """Rows are dates/factors, columns are stocks. Remove market and sector means."""
    _, labels = np.unique(sectors, return_inverse=True)
    g = np.eye(labels.max()+1)[labels]
    z = x-x.mean(axis=1,keepdims=True)
    return z-((z@g)/g.sum(axis=0))[:,labels]


def neutral(x, sectors, logcap):
    """Clip at 1/99%, partial out sector and log-cap, scale to unit population SD."""
    lo,hi = np.percentile(x,[1,99],axis=0)
    z = demean(np.vstack((logcap,np.clip(x,lo,hi).T)),sectors)
    cap = z[0]
    clean = z[1:]-np.outer(z[1:]@cap,cap)/max(cap@cap,1e-14)
    s = clean.std(axis=1)
    return (clean/np.where(s>1e-10,s,np.inf)[:,None]).T


def direction(history):
    total = np.zeros((history.shape[1],)*2)
    for lag in LAGS:
        c = normalize(history[:-lag]).T @ normalize(history[lag:])
        total += (c-c.T)/lag
    return total/sum(1/l for l in LAGS)


def sparse(scores,k=10):
    scores = scores.copy()
    np.fill_diagonal(scores,0.)
    ids = np.argpartition(scores,-k,axis=0)[-k:]
    w = np.zeros_like(scores)
    j = np.arange(len(w))
    w[ids,j] = np.maximum(0.,scores[ids,j])
    w[w<1e-12] = 0.
    return w


def pagerank(w):
    """Reverse weighted PageRank, checked against NetworkX on annual snapshots."""
    n = len(w)
    op = csr_matrix(w)
    empty = w.sum(axis=0)==0
    pr = np.full(n,1/n)
    for _ in range(200):
        v = .85*(op@pr+pr[empty].sum()/n)+.15/n
        if abs(v-pr).sum()<1e-11:
            return v
        pr = v
    raise ArithmeticError("PageRank failed to converge")


def overlap(ids, a, past):
    if past is None:
        return np.zeros_like(a)
    old_ids, old = past
    _,new_idx,old_idx = np.intersect1d(ids,old_ids,assume_unique=True,return_indices=True)
    m = np.zeros_like(a)
    m[np.ix_(new_idx,new_idx)] = old[np.ix_(old_idx,old_idx)]
    return m


def factors(a, ids, past, returns, volume, check=False):
    """Rows lead columns. Measure both strength sums before normalizing edges."""
    total = a.sum(axis=0)
    w = a/np.where(total>0,total,1.)
    concentration = np.einsum("ij,ij->j",w,w)
    # Suppress roundoff in the zero net strength of symmetric graphs.
    net = a.sum(axis=1)-total
    net[np.abs(net)<1e-12] = 0.
    pr = pagerank(w)
    if check:
        g = nx.from_numpy_array(a.T,create_using=nx.DiGraph)
        exact = nx.pagerank(g,alpha=.85,tol=1e-13,max_iter=250)
        np.testing.assert_allclose(pr,list(exact.values()),atol=2e-10,rtol=0)
    r = np.stack([returns[-k:].sum(0) for k in (1,5,20)])
    flow = r@w
    gaps = (flow-r)*(total>0)
    old = overlap(ids,a,past)
    old_count,old_norm = np.zeros((2,len(ids)))
    if past is not None:
        old_ids,raw = past
        _,i,j = np.intersect1d(ids,old_ids,assume_unique=True,return_indices=True)
        old_count[i] = np.count_nonzero(raw[:,j],axis=0)
        old_norm[i] = np.linalg.norm(raw[:,j],axis=0)
    common = (old>0)&(a>0)
    n = common.sum(0)
    union = old_count+np.count_nonzero(a,axis=0)-n
    jac = n/np.maximum(union,1)
    cosine = (old*a).sum(0)/np.maximum(old_norm*np.linalg.norm(a,axis=0),1e-20)
    return np.column_stack([flow[0],flow[1],(r[0]*np.log1p(volume))@w,*gaps,
                            np.count_nonzero(a,axis=1)/(len(a)-1),w.sum(1),pr,
                            jac,cosine,r[0]@(w*common),total,concentration,net])


def inputs(panel, pool):
    eligible = panel[pool] & (panel["is_st"]==0)
    active = panel["tradestatus"]==1
    opening = np.where(active,panel["open"],np.nan)
    close = pd.DataFrame(np.where(active,panel["close"],np.nan))
    volume = pd.DataFrame(np.where(active,panel["volume"],np.nan))
    ret = close.pct_change(fill_method=None)
    turn = pd.DataFrame(panel["turn"])
    cap = pd.DataFrame(panel["float_cap_proxy"]).shift()
    base = dict(ret1=ret,ret5=close/close.shift(5)-1,ret20=close/close.shift(20)-1,
                risk20=ret.rolling(20).std(),volume_shock=volume/volume.shift().rolling(20).mean(),
                turn=turn,turn20=turn.rolling(20).mean(),logcap=np.log(cap.where(cap>0)))
    arrays = {k:x.to_numpy() for k,x in base.items()}
    for a in arrays.values():
        eligible &= np.isfinite(a)
    eligible &= ret.shift().rolling(60).count().to_numpy()==60
    return eligible,arrays,opening


def build(panel, pool):
    dates,stocks = pd.DatetimeIndex(panel["dates"]),panel["stocks"]
    sectors = panel["industry"]
    eligible,arrays,opening = inputs(panel,pool)
    start = dates.searchsorted("2020-01-01")
    prev = {name:deque(maxlen=5) for name in KINDS}
    graph_log, parts, sample = [],[],[]
    ref = np.zeros((len(stocks),)*2)
    for t in range(start-5,len(dates)):
        date = dates[t]
        ids = np.flatnonzero(eligible[t])
        if len(ids)<30:
            raise ValueError(f"Insufficient observations on {date}")
        sect = sectors[t,ids]
        data = {k:x[t,ids] for k,x in arrays.items()}
        z = demean(arrays["ret1"][t-60:t+1,ids],sect)
        hist = z[:-1]
        dynamic = sparse(direction(hist))
        if t==start-5:
            ref[np.ix_(ids,ids)] = dynamic
        standard = normalize(hist)
        knn = sparse(standard.T@standard)
        undirected = np.maximum(knn,knn.T)
        perm = np.random.default_rng(42+t).permutation(len(ids))
        graphs = dict(dynamic=dynamic,random=dynamic[np.ix_(perm,perm)],
                      static=ref[np.ix_(ids,ids)],undirected=undirected)
        row = dict(date=date,stock=stocks[ids],sector=sect,**data)
        snapshot = t>=start and dates[t-1].year!=date.year
        for kind,a in graphs.items():
            q = prev[kind]
            if t>=start:
                x = factors(a,ids,q[0],z,data["volume_shock"],snapshot)
                clean = neutral(x,sect,data["logcap"])
                for j,key in enumerate(FACTORS):
                    row[kind+"_"+key] = clean[:,j]
                graph_log.append((date,kind,len(ids),np.count_nonzero(a),
                                  (a.sum(axis=0)>0).mean(),x[:,9].mean()))
                if snapshot and kind=="dynamic":
                    i,j = np.nonzero(a)
                    sample.append(pd.DataFrame(dict(date=date,leader=stocks[ids[i]],
                        follower=stocks[ids[j]],score=a[i,j],weight=a[i,j]/a.sum(0)[j])))
            q.append((ids,a))
        if t<start:
            continue
        for h in HORIZONS:
            row[f"y{h}"] = (opening[t+1+h,ids]/opening[t+1,ids]-1
                             if t+1+h<len(dates) else np.nan)
        parts.append(pd.DataFrame(row))
        if snapshot:
            print(pool,date.date(),len(ids),flush=True)
    pd.DataFrame(graph_log,columns=["date","graph","stocks","edges","coverage","jaccard"]).to_csv(
        OUT/f"{pool}_graphs.csv",index=False)
    pd.concat(sample).to_csv(OUT/f"{pool}_edges.csv",index=False)
    pd.concat(parts,ignore_index=True).to_parquet(OUT/f"{pool}_features.parquet",index=False)


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    with np.load(ROOT_OUT/"panel.npz") as panel:
        for name in POOLS:
            build(panel,name)
