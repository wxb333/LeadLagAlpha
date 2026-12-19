"""Factor-only rolling IC aggregation and cross-sectional effectiveness tests."""
import numpy as np
import pandas as pd
from scipy.stats import rankdata
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

from .network import (OUT, ROOT_OUT, FACTORS, KINDS, YEARS, HORIZONS,
                      POOLS, BASE, demean)
from .evaluate import split_dates

WINDOW = 252
SHRINK = .25
PORTFOLIOS = ["equal","dynamic","max_icir","orthogonal"]
SCORES = [*FACTORS,*KINDS,"equal","max_icir","orthogonal"]
CONTROLS = ["ret1","ret5","ret20","risk20","turn20","volume_shock","logcap"]


def columns(kind):
    return [kind+"_"+x for x in FACTORS]


def directions(values):
    # Directions are determined from realized history, never from test-period averages.
    mu = values.mean(axis=0)
    cov = np.cov(values,rowvar=False)
    reg = (1-SHRINK)*cov + SHRINK*np.diag(np.diag(cov)) + 1e-8*np.eye(len(mu))
    optimal = np.linalg.solve(reg,mu)
    def scale(v):
        return v/max(np.abs(v).sum(),1e-15)
    return scale(np.sign(mu)),scale(mu),scale(optimal)


def trailing_ic(frame,cal):
    """Daily IC rows are indexed by the day the five-day return becomes observable."""
    cols = [c for k in KINDS for c in columns(k)]
    clock = pd.DatetimeIndex(cal)
    values,ends = [],[]
    for d,b in frame.groupby("date"):
        loc = clock.get_loc(d)+6
        if loc>=len(clock):
            continue
        r = rankdata(b.loc[b.y5.notna(),cols+["y5"]].to_numpy(),axis=0)
        r -= r.mean(axis=0)
        norms = np.linalg.norm(r,axis=0)
        denom = norms[:-1]*norms[-1]
        # A constant factor carries no ranking information on that date.
        values.append(np.divide(r[:,:-1].T@r[:,-1],denom,out=np.zeros(len(cols)),where=denom>0))
        ends.append(clock[loc])
    return pd.DataFrame(values,index=pd.DatetimeIndex(ends),columns=cols)


def prior_window(history,date):
    end = history.index.searchsorted(date,side="left")
    if end < WINDOW:
        raise ValueError("Insufficient matured IC history")
    return history.iloc[end-WINDOW:end]


def orthogonalize(x,c,sectors):
    """Remove observable traditional exposures before selecting portfolio names."""
    lo,hi = np.percentile(c,[1,99],axis=0)
    c = np.clip(c,lo,hi)
    c = (c-c.mean(0))/np.maximum(c.std(0),1e-12)
    m = demean(np.column_stack([c,x]).T,sectors).T
    a,b = m[:,:c.shape[1]],m[:,c.shape[1]:]
    return b-a@np.linalg.lstsq(a,b,rcond=None)[0]


def fit(frame, cal, pool):
    history = trailing_ic(frame,cal)
    history.rename_axis("available").to_csv(OUT/f"{pool}_ic_history.csv")
    params, blocks, splits = [],[],[]
    days = pd.DatetimeIndex(cal)
    for year in YEARS:
        _,outs = split_dates(cal,year)
        sample = frame[frame.date.isin(outs)]
        if sample.date.nunique()!=len(outs):
            raise ValueError("Incomplete signal calendar")
        for date,test in sample.groupby("date"):
            hist = prior_window(history,date)
            row = test[["date","stock","sector",*CONTROLS,*["y"+str(h) for h in HORIZONS]]].copy()
            x = test[columns("dynamic")].to_numpy()
            row[FACTORS] = x
            for j,kind in enumerate(KINDS):
                cols = columns(kind)
                values = hist.iloc[:,j*len(FACTORS):(j+1)*len(FACTORS)].to_numpy()
                equal,ic,opt = directions(values)
                current = test[cols].to_numpy()
                methods = {kind:ic}
                if kind=="dynamic":
                    methods.update(equal=equal,max_icir=opt)
                    w_dynamic = ic
                for key,w in methods.items():
                    row[key] = current@w
                    params.append(dict(pool=pool,date=date,method=key,first=hist.index[0],
                                       last=hist.index[-1],**dict(zip(FACTORS,w))))
            adjusted = orthogonalize(x,row[CONTROLS].to_numpy(),row.sector.to_numpy())
            row["orthogonal"] = adjusted@w_dynamic
            row[["pure_"+k for k in FACTORS]] = adjusted
            if not np.isfinite(row[SCORES]).all().all():
                raise ValueError("Non-finite signal")
            blocks.append(row)
        splits.append(dict(pool=pool,year=year,test_first=outs.min(),test_last=outs.max(),
                           days=len(outs),test=len(sample),missing=sample.y5.isna().sum(),
                           label_last=days[days.get_loc(outs.max())+6]))
        print(pool,year,len(sample),flush=True)
    return pd.concat(blocks,ignore_index=True),params,splits


def daily_beta(x,y,c,sectors):
    """Separate OLS slopes by FWL. Controls include sector dummies and an intercept."""
    s = x.std(axis=0)
    x = (x-x.mean(0))/np.where(s>1e-10,s,np.inf)
    lo,hi = np.percentile(c,[1,99],axis=0)
    c = np.clip(c,lo,hi)
    c = (c-c.mean(0))/np.maximum(c.std(0),1e-12)
    m = demean(np.column_stack([c,x,y]).T,sectors).T
    a,b = m[:,:c.shape[1]],m[:,c.shape[1]:]
    resid = b-a@np.linalg.lstsq(a,b,rcond=None)[0]
    f,r = resid[:,:-1],resid[:,-1]
    denom = (f*f).sum(axis=0)
    return np.divide(f.T@r,denom,out=np.full(x.shape[1],np.nan),where=denom>1e-8)


def nw(series,lag):
    a = np.asarray(series,dtype=float)
    if not np.isfinite(a).all() or len(a)<=lag+1:
        raise ValueError("Invalid series for HAC")
    result = sm.OLS(a,np.ones((len(a),1))).fit(
        cov_type="HAC",cov_kwds={"maxlags":lag,"kernel":"bartlett","use_correction":True},
        use_t=False)
    return result.bse[0],result.tvalues[0],result.pvalues[0]


def daily_stats(pred, cal):
    ics, betas, bins, decay = [], [], [], []
    pure, turns, previous = [], [], []
    # All decay windows evaluated on identical stock-days with 20-day endpoint in year.
    last = set(cal[cal.dt.year==cal.shift(-21).dt.year])
    for date,g in pred.groupby("date"):
        # Constituents are chosen before dropping any missing future endpoint.
        order = np.argsort(-g[SCORES].to_numpy(),axis=0,kind="stable")
        ids = g.stock.to_numpy()[order[:int(np.ceil(len(g)/5))]]
        groups = [set(v) for v in ids.T]
        if len(previous)==5:
            old = previous.pop(0)
            turns.append([date,*[1-len(a&b)/max(len(a),len(b)) for a,b in zip(old,groups)]])
        previous.append(groups)
        frame = g[g.y5.notna()]
        raw = frame[["pure_"+k for k in FACTORS]+["y5"]].to_numpy()
        pure.append([date,*np.corrcoef(rankdata(raw,axis=0).T)[:-1,-1]])
        x,y = frame[SCORES].to_numpy(),frame.y5.to_numpy()
        ranks = rankdata(np.column_stack([x,y]),axis=0)
        ic = np.corrcoef(ranks.T)[:-1,-1]
        ics.append([date,*ic])
        b = daily_beta(x,y,frame[CONTROLS].to_numpy(),frame.sector.to_numpy())
        betas.append([date,*b])
        bucket = np.ceil(5*ranks[:,:-1]/len(frame)).astype(int)
        for j,key in enumerate(SCORES):
            means = [y[bucket[:,j]==k].mean() if np.any(bucket[:,j]==k) else np.nan
                     for k in range(1,6)]
            bins.append([date,key,*means,means[-1]-means[0]])
        if date in last:
            labels = ["y"+str(h) for h in HORIZONS]
            common = g.dropna(subset=labels)
            ranked = rankdata(common[SCORES+labels].to_numpy(),axis=0)
            corr = np.corrcoef(ranked.T)[:len(SCORES),len(SCORES):]
            for j,h in enumerate(HORIZONS):
                decay.append([date,h,len(common),*corr[:,j]])
    return dict(daily_pure=pd.DataFrame(pure,columns=["date",*FACTORS]),
                daily_turnover=pd.DataFrame(turns,columns=["date",*SCORES]),
                daily_ic=pd.DataFrame(ics,columns=["date",*SCORES]),
                daily_slopes=pd.DataFrame(betas,columns=["date",*SCORES]),
                daily_groups=pd.DataFrame(bins,columns=["date","signal","q1","q2","q3","q4","q5","spread"]),
                daily_decay=pd.DataFrame(decay,columns=["date","horizon","stocks",*SCORES]))


def summaries(tables):
    stats, regress, diffs = [],[],[]
    for pool,ics in tables["daily_ic"].groupby("pool"):
        bs = tables["daily_slopes"].query("pool==@pool")
        for name in SCORES:
            x = ics[name]
            err,t,p = nw(x,4)
            turns = tables["daily_turnover"].query("pool==@pool")[name].mean()
            pure = tables["daily_pure"].query("pool==@pool")[name].mean() if name in FACTORS else np.nan
            # HAC long-run variance is n * Var(mean). Do not assume independent overlapping labels.
            icir = x.mean()/x.std()
            stats.append(dict(pool=pool,signal=name,days=len(x),ic=x.mean(),ic_std=x.std(),pure_ic=pure,top20_turn5=turns,
                              icir=icir,annual_naive=icir*np.sqrt(252),annual_hac=t*np.sqrt(252/len(x)),
                              nw4_t=t,nw4_p=p,win=(x>0).mean(),
                              **{str(y):x[ics.date.dt.year==y].mean() for y in YEARS}))
            b = bs[name]
            se,t,p = nw(b,4)
            _,t10,p10 = nw(b,10)
            regress.append(dict(pool=pool,signal=name,days=len(b),beta=b.mean(),se=se,
                                nw4_t=t,nw4_p=p,nw10_t=t10,nw10_p=p10))
        for alt,ref in [("dynamic",k) for k in KINDS[1:]]+[("dynamic","equal"),("max_icir","dynamic"),("dynamic","orthogonal")]:
            diff = ics[alt]-ics[ref]
            se,t,p = nw(diff,4)
            diffs.append(dict(pool=pool,signal=alt,reference=ref,delta=diff.mean(),nw4_t=t,
                              p=p,low=diff.mean()-1.96*se,high=diff.mean()+1.96*se))
    for name,rows in [("summary",stats),("fmb",regress),("comparisons",diffs)]:
        result = pd.DataFrame(rows)
        key = "p" if name=="comparisons" else "nw4_p"
        result["holm_p"] = multipletests(result[key],method="holm")[1]
        result.to_csv(OUT/f"{name}.csv",index=False)
    tables["daily_groups"].groupby(["pool","signal"])[["q1","q2","q3","q4","q5","spread"]].mean().to_csv(OUT/"quintiles.csv")
    decay = tables["daily_decay"].groupby(["pool","horizon"])
    avg = decay[SCORES].mean()
    avg.insert(0,"days",decay.size())
    avg.to_csv(OUT/"decay.csv")


def run():
    with np.load(ROOT_OUT/"panel.npz") as panel:
        cal = pd.Series(panel["dates"])
    all_stats,weights,splits = {},[],[]
    for pool in POOLS:
        pred,coefs,dates = fit(pd.read_parquet(OUT/f"{pool}_features.parquet"),cal,pool)
        pred.to_parquet(OUT/f"{pool}_scores.parquet",index=False)
        weights.extend(coefs)
        splits.extend(dates)
        for key,table in daily_stats(pred,cal).items():
            all_stats.setdefault(key,[]).append(table.assign(pool=pool))
    pd.DataFrame(weights).to_csv(OUT/"weights.csv",index=False)
    pd.DataFrame(splits).to_csv(OUT/"splits.csv",index=False)
    tables = {k:pd.concat(v,ignore_index=True) for k,v in all_stats.items()}
    for k,table in tables.items():
        table.to_csv(OUT/(k+".csv"),index=False)
    summaries(tables)


if __name__=="__main__":
    run()
