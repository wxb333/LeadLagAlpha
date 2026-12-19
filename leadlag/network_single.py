"""Single-factor lead-lag gaps. Select formulas using 2020-22 only."""
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from statsmodels.stats.multitest import multipletests

from .data import DATA
from .network import (OUT, ROOT_OUT, POOLS, YEARS, inputs, demean, direction,
                      sparse, neutral)
from .network_eval import CONTROLS, daily_beta, nw
from .evaluate import split_dates


def load_intraday(panel):
    dates = pd.DatetimeIndex(panel["dates"])
    stocks = panel["stocks"]
    fields = ("high","low","vwap")
    arrays = {k:np.full((len(dates),len(stocks)),np.nan) for k in fields}
    for j,stock in enumerate(stocks):
        path = DATA/"csv"/(stock.replace(".","")+".csv")
        q = pd.read_csv(path,usecols=["date",*fields],parse_dates=["date"])
        rows = dates.get_indexer(q.date)
        if (rows<0).any() or q.date.duplicated().any():
            raise ValueError(stock)
        for k in fields:
            arrays[k][rows,j] = q[k]
    return arrays


WINDOWS = (5,20)
METRICS = {
    "ret":"收盘收益", "night":"隔夜收益", "day":"日内收益",
    "vwap":"收盘相对均价偏离", "range":"日内振幅", "peak":"盘中最大涨幅",
    "wick":"上影线幅度", "turn":"换手率", "abs":"绝对收益",
    "vol":"收益波动率", "jump":"窗口最大单日涨幅", "nightvol":"隔夜波动率",
}
FAMILIES = ("gap","gradient")
FEATURES = [f"{k}_{n}" for n in WINDOWS for k in METRICS]
SIGNALS = [f"{fam}_{k}" for fam in FAMILIES for k in FEATURES]


def measurements(b):
    """Twenty consecutive sessions ending on t. Rows of the output are metrics."""
    prev,o,c,h,l,v,turn = b
    r,night = c/prev-1,o/prev-1
    series = [r,night,c/o-1,c/v-1,(h-l)/prev,h/prev-1,
              (h-np.maximum(c,o))/prev,turn,np.abs(r)]
    out = []
    for n in WINDOWS:
        out.extend(x[-n:].mean(0) for x in series)
        out.extend([r[-n:].std(0),r[-n:].max(0),night[-n:].std(0)])
    return np.stack(out)


def network_scores(z,a):
    """Rows lead columns. Gradient uses neighboring stocks only."""
    total = a.sum(0)
    incoming = z@(a/np.where(total>0,total,1.))
    outgoing = z@a.T
    mass = a.sum(1)
    outgoing /= np.where(mass>0,mass,1.)
    gap = (incoming-z)*(total>0)
    gradient = (incoming-outgoing)*((total>0)&(mass>0))
    return np.vstack([gap,gradient]).T


def correlations(x,y):
    ranks = rankdata(np.column_stack([x,y]),axis=0)
    ranks -= ranks.mean(0)
    norm = np.linalg.norm(ranks,axis=0)
    if (norm==0).any():
        raise ValueError("Constant score")
    return (ranks[:,:-1].T@ranks[:,-1])/(norm[:-1]*norm[-1])


def choose(train):
    """Freeze one formula per pool and family. All three annual signs must agree."""
    if not train.date.dt.year.between(2020,2022).all():
        raise ValueError("Only development dates allowed")
    rows = []
    for pool,g in train.groupby("pool"):
        annual = g[SIGNALS].groupby(g.date.dt.year).mean()
        if list(annual.index)!=[2020,2021,2022]:
            raise ValueError("Incomplete development years")
        for family in FAMILIES:
            eligible = []
            for name in SIGNALS:
                if name.split("_")[0]!=family:
                    continue
                mean = g[name].mean()
                sign = 1 if mean>=0 else -1
                row = dict(pool=pool,family=family,signal=name,sign=sign,train_ic=abs(mean),
                           selected=False,**{str(y):v for y,v in annual[name].items()})
                rows.append(row)
                if (sign*annual[name]>0).all():
                    eligible.append(row)
            if not eligible:
                raise ValueError("No consistent candidate")
            max(eligible,key=lambda x:x["train_ic"])["selected"] = True
    return pd.DataFrame(rows)


def cross_sections(panel,extra,pool,years):
    calendar = pd.Series(panel["dates"])
    clock = pd.DatetimeIndex(calendar)
    quotes = [panel["open"],panel["close"],extra["high"],extra["low"],
              extra["vwap"],panel["turn"]]
    sector = panel["industry"]
    eligible,base,opening = inputs(panel,pool)
    for year in years:
        for date in split_dates(calendar,year)[1]:
            t = clock.get_loc(date)
            ids = np.flatnonzero(eligible[t])
            group,cap = sector[t,ids],base["logcap"][t,ids]
            past = demean(base["ret1"][t-60:t,ids],group)
            a = sparse(direction(past))
            b = [quotes[1][t-20:t,ids],*[q[t-19:t+1,ids] for q in quotes]]
            z = demean(measurements(b),group)
            if not np.isfinite(z).all():
                raise ValueError(f"Bad input on {date}")
            x = neutral(network_scores(z,a),group,cap)
            y = opening[t+6,ids]/opening[t+1,ids]-1
            c = np.stack([base[k][t,ids] for k in CONTROLS],axis=1)
            yield date,t,x,y,z,a,group,cap,c
        print(pool,year,flush=True)


def train_only(panel,extra):
    rows = []
    for pool in POOLS:
        for d,_,x,y,*_ in cross_sections(panel,extra,pool,range(2020,2023)):
            ok = np.isfinite(y)
            rows.append(dict(pool=pool,date=d,**dict(zip(SIGNALS,correlations(x[ok],y[ok])))))
    frame = pd.DataFrame(rows)
    screen = choose(frame)
    frame.to_csv(OUT/"single_train_daily.csv",index=False)
    screen.to_csv(OUT/"single_screen.csv",index=False)
    print(screen[screen.selected].round(6).to_string(index=False),flush=True)
    return screen


def score_selected(screen,pool):
    selected = screen[(screen.pool==pool)&screen.selected].set_index("family").loc[list(FAMILIES)]
    signs = selected.sign.to_numpy()
    indices = [SIGNALS.index(name) for name in selected.signal]
    return indices,signs


def evaluate_selected(panel,extra,screen):
    rows = []
    for pool in POOLS:
        idx,signs = score_selected(screen,pool)
        cols = [j%len(FEATURES) for j in idx]
        for d,t,x,y,z,a,group,cap,c in cross_sections(panel,extra,pool,YEARS):
            # The first ablation keeps the target only, the second keeps followers only.
            u = z[cols]
            out_mass = a.sum(1)
            follower = u[1]@a.T/np.where(out_mass>0,out_mass,1.)
            ref = neutral(-np.column_stack([u[0],follower]),group,cap)*signs
            score = x[:,idx]*signs
            keep = np.isfinite(y)
            ranks = correlations(np.column_stack([score,ref,x[:,0]])[keep],y[keep])
            beta = daily_beta(score[keep],y[keep],c[keep],group[keep])
            placebo = []
            rng = np.random.default_rng(7100+t)
            for _ in range(5):
                perm = rng.permutation(len(group))
                fake = network_scores(u,a[np.ix_(perm,perm)])[:,[0,3]]
                clean = neutral(fake,group,cap)*signs
                placebo.append(correlations(clean[keep],y[keep]))
            for j,family in enumerate(FAMILIES):
                values = score[keep,j]
                bucket = np.ceil(5*rankdata(values)/len(values)).astype(int)
                rows.append(dict(pool=pool,date=d,family=family,signal=SIGNALS[idx[j]],
                    stocks=int(keep.sum()),ic=ranks[j],no_leader=ranks[j+2],gap5=ranks[-1],
                    shuffled=np.mean(placebo,axis=0)[j],beta=beta[j],
                    **{f"q{q}":y[keep][bucket==q].mean() for q in range(1,6)}))
    daily = pd.DataFrame(rows)
    old = pd.read_csv(OUT/"daily_ic.csv",parse_dates=["date"]).set_index(["pool","date"])
    for _,g in daily.groupby("family"):
        got = g.set_index(["pool","date"])
        pd.testing.assert_index_equal(got.index,old.index)
        np.testing.assert_allclose(got.gap5,old.gap5,rtol=0,atol=1e-10)
    daily.to_csv(OUT/"single_daily.csv",index=False)
    return daily


def summaries(daily,screen):
    rows,contrasts = [],[]
    for (pool,name),g in daily.groupby(["pool","signal"]):
        choice = screen[(screen.pool==pool)&(screen.signal==name)].iloc[0]
        se,t,p = nw(g.ic,4)
        _,bt,bp = nw(g.beta,4)
        rows.append(dict(pool=pool,family=choice.family,signal=name,sign=choice.sign,
                         train_ic=choice.train_ic,days=len(g),ic=g.ic.mean(),
                         nw4_t=t,p=p,nw10_t=nw(g.ic,10)[1],annual_hac=t*np.sqrt(252/len(g)),
                         reg_t=bt,reg_p=bp,spread=(g.q5-g.q1).mean(),
                         **{str(y):g.ic[g.date.dt.year==y].mean() for y in YEARS}))
        for ref in ("gap5","no_leader","shuffled"):
            diff = g.ic-g[ref]
            se,t,p = nw(diff,4)
            contrasts.append(dict(pool=pool,signal=name,reference=ref,baseline=g[ref].mean(),
                             delta=diff.mean(),low=diff.mean()-1.96*se,high=diff.mean()+1.96*se,
                             nw4_t=t,p=p))
    for filename,items in (("single_summary",rows),("single_comparisons",contrasts)):
        table = pd.DataFrame(items)
        table["holm_p"] = multipletests(table.p,method="holm")[1]
        if "reg_p" in table:
            table["reg_holm_p"] = multipletests(table.reg_p,method="holm")[1]
        table.to_csv(OUT/(filename+".csv"),index=False)
        print(table.round(6).to_string(index=False))


def run():
    with np.load(ROOT_OUT/"panel.npz") as panel:
        extra = load_intraday(panel)
        screen = train_only(panel,extra)
        daily = evaluate_selected(panel,extra,screen)
    summaries(daily,screen)


if __name__=="__main__":
    run()
