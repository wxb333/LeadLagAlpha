"""Build a shareable archive and verify an isolated offline report rebuild."""
from hashlib import sha256
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED

import pandas as pd

ROOT = Path(__file__).resolve().parent
FILES = [
    "leadlag/peer.py", "leadlag/spillover.py", "leadlag/aligned.py", "PEER.md",
    "leadlag/correction.py","artifacts/network/peer/correction_daily.csv",
    "artifacts/network/peer/correction_summary.csv",
    *[f"artifacts/network/peer/{prefix}{sheet}.csv"
      for prefix in ("","strength_","aligned_") for sheet in ("dev","screen","daily","summary")],
    "NETWORK.md", "SIGNATURE.md", "artifacts/network/audit.json",
    "leadlag/signature.py","leadlag/signature_check.py","leadlag/signature_opt.py",
    "leadlag/signature_placebo.py","OPTIMIZATION.md",
    *[f"artifacts/network/signature/optimization/{x}.csv" for x in
      ("hs300_daily","zz500_daily","signal_screen","execution_screen","stats","book","nav",
       "placebo","years","starts")],
    *[f"artifacts/network/signature/{x}.csv" for x in
      ("summary","comparisons","hs300_daily","zz500_daily","hs300_edges","zz500_edges",
       "net_summary","net_daily","book")],
    *[f"leadlag/network{x}.py" for x in ("","_eval","_book","_overlap","_variants","_single")],
    *[f"artifacts/network/{x}.csv" for x in
      ("single_train_daily","single_screen","single_daily","single_summary","single_comparisons",
       "variants","variants_daily","variant_slopes",
       "summary","fmb","comparisons","decay","quintiles","splits","weights","performance",
       "sleeves","nav","daily_ic","daily_slopes","daily_groups","daily_decay","hs300_graphs",
       "zz500_graphs","hs300_edges","zz500_edges","overlap","overlap_daily","daily_turnover","daily_pure","hs300_ic_history","zz500_ic_history")],
    ".gitignore", "README.md", "requirements.txt", "fetch_industry.py",
    "run.py", "release.py", "test_leadlag.py", "report.html",
    *[f"leadlag/{m}.py" for m in ("__init__", "data", "signals", "evaluate", "uncertainty",
                                  "backtest", "replay", "report")],
    "artifacts/coverage.json",
]


def verify_text(folder):
    """Catch stale headline numbers after model or input changes."""
    from leadlag import TITLE
    from leadlag.network import FACTORS,POOLS,RECEPTION
    import numpy as np
    for name in ("README.md","NETWORK.md","report.html"):
        if TITLE not in (folder/name).read_text(encoding="utf-8"):
            raise ValueError("Check title: "+name)
    for doc in folder.glob("*.md"):
        for link in re.findall(r"\]\(([^)]+)\)", doc.read_text(encoding="utf-8")):
            path, _, anchor = link.partition("#")
            if not path or path.startswith(("https://", "http://")):
                continue
            if path not in FILES:
                raise ValueError(f"Unpackaged link in {doc.name}: {link}")
            if anchor and path.endswith(".html"):
                if f'id="{anchor}"' not in (folder/path).read_text(encoding="utf-8"):
                    raise ValueError(f"Missing target in {doc.name}: {link}")
    network = folder/"artifacts/network"
    from leadlag import peer,spillover,aligned,correction
    extra = pd.read_csv(network/"peer/correction_daily.csv",parse_dates=["date"])
    pd.testing.assert_frame_equal(correction.summarize(extra),
           pd.read_csv(network/"peer/correction_summary.csv"),rtol=1e-7,atol=1e-10)
    reference = pd.read_csv(network/"peer/aligned_daily.csv",parse_dates=["date"])
    for k in ("original","aligned"):
        part = extra[extra.key==k]
        np.testing.assert_array_equal(part[["pool","date"]],reference[["pool","date"]])
        np.testing.assert_allclose(part.network,reference["ic" if k=="aligned" else "original"],
                                   atol=1e-10,rtol=0)
    for prefix,select,summarize in (("",peer.screen,peer.summarize),
                                     ("strength_",spillover.select,spillover.summarize),
                                     ("aligned_",aligned.select,aligned.summarize)):
        def read(sheet,**kwargs):
            return pd.read_csv(network/"peer"/f"{prefix}{sheet}.csv",**kwargs)
        candidates = select(read("dev",parse_dates=["date"]))
        pd.testing.assert_frame_equal(candidates,read("screen"),rtol=0,atol=1e-10)
        daily = read("daily",parse_dates=["date"])
        target = pd.read_csv(network/"daily_ic.csv",parse_dates=["date"])
        for pool in POOLS:
            chosen = candidates[candidates.selected]
            if "pool" in chosen:
                chosen = chosen[chosen.pool==pool]
            recorded = daily[daily.pool==pool]
            if set(recorded.key)!=set(chosen.key):
                raise ValueError("Evaluation differs from development screen")
            for _,part in recorded.groupby("key"):
                np.testing.assert_array_equal(part.date,target[target.pool==pool].date)
        pd.testing.assert_frame_equal(summarize(daily),read("summary"),rtol=1e-7,atol=1e-10)
    from leadlag.signature import FACTORS as sig_names, LABELS
    sig = network/"signature"
    from leadlag.signature_opt import select_signal,select_cap,TRAIN
    opt = sig/"optimization"
    dev = pd.concat([pd.read_csv(opt/f"{p}_daily.csv",parse_dates=["date"]) for p in POOLS])
    screen = select_signal(dev[dev.date.dt.year.isin(TRAIN)])
    # CSV stores column labels but not the column axis name from unstack().
    pd.testing.assert_frame_equal(screen.rename_axis(columns=None),
                                  pd.read_csv(opt/"signal_screen.csv"),atol=1e-10,rtol=0)
    caps = pd.read_csv(opt/"execution_screen.csv")
    if select_cap(caps)!=caps[caps.selected].limit.unique().item():
        raise ValueError("Bad turnover selection")
    check = pd.read_csv(opt/"placebo.csv")
    for p in POOLS:
        for k in ("base","smooth5"):
            group = check[(check.pool==p)&(check.signal==k)]
            np.testing.assert_array_equal(group.rep,np.arange(100))
    book = pd.read_csv(opt/"book.csv")
    nav = pd.read_csv(opt/"nav.csv")
    for row in book.itertuples():
        part = nav[(nav.pool==row.pool)&(nav.signal==row.signal)&(nav.limit==row.limit)&(nav.scenario==row.scenario)]
        if not part.date.is_monotonic_increasing or part.date.duplicated().any():
            raise ValueError("Bad NAV calendar")
        np.testing.assert_allclose([part.nav.iloc[-1]**(252/(len(part)-1))-1,
            (part.buy_frac+part.sell_frac).mean()/2],[row.cagr,row.turnover],rtol=0,atol=1e-10)
    estimates = pd.read_csv(sig/"summary.csv").set_index(["pool","label","signal"])
    contrast = pd.read_csv(sig/"net_daily.csv",parse_dates=["date"])
    net = pd.read_csv(sig/"net_summary.csv").set_index(["pool","label"])
    for p in POOLS:
        log = pd.read_csv(sig/f"{p}_daily.csv",parse_dates=["date"])
        if log.duplicated(["label","date"]).any():
            raise ValueError("Duplicate Signature dates")
        for label in LABELS:
            day = log[(log.label==label)&(log.date.dt.year>=2023)]
            if len(day)!=709:
                raise ValueError("Missing Signature dates")
            chk = contrast[(contrast.pool==p)&(contrast.label==label)&(contrast.date.dt.year>=2023)]
            np.testing.assert_array_equal(chk.date,day.date)
            np.testing.assert_allclose(chk.forward,day.sig10,rtol=0,atol=1e-10)
            np.testing.assert_allclose(chk.ic.mean(),net.loc[(p,label),"ic"],rtol=0,atol=1e-10)
            for name in sig_names:
                np.testing.assert_allclose(day[name].mean(),estimates.loc[(p,label,name),"ic"],rtol=0,atol=1e-10)
    ic = pd.read_csv(network/"daily_ic.csv")
    info = pd.read_csv(network/"summary.csv").set_index(["pool","signal"])
    variant_daily = pd.read_csv(network/"variants_daily.csv",parse_dates=["date"])
    variants = pd.read_csv(network/"variants.csv")
    for r in variants.itertuples():
        days = variant_daily[(variant_daily.pool==r.pool)&(variant_daily.date.dt.year>=2023)]
        if len(days)!=709 or days.date.duplicated().any():
            raise ValueError("Incomplete variant study")
        delta = days[r.signal]-days[r.reference]
        np.testing.assert_allclose(delta.mean(),r.delta,atol=1e-10,rtol=0)
    weights = pd.read_csv(network/"weights.csv")
    overlap = pd.read_csv(network/"overlap_daily.csv")
    np.testing.assert_array_equal(ic[["pool","date"]],overlap[["pool","date"]])
    np.testing.assert_allclose(ic.dynamic,overlap.full,atol=1e-10,rtol=0)
    if weights.loc[weights.method=="undirected","net_influence"].ne(0).any():
        raise ValueError("Symmetric graphs cannot have nonzero net influence")
    if not weights["last"].lt(weights.date).all():
        raise ValueError("Weight timing")
    overview = (folder/"README.md").read_text(encoding="utf-8")
    from leadlag.network_single import choose
    training = pd.read_csv(network/"single_train_daily.csv",parse_dates=["date"])
    screen = choose(training)
    pd.testing.assert_frame_equal(screen,pd.read_csv(network/"single_screen.csv"),
                                  rtol=0,atol=1e-10)
    observed = pd.read_csv(network/"single_daily.csv")
    summary = pd.read_csv(network/"single_summary.csv").set_index(["pool","signal"])
    for row in screen[screen.selected].itertuples():
        g = observed[(observed.pool==row.pool)&(observed.signal==row.signal)]
        base = ic[ic.pool==row.pool]
        np.testing.assert_array_equal(g.date,base.date)
        np.testing.assert_allclose(g.gap5,base.gap5,atol=1e-10,rtol=0)
        np.testing.assert_allclose(g.ic.mean(),summary.loc[(row.pool,row.signal),"ic"],atol=1e-10,rtol=0)
        if row.pool=="zz500" and row.family=="gap":
            for value in (g.ic.mean(),g.no_leader.mean()):
                if f"{value:.4f}" not in overview:
                    raise ValueError("Check single factor result")
    for p in POOLS:
        panel = ic[ic.pool==p]
        if len(panel)!=709:
            raise ValueError("Incomplete signal days")
        if not np.isfinite(panel[RECEPTION]).all().all():
            raise ValueError("Missing reception factors")
        for k in [*FACTORS,"dynamic","equal","max_icir","orthogonal"]:
            x = panel[k].to_numpy()
            e = x-x.mean()
            lrv = (e@e+2*sum((1-i/5)*(e[i:]@e[:-i]) for i in range(1,5)))/(len(e)-1)
            adjusted = x.mean()*np.sqrt(252/lrv)
            row = info.loc[(p,k)]
            np.testing.assert_allclose([row.ic,row.annual_hac],[x.mean(),adjusted],rtol=0,atol=1e-10)


def main():
    destination = ROOT / "LeadLagAlpha.zip"
    with TemporaryDirectory(dir=ROOT / "artifacts") as tmp:
        archive = Path(tmp) / destination.name
        folder = Path(tmp) / destination.stem
        with ZipFile(archive, "w", ZIP_DEFLATED) as z:
            for name in FILES:
                z.write(ROOT / name, f"{folder.name}/{name}")
            z.writestr(f"{folder.name}/SHA256SUMS.txt", "".join(
                f"{sha256((ROOT / name).read_bytes()).hexdigest()}  {name}\n" for name in FILES))
        with ZipFile(archive) as z:
            if z.testzip() is not None:
                raise ValueError("Archive CRC failure")
            z.extractall(tmp)
        verify_text(folder)
        subprocess.run([sys.executable, "-B", "run.py", "--start", "report"], cwd=folder, check=True)
        for name in FILES:
            if (folder / name).read_bytes() != (ROOT / name).read_bytes():
                raise ValueError(f"Rebuild mismatch: {name}")
        archive.replace(destination)
    print(destination.name, len(FILES), "files + checksums, offline rebuild OK")


if __name__ == "__main__":
    main()
