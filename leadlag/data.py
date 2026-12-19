"""Load the local, weekly point-in-time proxy for both A-share universes."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "hs300_zz500_2018_2025"
OUT = ROOT / "artifacts"
POOLS = ("hs300", "zz500")
FIELDS = ["open", "close", "volume", "turn", "tradestatus", "is_st", "float_cap_proxy"]


def classifications(folder, dates, stocks):
    # Zero is an explicit unclassified bucket. Never backfill a later snapshot.
    groups = np.zeros((len(dates), len(stocks)), dtype=np.int16)
    for year in range(2018, 2026):
        cutoff = f"{year-1}-12-31"
        path = folder / f"industry_{cutoff}.csv"
        table = pd.read_csv(path, index_col="code")
        if table.index.has_duplicates or not pd.to_datetime(table.updateDate).le(cutoff).all():
            raise ValueError(f"Invalid industry dates or duplicates in {path}")
        ids = table.industry.reindex(stocks).str.extract(r"^([A-Z]\d\d)", expand=False)
        groups[dates.year == year] = pd.factorize(ids)[0] + 1
    return groups


def membership(intervals, dates, stocks, pool):
    rows = intervals[intervals["index"] == pool]
    if rows.empty or (rows.start <= rows.snapshot_query_date).any() or (rows.start > rows.end).any():
        raise ValueError(f"Invalid effective dates for {pool}")
    start = dates.searchsorted(rows.start)
    stop = dates.searchsorted(rows.end, side="right")
    col = stocks.get_indexer(rows.code)
    if np.any(col < 0):
        raise ValueError("Membership includes unknown stocks")
    delta = np.zeros((len(dates) + 1, len(stocks)), dtype=np.int16)
    np.add.at(delta, (start, col), 1)
    np.add.at(delta, (stop, col), -1)
    weights = delta[:-1].cumsum(axis=0, dtype=np.int16)
    if weights.max() > 1:
        raise ValueError(f"Overlapping intervals in {pool}")
    return weights.astype(bool)


def prepare(source=DATA, out=OUT):
    out.mkdir(exist_ok=True, parents=True)
    dates = pd.DatetimeIndex(pd.read_csv(source / "qlib/calendars/day.txt", header=None)[0])
    if not dates.is_unique or not dates.is_monotonic_increasing:
        raise ValueError("Invalid trading calendar")
    history = pd.read_csv(source / "membership_intervals.csv",
                          parse_dates=["start", "end", "snapshot_query_date"])
    stocks = pd.Index(sorted(history.code.unique()))
    masks = {p: membership(history, dates, stocks, p) for p in POOLS}
    panel = {k: np.full((len(dates), len(stocks)), np.nan) for k in FIELDS}
    for name in ["raw_open", "preclose"]:
        panel[name] = np.full((len(dates), len(stocks)), np.nan)
    panel["industry"] = classifications(ROOT / "data/industry", dates, stocks)
    count = 0
    for i, code in enumerate(stocks):
        ticker = code.replace(".", "")
        frame = pd.read_csv(source / "csv" / (ticker + ".csv"),
                            usecols=["date", "symbol", *FIELDS], parse_dates=["date"])
        pos = dates.get_indexer(frame.date)
        if (pos < 0).any() or not frame.date.is_unique or not frame.symbol.eq(ticker.upper()).all():
            raise ValueError(f"Check dates or ticker of {code}")
        for k in FIELDS:
            panel[k][pos, i] = frame[k].to_numpy(dtype=float)
        raw = pd.read_csv(source / "raw" / f"{code}_raw.csv",
                          usecols=["code", "date", "open", "preclose"], parse_dates=["date"])
        if not raw.code.eq(code).all() or raw.date.duplicated().any():
            raise ValueError(f"Invalid raw quotes: {code}")
        raw = raw.set_index("date").reindex(dates)
        panel["raw_open"][:, i] = raw.open.to_numpy()
        panel["preclose"][:, i] = raw.preclose.to_numpy()
        count += len(frame)
    status = json.loads((source / "status.json").read_text(encoding="utf-8-sig"))
    if count != status["rows"] or len(stocks) != status["stocks"]:
        raise ValueError("Counts do not agree with status.json")
    audit = dict(stocks=len(stocks), rows=count, calendar_start=str(dates[0].date()),
                 calendar_end=str(dates[-1].date()), calendar_days=len(dates))
    for p, mask in masks.items():
        benchmark = {"hs300": "sh.000300", "zz500": "sh.000905"}[p]
        index = pd.read_csv(source / "metadata" / f"{benchmark}.csv", parse_dates=["date"])
        panel[p + "_index"] = index.set_index("date").close.reindex(dates).to_numpy()
        sizes = mask.sum(axis=1)
        live = sizes > 0
        audit[p] = dict(start=str(dates[live][0].date()), end=str(dates[live][-1].date()),
                        days=int(live.sum()), unique=int(mask.any(axis=0).sum()),
                        min_size=int(sizes[live].min()), max_size=int(sizes.max()),
                        missing_close=int((mask & ~np.isfinite(panel["close"])).sum()),
                        industry_coverage=float((panel["industry"][mask] != 0).mean()),
                        inactive=int((mask & (panel["tradestatus"] == 0)).sum()))
    np.savez(out / "panel.npz", dates=dates.values, stocks=stocks.to_numpy(dtype=str),
             **masks, **panel)
    report = json.dumps(audit, indent=2)
    (out / "coverage.json").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=DATA)
    prepare(parser.parse_args().source)
