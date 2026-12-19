"""Optional, public BaoStock year-end classifications. Never used by run.py online."""
import socket

import baostock as bs
import pandas as pd

from leadlag.data import ROOT

if __name__ == "__main__":
    socket.setdefaulttimeout(12)
    out = ROOT / "data" / "industry"
    out.mkdir(exist_ok=True)
    login = bs.login()
    if login.error_code != "0":
        raise SystemExit(login.error_msg)
    try:
        for year in range(2017, 2025):
            date = f"{year}-12-31"
            path = out / f"industry_{date}.csv"
            if path.exists():
                continue
            result = bs.query_stock_industry(date=date)
            if result.error_code != "0":
                raise RuntimeError(result.error_msg)
            rows = []
            while result.next():
                rows.append(result.get_row_data())
            if result.error_code != "0":
                raise RuntimeError(result.error_msg)
            df = pd.DataFrame(rows, columns=result.fields)
            if df.empty or not pd.to_datetime(df.updateDate).le(date).all() or df.code.duplicated().any():
                raise ValueError(f"Invalid classification as of {date}")
            df.to_csv(path, index=False, encoding="utf-8")
            print(date, len(df), df.updateDate.max(), flush=True)
    finally:
        bs.logout()
