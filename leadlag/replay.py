"""Rebuild the regular-cost portfolio independently from fills and price arrays."""
import numpy as np
import pandas as pd



def match(left, right):
    np.testing.assert_allclose(left, right, rtol=0, atol=1e-10, equal_nan=False)


def rebuild(leg, dates, codes, opening, closing):
    """Reconstruct end-of-day holdings using signed share changes, not simulator state."""
    if leg.duplicated(["date", "stock"]).any() or (leg[["buy", "sell"]] < 0).any().any():
        raise ValueError("Duplicate or negative orders")
    i, j = dates.get_indexer(leg.date), codes.get_indexer(leg.stock)
    if (i < 0).any() or (j < 0).any():
        raise ValueError("Ledger contains an unknown stock or date")
    amounts = (leg.buy - leg.sell).to_numpy()
    px = opening[i, j]
    if np.any((amounts != 0) & ~(px > 0)):
        raise ValueError("Fill without opening price")
    flow = np.zeros_like(closing, dtype=float)
    flow[i, j] = np.divide(amounts, px, out=np.zeros(len(px)), where=amounts != 0)
    units = flow.cumsum(axis=0)
    match((units[i, j] - flow[i, j]) * px, leg.before)
    if units.min() < -1e-10:
        raise ValueError("Sale exceeded existing position")
    fee = .0008 * (leg.buy + leg.sell) + np.where(leg.date < "2023-08-28", .001, .0005) * leg.sell
    match(fee, leg.cost)
    cash = 1 - np.bincount(i, amounts + fee.to_numpy(), minlength=len(dates)).cumsum()
    if np.min(cash) < -1e-10:
        raise ValueError("Cash overdraft")
    return cash + np.einsum("ij,ij->i", units, closing)
