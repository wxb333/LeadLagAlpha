"""Open-auction notional portfolio simulation, in units of adjusted prices."""
import numpy as np
import pandas as pd


SCENARIOS = {"free": 0, "normal": 1, "double": 2}
# Gross buy and sell friction in addition to the sell-side stamp duty.
FRICTION = 0.0008


def permissions(codes, raw_open, previous, st, active):
    """Approximate daily opening limits for seasoned A shares in 2023-25."""
    wide = np.array([c.startswith(("sz.30", "sh.688", "sh.689")) for c in codes])
    pct = np.where(wide, 20, np.where(st == 1, 5, 10))
    # Round to integer fen using half-up rounding.
    ref = np.rint(previous * 100)
    px = np.rint(raw_open * 100)
    upper = np.floor((ref * (100 + pct) + 50) / 100)
    lower = np.floor((ref * (100 - pct) + 50) / 100)
    valid = active & (ref > 0) & (px > 0)
    return valid & (px < upper) & (st == 0), valid & (px > lower)


def orders(hold, cash, desired, buyable, sellable, buy_fee, sell_fee):
    """Sell first, then pro-rate all buys to cash. Values are marked at the open."""
    gap = desired - hold
    sell = np.where(sellable, np.maximum(-gap, 0), 0.)
    cash += sell.sum() * (1 - sell_fee)
    buy = np.where(buyable, np.maximum(gap, 0), 0.)
    need = buy.sum() * (1 + buy_fee)
    if need > 0 and need > cash:
        buy *= max(cash, 0) / need
    remaining = cash - buy.sum() * (1 + buy_fee)
    return buy, sell, 0. if abs(remaining) < 1e-14 else remaining


def schedule(pred, model, dates, stocks, top=30, offset=0):
    """Within each year, trade t+1 and close the last complete sleeve at t+6."""
    if pred.empty or not 0 <= offset < 5 or top < 1:
        raise ValueError("Invalid schedule parameters")
    targets = {}
    for _, part in pred.groupby(pred.date.dt.year):
        signals = np.sort(part.date.unique())
        if len(signals) <= offset or np.any(np.diff(dates.get_indexer(signals)) != 1):
            raise ValueError("Incomplete trading calendar for schedule")
        for t in signals[offset::5]:
            idx = dates.get_loc(t)
            block = part.loc[part.date == t].sort_values(
                [model, "stock"], ascending=[False, True])
            ids = stocks.get_indexer(block.stock.head(top))
            if (ids < 0).any() or len(np.unique(ids)) != top or not np.isfinite(block[model]).all():
                raise ValueError("Invalid portfolio candidates")
            if idx + 6 >= len(dates) or dates[idx + 6].year != dates[idx].year:
                raise ValueError("Maturity outside evaluation year")
            targets[idx + 1] = ids
            last = idx + 6
        targets[last] = np.array([], dtype=int)
    return targets


def simulate(market, targets, scale, keep_trades=False):
    dates, stocks, opening, closing, buyok, sellok, index = market
    units = np.zeros(len(stocks))
    pending = np.zeros(len(stocks), bool)
    first = dates.searchsorted(pd.Timestamp(year=dates[min(targets)-1].year, month=1, day=1))
    cash = 1.
    old = 1.
    trades, daily = [], []
    for t in range(first, len(dates)):
        value = units * opening[t]
        cost = bought = sold = 0.
        blocked = 0
        if t in targets or pending.any():
            desired = value.copy()
            if t in targets:
                ids = targets[t]
                desired[:] = 0
                if len(ids):
                    desired[ids] = (cash + value.sum()) / len(ids)
            else:
                desired[pending] = 0.
            # Only retry complete exits. A blocked entry remains in cash.
            pending = (desired == 0) & (units > 0) & ~sellok[t]
            tax = 0.001 if dates[t] < pd.Timestamp("2023-08-28") else 0.0005
            bf, sf = FRICTION * scale, (FRICTION + tax) * scale
            buy, sell, cash = orders(value, cash, desired, buyok[t], sellok[t], bf, sf)
            blocked_buy = (desired > value) & ~buyok[t]
            blocked_sell = (desired < value) & ~sellok[t]
            blocked = int((blocked_buy | blocked_sell).sum())
            bought, sold = buy.sum(), sell.sum()
            cost = bought * bf + sold * sf
            traded = (sell + buy) > 0
            units[traded] = (value[traded] - sell[traded] + buy[traded]) / opening[t, traded]
            if keep_trades:
                for j in np.flatnonzero(traded | blocked_buy | blocked_sell):
                    trades.append((dates[t], stocks[j], desired[j], value[j], buy[j], sell[j],
                                   buy[j]*bf + sell[j]*sf, blocked_buy[j], blocked_sell[j]))
        wealth = cash + units @ closing[t]
        if (not np.isfinite(wealth) or wealth <= 0 or cash < -1e-9 or (units < -1e-9).any()):
            raise ArithmeticError(f"Invalid portfolio on {dates[t]}")
        daily.append((dates[t], wealth, index[t]/index[first], wealth/old-1, cash,
                      bought/old, sold/old, cost, blocked, np.count_nonzero(units)))
        old = wealth
    return (pd.DataFrame(daily, columns=["date", "nav", "benchmark", "ret", "cash",
                                         "buy_frac", "sell_frac", "cost", "blocked", "positions"]),
            pd.DataFrame(trades, columns=["date", "stock", "target", "before", "buy", "sell",
                                           "cost", "blocked_buy", "blocked_sell"]))


def metrics(daily):
    r = daily.ret.iloc[1:]
    nav = daily.nav
    bm = daily.benchmark
    bench_ret = bm.pct_change().iloc[1:]
    active = r - bench_ret
    years = len(r) / 252
    return dict(net=nav.iloc[-1]-1, index_return=bm.iloc[-1]-1,
                excess=nav.iloc[-1]-bm.iloc[-1], cagr=nav.iloc[-1]**(1/years)-1,
                relative_cagr=(nav.iloc[-1]/bm.iloc[-1])**(1/years)-1,
                drawdown=(nav/nav.cummax()-1).min(), sharpe=r.mean()/r.std()*np.sqrt(252),
                info_ratio=active.mean()/active.std()*np.sqrt(252),
                turnover=(daily.buy_frac+daily.sell_frac).sum()/2/years,
                cost=daily.cost.sum(), blocked=daily.blocked.sum(),
                unclosed=int(daily.positions.iloc[-1]))
