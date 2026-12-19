"""Construct signals using only observations available at the signal close."""
import numpy as np
import pandas as pd



BASE = ["ret1", "ret5", "ret20", "risk20", "volume_shock", "turn"]
NETWORK = ["leader", "gap", "agreement", "volume_leader"]
EXTRA = ["ret10", "ret60", "risk5", "risk60", "turn5", "turn20", "intraday_t",
         "gap_t", "drawdown20", "volume5", "ret_skew20", "log_cap"]
FAMILIES = ["peer", "random", "sig", "neutral"]
GRAPH = NETWORK + [prefix + suffix for prefix in FAMILIES
                   for suffix in ("", "_gap", "_agreement", "_volume")]
LABELS = ["overnight", "intraday", "open1", "open5"]


def normalize(x):
    centered = x - x.mean(axis=0)
    norm = np.linalg.norm(centered, axis=0)
    return centered / np.where(norm > 1e-12, norm, 1)


def links(history):
    # Rows are potential leaders, columns are followers.
    lag = normalize(history[:-1]).T @ normalize(history[1:])
    z = normalize(history)
    return lag - lag.T, z.T @ z


def strongest(scores, k):
    # Ties at zero carry no weight, including self-edges.
    np.fill_diagonal(scores, 0)
    k = min(k, len(scores) - 1)
    ids = np.argpartition(scores, -k, axis=0)[-k:]
    w = np.maximum(np.take_along_axis(scores, ids, axis=0), 0)
    totals = w.sum(axis=0)
    return ids, w / np.where(totals > 0, totals, np.nan)


def area(hist):
    """Cartea, Cucuringu & Jin, Appendix B.4, eq. A.4. Unstandardized returns."""
    cross = hist[:-1].T @ hist[1:]
    return (cross - cross.T) * 0.5


def residualize(values, sectors, size):
    """Project rows onto the complement of industry dummies and log-cap.

    Apply one as-of classification and one lagged size vector to the whole
    return window. The regressions are separate for every return date.
    """
    _, ids = np.unique(sectors, return_inverse=True)
    groups = np.eye(ids.max() + 1)[ids]
    size = np.where(np.isfinite(size) & (size > 0), size, np.nan)
    median = np.nanmedian(size) if np.isfinite(size).any() else 1.
    size = np.log(np.where(np.isnan(size), median, size))
    x = np.vstack((values, size))
    x -= ((x @ groups) / groups.sum(axis=0))[:, ids]
    z = x[-1]
    return x[:-1] - np.outer(x[:-1] @ z, z) / max(z @ z, 1e-12)


def family(name, nodes, weights, today, shock):
    related = today[nodes]
    # An isolated node has no source signal; keep it in the comparison.
    weights = np.nan_to_num(weights)
    signal = (weights * related).sum(axis=0)
    return {name: signal, name + "_gap": signal - today,
            name + "_agreement": (weights * np.sign(related)).sum(axis=0),
            name + "_volume": (weights * related * np.log1p(shock[nodes])).sum(axis=0)}


def graph_features(hist, today, shock, k, rng, residuals):
    direction, peers = links(hist)
    nodes, w = strongest(direction, k)
    basic = family("lag", nodes, w, today, shock)
    features = dict(zip(NETWORK, basic.values()))
    for name, scores in [("peer", peers), ("sig", area(hist)),
                         ("neutral", area(residuals[:-1]))]:
        x = residuals[-1] if name == "neutral" else today
        features.update(family(name, *strongest(scores, k), x, shock))
    # Random graph relabeling preserves topology and edge weights.
    perm = rng.permutation(len(today))
    inverse = np.argsort(perm)
    features.update(family("random", perm[nodes[:, inverse]], w[:, inverse], today, shock))
    return features


def targets(op, close):
    # An unavailable print invalidates the return, never the signal at t.
    tomorrow = op.shift(-1)
    return {"overnight": tomorrow / close - 1, "intraday": close.shift(-1) / tomorrow - 1,
            "open1": op.shift(-2) / tomorrow - 1, "open5": op.shift(-6) / tomorrow - 1}


def build(panel, pool, window=60, k=10):
    dates = pd.DatetimeIndex(panel["dates"])
    stocks, members = panel["stocks"], panel[pool]
    trading = panel["tradestatus"] == 1
    op = pd.DataFrame(np.where(trading, panel["open"], np.nan))
    close = pd.DataFrame(np.where(trading, panel["close"], np.nan))
    volume = pd.DataFrame(np.where(trading, panel["volume"], np.nan))
    ret = close.pct_change(fill_method=None)
    turn = pd.DataFrame(panel["turn"])
    cap = panel["float_cap_proxy"]
    industry = panel["industry"]
    features = {
        "ret1": ret, "ret5": close / close.shift(5) - 1, "ret20": close / close.shift(20) - 1,
        "risk20": ret.rolling(20).std(),
        "volume_shock": volume / volume.shift().rolling(20).mean(),
        "turn": turn, "ret10": close / close.shift(10) - 1,
        "ret60": close / close.shift(60) - 1,
        "turn5": turn.rolling(5).mean(), "turn20": turn.rolling(20).mean(),
        "risk5": ret.rolling(5).std(), "risk60": ret.rolling(60).std(),
        "gap_t": op / close.shift() - 1, "intraday_t": close / op - 1,
        "volume5": volume / volume.shift().rolling(5).mean(),
        "drawdown20": close / close.rolling(20).max() - 1,
        "ret_skew20": ret.rolling(20).skew(),
        "log_cap": pd.DataFrame(np.log(np.where(cap > 0, cap, np.nan))),
    }
    valid = members & (panel["is_st"] == 0)
    for name in BASE:
        valid &= np.isfinite(features[name].to_numpy())
    # Exactly window consecutive past returns through t-1, never refill halts.
    valid &= (ret.shift().rolling(window).count().to_numpy() == window)
    table = {n: x.to_numpy() for n, x in {**features, **targets(op, close)}.items()}
    rng = np.random.default_rng(20261216)
    batches = []
    for t in np.flatnonzero(valid.sum(axis=1) > k):
        idx = np.flatnonzero(valid[t])
        history = table["ret1"][t-window:t, idx]
        current = {name: x[t, idx] for name, x in table.items()}
        residuals = residualize(np.vstack((history, current["ret1"])), industry[t-1, idx], cap[t-1, idx])
        graph = graph_features(history, current["ret1"], current["volume_shock"], k, rng, residuals)
        batches.append(pd.DataFrame(dict(date=dates[t], stock=stocks[idx], **current, **graph)))
    return pd.concat(batches, ignore_index=True).replace([np.inf, -np.inf], np.nan)
