"""Trading-calendar splits and cross-sectional ranking utilities."""
def split_dates(dates, year):
    # A feature row on day t earns its full label only on t+6.
    end = dates.shift(-6)
    train = dates[(dates.dt.year >= year - 3) & (end.dt.year < year)]
    test = dates[(dates.dt.year == year) & (end.dt.year == year)]
    return train, test


def rank_ic(pred, signals, label):
    """Compare on identical stock-days, with average ranks for ties."""
    obs = pred[["date", label, *signals]].dropna()
    ranks = obs.groupby("date").rank()
    centered = ranks - ranks.groupby(obs.date).transform("mean")
    unit = centered / (centered ** 2).groupby(obs.date).transform("sum").pow(0.5)
    return unit[signals].mul(unit[label], axis=0).groupby(obs.date).sum(min_count=1)
