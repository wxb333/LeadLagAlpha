"""Paired circular block bootstrap of differences in daily Rank IC."""
import numpy as np


def paired_interval(values, block=20, repeats=5000):
    # Independently sample contiguous blocks inside each evaluation year.
    rng = np.random.default_rng(42)
    sampled = np.zeros(repeats)
    if values.isna().any():
        raise ValueError("Expected matched daily observations")
    for _, segment in values.groupby(values.index.year):
        x = segment.to_numpy()
        n = len(x)
        if n < block:
            raise ValueError("Block longer than segment")
        start = rng.integers(n, size=(repeats, (n + block - 1) // block))
        idx = (start[:, :, None] + np.arange(block)) % n
        sampled += x[idx.reshape(repeats, -1)[:, :n]].sum(axis=1)
    return np.quantile(sampled / len(values), [0.025, 0.975])
