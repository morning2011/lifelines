# -*- coding: utf-8 -*-

import pytest
import numpy as np
import pandas as pd

from lifelines import CoxPHFitter
from lifelines.datasets import load_rossi

from lifelines.utils.concordance import concordance_index
from lifelines.utils.concordance import concordance_index as fast_cindex
from lifelines.utils.concordance import naive_concordance_index as slow_cindex


def test_concordance_index_returns_same_after_shifting():
    T = np.array([1, 2, 3, 4, 5, 6])
    T_ = np.array([2, 1, 4, 6, 5, 3])
    assert (
        concordance_index(T, T_)
        == concordance_index(T - 5, T_ - 5)
        == concordance_index(T, T_ - 5)
        == concordance_index(T - 5, T_)
    )


def test_both_concordance_index_function_deal_with_ties_the_same_way():
    actual_times = np.array([1, 1, 2])
    predicted_times = np.array([1, 2, 3])
    obs = np.ones(3)
    assert fast_cindex(actual_times, predicted_times, obs) == slow_cindex(actual_times, predicted_times, obs) == 1.0


def test_both_concordance_index_with_only_censoring_fails_gracefully():
    actual_times = np.array([1, 2, 3])
    predicted_times = np.array([1, 2, 3])
    obs = np.zeros(3)
    with pytest.raises(ZeroDivisionError, match="admissable pairs"):
        fast_cindex(actual_times, predicted_times, obs)

    with pytest.raises(ZeroDivisionError, match="admissable pairs"):
        slow_cindex(actual_times, predicted_times, obs)


def test_concordance_index_function_exits():
    N = 10 * 1000
    actual_times = np.random.exponential(1, size=N)
    predicted_times = np.random.exponential(1, size=N)
    obs = np.ones(N)
    assert fast_cindex(actual_times, predicted_times, obs)


def test_concordance_index_will_not_overflow():
    a = np.arange(65536)
    assert concordance_index(a, a) == 1.0
    b = np.arange(65537)
    assert concordance_index(b, b) == 1.0
    assert concordance_index(b, b[::-1]) == 0.0


def test_concordance_index_fast_is_same_as_slow():
    size = 100
    T = np.random.normal(size=size)
    P = np.random.normal(size=size)
    C = np.random.choice([0, 1], size=size)
    Z = np.zeros_like(T)

    # Hard to imagine these failing
    assert slow_cindex(T, Z, C) == fast_cindex(T, Z, C)
    assert slow_cindex(T, T, C) == fast_cindex(T, T, C)
    # This is the real test though
    assert slow_cindex(T, P, C) == fast_cindex(T, P, C)

    cp = CoxPHFitter()
    df = load_rossi()
    cp.fit(df, duration_col="week", event_col="arrest")

    T = cp.durations.values.ravel()
    P = -cp.predict_partial_hazard(df[df.columns.difference(["week", "arrest"])]).values.ravel()

    E = cp.event_observed.values.ravel()

    assert slow_cindex(T, P, E) == fast_cindex(T, P, E)


def test_weighted_concordance_index_matches_replicated_rows():
    T = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    P = np.array([0.5, 2.5, 1.0, 4.5, 3.0, 6.0])
    E = np.array([1, 1, 0, 1, 0, 1])
    W = np.array([1, 3, 2, 1, 4, 2])

    T_rep, P_rep, E_rep = np.repeat(T, W), np.repeat(P, W), np.repeat(E, W)

    assert fast_cindex(T, P, E, W) == fast_cindex(T_rep, P_rep, E_rep)
    assert slow_cindex(T, P, E, W) == slow_cindex(T_rep, P_rep, E_rep)


def test_weighted_concordance_index_invariant_to_weight_scaling():
    size = 100
    T = np.random.exponential(1, size=size)
    P = np.random.exponential(1, size=size)
    C = np.random.choice([0, 1], size=size)
    W = np.random.randint(1, 10, size=size).astype(float)

    assert fast_cindex(T, P, C, W) == fast_cindex(T, P, C, 137.5 * W)
    assert slow_cindex(T, P, C, W) == slow_cindex(T, P, C, 137.5 * W)


def test_weighted_concordance_index_fast_is_same_as_slow():
    size = 100
    T = np.random.normal(size=size)
    P = np.random.normal(size=size)
    C = np.random.choice([0, 1], size=size)

    W_integer = np.random.randint(1, 5, size=size)
    assert slow_cindex(T, P, C, W_integer) == fast_cindex(T, P, C, W_integer)

    W_float = np.random.uniform(0.1, 5.0, size=size)
    assert slow_cindex(T, P, C, W_float) == pytest.approx(fast_cindex(T, P, C, W_float))


def test_weighted_concordance_index_with_zero_weights_drops_observations():
    size = 100
    T = np.random.exponential(1, size=size)
    P = np.random.exponential(1, size=size)
    C = np.random.choice([0, 1], size=size)
    W = np.random.randint(0, 4, size=size).astype(float)

    keep = W > 0
    assert fast_cindex(T, P, C, W) == fast_cindex(T[keep], P[keep], C[keep], W[keep])
    assert slow_cindex(T, P, C, W) == slow_cindex(T[keep], P[keep], C[keep], W[keep])


def test_weighted_concordance_index_rejects_invalid_weights():
    size = 10
    T = np.random.exponential(1, size=size)
    P = np.random.exponential(1, size=size)

    with pytest.raises(ValueError):
        fast_cindex(T, P, weights=np.arange(size - 1))

    W_negative = np.ones(size)
    W_negative[0] = -1
    with pytest.raises(ValueError):
        fast_cindex(T, P, weights=W_negative)

    W_nan = np.ones(size)
    W_nan[0] = np.nan
    with pytest.raises(ValueError):
        fast_cindex(T, P, weights=W_nan)


def test_concordance_index_without_weights_unchanged_by_weight_default():
    size = 100
    T = np.random.exponential(1, size=size)
    P = np.random.exponential(1, size=size)
    C = np.random.choice([0, 1], size=size)

    assert fast_cindex(T, P, C) == fast_cindex(T, P, C, np.ones(size))
    assert slow_cindex(T, P, C) == slow_cindex(T, P, C, np.ones(size))
