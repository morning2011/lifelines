# -*- coding: utf-8 -*-
"""Regression tests for fractional / frequency observation weights in the
Kaplan-Meier, Nelson-Aalen and Breslow-Fleming-Harrington estimators.

The required semantics (see task 326):

* integer weights give exactly the same estimates (point, confidence
  intervals and cumulative variance) as replicating each observation
  ``weight`` times;
* fractional weights are supported and keep the statistical meaning of
  frequency weights (the same weighted count formulas);
* multiplying every weight by a constant leaves point estimates unchanged
  and divides the cumulative variance by that constant;
* confidence intervals stay finite and correctly ordered, and tail
  behaviour follows the observed data (a terminal all-event row reaches
  zero; a terminal censored row leaves the curve at its last event value);
* a one-million-row integer-weight Kaplan-Meier fit is fast (< 0.10 s).
"""
import time
import warnings

import numpy as np
import pandas as pd
import pytest
import numpy.testing as npt

from lifelines import KaplanMeierFitter, NelsonAalenFitter, BreslowFlemingHarringtonFitter
from lifelines.utils import survival_table_from_events


@pytest.fixture
def weighted_dataset():
    rng = np.random.default_rng(326)
    n = 40
    T = rng.integers(1, 12, size=n).astype(float)
    E = rng.integers(0, 2, size=n)
    W = rng.integers(1, 5, size=n).astype(float)
    return T, E, W


def _replicate(T, E, W):
    T_rep, E_rep = [], []
    for t, e, w in zip(T, E, W):
        k = int(w)
        assert float(k) == float(w)
        T_rep.extend([t] * k)
        E_rep.extend([e] * k)
    return np.asarray(T_rep, dtype=float), np.asarray(E_rep, dtype=int)


def _fit_all(T, E, W):
    return {
        "km": KaplanMeierFitter().fit(T, E, weights=W),
        "na_smooth": NelsonAalenFitter(nelson_aalen_smoothing=True).fit(T, E, weights=W),
        "na_discrete": NelsonAalenFitter(nelson_aalen_smoothing=False).fit(T, E, weights=W),
        "bfh": BreslowFlemingHarringtonFitter().fit(T, E, weights=W),
    }


@pytest.mark.parametrize("key", ["km", "na_smooth", "na_discrete", "bfh"])
def test_integer_weights_match_replicated_observations(weighted_dataset, key):
    T, E, W = weighted_dataset
    T_rep, E_rep = _replicate(T, E, W)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        weighted = _fit_all(T, E, W)[key]
        replicated = _fit_all(T_rep, E_rep, None)[key]

    if hasattr(weighted, "survival_function_"):
        w_est = weighted.survival_function_.values
        r_est = replicated.survival_function_.values
        w_sq = weighted._cumulative_sq_
        r_sq = replicated._cumulative_sq_
    else:
        w_est = weighted.cumulative_hazard_.values
        r_est = replicated.cumulative_hazard_.values
        w_sq = weighted._cumulative_sq
        r_sq = replicated._cumulative_sq

    npt.assert_allclose(w_est, r_est, rtol=1e-9, atol=1e-12)
    npt.assert_allclose(weighted.confidence_interval_.values, replicated.confidence_interval_.values, rtol=1e-9, atol=1e-12)
    npt.assert_allclose(np.asarray(w_sq.values), np.asarray(r_sq.values), rtol=1e-9, atol=1e-12)
    npt.assert_array_equal(weighted.survival_function_.index if hasattr(weighted, "survival_function_") else weighted.cumulative_hazard_.index,
                           replicated.survival_function_.index if hasattr(replicated, "survival_function_") else replicated.cumulative_hazard_.index)


def test_bfh_forwards_weights_and_matches_replication(weighted_dataset):
    T, E, W = weighted_dataset
    T_rep, E_rep = _replicate(T, E, W)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        w_bfh = BreslowFlemingHarringtonFitter().fit(T, E, weights=W)
        r_bfh = BreslowFlemingHarringtonFitter().fit(T_rep, E_rep)
    npt.assert_allclose(w_bfh.survival_function_.values, r_bfh.survival_function_.values, rtol=1e-9, atol=1e-12)
    npt.assert_allclose(w_bfh.confidence_interval_.values, r_bfh.confidence_interval_.values, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("Cls,kwargs", [
    (KaplanMeierFitter, {}),
    (NelsonAalenFitter, {}),
    (NelsonAalenFitter, {"nelson_aalen_smoothing": False}),
    (BreslowFlemingHarringtonFitter, {}),
])
@pytest.mark.parametrize("weight_type", ["ndarray", "list", "tuple", "series"])
def test_fractional_weights_supported_and_ci_ordered(Cls, kwargs, weight_type):
    T = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    E = [1, 1, 0, 1, 1, 0]
    W = [0.5, 1.5, 0.25, 2.0, 0.75, 1.25]
    if weight_type == "list":
        weights = W
    elif weight_type == "tuple":
        weights = tuple(W)
    elif weight_type == "series":
        weights = pd.Series(W)
    else:
        weights = np.asarray(W)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fitter = Cls(**kwargs).fit(T, E, weights=weights)

    ci = fitter.confidence_interval_.values
    assert np.isfinite(ci).all()
    assert np.all(ci[:, 0] <= ci[:, 1] + 1e-12)
    if hasattr(fitter, "survival_function_"):
        est = fitter.survival_function_.values.ravel()
    else:
        est = fitter.cumulative_hazard_.values.ravel()
    assert np.all(ci[:, 0] - 1e-12 <= est)
    assert np.all(est <= ci[:, 1] + 1e-12)


@pytest.mark.parametrize("c", [0.25, 0.7, 2.0, 3.3, 10.0])
@pytest.mark.parametrize("key", ["km", "na_smooth", "na_discrete", "bfh"])
def test_global_weight_scaling_invariance(c, key):
    rng = np.random.default_rng(99 + int(c * 10))
    n = 30
    T = rng.integers(1, 15, size=n).astype(float)
    E = rng.integers(0, 2, size=n)
    W = rng.uniform(0.1, 4.0, size=n)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m1 = _fit_all(T, E, W)[key]
        m2 = _fit_all(T, E, c * W)[key]

    est1 = m1.survival_function_ if hasattr(m1, "survival_function_") else m1.cumulative_hazard_
    est2 = m2.survival_function_ if hasattr(m2, "survival_function_") else m2.cumulative_hazard_
    npt.assert_allclose(est1.values, est2.values, rtol=1e-9, atol=1e-12)

    sq1 = m1._cumulative_sq_ if hasattr(m1, "_cumulative_sq_") else m1._cumulative_sq
    sq2 = m2._cumulative_sq_ if hasattr(m2, "_cumulative_sq_") else m2._cumulative_sq
    s1 = np.asarray(sq1.values, dtype=float)
    s2 = np.asarray(sq2.values, dtype=float)
    nz = s1 > 0
    assert nz.any()
    npt.assert_allclose(s2[nz] / s1[nz], np.full(nz.sum(), 1.0 / c), rtol=1e-9, atol=1e-12)


def test_hand_computed_fractional_weights():
    # Clean frequency-weight arithmetic with a terminal censored observation.
    T = [1.0, 2.0, 3.0, 4.0, 5.0]
    E = [1, 1, 0, 1, 0]
    W = [0.5, 1.5, 1.0, 2.0, 1.0]  # total 6.0

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        kmf = KaplanMeierFitter().fit(T, E, weights=W)
        naf = NelsonAalenFitter(nelson_aalen_smoothing=False).fit(T, E, weights=W)
        bfh = BreslowFlemingHarringtonFitter().fit(T, E, weights=W)

    # timeline is [0, 1, 2, 3, 4, 5]; KM factors:
    # t1: 5.5/6 = 11/12; t2: 4/5.5 = 8/11 (S -> 2/3); t3 censor unchanged;
    # t4: 1/3 (S -> 2/9); t5 censor unchanged.
    npt.assert_allclose(
        kmf.survival_function_.values.ravel(),
        [1.0, 11.0 / 12.0, 2.0 / 3.0, 2.0 / 3.0, 2.0 / 9.0, 2.0 / 9.0],
        rtol=1e-12,
        atol=1e-14,
    )
    # Greenwood cumulative variance through t=5:
    # 1/66 (t1) + 3/44 (t2) + 2/3 (t4) = 3/4.
    npt.assert_allclose(kmf._cumulative_sq_.values.ravel()[-1], 0.75, rtol=1e-12)
    # NA increments 1/12 + 3/11 + 0 + 2/3 + 0 = 45/44.
    npt.assert_allclose(naf.cumulative_hazard_.values.ravel()[-1], 45.0 / 44.0, rtol=1e-12)
    # BFH = exp(-NA) for the fractional (Breslow) path
    npt.assert_allclose(bfh.survival_function_.values.ravel()[-1], np.exp(-45.0 / 44.0), rtol=1e-12)
    # The weighted censored counts must not be truncated to integers.
    table = survival_table_from_events(np.asarray(T), np.asarray(E), weights=np.asarray(W))
    npt.assert_allclose(table["censored"].values, [0.0, 0.0, 0.0, 1.0, 0.0, 1.0], rtol=1e-12)


def test_terminal_all_events_fractional_weights_reach_zero_and_valid_ci():
    T = [1.0, 2.0, 3.0, 4.0]
    E = [1, 1, 1, 1]
    W = np.array([0.5, 0.5, 0.5, 0.5])

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        kmf = KaplanMeierFitter().fit(T, E, weights=W)
        kmf_scaled = KaplanMeierFitter().fit(T, E, weights=3.0 * W)

    assert kmf.survival_function_.values.ravel()[-1] == 0.0
    npt.assert_allclose(kmf.confidence_interval_.values[-1], [0.0, 0.0], atol=1e-15)
    npt.assert_allclose(
        kmf.survival_function_.values, kmf_scaled.survival_function_.values, rtol=1e-9, atol=1e-12
    )
    assert np.isfinite(kmf._cumulative_sq_.values).all()
    assert (kmf._cumulative_sq_.values >= 0).all()


def test_prompt_fractional_scenario_has_no_zero_width_tail_collapse():
    T = np.array([1, 1, 2, 3, 4, 4, 5, 6, 7, 8, 9, 10], dtype=float)
    E = np.array([1, 1, 0, 1, 1, 0, 1, 1, 0, 1, 1, 0], dtype=int)
    W = np.array([1, 2, 1, 1, 3, 2, 1, 1, 1, 2, 1, 1], dtype=float) * 0.37

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for Cls, kwargs in [
            (KaplanMeierFitter, {}),
            (NelsonAalenFitter, {}),
            (NelsonAalenFitter, {"nelson_aalen_smoothing": False}),
            (BreslowFlemingHarringtonFitter, {}),
        ]:
            fitter = Cls(**kwargs).fit(T, E, weights=W)
            ci = fitter.confidence_interval_.values
            assert np.isfinite(ci).all()
            assert np.all(ci[:, 0] <= ci[:, 1] + 1e-12)

    kmf = KaplanMeierFitter().fit(T, E, weights=W)
    widths = kmf.confidence_interval_.iloc[:, 1].values - kmf.confidence_interval_.iloc[:, 0].values
    # Only the t=0 boundary row has a genuine zero-width interval ([1, 1]).
    assert np.sum(widths <= 0.0) == 1
    assert widths[0] == 0.0
    assert np.isfinite(kmf._cumulative_sq_.values).all()
    assert (kmf._cumulative_sq_.values >= 0).all()


def test_late_censor_keeps_nonzero_tail_consistent_with_events():
    # Events at 1..4; the last observation at 5 is censored. KM tail is the
    # product through t=4: 4/5 * 3/4 * 2/3 * 1/2 = 1/5.
    kmf = KaplanMeierFitter().fit([1.0, 2.0, 3.0, 4.0, 5.0], [1, 1, 1, 1, 0], weights=np.ones(5))
    npt.assert_allclose(kmf.survival_function_.values.ravel()[-1], 0.2, rtol=1e-12)
    ci_last = kmf.confidence_interval_.values[-1]
    assert ci_last[0] < kmf.survival_function_.values.ravel()[-1] < ci_last[1]


def test_km_one_million_integer_weights_performance():
    n = 1_000_000
    rng = np.random.default_rng(0)
    T = rng.integers(1, 1000, size=n).astype(float)
    E = rng.integers(0, 2, size=n).astype(int)
    W = rng.integers(1, 5, size=n).astype(float)

    # warm up / JIT-free first call
    KaplanMeierFitter().fit(T[:2000], E[:2000], weights=W[:2000])

    best = float("inf")
    for _ in range(3):
        start = time.perf_counter()
        KaplanMeierFitter().fit(T, E, weights=W)
        best = min(best, time.perf_counter() - start)

    assert best < 0.10, f"KM fit on 1M integer-weight rows took {best * 1000:.1f} ms"
