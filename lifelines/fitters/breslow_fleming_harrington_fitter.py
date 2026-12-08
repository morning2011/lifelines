# -*- coding: utf-8 -*-


import numpy as np
import pandas as pd

from lifelines.fitters import NonParametricUnivariateFitter
from lifelines import NelsonAalenFitter
from lifelines.utils import _to_1d_array, coalesce, CensoringType


class BreslowFlemingHarringtonFitter(NonParametricUnivariateFitter):

    """
    Class for fitting the Breslow-Fleming-Harrington estimate for the survival function. This estimator
    is a biased estimator of the survival function but is more stable when the population is small and
    there are too few early truncation times, it may happen that is the number of patients at risk and
    the number of deaths is the same.

    Mathematically, the Nelson-Aalen estimator is the negative logarithm of the Breslow-Fleming-Harrington estimator.

    Parameters
    ----------
    alpha: float, optional (default=0.05)
      The alpha value associated with the confidence intervals.

    """

    @CensoringType.right_censoring
    def fit(
        self,
        durations,
        event_observed=None,
        timeline=None,
        entry=None,
        label=None,
        alpha=None,
        ci_labels=None,
        weights=None,
        fit_options=None,
    ):  # pylint: disable=too-many-arguments
        """

        Parameters
        ----------
        durations: an array, or pd.Series, of length n
            duration subject was observed for
        timeline:
            return the best estimate at the values in timelines (positively increasing)
        event_observed: an array, or pd.Series, of length n
            True if the the death was observed, False if the event was lost (right-censored). Defaults all True if event_observed==None
        entry: an array, or pd.Series, of length n
           relative time when a subject entered the study. This is
           useful for left-truncated observations, i.e the birth event was not observed.
           If None, defaults to all 0 (all birth events observed.)
        label: string
            a string to name the column of the estimate.
        alpha: float, optional (default=0.05)
            the alpha value in the confidence intervals. Overrides the initializing
           alpha for this call to fit only.
        ci_labels: iterable
            add custom column names to the generated confidence intervals as a length-2 list: [<lower-bound name>, <upper-bound name>]. Default: <label>_lower_<alpha>
        fit_options:
            Not used.

        Returns
        -------
          self, with new properties like ``survival_function_``.

        """
        self._label = coalesce(label, self._label, "BFH_estimate")
        alpha = coalesce(alpha, self.alpha)

        naf = NelsonAalenFitter(alpha=alpha)
        naf.fit(
            durations,
            event_observed=event_observed,
            timeline=timeline,
            label=self._label,
            entry=entry,
            ci_labels=ci_labels,
            weights=weights,
        )
        self.durations, self.event_observed, self.timeline, self.entry, self.event_table, self.weights = (
            naf.durations,
            naf.event_observed,
            naf.timeline,
            naf.entry,
            naf.event_table,
            naf.weights,
        )

        # estimation
        self.cumulative_hazard_ = naf.cumulative_hazard_
        self.survival_function_ = np.exp(-naf.cumulative_hazard_)

        # The Nelson-Aalen interval is an interval for the cumulative hazard,
        # ordered [H_lower, H_upper]. Exponentiating its negation reverses the
        # order, so build the survival interval explicitly as
        # [exp(-H_upper), exp(-H_lower)] while keeping the original labels.
        hazard_ci = naf.confidence_interval_
        ci_columns = list(hazard_ci.columns)
        survival_lower = np.exp(-hazard_ci.iloc[:, 1].values.astype(float))
        survival_upper = np.exp(-hazard_ci.iloc[:, 0].values.astype(float))
        self.confidence_interval_ = pd.DataFrame(
            np.column_stack([survival_lower, survival_upper]),
            index=hazard_ci.index,
            columns=ci_columns,
        )
        self.confidence_interval_survival_function_ = self.confidence_interval_

        self.confidence_interval_cumulative_density_ = 1 - self.confidence_interval_
        self.confidence_interval_cumulative_density_[:] = np.fliplr(
            self.confidence_interval_cumulative_density_.values
        )
        # Backwards-compatible alias for the attribute name used historically.
        self.confidence_interval_cumulative_density = self.confidence_interval_cumulative_density_

        # Expose the underlying cumulative variance so that weight-rescaling
        # checks (variance scales as 1/c) are observable on the BFH fitter too.
        self._cumulative_sq = naf._cumulative_sq
        self._cumulative_sq_ = naf._cumulative_sq

        # estimation methods
        self._estimation_method = "survival_function_"
        self._estimate_name = "survival_function_"

        # plotting functions
        self.plot_survival_function = self.plot
        return self

    def survival_function_at_times(self, times, label=None) -> pd.Series:
        """
        Return a Pandas series of the predicted survival value at specific times

        Parameters
        -----------
        times: iterable or float
        label: str

        """
        label = coalesce(label, self._label)
        return pd.Series(self.predict(times), index=_to_1d_array(times), name=label)
