"""
Decline curve analysis implementation (`decline_curve`).

This module is part of the ``resaid.dca`` package; import from ``resaid.dca`` or ``resaid``.
"""

import atexit
import copy
import hashlib
import io
import logging
import os
import pickle
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from typing import cast, overload

import numpy as np
import pandas as pd
from dateutil.relativedelta import relativedelta
from scipy.optimize import curve_fit, least_squares, minimize_scalar
from scipy.signal import argrelextrema
from scipy.stats import t as student_t
from tqdm import tqdm

from .._strict import StrictAttributes
from ..dca_constants import DEFAULT_FORECAST_HORIZON_MONTHS, DEFAULT_SOLVER_T_MAX_MONTHS

logger = logging.getLogger(__name__)

# ``decline_curve.fit_method`` / ``dca_params(..., fit_method=...)`` — how each row is fit for qi, di, b, t0.
DCA_FIT_METHOD_DEFAULT = "default"
# Backward-compatible alias.
DCA_FIT_METHOD_LEGACY = DCA_FIT_METHOD_DEFAULT
DCA_FIT_METHOD_MONOTONE_TWO_STEP = "monotone_two_step"

# Keys for ``decline_curve._dca_path_counts`` (per-run summary, reset in vectorized / three-phase).
DCA_PATH_MONOTONE_PRIMARY = "monotone_primary"
DCA_PATH_MONOTONE_TAIL = "monotone_fallback_legacy_tail"
DCA_PATH_MONOTONE_TAIL_OL = "monotone_fallback_tail_outliers"
DCA_PATH_MONOTONE_FIRST_POS = "monotone_fallback_first_positive"
DCA_PATH_MONOTONE_BACKUP_PRE = "monotone_backup_insufficient_initial_history"
DCA_PATH_MONOTONE_BACKUP_EXHAUSTED = "monotone_backup_all_segments_failed"

DCA_PATH_LEGACY_PRIMARY = "legacy_primary_filtered"
DCA_PATH_LEGACY_FORCE_T0 = "legacy_primary_forced_t0_full_series"
DCA_PATH_LEGACY_BACKUP_PRE = "legacy_backup_insufficient_initial_history"
DCA_PATH_LEGACY_BACKUP_POST = "legacy_backup_insufficient_after_filters"
DCA_PATH_LEGACY_BACKUP_FIT = "legacy_backup_curve_fit_failed"
DCA_PATH_LEGACY_SHORT_REGIME = "legacy_short_regime_eur_match"

DCA_LEGACY_ADJ_BULK_DOWNSIDE = "legacy_adj_bulk_downside_or_equal"
DCA_LEGACY_ADJ_BULK_LOW_B = "legacy_adj_bulk_low_b_upside"
DCA_LEGACY_ADJ_SOLVED_UPSIDE = "legacy_adj_solved_upside"
DCA_LEGACY_ADJ_BULK_FALLBACK = "legacy_adj_bulk_upside_solver_fallback"

# Printed path breakdown is chosen from ``fit_method`` (monotone vs default/legacy alias).
_DCA_PATH_REPORT_MONOTONE = (
    (DCA_PATH_MONOTONE_PRIMARY, "Primary (longest monotone decline segment)"),
    (DCA_PATH_MONOTONE_TAIL, "Fallback (positive tail from first peak, no outlier screen)"),
    (DCA_PATH_MONOTONE_TAIL_OL, "Fallback (tail from first peak after outlier screen)"),
    (DCA_PATH_MONOTONE_FIRST_POS, "Fallback (first positive month through last month)"),
    (
        DCA_PATH_MONOTONE_BACKUP_PRE,
        "Backup (insufficient initial history, ≤3 months before any segment)",
    ),
    (
        DCA_PATH_MONOTONE_BACKUP_EXHAUSTED,
        "Backup (all monotone / fallback segments failed curve_fit or two-step)",
    ),
)

_DCA_PATH_REPORT_LEGACY = (
    (
        DCA_PATH_LEGACY_PRIMARY,
        "Primary (trough / zero filter / outlier screen / curve_fit on filtered series)",
    ),
    (
        DCA_PATH_LEGACY_FORCE_T0,
        "Primary (forced t0 mode — curve_fit on full series, outlier step bypassed for fit)",
    ),
    (
        DCA_PATH_LEGACY_BACKUP_PRE,
        "Backup (insufficient initial history, ≤3 months before peak pipeline)",
    ),
    (
        DCA_PATH_LEGACY_BACKUP_POST,
        "Backup (≤3 points after peak, zero, and outlier filtering)",
    ),
    (
        DCA_PATH_LEGACY_BACKUP_FIT,
        "Backup (curve_fit error, non-finite qi, or infinite popt[0])",
    ),
    (
        DCA_PATH_LEGACY_SHORT_REGIME,
        "Short regime (prior regime fit, its EUR matched from the current tail rate)",
    ),
)

_ALL_DCA_PATH_COUNT_KEYS = frozenset(
    key for table in (_DCA_PATH_REPORT_MONOTONE, _DCA_PATH_REPORT_LEGACY) for key, _ in table
)
_LEGACY_ADJUSTMENT_REPORT = (
    (
        DCA_LEGACY_ADJ_BULK_DOWNSIDE,
        "Bulk shift (L3M actual <= fitted q at latest month)",
    ),
    (
        DCA_LEGACY_ADJ_BULK_LOW_B,
        "Bulk shift (L3M actual > fitted q, but b < 0.1)",
    ),
    (
        DCA_LEGACY_ADJ_SOLVED_UPSIDE,
        "Solved qi/di (L3M up case, b >= 0.1, q-match at latest and convergence month)",
    ),
    (
        DCA_LEGACY_ADJ_BULK_FALLBACK,
        "Bulk shift fallback (up case solver unavailable/non-physical)",
    ),
)
_ALL_LEGACY_ADJUSTMENT_KEYS = frozenset(key for key, _ in _LEGACY_ADJUSTMENT_REPORT)

_decline_solver_type = None


def _decline_solver_cls():
    """Lazy import (avoids cycles) and cache ``decline_solver`` for hot paths."""
    global _decline_solver_type
    if _decline_solver_type is None:
        from .solver import decline_solver as _ds

        _decline_solver_type = _ds
    return _decline_solver_type


class decline_curve(StrictAttributes):
    """
    Main decline curve analysis class for production forecasting.

    This class provides comprehensive decline curve analysis capabilities including:
    - Production data preprocessing and normalization
    - Arps decline curve parameter fitting
    - Single-phase and three-phase forecasting modes
    - Flowstream, oneline, and typecurve generation

    Attributes:
        DAYS_PER_MONTH: Days per month normalization factor
        GAS_CUTOFF: Gas-oil ratio cutoff for phase classification (MSCF/STB)
        STANDARD_LENGTH: Standard lateral length for normalization (ft)
        MIN_DECLINE_RATE: Terminal decline, nominal per month (Arps curves switch
            to exponential at this rate)
        default_initial_decline: Initial decline for backup fits (``backup_decline``)
        default_b_factor: b-factor for backup fits (``backup_decline``)
        min_h_b, max_h_b: b-factor bounds used when fitting (all wells)
        b_prior, b_prior_tolerance, b_prior_step: b-factor selection in the default fit
            (see ``_b_prior_refit``)
        backup_decline: Give failed fits a backup decline instead of NaN parameters
        outlier_correction, iqr_limit: Ratio mode only; cap high minor/water ratios
            with an IQR rule
        filter_bonfp: Bonferroni p-value cutoff for removing outlier months
        detect_step_changes: Fit only the latest regime after a sustained step up
            in rate (see ``_latest_regime_start``)
        three_phase_mode: Enable three-phase forecasting mode
        fit_method: How ``dca_params`` estimates parameters per row (default
            ``DCA_FIT_METHOD_DEFAULT``; optional ``DCA_FIT_METHOD_MONOTONE_TWO_STEP``).
    """

    def __init__(self, fit_method=DCA_FIT_METHOD_DEFAULT):
        # Constants
        self.DAYS_PER_MONTH = 365/12
        self.GAS_CUTOFF = 3.2  # GOR for classifying well as gas or oil, MSCF/STB
        self.MINOR_TAIL_MONTHS = 6  # Number of months from tail to use for minor phase ratios
        self.STANDARD_LENGTH = 5280  # Length to normalize horizontals to
        self.MIN_DECLINE_RATE = .08/12  # Minimum monthly decline rate

        # User-configurable parameters
        self.verbose = False
        self.debug_on = False
        # Run log in the current working directory; opened on first write (see
        # ``STAT_FILE``). Set to ``None`` to disable file logging.
        self.stat_file_path = Path.cwd() / "DCA_LOG.txt"
        self._stat_file = None
        self._owns_stat_file = False
        self._stat_file_disabled = False
        self.filter_bonfp = .5  # Bonferroni correction threshold
        self.default_initial_decline = .8/12
        self.default_b_factor = .5
        self.outlier_correction = True
        self.iqr_limit = 1.5
        self.min_h_b = .99
        self.max_h_b = 2.0
        # b-factor selection (default fit, well and type-curve parameter fits): monthly data rarely pins b down, so the least-squares
        # b tends to sit on min_h_b or max_h_b.  Among the b values (``b_prior_step`` grid) whose
        # fit is within ``b_prior_tolerance`` of the best, the one closest to ``b_prior`` is used;
        # b departs from b_prior only where the data clearly favor another value.  b_prior None =
        # midpoint of min_h_b and max_h_b; b_prior_tolerance None = the plain least-squares b.
        self.b_prior = None
        self.b_prior_tolerance = 0.02
        self.b_prior_step = 0.05

        self.backup_decline = False
        self.qi_tail_points = 3

        # Step-change (restim / recovery) handling: fit only the latest regime that
        # starts with a sustained step up in rate. See ``_latest_regime_start``.
        self.detect_step_changes = True
        self.step_change_ratio = 1.5  # post/pre median rate ratio that counts as a step up
        self.step_change_lookback = 6  # months before a candidate step (median baseline)
        self.step_change_window = 3  # months after a candidate step (median level)
        self.step_change_min_points = 6  # months needed from the regime peak to fit it
        # A step too recent to fit (fewer than step_change_min_points months) takes the EUR of
        # the previous regime with its IP from the current tail (``_short_regime_eur_match``).
        self.short_regime_eur_match = True
        # A workover restores roughly the previous regime: when the current tail rate exceeds this
        # multiple of the previous regime's peak, the step is a new completion (recompletion to a
        # new zone, restimulation), not a workover, and no EUR match is applied.
        self.short_regime_max_ratio = 1.25
        # Which EUR the short regime is matched to (``_short_regime_target``):
        #   "trend_window"     (default) the well's established trend: the longest window that fits
        #                      about as well as the best one (``trend_window_*``), extrapolated - so
        #                      an earlier short-lived bump or a downtime recovery read as a regime
        #                      does not set the EUR;
        #   "previous_regime"  the latest fittable regime before the step (resaid < 2026-12).
        self.short_regime_eur_method = "trend_window"
        self.trend_window_min_months = 24      # producing months in a candidate window
        self.trend_window_max_end_gap = 36     # a window must end within this many months of the step
        self.trend_window_tolerance = 1.25     # eligible: score <= tolerance x best + abs_tolerance
        self.trend_window_abs_tolerance = 0.02
        self.trend_window_trim = 0.10          # share of worst log residuals left out of a score
        self.trend_window_grid = 12            # candidate starts / ends every N months (and at regimes)
        # Three-phase mode: minor phases start their fit window where the major phase's does
        # (its first peak / latest regime), so a spike in a minor phase does not cut its fit to
        # a short recent window. Zero months and outliers are still screened per phase.
        self.minor_window_from_major = True
        self._dataframe: pd.DataFrame | None = None
        self._date_col = None
        self._phase_col = None
        self._length_col = None
        self._uid_col = None
        self._dayson_col = None
        self._oil_col = None
        self._gas_col = None
        self._water_col = None
        self._input_monthly = True

        self._force_t0 = False

        # Three-phase forecasting mode
        self.three_phase_mode = False
        # Three-phase mode: phases to fit (subset of "OIL", "GAS", "WATER"); None fits every
        # phase with production.  A phase left out still sets the minor phases' window start
        # when it is the major phase (``minor_window_from_major``) but is not fit itself.
        self.three_phase_fit_phases: list[str] | None = None
        # Worker processes for the per-well fits (1 = in this process).  Results, run-path
        # counts and the run log match a serial run; each worker gets a copy of this instance
        # without its data.
        self.n_jobs = 1

        if fit_method == "legacy":
            fit_method = DCA_FIT_METHOD_DEFAULT
        allowed = (DCA_FIT_METHOD_DEFAULT, DCA_FIT_METHOD_MONOTONE_TWO_STEP)
        if fit_method not in allowed:
            raise ValueError(f"fit_method must be one of {allowed!r}, got {fit_method!r}")
        self.fit_method = fit_method

        # Data storage
        self._normalized_dataframe = pd.DataFrame()
        self._params_dataframe = pd.DataFrame([])
        self._flowstream_dataframe: pd.DataFrame | None = None
        self._flowstream_settings: tuple[int, bool] | None = None
        self._typecurve: pd.DataFrame | None = None
        self._oneline = pd.DataFrame()

        self.tc_params = pd.DataFrame()
        self.tc_params_flowstream = pd.DataFrame()
        self.dca_param_df = []

        # Per-run fit statistics (reset at the start of each run).
        self.V_DCA_FAILURES = 0
        self._dca_path_counts: dict = {}
        self._legacy_adjust_counts: dict = {}
        self._reset_dca_run_path_counts()

    @property
    def STAT_FILE(self):
        """
        Text stream for the run log, opened lazily at ``stat_file_path``.

        Returns ``None`` when ``stat_file_path`` is ``None`` or cannot be opened.
        Assign any writable stream (e.g. ``sys.stdout``) to log there instead, or
        ``None`` to disable the log file; assigned streams are never closed by
        ``close()``.
        """
        if (
            self._stat_file is None
            and not self._stat_file_disabled
            and self.stat_file_path is not None
        ):
            try:
                # Kept open across calls and closed by close(); a with-block would close it.
                self._stat_file = open(  # noqa: SIM115
                    self.stat_file_path, "a", encoding="utf-8", buffering=1
                )
                self._owns_stat_file = True
            except OSError:
                self._stat_file_disabled = True
        return self._stat_file

    @STAT_FILE.setter
    def STAT_FILE(self, value):
        self.close()
        self._stat_file = value
        self._owns_stat_file = False
        self._stat_file_disabled = value is None

    def close(self):
        """Close the run log if this instance opened it. Safe to call repeatedly."""
        f = getattr(self, "_stat_file", None)
        if f is not None and getattr(self, "_owns_stat_file", False):
            try:
                f.close()
            except OSError:
                logger.debug("Error closing run log", exc_info=True)
        self._stat_file = None
        self._owns_stat_file = False

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    def __del__(self):
        self.close()

    @property
    def dataframe(self):
        return self._dataframe


    @dataframe.setter
    def dataframe(self,value):
        self._dataframe = value

    @property
    def input_monthly(self):
        return self._input_monthly


    @input_monthly.setter
    def input_monthly(self,value):
        # Daily production is not supported yet: fits, flowstreams, exports and
        # economics all assume monthly periods (see Future improvements in the README).
        if not value:
            raise NotImplementedError(
                "Daily production input is not supported yet; resaid works on monthly data "
                "(input_monthly must be True)."
            )
        self._input_monthly = value

    @property
    def date_col(self):
        return self._date_col


    @date_col.setter
    def date_col(self,value):
        self._date_col = value

    @property
    def phase_col(self):
        return self._phase_col


    @phase_col.setter
    def phase_col(self,value):
        self._phase_col = value

    @property
    def length_col(self):
        return self._length_col


    @length_col.setter
    def length_col(self,value):
        self._length_col = value

    @property
    def uid_col(self):
        return self._uid_col


    @uid_col.setter
    def uid_col(self,value):
        self._uid_col = value

    @property
    def dayson_col(self):
        return self._dayson_col


    @dayson_col.setter
    def dayson_col(self,value):
        self._dayson_col = value

    @property
    def oil_col(self):
        return self._oil_col


    @oil_col.setter
    def oil_col(self,value):
        self._oil_col = value

    @property
    def gas_col(self):
        return self._gas_col


    @gas_col.setter
    def gas_col(self,value):
        self._gas_col = value

    @property
    def water_col(self):
        return self._water_col


    @water_col.setter
    def water_col(self,value):
        self._water_col = value








    @property
    def params_dataframe(self):
        return self._params_dataframe

    @property
    def flowstream_dataframe(self):
        return self._flowstream_dataframe

    @property
    def oneline_dataframe(self):
        return self._oneline

    @property
    def typecurve(self):
        return self._typecurve

    def month_diff(self, a, b):
        """Calculate month difference between two datetime series."""
        return 12 * (a.dt.year - b.dt.year) + (a.dt.month - b.dt.month)

    def day_diff(self,a,b):
        return (a - b) / np.timedelta64(1, 'D')

    # Column-name attributes checked by ``_require_data``: (attribute, label).
    _REQUIRED_COLUMN_ATTRS = (
        ("_date_col", "date_col"),
        ("_uid_col", "uid_col"),
        ("_oil_col", "oil_col"),
        ("_gas_col", "gas_col"),
        ("_water_col", "water_col"),
    )
    _OPTIONAL_COLUMN_ATTRS = (
        ("_phase_col", "phase_col"),
        ("_length_col", "length_col"),
        ("_dayson_col", "dayson_col"),
    )

    def _require_data(self) -> pd.DataFrame:
        """
        Return the production data after checking it is ready for DCA.

        Raises ``ValueError`` naming the problem when ``dataframe`` is unset or empty,
        a required column name (date, uid, oil, gas, water) is unset, or any configured
        column (including phase, length and dayson when set) is not in the data.
        """
        df = self._dataframe
        if df is None:
            raise ValueError("No production data: set dca.dataframe before running DCA.")
        if not isinstance(df, pd.DataFrame):
            raise TypeError(f"dataframe must be a pandas DataFrame, got {type(df).__name__}")
        unset = [label for attr, label in self._REQUIRED_COLUMN_ATTRS if not getattr(self, attr)]
        if unset:
            raise ValueError(
                f"Set the column name(s) {', '.join(unset)} before running DCA "
                "(e.g. dca.date_col = 'DATE')."
            )
        configured = [
            (label, getattr(self, attr))
            for attr, label in self._REQUIRED_COLUMN_ATTRS + self._OPTIONAL_COLUMN_ATTRS
            if getattr(self, attr)
        ]
        missing = [f"{label}={col!r}" for label, col in configured if col not in df.columns]
        if missing:
            raise ValueError(
                f"Column(s) not found in dataframe: {', '.join(missing)}. "
                f"Available columns: {', '.join(map(str, df.columns))}"
            )
        if df.empty:
            raise ValueError("dataframe has no rows.")
        return df

    def _require_flowstream(self) -> pd.DataFrame:
        """Return the flowstream, or raise if ``generate_flowstream`` has not run."""
        if self._flowstream_dataframe is None:
            raise RuntimeError("No flowstream: call generate_flowstream() first.")
        return self._flowstream_dataframe

    def generate_t_index(self):
        """Generate time index for production data."""
        self._dataframe = self._require_data()
        self._dataframe[self._date_col] = pd.to_datetime(self._dataframe[self._date_col])
        self._dataframe = self._dataframe.sort_values(
            [cast(str, self._uid_col), cast(str, self._date_col)]
        ).reset_index(drop=True)
        # Each well's first production date, assigned in place so that running DCA again on
        # the same object neither duplicates the column nor reuses a stale one (a merge did,
        # and pandas 3 rejects the duplicate column a third run created).
        self._dataframe['MIN_DATE'] = self._dataframe.groupby(cast(str, self._uid_col))[cast(str, self._date_col)].transform('min')

        if self._input_monthly:
            self._dataframe['T_INDEX'] = self.month_diff(
                self._dataframe[self._date_col],
                self._dataframe['MIN_DATE']
            )
        else:
            self._dataframe['T_INDEX'] = self.day_diff(
                self._dataframe[self._date_col],
                self._dataframe['MIN_DATE']
            )

        #return 0

    def _well_phases(self) -> pd.Series:
        """
        Each row's major phase from ``phase_col``, which is a property of the well.

        Values are matched ignoring case and surrounding spaces; blank rows take the
        well's value. Raises ``ValueError`` naming the wells whose phase is missing,
        not OIL or GAS, or differs between rows.
        """
        df = self._require_data()
        uid = df[self._uid_col]
        raw = df[cast(str, self._phase_col)]
        phase = raw.where(raw.isna(), raw.astype(str).str.strip().str.upper())
        phase = phase.replace('', np.nan)
        per_well = phase.groupby(uid).agg(lambda v: sorted(set(v.dropna())))

        problems = []
        for well, values in per_well.items():
            if len(values) == 0:
                problems.append(f"{well}: no phase")
            elif len(values) > 1:
                problems.append(f"{well}: {', '.join(values)}")
            elif values[0] not in ('OIL', 'GAS'):
                problems.append(f"{well}: {values[0]}")
        if problems:
            shown = '; '.join(problems[:10])
            more = f" (and {len(problems) - 10} more)" if len(problems) > 10 else ""
            raise ValueError(
                f"phase_col {self._phase_col!r} must give each well one phase, OIL or GAS. "
                f"Wells with a missing, unknown or changing phase: {shown}{more}. "
                "Set one phase per well, or leave phase_col unset to classify wells by GOR."
            )
        return uid.map(per_well.str[0])

    def assign_major(self):
        """Assign major phase (OIL or GAS) based on gas-oil ratio."""
        l_cum = self._normalized_dataframe[['UID','NORMALIZED_OIL','NORMALIZED_GAS']].groupby(by=['UID']).sum().reset_index()
        l_cum['MAJOR'] = np.where(
            l_cum["NORMALIZED_OIL"] > 0,
            np.where(
                l_cum["NORMALIZED_GAS"]/l_cum['NORMALIZED_OIL'] > self.GAS_CUTOFF,
                'GAS',
                'OIL'
            ),
            "GAS"
        )

        self._normalized_dataframe = self._normalized_dataframe.merge(
            l_cum,
            left_on = "UID",
            right_on = "UID",
            suffixes=(None,'_right')
        )

    def normalize_production(self):
        self._dataframe = self._require_data()

        self._normalized_dataframe['UID'] = self._dataframe[self._uid_col]
        self._normalized_dataframe['T_INDEX'] = self._dataframe['T_INDEX']

        if self._length_col is None:
            self._normalized_dataframe['LENGTH_NORM'] = 1.0
        else:
            self._dataframe[self._length_col] = self._dataframe[self._length_col].fillna(0)

            self._normalized_dataframe['LENGTH_NORM'] = np.where(
                self._dataframe[self._length_col] > 1,
                self._dataframe[self._length_col],
                1
            )

        self._normalized_dataframe['HOLE_DIRECTION'] = np.where(
            self._normalized_dataframe['LENGTH_NORM']> 1,
            "H",
            "V"
        )

        if self._length_col is None:
            self._normalized_dataframe['LENGTH_SET'] = 1.0
        else:
            self._normalized_dataframe['LENGTH_SET'] = np.where(
                self._dataframe[self._length_col] > 1,
                self.STANDARD_LENGTH,
                1.0
            )



        if self._dayson_col is None:
            self._normalized_dataframe['DAYSON'] = 30.4
        else:
            self._dataframe[self._dayson_col] = self._dataframe[self._dayson_col].fillna(30.4)

            self._normalized_dataframe['DAYSON'] = np.where(
                self._dataframe[self._dayson_col] > 0,
                self._dataframe[self._dayson_col],
                0
            )

        self._dataframe[self._oil_col] = pd.to_numeric(self._dataframe[self._oil_col], errors='coerce')
        self._dataframe[self._oil_col] = self._dataframe[self._oil_col].fillna(0)

        self._dataframe[self._gas_col] = pd.to_numeric(self._dataframe[self._gas_col], errors='coerce')
        self._dataframe[self._gas_col] = self._dataframe[self._gas_col].fillna(0)

        self._dataframe[self._water_col] = pd.to_numeric(self._dataframe[self._water_col], errors='coerce')
        self._dataframe[self._water_col] = self._dataframe[self._water_col].fillna(0)

        #self._normalized_dataframe.to_csv('outputs/test.csv')

        self._normalized_dataframe['NORMALIZED_OIL'] = (
            self._dataframe[self._oil_col]*
            self.DAYS_PER_MONTH*
            self._normalized_dataframe['LENGTH_SET'] /
            (self._normalized_dataframe['LENGTH_NORM'] * self._normalized_dataframe['DAYSON'])
        )

        self._normalized_dataframe['NORMALIZED_GAS'] = (
            self._dataframe[self._gas_col]*
            self.DAYS_PER_MONTH*
            self._normalized_dataframe['LENGTH_SET'] /
            (self._normalized_dataframe['LENGTH_NORM'] * self._normalized_dataframe['DAYSON'])
        )

        self._normalized_dataframe['NORMALIZED_WATER'] = (
            self._dataframe[self._water_col]*
            self.DAYS_PER_MONTH*
            self._normalized_dataframe['LENGTH_SET'] /
            (self._normalized_dataframe['LENGTH_NORM'] * self._normalized_dataframe['DAYSON'])
        )


        if self._phase_col is None:
            self.assign_major()
        else:
            self._normalized_dataframe['MAJOR'] = self._well_phases()


        self._normalized_dataframe = self._normalized_dataframe[[
            'UID',
            'LENGTH_NORM',
            "HOLE_DIRECTION",
            'MAJOR',
            'T_INDEX',
            'NORMALIZED_OIL',
            'NORMALIZED_GAS',
            'NORMALIZED_WATER'
        ]]

        self._normalized_dataframe['NORMALIZED_OIL'] = self._normalized_dataframe['NORMALIZED_OIL'].fillna(0)
        self._normalized_dataframe['NORMALIZED_GAS'] = self._normalized_dataframe['NORMALIZED_GAS'].fillna(0)
        self._normalized_dataframe['NORMALIZED_WATER'] = self._normalized_dataframe['NORMALIZED_WATER'].fillna(0)

        if self.debug_on:
            self._normalized_dataframe.to_csv('outputs/norm_test.csv')

    def outlier_detection(self, input_x, input_y):
        """
        Detect and filter outliers using Bonferroni correction.

        Runs a log-rate vs time OLS on points with strictly positive rates, then
        ``outlier_test``. Skips when the design is too small, singular, or would
        leave ``df_resid == 0`` (which otherwise triggers divide-by-zero inside
        statsmodels).

        Args:
            input_x: Time values
            input_y: Production values

        Returns:
            tuple: (filtered_x, filtered_y) - filtered data without outliers
        """
        as_x = np.asarray(input_x, dtype=float)
        as_y = np.asarray(input_y, dtype=float)

        if as_x.shape != as_y.shape:
            if self.verbose:
                logger.warning("outlier_detection: x and y length mismatch; skipping")
            return input_x, input_y

        valid = (as_y > 0) & np.isfinite(as_y) & np.isfinite(as_x)
        n_valid = int(np.count_nonzero(valid))
        # Need enough observations for intercept + slope and positive df_resid for
        # ``outlier_test`` (studentized residuals, etc.).
        if n_valid < 6:
            return input_x, input_y

        vx = as_x[valid]
        vy = as_y[valid]
        ln_y = np.log(vy)
        orig_idx = np.flatnonzero(valid)

        span_x = float(np.max(vx) - np.min(vx))
        span_ln = float(np.max(ln_y) - np.min(ln_y))
        if span_x < 1e-15 or span_ln < 1e-15:
            return input_x, input_y

        # OLS of log rate on time, then statsmodels' ``outlier_test`` (externally studentized
        # residuals, Bonferroni-adjusted two-sided t p-values) computed directly: the formula
        # API cost ~15 ms a call, most of the screening time.
        try:
            bonf = _bonferroni_outlier_p(vx, ln_y)
        except (np.linalg.LinAlgError, ValueError) as exc:
            warnings.warn(
                f"Outlier screening failed ({exc}); the affected fit uses every point in its window.",
                stacklevel=2,
            )
            return input_x, input_y
        if bonf is None:
            return input_x, input_y

        kept_x = []
        kept_y = []
        outliers_removed = 0
        for j, p_bonf in enumerate(bonf):
            if p_bonf > self.filter_bonfp:
                i = int(orig_idx[j])
                kept_x.append(float(as_x[i]))
                kept_y.append(float(as_y[i]))
            else:
                outliers_removed += 1

        if self.verbose and outliers_removed > 0:
            logger.info(
                "Outlier detection: removed %s points with bonf(p) <= %s",
                outliers_removed,
                self.filter_bonfp,
            )

        return np.asarray(kept_x, dtype=float), np.asarray(kept_y, dtype=float)

    def _arps_fit_model(self, x, qi, di, b, t0) -> np.ndarray:
        """``arps_decline`` as a ``curve_fit`` model: always returns an array."""
        return np.atleast_1d(np.asarray(self.arps_decline(x, qi, di, b, t0), dtype=float))

    @overload
    def arps_decline(self, x: float, qi: float, di: float, b: float, t0: float,
                     dmin: float | None = None) -> float: ...

    @overload
    def arps_decline(self, x: np.ndarray | pd.Series | list[float], qi: float, di: float,
                     b: float, t0: float, dmin: float | None = None) -> np.ndarray: ...

    def arps_decline(self, x, qi, di, b, t0, dmin=None):
        """
        Calculate Arps decline curve production rates.

        Hyperbolic decline from ``t0`` switches to exponential decline at the
        terminal rate ``dmin`` once the instantaneous decline falls to ``dmin``.
        When ``di`` is already at or below ``dmin`` the whole curve is exponential
        at ``dmin`` starting from ``qi`` at ``t0``.

        Args:
            x: Time array
            qi: Initial production rate
            di: Initial decline rate
            b: Arps b-factor
            t0: Time offset
            dmin: Terminal (minimum) monthly decline rate. ``None`` uses
                ``MIN_DECLINE_RATE``.

        Returns:
            numpy array: Production rates over time
        """
        x_arr = np.asarray(x, dtype=float)
        squeeze_back = x_arr.ndim == 0
        x_arr = np.atleast_1d(x_arr)

        if qi <= 0 or not np.isfinite(qi) or np.isinf(qi):
            out = np.zeros_like(x_arr, dtype=float)
            return float(out[0]) if squeeze_back else out

        qi = float(qi)
        di = float(di)
        b = float(b)
        t0 = float(t0)
        d_min = float(self.MIN_DECLINE_RATE if dmin is None else dmin)

        bd = b * di
        if not np.isfinite(bd) or abs(bd) < 1e-30:
            problemX = -np.inf
        else:
            problemX = t0 - 1.0 / bd

        # ``tlim`` is the switch time to exponential decline at ``d_exp``; ``None``
        # means the whole curve is exponential at ``d_exp`` from ``qi`` at ``t0``.
        d_exp = d_min
        if di < d_min:
            qlim = qi
            tlim = None
            problemX = -np.inf
        elif abs(b) < 1e-14:
            # b -> 0 limit of Arps: constant decline at di (already >= d_min).
            qlim = qi
            tlim = None
            d_exp = di
        elif d_min > 0:
            # Instantaneous decline di / (1 + b*di*(t - t0)) reaches d_min at
            # t = t0 + (di/d_min - 1) / (b*di), where the rate is qi*(d_min/di)**(1/b).
            # Computed from the decline ratio directly (no round trip through qlim),
            # so a qlim that underflows to 0 for steep, low-b declines stays 0.
            t_switch = (di / d_min - 1.0) / (b * di) + t0
            tlim = int(t_switch) if np.isfinite(t_switch) else np.inf
            qlim = qi * float(np.exp(max((1.0 / b) * np.log(d_min / di), -745.0)))
        else:
            # No terminal decline: hyperbolic for all time.
            qlim = qi
            tlim = np.inf

        mask_outer = (x_arr > problemX) & np.isfinite(x_arr)
        q_x = np.zeros_like(x_arr, dtype=float)

        if tlim is None:
            mask_hyp = np.zeros_like(x_arr, dtype=bool)
            tlim = t0
        else:
            mask_hyp = mask_outer & (x_arr < float(tlim))

        mask_exp = mask_outer & (~mask_hyp)

        if np.any(mask_hyp):
            idx = np.flatnonzero(mask_hyp)
            xm = x_arr[idx] - t0
            den = 1.0 + b * di * xm
            qh = np.zeros(len(idx), dtype=float)
            positive = den > 0
            if np.any(positive):
                expo = np.clip(-(1.0 / b) * np.log(den[positive]), -700.0, 700.0)
                qh[positive] = qi * np.exp(expo)
            q_x[idx] = qh

        if np.any(mask_exp):
            q_x[mask_exp] = qlim * np.exp(
                -d_exp * (x_arr[mask_exp] - float(tlim))
            )

        return float(q_x[0]) if squeeze_back else q_x

    def _tail_phase_ratio(self, numerator_tail, denominator_tail):
        num = float(np.sum(numerator_tail))
        den = float(np.sum(denominator_tail))
        if den <= 0.0 or not np.isfinite(den) or not np.isfinite(num):
            return np.nan
        return num / den

    def _di_int_from_endpoints(self, y_head, y_tail, x_head, x_tail, require_positive=False):
        dx = float(x_tail) - float(x_head)
        if dx <= 0.0 or not np.isfinite(dx):
            return 0.1
        y0 = float(y_head)
        y1 = float(y_tail)
        if y0 <= 0.0 or y1 <= 0.0 or not (np.isfinite(y0) and np.isfinite(y1)):
            return 0.1
        v = np.log(y0 / y1) / dx
        if not np.isfinite(v):
            return 0.1
        if require_positive and v <= 0.0:
            return 0.1
        return float(v)

    def handle_dca_error(self,s,x_vals,y_vals):
        if s["MAJOR"] == 'OIL':
            minor_ratio = self._tail_phase_ratio(
                s["NORMALIZED_GAS"][-self.MINOR_TAIL_MONTHS :],
                s["NORMALIZED_OIL"][-self.MINOR_TAIL_MONTHS :],
            )
            water_ratio = self._tail_phase_ratio(
                s["NORMALIZED_WATER"][-self.MINOR_TAIL_MONTHS :],
                s["NORMALIZED_OIL"][-self.MINOR_TAIL_MONTHS :],
            )
        else:
            minor_ratio = self._tail_phase_ratio(
                s["NORMALIZED_OIL"][-self.MINOR_TAIL_MONTHS :],
                s["NORMALIZED_GAS"][-self.MINOR_TAIL_MONTHS :],
            )
            water_ratio = self._tail_phase_ratio(
                s["NORMALIZED_WATER"][-self.MINOR_TAIL_MONTHS :],
                s["NORMALIZED_GAS"][-self.MINOR_TAIL_MONTHS :],
            )
        i = -1
        while i > -len(x_vals):
            if y_vals[i]>0:
                break
            else:
                i -= 1
        s['qi']=y_vals[i]
        s['di']=self.default_initial_decline
        s['b']=self.default_b_factor
        s['t0']=x_vals[i]
        s['q0']=y_vals[0] #Probably will need revision, high chance first value is zero
        s['minor_ratio']=minor_ratio
        s['water_ratio']=water_ratio

        return s

    def _dca_apply_nan_params(self, s):
        """Set decline parameters on ``s`` to NaN (failed fit, no backup)."""
        s["qi"] = np.nan
        s["di"] = np.nan
        s["b"] = np.nan
        s["t0"] = np.nan
        s["q0"] = np.nan
        s["minor_ratio"] = np.nan
        s["water_ratio"] = np.nan
        return s

    def _dca_failure_finish(
        self,
        s,
        x_vals,
        y_vals,
        *,
        note_print=None,
        note_log_warning=None,
        backup_path_key=None,
    ):
        """
        Shared default-fit semantics on irrecoverable fit: bump failure count, log if verbose,
        then either ``handle_dca_error`` or NaN parameters.

        When ``backup_decline`` is True, ``backup_path_key`` selects which resolution path
        counter to increment (default/legacy alias vs monotone backup reasons).
        """
        self.V_DCA_FAILURES += 1
        if self.verbose:
            if note_log_warning is not None:
                logger.warning(note_log_warning)
            if note_print is not None:
                print(note_print, file=self.STAT_FILE, flush=True)
        if self.backup_decline:
            if backup_path_key is not None:
                self._incr_dca_path(backup_path_key)
            return self.handle_dca_error(s, x_vals, y_vals)
        return self._dca_apply_nan_params(s)

    def _reset_dca_run_path_counts(self):
        self._dca_path_counts = {key: 0 for key in _ALL_DCA_PATH_COUNT_KEYS}
        self._legacy_adjust_counts = {key: 0 for key in _ALL_LEGACY_ADJUSTMENT_KEYS}

    def _incr_dca_path(self, path_key):
        d = getattr(self, "_dca_path_counts", None)
        if d is not None and path_key in d:
            d[path_key] += 1

    def _incr_legacy_adjustment(self, adjust_key):
        d = getattr(self, "_legacy_adjust_counts", None)
        if d is not None and adjust_key in d:
            d[adjust_key] += 1

    def _sort_well_series_by_t_index(self, s):
        """Ensure per-well list columns are ordered by T_INDEX (chronological)."""
        x_vals = s["T_INDEX"]
        if len(x_vals) <= 1 or np.all(np.diff(x_vals) >= 0):
            return s

        logger.warning(
            "Well %s: T_INDEX not monotonic — sorting by T_INDEX",
            s["UID"],
        )
        order = np.argsort(x_vals)
        s = s.copy()
        for col in ("T_INDEX", "NORMALIZED_OIL", "NORMALIZED_GAS", "NORMALIZED_WATER"):
            if col in s.index:
                vals = s[col]
                if isinstance(vals, list):
                    s[col] = [vals[i] for i in order]
        return s

    def _raise_if_all_dca_failed(self, attempted, successful):
        if attempted > 0 and successful == 0:
            failures = getattr(self, "V_DCA_FAILURES", attempted)
            raise ValueError(
                f"DCA produced no valid parameters for any of {attempted} well(s) "
                f"({failures} failures). A common cause is unsorted production dates "
                f"per well — sort input by [{self._uid_col}, {self._date_col}] "
                f"before calling resaid, or rely on generate_t_index() sorting."
            )

    def _require_valid_t0_params(self, df):
        if df.empty:
            failures = getattr(self, "V_DCA_FAILURES", "unknown")
            raise ValueError(
                f"DCA produced no valid t0 values for any well ({failures} failures). "
                f"Check that production dates are sorted by [{self._uid_col}, "
                f"{self._date_col}] per well and review data quality."
            )

    def _compute_t0_date_column(self, df):
        return pd.Series(
            [
                self.add_months(min_date, round(t0, 0))
                for min_date, t0 in zip(df["MIN_DATE"], df["t0"])
            ],
            index=df.index,
        )

    def _print_dca_run_summary(self, heading, attempted, successful, elapsed_sec):
        """Uniform footer for vectorized and three-phase DCA generation."""
        sf = self.STAT_FILE
        if sf is None:
            return
        print(file=sf)
        print(heading, file=sf, flush=True)
        print(f"  Total fits attempted: {attempted}", file=sf, flush=True)
        print(f"  Successful fits: {successful}", file=sf, flush=True)
        print(
            f"  Total DCA failures (no numeric parameters): {self.V_DCA_FAILURES}",
            file=sf,
            flush=True,
        )
        if attempted > 0:
            print(
                f"  Failure fraction: {self.V_DCA_FAILURES}/{attempted} "
                f"({100.0 * self.V_DCA_FAILURES / attempted:.2f}%)",
                file=sf,
                flush=True,
            )
        counts = getattr(self, "_dca_path_counts", None) or {}
        path_rows = (
            _DCA_PATH_REPORT_LEGACY
            if self.fit_method == DCA_FIT_METHOD_DEFAULT
            else _DCA_PATH_REPORT_MONOTONE
        )
        print(
            f"  Fits resolved by path ({self.fit_method}):",
            file=sf,
            flush=True,
        )
        for key, label in path_rows:
            print(f"    - {label}: {counts.get(key, 0)}", file=sf, flush=True)
        if self.fit_method == DCA_FIT_METHOD_DEFAULT:
            ac = getattr(self, "_legacy_adjust_counts", None) or {}
            print("  Legacy post-fit L3M adjustment usage:", file=sf, flush=True)
            for key, label in _LEGACY_ADJUSTMENT_REPORT:
                print(f"    - {label}: {ac.get(key, 0)}", file=sf, flush=True)
        print(f"  Wall time: {elapsed_sec:.2f} seconds", file=sf, flush=True)

    def _regime_steps(self, y_vals):
        """
        Peaks that start production regimes after a sustained step up, oldest first, as
        ``(peak_index, fittable, onset_index)`` (onset: first month of the step).

        A regime starts at month ``i`` when the median rate over the next
        ``step_change_window`` months exceeds ``step_change_ratio`` times the median
        positive rate over the previous ``step_change_lookback`` months (a restim,
        recompletion, workover, or return from curtailment to a higher level). Medians keep
        one-off dips and shut-in months from triggering. The regime begins at its peak within
        the following ``step_change_lookback`` months; it is ``fittable`` when at least
        ``step_change_min_points`` months follow from that peak.
        """
        if not self.detect_step_changes:
            return []
        y = np.asarray(y_vals, dtype=float)
        n = len(y)
        lookback = max(int(self.step_change_lookback), 2)
        window = max(int(self.step_change_window), 1)
        min_points = max(int(self.step_change_min_points), 4)

        steps = []
        i = 1
        while i < n - window + 1:
            before = y[max(0, i - lookback):i]
            before = before[np.isfinite(before) & (before > 0)]
            after = y[i:i + window]
            if len(before) >= 2 and np.all(np.isfinite(after)):
                baseline = float(np.median(before))
                if float(np.median(after)) > self.step_change_ratio * baseline:
                    seg = y[i:i + lookback]
                    peak = i + int(np.nanargmax(seg))
                    steps.append((peak, n - peak >= min_points, i))
                    # Resume once the baseline window lies wholly after the peak;
                    # otherwise pre-step months keep re-triggering the same step and
                    # walk the start past the true peak.
                    i = peak + lookback
                    continue
            i += 1
        return steps

    def _latest_regime_start(self, y_vals):
        """
        Index of the peak that starts the latest fittable production regime, or 0
        (see ``_regime_steps``). A step too recent to fit leaves the earlier regime in use;
        ``_short_regime_start`` reports it.
        """
        fittable = [peak for peak, ok, _ in self._regime_steps(y_vals) if ok]
        return fittable[-1] if fittable else 0

    def _window_start(self, y_vals):
        """Index where a phase's fit window starts: its first peak or latest fittable regime."""
        y = np.asarray(y_vals, dtype=float)
        return max(self._first_peak_index(y), self._latest_regime_start(y))

    @staticmethod
    def _forced_window_index(s, x_vals):
        """
        Index of the first month at or after a row's ``WINDOW_START_T`` (the major phase's
        window start in three-phase mode), or ``None`` when the row has none.
        """
        start = s.get("WINDOW_START_T") if hasattr(s, "get") else None
        if start is None:
            return None
        try:
            start = float(start)
        except (TypeError, ValueError):
            return None
        if not np.isfinite(start):
            return None
        x = np.asarray(x_vals, dtype=float)
        idx = np.flatnonzero(x >= start)
        return int(idx[0]) if len(idx) else None

    def _short_regime_start(self, y_vals):
        """
        Onset index (first month of the step) of the newest regime when it is too short to fit
        (fewer than ``step_change_min_points`` months from its peak) and looks like a workover
        of the previous regime, else ``None``.  The previous regime (from
        ``_first_peak_index`` / the latest fittable regime up to the onset) must itself be
        fittable (at least ``step_change_min_points`` months; a young well's rising ramp is not
        a regime), and the current tail rate (``qi_tail_points``) must not exceed
        ``short_regime_max_ratio`` x that regime's peak.
        """
        step = self._unfit_step(y_vals)
        if step is None:
            return None
        onset = step[2]
        y = np.asarray(y_vals, dtype=float)
        start = max(self._first_peak_index(y[:onset]), self._latest_regime_start(y))
        prev = y[start:onset]
        prev = prev[np.isfinite(prev) & (prev > 0)]
        if len(prev) < max(int(self.step_change_min_points), 4):   # producing months only
            return None
        tail = y[np.isfinite(y) & (y > 0)][-max(int(self.qi_tail_points), 1):]
        if len(prev) == 0 or len(tail) == 0:
            return None
        if float(np.mean(tail)) > self.short_regime_max_ratio * float(np.max(prev)):
            return None
        return onset

    def _unfit_step(self, y_vals):
        """``(peak, fittable, onset)`` of the newest step up when it is too short to fit, else ``None``."""
        steps = self._regime_steps(y_vals)
        if steps and not steps[-1][1]:
            return steps[-1]
        return None

    def _trend_fit(self, x, y, b, dmin=None):
        """
        Robust (soft-L1) Arps fit of log rates with ``b`` fixed, from ``x[0]``, the decline at least
        ``dmin`` (monthly nominal; ``None``: ``MIN_DECLINE_RATE``).
        Returns ``(qi, di, score)``: score is the RMSE of the log residuals after leaving out the
        worst ``trend_window_trim`` share.
        """
        t = np.asarray(x, dtype=float) - float(x[0])
        ly = np.log(np.asarray(y, dtype=float))
        bb = max(float(b), 0.0)

        def model(p):
            lq, d = p
            if bb < 1e-6:
                return lq - d * t
            return lq - np.log1p(bb * d * t) / bb

        lo = self.MIN_DECLINE_RATE if dmin is None else float(dmin)
        f2 = 0.3 ** 2   # soft-L1 scale (log units)

        def level(d):
            # Robust (soft-L1) level for decline d by reweighting; elementwise numpy only, so the
            # result is identical in worker processes (no BLAS / LAPACK thread effects).
            base = ly + (d * t if bb < 1e-6 else np.log1p(bb * d * t) / bb)
            lq = float(np.median(base))
            for _ in range(30):
                w = 1.0 / np.sqrt(1.0 + (base - lq) ** 2 / f2)
                new = float(np.sum(w * base) / np.sum(w))
                if abs(new - lq) < 1e-12:
                    lq = new
                    break
                lq = new
            r = base - lq
            return lq, float(np.sum(2.0 * (np.sqrt(1.0 + r ** 2 / f2) - 1.0)))

        hi = 2.0
        if hi <= lo:
            d_best = lo
        else:
            opt = minimize_scalar(lambda u: level(float(np.exp(u)))[1], bounds=(np.log(lo), np.log(hi)),
                                  method="bounded", options={"xatol": 1e-7})
            d_best = float(np.exp(opt.x))
            if level(lo)[1] <= level(d_best)[1]:
                d_best = lo
        lq_best = level(d_best)[0]
        r = np.sort(np.abs(model((lq_best, d_best)) - ly))
        keep = r[: max(int(np.ceil(len(r) * (1.0 - float(self.trend_window_trim)))), 1)]
        return float(np.exp(lq_best)), d_best, float(np.sqrt(np.mean(keep ** 2)))

    def _trend_window(self, x_vals, y_vals, short, b, dmin=None):
        """
        The well's established trend before a short regime (``short``: its onset index): among
        windows of positive months before the onset (starting at the first peak, a regime peak,
        a restart after a gap or every ``trend_window_grid`` months; ending at a step onset, a
        gap, a grid mark or the onset; at least ``trend_window_min_months`` months; ending
        within ``trend_window_max_end_gap`` months of the onset), each fit with ``b`` fixed
        (``_trend_fit``, ``dmin``), the longest whose score is within ``trend_window_tolerance`` x the best
        (+ ``trend_window_abs_tolerance``), latest on ties.
        Returns ``(i_start, i_end, qi, di, score, best)`` (indices into ``y_vals``, end
        exclusive) or ``None``.
        """
        x = np.asarray(x_vals, dtype=float)[:short]
        y = np.asarray(y_vals, dtype=float)[:short]
        pos = np.where(np.isfinite(y) & (y > 0))[0]
        n_min = int(self.trend_window_min_months)
        if len(pos) < n_min:
            return None
        xp, yp = x[pos], y[pos]
        grid = max(int(self.trend_window_grid), 1)
        first = self._first_peak_index(yp)
        steps = self._regime_steps(yp)
        gaps = [i for i in range(1, len(xp)) if xp[i] - xp[i - 1] > 1.5]
        starts = {first} | {pk for pk, _ok, _on in steps} | set(gaps) | set(range(first, len(yp), grid))
        ends = {on for _pk, _ok, on in steps} | set(gaps) | set(range(n_min, len(yp) + 1, grid)) | {len(yp)}
        onset_x = float(np.asarray(x_vals, dtype=float)[short])
        cands = []
        for a in sorted(starts):
            for e in sorted(ends):
                if e - a < n_min or onset_x - xp[e - 1] > float(self.trend_window_max_end_gap):
                    continue
                qi, di, sc = self._trend_fit(xp[a:e], yp[a:e], b, dmin)
                cands.append((a, e, qi, di, sc))
        if not cands:
            return None
        best = min(c[4] for c in cands)
        ok = [c for c in cands if c[4] <= float(self.trend_window_tolerance) * best + float(self.trend_window_abs_tolerance)]
        a, e, qi, di, sc = max(ok, key=lambda c: (c[1] - c[0], c[1]))
        return int(pos[a]), int(pos[e - 1]) + 1, qi, di, sc, best

    def _short_regime_target(self, qi, di, b, x_vals, y_vals, short, t0=None):
        """
        EUR match for a regime too short to fit (``short``: its onset index).

        ``short_regime_eur_method = "trend_window"`` (default): the EUR is the well's established
        trend (``_trend_window``) - its production to the window's end plus the trend from there -
        and the remaining volume the tail rate must reach is that EUR less everything produced
        since the window's end (before the tail).  Returns ``(qi_tail, t0_tail, remaining,
        di_trend_now)`` (the trend's decline at the tail, for a remaining volume out of reach).

        ``"previous_regime"``: the description below.

        The previous regime's EUR is what it would have produced without the step: its actual
        production from the regime start (``_first_peak_index`` / ``_latest_regime_start``) up
        to the onset, plus its fitted curve (``qi, di, b`` at the fitted ``t0``, with terminal
        decline) from the onset over ``DEFAULT_SOLVER_T_MAX_MONTHS``. The new regime gets
        that EUR: less what it has produced before the current tail, it is the remaining
        volume the tail rate must reach. Returns ``(qi_tail, t0_tail, remaining)`` or ``None``.
        """
        method = str(getattr(self, "short_regime_eur_method", "previous_regime") or "previous_regime")
        if method not in ("trend_window", "previous_regime"):
            raise ValueError(f"short_regime_eur_method must be 'trend_window' or 'previous_regime', not {method!r}")
        if method == "trend_window":
            tgt = self._trend_window_target(b, x_vals, y_vals, short)
            if tgt is not None:
                return tgt
        return self._previous_regime_target(qi, di, b, x_vals, y_vals, short, t0)

    def _tail_and_produced(self, x, y, good, since):
        """``(qi_tail, t0_tail, produced)``: tail rate/time and production from index ``since`` before it."""
        pos = np.where(good)[0]
        tail = pos[-max(int(self.qi_tail_points), 1):]
        if len(tail) == 0:
            return None
        qi_tail = float(np.mean(y[tail]))
        t0_tail = float(np.mean(x[tail]))
        new = (np.arange(len(y)) >= since) & good
        produced = float(np.sum(y[new & (x < t0_tail)]) + 0.5 * np.sum(y[new & (x == t0_tail)]))
        return qi_tail, t0_tail, produced

    def _trend_window_target(self, b, x_vals, y_vals, short):
        """The ``"trend_window"`` target of ``_short_regime_target``, or ``None`` with no window."""
        x = np.asarray(x_vals, dtype=float)
        y = np.asarray(y_vals, dtype=float)
        good = np.isfinite(y) & (y > 0)
        bb = max(float(b), 0.0) if np.isfinite(b) else 0.0
        win = self._trend_window(x, y, short, bb)
        if win is None:
            return None
        i0, i1, qt, dt, _sc, _best = win
        t_start = float(x[i0])
        t_after = np.arange(float(x[i1 - 1]) + 1.0, float(x[i1 - 1]) + 1.0 + DEFAULT_SOLVER_T_MAX_MONTHS, dtype=float)
        trend_rem = float(np.sum(self.arps_decline(t_after, qt, dt, bb, t_start)))
        got = self._tail_and_produced(x, y, good, i1)
        if got is None or not np.isfinite(trend_rem):
            return None
        qi_tail, t0_tail, produced = got
        if not (np.isfinite(qi_tail) and qi_tail > 0):
            return None
        dt_now = dt / (1.0 + bb * dt * max(t0_tail - t_start, 0.0))
        return qi_tail, t0_tail, trend_rem - produced, max(float(dt_now), self.MIN_DECLINE_RATE)

    def _previous_regime_target(self, qi, di, b, x_vals, y_vals, short, t0=None):
        """The ``"previous_regime"`` target of ``_short_regime_target``."""
        x = np.asarray(x_vals, dtype=float)
        y = np.asarray(y_vals, dtype=float)
        good = np.isfinite(y) & (y > 0)
        start = max(self._first_peak_index(y[:short]), self._latest_regime_start(y))
        produced_prev = float(np.sum(y[start:short][good[start:short]]))
        t0 = float(x[start]) if t0 is None else float(t0)
        t_after = np.arange(float(x[short]), float(x[short]) + DEFAULT_SOLVER_T_MAX_MONTHS, dtype=float)
        remaining_prev = float(np.sum(self.arps_decline(t_after, qi, di, b, t0)))
        eur_prev = produced_prev + remaining_prev
        if not np.isfinite(eur_prev) or eur_prev <= 0:
            return None
        got = self._tail_and_produced(x, y, good, short)
        if got is None:
            return None
        qi_tail, t0_tail, produced = got
        target = eur_prev - produced
        if not (np.isfinite(qi_tail) and qi_tail > 0 and target > qi_tail):
            return None
        return qi_tail, t0_tail, target

    def _short_regime_eur_match(self, qi, di, b, x_vals, y_vals, short, t0=None):
        """
        ``(qi, di, t0)`` for a regime too short to fit: IP from the current tail
        (``qi_tail_points``), the fitted ``b``, and the decline that reaches the
        ``_short_regime_target`` remaining volume.  With the trend-window target, a remaining
        volume beyond the terminal-decline curve takes the trend's current decline, and one too
        small for any decline (at most the tail rate) is not matched.  ``None`` when it cannot
        be solved (the L3M adjustment is used instead).
        """
        tgt = self._short_regime_target(qi, di, b, x_vals, y_vals, short, t0)
        if tgt is None:
            return None
        qi_tail, t0_tail, target = tgt[:3]
        di_trend = tgt[3] if len(tgt) > 3 else None
        if di_trend is None and not (np.isfinite(b) and b > 0):
            return None
        bb = max(float(b), 0.0) if np.isfinite(b) else 0.0
        if di_trend is not None:
            if not np.isfinite(target) or target <= qi_tail:
                return None
            t_all = np.arange(0.0, DEFAULT_SOLVER_T_MAX_MONTHS, dtype=float)
            at_floor = float(np.sum(self.arps_decline(t_all, qi_tail, self.MIN_DECLINE_RATE, bb, 0.0)))
            if target >= at_floor:
                return qi_tail, di_trend, t0_tail
            if bb < 1e-6:
                return self._exp_decline_for(qi_tail, target, t_all, t0_tail)
        Solver = _decline_solver_cls()
        try:
            _, _, _, di_new, _, _, _ = Solver(
                qi=qi_tail, qf=None, de=None, dmin=self.MIN_DECLINE_RATE, b=bb,
                eur=target, t_max=DEFAULT_SOLVER_T_MAX_MONTHS,
            ).solve()
        except Exception as exc:  # noqa: BLE001 - reported; falls back to the L3M adjustment
            warnings.warn(
                f"Short-regime EUR match could not be solved ({exc}); the affected well uses "
                "the L3M adjustment instead.",
                stacklevel=2,
            )
            return None
        di_new = float(di_new)
        if not np.isfinite(di_new) or di_new <= 0:
            return None
        return qi_tail, max(di_new, self.MIN_DECLINE_RATE), t0_tail

    def _exp_decline_for(self, qi, target, t_all, t0):
        """``(qi, d, t0)``: the exponential decline whose monthly volumes over ``t_all`` sum to ``target``."""
        lo, hi = self.MIN_DECLINE_RATE, 2.0
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if float(np.sum(qi * np.exp(-mid * t_all))) > target:
                lo = mid
            else:
                hi = mid
        return qi, max(0.5 * (lo + hi), self.MIN_DECLINE_RATE), t0

    def _longest_mono_decreasing_span(self, y_vals):
        """Inclusive (start, end) indices of the longest positive, non-increasing run."""
        y_vals = np.asarray(y_vals, dtype=float)
        best_start, best_end = -1, -1
        start = None
        prev_y = None
        for i, y in enumerate(y_vals):
            if not np.isfinite(y) or y <= 0:
                if start is not None and (i - start) > (best_end - best_start + 1):
                    best_start, best_end = start, i - 1
                start = None
                prev_y = None
                continue
            if start is None:
                start = i
                prev_y = y
                continue
            if y <= prev_y:
                prev_y = y
            else:
                if (i - start) > (best_end - best_start + 1):
                    best_start, best_end = start, i - 1
                start = i
                prev_y = y
        if start is not None and (len(y_vals) - start) > (best_end - best_start + 1):
            best_start, best_end = start, len(y_vals) - 1
        if best_start < 0:
            best_start, best_end = 0, len(y_vals) - 1
        return int(best_start), int(best_end)

    @staticmethod
    def _first_peak_index(y_vals):
        """
        Index of the first production peak, or 0 when the series has no local maximum.

        ``argrelextrema`` only reports interior maxima, so a well whose highest month is its
        first would otherwise start at a later minor bump and drop its early decline. The
        peak is the highest month up to and including the first local maximum.
        """
        z = np.asarray(y_vals, dtype=float)
        a = argrelextrema(z, np.greater)[0]
        if len(a) == 0:
            return 0
        head = z[: int(a[0]) + 1]
        return int(np.argmax(np.where(np.isfinite(head), head, -np.inf)))

    def _legacy_style_positive_tail_xy(self, x_vals, y_vals):
        """Positive months from the first production peak (``_first_peak_index``) on."""
        x_vals = np.asarray(x_vals, dtype=float)
        z = np.asarray(y_vals, dtype=float)
        index_min = self._first_peak_index(z)
        filtered_x = x_vals[index_min:]
        filtered_y = z[index_min:]
        m = (filtered_y > 0) & np.isfinite(filtered_y) & np.isfinite(filtered_x)
        return filtered_x[m], filtered_y[m]

    def _first_positive_span_xy(self, x_vals, y_vals):
        """From first positive rate through last index (inclusive)."""
        x_vals = np.asarray(x_vals, dtype=float)
        y_vals = np.asarray(y_vals, dtype=float)
        pos = np.where(np.isfinite(y_vals) & (y_vals > 0))[0]
        if len(pos) == 0:
            return None, None
        i0, i1 = int(pos[0]), int(pos[-1])
        return x_vals[i0 : i1 + 1], y_vals[i0 : i1 + 1]

    def _monotone_fit_xy_candidates(self, x_vals, y_vals):
        """
        Ordered fit windows for monotone two-step (strict → looser), mirroring legacy
        fallbacks without running the full legacy routine.
        """
        x_vals = np.asarray(x_vals, dtype=float)
        y_vals = np.asarray(y_vals, dtype=float)
        raw = []

        ms, me = self._longest_mono_decreasing_span(y_vals)
        raw.append(
            (
                DCA_PATH_MONOTONE_PRIMARY,
                x_vals[ms : me + 1].copy(),
                y_vals[ms : me + 1].copy(),
            )
        )

        lx, ly = self._legacy_style_positive_tail_xy(x_vals, y_vals)
        if len(lx) > 3:
            raw.append(
                (
                    DCA_PATH_MONOTONE_TAIL,
                    np.asarray(lx, dtype=float),
                    np.asarray(ly, dtype=float),
                )
            )
            ox, oy = self.outlier_detection(lx, ly)
            ox = np.asarray(ox, dtype=float)
            oy = np.asarray(oy, dtype=float)
            same_len = len(ox) == len(lx) and np.allclose(ox, lx) and np.allclose(oy, ly)
            if len(ox) > 3 and not same_len:
                raw.append((DCA_PATH_MONOTONE_TAIL_OL, ox, oy))

        fx, fy = self._first_positive_span_xy(x_vals, y_vals)
        if fx is not None and len(fx) > 3:
            raw.append(
                (
                    DCA_PATH_MONOTONE_FIRST_POS,
                    np.asarray(fx, dtype=float),
                    np.asarray(fy, dtype=float),
                )
            )

        uniq = []
        sigs = set()
        for path_key, mx, my in raw:
            if len(mx) <= 3:
                continue
            sig = (
                len(mx),
                float(mx[0]),
                float(mx[-1]),
                float(my[0]),
                float(my[-1]),
                float(np.min(my)),
                float(np.max(my)),
            )
            if sig in sigs:
                continue
            sigs.add(sig)
            uniq.append((path_key, mx, my))
        return uniq

    def _refine_di_int_legacy_style(self, ox, oy, di_int, q_max, q_min):
        """Same di_int recovery logic as default fit after first estimate."""
        ox = np.asarray(ox, dtype=float)
        oy = np.asarray(oy, dtype=float)
        di_int = float(di_int)
        q_max = float(q_max)
        q_min = float(q_min)
        if di_int < 0:
            ix_min = int(np.argmin(oy))
            ix_max = int(np.argmax(oy))
            dx_m = float(ox[ix_min] - ox[ix_max])
            if dx_m != 0.0 and q_min > 0.0 and q_max > 0.0:
                v = np.log(q_max / q_min) / dx_m
                if np.isfinite(v):
                    di_int = float(v)
        if di_int < 0:
            if q_max == oy[-1]:
                di_int = 0.1
            else:
                i_max = int(np.argmax(oy))
                dx_e = float(ox[-1] - ox[i_max])
                y_last = float(oy[-1])
                if dx_e > 0.0 and y_last > 0.0 and q_max > 0.0:
                    v = np.log(q_max / y_last) / dx_e
                    di_int = float(v) if np.isfinite(v) else 0.1
                else:
                    di_int = 0.1
        if not np.isfinite(di_int) or di_int <= 0:
            di_int = 0.1
        return di_int

    def _monotone_two_step_core(self, s, x_vals, y_vals, mono_x, mono_y, short=None):
        """
        Single attempt: Arps ``curve_fit`` on ``(mono_x, mono_y)``, then the same post-fit
        step as the default method (L3M adjustment, or the short-regime EUR match).
        Returns ``s`` on success; raises on recoverable failure so callers can try another window.
        ``short``: peak index of a newer regime too short to fit (``_short_regime_eur_match``).
        """
        mono_x = np.asarray(mono_x, dtype=float)
        mono_y = np.asarray(mono_y, dtype=float)

        q_max = float(np.max(mono_y))
        q_min = float(np.min(mono_y))
        if q_min <= 0 or not np.isfinite(q_min):
            q_min = max(q_max * 0.01, 1e-6)

        di_int = self._di_int_from_endpoints(
            mono_y[0],
            mono_y[-1],
            mono_x[0],
            mono_x[-1],
            require_positive=False,
        )
        di_int = self._refine_di_int_legacy_style(mono_x, mono_y, di_int, q_max, q_min)

        if s["HOLE_DIRECTION"] == "H":
            b_min = self.min_h_b
            b_max = self.max_h_b
        else:
            b_min = self.min_h_b
            b_max = self.max_h_b

        if self._force_t0:
            t0_min = 1.0
            t0_max = 2.0
            di_min = 0.01
            di_max = 0.9
            weights = np.ones(len(mono_x))
        else:
            t0_min = float(mono_x[0])
            t0_max = float(mono_x[-1] + 1 if mono_x[-1] == mono_x[0] else mono_x[-1])
            di_min = max(di_int / 2, 1e-5)
            di_max = max(di_int * 2, di_min * 1.5)
            weights = np.array(list(range(1, len(mono_x) + 1))[::-1], dtype=float)

        bounds_low = [q_min, di_min, b_min, t0_min]
        bounds_high = [q_max * 1.1, di_max, b_max, t0_max]
        b0 = 0.5 * (float(b_min) + float(b_max))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                popt, _ = curve_fit(
                    self._arps_fit_model,
                    mono_x,
                    mono_y,
                    p0=[float(q_max), float(di_int), b0, float(t0_min)],
                    bounds=(bounds_low, bounds_high),
                    sigma=weights,
                    absolute_sigma=True,
                    maxfev=12000,
                )
            except Exception as exc:
                raise ValueError("monotone stage-1 curve_fit failed") from exc

        if np.isinf(popt[0]):
            raise ValueError("non-finite qi from curve_fit")

        qi_fit = float(popt[0])
        b_fit = float(popt[2])
        de_stage1 = float(popt[1])
        if not np.isfinite(qi_fit) or qi_fit <= 0 or not np.isfinite(b_fit):
            raise ValueError("invalid initial monotone fit parameters")
        if not np.isfinite(de_stage1) or de_stage1 <= 0:
            de_stage1 = float(di_int)

        # From the stage-1 fit on, follow the default method exactly: keep the fitted curve in
        # typecurve mode; give a recent regime too short to fit the previous regime's EUR; and
        # otherwise apply the L3M adjustment (IP through the last-three-month average, fitted
        # b and t0 kept).
        t0_fit = float(popt[3])
        matched = None
        if self._force_t0:
            qi_out, di_out, t0_out = qi_fit, de_stage1, t0_fit
        else:
            if short is not None:
                matched = self._short_regime_eur_match(
                    qi_fit, de_stage1, b_fit, x_vals, y_vals, short, t0_fit
                )
            if matched is not None:
                qi_out, di_out, t0_out = matched
            else:
                qi_out, di_out = self._adjust_default_fit_to_recent_l3m(
                    qi_fit, de_stage1, b_fit, t0_fit, x_vals, y_vals, t_ref=t0_min
                )
                t0_out = t0_fit
        if matched is not None:
            self._incr_dca_path(DCA_PATH_LEGACY_SHORT_REGIME)

        if s["MAJOR"] == "OIL":
            minor_ratio = self._tail_phase_ratio(
                s["NORMALIZED_GAS"][-self.MINOR_TAIL_MONTHS :],
                s["NORMALIZED_OIL"][-self.MINOR_TAIL_MONTHS :],
            )
            water_ratio = self._tail_phase_ratio(
                s["NORMALIZED_WATER"][-self.MINOR_TAIL_MONTHS :],
                s["NORMALIZED_OIL"][-self.MINOR_TAIL_MONTHS :],
            )
        else:
            minor_ratio = self._tail_phase_ratio(
                s["NORMALIZED_OIL"][-self.MINOR_TAIL_MONTHS :],
                s["NORMALIZED_GAS"][-self.MINOR_TAIL_MONTHS :],
            )
            water_ratio = self._tail_phase_ratio(
                s["NORMALIZED_WATER"][-self.MINOR_TAIL_MONTHS :],
                s["NORMALIZED_GAS"][-self.MINOR_TAIL_MONTHS :],
            )

        s["qi"] = float(qi_out)
        s["di"] = float(di_out)
        s["b"] = b_fit
        s["t0"] = float(t0_out)
        s["q0"] = y_vals[0]
        s["minor_ratio"] = minor_ratio
        s["water_ratio"] = water_ratio
        return s

    def _require_fit_settings(self):
        """
        Check fit settings before any well is fit. An invalid value raised inside a well's fit
        would be caught there and give that well the backup decline without notice.
        """
        if self.b_prior_tolerance is not None:
            self._b_prior_value(self.min_h_b, self.max_h_b)
            tol = float(self.b_prior_tolerance)
            if not (np.isfinite(tol) and tol >= 0):
                raise ValueError(f"b_prior_tolerance must be a fraction >= 0 or None, not {self.b_prior_tolerance!r}")
            step = float(self.b_prior_step)
            if not (np.isfinite(step) and step > 0):
                raise ValueError(f"b_prior_step must be positive, not {self.b_prior_step!r}")
        if self.short_regime_eur_method not in ("trend_window", "previous_regime"):
            raise ValueError(
                "short_regime_eur_method must be 'trend_window' or 'previous_regime', "
                f"not {self.short_regime_eur_method!r}"
            )

    def _b_prior_value(self, b_min, b_max):
        """``b_prior`` (validated against the b bounds), or the bounds' midpoint when unset."""
        if self.b_prior is None:
            return (float(b_min) + float(b_max)) / 2.0
        b = float(self.b_prior)
        if not (np.isfinite(b) and float(b_min) - 1e-9 <= b <= float(b_max) + 1e-9):
            raise ValueError(f"b_prior {self.b_prior!r} must lie within min_h_b..max_h_b "
                             f"({b_min}..{b_max})")
        return b

    def _b_prior_refit(self, x, y, p0, bounds_low, bounds_high):
        """
        b-factor selection toward ``b_prior`` (see ``__init__``).

        For each b on a ``b_prior_step`` grid over the b bounds (plus ``b_prior`` itself), fit qi
        and di by least squares on log rates with t0 at the start of the fit window; di may range
        from 1/20 to 20 times its initial estimate so b does not have to absorb the curvature.
        Among the b whose sum of squared log residuals is within ``b_prior_tolerance`` (a
        fraction) of the best, the one closest to ``b_prior`` is returned as (qi, di, b, t0).
        Returns None when no b could be fit (the caller keeps its least-squares parameters).
        """
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        b_min, b_max = float(bounds_low[2]), float(bounds_high[2])
        b_ref = self._b_prior_value(b_min, b_max)
        if b_max <= b_min or len(x) < 4 or np.any(y <= 0):
            return None
        t0 = float(bounds_low[3])
        ly = np.log(y)
        di0 = float(p0[1]) if np.isfinite(p0[1]) and p0[1] > 0 else 0.1
        d_lo, d_hi = max(di0 / 20.0, 1e-6), max(di0 * 20.0, 2e-6)
        q_lo, q_hi = min(float(bounds_low[0]), float(y.min())), max(float(bounds_high[0]), 1.1 * float(y.max()))
        start = [min(max(float(p0[0]), q_lo), q_hi), min(max(di0, d_lo), d_hi)]
        step = float(self.b_prior_step)
        grid = np.unique(np.round(np.append(np.arange(b_min, b_max + 1e-9, step), [b_min, b_max, b_ref]), 6))
        fits = []
        for b in grid:
            def resid(p, b=b):
                q = self._arps_fit_model(x, p[0], p[1], b, t0)
                return np.log(np.maximum(q, 1e-12)) - ly
            try:
                sol = least_squares(resid, start, bounds=([q_lo, d_lo], [q_hi, d_hi]))
            except (ValueError, FloatingPointError):
                continue
            if np.all(np.isfinite(sol.fun)):
                fits.append((float(np.sum(sol.fun ** 2)), float(b), sol.x))
        if not fits:
            return None
        best = min(f[0] for f in fits)
        ok = [f for f in fits if f[0] <= best * (1.0 + float(self.b_prior_tolerance)) + 1e-12]
        _, b, (qi, di) = min(ok, key=lambda f: (abs(f[1] - b_ref), f[0]))
        return np.array([qi, di, b, t0])

    def _dca_params_default(self, s):
        """
        Original per-row fit: peak/zero/outlier filtering then ``curve_fit`` on Arps.

        The fit window starts at the first production peak (``_first_peak_index``), or at
        the latest step-up regime (``_latest_regime_start``) when one is detected. A newer
        step too short to fit is left out of the fit and gets the fitted regime's EUR from
        its current tail rate (``_short_regime_eur_match``).
        """

        s = self._sort_well_series_by_t_index(s)
        x_vals = s['T_INDEX']

        if s['MAJOR'] == 'OIL':
            y_vals = s['NORMALIZED_OIL']
        elif s['MAJOR'] == 'GAS':
            y_vals = s['NORMALIZED_GAS']
        elif s['MAJOR'] == 'WATER':
            y_vals = s['NORMALIZED_WATER']
        else:
            # Fallback to gas if phase is not recognized
            y_vals = s['NORMALIZED_GAS']

        if len(x_vals) > 3:
            z = np.array(y_vals)
            a = argrelextrema(z, np.greater)
            if len(a[0]) > 0:
                indexMax = a[-1][-1]
                indexMin = self._first_peak_index(z)
                t0Max = x_vals[indexMax]
                t0Min = x_vals[indexMin]
            else:
                indexMax = 0
                indexMin = 0
                t0Max = x_vals[indexMax]
                t0Min = x_vals[indexMin]

            t0Min, t0Max = min(t0Min, t0Max), max(t0Min, t0Max)

            # After a sustained step up (restim / recovery) fit only the latest
            # regime; earlier history has a different decline and would bias it.
            short = None
            forced = None if self._force_t0 else self._forced_window_index(s, x_vals)
            if forced is not None:
                # Minor phase in three-phase mode: the major phase's window start governs.
                indexMin = forced
                t0Min = x_vals[forced]
                t0Max = max(t0Max, t0Min)
            elif not self._force_t0:
                regime = self._latest_regime_start(z)
                if regime > indexMin:
                    indexMin = regime
                    t0Min = x_vals[regime]
                    t0Max = max(t0Max, t0Min)
                # A newer step too short to fit: fit the previous regime without it, then
                # give the new regime that regime's EUR (``_short_regime_eur_match``).
                if self.short_regime_eur_match:
                    short = self._short_regime_start(z)
                    if short is not None and short - indexMin <= 3:
                        short = None
                    if short is not None:
                        t0Max = max(min(t0Max, x_vals[short - 1]), t0Min)

            end = short if short is not None else len(z)
            filtered_x = np.array(x_vals[indexMin:end])
            filtered_y = np.array(y_vals[indexMin:end])

            if self.verbose:
                logger.info(
                    'Well %s: After peak detection — %s points (from index %s)',
                    s["UID"],
                    len(filtered_x),
                    indexMin,
                )

            zero_filter = np.array([y > 0 for y in filtered_y])
            zero_filtered_count = len(filtered_y) - np.sum(zero_filter)
            filtered_x = filtered_x[zero_filter]
            filtered_y = filtered_y[zero_filter]

            if self.verbose:
                logger.info(
                    'Well %s: After zero filtering — %s points (removed %s zero/negative values)',
                    s["UID"],
                    len(filtered_x),
                    zero_filtered_count,
                )

            outliered_x, outliered_y = self.outlier_detection(filtered_x,filtered_y)

            if self.verbose:
                outlier_filtered_count = len(filtered_x) - len(outliered_x)
                logger.info(
                    'Well %s: After outlier detection — %s points (removed %s outliers)',
                    s["UID"],
                    len(outliered_x),
                    outlier_filtered_count,
                )

            if self._force_t0:
                # Typecurve fit: decline from empirical peak forward only.
                # Do not fit the pre-peak ramp; pin t0 near peak; weight near-peak points highest.
                x_arr = np.asarray(x_vals, dtype=float)
                y_arr = np.asarray(y_vals, dtype=float)
                finite = np.isfinite(x_arr) & np.isfinite(y_arr)
                x_arr = x_arr[finite]
                y_arr = y_arr[finite]
                if len(y_arr) == 0:
                    return self._dca_failure_finish(
                        s,
                        x_vals,
                        y_vals,
                        note_print="Insufficient data before filtering, well: " + str(s["UID"]),
                        backup_path_key=DCA_PATH_LEGACY_BACKUP_PRE,
                    )
                i_peak = int(np.nanargmax(y_arr))
                outliered_x = x_arr[i_peak:]
                outliered_y = y_arr[i_peak:]
                # Pin decline start to the empirical peak (strictly increasing bounds for curve_fit).
                t0Min = float(outliered_x[0])
                t0Max = t0Min + 1e-3


            if len(outliered_x) > 3:
                if t0Min == t0Max:
                    t0Max = t0Max + 1
                di_int = self._di_int_from_endpoints(
                    outliered_y[0],
                    outliered_y[-1],
                    outliered_x[0],
                    outliered_x[-1],
                )
                q_max = float(np.max(outliered_y))
                q_min = float(np.min(outliered_y))
                di_int = self._refine_di_int_legacy_style(
                    outliered_x, outliered_y, di_int, q_max, q_min
                )

                # Same b-factor bounds apply to horizontal and vertical wells.
                bMin = self.min_h_b
                bMax = self.max_h_b

                if self._force_t0:
                    # curve_fit sigma is uncertainty (larger => less weight).
                    # Use increasing sigma so the peak (first point) is honored most.
                    weight_range = list(range(1, len(outliered_x) + 1))
                    di_min = max(di_int / 2.0, 0.01) if np.isfinite(di_int) and di_int > 0 else 0.01
                    di_max = min(di_int * 2.0, 0.9) if np.isfinite(di_int) and di_int > 0 else 0.9
                    if di_min >= di_max:
                        di_min, di_max = 0.01, 0.9
                else:
                    di_min = di_int/2
                    di_max = di_int*2
                    weight_range = list(range(1,len(outliered_x)+1))
                    weight_range = weight_range[::-1]

                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        popt, _pcov = curve_fit(
                            self._arps_fit_model,
                            outliered_x,
                            outliered_y,
                            p0=[q_max, di_int, (bMin + bMax) / 2, t0Min],
                            bounds=(
                                [q_min, di_min, bMin, t0Min],
                                [q_max * 1.1, di_max, bMax, t0Max],
                            ),
                            sigma=weight_range,
                            absolute_sigma=True,
                        )
                    # b_prior applies to well fits and type-curve fits alike (t0 stays at the
                    # start of the fit window: the peak in type-curve mode).
                    if self.b_prior_tolerance is not None:
                        refit = self._b_prior_refit(
                            outliered_x, outliered_y, [q_max, di_int],
                            [q_min, di_min, bMin, t0Min], [q_max * 1.1, di_max, bMax, t0Max],
                        )
                        if refit is not None:
                            popt = refit

                    if s["MAJOR"] == 'OIL':
                        minor_ratio = self._tail_phase_ratio(
                            s["NORMALIZED_GAS"][-self.MINOR_TAIL_MONTHS :],
                            s["NORMALIZED_OIL"][-self.MINOR_TAIL_MONTHS :],
                        )
                        water_ratio = self._tail_phase_ratio(
                            s["NORMALIZED_WATER"][-self.MINOR_TAIL_MONTHS :],
                            s["NORMALIZED_OIL"][-self.MINOR_TAIL_MONTHS :],
                        )
                    else:
                        minor_ratio = self._tail_phase_ratio(
                            s["NORMALIZED_OIL"][-self.MINOR_TAIL_MONTHS :],
                            s["NORMALIZED_GAS"][-self.MINOR_TAIL_MONTHS :],
                        )
                        water_ratio = self._tail_phase_ratio(
                            s["NORMALIZED_WATER"][-self.MINOR_TAIL_MONTHS :],
                            s["NORMALIZED_GAS"][-self.MINOR_TAIL_MONTHS :],
                        )

                    if not np.isinf(popt[0]):
                        if self._force_t0:
                            # Keep peak-forward Arps params; L3M well adjustment is for well DCA only.
                            s['qi'] = popt[0]
                            s['di'] = popt[1]
                            s['b'] = popt[2]
                            s['t0'] = popt[3]
                            self._incr_dca_path(DCA_PATH_LEGACY_FORCE_T0)
                        else:
                            matched = None
                            if short is not None:
                                matched = self._short_regime_eur_match(
                                    popt[0], popt[1], popt[2], x_vals, y_vals, short, popt[3]
                                )
                            if matched is not None:
                                s['qi'], s['di'], s['t0'] = matched
                                s['b'] = popt[2]
                                self._incr_dca_path(DCA_PATH_LEGACY_SHORT_REGIME)
                            else:
                                adj_qi, adj_di = self._adjust_default_fit_to_recent_l3m(
                                    popt[0], popt[1], popt[2], popt[3], x_vals, y_vals,
                                    t_ref=t0Min,
                                )
                                s['qi'] = adj_qi
                                s['di'] = adj_di
                                s['b'] = popt[2]
                                s['t0'] = popt[3]
                                self._incr_dca_path(DCA_PATH_LEGACY_PRIMARY)
                        s['q0']=y_vals[0] #Probably will need revision, high chance first value is zero
                        s['minor_ratio']=minor_ratio
                        s['water_ratio']=water_ratio
                    else:
                        return self._dca_failure_finish(
                            s,
                            x_vals,
                            y_vals,
                            note_print="DCA Error: " + str(s["UID"]),
                            backup_path_key=DCA_PATH_LEGACY_BACKUP_FIT,
                        )
                except Exception:  # noqa: BLE001 - any fit failure falls back to the backup decline
                    return self._dca_failure_finish(
                        s,
                        x_vals,
                        y_vals,
                        note_print="DCA Error: " + str(s["UID"]),
                        backup_path_key=DCA_PATH_LEGACY_BACKUP_FIT,
                    )
            else:
                return self._dca_failure_finish(
                    s,
                    x_vals,
                    y_vals,
                    note_log_warning=(
                        f"Well {s['UID']}: INSUFFICIENT DATA AFTER FILTERING "
                        f"(original={len(x_vals)}, after_peak={len(filtered_x)}, "
                        f"after_outlier={len(outliered_x)}; need >3)"
                    ),
                    note_print="Insufficient data after filtering, well: " + str(s["UID"]),
                    backup_path_key=DCA_PATH_LEGACY_BACKUP_POST,
                )

        else:
            return self._dca_failure_finish(
                s,
                x_vals,
                y_vals,
                note_print="Insufficient data before filtering, well: " + str(s["UID"]),
                backup_path_key=DCA_PATH_LEGACY_BACKUP_PRE,
            )

        return s

    # Backward-compatible internal alias.
    def _dca_params_legacy(self, s):
        return self._dca_params_default(s)

    def _dca_params_monotone_two_step(self, s):
        """
        Two-step decline: Arps fit on progressively looser windows (strict monotone
        segment, legacy-style post-peak tail with/without outlier filtering, then
        first-positive span), then the default method's L3M adjustment (or short-regime
        EUR match). Uses the same terminal backup semantics as legacy via
        ``_dca_failure_finish`` / ``handle_dca_error``.
        """
        s = self._sort_well_series_by_t_index(s)
        x_vals = np.asarray(s["T_INDEX"], dtype=float)

        if s["MAJOR"] == "OIL":
            y_vals = np.asarray(s["NORMALIZED_OIL"], dtype=float)
        elif s["MAJOR"] == "GAS":
            y_vals = np.asarray(s["NORMALIZED_GAS"], dtype=float)
        elif s["MAJOR"] == "WATER":
            y_vals = np.asarray(s["NORMALIZED_WATER"], dtype=float)
        else:
            y_vals = np.asarray(s["NORMALIZED_GAS"], dtype=float)

        if len(x_vals) <= 3:
            return self._dca_failure_finish(
                s,
                x_vals,
                y_vals,
                note_print="Insufficient data before filtering, well: " + str(s["UID"]),
                backup_path_key=DCA_PATH_MONOTONE_BACKUP_PRE,
            )

        # After a sustained step up, choose fit windows from the latest regime only; a newer
        # step too short to fit is left out and gets that regime's EUR from its tail rate.
        forced = self._forced_window_index(s, x_vals)
        if forced is not None:
            # Minor phase in three-phase mode: the major phase's window start governs.
            regime, short = forced, None
        else:
            regime = self._latest_regime_start(y_vals)
            short = self._short_regime_start(y_vals) if self.short_regime_eur_match else None
        if short is not None and short - regime <= 3:
            short = None
        end = short if short is not None else len(y_vals)
        for path_key, mono_x, mono_y in self._monotone_fit_xy_candidates(
            x_vals[regime:end], y_vals[regime:end]
        ):
            try:
                out = self._monotone_two_step_core(s, x_vals, y_vals, mono_x, mono_y, short=short)
                self._incr_dca_path(path_key)
                return out
            except Exception:
                logger.debug("Monotone fit window %s failed", path_key, exc_info=True)
                continue

        return self._dca_failure_finish(
            s,
            x_vals,
            y_vals,
            note_print="DCA Error: " + str(s["UID"]),
            backup_path_key=DCA_PATH_MONOTONE_BACKUP_EXHAUSTED,
        )

    def dca_params(self, s, fit_method=None):
        """
        Estimate decline parameters for one grouped row ``s``.

        Args:
            s: Row Series from ``groupby`` / ``apply`` with list columns (T_INDEX, NORMALIZED_* , ...).
            fit_method: Override ``self.fit_method`` for this call only. ``None`` uses the instance default.
        """
        method = self.fit_method if fit_method is None else fit_method
        if method in (DCA_FIT_METHOD_DEFAULT, "legacy"):
            return self._dca_params_default(s)
        if method == DCA_FIT_METHOD_MONOTONE_TWO_STEP:
            return self._dca_params_monotone_two_step(s)
        raise ValueError(
            f"Unknown fit_method {method!r}; expected {DCA_FIT_METHOD_DEFAULT!r} or {DCA_FIT_METHOD_MONOTONE_TWO_STEP!r}."
        )

    def vect_generate_params_tc(self,param_df):

        self._force_t0 = True

        param_df['HOLE_DIRECTION'] = "H"
        param_df = param_df[param_df['T_INDEX']<60]
        param_df = param_df.rename(columns={
            'OIL':'NORMALIZED_OIL',
            'GAS':"NORMALIZED_GAS",
            'WATER':'NORMALIZED_WATER',
            'level_1':'UID'
        })
        param_df = param_df.sort_values(['UID', 'T_INDEX'])

        imploded_df = param_df[[
            'UID',
            'MAJOR',
            'HOLE_DIRECTION',
            'T_INDEX',
            'NORMALIZED_OIL',
            'NORMALIZED_GAS',
            'NORMALIZED_WATER'
        ]].groupby(
            ['UID',
            'MAJOR',
            'HOLE_DIRECTION']
        ).agg({
            'T_INDEX': lambda x: x.tolist(),
            'NORMALIZED_OIL': lambda x: x.tolist(),
            'NORMALIZED_GAS': lambda x: x.tolist(),
            'NORMALIZED_WATER': lambda x: x.tolist()
        }).reset_index()

        imploded_df = imploded_df.apply(self.dca_params, axis=1)
        imploded_df = imploded_df[[
            'UID',
            'MAJOR',
            'q0',
            'qi',
            'di',
            'b',
            't0',
            'minor_ratio',
            'water_ratio',
        ]].rename(columns={
            'MAJOR':'major',
        })

        self._force_t0 = False

        return imploded_df



    def vect_generate_params(self):
        self.V_DCA_FAILURES = 0
        self._reset_dca_run_path_counts()
        l_start = time.time()

        norm_df = self._normalized_dataframe.sort_values(['UID', 'T_INDEX'])
        imploded_df = norm_df[[
            'UID',
            'MAJOR',
            'HOLE_DIRECTION',
            'LENGTH_NORM',
            'T_INDEX',
            'NORMALIZED_OIL',
            'NORMALIZED_GAS',
            'NORMALIZED_WATER'
        ]].groupby(
            ['UID',
            'MAJOR',
            'HOLE_DIRECTION',
            'LENGTH_NORM']
        ).agg({
            'T_INDEX': lambda x: x.tolist(),
            'NORMALIZED_OIL': lambda x: x.tolist(),
            'NORMALIZED_GAS': lambda x: x.tolist(),
            'NORMALIZED_WATER': lambda x: x.tolist()
        }).reset_index()

        # Apply DCA parameters calculation with progress tracking
        tqdm.pandas(desc="Processing wells (vectorized mode)")
        # progress_apply is added to pandas at runtime by tqdm.pandas().
        imploded_df = imploded_df.progress_apply(self.dca_params, axis=1)  # pyright: ignore[reportCallIssue]
        attempted = len(imploded_df)
        successful = int(imploded_df["qi"].notna().sum())
        self._raise_if_all_dca_failed(attempted, successful)

        imploded_df = imploded_df[[
            'UID',
            'MAJOR',
            'LENGTH_NORM',
            'q0',
            'qi',
            'di',
            'b',
            't0',
            'minor_ratio',
            'water_ratio',
        ]].rename(columns={
            'MAJOR':'major',
            'LENGTH_NORM':'h_length'
        })

        r_df:pd.DataFrame = pd.DataFrame([])

        for major in ['OIL','GAS']:
            l_df = imploded_df[imploded_df['major']==major].copy()

            if len(l_df)>0:
                if self.outlier_correction:
                    q3, q2, q1 = np.percentile(l_df['minor_ratio'], [75,50 ,25])
                    high_cutoff = self.iqr_limit*(q3-q1)+q3
                    l_df['minor_ratio'] = np.where(
                        l_df['minor_ratio']>high_cutoff,
                        q2,
                        l_df['minor_ratio']
                    )

                    q3, q2, q1 = np.percentile(l_df['water_ratio'], [75,50 ,25])
                    high_cutoff = self.iqr_limit*(q3-q1)+q3
                    l_df['water_ratio'] = np.where(
                        l_df['water_ratio']>high_cutoff,
                        q2,
                        l_df['water_ratio']
                    )

                if r_df.empty:
                    r_df = l_df
                else:
                    r_df = pd.concat([r_df,l_df])

        imploded_df = r_df

        l_duration = time.time() - l_start
        self._print_dca_run_summary(
            "DCA summary (vectorized major-phase mode)",
            attempted,
            successful,
            l_duration,
        )

        self._params_dataframe = imploded_df

    def vect_generate_params_three_phase(self):
        """
        Generate DCA parameters for each non-zero phase independently.
        This method calculates decline parameters for OIL, GAS, and WATER phases
        separately instead of using ratios from the major phase.

        ``three_phase_fit_phases`` limits the phases fit; ``n_jobs`` runs the per-well fits in
        worker processes (same results and run log as a serial run).
        """
        self.V_DCA_FAILURES = 0
        self._reset_dca_run_path_counts()
        l_start = time.time()

        fit_set = None
        if self.three_phase_fit_phases is not None:
            fit_set = {str(p).upper() for p in self.three_phase_fit_phases}
            unknown = fit_set - {'OIL', 'GAS', 'WATER'}
            if unknown:
                raise ValueError(f"three_phase_fit_phases: unknown phase(s) {sorted(unknown)}")

        # One task (a one-row grouped Series) per well and phase to fit, in UID then
        # OIL / GAS / WATER order.
        tasks = []
        for uid, well_data in self._normalized_dataframe.groupby('UID', sort=True):
            well_data = well_data.sort_values('T_INDEX')
            present = [p for p in ('OIL', 'GAS', 'WATER') if well_data[f'NORMALIZED_{p}'].sum() > 0]
            phases_to_analyze = [p for p in present if fit_set is None or p in fit_set]
            if not phases_to_analyze:
                continue

            # The major phase's fit window start (first peak / latest regime) also starts the
            # minor phases' windows.
            major = str(well_data['MAJOR'].iloc[0]).upper() if len(well_data) else ''
            major_start_t = np.nan
            if self.minor_window_from_major and major in ('OIL', 'GAS', 'WATER') \
                    and major in present:
                z_major = well_data[f'NORMALIZED_{major}'].to_numpy(dtype=float)
                major_start_t = float(well_data['T_INDEX'].iloc[self._window_start(z_major)])

            zeros = [0] * len(well_data)
            for phase in phases_to_analyze:
                tasks.append(pd.Series({
                    'UID': uid,
                    'MAJOR': phase,
                    'HOLE_DIRECTION': well_data['HOLE_DIRECTION'].iloc[0],
                    'LENGTH_NORM': well_data['LENGTH_NORM'].iloc[0],
                    'T_INDEX': well_data['T_INDEX'].tolist(),
                    'NORMALIZED_OIL': well_data['NORMALIZED_OIL'].tolist() if phase == 'OIL' else list(zeros),
                    'NORMALIZED_GAS': well_data['NORMALIZED_GAS'].tolist() if phase == 'GAS' else list(zeros),
                    'NORMALIZED_WATER': well_data['NORMALIZED_WATER'].tolist() if phase == 'WATER' else list(zeros),
                    'WINDOW_START_T': major_start_t if phase != major else np.nan,
                }, name=0))

        total_operations = len(tasks)
        progress_bar = tqdm(total=total_operations, desc="Processing wells (three-phase mode)", unit="well-phase")
        results = self._fit_rows(tasks, progress_bar)
        progress_bar.close()

        cols = ['UID', 'MAJOR', 'LENGTH_NORM', 'qi', 'di', 'b', 't0']
        ok = [r for r in results if pd.notna(r.get('qi'))]
        if ok:
            imploded_df = pd.DataFrame([r[cols] for r in ok]).reset_index(drop=True)
            for c in ('qi', 'di', 'b', 't0'):
                imploded_df[c] = pd.to_numeric(imploded_df[c])
            imploded_df = imploded_df.rename(columns={'MAJOR': 'phase', 'LENGTH_NORM': 'h_length'})
            imploded_df['minor_ratio'] = 0.0  # No minor ratio in three-phase mode
            imploded_df['water_ratio'] = 0.0  # No water ratio in three-phase mode
        else:
            imploded_df = pd.DataFrame()

        l_duration = time.time() - l_start
        successful = len(imploded_df)
        self._raise_if_all_dca_failed(total_operations, successful)
        self._print_dca_run_summary(
            "DCA summary (three-phase mode)",
            total_operations,
            successful,
            l_duration,
        )

        self._params_dataframe = imploded_df

    def _fit_rows(self, rows, progress=None):
        """
        ``dca_params`` on each grouped row, in order; in ``n_jobs`` worker processes when
        ``n_jobs`` > 1 (-1 = every CPU).  Worker run-path counts, failure counts and run-log
        text are merged back here in row order, so the result matches a serial run.
        """
        n_jobs = int(self.n_jobs or 1)
        if n_jobs < 0:
            n_jobs = os.cpu_count() or 1
        if n_jobs <= 1 or len(rows) < 2 * n_jobs:      # a handful of rows: not worth the hand-off
            return self._fit_rows_serial(rows, progress)

        blob = pickle.dumps(self._worker_copy())
        key = hashlib.sha1(blob).hexdigest()
        chunk = max(1, len(rows) // (n_jobs * 8))
        try:
            pool = _dca_pool(n_jobs)
            got = list(pool.map(_dca_worker_fit, [(key, blob, r) for r in rows], chunksize=chunk))
        except BrokenProcessPool as exc:
            # A worker died (e.g. out of memory at start-up): fit here instead.
            _dca_pool_shutdown()
            warnings.warn(f"resaid worker processes failed ({exc}); fitting {len(rows)} rows serially.",
                          stacklevel=2)
            logger.warning("resaid worker processes failed (%s); fitting serially", exc)
            return self._fit_rows_serial(rows, progress)
        out = []
        log = self.STAT_FILE
        for res, paths, adjusts, fails, text, caught in got:
            out.append(res)
            # Warnings raised in a worker (e.g. a fallback a fit took) are raised again here.
            for category, message in caught:
                warnings.warn(message, category, stacklevel=2)
            for k, v in paths.items():
                self._dca_path_counts[k] = self._dca_path_counts.get(k, 0) + v
            for k, v in adjusts.items():
                self._legacy_adjust_counts[k] = self._legacy_adjust_counts.get(k, 0) + v
            self.V_DCA_FAILURES += fails
            if text and log is not None:
                log.write(text)
            if progress is not None:
                progress.update(1)
        if log is not None:
            log.flush()
        return out

    def _fit_rows_serial(self, rows, progress=None):
        out = []
        for r in rows:
            out.append(self.dca_params(r))
            if progress is not None:
                progress.update(1)
        return out

    def _worker_copy(self):
        """A picklable copy for worker processes: settings only, no data or open run log."""
        w = copy.copy(self)
        d = vars(w)
        for k, v in list(d.items()):
            if isinstance(v, pd.DataFrame):
                d[k] = pd.DataFrame()
        d['_stat_file'] = None
        d['_owns_stat_file'] = False
        d['_stat_file_disabled'] = True
        d['n_jobs'] = 1
        return w


    def run_DCA(self, _verbose=False):
        """
        Fit decline parameters for every well (or well and phase in three-phase mode).

        Builds the time index, normalizes production, and fits each well with
        ``fit_method``. Results are in ``params_dataframe``; a run summary is written
        to the run log (``STAT_FILE``).

        Args:
            _verbose: Log per-well filtering details and step messages.

        Raises:
            ValueError: If ``dataframe`` or a required column name is unset, a
                configured column is not in the data, or a fit setting is invalid
                (``b_prior`` outside ``min_h_b``..``max_h_b``, ``b_prior_step`` not
                positive, ``b_prior_tolerance`` negative, or an unknown
                ``short_regime_eur_method``).
        """
        self._require_data()
        self._require_fit_settings()
        self.verbose = _verbose
        if self.verbose:
            print('Generating time index.', file=self.STAT_FILE, flush=True)


        self.generate_t_index()

        if self.verbose:
            print('Normalizing production.', file=self.STAT_FILE, flush=True)

        self.normalize_production()

        if self.verbose:
            print('Generating decline parameters.', file=self.STAT_FILE, flush=True)
        #self.generate_params()

        if self.three_phase_mode:
            self.vect_generate_params_three_phase()
        else:
            self.vect_generate_params()

    def add_months(self, start_date, delta_period):
        end_date = start_date + relativedelta(months=delta_period)
        return end_date

    def generate_oneline(self, num_months=DEFAULT_FORECAST_HORIZON_MONTHS, denormalize=False, _verbose=False):
        """
        Build one summary row per well in ``oneline_dataframe``.

        Regenerates the flowstream (running ``run_DCA`` first if needed). Volumes per
        phase (``OIL``, ``GAS``, ``WATER``): ``HIST_<phase>`` is actual production
        through the last actual month, ``PROJ_<phase>`` the projection from the next
        month to the horizon, and ``EUR_<phase>`` their sum. Decline parameter columns
        depend on ``three_phase_mode``.

        Args:
            num_months: Forecast horizon in months.
            denormalize: Scale from the standard lateral length to each well's own.
            _verbose: Passed to ``run_DCA`` if it has to run.
        """
        self.verbose = _verbose

        self.generate_flowstream(num_months=num_months,denormalize=denormalize,actual_dates=False,_verbose=_verbose)

        if self._params_dataframe.empty:
            self.run_DCA(_verbose=_verbose)

        if self.three_phase_mode:
            self._generate_oneline_three_phase(num_months, denormalize, _verbose)
        else:
            self._generate_oneline_original(num_months, denormalize, _verbose)

    ONELINE_VOLUME_COLUMNS = tuple(
        f"{kind}_{phase}" for kind in ("HIST", "PROJ", "EUR") for phase in ("OIL", "GAS", "WATER")
    )

    def _oneline_volumes(self):
        """
        Per-well volumes from the flowstream: ``HIST_*`` (actual production through the
        last actual month), ``PROJ_*`` (projection after it) and ``EUR_*`` (their sum).
        """
        flow = self._require_flowstream().reset_index()
        hist = flow['HISTORICAL'].astype(bool)
        out = pd.DataFrame({'UID': pd.unique(flow['UID'])}).set_index('UID')
        for phase in ('OIL', 'GAS', 'WATER'):
            out[f'HIST_{phase}'] = flow[phase].where(hist, 0.0).groupby(flow['UID']).sum()
            out[f'PROJ_{phase}'] = flow[phase].where(~hist, 0.0).groupby(flow['UID']).sum()
        for phase in ('OIL', 'GAS', 'WATER'):
            out[f'EUR_{phase}'] = out[f'HIST_{phase}'] + out[f'PROJ_{phase}']
        return out[list(self.ONELINE_VOLUME_COLUMNS)].reset_index()

    def _generate_oneline_original(self, num_months, denormalize, _verbose):
        """Original oneline generation using major phase with ratios"""
        # Of note, since you often forget this, the flowstream dataframe inherits the denormalize attribute
        # So the oneline sums will always follow the denormalization settings
        oneline_df = self._oneline_volumes()

        self._dataframe = self._require_data()
        self._dataframe[self._date_col] = pd.to_datetime(self._dataframe[self._date_col])

        min_df = self._dataframe[[self._uid_col,self._date_col]].groupby(by=[self._uid_col]).min().reset_index()
        min_df = min_df.rename(columns={self._uid_col:"UID",self._date_col:"MIN_DATE"})
        min_df = min_df[min_df['MIN_DATE'].notnull()]

        # Drop dates added by an earlier call so a second oneline does not merge them twice.
        self._params_dataframe = self._params_dataframe.drop(
            columns=['MIN_DATE', 'T0_DATE'], errors='ignore'
        ).merge(min_df, left_on='UID', right_on='UID')

        self._params_dataframe = self._params_dataframe.replace([np.inf, -np.inf], np.nan)

        self._params_dataframe = self._params_dataframe.dropna(subset='t0')
        self._require_valid_t0_params(self._params_dataframe)
        self._params_dataframe['T0_DATE'] = self._compute_t0_date_column(self._params_dataframe)

        flow_df = self._params_dataframe[['UID','major','h_length','qi','di','b','T0_DATE','minor_ratio','water_ratio']].copy()

        # Calculate flow_df denormalization_scalar
        if denormalize:
            flow_df['denormalization_scalar'] = np.where(
                flow_df['h_length'] > 1,
                flow_df['h_length'] / self.STANDARD_LENGTH,
                1.0
            )
        else:
            flow_df['denormalization_scalar'] = 1.0

        flow_df = flow_df.rename(columns={
            'major':'MAJOR',
            'b':'B',
            'di':'DE',
            'minor_ratio':'MINOR_RATIO',
            'water_ratio':'WATER_RATIO'
        })
        # Fill na in MINOR_RATIO and WATER_RATIO with 0
        flow_df['MINOR_RATIO'] = flow_df['MINOR_RATIO'].fillna(0)
        flow_df['WATER_RATIO'] = flow_df['WATER_RATIO'].fillna(0)

        flow_df['IPO'] = np.where(
            flow_df['MAJOR'] == "OIL",
            flow_df['qi']*flow_df['denormalization_scalar'],
            flow_df['qi']*flow_df['MINOR_RATIO']*flow_df['denormalization_scalar']
        )

        flow_df['IPG'] = np.where(
            flow_df['MAJOR'] == "GAS",
            flow_df['qi']*flow_df['denormalization_scalar'],
            flow_df['qi']*flow_df['MINOR_RATIO']*flow_df['denormalization_scalar']
        )

        flow_df['WATER'] = flow_df['qi']*flow_df['WATER_RATIO']

        flow_df['ARIES_DE'] = flow_df.apply(lambda row: (1-np.power(((row.DE*12)*row.B+1),(-1/row.B)))*100, axis=1)

        self._oneline = oneline_df.merge(
            flow_df[['UID','MAJOR','IPO','IPG','B','DE','T0_DATE','MINOR_RATIO','WATER_RATIO','ARIES_DE']],
            left_on='UID',
            right_on='UID'
        )

    def _generate_oneline_three_phase(self, num_months, denormalize, _verbose):
        """Three-phase oneline generation with independent decline curves for each phase"""
        # Get flowstream totals by well
        oneline_df = self._oneline_volumes()

        # Get minimum dates for each well
        self._dataframe = self._require_data()
        self._dataframe[self._date_col] = pd.to_datetime(self._dataframe[self._date_col])
        min_df = self._dataframe[[self._uid_col,self._date_col]].groupby(by=[self._uid_col]).min().reset_index()
        min_df = min_df.rename(columns={self._uid_col:"UID",self._date_col:"MIN_DATE"})
        min_df = min_df[min_df['MIN_DATE'].notnull()]

        # Merge with params dataframe
        params_with_dates = self._params_dataframe.merge(min_df, left_on='UID', right_on='UID')
        params_with_dates = params_with_dates.replace([np.inf, -np.inf], np.nan)
        params_with_dates = params_with_dates.dropna(subset='t0')
        self._require_valid_t0_params(params_with_dates)
        params_with_dates['T0_DATE'] = self._compute_t0_date_column(params_with_dates)

        # Create oneline data for each well
        well_summaries = []
        majors = self._require_flowstream()['MAJOR'].groupby(level='UID').first()

        for uid in oneline_df['UID'].unique():
            well_params = params_with_dates[params_with_dates['UID'] == uid]
            well_flow = oneline_df[oneline_df['UID'] == uid].iloc[0]

            # Initialize well summary
            well_summary = {
                'UID': uid,
                'MAJOR': majors.get(uid),
                **{col: well_flow[col] for col in self.ONELINE_VOLUME_COLUMNS},
                'T0_DATE': well_params['T0_DATE'].iloc[0] if len(well_params) > 0 else None
            }

            # Add phase-specific parameters
            for phase in ['OIL', 'GAS', 'WATER']:
                phase_params = well_params[well_params['phase'] == phase]
                if len(phase_params) > 0:
                    param = phase_params.iloc[0]
                    h_length = param['h_length']

                    # Calculate denormalization scalar
                    if denormalize and h_length > 1:
                        denormalization_scalar = h_length / self.STANDARD_LENGTH
                    else:
                        denormalization_scalar = 1.0

                    # Add phase-specific parameters
                    well_summary[f'IP{phase[0]}'] = param['qi'] * denormalization_scalar  # IPO, IPG, IPW
                    well_summary[f'D{phase[0]}'] = param['di']  # DO, DG, DW
                    well_summary[f'B{phase[0]}'] = param['b']   # BO, BG, BW
                    well_summary[f'ARIES_D{phase[0]}'] = (1-np.power(((param['di']*12)*param['b']+1),(-1/param['b'])))*100
                else:
                    # No parameters for this phase
                    well_summary[f'IP{phase[0]}'] = 0.0
                    well_summary[f'D{phase[0]}'] = 0.0
                    well_summary[f'B{phase[0]}'] = 0.0
                    well_summary[f'ARIES_D{phase[0]}'] = 0.0

            well_summaries.append(well_summary)

        # Create the oneline dataframe
        self._oneline = pd.DataFrame(well_summaries)


    def generate_flowstream(self, num_months=DEFAULT_FORECAST_HORIZON_MONTHS, denormalize=False, actual_dates=False, _verbose=False):
        """
        Build each well's monthly volumes over its life in ``flowstream_dataframe``.

        Runs ``run_DCA`` first if needed. Indexed by ``[UID, T_INDEX]``, where ``T_INDEX``
        runs from 1 (the well's first production month) to ``num_months - 1``. Months
        through the last actual month are historical (``HISTORICAL`` True): actual
        production, with 0 for months missing from the data. Later months are the
        projection: the fitted curve from the month after the last actual month on, never
        before the curve's ``t0``. Columns ``MAJOR``, ``OIL``, ``GAS``, ``WATER``,
        ``HISTORICAL`` (and ``P_DATE`` with ``actual_dates``). ``MAJOR`` is the fitted major
        phase in ratio mode; in three-phase mode it is ``phase_col`` when set, otherwise
        from the well's EUR GOR (see ``GAS_CUTOFF``).

        Args:
            num_months: Forecast horizon in months.
            denormalize: Actual volumes and each well's own lateral length; otherwise
                volumes normalized to full months and the standard lateral length.
            actual_dates: Add a ``P_DATE`` column (populated only on history rows).
            _verbose: Passed to ``run_DCA`` if it has to run.
        """
        self.verbose = _verbose

        if self._params_dataframe.empty:
            self.run_DCA(_verbose=_verbose)

        self._flowstream_dataframe = self._build_flowstream(num_months, denormalize, actual_dates)
        self._flowstream_settings = (num_months, bool(denormalize))

    def _history_by_month(self, denormalize, actual_dates=False):
        """
        Actual volumes per well and ``T_INDEX`` (1 = first production month), summed per
        month: raw volumes when ``denormalize``, else normalized ones. Infinite normalized
        values (zero days on) count as 0.
        """
        self._dataframe = self._require_data()
        if denormalize:
            hist = self._dataframe[
                [self._uid_col, 'T_INDEX', self._oil_col, self._gas_col, self._water_col]
            ].rename(columns={
                self._uid_col: 'UID',
                self._oil_col: 'OIL',
                self._gas_col: 'GAS',
                self._water_col: 'WATER',
            })
        else:
            hist = self._normalized_dataframe[[
                'UID', 'T_INDEX', 'NORMALIZED_OIL', 'NORMALIZED_GAS', 'NORMALIZED_WATER',
            ]].rename(columns={
                'NORMALIZED_OIL': 'OIL',
                'NORMALIZED_GAS': 'GAS',
                'NORMALIZED_WATER': 'WATER',
            })
        hist = hist.copy()
        for phase in ('OIL', 'GAS', 'WATER'):
            values = pd.to_numeric(hist[phase], errors='coerce').to_numpy(dtype=float)
            hist[phase] = np.where(np.isfinite(values), values, 0.0)
        # Well-life month 0 is T_INDEX 1.
        hist['T_INDEX'] = pd.to_numeric(hist['T_INDEX']).astype(int) + 1
        agg = {'OIL': 'sum', 'GAS': 'sum', 'WATER': 'sum'}
        if actual_dates:
            hist['P_DATE'] = pd.to_datetime(self._dataframe[self._date_col]).to_numpy()
            agg['P_DATE'] = 'first'
        return hist.groupby(['UID', 'T_INDEX'], as_index=False).agg(agg)

    def _projection(self, t_index, qi, di, b, t0, scalar=1.0):
        """
        Fitted rate at flowstream ``T_INDEX`` values (curve time ``T_INDEX - 1``), 0 before
        ``t0``: the projection does not extend back before the start of its curve.
        """
        x = np.asarray(t_index, dtype=float) - 1.0
        q = np.asarray(self.arps_decline(x, qi, di, b, t0), dtype=float) * scalar
        return np.where((x >= float(t0)) & np.isfinite(q), q, 0.0)

    def _three_phase_majors(self, flow) -> pd.Series:
        """
        Each well's major phase in three-phase mode: from ``phase_col`` when set,
        otherwise from its EUR GOR (history plus projection): GAS above ``GAS_CUTOFF``
        or with no oil, else OIL.
        """
        if self._phase_col is not None:
            return self._normalized_dataframe.groupby('UID')['MAJOR'].first()
        eur = flow.groupby(level='UID')[['OIL', 'GAS']].sum()
        with np.errstate(divide='ignore', invalid='ignore'):
            gor = eur['GAS'] / eur['OIL']
        return pd.Series(
            np.where((eur['OIL'] > 0) & (gor <= self.GAS_CUTOFF), 'OIL', 'GAS'), index=eur.index
        )

    def _build_flowstream(self, num_months, denormalize, actual_dates=False):
        """Historical months followed by the projection; see ``generate_flowstream``."""
        t_grid = np.arange(1, num_months)
        n_t = len(t_grid)
        hist = self._history_by_month(denormalize, actual_dates)
        params = self._params_dataframe
        last_actual = hist.groupby('UID')['T_INDEX'].max()

        def scalar_for(row):
            h_length = row['h_length']
            return h_length / self.STANDARD_LENGTH if denormalize and h_length > 1 else 1.0

        uids = list(pd.unique(params['UID']))
        volumes = {ph: np.zeros((len(uids), n_t)) for ph in ('OIL', 'GAS', 'WATER')}
        majors = {}
        row_of = {uid: i for i, uid in enumerate(uids)}
        for _, row in params.iterrows():
            i = row_of[row['UID']]
            if self.three_phase_mode:
                if row['phase'] in volumes:
                    volumes[row['phase']][i] = self._projection(
                        t_grid, row['qi'], row['di'], row['b'], row['t0'], scalar_for(row)
                    )
            else:
                major_q = self._projection(
                    t_grid, row['qi'], row['di'], row['b'], row['t0'], scalar_for(row)
                )
                minor = 'GAS' if row['major'] == 'OIL' else 'OIL'
                volumes[row['major']][i] = major_q
                volumes[minor][i] = major_q * np.nan_to_num(float(row['minor_ratio']))
                volumes['WATER'][i] = major_q * np.nan_to_num(float(row['water_ratio']))
                majors[row['UID']] = row['major']

        columns = ['MAJOR', 'OIL', 'GAS', 'WATER', 'HISTORICAL']
        if actual_dates:
            columns.append('P_DATE')
        if not uids:
            return pd.DataFrame(columns=['UID', 'T_INDEX'] + columns).set_index(['UID', 'T_INDEX'])

        n_hist = np.array([int(last_actual.get(uid, 0)) for uid in uids])
        is_hist = (t_grid[None, :] <= n_hist[:, None]).ravel()
        index = pd.MultiIndex.from_arrays(
            [np.repeat(np.asarray(uids, dtype=object), n_t), np.tile(t_grid, len(uids))],
            names=['UID', 'T_INDEX'],
        )
        flow = pd.DataFrame(index=index)
        if not self.three_phase_mode:
            flow['MAJOR'] = np.repeat(np.asarray([majors[uid] for uid in uids], dtype=object), n_t)

        # History months: actual volumes (0 for months missing from the data); the
        # projection fills the months after.
        hist = hist.set_index(['UID', 'T_INDEX']).reindex(index)
        for phase in ('OIL', 'GAS', 'WATER'):
            actual = hist[phase].fillna(0.0).to_numpy(dtype=float)
            flow[phase] = np.where(is_hist, actual, volumes[phase].ravel())
        flow['HISTORICAL'] = is_hist
        if self.three_phase_mode:
            majors_3p = self._three_phase_majors(flow).to_dict()
            flow['MAJOR'] = flow.index.get_level_values('UID').map(majors_3p)
        if actual_dates:
            flow['P_DATE'] = hist['P_DATE'].where(is_hist)
        return flow[columns]

    def generate_typecurve(
        self,
        num_months=DEFAULT_FORECAST_HORIZON_MONTHS,
        denormalize=False,
        prob_levels=None,
        _verbose=False,
        return_params=False,
        return_params_flowstream=False,
    ):
        """
        Build probabilistic type curves in ``typecurve``.

        Overlays each well's history on its forecast, then takes per-month quantiles
        (``prob_levels``, default 0.1/0.5/0.9) and the mean across wells. Columns are
        ``(phase, level)``; level 0.1 is the low case (P90 in reserves terms).

        Args:
            num_months: Forecast horizon in months.
            denormalize: Scale from the standard lateral length to each well's own.
            prob_levels: Quantile levels to compute.
            _verbose: Passed to ``run_DCA`` if it has to run.
            return_params: Also fit Arps parameters per phase and level into
                ``tc_params``, with the decline matched to the same quantile of
                per-well EURs (``curve_eur``).
            return_params_flowstream: Also rebuild monthly rates from those
                parameters into ``tc_params_flowstream``.
        """
        if prob_levels is None:
            prob_levels = [.1, .5, .9]
        if self._flowstream_dataframe is None:
            self.generate_flowstream(num_months=num_months, denormalize=denormalize, _verbose=_verbose)
        if self._oneline.empty:
            if self._params_dataframe.empty:
                self.run_DCA(_verbose=_verbose)
            if self.three_phase_mode:
                self._generate_oneline_three_phase(num_months, denormalize, _verbose)
            else:
                self._generate_oneline_original(num_months, denormalize, _verbose)

        if not return_params:
            self.tc_params = pd.DataFrame()
        if not return_params_flowstream:
            self.tc_params_flowstream = pd.DataFrame()

        if self.three_phase_mode:
            self._generate_typecurve_three_phase(
                num_months,
                denormalize,
                prob_levels,
                _verbose,
                return_params,
                return_params_flowstream,
            )
        else:
            self._generate_typecurve_original(
                num_months,
                denormalize,
                prob_levels,
                _verbose,
                return_params,
                return_params_flowstream,
            )

    def _build_typecurve_flowstream(self, denormalize):
        """
        Typecurve input: each well's actual history followed by its projection, on the
        grid of the current ``flowstream_dataframe`` (``T_INDEX=1`` is the first producing
        month). Uses that flowstream when it was built with the same ``denormalize``;
        otherwise builds one without changing ``flowstream_dataframe``.
        """
        flow = self._require_flowstream()
        settings = self._flowstream_settings
        if settings is not None and settings[1] != bool(denormalize):
            flow = self._build_flowstream(settings[0], denormalize)
        return flow.reset_index()[['UID', 'T_INDEX', 'OIL', 'GAS', 'WATER']]

    @staticmethod
    def _tc_model_sum(qi, di, b, t0, t_arr):
        """Type-curve modeled cumulative over provided t-index points."""
        if len(t_arr) == 0:
            return 0.0
        t = np.asarray(t_arr, dtype=float)
        dt = t - float(t0)
        dt = np.where(dt < 0, 0.0, dt)
        b = float(b)
        qi = float(qi)
        di = float(di)
        if abs(b) < 1e-6:
            q = qi * np.exp(-di * dt)
        else:
            den = 1.0 + b * di * dt
            den = np.where(den > 0.0, den, np.nan)
            q = qi * np.power(den, -1.0 / b)
        return float(np.nansum(q))

    @staticmethod
    def _tc_exponential_ramp_prepeak_volume(rate_t0, peak_rate, t_start, t_peak):
        """
        Pre-peak volume assuming an exponential ramp from ``rate_t0`` at ``t_start``
        to ``peak_rate`` at ``t_peak`` (peak month excluded — that starts Arps).

        Discrete monthly rates for ``t`` in ``[t_start, t_peak)``:
        ``q(t) = rate_t0 * (peak_rate / rate_t0) ** ((t - t_start) / (t_peak - t_start))``.
        """
        rate_t0 = float(rate_t0)
        peak_rate = float(peak_rate)
        t_start = float(t_start)
        t_peak = float(t_peak)
        if not (np.isfinite(rate_t0) and np.isfinite(peak_rate) and np.isfinite(t_start) and np.isfinite(t_peak)):
            return 0.0
        if t_peak <= t_start:
            return 0.0
        if rate_t0 <= 0 or peak_rate <= 0:
            return 0.0

        # Integer month indexes covering [t_start, t_peak)
        t_months = np.arange(np.floor(t_start), np.ceil(t_peak), dtype=float)
        t_months = t_months[(t_months >= t_start - 1e-12) & (t_months < t_peak - 1e-12)]
        if len(t_months) == 0:
            return 0.0

        span = t_peak - t_start
        frac = (t_months - t_start) / span
        if np.isclose(rate_t0, peak_rate):
            q = np.full_like(t_months, rate_t0, dtype=float)
        else:
            q = rate_t0 * np.power(peak_rate / rate_t0, frac)
        return float(np.nansum(q))

    @staticmethod
    def _tc_postpeak_eur_target(t_arr, q_arr, rate_t0, peak_rate, t_peak):
        """
        Post-peak EUR target for decline matching:
        ``sum(full curve) - exponential_ramp_prepeak(rate_t0 -> peak_rate)``.
        """
        t_arr = np.asarray(t_arr, dtype=float).reshape(-1)
        q_arr = np.asarray(q_arr, dtype=float).reshape(-1)
        n = min(len(t_arr), len(q_arr))
        if n == 0:
            return 0.0
        t_arr = t_arr[:n]
        q_arr = q_arr[:n]
        total = float(np.nansum(q_arr))
        t_start = float(np.nanmin(t_arr))
        prepeak = decline_curve._tc_exponential_ramp_prepeak_volume(
            rate_t0, peak_rate, t_start, t_peak
        )
        target = total - prepeak
        if not np.isfinite(target) or target <= 0:
            # Fallback: actual post-peak volumes on the curve
            post = q_arr[t_arr >= float(t_peak) - 1e-12]
            target = float(np.nansum(post))
        return max(target, 0.0)

    def _tc_well_eur_targets(self, phase, prob_levels):
        """
        Map probability labels to well-level EUR targets from ``_oneline``.

        Uses positive finite per-well EURs (``EUR_<phase>``: actual history plus
        projection). Includes each entry in ``prob_levels`` plus ``'mean'``.
        """
        targets: dict = {}
        if self._oneline is None or getattr(self._oneline, "empty", True):
            return targets
        column = f"EUR_{phase}"
        if column not in self._oneline.columns:
            return targets

        series = pd.to_numeric(self._oneline[column], errors="coerce")
        series = series[np.isfinite(series) & (series > 0)]
        if series.empty:
            return targets

        for p in prob_levels:
            try:
                targets[p] = float(series.quantile(float(p)))
            except (TypeError, ValueError):
                continue
        targets["mean"] = float(series.mean())
        return targets

    def _tc_match_di_with_solver(self, qi, di_guess, b, t0, t_arr, target_sum, t_max=None):
        """
        Keep ``qi,b,t0`` fixed and use ``decline_solver`` to match EUR-like target by
        solving decline rate (``de``). Falls back to ``di_guess`` when solve is invalid.

        ``t_max`` is the post-peak integration horizon (months). When omitted it is
        derived from ``t_arr`` and fitted ``t0``. Prefer passing the typecurve /
        oneline remaining life so solved EUR aligns with well sums.
        """
        qi = float(qi)
        di_guess = float(di_guess)
        b = float(b)
        target = float(target_sum)
        if not (np.isfinite(qi) and np.isfinite(di_guess) and np.isfinite(b) and np.isfinite(target)):
            return di_guess
        if qi <= 0 or di_guess <= 0 or b <= 0 or target <= 0:
            return di_guess

        t_arr = np.asarray(t_arr, dtype=float).reshape(-1)
        if t_max is not None and np.isfinite(t_max):
            t_max = max(int(t_max), 12)
        elif len(t_arr) == 0:
            return di_guess
        else:
            # Solver integrates from t=0 to t_max with t0=0 semantics.
            t_max = max(int(np.nanmax(t_arr) - float(t0)) + 1, 12)
        Solver = _decline_solver_cls()
        s = Solver(
            qi=qi,
            qf=None,
            de=None,
            dmin=self.MIN_DECLINE_RATE,
            b=b,
            eur=target,
            t_max=t_max,
        )
        _, _, _, de_new, _, _, _ = s.solve()
        de_new = float(de_new)
        if np.isfinite(de_new) and de_new > 0:
            return de_new
        return di_guess

    def _tc_curve_eur_from_params(
        self,
        peak_rate,
        rate_t0,
        peak_t,
        di,
        b,
        num_months,
        t_start=1.0,
    ):
        """
        Total reconstructed EUR for a typecurve parameter row.

        Sum of the same monthly rates emitted by ``tc_params_flowstream``
        (exponential pre-peak ramp plus post-peak ``arps_decline``).
        """
        row = {
            "peak_rate": peak_rate,
            "rate_t0": rate_t0,
            "time_to_peak_months": peak_t,
            "nominal_initial_monthly_decline": di,
            "matched_b_factor": b,
        }
        series = self._tc_params_rate_series(row, num_months, t_start=t_start)
        if series.empty:
            return np.nan
        return float(series.sum())

    def _tc_match_di_for_total_eur(
        self,
        peak_rate,
        rate_t0,
        peak_t,
        di_guess,
        b,
        num_months,
        target_total_eur,
    ):
        """
        Solve ``di`` so the parametric rate-series EUR equals ``target_total_eur``.

        Uses the same monthly rates as ``tc_params_flowstream`` / ``curve_eur``.
        """
        target = float(target_total_eur)
        di_guess = float(di_guess)
        peak_rate = float(peak_rate)
        b = float(b)
        if not (
            np.isfinite(target)
            and target > 0
            and np.isfinite(peak_rate)
            and peak_rate > 0
            and np.isfinite(di_guess)
            and di_guess > 0
            and np.isfinite(b)
            and b > 0
        ):
            return di_guess

        def objective(di):
            eur = self._tc_curve_eur_from_params(
                peak_rate, rate_t0, peak_t, float(di), b, num_months
            )
            if not np.isfinite(eur):
                return 1e20
            return abs(float(eur) - target)

        try:
            res = minimize_scalar(
                objective,
                bounds=(1e-8, 50.0),
                method="bounded",
                options={"maxiter": 250, "xatol": 1e-10},
            )
            di_new = float(res.x)
            if np.isfinite(di_new) and di_new > 0:
                err = objective(di_new)
                if err <= max(1.0, target * 1e-8):
                    return di_new
        except Exception as exc:  # noqa: BLE001 - reported; keeps the fitted decline
            warnings.warn(
                f"Type-curve decline could not be matched to its EUR target ({exc}); "
                "keeping the fitted decline.",
                stacklevel=2,
            )
        return di_guess

    def _attach_tc_params_eur_columns(self, param_df, num_months):
        """Add ``curve_eur`` and ``standard_length`` to a tc_params frame."""
        if param_df.empty:
            return param_df
        param_df = param_df.copy()
        param_df["curve_eur"] = param_df.apply(
            lambda row: self._tc_curve_eur_from_params(
                row["peak_rate"],
                row["rate_t0"],
                row["time_to_peak_months"],
                row["nominal_initial_monthly_decline"],
                row["matched_b_factor"],
                num_months,
            ),
            axis=1,
        )
        param_df["standard_length"] = float(self.STANDARD_LENGTH)
        return param_df

    @staticmethod
    def _tc_exponential_ramp_rate(t, rate_t0, peak_rate, t_start, t_peak):
        """Point rate on exponential pre-peak ramp (peak month uses ``peak_rate``)."""
        t = float(t)
        rate_t0 = float(rate_t0)
        peak_rate = float(peak_rate)
        t_start = float(t_start)
        t_peak = float(t_peak)
        if not (
            np.isfinite(t)
            and np.isfinite(rate_t0)
            and np.isfinite(peak_rate)
            and np.isfinite(t_start)
            and np.isfinite(t_peak)
        ):
            return 0.0
        if rate_t0 <= 0 or peak_rate <= 0:
            return 0.0
        if t >= t_peak - 1e-12:
            return peak_rate
        if t_peak <= t_start or t < t_start - 1e-12:
            return rate_t0 if t >= t_start - 1e-12 else 0.0
        span = t_peak - t_start
        frac = (t - t_start) / span
        if np.isclose(rate_t0, peak_rate):
            return rate_t0
        return float(rate_t0 * np.power(peak_rate / rate_t0, frac))

    def _tc_params_rate_at_t(
        self,
        t,
        peak_rate,
        rate_t0,
        peak_t,
        di,
        b,
        t_start=1.0,
    ):
        """Monthly rate at ``t`` from tc_params ramp + Arps (``qi = peak_rate``)."""
        peak_rate = float(peak_rate)
        di = float(di)
        b = float(b)
        if not (np.isfinite(peak_rate) and peak_rate > 0 and np.isfinite(di) and di > 0 and np.isfinite(b)):
            return 0.0
        peak_t = float(peak_t) if np.isfinite(peak_t) else float(t)
        if float(t) < peak_t - 1e-12:
            rate_t0_val = float(rate_t0) if np.isfinite(rate_t0) else 0.0
            return self._tc_exponential_ramp_rate(t, rate_t0_val, peak_rate, t_start, peak_t)
        q = self.arps_decline(float(t), peak_rate, di, b, peak_t)
        q = float(np.asarray(q, dtype=float).reshape(-1)[0])
        return q if np.isfinite(q) and q > 0 else 0.0

    def _tc_params_rate_series(self, row, num_months, t_start=1.0):
        """Full parametric rate series for one tc_params row."""
        t_range = np.arange(1, int(num_months) + 1, dtype=float)
        peak = float(row["peak_rate"])
        rate_t0 = float(row["rate_t0"])
        peak_t = float(row["time_to_peak_months"])
        di = float(row["nominal_initial_monthly_decline"])
        b = float(row["matched_b_factor"])
        rates = [
            self._tc_params_rate_at_t(t, peak, rate_t0, peak_t, di, b, t_start=t_start)
            for t in t_range
        ]
        return pd.Series(rates, index=t_range)

    def _ratio_mode_major_counts(self):
        """Well counts by major phase for ratio-mode WATER blending."""
        if self._params_dataframe is None or getattr(self._params_dataframe, "empty", True):
            return 1, 1
        if "major" not in self._params_dataframe.columns:
            return 1, 1
        majors = self._params_dataframe["major"].astype(str).str.upper()
        n_oil = int((majors == "OIL").sum())
        n_gas = int((majors == "GAS").sum())
        if n_oil + n_gas == 0:
            return 1, 1
        return n_oil, n_gas

    def _build_tc_params_flowstream(self, tc_params, num_months, three_phase_mode):
        """
        Parametric typecurve flowstream matching ``_typecurve`` MultiIndex layout.

        Index ``T_INDEX`` 1..num_months; columns ``(phase, probability)``.
        """
        if tc_params is None or getattr(tc_params, "empty", True):
            return pd.DataFrame()

        t_index = np.arange(1, int(num_months) + 1, dtype=float)
        probs = tc_params["probability"].unique()
        phases = ["OIL", "GAS", "WATER"]
        series_map = {}

        if three_phase_mode:
            for phase in phases:
                phase_df = tc_params[tc_params["phase"] == phase]
                for prob in probs:
                    rows = phase_df[phase_df["probability"] == prob]
                    if rows.empty:
                        continue
                    series_map[(phase, prob)] = self._tc_params_rate_series(
                        rows.iloc[0], num_months
                    ).values
        else:
            n_oil, n_gas = self._ratio_mode_major_counts()
            denom = float(n_oil + n_gas)
            for prob in probs:
                oil_rows = tc_params[
                    (tc_params["phase"] == "OIL") & (tc_params["probability"] == prob)
                ]
                gas_rows = tc_params[
                    (tc_params["phase"] == "GAS") & (tc_params["probability"] == prob)
                ]
                oil_series = None
                gas_series = None
                if not oil_rows.empty:
                    oil_series = self._tc_params_rate_series(oil_rows.iloc[0], num_months)
                    series_map[("OIL", prob)] = oil_series.values
                if not gas_rows.empty:
                    gas_series = self._tc_params_rate_series(gas_rows.iloc[0], num_months)
                    series_map[("GAS", prob)] = gas_series.values

                water = np.zeros(len(t_index), dtype=float)
                if oil_series is not None:
                    wr = float(oil_rows.iloc[0].get("water_ratio", 0.0) or 0.0)
                    if np.isfinite(wr) and wr > 0:
                        water += n_oil * oil_series.to_numpy(dtype=float) * wr
                if gas_series is not None:
                    wr = float(gas_rows.iloc[0].get("water_ratio", 0.0) or 0.0)
                    if np.isfinite(wr) and wr > 0:
                        water += n_gas * gas_series.to_numpy(dtype=float) * wr
                series_map[("WATER", prob)] = water / denom

        if not series_map:
            return pd.DataFrame()

        out = pd.DataFrame(
            {key: vals for key, vals in series_map.items()},
            index=t_index,
        )
        out.index.name = "T_INDEX"
        out.columns = pd.MultiIndex.from_tuples([tuple(c) for c in out.columns], names=[None, "level_1"])
        return out

    @staticmethod
    def _tc_rate_at_t0_from_curve(t_arr, q_arr, t0=None):
        """
        Empirical rate on a typecurve quantile/mean series at time zero.

        ``rate_t0`` is the actual curve rate at the start of the probability
        series (minimum ``T_INDEX``), not the Arps-fitted ``t0`` and not a
        back-projected ``qi``. ``_force_t0`` only constrains the Arps fit.

        If ``t0`` is provided it is treated as an explicit lookup time (exact
        match or linear interpolation); otherwise the first chronological
        point on the curve is used.
        """
        t_arr = np.asarray(t_arr, dtype=float).reshape(-1)
        q_arr = np.asarray(q_arr, dtype=float).reshape(-1)
        if len(t_arr) == 0 or len(q_arr) == 0:
            return np.nan
        n = min(len(t_arr), len(q_arr))
        t_arr = t_arr[:n]
        q_arr = q_arr[:n]
        valid = np.isfinite(t_arr) & np.isfinite(q_arr)
        t_arr = t_arr[valid]
        q_arr = q_arr[valid]
        if len(t_arr) == 0:
            return np.nan
        order = np.argsort(t_arr)
        t_sorted = t_arr[order]
        q_sorted = q_arr[order]
        if t0 is None or (isinstance(t0, float) and not np.isfinite(t0)):
            return float(q_sorted[0])
        t0 = float(t0)
        exact = np.isclose(t_sorted, t0)
        if np.any(exact):
            return float(q_sorted[exact][0])
        if t0 < t_sorted[0] or t0 > t_sorted[-1]:
            return np.nan
        return float(np.interp(t0, t_sorted, q_sorted))

    @staticmethod
    def _tc_decline_metrics(di, b):
        """Return nominal/tangent/secant decline metrics from monthly nominal di."""
        di = float(di)
        b = float(b)
        nom_month = di
        nom_annual = di * 12.0
        tan_eff = 100.0 * (1.0 - np.exp(-nom_annual))
        if abs(b) < 1e-6:
            sec_eff = tan_eff
        else:
            sec_eff = (1.0 - np.power((nom_annual * b + 1.0), (-1.0 / b))) * 100.0
        return nom_month, nom_annual, tan_eff, sec_eff

    def _generate_typecurve_original(
        self,
        num_months,
        denormalize,
        prob_levels,
        _verbose,
        return_params,
        return_params_flowstream=False,
    ):
        """Original typecurve generation using major phase with ratios"""
        tc_flow = self._build_typecurve_flowstream(denormalize)

        if self.debug_on:
            tc_flow.to_csv('outputs/test_quantiles.csv')

        # Ensure T_INDEX is a column before grouping (it may be an index)
        return_df = (
            tc_flow[['T_INDEX','OIL','GAS','WATER']]
                .groupby('T_INDEX')
                .quantile(prob_levels)
                .reset_index()
        )
        avg_df = (
            tc_flow[['T_INDEX','OIL','GAS','WATER']]
                .groupby('T_INDEX')
                .mean()
                .reset_index()
        )
        avg_df['level_1'] = 'mean'
        return_df = pd.concat([return_df,avg_df])

        need_params = return_params or return_params_flowstream
        r_df = pd.DataFrame()
        if need_params:
            for major in ['OIL','GAS']:
                l_df = return_df.copy()
                l_df['MAJOR'] = major
                param_df = self.vect_generate_params_tc(l_df)
                param_df['rate_t0'] = np.nan
                param_df['peak_rate'] = np.nan
                param_df['time_to_peak_months'] = np.nan
                nom = param_df.apply(lambda x: self._tc_decline_metrics(x.di, x.b), axis=1)
                param_df['nominal_initial_monthly_decline'] = [x[0] for x in nom]
                param_df['nominal_annual_decline'] = [x[1] for x in nom]
                param_df['tangent_effective_decline_pct'] = [x[2] for x in nom]
                param_df['secant_effective_decline_pct'] = [x[3] for x in nom]
                param_df['phase'] = major
                param_df['probability'] = param_df['UID']
                # Match well EUR quantile by adjusting di; qi fixed at peak_rate.
                try:
                    if 'qi' in param_df.columns and 'di' in param_df.columns and 'b' in param_df.columns and 't0' in param_df.columns and 'UID' in param_df.columns:
                        well_eur_targets = self._tc_well_eur_targets(major, prob_levels)
                        adjusted_di = []
                        q_time0 = []
                        q_peak = []
                        t_peak = []
                        p_list = []
                        for _, prow in param_df.iterrows():
                            prob = prow['UID']
                            di = float(prow['di'])
                            b = float(prow['b'])
                            p_arr = np.asarray(l_df[l_df['level_1'] == prob][major].values, dtype=float)
                            t_arr = np.asarray(l_df[l_df['level_1'] == prob]['T_INDEX'].values, dtype=float)
                            # Time-zero rate on the probability curve (not fitted Arps t0).
                            rate_t0_val = self._tc_rate_at_t0_from_curve(t_arr, p_arr)
                            q_time0.append(rate_t0_val)
                            di_new = di
                            if len(p_arr) > 0:
                                i_peak = int(np.nanargmax(p_arr))
                                peak_val = float(p_arr[i_peak])
                                peak_t = float(t_arr[i_peak]) if len(t_arr) > i_peak else np.nan
                                q_peak.append(peak_val)
                                t_peak.append(peak_t)
                                well_eur = well_eur_targets.get(prob, np.nan)
                                if not np.isfinite(well_eur):
                                    # Float key tolerance for quantile labels
                                    try:
                                        well_eur = well_eur_targets.get(float(prob), np.nan)
                                    except (TypeError, ValueError):
                                        well_eur = np.nan
                                if (
                                    np.isfinite(well_eur)
                                    and well_eur > 0
                                    and np.isfinite(peak_val)
                                    and peak_val > 0
                                ):
                                    di_new = self._tc_match_di_for_total_eur(
                                        peak_val,
                                        rate_t0_val,
                                        peak_t,
                                        di,
                                        b,
                                        num_months,
                                        well_eur,
                                    )
                            else:
                                q_peak.append(np.nan)
                                t_peak.append(np.nan)
                            adjusted_di.append(di_new)
                            p_list.append(prob)
                        param_df['di'] = adjusted_di
                        param_df['rate_t0'] = q_time0
                        param_df['peak_rate'] = q_peak
                        param_df['time_to_peak_months'] = t_peak
                        nom = param_df.apply(lambda x: self._tc_decline_metrics(x.di, x.b), axis=1)
                        param_df['nominal_initial_monthly_decline'] = [x[0] for x in nom]
                        param_df['nominal_annual_decline'] = [x[1] for x in nom]
                        param_df['tangent_effective_decline_pct'] = [x[2] for x in nom]
                        param_df['secant_effective_decline_pct'] = [x[3] for x in nom]
                        param_df['phase'] = major
                        param_df['probability'] = p_list
                except Exception:
                    logger.warning(
                        "Typecurve EUR match failed for phase %s; using fitted declines",
                        major,
                        exc_info=True,
                    )
                param_df = param_df[[
                    'rate_t0',
                    'peak_rate',
                    'time_to_peak_months',
                    'b',
                    'nominal_initial_monthly_decline',
                    'nominal_annual_decline',
                    'tangent_effective_decline_pct',
                    'secant_effective_decline_pct',
                    'phase',
                    'probability',
                    'minor_ratio',
                    'water_ratio',
                ]].rename(columns={
                    'b': 'matched_b_factor',
                })
                param_df = self._attach_tc_params_eur_columns(param_df, num_months)
                if r_df.empty:
                    r_df = param_df
                else:
                    r_df = pd.concat([r_df,param_df])
            if return_params:
                self.tc_params = r_df
            if return_params_flowstream:
                self.tc_params_flowstream = self._build_tc_params_flowstream(
                    r_df, num_months, three_phase_mode=False
                )

        return_df = return_df.pivot(
                index=['T_INDEX'],
                columns='level_1',
                values=['OIL','GAS','WATER']
            )

        self._typecurve = return_df

    def _generate_typecurve_three_phase(
        self,
        num_months,
        denormalize,
        prob_levels,
        _verbose,
        return_params,
        return_params_flowstream=False,
    ):
        """Three-phase typecurve generation with independent decline curves for each phase"""
        tc_flow = self._build_typecurve_flowstream(denormalize)

        if self.debug_on:
            tc_flow.to_csv('outputs/test_quantiles.csv')

        # Calculate quantiles and mean for each phase independently
        # Ensure T_INDEX is a column before grouping (it may be an index)
        return_df = (
            tc_flow[['T_INDEX','OIL','GAS','WATER']]
                .groupby('T_INDEX')
                .quantile(prob_levels)
                .reset_index()
        )
        avg_df = (
            tc_flow[['T_INDEX','OIL','GAS','WATER']]
                .groupby('T_INDEX')
                .mean()
                .reset_index()
        )
        avg_df['level_1'] = 'mean'
        return_df = pd.concat([return_df,avg_df])

        need_params = return_params or return_params_flowstream
        r_df = pd.DataFrame()
        if need_params:
            r_df = pd.DataFrame([])
            # In three-phase mode, we have independent parameters for each phase
            for phase in ['OIL','GAS','WATER']:
                l_df = return_df.copy()
                l_df['PHASE'] = phase
                param_df = self.vect_generate_params_tc_three_phase(l_df, phase)
                if len(param_df) > 0:
                    param_df['rate_t0'] = np.nan
                    param_df['peak_rate'] = np.nan
                    param_df['time_to_peak_months'] = np.nan
                    nom = param_df.apply(lambda x: self._tc_decline_metrics(x.di, x.b), axis=1)
                    param_df['nominal_initial_monthly_decline'] = [x[0] for x in nom]
                    param_df['nominal_annual_decline'] = [x[1] for x in nom]
                    param_df['tangent_effective_decline_pct'] = [x[2] for x in nom]
                    param_df['secant_effective_decline_pct'] = [x[3] for x in nom]
                    param_df['phase'] = phase
                    param_df['probability'] = param_df['UID']
                    # Match well EUR quantile by adjusting di; qi fixed at peak_rate.
                    try:
                        if {'qi','di','b','t0','UID'}.issubset(param_df.columns):
                            well_eur_targets = self._tc_well_eur_targets(phase, prob_levels)
                            adjusted_di = []
                            q_time0 = []
                            q_peak = []
                            t_peak = []
                            p_list = []
                            for _, prow in param_df.iterrows():
                                prob = prow['UID']
                                di = float(prow['di'])
                                b = float(prow['b'])
                                p_arr = np.asarray(l_df[l_df['level_1'] == prob][phase].values, dtype=float)
                                t_arr = np.asarray(l_df[l_df['level_1'] == prob]['T_INDEX'].values, dtype=float)
                                # Time-zero rate on the probability curve (not fitted Arps t0).
                                rate_t0_val = self._tc_rate_at_t0_from_curve(t_arr, p_arr)
                                q_time0.append(rate_t0_val)
                                di_new = di
                                if len(p_arr) > 0:
                                    i_peak = int(np.nanargmax(p_arr))
                                    peak_val = float(p_arr[i_peak])
                                    peak_t = float(t_arr[i_peak]) if len(t_arr) > i_peak else np.nan
                                    q_peak.append(peak_val)
                                    t_peak.append(peak_t)
                                    well_eur = well_eur_targets.get(prob, np.nan)
                                    if not np.isfinite(well_eur):
                                        try:
                                            well_eur = well_eur_targets.get(float(prob), np.nan)
                                        except (TypeError, ValueError):
                                            well_eur = np.nan
                                    if (
                                        np.isfinite(well_eur)
                                        and well_eur > 0
                                        and np.isfinite(peak_val)
                                        and peak_val > 0
                                    ):
                                        di_new = self._tc_match_di_for_total_eur(
                                            peak_val,
                                            rate_t0_val,
                                            peak_t,
                                            di,
                                            b,
                                            num_months,
                                            well_eur,
                                        )
                                else:
                                    q_peak.append(np.nan)
                                    t_peak.append(np.nan)
                                adjusted_di.append(di_new)
                                p_list.append(prob)
                            param_df['di'] = adjusted_di
                            param_df['rate_t0'] = q_time0
                            param_df['peak_rate'] = q_peak
                            param_df['time_to_peak_months'] = t_peak
                            nom = param_df.apply(lambda x: self._tc_decline_metrics(x.di, x.b), axis=1)
                            param_df['nominal_initial_monthly_decline'] = [x[0] for x in nom]
                            param_df['nominal_annual_decline'] = [x[1] for x in nom]
                            param_df['tangent_effective_decline_pct'] = [x[2] for x in nom]
                            param_df['secant_effective_decline_pct'] = [x[3] for x in nom]
                            param_df['phase'] = phase
                            param_df['probability'] = p_list
                    except Exception:
                        logger.warning(
                            "Typecurve EUR match failed for phase %s; using fitted declines",
                            phase,
                            exc_info=True,
                        )
                    param_df = param_df[[
                        'rate_t0',
                        'peak_rate',
                        'time_to_peak_months',
                        'b',
                        'nominal_initial_monthly_decline',
                        'nominal_annual_decline',
                        'tangent_effective_decline_pct',
                        'secant_effective_decline_pct',
                        'phase',
                        'probability',
                    ]].rename(columns={
                        'b': 'matched_b_factor',
                    })
                    param_df = self._attach_tc_params_eur_columns(param_df, num_months)
                    if r_df.empty:
                        r_df = param_df
                    else:
                        r_df = pd.concat([r_df,param_df])
            if return_params:
                self.tc_params = r_df
            if return_params_flowstream:
                self.tc_params_flowstream = self._build_tc_params_flowstream(
                    r_df, num_months, three_phase_mode=True
                )

        return_df = return_df.pivot(
                index=['T_INDEX'],
                columns='level_1',
                values=['OIL','GAS','WATER']
            )

        self._typecurve = return_df

    def vect_generate_params_tc_three_phase(self, param_df, phase):
        """Generate parameters for typecurve in three-phase mode"""
        self._force_t0 = True

        param_df['HOLE_DIRECTION'] = "H"
        param_df = param_df[param_df['T_INDEX']<60]
        param_df = param_df.rename(columns={
            'OIL':'NORMALIZED_OIL',
            'GAS':"NORMALIZED_GAS",
            'WATER':'NORMALIZED_WATER',
            'level_1':'UID'
        })
        param_df = param_df.sort_values(['UID', 'T_INDEX'])

        # Create a temporary dataframe for this phase
        temp_df = param_df[[
            'UID',
            'HOLE_DIRECTION',
            'T_INDEX',
            f'NORMALIZED_{phase}'
        ]].copy()

        # Add a MAJOR column for this phase
        temp_df['MAJOR'] = phase

        # Add dummy columns for other phases (set to 0)
        for other_phase in ['OIL', 'GAS', 'WATER']:
            if other_phase != phase:
                temp_df[f'NORMALIZED_{other_phase}'] = 0

        imploded_df = temp_df.groupby([
            'UID',
            'MAJOR',
            'HOLE_DIRECTION'
        ]).agg({
            'T_INDEX': lambda x: x.tolist(),
            'NORMALIZED_OIL': lambda x: x.tolist(),
            'NORMALIZED_GAS': lambda x: x.tolist(),
            'NORMALIZED_WATER': lambda x: x.tolist()
        }).reset_index()

        imploded_df = imploded_df.apply(self.dca_params, axis=1)

        imploded_df = imploded_df[[
            'UID',
            'MAJOR',
            'q0',
            'qi',
            'di',
            'b',
            't0'
        ]].rename(columns={
            'MAJOR':'phase'
        })

        self._force_t0 = False

        return imploded_df

    @staticmethod
    def _arps_rate_from_tau(qi, di, b, tau):
        """Arps rate at elapsed months ``tau = t - t0``."""
        qi = float(qi)
        di = float(di)
        b = float(b)
        tau = float(tau)
        if not np.isfinite(qi) or not np.isfinite(di) or not np.isfinite(b):
            return np.nan
        if qi <= 0 or di <= 0 or b <= 0:
            return np.nan
        den = 1.0 + b * di * tau
        if den <= 0:
            return np.nan
        return float(qi / np.power(den, 1.0 / b))

    @staticmethod
    def _phase_base_qi_from_row(row):
        """Best available base qi for export rows by phase (with ratio fallbacks)."""
        phase = str(row.get("MAJOR", "")).upper()
        if phase == "OIL":
            return float(row.get("IPO", 0.0))
        if phase == "GAS":
            q = float(row.get("IPG", 0.0))
            if q > 0:
                return q
            oil_q = float(row.get("IPO", 0.0))
            return oil_q * float(row.get("MINOR_RATIO", 0.0))
        if phase == "WATER":
            q = float(row.get("IPW", 0.0))
            if q > 0:
                return q
            oil_q = float(row.get("IPO", 0.0))
            return oil_q * float(row.get("WATER_RATIO", 0.0))
        return 0.0

    @staticmethod
    def _export_start(l3m_start):
        """
        Export START: the last actual month (``L3M_START``).  The fitted curve passes through
        the last-three-month average at the midpoint of those months, so the rate at START is
        the curve one month past that midpoint.
        """
        return pd.to_datetime(l3m_start)

    def _phase_rate_at_tau(self, qi, di, b, tau, l3m=None):
        """
        Fitted rate at elapsed months ``tau`` for one phase (``arps_decline``, terminal decline
        included).  A phase whose last three months are all zero (``l3m`` <= 0) is shut in: 0.
        """
        qi, di, b, tau = float(qi), float(di), float(b), float(tau)
        if l3m is not None and not (np.isfinite(float(l3m)) and float(l3m) > 0):
            return 0.0
        if not (np.isfinite(qi) and qi > 0 and np.isfinite(di) and np.isfinite(b) and np.isfinite(tau)):
            return 0.0
        return float(self.arps_decline(tau, qi, di, b, 0.0))

    def _export_rate_at_tau(self, row, tau):
        """
        Forecast rate at elapsed months tau from fitted parameters (``arps_decline``, so
        exponential curves and the terminal decline are honored).
        """
        qi0 = self._phase_base_qi_from_row(row)
        de = float(row.get("DE", 0.0))
        b = float(row.get("B", 0.0))
        if not (np.isfinite(qi0) and qi0 > 0 and np.isfinite(de) and np.isfinite(b) and np.isfinite(float(tau))):
            return max(qi0, 0.0) if np.isfinite(qi0) else 0.0
        q = float(self.arps_decline(float(tau), qi0, de, b, 0.0))
        return q if np.isfinite(q) and q >= 0 else max(qi0, 0.0)

    def _adjust_default_fit_to_recent_l3m(self, qi, di, b, t0, x_vals, y_vals, t_ref=None):
        """
        Adjust default-fit ``(qi, di)`` to recent production behavior at fixed ``(b, t0)``.

        The L3M actual (mean of the last three finite months, zero months included) is placed at
        the mean time of those three months, ``t_mid``, not at the last month.

        Rules:
        - L3M actual <= fitted q at t_mid: bulk shift (scale qi only).
        - L3M actual > fitted q at t_mid and b < 0.1: bulk shift.
        - L3M actual > fitted q at t_mid and b >= 0.1:
          solve qi/di so q(t_mid)=L3M actual and q(2*t_mid - t_ref)=base q at same t, i.e. the
          curve rejoins the fit as far after t_mid as t_mid is after ``t_ref``.

        ``t_ref`` is the start of the fit window (defaults to ``t0``). Anchoring the rejoin point
        to the data rather than the fitted ``t0`` keeps it fixed when equally good fits place
        ``t0`` differently.
        """
        qi0 = float(qi)
        di0 = float(di)
        b0 = float(b)
        t0 = float(t0)
        x = np.asarray(x_vals, dtype=float).reshape(-1)
        y = np.asarray(y_vals, dtype=float).reshape(-1)

        if len(x) == 0 or len(y) == 0:
            return qi0, di0
        if not (np.isfinite(qi0) and np.isfinite(di0) and np.isfinite(b0) and np.isfinite(t0)):
            return qi0, di0
        if qi0 <= 0 or di0 <= 0 or b0 <= 0:
            return qi0, di0

        finite = np.isfinite(y) & np.isfinite(x)
        tail = y[finite][-3:]
        if len(tail) == 0:
            return qi0, di0
        q_actual = float(np.mean(tail))
        if not np.isfinite(q_actual) or q_actual <= 0:
            return qi0, di0

        # The average of the last three months belongs at their midpoint.
        tau1 = float(np.mean(x[finite][-3:]) - t0)
        if not np.isfinite(tau1) or tau1 <= 0:
            return qi0, di0
        q_forecast_tau1 = self._arps_rate_from_tau(qi0, di0, b0, tau1)
        if not np.isfinite(q_forecast_tau1) or q_forecast_tau1 <= 0:
            return qi0, di0

        # Bulk-shift path: preserve decline shape, scale qi to hit L3M target now.
        scale = q_actual / q_forecast_tau1
        qi_bulk = qi0 * scale if np.isfinite(scale) and scale > 0 else qi0
        di_bulk = di0

        if q_actual <= q_forecast_tau1:
            self._incr_legacy_adjustment(DCA_LEGACY_ADJ_BULK_DOWNSIDE)
            return float(qi_bulk), float(di_bulk)
        if b0 < 0.1:
            self._incr_legacy_adjustment(DCA_LEGACY_ADJ_BULK_LOW_B)
            return float(qi_bulk), float(di_bulk)

        t_ref = t0 if t_ref is None or not np.isfinite(t_ref) else float(t_ref)
        t_mid = tau1 + t0
        tau2 = 2.0 * t_mid - t_ref - t0
        if tau2 <= tau1:  # window starts at or after the L3M midpoint
            tau2 = 2.0 * tau1
        q_base_tau2 = self._arps_rate_from_tau(qi0, di0, b0, tau2)
        if not np.isfinite(q_base_tau2) or q_base_tau2 <= 0:
            self._incr_legacy_adjustment(DCA_LEGACY_ADJ_BULK_FALLBACK)
            return float(qi_bulk), float(di_bulk)

        ratio = q_actual / q_base_tau2
        if not np.isfinite(ratio) or ratio <= 0:
            self._incr_legacy_adjustment(DCA_LEGACY_ADJ_BULK_FALLBACK)
            return float(qi_bulk), float(di_bulk)
        # Let R = (q(tau1)/q(tau2))^b.
        # Then R = (1 + b*di*tau2) / (1 + b*di*tau1), so:
        # di = (1 - R) / (b * (R*tau1 - tau2)).
        R = np.power(ratio, b0)
        num = 1.0 - R
        den = b0 * (R * tau1 - tau2)
        if not np.isfinite(den) or abs(den) <= 1e-12:
            self._incr_legacy_adjustment(DCA_LEGACY_ADJ_BULK_FALLBACK)
            return float(qi_bulk), float(di_bulk)

        di1 = num / den
        den_tau1 = 1.0 + b0 * di1 * tau1
        if not np.isfinite(di1) or di1 <= 0 or den_tau1 <= 0:
            self._incr_legacy_adjustment(DCA_LEGACY_ADJ_BULK_FALLBACK)
            return float(qi_bulk), float(di_bulk)

        qi1 = q_actual * np.power(den_tau1, 1.0 / b0)
        if not np.isfinite(qi1) or qi1 <= 0:
            self._incr_legacy_adjustment(DCA_LEGACY_ADJ_BULK_FALLBACK)
            return float(qi_bulk), float(di_bulk)
        self._incr_legacy_adjustment(DCA_LEGACY_ADJ_SOLVED_UPSIDE)
        return float(qi1), float(di1)

    # Backward-compatible internal alias.
    def _adjust_legacy_fit_to_recent_l3m(self, qi, di, b, t0, x_vals, y_vals):
        return self._adjust_default_fit_to_recent_l3m(qi, di, b, t0, x_vals, y_vals)

    def qi_overwrite(self):
        """
        Calculate 3-month average production rates for initial rate estimation.

        This function calculates the average production rates over the last 3 months
        for each well, which can be used to overwrite or validate initial rates.
        Uses the production data already loaded into the decline_curve object.

        Returns:
            DataFrame: Contains UID, L3M_OIL, L3M_GAS, L3M_WATER (mean raw volumes of
            each well's last 3 rows) and L3M_START (its latest production date)
        """
        self._dataframe = self._require_data()

        # Sort by well and date (descending)
        production_df = self._dataframe.sort_values(
            by=[cast(str, self._uid_col), cast(str, self._date_col)], ascending=[True, False]
        )

        # Group by well and take the first 3 rows for each group
        top_three_dates = production_df.groupby(self._uid_col).head(3).reset_index()

        # Calculate the average value for each well
        result = top_three_dates[[self._uid_col, self._oil_col, self._gas_col, self._water_col, self._date_col]].groupby(self._uid_col).agg({
            self._oil_col: 'mean',
            self._gas_col: 'mean',
            self._water_col: 'mean',
            self._date_col: 'max'
        }).reset_index()

        result = result.rename(columns={
            self._uid_col: 'UID',
            self._oil_col: 'L3M_OIL',
            self._gas_col: 'L3M_GAS',
            self._water_col: 'L3M_WATER',
            self._date_col: 'L3M_START'
        })

        return result

    def aries_eco_gen(self, oneline_df=None, file_path="outputs/eco_output.txt", scenario="RSC425", dmin=6, write_water=False):
        """
        Generate ARIES-compatible economic forecast file.

        This function creates a text file in ARIES format containing production forecasts
        for economic analysis in the ARIES software.

        Args:
            oneline_df: Oneline results dataframe (uses self._oneline if None)
            file_path: Output file path
            scenario: Scenario name for ARIES
            dmin: Terminal (minimum) decline, % per year
            write_water: Whether to include water production
        """
        if oneline_df is None:
            if self._oneline.empty:
                raise ValueError("No oneline data available. Run generate_oneline() first.")
            oneline_df = self._oneline.copy()

        oneline_df = oneline_df.fillna(0)

        # Ensure required columns exist and add defaults for missing ones
        # Use T0_DATE if available, otherwise T0, otherwise default
        if 'T0_DATE' in oneline_df.columns:
            oneline_df['T0'] = oneline_df['T0_DATE']
        elif 'T0' not in oneline_df.columns:
            oneline_df['T0'] = pd.Timestamp('2020-01-01')
        if 'DE' not in oneline_df.columns:
            oneline_df['DE'] = 0.1
        if 'B' not in oneline_df.columns:
            oneline_df['B'] = 1.0
        if 'MINOR_RATIO' not in oneline_df.columns:
            oneline_df['MINOR_RATIO'] = 0.0
        if 'WATER_RATIO' not in oneline_df.columns:
            oneline_df['WATER_RATIO'] = 0.0
        if 'L3M_START' not in oneline_df.columns:
            oneline_df['L3M_START'] = pd.Timestamp('2023-12-01')
        if 'L3M_OIL' not in oneline_df.columns:
            oneline_df['L3M_OIL'] = 0.0
        if 'L3M_GAS' not in oneline_df.columns:
            oneline_df['L3M_GAS'] = 0.0

        # Calculate revised parameters at START, the last actual month.
        oneline_df['T0'] = pd.to_datetime(oneline_df['T0'])
        oneline_df['L3M_START'] = pd.to_datetime(oneline_df['L3M_START'])
        oneline_df['START'] = self._export_start(oneline_df['L3M_START'])
        oneline_df['revised_dt'] = self.month_diff(oneline_df['START'], oneline_df['T0'])
        oneline_df['revised_ai'] = oneline_df.apply(lambda x: x['DE']/(1+x['B']*x['DE']*x['revised_dt']), axis=1)
        oneline_df['revised_aries_de'] = oneline_df.apply(lambda x: (1-np.power(((x['revised_ai']*12)*x['B']+1),(-1/x['B'])))*100, axis=1)
        oneline_df['forecast_major_rate'] = oneline_df.apply(
            lambda r: self._export_rate_at_tau(r, r['revised_dt']), axis=1
        )

        # Create output directory if it doesn't exist
        import os
        output_dir = os.path.dirname(file_path)
        if output_dir:  # Only create directory if there is a path
            os.makedirs(output_dir, exist_ok=True)

        with open(file_path, "w") as file:
            for index, row in oneline_df.iterrows():
                # Handle both standard mode (MAJOR column) and three-phase mode (phase column)
                major_phase = row.get('MAJOR', row.get('phase', None))
                if major_phase in ['OIL','GAS'] and row['L3M_START'].year > 2020:
                    propnum = str(row['UID']).ljust(93)
                    production = " PRODUCTION".ljust(93)
                    start = "  START".ljust(13) + row['START'].strftime('%m/%Y')
                    start_padding = " " * (93 - len(start) - len(scenario))
                    start_line = start+start_padding+scenario

                    if major_phase == 'OIL':
                        major_val = round(row['forecast_major_rate'],0)
                        major_units = "B/M"
                        minor = "  GAS/OIL".ljust(13) + f"{round(row['MINOR_RATIO'],3)} X M/B TO LIFE LIN TIME"
                        water = "  WTR/OIL".ljust(13) + f"{round(row['WATER_RATIO'],3)} X B/B TO LIFE LIN TIME"
                    else:
                        major_val = round(row['forecast_major_rate'],0)
                        major_units = "M/M"
                        minor = "  OIL/GAS".ljust(13) + f"{round(row['MINOR_RATIO'],3)} X B/M TO LIFE LIN TIME"
                        water = "  WTR/GAS".ljust(13) + f"{round(row['WATER_RATIO'],3)} X B/M TO LIFE LIN TIME"

                    # Determine major line based on conditions
                    if row['B']>.01 and row['revised_aries_de'] > dmin and major_val>0:
                        major = f"  {major_phase} ".ljust(13)+f"{major_val} X {major_units} {dmin} EXP B/{round(row['B'],2)} {round(row['revised_aries_de'],2)}"
                        major_padding = " " * (93 - len(major) - len(scenario))
                        major_line = major+major_padding+scenario
                        major_cnt = '  "'.ljust(13)+f"X X {major_units} 99 YRS EXP {dmin}"
                        major_cnt_padding = " " * (93 - len(major_cnt) - len(scenario))
                        major_cnt_line = major_cnt+major_cnt_padding+scenario

                    elif major_val>0 and row['revised_aries_de'] > dmin:
                        major = f"  {major_phase} ".ljust(13)+f"{major_val} X {major_units} 99 YRS EXP {round(row['revised_aries_de'],2)}"
                        major_padding = " " * (93 - len(major) - len(scenario))
                        major_line = major+major_padding+scenario
                        major_cnt_line = None

                    elif major_val > 0:
                        major = f"  {major_phase} ".ljust(13)+f"{major_val} X {major_units} 99 YRS EXP {dmin}"
                        major_padding = " " * (93 - len(major) - len(scenario))
                        major_line = major+major_padding+scenario
                        major_cnt_line = None

                    else:
                        major = f"  {major_phase} ".ljust(13)+f"{major_val} X {major_units} 1 YRS FLAT 0"
                        major_padding = " " * (93 - len(major) - len(scenario))
                        major_line = major+major_padding+scenario
                        major_cnt_line = None

                    minor_padding = " " * (93 - len(minor) - len(scenario))
                    minor_line = minor+minor_padding+scenario

                    water_padding = " " * (93 - len(water) - len(scenario))
                    water_line = water+water_padding+scenario

                    file.write(propnum + "\n")
                    file.write(production + "\n")
                    file.write(start_line + "\n")
                    file.write(major_line + "\n")
                    if major_cnt_line:
                        file.write(major_cnt_line + "\n")
                    file.write(minor_line + "\n")
                    if write_water:
                        file.write(water_line + "\n")

    def aries_eco_gen_three_phase(self, oneline_df=None, file_path="outputs/eco_output.txt", scenario="RSC425", dmin=6, write_water=False):
        """
        Generate ARIES-compatible economic forecast file for three-phase mode.

        This function creates a text file in ARIES format containing production forecasts
        for all three phases (OIL, GAS, WATER) with independent decline curves.

        Args:
            oneline_df: Oneline results dataframe with phase-specific columns
            file_path: Output file path
            scenario: Scenario name for ARIES
            dmin: Terminal (minimum) decline, % per year
            write_water: Whether to include water production
        """
        if oneline_df is None:
            if self._oneline.empty:
                raise ValueError("No oneline data available. Run generate_oneline() first.")
            oneline_df = self._oneline.copy()

        oneline_df = oneline_df.fillna(0)

        # Ensure required columns exist
        if 'T0_DATE' in oneline_df.columns:
            oneline_df['T0'] = oneline_df['T0_DATE']
        elif 'T0' not in oneline_df.columns:
            oneline_df['T0'] = pd.Timestamp('2020-01-01')

        # Calculate revised parameters for each phase at START, the last actual month.
        oneline_df['T0'] = pd.to_datetime(oneline_df['T0'])
        oneline_df['L3M_START'] = pd.to_datetime(oneline_df['L3M_START'])
        oneline_df['START'] = self._export_start(oneline_df['L3M_START'])
        oneline_df['revised_dt'] = self.month_diff(oneline_df['START'], oneline_df['T0'])
        # Each phase starts at its own curve's rate at START (the curve already passes through the
        # L3M average at the midpoint of the last three months).
        for ph in ('OIL', 'GAS', 'WATER'):
            oneline_df[f'{ph}_START_RATE'] = oneline_df.apply(
                lambda x, ph=ph: self._phase_rate_at_tau(x[f'{ph}_QI'], x[f'{ph}_DI'], x[f'{ph}_B'], x['revised_dt'],
                                                         x.get(f'L3M_{ph}'))
                if x[f'{ph}_QI'] > 0 else 0.0, axis=1)

        # Calculate revised decline rates for each phase
        oneline_df['OIL_revised_ai'] = oneline_df.apply(lambda x: x['OIL_DI']/(1+x['OIL_B']*x['OIL_DI']*x['revised_dt']) if x['OIL_QI'] > 0 else 0, axis=1)
        oneline_df['OIL_revised_aries_de'] = oneline_df.apply(lambda x: (1-np.power(((x['OIL_revised_ai']*12)*x['OIL_B']+1),(-1/x['OIL_B'])))*100 if x['OIL_QI'] > 0 else 0, axis=1)

        oneline_df['GAS_revised_ai'] = oneline_df.apply(lambda x: x['GAS_DI']/(1+x['GAS_B']*x['GAS_DI']*x['revised_dt']) if x['GAS_QI'] > 0 else 0, axis=1)
        oneline_df['GAS_revised_aries_de'] = oneline_df.apply(lambda x: (1-np.power(((x['GAS_revised_ai']*12)*x['GAS_B']+1),(-1/x['GAS_B'])))*100 if x['GAS_QI'] > 0 else 0, axis=1)

        oneline_df['WATER_revised_ai'] = oneline_df.apply(lambda x: x['WATER_DI']/(1+x['WATER_B']*x['WATER_DI']*x['revised_dt']) if x['WATER_QI'] > 0 else 0, axis=1)
        oneline_df['WATER_revised_aries_de'] = oneline_df.apply(lambda x: (1-np.power(((x['WATER_revised_ai']*12)*x['WATER_B']+1),(-1/x['WATER_B'])))*100 if x['WATER_QI'] > 0 else 0, axis=1)

        # Create output directory if it doesn't exist
        import os
        output_dir = os.path.dirname(file_path)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)

        with open(file_path, "w") as file:
            for index, row in oneline_df.iterrows():
                # Write well header
                propnum = str(row['UID']).ljust(93)
                production = " PRODUCTION".ljust(93)
                start = "  START".ljust(13) + row['START'].strftime('%m/%Y')
                start_padding = " " * (93 - len(start) - len(scenario))
                start_line = start + start_padding + scenario

                file.write(propnum + "\n")
                file.write(production + "\n")
                file.write(start_line + "\n")

                # Write OIL phase if it exists
                if row['OIL_QI'] > 0:
                    oil_val = round(row['OIL_START_RATE'], 0)

                    # Determine oil line based on conditions (matching ratio forecast logic)
                    if row['OIL_B'] > 0.05 and round(row['OIL_revised_aries_de'], 2) > dmin and oil_val > 0:
                        oil_line = f"  OIL        {oil_val} X B/M {dmin} EXP B/{round(row['OIL_B'], 2)} {round(row['OIL_revised_aries_de'], 2)}"
                        oil_padding = " " * (93 - len(oil_line) - len(scenario))
                        file.write(oil_line + oil_padding + scenario + "\n")

                        # Write continuation line for oil
                        oil_cnt = f'  "          X X B/M 99 YRS EXP {dmin}'
                        oil_cnt_padding = " " * (93 - len(oil_cnt) - len(scenario))
                        file.write(oil_cnt + oil_cnt_padding + scenario + "\n")

                    elif oil_val > 0 and round(row['OIL_revised_aries_de'], 2) > dmin:
                        oil_line = f"  OIL        {oil_val} X B/M 99 YRS EXP {round(row['OIL_revised_aries_de'], 2)}"
                        oil_padding = " " * (93 - len(oil_line) - len(scenario))
                        file.write(oil_line + oil_padding + scenario + "\n")

                    elif oil_val > 0:
                        oil_line = f"  OIL        {oil_val} X B/M 99 YRS EXP {dmin}"
                        oil_padding = " " * (93 - len(oil_line) - len(scenario))
                        file.write(oil_line + oil_padding + scenario + "\n")

                    else:
                        oil_line = f"  OIL        {oil_val} X B/M 1 YRS FLAT 0"
                        oil_padding = " " * (93 - len(oil_line) - len(scenario))
                        file.write(oil_line + oil_padding + scenario + "\n")

                # Write GAS phase if it exists
                if row['GAS_QI'] > 0:
                    gas_val = round(row['GAS_START_RATE'], 0)

                    # Determine gas line based on conditions (matching ratio forecast logic)
                    if row['GAS_B'] > 0.05 and round(row['GAS_revised_aries_de'], 2) > dmin and gas_val > 0:
                        gas_line = f"  GAS        {gas_val} X M/M {dmin} EXP B/{round(row['GAS_B'], 2)} {round(row['GAS_revised_aries_de'], 2)}"
                        gas_padding = " " * (93 - len(gas_line) - len(scenario))
                        file.write(gas_line + gas_padding + scenario + "\n")

                        # Write continuation line for gas
                        gas_cnt = f'  "          X X M/M 99 YRS EXP {dmin}'
                        gas_cnt_padding = " " * (93 - len(gas_cnt) - len(scenario))
                        file.write(gas_cnt + gas_cnt_padding + scenario + "\n")

                    elif gas_val > 0 and round(row['GAS_revised_aries_de'], 2) > dmin:
                        gas_line = f"  GAS        {gas_val} X M/M 99 YRS EXP {round(row['GAS_revised_aries_de'], 2)}"
                        gas_padding = " " * (93 - len(gas_line) - len(scenario))
                        file.write(gas_line + gas_padding + scenario + "\n")

                    elif gas_val > 0:
                        gas_line = f"  GAS        {gas_val} X M/M 99 YRS EXP {dmin}"
                        gas_padding = " " * (93 - len(gas_line) - len(scenario))
                        file.write(gas_line + gas_padding + scenario + "\n")

                    else:
                        gas_line = f"  GAS        {gas_val} X M/M 1 YRS FLAT 0"
                        gas_padding = " " * (93 - len(gas_line) - len(scenario))
                        file.write(gas_line + gas_padding + scenario + "\n")

                # Write WATER phase if it exists and write_water is True
                if write_water and row['WATER_QI'] > 0:
                    water_val = round(row['WATER_START_RATE'], 0)

                    # Determine water line based on conditions (matching ratio forecast logic)
                    if row['WATER_B'] > 0.05 and round(row['WATER_revised_aries_de'], 2) > dmin and water_val > 0:
                        water_line = f"  WTR        {water_val} X M/M {dmin} EXP B/{round(row['WATER_B'], 2)} {round(row['WATER_revised_aries_de'], 2)}"
                        water_padding = " " * (93 - len(water_line) - len(scenario))
                        file.write(water_line + water_padding + scenario + "\n")

                        # Write continuation line for water
                        water_cnt = f'  "          X X M/M 99 YRS EXP {dmin}'
                        water_cnt_padding = " " * (93 - len(water_cnt) - len(scenario))
                        file.write(water_cnt + water_cnt_padding + scenario + "\n")

                    elif water_val > 0 and round(row['WATER_revised_aries_de'], 2) > dmin:
                        water_line = f"  WTR        {water_val} X M/M 99 YRS EXP {round(row['WATER_revised_aries_de'], 2)}"
                        water_padding = " " * (93 - len(water_line) - len(scenario))
                        file.write(water_line + water_padding + scenario + "\n")

                    elif water_val > 0:
                        water_line = f"  WTR        {water_val} X M/M 99 YRS EXP {dmin}"
                        water_padding = " " * (93 - len(water_line) - len(scenario))
                        file.write(water_line + water_padding + scenario + "\n")

                    else:
                        water_line = f"  WTR        {water_val} X M/M 1 YRS FLAT 0"
                        water_padding = " " * (93 - len(water_line) - len(scenario))
                        file.write(water_line + water_padding + scenario + "\n")

    def generate_aries_export(self, file_path="outputs/eco_output.txt", scenario="RSC425", dmin=6, write_water=False):
        """
        Generate ARIES export with integrated DCA analysis.

        This method combines DCA analysis with ARIES export generation.
        When three_phase_mode is enabled, each phase uses its own fitted decline.
        Otherwise (ratio mode) the minor phase and water follow the major phase's
        decline, scaled by MINOR_RATIO and WATER_RATIO. Runs ``run_DCA`` and
        ``generate_oneline(denormalize=True)`` first if needed. Writes the file
        (creating its directory) and returns None.

        Args:
            file_path: Output file path
            scenario: Scenario name for ARIES
            dmin: Terminal (minimum) decline, % per year
            write_water: Whether to include water production
        """
        # Run DCA if not already done
        if self._params_dataframe.empty:
            self.run_DCA()

        # Generate oneline if not already done
        if self._oneline.empty:
            self.generate_oneline(denormalize=True)

        # Calculate 3-month averages
        l3m_df = self.qi_overwrite()

        if self.three_phase_mode:
            # Use existing three-phase analysis
            # The oneline data has separate columns for each phase: IPO/DO/BO, IPG/DG/BG, IPW/DW/BW
            # For ARIES, we need to create a single row per well with all phase data
            # and use the independent decline curves instead of ratios

            oneline_with_l3m = self._oneline.merge(l3m_df, left_on='UID', right_on='UID', how='left')

            # Create one row per well with all phase information
            well_rows = []
            for _, row in oneline_with_l3m.iterrows():
                well_row = row.copy()

                # Add phase-specific decline parameters
                well_row['OIL_QI'] = max(0, row['IPO'])
                well_row['OIL_DI'] = row['DO'] if row['IPO'] > 0 else 0
                well_row['OIL_B'] = row['BO'] if row['IPO'] > 0 else 0
                well_row['OIL_ARIES_DE'] = row['ARIES_DO'] if row['IPO'] > 0 else 0

                well_row['GAS_QI'] = max(0, row['IPG'])
                well_row['GAS_DI'] = row['DG'] if row['IPG'] > 0 else 0
                well_row['GAS_B'] = row['BG'] if row['IPG'] > 0 else 0
                well_row['GAS_ARIES_DE'] = row['ARIES_DG'] if row['IPG'] > 0 else 0

                well_row['WATER_QI'] = max(0, row['IPW'])
                well_row['WATER_DI'] = row['DW'] if row['IPW'] > 0 else 0
                well_row['WATER_B'] = row['BW'] if row['IPW'] > 0 else 0
                well_row['WATER_ARIES_DE'] = row['ARIES_DW'] if row['IPW'] > 0 else 0

                # Set MAJOR to OIL for compatibility (will be overridden in aries_eco_gen)
                well_row['MAJOR'] = 'OIL'

                well_rows.append(well_row)

            if well_rows:
                well_df = pd.DataFrame(well_rows)
                # Call aries_eco_gen with three_phase_mode flag
                self.aries_eco_gen_three_phase(well_df, file_path, scenario, dmin, write_water)
            else:
                # Fallback if no valid rows
                logger.warning("No valid phase data found for ARIES export")
                self.aries_eco_gen(oneline_with_l3m, file_path, scenario, dmin, write_water)
        else:
            # Use existing oneline data with ratios (ratio mode)
            # The oneline data already has MINOR_RATIO and WATER_RATIO calculated
            # We just need to use these ratios to calculate gas and water production

            oneline_with_l3m = self._oneline.merge(l3m_df, left_on='UID', right_on='UID', how='left')

            # Create one row per well with all phase information using ratios
            well_rows = []
            for _, row in oneline_with_l3m.iterrows():
                well_row = row.copy()

                # Primary phase (OIL) - use existing data
                well_row['OIL_QI'] = max(0, row['IPO'])
                well_row['OIL_DI'] = row['DE'] if row['IPO'] > 0 else 0  # Use DE for ratio mode
                well_row['OIL_B'] = row['B'] if row['IPO'] > 0 else 0    # Use B for ratio mode
                well_row['OIL_ARIES_DE'] = row['ARIES_DE'] if row['IPO'] > 0 else 0  # Use ARIES_DE for ratio mode

                # Gas phase - calculate using MINOR_RATIO
                if row['MINOR_RATIO'] > 0 and row['IPO'] > 0:
                    well_row['GAS_QI'] = row['IPO'] * row['MINOR_RATIO']
                    well_row['GAS_DI'] = row['DE']  # Use same decline as oil
                    well_row['GAS_B'] = row['B']   # Use same b-factor as oil
                    well_row['GAS_ARIES_DE'] = row['ARIES_DE']  # Use same ARIES decline as oil
                else:
                    well_row['GAS_QI'] = 0
                    well_row['GAS_DI'] = 0
                    well_row['GAS_B'] = 0
                    well_row['GAS_ARIES_DE'] = 0

                # Water phase - calculate using WATER_RATIO
                if row['WATER_RATIO'] > 0 and row['IPO'] > 0:
                    well_row['WATER_QI'] = row['IPO'] * row['WATER_RATIO']
                    well_row['WATER_DI'] = row['DE']  # Use same decline as oil
                    well_row['WATER_B'] = row['B']   # Use same b-factor as oil
                    well_row['WATER_ARIES_DE'] = row['ARIES_DE']  # Use same ARIES decline as oil
                else:
                    well_row['WATER_QI'] = 0
                    well_row['WATER_DI'] = 0
                    well_row['WATER_B'] = 0
                    well_row['WATER_ARIES_DE'] = 0

                # Set MAJOR to OIL for compatibility
                well_row['MAJOR'] = 'OIL'

                well_rows.append(well_row)

            if well_rows:
                well_df = pd.DataFrame(well_rows)
                # Call aries_eco_gen_three_phase to format with independent decline curves
                self.aries_eco_gen_three_phase(well_df, file_path, scenario, dmin, write_water)
            else:
                # Fallback if no valid rows
                logger.warning("No valid phase data found for ARIES export")
                self.aries_eco_gen(oneline_with_l3m, file_path, scenario, dmin, write_water)

        # Note: This function writes to file and does not return a DataFrame

    def generate_mosaic_export(self, file_path="outputs/mosaic_export.xlsx", reserve_category="USON ARO", dmin=8):
        """
        Generate Mosaic-compatible export with integrated DCA analysis.

        This method creates a comprehensive export for Mosaic software including
        all phases (OIL, GAS, WATER) with proper formatting and calculations.
        When three_phase_mode is enabled, each phase uses its own fitted decline.
        Otherwise (ratio mode) the minor phase and water follow the major phase's
        decline, scaled by MINOR_RATIO and WATER_RATIO. Runs ``run_DCA`` and
        ``generate_oneline(denormalize=True)`` first if needed. Writes the file
        (creating its directory) and returns None.

        Args:
            file_path: Output file path (Excel format)
            reserve_category: Reserve category for Mosaic
            dmin: Terminal (minimum) decline, % per year
        """
        # Run DCA if not already done
        if self._params_dataframe.empty:
            self.run_DCA()

        # Generate oneline if not already done
        if self._oneline.empty:
            self.generate_oneline(denormalize=True)

        # Calculate 3-month averages
        l3m_df = self.qi_overwrite()

        if self.three_phase_mode:
            # Use existing three-phase analysis
            # The oneline data has separate columns for each phase: IPO/DO/BO, IPG/DG/BG, IPW/DW/BW
            # We need to create separate rows for each phase to match the expected format

            # Start with the base oneline data
            base_df = self._oneline.merge(l3m_df, left_on='UID', right_on='UID', how='left')

            # Create separate rows for each phase
            combined_rows = []
            for _, row in base_df.iterrows():
                # OIL phase
                if row['IPO'] > 0:
                    oil_row = row.copy()
                    oil_row['MAJOR'] = 'OIL'
                    oil_row['DE'] = row['DO']
                    oil_row['B'] = row['BO']
                    oil_row['T0'] = row['T0_DATE']
                    combined_rows.append(oil_row)

                # GAS phase
                if row['IPG'] > 0:
                    gas_row = row.copy()
                    gas_row['MAJOR'] = 'GAS'
                    gas_row['DE'] = row['DG']
                    gas_row['B'] = row['BG']
                    gas_row['T0'] = row['T0_DATE']
                    combined_rows.append(gas_row)

                # WATER phase
                if row['IPW'] > 0:
                    water_row = row.copy()
                    water_row['MAJOR'] = 'WATER'
                    water_row['DE'] = row['DW']
                    water_row['B'] = row['BW']
                    water_row['T0'] = row['T0_DATE']
                    combined_rows.append(water_row)

            if combined_rows:
                combined_df = pd.DataFrame(combined_rows)
            else:
                # Fallback if no valid rows
                combined_df = base_df.copy()
                combined_df['MAJOR'] = 'OIL'  # Default
                combined_df['DE'] = 0.1
                combined_df['B'] = 1.0
                combined_df['T0'] = combined_df['T0_DATE']
        else:
            # Use existing oneline data with ratios (ratio mode)
            # The oneline data already has MINOR_RATIO and WATER_RATIO calculated
            # We just need to use these ratios to calculate gas and water production

            oneline_with_l3m = self._oneline.merge(l3m_df, left_on='UID', right_on='UID', how='left')

            # Create separate rows for each phase using ratios
            combined_rows = []
            for _, row in oneline_with_l3m.iterrows():
                # OIL phase - use existing data
                if row['IPO'] > 0:
                    oil_row = row.copy()
                    oil_row['MAJOR'] = 'OIL'
                    oil_row['DE'] = row['DE']  # Use DE for ratio mode
                    oil_row['B'] = row['B']    # Use B for ratio mode
                    oil_row['T0'] = row['T0_DATE']
                    oil_row['L3M_OIL'] = row['L3M_OIL']
                    combined_rows.append(oil_row)

                # GAS phase - calculate using MINOR_RATIO
                if row['MINOR_RATIO'] > 0 and row['IPO'] > 0:
                    gas_row = row.copy()
                    gas_row['MAJOR'] = 'GAS'
                    gas_row['DE'] = row['DE']  # Use same decline as oil
                    gas_row['B'] = row['B']   # Use same b-factor as oil
                    gas_row['T0'] = row['T0_DATE']
                    gas_row['L3M_GAS'] = row['L3M_OIL'] * row['MINOR_RATIO']  # Calculate gas rate using ratio
                    combined_rows.append(gas_row)

                # WATER phase - calculate using WATER_RATIO
                if row['WATER_RATIO'] > 0 and row['IPO'] > 0:
                    water_row = row.copy()
                    water_row['MAJOR'] = 'WATER'
                    water_row['DE'] = row['DE']  # Use same decline as oil
                    water_row['B'] = row['B']   # Use same b-factor as oil
                    water_row['T0'] = row['T0_DATE']
                    water_row['L3M_WATER'] = row['L3M_OIL'] * row['WATER_RATIO']  # Calculate water rate using ratio
                    combined_rows.append(water_row)

            if combined_rows:
                combined_df = pd.DataFrame(combined_rows)
            else:
                # Fallback if no valid rows
                logger.warning("No valid phase data found for Mosaic export")
                combined_df = oneline_with_l3m.copy()
                combined_df['MAJOR'] = 'OIL'  # Default
                combined_df['DE'] = 0.1
                combined_df['B'] = 1.0
                combined_df['T0'] = combined_df['T0_DATE']

        # Calculate revised parameters
        combined_df = combined_df.fillna(0)

        # Ensure T0 column exists and use T0_DATE if available
        if 'T0_DATE' in combined_df.columns:
            combined_df['T0'] = combined_df['T0_DATE']
        elif 'T0' not in combined_df.columns:
            combined_df['T0'] = pd.Timestamp('2020-01-01')

        combined_df['T0'] = pd.to_datetime(combined_df['T0'])
        combined_df['L3M_START'] = pd.to_datetime(combined_df['L3M_START'])
        # Start at the last actual month, at the curve's rate there (one month past the L3M midpoint).
        combined_df['START'] = self._export_start(combined_df['L3M_START'])
        combined_df['revised_dt'] = self.month_diff(combined_df['START'], combined_df['T0'])
        combined_df['revised_ai'] = combined_df.apply(lambda x: x['DE']/(1+x['B']*x['DE']*x['revised_dt']), axis=1)
        combined_df['revised_aries_de'] = combined_df.apply(lambda x: (1-np.power(((x['revised_ai']*12)*x['B']+1),(-1/x['B'])))*100, axis=1)

        # Calculate used IP from fitted curve at export start date.
        combined_df['used_ip'] = combined_df.apply(
            lambda r: self._export_rate_at_tau(r, r['revised_dt']),
            axis=1,
        )

        # Format for Mosaic
        output_df = combined_df.rename(columns={
            'UID': 'Entity Name',
            'used_ip': 'Initial Rate qi (rate/d)',
            'B': 'Exponent N, b',
            'revised_aries_de': 'Secant Effective Decline Desi (%)',
            'START': 'Start Date T0  (y-m-d)',
            'MAJOR': 'Product Type'
        })

        # Add required columns
        add_list = [
            'UUID', 'Reserve Category', 'Use Type', 'Segment #', 'Final Rate qf (rate/d)',
            'D Cum', 'Final Cum', 'Length DT (years)', 'Final Date Tf  (y-m-d)',
            'Nominal Decline Di (%)', 'Tangential Effective Decline   Dei (%)',
            'Service Factor (fraction)', 'Minimum Effective Decline Dmin (%)'
        ]

        for col in add_list:
            output_df[col] = None

        # Set default values
        output_df['Reserve Category'] = reserve_category
        output_df['Use Type'] = 'Produced'
        output_df['Segment #'] = 1
        output_df['Length DT (years)'] = 100
        output_df['Minimum Effective Decline Dmin (%)'] = dmin
        output_df['Product Type'] = output_df['Product Type'].str.capitalize()
        output_df['Initial Rate qi (rate/d)'] = output_df['Initial Rate qi (rate/d)'] * 12 / 365

        # Ensure minimum decline rate
        output_df['Secant Effective Decline Desi (%)'] = np.where(
            output_df['Secant Effective Decline Desi (%)'] < dmin,
            dmin,
            output_df['Secant Effective Decline Desi (%)']
        )

        # Select final columns
        final_columns = [
            'Entity Name', 'UUID', 'Reserve Category', 'Product Type', 'Use Type', 'Segment #',
            'Start Date T0  (y-m-d)', 'Initial Rate qi (rate/d)', 'Final Rate qf (rate/d)',
            'D Cum', 'Final Cum', 'Length DT (years)', 'Final Date Tf  (y-m-d)',
            'Exponent N, b', 'Nominal Decline Di (%)', 'Tangential Effective Decline   Dei (%)',
            'Secant Effective Decline Desi (%)', 'Service Factor (fraction)',
            'Minimum Effective Decline Dmin (%)'
        ]

        output_df = output_df[final_columns]

        # Create output directory if it doesn't exist
        import os
        output_dir = os.path.dirname(file_path)
        if output_dir:  # Only create directory if there is a path
            os.makedirs(output_dir, exist_ok=True)

        # Save to Excel
        output_df.to_excel(file_path, index=False)

        # Note: This function writes to file and does not return a DataFrame

    def generate_phdwin_export(self, file_path="outputs/phdwin_export.csv", dmin=6):
        """
        Generate PhdWin-compatible export with integrated DCA analysis.

        This method creates a comprehensive export for PhdWin software including
        all phases (OIL, GAS, WATER) with proper formatting and calculations.
        When three_phase_mode is enabled, each phase uses its own fitted decline.
        Otherwise (ratio mode) the minor phase and water follow the major phase's
        decline, scaled by MINOR_RATIO and WATER_RATIO. Runs ``run_DCA`` and
        ``generate_oneline(denormalize=True)`` first if needed. Writes the file
        (creating its directory) and returns None.

        Args:
            file_path: Output file path (CSV format)
            dmin: Terminal (minimum) decline, % per year
        """
        # Run DCA if not already done
        if self._params_dataframe.empty:
            self.run_DCA()

        # Generate oneline if not already done
        if self._oneline.empty:
            self.generate_oneline(denormalize=True)

        # Calculate 3-month averages
        l3m_df = self.qi_overwrite()

        if self.three_phase_mode:
            # Use existing three-phase analysis
            # The oneline data has separate columns for each phase: IPO/DO/BO, IPG/DG/BG, IPW/DW/BW

            # Start with the base oneline data
            base_df = self._oneline.merge(l3m_df, left_on='UID', right_on='UID', how='left')

            # Create separate rows for each phase
            combined_rows = []
            for _, row in base_df.iterrows():
                # OIL phase - use existing data
                if row['IPO'] > 0:
                    oil_row = row.copy()
                    oil_row['MAJOR'] = 'OIL'
                    oil_row['revised_qi'] = row['L3M_OIL']
                    oil_row['DE'] = row['DO']  # Use DO (Decline Oil)
                    oil_row['B'] = row['BO']   # Use BO (B-factor Oil)
                    oil_row['T0'] = row['T0_DATE']
                    combined_rows.append(oil_row)

                # GAS phase - use gas production data and gas-specific decline parameters
                if row['IPG'] > 0:
                    gas_row = row.copy()
                    gas_row['MAJOR'] = 'GAS'
                    gas_row['revised_qi'] = row['L3M_GAS']
                    gas_row['DE'] = row['DG']  # Use DG (Decline Gas)
                    gas_row['B'] = row['BG']   # Use BG (B-factor Gas)
                    gas_row['T0'] = row['T0_DATE']
                    combined_rows.append(gas_row)

                # WATER phase - use water production data and water-specific decline parameters
                if row['IPW'] > 0:  # Check if water production exists
                    water_row = row.copy()
                    water_row['MAJOR'] = 'WATER'
                    water_row['revised_qi'] = row['L3M_WATER']
                    water_row['DE'] = row['DW']  # Use DW (Decline Water)
                    water_row['B'] = row['BW']   # Use BW (B-factor Water)
                    water_row['T0'] = row['T0_DATE']
                    combined_rows.append(water_row)

            if combined_rows:
                tc_df = pd.DataFrame(combined_rows)
            else:
                # Fallback if no valid rows
                tc_df = base_df.copy()
                tc_df['MAJOR'] = 'OIL'  # Default
                tc_df['revised_qi'] = tc_df['L3M_OIL']
                tc_df['DE'] = 0.1
                tc_df['B'] = 1.0
                tc_df['T0'] = tc_df['T0_DATE']
        else:
            # Use existing oneline data with ratios (ratio mode)
            # The oneline data already has MINOR_RATIO and WATER_RATIO calculated
            # We just need to use these ratios to calculate gas and water production

            oneline_with_l3m = self._oneline.merge(l3m_df, left_on='UID', right_on='UID', how='left')

            # Create separate rows for each phase using ratios
            combined_rows = []
            for _, row in oneline_with_l3m.iterrows():
                # OIL phase - use existing data
                if row['IPO'] > 0:
                    oil_row = row.copy()
                    oil_row['MAJOR'] = 'OIL'
                    oil_row['DE'] = row['DE']  # Use DE for ratio mode
                    oil_row['B'] = row['B']    # Use B for ratio mode
                    oil_row['T0'] = row['T0_DATE']
                    oil_row['L3M_OIL'] = row['L3M_OIL']
                    combined_rows.append(oil_row)

                # GAS phase - calculate using MINOR_RATIO
                if row['MINOR_RATIO'] > 0 and row['IPO'] > 0:
                    gas_row = row.copy()
                    gas_row['MAJOR'] = 'GAS'
                    gas_row['DE'] = row['DE']  # Use same decline as oil
                    gas_row['B'] = row['B']   # Use same b-factor as oil
                    gas_row['T0'] = row['T0_DATE']
                    gas_row['L3M_GAS'] = row['L3M_OIL'] * row['MINOR_RATIO']  # Calculate gas rate using ratio
                    combined_rows.append(gas_row)

                # WATER phase - calculate using WATER_RATIO
                if row['WATER_RATIO'] > 0 and row['IPO'] > 0:
                    water_row = row.copy()
                    water_row['MAJOR'] = 'WATER'
                    water_row['DE'] = row['DE']  # Use same decline as oil
                    water_row['B'] = row['B']   # Use same b-factor as oil
                    water_row['T0'] = row['T0_DATE']
                    water_row['L3M_WATER'] = row['L3M_OIL'] * row['WATER_RATIO']  # Calculate water rate using ratio
                    combined_rows.append(water_row)

            if combined_rows:
                tc_df = pd.DataFrame(combined_rows)
            else:
                # Fallback if no valid rows
                logger.warning("No valid phase data found for PhdWin export")
                tc_df = oneline_with_l3m.copy()
                tc_df['MAJOR'] = 'OIL'  # Default
                tc_df['DE'] = 0.1
                tc_df['B'] = 1.0
                tc_df['T0'] = tc_df['T0_DATE']

        # Calculate revised parameters
        # Set StartDate to middle of last three months (L3M_START represents the most recent date)
        # Calculate middle date by going back 1 month from L3M_START (approximating middle of 3 months)
        tc_df['middle_date'] = tc_df['L3M_START'] - pd.DateOffset(months=1)

        # Calculate time difference from T0 to middle of last three months
        tc_df['revised_dt'] = self.month_diff(tc_df['middle_date'], tc_df['T0'])

        # Adjust decline rate to current point in time (similar to ARIES_DE calculation)
        # This calculates the effective decline rate at the current time point
        tc_df['revised_de'] = tc_df.apply(lambda x: x['DE']/(1+x['B']*x['DE']*x['revised_dt']), axis=1)

        # Convert to PhdWin decline rate format (percentage per year)
        tc_df['ARIES_DE'] = tc_df.apply(lambda x: 100*(1-np.exp(-x['revised_de']*12)), axis=1)

        # Use fitted curve rate at export start date (middle of last 3 months).
        tc_df['revised_qi'] = tc_df.apply(
            lambda r: self._export_rate_at_tau(r, r['revised_dt']),
            axis=1,
        )

        # Format for PhdWin
        output_columns = [
            'UniqueId', 'Product', 'Units', 'ProjType', 'StartDate', 'BegCum',
            'Qi', 'NFactor', 'Decl', 'DeclMin', 'EndDate', 'Qf', 'Volume',
            'EndCum', 'SolveFor'
        ]

        output_df = tc_df.copy()

        # Set end date (50 years forward) - match reference script
        fifty_years_forward = pd.Timestamp('2075-01-01')

        output_df['UniqueId'] = output_df['UID']
        output_df['Product'] = output_df['MAJOR'].str.title()
        output_df['Units'] = np.where(output_df['Product'] == 'Gas', 'Mcf', 'bbl')
        output_df['ProjType'] = 'Arps'
        output_df['StartDate'] = output_df['middle_date']
        output_df['BegCum'] = 0
        output_df['Qi'] = output_df['revised_qi']
        output_df['NFactor'] = np.where(
            (output_df['B'] > 0.01) & (output_df['ARIES_DE'] >= dmin),
            output_df['B'],
            0
        )
        output_df['Decl'] = np.where(
            output_df['ARIES_DE'] > dmin,
            output_df['ARIES_DE'],
            np.where(output_df['ARIES_DE'] > 0, dmin, 0)
        )
        output_df['DeclMin'] = np.where(
            (output_df['NFactor'] > 0.01) & (output_df['ARIES_DE'] > dmin),
            dmin,
            np.where((output_df['NFactor'] > 0.01), dmin, 0)
        )
        output_df['Qf'] = None
        output_df['Volume'] = None
        output_df['EndCum'] = None
        output_df['SolveFor'] = np.where(
            output_df['Product'].isin(["Oil", 'Gas', 'Water']),
            'Qf;Vol',
            'Qf'
        )
        output_df['EndDate'] = fifty_years_forward

        output_df = output_df[output_columns]

        # Create output directory if it doesn't exist
        import os
        output_dir = os.path.dirname(file_path)
        if output_dir:  # Only create directory if there is a path
            os.makedirs(output_dir, exist_ok=True)

        # Save to CSV
        output_df.to_csv(file_path, index=False)

        # Note: This function writes to file and does not return a DataFrame

    def make_ratio_dfs(self, input_df=None):
        """
        Create ratio dataframes for PhdWin-style analysis.

        This function creates separate dataframes for different production ratios
        (GOR, yield, WOR, WGR) that can be used for specialized analysis.

        Args:
            input_df: Input dataframe with L3M data (uses qi_overwrite result if None)

        Returns:
            DataFrame: Combined ratio dataframes
        """
        if input_df is None:
            input_df = self.qi_overwrite()

        # Function to calculate T0 (3 months before L3M_START)
        def calculate_t0(l3m_start):
            if pd.notnull(l3m_start):
                return (l3m_start - pd.DateOffset(months=3)).replace(day=1)
            return pd.NaT

        # Create and populate the new DataFrames
        ratios = {
            "gor_df": lambda row: (row["L3M_GAS"] / row["L3M_OIL"])*1000 if row["L3M_OIL"] else 0,
            "yield_df": lambda row: (row["L3M_OIL"] / row["L3M_GAS"])*1000 if row["L3M_GAS"] else 0,
            "wor_df": lambda row: row["L3M_WATER"] / row["L3M_OIL"] if row["L3M_OIL"] else 0,
            "wgr_df": lambda row: (row["L3M_WATER"] / row["L3M_GAS"])*1000 if row["L3M_GAS"] else 0,
        }

        final_df = pd.DataFrame([])

        for key, func in ratios.items():
            new_df = input_df[["UID", "L3M_OIL", "L3M_GAS", "L3M_WATER", "L3M_START"]].copy()
            new_df["T0"] = new_df["L3M_START"].map(calculate_t0)
            new_df["revised_qi"] = input_df.apply(func, axis=1).fillna(0)
            new_df["MAJOR"] = key.split("_")[0].upper()
            # Add remaining blank columns
            for col in ["OIL", "GAS", "WATER", "IPO", "IPG", "B", "DE", "MINOR_RATIO", "WATER_RATIO", "ARIES_DE", "revised_dt"]:
                new_df[col] = None
            if final_df.empty:
                final_df = new_df
            else:
                final_df = pd.concat([final_df,new_df])

        final_df = final_df[[
            'UID',
            'OIL',
            'GAS',
            'WATER',
            'MAJOR',
            'IPO',
            'IPG',
            'B',
            'DE',
            'T0',
            'MINOR_RATIO',
            'WATER_RATIO',
            'ARIES_DE',
            'L3M_OIL',
            'L3M_GAS',
            'L3M_START',
            'revised_dt',
            'revised_qi'
        ]]

        return final_df


def _bonferroni_outlier_p(x, ln_y):
    """
    Bonferroni-adjusted outlier p-values of an OLS of ``ln_y`` on ``x``: statsmodels'
    ``OLSResults.outlier_test()["bonf(p)"]`` (externally studentized residuals, two-sided t
    p-values times n, capped at 1), computed directly (the formula API cost ~15 ms a call).
    Returns None when the design is rank-deficient, has no residual degrees of freedom, or the
    fit is not finite.
    """
    exog = np.column_stack([np.ones_like(x), x])
    n_obs, k_par = exog.shape
    if np.linalg.matrix_rank(exog) < k_par or n_obs - k_par <= 0:
        return None
    params, *_ = np.linalg.lstsq(exog, ln_y, rcond=None)
    if not np.all(np.isfinite(params)):
        return None
    resid = ln_y - exog @ params
    if resid.size == 0 or not np.all(np.isfinite(resid)):
        return None
    xtx_inv = np.linalg.pinv(exog.T @ exog)
    df_ext = n_obs - k_par - 1
    with np.errstate(divide="ignore", invalid="ignore"):
        hat = np.einsum("ij,jk,ik->i", exog, xtx_inv, exog)
        s_ext = np.sqrt((float(resid @ resid) - resid ** 2 / (1.0 - hat)) / df_ext)
        t_ext = resid / (s_ext * np.sqrt(1.0 - hat))
        return np.minimum(2.0 * student_t.sf(np.abs(t_ext), df_ext) * n_obs, 1.0)


# --- worker processes for decline_curve.n_jobs ------------------------------------------
# One pool per process, kept across runs (spawning workers that import pandas / scipy costs
# seconds each); each task carries the pickled settings (a few kB), cached per worker by hash.
_POOL = None
_POOL_JOBS = 0
_WORKER_DC = {}


def single_thread_workers():
    """
    Worker processes inherit the environment at spawn: one BLAS / OpenMP thread each.  The fits
    run in parallel already, and a multi-threaded BLAS reserves buffers for every core in every
    worker, which can exhaust memory with several workers.  A value already set is kept.
    """
    for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(k, "1")


def _dca_pool(n_jobs):
    global _POOL, _POOL_JOBS
    if _POOL is None or _POOL_JOBS != n_jobs:
        _dca_pool_shutdown()
        single_thread_workers()
        _POOL = ProcessPoolExecutor(max_workers=n_jobs, initializer=_dca_worker_init)
        _POOL_JOBS = n_jobs
    return _POOL


def _dca_pool_shutdown(wait=False):
    """Stop the fit workers (they are restarted on the next parallel fit)."""
    global _POOL, _POOL_JOBS
    if _POOL is not None:
        _POOL.shutdown(wait=wait, cancel_futures=True)
    _POOL, _POOL_JOBS = None, 0


def shutdown_fit_pool():
    """Release the worker processes of parallel fits (n_jobs > 1) before other parallel work."""
    _dca_pool_shutdown(wait=True)


atexit.register(_dca_pool_shutdown)


def _dca_worker_init():
    warnings.simplefilter("ignore")


def _dca_worker_fit(task):
    """
    Fit one grouped row; return (row, path counts, adjust counts, failures, run-log text,
    warnings). The fit's ``UserWarning``s are returned as (category, message) so the parent
    process can raise them; other warnings stay ignored (``_dca_worker_init``).
    """
    key, blob, row = task
    dc = _WORKER_DC.get(key)
    if dc is None:
        _WORKER_DC.clear()
        dc = _WORKER_DC[key] = pickle.loads(blob)
    buf = io.StringIO()
    object.__setattr__(dc, "_stat_file", buf)
    dc._reset_dca_run_path_counts()
    dc.V_DCA_FAILURES = 0
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("ignore")
            warnings.simplefilter("always", UserWarning)
            res = dc.dca_params(row)
    finally:
        object.__setattr__(dc, "_stat_file", None)
    paths = {k: v for k, v in dc._dca_path_counts.items() if v}
    adjusts = {k: v for k, v in dc._legacy_adjust_counts.items() if v}
    relayed = [(w.category, str(w.message)) for w in caught if issubclass(w.category, UserWarning)]
    return res, paths, adjusts, dc.V_DCA_FAILURES, buf.getvalue(), relayed
