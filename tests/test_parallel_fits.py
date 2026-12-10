"""Three-phase mode: worker-process fits (n_jobs) and fitting a subset of phases."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from test_minor_window import _well
from test_step_changes import _arps

from resaid.dca import decline_curve


def _wells(n=6):
    frames = []
    for i in range(n):
        gas, oil = _well(seed=i + 1)
        t = np.arange(len(gas), dtype=float)
        frames.append(pd.DataFrame({
            "UID": f"W{i}",
            "DATE": [pd.Timestamp("2018-01-01") + pd.DateOffset(months=k) for k in range(len(gas))],
            "OIL": oil, "GAS": gas, "WATER": _arps(4000, 0.04, 0.8, t), "MAJOR": "GAS",
        }))
    return pd.concat(frames, ignore_index=True)


def _fit(df, **attrs):
    d = decline_curve()
    d.STAT_FILE = None
    d.three_phase_mode = True
    d.dataframe = df
    d.date_col, d.uid_col, d.phase_col = "DATE", "UID", "MAJOR"
    d.oil_col, d.gas_col, d.water_col = "OIL", "GAS", "WATER"
    for k, v in attrs.items():
        setattr(d, k, v)
    d.run_DCA()
    p = d.params_dataframe.set_index(["UID", "phase"])[["qi", "di", "b", "t0"]].astype(float)
    return p, dict(d._dca_path_counts), d.V_DCA_FAILURES


def test_worker_processes_match_serial():
    df = _wells()
    serial, paths_s, fail_s = _fit(df)
    parallel, paths_p, fail_p = _fit(df, n_jobs=2)
    assert list(parallel.index) == list(serial.index)
    # rtol 1e-6, not tighter: an earlier test's Access ODBC connection changes this process's
    # floating-point state (fits then differ by ~2e-8 relative from fresh worker processes).
    np.testing.assert_allclose(parallel.to_numpy(), serial.to_numpy(), rtol=1e-6)
    assert paths_p == paths_s
    assert fail_p == fail_s


def test_fit_phases_subset_keeps_major_window():
    df = _wells(2)
    full, _, _ = _fit(df)
    oil_only, _, _ = _fit(df, three_phase_fit_phases=["OIL"])
    assert set(oil_only.index.get_level_values("phase")) == {"OIL"}
    # Oil still starts its window where gas (the major phase) does.
    np.testing.assert_allclose(oil_only.to_numpy(), full.xs("OIL", level="phase", drop_level=False).to_numpy())


def test_fit_phases_rejects_unknown_phase():
    with pytest.raises(ValueError, match="unknown phase"):
        _fit(_wells(1), three_phase_fit_phases=["NGL"])


def test_worker_warnings_are_raised_in_the_parent(monkeypatch):
    # A fallback warning raised in a worker must reach the caller, as in a serial run. The
    # stand-in pool runs each task here, under the "ignore" filter worker processes use
    # (``_dca_worker_init``), so the patched screening failure applies to it.
    import importlib
    import warnings

    dc_mod = importlib.import_module("resaid.dca.decline_curve")

    class IgnoringPool:
        def map(self, fn, items, chunksize=1):
            out = []
            for item in items:
                with warnings.catch_warnings():
                    dc_mod._dca_worker_init()
                    out.append(fn(item))
            return out

    def broken(*args, **kwargs):
        raise np.linalg.LinAlgError("singular")

    monkeypatch.setattr(dc_mod, "_bonferroni_outlier_p", broken)
    monkeypatch.setattr(dc_mod, "_dca_pool", lambda n_jobs: IgnoringPool())
    with pytest.warns(UserWarning, match="Outlier screening failed"):
        _fit(_wells(4), n_jobs=2)
