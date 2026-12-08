"""
Read Mosaic ``.evx`` exports for decline curve analysis.

An ``.evx`` is a zip of XML files: one file per economic entity (root attribute
``file_type="economic_entity"``) plus label files, which are skipped. Each entity holds

* ``historical_monthly_production_data`` rows under each ``zone``: monthly oil, gas and
  water volumes (bbl, Mcf) and producing hours;
* ``reserve`` blocks, one per reserve category (``reserve_category_type``: a category name
  such as ``PDP``, or a code such as ``S7`` for a scenario category), each with
  ``reserve_arps_forecast`` and ``reserve_ratio_forecast`` segments;
* ``child_economic_entity`` blocks for a commingled (group) entity, each with its own zones
  and production.

Volumes and rates are in oilfield units (bbl, Mcf, bbl/d, Mcf/d) in every export seen so
far. ``decline_nominal`` is a nominal fraction per year; ``decline_tangential`` and
``decline_secant`` are effective declines in percent; ``segment`` counts from 0.

Example::

    from resaid import MosaicEvx, decline_curve

    evx = MosaicEvx(["field.evx", "rsc_1p.evx"])
    dca = decline_curve()
    dca.dataframe = evx.production_for_dca(through="2026-09")
    dca.date_col, dca.uid_col = "DATE", "WELL_ID"
    dca.oil_col, dca.gas_col, dca.water_col = "OIL", "GAS", "WATER"
    dca.dayson_col = "DAYSON"
    dca.run_DCA()

    client = evx.arps_segments(category="PDP")     # the forecasts in the file
"""

from __future__ import annotations

import warnings
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Iterable, Mapping
from pathlib import Path

import numpy as np
import pandas as pd

from ._strict import StrictAttributes

__all__ = ["MosaicEvx"]

PRODUCTION_COLUMNS = ["WELL_ID", "DATE", "OIL", "GAS", "WATER", "DAYSON", "PHASE"]
ARPS_COLUMNS = [
    "ENTITY", "CATEGORY", "PRODUCT", "USE_TYPE", "SEGMENT", "T0", "TF", "DT_MONTHS",
    "QI", "QF", "CUM_INITIAL", "CUM_FINAL", "CUM_DELTA", "B", "DI_NOMINAL", "DEI_TANGENT_PCT",
    "DEI_SECANT_PCT", "DMIN_EFFECTIVE_PCT", "SERVICE_FACTOR", "LINK_TIME", "LINK_RATE",
    "LINK_DECLINE", "SEGMENT_TYPE",
]
_ARPS_FIELDS = {
    "rate_initial": "QI", "rate_final": "QF", "cum_initial": "CUM_INITIAL", "cum_final": "CUM_FINAL",
    "cum_delta": "CUM_DELTA", "exponent": "B", "decline_nominal": "DI_NOMINAL",
    "decline_tangential": "DEI_TANGENT_PCT", "decline_secant": "DEI_SECANT_PCT",
    "decline_minimum_effective": "DMIN_EFFECTIVE_PCT", "service_factor": "SERVICE_FACTOR",
}


def _num(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan


def _month_start(stamp: str) -> pd.Timestamp:
    """'Sat Mar 31 00:00:00 CDT 2007' (or an ISO date) -> 2007-03-01."""
    p = stamp.split()
    text = f"{p[1]} {p[2]} {p[-1]}" if len(p) >= 6 else stamp
    return pd.Timestamp(text).to_period("M").to_timestamp()


def _link(value, part: str) -> bool:
    """``linking_type`` ("No Linking", "Time", "Time + Rate", ...) -> is ``part`` linked."""
    return part in {p.strip().lower() for p in (value or "").split("+")}


def _production_rows(node, entity: str, source: str) -> list[dict]:
    rows = []
    for h in node.findall("zone/historical_monthly_production_data/historical_production_date"):
        hours = _num(h.get("production_hours"))
        rows.append({
            "ENTITY": entity, "SOURCE": source, "DATE": _month_start(h.get("historical_production_date") or ""),
            "OIL": np.nan_to_num(_num(h.get("production_oil_volume"))),
            "GAS": np.nan_to_num(_num(h.get("production_gas_volume"))),
            "WATER": np.nan_to_num(_num(h.get("production_water_volume"))),
            "HOURS": hours,
        })
    return rows


class MosaicEvx(StrictAttributes):
    """
    The entities, production and forecasts in one or more Mosaic ``.evx`` files.

    Args:
        paths: An ``.evx`` path or a list of them. An entity exported in more than one file
            is read from the first file that has it (with a warning).
        categories: Optional {code: name} for ``reserve_category_type`` codes, e.g.
            ``{"S7": "RSC 1P"}``. Codes not given keep their code.

    Attributes (DataFrames):
        entities: ENTITY, ENTITY_TYPE (Mosaic's, e.g. Oil, Gas), ALT_ID, FILE.
        production: one row per entity, source and month: ENTITY, SOURCE ("self" or the child
            entity's name), DATE (month start), OIL, GAS, WATER (bbl, Mcf), HOURS.
        children: PARENT, CHILD, CHILD_ALT_ID for commingled entities.
        arps: every Arps segment (see ``arps_segments``).
        ratios: every ratio segment, with the .evx field names plus ENTITY and CATEGORY.
    """

    def __init__(self, paths: str | Path | Iterable[str | Path], categories: Mapping[str, str] | None = None):
        paths = [paths] if isinstance(paths, (str, Path)) else list(paths)
        if not paths:
            raise ValueError("MosaicEvx needs at least one .evx path")
        self.paths = [Path(p) for p in paths]
        self.categories = dict(categories or {})
        self._read()

    def _read(self):
        arps, ratios, prod, kids, ents = [], [], [], [], []
        seen, repeated = set(), set()
        for path in self.paths:
            with zipfile.ZipFile(path) as z:
                for member in z.namelist():
                    if not member.lower().endswith(".xml"):
                        continue
                    root = ET.fromstring(z.read(member))
                    if root.get("file_type") != "economic_entity":
                        continue
                    for e in root.findall("economic_entity"):
                        name = (e.get("name") or "").strip()
                        if name in seen:
                            repeated.add(name)
                            continue
                        seen.add(name)
                        ents.append({"ENTITY": name, "ENTITY_TYPE": (e.findtext("entity_type") or "").strip(),
                                     "ALT_ID": e.get("alternate_identifier"), "FILE": path.name})
                        prod += _production_rows(e, name, "self")
                        for c in e.findall("child_economic_entity"):
                            child = (c.get("name") or "").strip()
                            kids.append({"PARENT": name, "CHILD": child, "CHILD_ALT_ID": c.get("alternate_identifier")})
                            prod += _production_rows(c, name, child)
                        for r in e.findall("reserve"):
                            code = (r.findtext("reserve_category_type") or "").strip()
                            cat = self.categories.get(code, code)
                            for a in r.findall("reserve_arps_forecast"):
                                arps.append({"ENTITY": name, "CATEGORY": cat, **{c.tag: c.text for c in a}})
                            for a in r.findall("reserve_ratio_forecast"):
                                ratios.append({"ENTITY": name, "CATEGORY": cat, **{c.tag: c.text for c in a}})
        if not ents:
            raise ValueError(f"No economic entities in {[str(p) for p in self.paths]}")
        if repeated:
            shown = sorted(repeated)
            warnings.warn(f"{len(shown)} entities are in more than one .evx file; the first file's copy is "
                          f"used: {shown[:10]}{' ...' if len(shown) > 10 else ''}", stacklevel=3)
        self.entities = pd.DataFrame(ents, columns=["ENTITY", "ENTITY_TYPE", "ALT_ID", "FILE"])
        self.production = pd.DataFrame(prod, columns=["ENTITY", "SOURCE", "DATE", "OIL", "GAS", "WATER", "HOURS"])
        self.children = pd.DataFrame(kids, columns=["PARENT", "CHILD", "CHILD_ALT_ID"])
        self.arps = self._arps_table(pd.DataFrame(arps))
        self.ratios = pd.DataFrame(ratios)

    @staticmethod
    def _arps_table(raw: pd.DataFrame) -> pd.DataFrame:
        if raw.empty:
            return pd.DataFrame(columns=ARPS_COLUMNS)

        def col(name):
            return raw[name] if name in raw else pd.Series(None, index=raw.index, dtype=object)

        out = pd.DataFrame({
            "ENTITY": raw["ENTITY"], "CATEGORY": raw["CATEGORY"],
            "PRODUCT": col("volume_type").str.strip().str.upper(), "USE_TYPE": col("volume_use_type"),
            "SEGMENT": pd.to_numeric(col("segment"), errors="coerce").fillna(0).astype(int) + 1,
            "T0": pd.to_datetime(col("time_initial"), errors="coerce"),
            "TF": pd.to_datetime(col("time_final"), errors="coerce"),
            "DT_MONTHS": pd.to_numeric(col("time_delta"), errors="coerce") * 12.0,
        })
        for src, dst in _ARPS_FIELDS.items():
            out[dst] = pd.to_numeric(col(src), errors="coerce")
        link = col("linking_type")
        out["LINK_TIME"] = link.map(lambda v: _link(v, "time"))
        out["LINK_RATE"] = link.map(lambda v: _link(v, "rate"))
        out["LINK_DECLINE"] = link.map(lambda v: _link(v, "decline"))
        out["SEGMENT_TYPE"] = col("arps_segment_type").fillna("ARPS").str.strip().str.upper()
        return (out[ARPS_COLUMNS].sort_values(["ENTITY", "CATEGORY", "PRODUCT", "SEGMENT"])
                .reset_index(drop=True))

    def arps_segments(self, category: str | None = None) -> pd.DataFrame:
        """
        Arps forecast segments, one row per entity, category, product and segment.

        Columns: ENTITY, CATEGORY, PRODUCT (OIL, GAS, WATER), USE_TYPE, SEGMENT (from 1), T0,
        TF, DT_MONTHS, QI, QF (bbl/d or Mcf/d), CUM_INITIAL, CUM_FINAL, CUM_DELTA (bbl or
        Mcf), B, DI_NOMINAL (fraction per year), DEI_TANGENT_PCT, DEI_SECANT_PCT,
        DMIN_EFFECTIVE_PCT, SERVICE_FACTOR, LINK_TIME, LINK_RATE, LINK_DECLINE (bool),
        SEGMENT_TYPE (ARPS unless the file says otherwise).
        """
        if category is None:
            return self.arps.copy()
        return self.arps[self.arps["CATEGORY"] == category].reset_index(drop=True)

    def production_for_dca(self, well_ids: Mapping[str, str] | None = None, through: str | None = None,
                           include_children: bool = True) -> pd.DataFrame:
        """
        Monthly production in the layout ``decline_curve`` reads.

        Args:
            well_ids: Optional {entity name: well ID}, e.g. Mosaic Entity UUIDs from a
                reserve table. Entities missing from it are dropped (with a warning).
                Default: the entity name is the well ID.
            through: Optional last month to keep ("2026-09"), e.g. to drop a month that is
                only partly reported.
            include_children: A commingled entity with no production of its own takes the
                monthly sum of its children's production.

        Returns:
            WELL_ID, DATE (month start), OIL, GAS, WATER (bbl, Mcf), DAYSON (producing hours
            / 24; NaN where hours are not reported, which ``decline_curve`` reads as a full
            month) and PHASE (OIL or GAS from the entity type, else NaN), sorted by WELL_ID
            and DATE. Use PHASE as ``phase_col`` only if every well has one.
        """
        prod = self.production
        own = set(prod.loc[prod["SOURCE"] == "self", "ENTITY"])
        keep = prod["SOURCE"] == "self"
        if include_children:
            keep |= ~prod["ENTITY"].isin(own)
        g = prod[keep].groupby(["ENTITY", "DATE"], as_index=False)[["OIL", "GAS", "WATER", "HOURS"]].sum(min_count=1)
        if through is not None:
            g = g[g["DATE"] <= pd.Period(through, "M").to_timestamp()]
        if well_ids is not None:
            missing = sorted(set(g["ENTITY"]) - set(well_ids))
            if missing:
                warnings.warn(f"{len(missing)} entities with production have no well ID and are dropped: "
                              f"{missing[:10]}{' ...' if len(missing) > 10 else ''}", stacklevel=2)
            g = g[g["ENTITY"].isin(set(well_ids))]
            wid = g["ENTITY"].map(dict(well_ids))
        else:
            wid = g["ENTITY"]
        phase = (self.entities.set_index("ENTITY")["ENTITY_TYPE"].str.upper()
                 .where(lambda s: s.isin(["OIL", "GAS"])))
        hours = g["HOURS"]
        out = pd.DataFrame({
            "WELL_ID": wid, "DATE": g["DATE"], "OIL": g["OIL"], "GAS": g["GAS"], "WATER": g["WATER"],
            "DAYSON": (hours / 24.0).where(hours > 0), "PHASE": g["ENTITY"].map(phase),
        })
        return out[PRODUCTION_COLUMNS].sort_values(["WELL_ID", "DATE"]).reset_index(drop=True)
