"""MosaicEvx: reading Mosaic .evx exports (synthetic files, same XML layout as Mosaic 2026.1)."""

from __future__ import annotations

import zipfile

import numpy as np
import pandas as pd
import pytest

from resaid import MosaicEvx, decline_curve


def _prod_xml(months, oil0, gas0, decline=0.03, hours=720):
    rows = []
    for i, m in enumerate(months):
        stamp = m.strftime("%a %b %d 00:00:00 CDT %Y")
        f = np.exp(-decline * i)
        rows.append(f'<historical_production_date historical_production_date="{stamp}" production_hours="{hours}" '
                    f'production_oil_volume="{oil0 * f:.1f}" production_gas_volume="{gas0 * f:.1f}" '
                    f'production_water_volume="{10 * f:.1f}" injected_gas_volume="0"/>')
    return f"<zone><historical_monthly_production_data>{''.join(rows)}</historical_monthly_production_data></zone>"


def _arps(product, seg, qi, qf, b, di, link="No Linking"):
    return (f"<reserve_arps_forecast><volume_type>{product}</volume_type><volume_use_type>Produced</volume_use_type>"
            f"<segment>{seg}</segment><time_initial>2026-12-01 00:00:00</time_initial>"
            f"<time_final>2040-06-01 00:00:00</time_final><time_delta>13.5</time_delta>"
            f"<cum_initial>1000</cum_initial><cum_final>5000</cum_final><cum_delta>4000</cum_delta>"
            f"<rate_initial>{qi}</rate_initial><rate_final>{qf}</rate_final><exponent>{b}</exponent>"
            f"<decline_nominal>{di}</decline_nominal><decline_tangential>11.3</decline_tangential>"
            f"<decline_secant>11.0</decline_secant><decline_minimum_effective>6</decline_minimum_effective>"
            f"<service_factor>1</service_factor><linking_type>{link}</linking_type>"
            f"<arps_segment_type>ARPS</arps_segment_type></reserve_arps_forecast>")


def _entity(name, etype, body):
    return (f'<?xml version="1.0" encoding="UTF-8"?><mosaic_data file_type="economic_entity">'
            f'<economic_entity name="{name}" alternate_identifier="ALT_{name}"><entity_type>{etype}</entity_type>'
            f"{body}</economic_entity></mosaic_data>")


def _write_evx(path, entities):
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("companies.xml", '<?xml version="1.0"?><mosaic_data file_type="company"/>')
        for name, xml in entities.items():
            z.writestr(f"{name}.xml", xml)
    return path


MONTHS = pd.date_range("2024-01-31", "2026-10-31", freq="ME")


@pytest.fixture
def evx_files(tmp_path):
    oil_well = _entity("OIL 1", "Oil", _prod_xml(MONTHS, 3000, 1500)
                       + "<reserve><reserve_category_type>PDP</reserve_category_type>"
                       + _arps("Oil", 0, 90, 30, 0.5, 0.12, "Time + Rate") + _arps("Oil", 1, 30, 10, 0, 0.06)
                       + "<reserve_ratio_forecast><ratio_type>Gas/Oil Ratio</ratio_type><segment>0</segment>"
                       + "<ratio_initial>0.5</ratio_initial></reserve_ratio_forecast></reserve>"
                       + "<reserve><reserve_category_type>S7</reserve_category_type>"
                       + _arps("Oil", 0, 80, 30, 0.3, 0.15) + "</reserve>")
    gas_well = _entity("GAS 1", "Gas", _prod_xml(MONTHS, 50, 60000)
                       + "<reserve><reserve_category_type>PDP</reserve_category_type>"
                       + _arps("Gas", 0, 2000, 995, 0.4, 0.2) + "</reserve>")
    group = _entity("GROUP 1", "Oil",
                    '<child_economic_entity name="CHILD A">' + _prod_xml(MONTHS, 1000, 500) + "</child_economic_entity>"
                    '<child_economic_entity name="CHILD B">' + _prod_xml(MONTHS, 500, 250) + "</child_economic_entity>")
    first = _write_evx(tmp_path / "field.evx", {"OIL 1": oil_well, "GAS 1": gas_well, "GROUP 1": group})
    # The same entity again in a second file, with different numbers: the first copy wins.
    second = _write_evx(tmp_path / "rsc.evx", {"OIL 1": _entity("OIL 1", "Oil", _prod_xml(MONTHS, 1, 1))})
    return first, second


def test_entities_and_duplicates(evx_files):
    with pytest.warns(UserWarning, match="more than one .evx file"):
        evx = MosaicEvx(evx_files)
    assert sorted(evx.entities["ENTITY"]) == ["GAS 1", "GROUP 1", "OIL 1"]
    first_oil = evx.production[(evx.production.ENTITY == "OIL 1")]["OIL"].iloc[0]
    assert first_oil == pytest.approx(3000.0)
    assert evx.children["CHILD"].tolist() == ["CHILD A", "CHILD B"]


def test_arps_segments(evx_files):
    evx = MosaicEvx(evx_files[0], categories={"S7": "RSC 1P"})
    pdp = evx.arps_segments("PDP")
    oil = pdp[pdp.ENTITY == "OIL 1"]
    assert oil["SEGMENT"].tolist() == [1, 2]
    first = oil.iloc[0]
    assert first.PRODUCT == "OIL" and first.QI == 90 and first.B == 0.5 and first.DI_NOMINAL == 0.12
    assert first.DT_MONTHS == pytest.approx(162.0)
    assert first.T0 == pd.Timestamp("2026-12-01")
    assert (first.LINK_TIME, first.LINK_RATE, first.LINK_DECLINE) == (True, True, False)
    assert not oil.iloc[1].LINK_TIME
    assert set(evx.arps["CATEGORY"]) == {"PDP", "RSC 1P"}
    assert len(evx.arps_segments("RSC 1P")) == 1
    assert len(evx.ratios) == 1 and evx.ratios.iloc[0]["CATEGORY"] == "PDP"


def test_production_for_dca(evx_files):
    evx = MosaicEvx(evx_files[0])
    df = evx.production_for_dca(through="2026-09")
    assert list(df.columns) == ["WELL_ID", "DATE", "OIL", "GAS", "WATER", "DAYSON", "PHASE"]
    assert df["DATE"].max() == pd.Timestamp("2026-09-01")
    assert (df["DATE"].dt.day == 1).all()
    assert df["DAYSON"].iloc[0] == pytest.approx(30.0)
    # The group entity takes the sum of its children.
    group = df[df.WELL_ID == "GROUP 1"]
    assert group["OIL"].iloc[0] == pytest.approx(1500.0)
    assert dict(df.groupby("WELL_ID")["PHASE"].first()) == {"GAS 1": "GAS", "GROUP 1": "OIL", "OIL 1": "OIL"}

    with pytest.warns(UserWarning, match="no well ID"):
        mapped = evx.production_for_dca(well_ids={"OIL 1": "UUID-1", "GAS 1": "UUID-2"})
    assert sorted(mapped["WELL_ID"].unique()) == ["UUID-1", "UUID-2"]
    assert evx.production_for_dca(include_children=False)["WELL_ID"].nunique() == 2


def test_forecast_from_evx(evx_files):
    evx = MosaicEvx(evx_files[0])
    dca = decline_curve()
    dca.dataframe = evx.production_for_dca()
    dca.date_col = "DATE"
    dca.uid_col = "WELL_ID"
    dca.oil_col = "OIL"
    dca.gas_col = "GAS"
    dca.water_col = "WATER"
    dca.dayson_col = "DAYSON"
    dca.phase_col = "PHASE"
    dca.min_h_b, dca.max_h_b = 0.0, 0.99
    dca.run_DCA()
    params = dca.params_dataframe
    assert set(params["UID"]) == {"OIL 1", "GAS 1", "GROUP 1"}
    major = params.set_index("UID")["major"].to_dict()
    assert major == {"OIL 1": "OIL", "GAS 1": "GAS", "GROUP 1": "OIL"}


def test_no_entities(tmp_path):
    path = _write_evx(tmp_path / "empty.evx", {})
    with pytest.raises(ValueError, match="No economic entities"):
        MosaicEvx(path)
