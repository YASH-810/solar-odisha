"""Run: python -m pytest -q   (needs model.joblib, see README)"""
import os
import tempfile

os.environ["SOLAR_DB"] = os.path.join(tempfile.mkdtemp(), "t.db")
os.environ["DESK_PASSWORD"] = "test-only"

import pytest
from fastapi.testclient import TestClient

import numpy as np
import pandas as pd

import engine as e
import train
from app import app

R = e.load_rules()
http = TestClient(app)
HOME = dict(location="Bhubaneswar", load_kw=3, summer=350, other=250)
DESK = ("desk", "test-only")


def test_bill_by_hand():
    # 250 units, 3 kW home: 50*2.9 + 150*4.7 + 50*5.7 = 1135; fixed 60; rebate 25; then 4% off
    assert e.bill(250, 3, "domestic", R) == pytest.approx((1135 + 60 - 25) * .96)
    # 350 units, 2 kW shop: 100*5.9 + 200*7 + 50*7.6 = 2370; fixed 60; rebate 35; then 4% off
    assert e.bill(350, 2, "general_purpose", R) == pytest.approx((2370 + 60 - 35) * .96)
    assert e.bill(0, 1, "domestic", R) == pytest.approx(20 * .96)


@pytest.mark.parametrize("units", [1, 50, 51, 200, 400, 1234])
def test_bill_inverts(units):
    assert e.units_from_bill(e.bill(units, 2, "domestic", R), 2, "domestic", R) == pytest.approx(units, abs=.01)


def test_energy_balance_and_carry_forward():
    rows = e.net_meter([300, 0] + [0] * 10, [100] * 12, .4, 1.0)
    for r in rows:
        assert r["consumption"] == pytest.approx(r["generation"] + r["import"] - r["export"])
    # 300 made, 100 used in April, so 200 credit clears May and June, then July is billed in full
    assert [r["billed"] for r in rows[:4]] == pytest.approx([0, 0, 0, 100])


def test_ninety_percent_cap():
    rows = e.net_meter([500] * 12, [100] * 12, .4, .9)
    assert sum(r["billed"] for r in rows) == pytest.approx(120)


@pytest.mark.parametrize("kw,total", [(1, 55000), (2, 110000), (3, 138000), (6, 138000)])
def test_subsidy_steps(kw, total):
    assert sum(x["amount"] for x in e.subsidy(kw, "domestic", 1e6, R)) == total
    assert e.subsidy(kw, "general_purpose", 1e6, R) == []


def test_subsidy_never_exceeds_cost():
    assert sum(x["amount"] for x in e.subsidy(1, "domestic", 40000, R)) == 40000


def test_payback():
    a = dict(life_years=25, degradation_pct_year=0, om_per_kw_year=0)
    assert e.lifetime(50000, 10000, 1, a) == (5, 200000)
    assert e.lifetime(50000, 100, 1, a)[0] is None


def test_calculate_ranges_are_ordered():
    out = http.post("/api/calculate", json=HOME).json()
    assert out["recommended_kw"] in (1, 2, 3)  # never above the sanctioned load
    for o in out["options"]:
        assert o["low"]["generation"] <= o["mid"]["generation"] <= o["high"]["generation"]
        assert o["low"]["saving"] <= o["mid"]["saving"] + 1e-6 <= o["high"]["saving"] + 2e-6


def test_says_no_when_not_worth_it():
    out = http.post("/api/calculate", json={**HOME, "summer": 15, "other": 10, "quote": 900000, "quote_kw": 1}).json()
    assert out["recommended_kw"] is None


@pytest.mark.parametrize("bad", [{"location": "Mumbai"}, {"load_kw": 0}, {"summer": -5}, {"basis": "rupees", "other": 5}])
def test_bad_input_rejected(bad):
    assert http.post("/api/calculate", json={**HOME, **bad}).status_code == 422


def test_enquiry_needs_consent_and_desk_needs_login():
    q = dict(name="Test Person", phone="9000000000", location="Puri", category="domestic", kw=2, yearly_kwh=2600)
    assert http.post("/api/enquiries", json={**q, "consent": False}).status_code == 422
    eid = http.post("/api/enquiries", json={**q, "consent": True}).json()["id"]
    assert http.get("/api/desk").status_code == 401
    assert http.get(f"/api/desk/{eid}/phone").status_code == 401
    seen = http.get("/api/desk", auth=DESK).json()
    assert seen["enquiries"][0]["phone"] == "******0000"
    assert seen["areas"][0]["mwh"] == pytest.approx(2.6)
    assert http.put(f"/api/desk/{eid}", json={"status": "applied"}, auth=DESK).status_code == 200
    assert http.put(f"/api/desk/{eid}", json={"status": "nonsense"}, auth=DESK).status_code == 422


def bills():
    dates = pd.to_datetime(["2026-05-10", "2026-06-10", "2026-07-10", "2026-08-10"])
    return pd.DataFrame({"cons_code": "SYN1", "division": "PED,PURI", "sol_inst_pack": 0., "bill_load": 3., "sanc_load": 3.,
                         "gen_sol_met_date": pd.Timestamp("2026-06-25"), "net_sol_met_date": pd.Timestamp("2026-06-20"),
                         "pstng_date_new": dates, train.IMP: [300, 300, 200, 100], "tot_imp_units_kvh": [300, 300, 200, 100],
                         train.EXP: [0, 0, 60, 150], "tot_exp_units_kvh": [0, 0, 60, 150]})


def test_features_know_when_solar_started():
    f = train.prepare(bills().sample(frac=1, random_state=1).sort_index())
    assert f["active_days"].tolist() == [0, 0, 15, 31]
    assert f["pv"].iloc[1] == 0 and 80 < f["pv"].iloc[3] < 110  # one July in Puri is about 90 kWh per kW
    assert f["cap"].isna().all()  # a recorded size of 0 means unknown
    assert f["before_use"].iloc[3] == pytest.approx(300, abs=10)


def test_features_ignore_withheld_columns_and_row_order():
    b = bills()
    leaky = b.assign(**{train.GEN: 999., train.GROSS: 999})
    pd.testing.assert_frame_equal(train.prepare(b), train.prepare(leaky))
    flipped = train.prepare(b.iloc[::-1]).iloc[::-1].reset_index(drop=True)
    pd.testing.assert_frame_equal(train.prepare(b), flipped)


def test_pvgis_full_year_adds_up():
    year = train.pv_between(np.array(["Puri"]), np.array([365]), np.array([365]))[0]
    assert year == pytest.approx(sum(train.CITIES["Puri"]["yield"]), rel=.01)
