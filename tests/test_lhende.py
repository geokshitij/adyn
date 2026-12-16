"""The Lhende 2026 numbers reported in the paper."""
import os

import numpy as np
import pytest

from avel import Case, PacketModel

CASE = os.path.join(os.path.dirname(__file__), "..", "cases", "lhende_2026", "case.toml")


@pytest.fixture(scope="module")
def case():
    return Case.from_file(CASE)


def test_mass_point_arrivals(case):
    r = case.run_mass_point()
    model = [m for _, _, _, m in r.arrivals]
    assert np.allclose(model, [420.5, 1071.5, 3000.8, 6866.6], atol=0.5)
    assert r.rows[0]["u"] == pytest.approx(110.6, abs=0.1)


@pytest.mark.slow
def test_packet_front_times(case):
    m = PacketModel(case)                           # default: 115 packets, fixed drag per zone, to 400 min
    assert m.drag == "fixed"
    rows = m.simulate().rows
    assert np.allclose([r["front_s"] for r in rows], [418, 1041, 3137, 6684], atol=1.0)
    assert np.allclose([r["passage_10_90_min"] for r in rows], [10.5, 12.8, 18.9, 50.9], atol=0.1)
    assert np.allclose([r["share_reaching"] for r in rows], [1.0, 1.0, 1.0, 1.0], atol=0.01)


@pytest.mark.slow
def test_bed_drag_front_times():
    """The packet model of the paper: Manning bed drag (n 0.04, h at least 0.5 m) and three surface drags."""
    cb = Case.from_file(os.path.join(os.path.dirname(CASE), "case_bed_drag.toml"))
    m = PacketModel(cb)
    assert m.integrator == "analytical"
    rows = m.simulate().rows
    assert np.allclose([r["front_s"] for r in rows], [426, 1072, 2966, 6533], atol=1.0)
    assert rows[-1]["share_reaching"] == pytest.approx(0.94, abs=0.01)


@pytest.mark.slow
def test_bed_drag_front_times_rk4():
    """The same case integrated with Runge-Kutta: within 0.2 % of the analytical run."""
    cb = Case.from_file(os.path.join(os.path.dirname(CASE), "case_bed_drag.toml"))
    rows = PacketModel(cb, integrator="rk4").simulate().rows
    assert np.allclose([r["front_s"] for r in rows], [426, 1071, 2965, 6541], atol=1.0)
    assert rows[-1]["share_reaching"] == pytest.approx(0.95, abs=0.01)


def test_velocity_in_time(case):
    """The time solution: time rises along the path, the speed starts from rest, and the arrival times read from
    t(x) are those of the run. Without erosion the mass stops before the border."""
    r = case.run_mass_point()
    assert r.t[0] == 0.0 and r.u[0] == 0.0 and np.all(np.diff(r.t) >= 0)
    for name, x, obs, model in r.arrivals:
        assert np.isclose(np.interp(x - case.front_lead, r.x, r.t), model)
    r0 = case.run_mass_point(erosion=False)
    border = [p["x"] for p in case.places if p["name"] == "Border"][0]
    assert r0.x[-1] < border < r.x[-1]
