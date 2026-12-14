"""Arrival times for a range of drag."""
import os

import numpy as np
import pytest

from avel import Case, PacketModel
from avel import drag_range as R

DIR = os.path.join(os.path.dirname(__file__), "..", "cases")
LHENDE = os.path.join(DIR, "lhende_2026", "case.toml")
CHAMOLI = os.path.join(DIR, "chamoli_2021", "case.toml")


@pytest.fixture(scope="module")
def case():
    return Case.from_file(LHENDE)


def test_factor_one_is_the_case(case):
    a = [m for _, _, _, m in case.run_mass_point().arrivals]
    b = [m for _, _, _, m in R.scaled_case(case, 1.0).run_mass_point().arrivals]
    assert a == b


def test_every_drag_is_scaled(case):
    s = R.scaled_case(case, 2.0)
    assert np.allclose([x.beta for x in s.sections()], [2 * x.beta for x in case.sections()])     # numbers and parameters
    assert np.allclose(PacketModel(s, n=5).beta_p, 2 * PacketModel(case, n=5).beta_p)
    assert np.allclose([x.alpha for x in s.sections()], [x.alpha for x in case.sections()])       # nothing else changes


def test_factors(case):
    f = R.factors(case)
    assert f[0] == pytest.approx(1.0) and f[-1] == pytest.approx(4.4) and len(f) == 5
    f = R.factors(case, 0.5, 2.0, 4)                  # the command line wins; 1 is added
    assert np.any(np.isclose(f, 1.0)) and f[0] == 0.5 and f[-1] == 2.0


def test_more_drag_arrives_later():
    c = Case.from_file(CHAMOLI)
    res = R.run_range(c, [0.5, 1.0, 2.0], n=11, dt=1.0)
    assert np.all(np.diff(res.mass_point_s, axis=0) > 0)
    assert np.all(np.diff(res.packets_s, axis=0) > 0)
    rows = res.rows()
    assert all(r["packets_min_s"] < r["packets_max_s"] for r in rows)
