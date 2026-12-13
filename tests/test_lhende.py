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
    assert np.allclose(model, [424.6, 1044.8, 3011.4, 6954.4], atol=0.5)
    assert r.rows[0]["u"] == pytest.approx(96.0, abs=0.1)


@pytest.mark.slow
def test_packet_front_times(case):
    m = PacketModel(case)                           # default: 115 packets, width smoothed over 3 km, no special gorge drag
    rows = m.simulate().rows
    assert np.allclose([r["front_s"] for r in rows], [429.7, 1078.5, 2927.8, 6564.8], atol=1.0)
    assert np.allclose([r["passage_10_90_min"] for r in rows], [18.3, 33.2, 53.6, 26.0], atol=0.1)
    assert np.allclose([r["share_reaching"] for r in rows], [1.0, 1.0, 0.90, 0.38], atol=0.01)
