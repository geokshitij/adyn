"""The Chamoli 2021 case: the Lhende 2026 friction rule and material, drags fitted to Chamoli."""
import os

import numpy as np
import pytest

from avel import Case, PacketModel

CASE = os.path.join(os.path.dirname(__file__), "..", "cases", "chamoli_2021", "case.toml")
LHENDE = os.path.join(os.path.dirname(__file__), "..", "cases", "lhende_2026", "case.toml")


@pytest.fixture(scope="module")
def case():
    return Case.from_file(CASE)


def test_case_loads(case):
    assert [p["name"] for p in case.places] == ["Valley floor", "Dhauliganga", "Tapovan", "Joshimath"]
    assert case.cfg["release"]["volume_m3"] == pytest.approx(26.9e6)
    lhende = Case.from_file(LHENDE)
    assert sorted(case.params()) == sorted(lhende.params())
    assert [z["delta"] for z in case.zones] == [25.0, 15.0, 1.0, 1.0]
    assert case.cfg["erosion"] == lhende.cfg["erosion"]


def test_mass_point_fitted(case):
    r = case.run_mass_point()
    assert np.allclose([m for _, _, _, m in r.arrivals], [54.8, 642.6, 1094.6, 2126.7], atol=0.5)


def test_mass_point_blind(case):
    r = case.run_mass_point(Case.from_file(LHENDE).params())     # Lhende drags
    assert np.allclose([m for _, _, _, m in r.arrivals], [45.4, 387.6, 645.3, 1258.8], atol=0.5)


def test_packets_run_coarse(case):
    rows = PacketModel(case, n=21, dt=1.0).simulate().rows
    assert all(np.isfinite(r["front_s"]) for r in rows)
    assert np.all(np.diff([r["front_s"] for r in rows]) > 0)


@pytest.mark.slow
def test_packet_front_times(case):
    rows = PacketModel(case).simulate().rows
    assert np.allclose([r["front_s"] for r in rows], [55.6, 632.9, 1025.0, 2195.1], atol=1.0)
