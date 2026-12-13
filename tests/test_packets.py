import copy
import os

import numpy as np
import pytest
from scipy.integrate import trapezoid

from avel import Case, PacketModel
from avel import solutions as S

CASE = os.path.join(os.path.dirname(__file__), "..", "cases", "lhende_2026", "case.toml")


@pytest.fixture(scope="module")
def case():
    return Case.from_file(CASE)


def test_initial_depth_holds_the_volume(case):
    m = PacketModel(case, n=81)
    x, h = m.release.depth()
    assert abs(trapezoid(h, x) * m.release.width / m.release.volume - 1) < 1e-12
    x0 = m.release.packets(81)
    assert np.all(np.diff(x0) > 0) and m.release.crown < x0[0] and x0[-1] < m.release.toe


def test_depth_times_width_is_the_moving_volume(case):
    m = PacketModel(case, n=81)
    rng = np.random.default_rng(1)
    x = np.sort(rng.uniform(5e3, 40e3, 81)); mv = np.ones(81, bool); mv[:10] = False
    xq = np.linspace(-10e3, 60e3, 200001)
    h, dh = m.depth_and_slope(xq, x, mv)
    assert abs(trapezoid(h * m.width(xq), xq) / (mv.sum() * m.vp) - 1) < 1e-6


def test_surface_slope(case):
    """The surface slope is the kernel derivative of the packet volume per unit width (the change of the width
    itself is not part of the push); with a constant width it equals dh/dx."""
    m = PacketModel(case, n=81)
    m.w_w = np.full_like(m.w_w, 300.0); m.face_end = -np.inf
    rng = np.random.default_rng(2)
    x = np.sort(rng.uniform(5e3, 40e3, 81)); mv = np.ones(81, bool)
    xq = np.linspace(0, 45e3, 90001)
    h, dh = m.depth_and_slope(xq, x, mv)
    assert np.max(np.abs(dh - np.gradient(h, xq))[1:-1]) < 1e-4 * np.max(np.abs(dh))


def test_width(case):
    m = PacketModel(case, n=11)
    assert m.width(np.array([0.0]))[0] == pytest.approx(m.release.width)
    assert m.width(np.array([m.w_x[5]]))[0] == pytest.approx(m.w_w[5])


def test_voellmy_drag(case):
    m = PacketModel(case, n=11)
    x = np.array([500.0]); u = np.array([10.0]); mv = np.array([True])
    m.push = False
    _, du = m._rhs(x, u, mv)
    k = m.section_of(x)
    assert du[0] == pytest.approx(m.alpha[k][0] - S.G / (m.xi[k][0] * m.h_min) * 100.0)


def test_packets_follow_the_exact_solution_without_push(case):
    """With the push off and the section drag, each packet is a mass point started at its own position."""
    m = PacketModel(case, n=11, dt=0.25, drag="section", push=False)
    res = m.simulate()
    secs = case.sections()
    for i in (0, 5, 10):
        x0 = m.release.packets(11)[i]
        s = copy.deepcopy(secs); s[0].length -= x0
        xt, _, tt = S.track(s, 0.0, 2000)
        for j, p in enumerate(case.places):
            assert abs(res.arrivals[i, j] - np.interp(p["x"] - x0, xt, tt)) < 0.5
