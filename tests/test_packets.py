import copy
import os

import numpy as np
import pytest
from scipy.integrate import trapezoid

from avel import Case, PacketModel
from avel import solutions as S

CASE = os.path.join(os.path.dirname(__file__), "..", "cases", "lhende_2026", "case.toml")
VOELLMY = os.path.join(os.path.dirname(__file__), "..", "cases", "lhende_2026", "case_entrain.toml")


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


def test_fixed_drag_is_the_default(case):
    """A case with packet_beta in its zones runs with that constant drag, whatever the depth."""
    m = PacketModel(case, n=11, push=False)
    assert m.drag == "fixed"
    x = np.array([500.0, 30e3, 60e3]); u = np.array([10.0, 10.0, 10.0]); mv = np.ones(3, bool)
    _, du = m._rhs(x, u, mv)
    k = m.section_of(x)
    assert np.allclose(du, m.alpha[k] - m.beta_p[k] * 100.0)
    assert m.beta_p[m.section_of(np.array([500.0]))][0] == pytest.approx(case.params()["packet_beta_upper"])


def test_fixed_drag_equals_section_drag_with_the_same_values(case):
    """Fixed packet drags set to the mass-point drags give the run of drag="section"."""
    m = PacketModel(case, n=11, dt=0.5)
    m.beta_p = m.beta.copy()
    a = m.simulate().arrivals
    b = PacketModel(case, n=11, dt=0.5, drag="section").simulate().arrivals
    assert np.allclose(a, b, equal_nan=True)


def test_voellmy_drag():
    """drag = "voellmy": beta = g / (xi h), used when the zones set xi and no packet_beta."""
    m = PacketModel(Case.from_file(VOELLMY), n=11)
    assert m.drag == "voellmy"
    x = np.array([500.0]); u = np.array([10.0]); mv = np.array([True])
    m.push = False
    _, du = m._rhs(x, u, mv)
    k = m.section_of(x)
    assert du[0] == pytest.approx(m.alpha[k][0] - S.G / (m.xi[k][0] * m.h_min) * 100.0)


def test_missing_drag_is_an_error(case):
    with pytest.raises(ValueError):
        PacketModel(case, n=11, drag="voellmy")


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


def test_bed_drag_slows_thin_flow_more(case):
    """With bed_manning_n set, the drag is beta + g n^2 / h^(4/3): larger where the flow is thin, and beta alone where
    it is very deep. Without the key the drag is unchanged."""
    c = copy.deepcopy(case)
    c.cfg.setdefault("packets", {})["bed_manning_n"] = 0.03
    m0 = PacketModel(case, n=11, push=False)
    m1 = PacketModel(c, n=11, push=False)
    assert m0.bed_drag is None and m1.bed_drag == pytest.approx(9.81 * 0.03 ** 2)
    x = np.linspace(30e3, 31e3, 11); u = np.full(11, 10.0); mv = np.ones(11, bool)
    h, _ = m1.depth_and_slope(x, x, mv)
    _, du0 = m0._rhs(x, u, mv); _, du1 = m1._rhs(x, u, mv)
    extra = (du0 - du1) / u ** 2                        # the added drag per packet
    assert np.allclose(extra, m1.bed_drag / np.maximum(h, m1.h_min) ** (4.0 / 3.0))


def test_width_slope_is_zero_for_a_constant_width(case):
    """width_slope adds -h W'/W to the surface slope; with a constant width nothing changes."""
    c = copy.deepcopy(case)
    c.cfg.setdefault("packets", {})["width_slope"] = True
    m0 = PacketModel(case, n=81); m1 = PacketModel(c, n=81)
    for m in (m0, m1):
        m.w_w = np.full_like(m.w_w, 300.0); m.face_end = -np.inf
    rng = np.random.default_rng(3)
    x = np.sort(rng.uniform(5e3, 40e3, 81)); mv = np.ones(81, bool)
    xq = np.linspace(0, 45e3, 2001)
    assert np.allclose(m0.depth_and_slope(xq, x, mv)[1], m1.depth_and_slope(xq, x, mv)[1])
    m1.w_w = np.linspace(200.0, 400.0, len(m1.w_w))     # widening: the surface slope drops by h W'/W
    h, dh = m1.depth_and_slope(xq, x, mv)
    m1.width_slope = False
    _, dh0 = m1.depth_and_slope(xq, x, mv)
    inner = (xq > 1e3) & (xq < 44e3)
    assert np.all(dh[inner] < dh0[inner] + 1e-12) and np.any(dh[inner] < dh0[inner] - 1e-9)


def test_front_speed_is_recorded(case):
    m = PacketModel(case, n=21, dt=1.0)
    res = m.simulate()
    assert res.front_speed.shape == (len(case.places),)
    assert np.all(np.isfinite(res.front_speed) == np.isfinite(m.front_times(res)))


def test_exact_step_matches_a_fine_integration():
    """avel.exact against a fine explicit integration, for the tanh, coth, tan and alpha = 0 branches."""
    from avel import exact
    for a, b, u0 in ((0.5, 1e-3, 0.0), (0.5, 1e-3, 40.0), (-0.3, 1e-3, 30.0), (0.0, 1e-3, 20.0)):
        u, x, dt = u0, 0.0, 1e-3
        for _ in range(30000):
            du = a - b * u * u
            if u <= 0 and du < 0:
                du = 0.0
            x += u * dt; u = max(u + du * dt, 0.0)
        ue, xe = exact.step(np.array([a]), np.array([b]), np.array([u0]), 30.0)
        assert ue[0] == pytest.approx(u, abs=0.02)
        assert xe[0] == pytest.approx(x, rel=2e-3, abs=0.5)
        if xe[0] > 1.0:
            assert exact.time_to(np.array([0.5 * xe[0]]), np.array([a]), np.array([b]), np.array([u0]))[0] < 30.0


def test_analytical_packets_follow_the_exact_solution_without_push(case):
    """With the push off and the section drag, the analytical integrator gives each packet the mass-point solution."""
    m = PacketModel(case, n=11, dt=0.25, drag="section", push=False, integrator="analytical")
    res = m.simulate()
    secs = case.sections()
    for i in (0, 5, 10):
        x0 = m.release.packets(11)[i]
        s = copy.deepcopy(secs); s[0].length -= x0
        xt, _, tt = S.track(s, 0.0, 2000)
        for j, p in enumerate(case.places):
            assert abs(res.arrivals[i, j] - np.interp(p["x"] - x0, xt, tt)) < 0.5


def test_unknown_integrator_is_an_error(case):
    with pytest.raises(ValueError):
        PacketModel(case, n=11, integrator="euler")
