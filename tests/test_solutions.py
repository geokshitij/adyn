import numpy as np
import pytest

from avel import solutions as S

CASES = [(5.06, 4e-4, 0.0), (0.6, 4e-4, 96.0), (-0.14, 8e-4, 50.0), (2.0, 1e-3, 20.0)]   # I, II.1, II.2, I


def test_limit_speed():
    a, b = 5.06, 4e-4
    u = S.u_of_t(1e4, 0.0, 0.0, a, b)
    assert abs(u - S.limit_speed(a, b)) < 1e-9


@pytest.mark.parametrize("a,b,u0", CASES)
def test_position_is_integral_of_velocity(a, b, u0):
    t = np.linspace(0, 60, 60001)
    x = S.x_of_t(t, 0.0, 0.0, u0, a, b)
    u = S.u_of_t(t, 0.0, u0, a, b)
    assert np.max(np.abs(np.gradient(x, t) - u)[1:-1]) < 1e-5   # central differences, interior points


@pytest.mark.parametrize("a,b,u0", CASES)
def test_velocity_in_space_and_time_agree(a, b, u0):
    t = np.linspace(0, 40, 41)
    x = S.x_of_t(t, 0.0, 0.0, u0, a, b)
    assert np.max(np.abs(S.u_of_x(x, 0.0, u0, a, b) - S.u_of_t(t, 0.0, u0, a, b))) < 1e-8


@pytest.mark.parametrize("a,b,u0", CASES)
def test_time_over_distance_inverts_position(a, b, u0):
    for t in (1.0, 10.0, 30.0):
        L = float(S.x_of_t(t, 0.0, 0.0, u0, a, b))
        if a < 0 and t > np.arctan(u0 * np.sqrt(b / -a)) / np.sqrt(-a * b):
            continue
        assert abs(S.t_over_distance(L, u0, a, b) - t) < 1e-6


def test_halt():
    a, b, u0 = -0.5, 1e-3, 30.0
    L = S.halt_distance(u0, a, b)
    assert S.u_of_x(L, 0.0, u0, a, b) < 1e-6
    rows = S.march([S.Section(2 * L, a, b)], u0)
    assert rows[-1]["halted"] and abs(rows[-1]["x"] - L) < 1e-9


def test_alpha_on_the_face():
    a = S.alpha_net(39.755, 25.0, 0.4074, 0.60, 1.0, -0.005)
    assert abs(a - 5.0608) < 1e-3
