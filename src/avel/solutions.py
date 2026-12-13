"""Exact solutions of the landslide velocity equation of Pudasaini (2026).

The model is

    du/dt = alpha - beta u^2,    dx/dt = u,

with the net driving force

    alpha = g sin(zeta) - (1 - gamma) alpha_s g cos(zeta) tan(delta)
            - g cos(zeta) [((1 - gamma) K + gamma) alpha_s + (1 - alpha_s)] h_g,

where zeta is the slope angle, gamma the fluid to solid density ratio, alpha_s the solid volume fraction, delta the
basal friction angle, K the earth pressure coefficient, h_g the free-surface gradient and beta the drag [1/m].

Three regimes:
    I     alpha > 0, u0 < U = sqrt(alpha/beta): the flow speeds up towards U (tanh solutions)
    II.1  alpha > 0, u0 > U: the flow slows down towards U (coth solutions)
    II.2  alpha < 0: the flow slows down and stops (tan solutions)

Reference: S. P. Pudasaini (2026), The complete landslide velocity, Eur. Phys. J. Plus 141, 801,
https://doi.org/10.1140/epjp/s13360-026-07969-y
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

G = 9.81


def alpha_net(zeta_deg, delta_deg, gamma, alpha_s, K=1.0, h_g=0.0, g=G):
    """Net driving force alpha [m/s2] on a slope of angle zeta_deg."""
    z = np.radians(zeta_deg)
    gx, gz = g * np.sin(z), g * np.cos(z)
    return gx - (1 - gamma) * alpha_s * gz * np.tan(np.radians(delta_deg)) - gz * pressure_factor(gamma, alpha_s, K) * h_g


def pressure_factor(gamma, alpha_s, K=1.0):
    """The factor ((1 - gamma) K + gamma) alpha_s + (1 - alpha_s) of the free-surface gradient term."""
    return ((1 - gamma) * K + gamma) * alpha_s + (1 - alpha_s)


def limit_speed(alpha, beta):
    """U = sqrt(alpha/beta), the speed at which drag balances the driving force (alpha > 0)."""
    return np.sqrt(alpha / beta)


# ---- velocity along the path ----
def u_of_x(x, x0, u0, alpha, beta):
    """Velocity at distance x >= x0: u^2 = alpha/beta + (u0^2 - alpha/beta) exp(-2 beta (x - x0)). Zero after a halt."""
    e = np.exp(-2 * beta * (np.asarray(x, float) - x0))
    if alpha > 0:
        return np.sqrt(alpha / beta * (1 - (1 - beta / alpha * u0 ** 2) * e))
    if alpha < 0:
        ad = -alpha
        return np.sqrt(np.clip(ad / beta * (-1 + (1 + beta / ad * u0 ** 2) * e), 0, None))
    return u0 * np.sqrt(e)


def halt_distance(u0, alpha, beta):
    """Distance at which the velocity reaches zero; inf if the flow never stops."""
    if alpha >= 0:
        return np.inf
    return np.log(1 + beta * u0 ** 2 / -alpha) / (2 * beta)


# ---- velocity and position in time ----
def u_of_t(t, t0, u0, alpha, beta):
    """Velocity at time t of a mass that has velocity u0 at time t0."""
    tau = np.asarray(t, float) - t0
    if alpha > 0:
        c = np.sqrt(alpha / beta); r = u0 / c; s = np.sqrt(alpha * beta)
        if r < 1:
            return c * np.tanh(s * tau + np.arctanh(r))
        if r == 1:
            return np.full_like(tau, c)
        return c / np.tanh(s * tau + np.arctanh(1 / r))
    if alpha < 0:
        ad = -alpha; c = np.sqrt(ad / beta); s = np.sqrt(ad * beta)
        tau = np.minimum(tau, np.arctan(u0 / c) / s)
        return np.clip(-c * np.tan(s * tau + np.arctan(-u0 / c)), 0, None)
    return u0 / (1 + beta * u0 * tau)


def _lncosh(a):
    a = np.abs(a)
    return a + np.log1p(np.exp(-2 * a)) - np.log(2)


def _lnsinh(a):
    a = np.asarray(a, float)
    return a + np.log1p(-np.exp(-2 * a)) - np.log(2)


def x_of_t(t, t0, x0, u0, alpha, beta):
    """Position at time t, the time integral of u_of_t."""
    tau = np.asarray(t, float) - t0
    if alpha > 0:
        c = np.sqrt(alpha / beta); r = u0 / c; s = np.sqrt(alpha * beta)
        if r < 1:
            a = np.arctanh(r)
            return x0 + (_lncosh(s * tau + a) - _lncosh(a)) / beta
        if r == 1:
            return x0 + c * tau
        a = np.arctanh(1 / r)
        return x0 + (_lnsinh(s * tau + a) - _lnsinh(a)) / beta
    if alpha < 0:
        ad = -alpha; s = np.sqrt(ad * beta); a = np.arctan(u0 * np.sqrt(beta / ad))
        tau = np.minimum(tau, a / s)
        return x0 + (np.log(np.cos(a - s * tau)) - np.log(np.cos(a))) / beta
    return x0 + np.log1p(beta * u0 * tau) / beta


def t_to_velocity(u1, u0, alpha, beta):
    """Time to go from velocity u0 to u1."""
    if alpha > 0:
        c = np.sqrt(alpha / beta); s = np.sqrt(alpha * beta)
        if u0 < c:
            return (np.arctanh(u1 / c) - np.arctanh(u0 / c)) / s
        if u0 == c:
            return 0.0 if u1 == c else np.inf
        return (np.arctanh(c / u1) - np.arctanh(c / u0)) / s
    if alpha < 0:
        ad = -alpha; c = np.sqrt(ad / beta); s = np.sqrt(ad * beta)
        return (np.arctan(-u1 / c) - np.arctan(-u0 / c)) / s
    return (1 / u1 - 1 / u0) / beta


def t_over_distance(L, u0, alpha, beta):
    """Time to travel a distance L from velocity u0; inf if the flow stops before L.

    The position solution is solved for t in logarithmic form, so the result stays exact on long sections where the
    velocity has reached U to machine precision."""
    if L <= 0:
        return 0.0
    bL = beta * L
    if alpha > 0:
        c = np.sqrt(alpha / beta); s = np.sqrt(alpha * beta)
        if u0 < c:
            a = np.arctanh(u0 / c); lx = _lncosh(a) + bL
            return (lx + np.log1p(np.sqrt(-np.expm1(-2 * lx))) - a) / s
        if u0 == c:
            return L / c
        a = np.arctanh(c / u0); ly = _lnsinh(a) + bL
        return (ly + np.log1p(np.sqrt(1 + np.exp(-2 * ly))) - a) / s
    if alpha < 0:
        ad = -alpha; c = np.sqrt(ad / beta); s = np.sqrt(ad * beta); a = np.arctan(u0 / c)
        larg = np.log(np.cos(a)) + bL
        if larg > 1e-12:
            return np.inf
        return (a - np.arccos(min(np.exp(larg), 1.0))) / s
    if u0 <= 0 or bL > 700:
        return np.inf
    return np.expm1(bL) / (beta * u0)


# ---- a path of straight sections ----
@dataclass
class Section:
    length: float          # m along the path, over the ground
    alpha: float           # m/s2
    beta: float            # 1/m
    name: str = ""


def regime(u0, alpha, beta):
    if alpha > 0:
        return "I" if u0 < np.sqrt(alpha / beta) else "II.1"
    return "II.2"


def march(sections, u0=0.0):
    """Mass point down a path of sections: the end velocity of one section is the start velocity of the next.
    Returns one row per section end, or at the halt: dict(name, x, t, u, regime, halted)."""
    rows = []
    x = t = 0.0
    u = u0
    for s in sections:
        reg = regime(u, s.alpha, s.beta)
        L_halt = halt_distance(u, s.alpha, s.beta)
        if L_halt <= s.length:
            t += t_to_velocity(0.0, u, s.alpha, s.beta); x += L_halt
            rows.append(dict(name=s.name, x=x, t=t, u=0.0, regime=reg, halted=True))
            return rows
        u1 = float(u_of_x(x + s.length, x, u, s.alpha, s.beta))
        t += t_over_distance(s.length, u, s.alpha, s.beta)
        x += s.length; u = u1
        rows.append(dict(name=s.name, x=x, t=t, u=u, regime=reg, halted=False))
    return rows


def track(sections, u0=0.0, n=200):
    """Velocity and time along the path, n points per section: arrays x [m], u [m/s], t [s]."""
    X, U, T = [], [], []
    x = t = 0.0
    u = u0
    for s in sections:
        L = min(s.length, halt_distance(u, s.alpha, s.beta))
        xs = np.linspace(0, L, n)
        us = u_of_x(x + xs, x, u, s.alpha, s.beta)
        ts = np.array([t + t_over_distance(d, u, s.alpha, s.beta) for d in xs])
        X += list(x + xs); U += list(us); T += list(ts)
        x += L; t = ts[-1]; u = float(us[-1])
        if u <= 0 or L < s.length:
            break
    return np.array(X), np.array(U), np.array(T)


def general(t, y, s0, alpha, beta):
    """Velocity field at time t from an initial velocity profile u(x, 0) = s0(x) in one section. Each material point
    starting at y moves as a mass point with u0 = s0(y). Returns (x, u) over y."""
    y = np.asarray(y, float)
    u0 = s0(y)
    x = np.array([x_of_t(t, 0.0, yi, ui, alpha, beta) for yi, ui in zip(y, u0)])
    u = np.array([u_of_t(t, 0.0, ui, alpha, beta) for ui in u0])
    return x, u
