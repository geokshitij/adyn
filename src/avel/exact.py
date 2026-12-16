"""Exact motion of a mass point with constant driving force and drag (Pudasaini's velocity in time).

    du/dt = alpha - beta u^2,    dx/dt = u,    beta > 0, u >= 0.

alpha > 0, u < u_inf = sqrt(alpha / beta):  u = u_inf tanh(sqrt(alpha beta) t + phi),  phi = artanh(u0 / u_inf)
alpha > 0, u > u_inf:                       u = u_inf coth(sqrt(alpha beta) t + phi),  phi = arcoth(u0 / u_inf)
alpha < 0:                                  u = c tan(phi - sqrt(-alpha beta) t),       c = sqrt(-alpha / beta),
                                            phi = arctan(u0 / c); the mass stops at t = phi / sqrt(-alpha beta)
alpha = 0:                                  u = u0 / (1 + beta u0 t)

The distance is the integral of u, for example x = ln[cosh(sqrt(alpha beta) t + phi) / cosh(phi)] / beta for the tanh
branch. time_to inverts x(t). All functions work on numpy arrays.
"""
import numpy as np

EPS = 1e-12
_LN2 = np.log(2.0)


def _lncosh(y):
    y = np.abs(y)
    return y + np.log1p(np.exp(-2.0 * y)) - _LN2


def _lnsinh(y):                     # y > 0
    return y + np.log1p(-np.exp(-2.0 * y)) - _LN2


def step(alpha, beta, u, dt):
    """Speed and distance after the time dt [s], for constant alpha [m/s2] and beta [1/m], from the speed u >= 0."""
    a = np.asarray(alpha, float); b = np.maximum(np.asarray(beta, float), EPS); u = np.maximum(np.asarray(u, float), 0.0)
    a, b, u = np.broadcast_arrays(a, b, u)
    d = np.broadcast_to(np.asarray(dt, float), u.shape)
    u1 = np.zeros(u.shape); dx = np.zeros(u.shape)
    pos, neg = a > EPS, a < -EPS
    zer = ~(pos | neg)
    if pos.any():
        c = np.sqrt(a[pos] / b[pos]); k = np.sqrt(a[pos] * b[pos]); r = u[pos] / c; bb = b[pos]; dd = d[pos]
        uu = np.empty_like(c); xx = np.empty_like(c)
        s = r < 1 - 1e-9
        f = np.arctanh(r[s]); y = f + k[s] * dd[s]
        uu[s] = c[s] * np.tanh(y); xx[s] = (_lncosh(y) - _lncosh(f)) / bb[s]
        p = r > 1 + 1e-9
        f = np.arctanh(1.0 / r[p]); y = f + k[p] * dd[p]
        uu[p] = c[p] / np.tanh(y); xx[p] = (_lnsinh(y) - _lnsinh(f)) / bb[p]
        e = ~(s | p)
        uu[e] = c[e]; xx[e] = c[e] * dd[e]
        u1[pos] = uu; dx[pos] = xx
    if neg.any():
        c = np.sqrt(-a[neg] / b[neg]); k = np.sqrt(-a[neg] * b[neg]); bb = b[neg]; dd = d[neg]
        f = np.arctan(u[neg] / c); ts = f / k; tau = np.minimum(dd, ts)
        u1[neg] = np.where(dd < ts, c * np.tan(f - k * dd), 0.0)
        dx[neg] = (np.log(np.maximum(np.cos(f - k * tau), 1e-300)) - np.log(np.cos(f))) / bb
    if zer.any():
        bu = b[zer] * u[zer]
        u1[zer] = u[zer] / (1.0 + bu * d[zer]); dx[zer] = np.log1p(bu * d[zer]) / b[zer]
    return np.maximum(u1, 0.0), np.maximum(dx, 0.0)


def time_to(dist, alpha, beta, u):
    """Time [s] to travel the distance dist > 0 [m] for constant alpha and beta from the speed u (inf if never)."""
    L = np.asarray(dist, float); a = np.asarray(alpha, float); b = np.maximum(np.asarray(beta, float), EPS)
    u = np.maximum(np.asarray(u, float), 0.0)
    L, a, b, u = np.broadcast_arrays(L, a, b, u)
    out = np.full(u.shape, np.inf)
    pos, neg = a > EPS, a < -EPS
    zer = ~(pos | neg)
    if pos.any():
        c = np.sqrt(a[pos] / b[pos]); k = np.sqrt(a[pos] * b[pos]); r = u[pos] / c; bl = b[pos] * L[pos]
        tt = np.empty_like(c)
        s = r < 1 - 1e-9
        f = np.arctanh(r[s]); z = _lncosh(f) + bl[s]
        tt[s] = (z + np.log1p(np.sqrt(np.maximum(1.0 - np.exp(-2.0 * z), 0.0))) - f) / k[s]     # acosh(e^z)
        p = r > 1 + 1e-9
        f = np.arctanh(1.0 / r[p]); z = _lnsinh(f) + bl[p]
        tt[p] = (z + np.log1p(np.sqrt(1.0 + np.exp(-2.0 * z))) - f) / k[p]                     # asinh(e^z)
        e = ~(s | p)
        tt[e] = L[pos][e] / c[e]
        out[pos] = tt
    if neg.any():
        c = np.sqrt(-a[neg] / b[neg]); k = np.sqrt(-a[neg] * b[neg]); bl = b[neg] * L[neg]
        f = np.arctan(u[neg] / c); q = np.cos(f) * np.exp(bl)
        out[neg] = np.where(q < 1.0, (f - np.arccos(np.minimum(q, 1.0))) / k, np.inf)
    if zer.any():
        uz = u[zer]; bz = b[zer]
        out[zer] = np.where(uz > 0, np.expm1(bz * L[zer]) / np.maximum(bz * uz, EPS), np.inf)
    return out
