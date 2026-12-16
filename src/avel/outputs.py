"""Run outputs: fields along the path in time, hydrographs at places, peaks and arrival times along the path."""
from __future__ import annotations

import csv
import json
import os

import numpy as np


def fields(model, res, dx=100.0):
    """Depth h [m], velocity u [m/s] and discharge q = h u W [m3/s] on a regular grid along the path at the saved times.
    Returns (x [m], t [s], h, u, q) with h, u, q of shape (time, x)."""
    x = np.arange(np.floor(model.release.crown / dx) * dx, model.edges[-1] + dx, dx)
    W = model.width(x)
    H = np.zeros((len(res.t), len(x))); U = np.zeros_like(H)
    for i, (xp, up, mv) in enumerate(zip(res.x, res.u, res.moving)):
        if mv.sum() < 2:
            continue
        h, _ = model.depth_and_slope(x, xp, mv, res.vol_at(i))
        H[i] = h
        U[i] = np.where(h > 0.01, model.velocity_field(x, xp, up, mv, res.vol_at(i)), 0.0)
    return x, res.t, H, U, H * U * W


def passage(res, x, fractions=(0.05, 0.10, 0.90)):
    """Time [s] by which each fraction of the packets has passed each position x (nan if never), from the saved
    positions: an array of shape (fractions, x)."""
    passed = (res.x[:, :, None] >= x[None, None, :]).mean(axis=1)          # (time, x)
    out = np.full((len(fractions), len(x)), np.nan)
    for k, f in enumerate(fractions):
        hit = passed >= f
        first = hit.argmax(axis=0)
        out[k] = np.where(hit.any(axis=0), res.t[first], np.nan)
    return out


def write_netcdf(path, x, t, h, u, q, title="", volumes=None):
    """NetCDF 3 file with variables h, u, q on dimensions (time, x). `volumes` (released, entrained and final volume
    [m3], as in PacketResult.volumes) are written as global attributes."""
    from scipy.io import netcdf_file
    with netcdf_file(path, "w") as f:
        f.title = title
        for k, val in (volumes or {}).items():
            setattr(f, "volume_" + k, float(val))
        f.createDimension("time", len(t)); f.createDimension("x", len(x))
        for name, data, unit, long in (("time", t, "s", "time after the release"),
                                       ("x", x, "m", "travel distance along the path from the centre of mass")):
            v = f.createVariable(name, "f8", (name,)); v[:] = data; v.units = unit; v.long_name = long
        for name, data, unit, long in (("h", h, "m", "flow depth"), ("u", u, "m s-1", "flow velocity"),
                                       ("q", q, "m3 s-1", "discharge")):
            v = f.createVariable(name, "f4", ("time", "x")); v[:] = data.astype(np.float32); v.units = unit; v.long_name = long


def write_hydrographs(path, case, x, t, h, u, q):
    """CSV: time and, at each observation place, depth, velocity and discharge."""
    cols = [int(np.argmin(np.abs(x - p["x"]))) for p in case.places]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["t_s"] + [f"{p['name']}_{v}" for p in case.places for v in ("h_m", "u_ms", "q_m3s")])
        for i, ti in enumerate(t):
            w.writerow([f"{ti:.0f}"] + [f"{a[i, j]:.3f}" for j in cols for a in (h, u, q)])


def write_along_path(path, res, x, h, u, q, step=10):
    """CSV every `step` grid points: peak depth, velocity and discharge, front arrival and 10-90 % passage time."""
    tp = passage(res, x)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["x_km", "peak_h_m", "peak_u_ms", "peak_q_m3s", "front_min", "passage_10_90_min"])
        for j in range(0, len(x), step):
            fr = tp[0, j] / 60 if np.isfinite(tp[0, j]) else np.nan
            pas = (tp[2, j] - tp[1, j]) / 60 if np.isfinite(tp[2, j]) else np.nan
            w.writerow([f"{x[j] / 1e3:.2f}", f"{h[:, j].max():.2f}", f"{u[:, j].max():.2f}", f"{q[:, j].max():.0f}",
                        f"{fr:.2f}", f"{pas:.2f}"])


def summary(mp, model=None, res=None):
    """Arrival times and errors of the mass point and, if given, of the packets with snapshots of depth and length."""
    out = dict(mass_point=dict(params=mp.params,
                               arrivals=[dict(place=n, x_m=x, observed_s=o, model_s=m) for n, x, o, m in mp.arrivals],
                               sections=mp.rows))
    if res is not None:
        out["packets"] = dict(n=model.n, dt_s=model.dt, rows=res.rows, volumes=res.volumes,
                              snapshots=[model.snapshot(res, m) for m in (1, 5, 20, 60)])
    return out


def write_run(folder, case, mp, model=None, res=None):
    """Write results.json, mass_point.csv (t, x, u of the centre of mass) and, with a packet run, fields.nc,
    hydrographs.csv and along_path.csv to folder."""
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "results.json"), "w", encoding="utf-8") as f:
        json.dump(summary(mp, model, res), f, indent=1, default=float)
    with open(os.path.join(folder, "mass_point.csv"), "w", newline="", encoding="utf-8") as f:     # velocity in space and time
        w = csv.writer(f)
        w.writerow(["t_s", "x_m", "u_ms"])
        for ti, xi, ui in zip(mp.t, mp.x, mp.u):
            w.writerow([f"{ti:.2f}", f"{xi:.1f}", f"{ui:.3f}"])
    if res is not None:
        x, t, h, u, q = fields(model, res)
        write_netcdf(os.path.join(folder, "fields.nc"), x, t, h, u, q, case.name, res.volumes)
        write_hydrographs(os.path.join(folder, "hydrographs.csv"), case, x, t, h, u, q)
        write_along_path(os.path.join(folder, "along_path.csv"), res, x, h, u, q)
