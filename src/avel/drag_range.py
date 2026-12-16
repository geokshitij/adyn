"""Arrival times and velocity for a range of drag.

Every drag of the case (the zone keys `beta` and `packet_beta`, numbers or free parameters) is multiplied by the same
factor f, and the case is run for factors from f_low to f_high. The velocity scales roughly as 1/sqrt(f), so a larger
drag gives later arrivals. The range of a case is set in its file,

    [range]
    factor = [1.0, 4.4]     # low and high factor on every drag
    n = 5                   # runs from low to high, spaced evenly in log(f)

or on the command line (`avel range case.toml --factor 1 4.4`). Without either, the factors are 0.5 to 2.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np

from .case import Case
from .packets import PacketModel

DRAG_KEYS = ("beta", "packet_beta")
DEFAULT_FACTORS = (0.5, 2.0)


def scaled_case(case, f):
    """A copy of the case with every drag multiplied by f."""
    cfg = copy.deepcopy(case.cfg)
    params = cfg.get("parameters", {})
    names = set()
    for d in [cfg.get("defaults", {})] + cfg.get("zone", []):
        for k in DRAG_KEYS:
            v = d.get(k)
            if isinstance(v, str):
                names.add(v)
            elif v is not None:
                d[k] = float(v) * f
    for nm in names:
        params[nm]["start"] = float(params[nm]["start"]) * f
    return Case(cfg, case.base)


def factors(case, low=None, high=None, n=None):
    """The drag factors of the run: command line first, then the [range] of the case file, then 0.5 to 2."""
    rng = case.cfg.get("range", {})
    lo, hi = rng.get("factor", DEFAULT_FACTORS)
    lo = lo if low is None else low
    hi = hi if high is None else high
    n = int(n or rng.get("n", 5))
    f = np.geomspace(lo, hi, n)
    if lo <= 1.0 <= hi and not np.any(np.isclose(f, 1.0)):     # always include the case itself
        f = np.sort(np.r_[f, 1.0])
    return f


@dataclass
class RangeResult:
    factors: np.ndarray
    places: list            # place names
    observed_s: np.ndarray
    mass_point_s: np.ndarray        # (factor, place) arrival of the mass point
    packets_s: np.ndarray | None    # (factor, place) arrival of the packet front, None without packets
    x_m: list               # mass-point travel distance per factor
    u_ms: list              # mass-point velocity per factor

    def rows(self):
        out = []
        for j, nm in enumerate(self.places):
            r = dict(place=nm, observed_s=float(self.observed_s[j]),
                     mass_point_min_s=float(np.nanmin(self.mass_point_s[:, j])),
                     mass_point_max_s=float(np.nanmax(self.mass_point_s[:, j])))
            if self.packets_s is not None:
                r.update(packets_min_s=float(np.nanmin(self.packets_s[:, j])),
                         packets_max_s=float(np.nanmax(self.packets_s[:, j])))
            out.append(r)
        return out


def _packet_fronts(args):
    case, f, n, dt = args
    m = PacketModel(scaled_case(case, f), n=n, dt=dt)
    return [r["front_s"] for r in m.simulate().rows]


def run_range(case, fs, packets=True, n=None, dt=None, workers=1):
    """Run the case for each drag factor in fs."""
    mp_s, xs, us = [], [], []
    for f in fs:
        r = scaled_case(case, f).run_mass_point()
        mp_s.append([m for _, _, _, m in r.arrivals]); xs.append(r.x); us.append(r.u)
    pk = None
    if packets:
        jobs = [(case, f, n, dt) for f in fs]
        if workers > 1:
            from multiprocessing import Pool
            with Pool(min(workers, len(jobs))) as pool:
                pk = pool.map(_packet_fronts, jobs)
        else:
            pk = [_packet_fronts(j) for j in jobs]
        pk = np.array(pk, float)
    return RangeResult(np.asarray(fs, float), [p["name"] for p in case.places],
                       np.array([p["observed_s"] for p in case.places], float), np.array(mp_s, float), pk, xs, us)


def write_csv(res, path):
    """One row per place and factor: the arrival of the mass point and of the packet front."""
    import csv
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["place", "observed_s", "drag_factor", "mass_point_s", "packets_s"])
        for j, nm in enumerate(res.places):
            for i, f in enumerate(res.factors):
                w.writerow([nm, "%.0f" % res.observed_s[j], "%.4g" % f, "%.1f" % res.mass_point_s[i, j],
                            "" if res.packets_s is None else "%.1f" % res.packets_s[i, j]])
