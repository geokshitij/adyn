"""A case: the flow path, zones of material along it, free parameters, observations, and the release.

All inputs of a run are in one TOML file; see cases/lhende_2026/case.toml for a complete example. Zone limits are map
km (`from_km`, `to_km`) or profile points (`from_point`, `to_point`).
"""
from __future__ import annotations

import csv
import itertools
import os
from dataclasses import dataclass, field

import numpy as np

from . import solutions as S
from .erosion import Material, mobility
from .path import read_points

try:
    import tomllib as _toml
except ModuleNotFoundError:                     # Python < 3.11
    import tomli as _toml

ZONE_KEYS = ("delta", "alpha_s", "gamma", "K", "h_g", "beta", "packet_beta", "xi", "alpha", "entrain_k", "entrain_max_depth_m")


@dataclass
class Piece:
    name: str              # "P1-P2 face"
    zone: str
    length: float          # m over the ground
    slope: float           # deg
    map_from: float        # map km
    map_to: float
    values: dict           # zone values: numbers, or names of free parameters


@dataclass
class MassPointResult:
    params: dict
    sections: list
    rows: list             # one per section end
    x: np.ndarray          # travel distance of the centre of mass [m]
    u: np.ndarray          # velocity [m/s]
    t: np.ndarray          # time [s]
    arrivals: list = field(default_factory=list)   # (place, travel m, observed s, model s)
    fitted: bool = False


class Case:
    def __init__(self, cfg, base="."):
        self.cfg, self.base = cfg, base
        self.name = cfg.get("name", "case")
        p = cfg["profile"]
        self.path = read_points(self._file(p["file"]), p.get("distance", "travel"), p.get("first_point_map_km", 0.0))
        self.u0 = cfg.get("start", {}).get("velocity", 0.0)
        self.defaults = cfg.get("defaults", {})
        self.zones = [self._zone_limits(z) for z in cfg.get("zone", [])]
        self.free = cfg.get("parameters", {})
        obs = cfg.get("observations", {})
        self.front_lead = obs.get("front_lead_m", 0.0)
        self.places = [self._place(o) for o in obs.get("arrival", [])]
        e = cfg.get("erosion")
        self.erosion = None
        if e and e.get("on", True):
            self.erosion = dict(flow_density=e["flow_density"], bed=Material(**e["bed"]),
                                exclude=set(e.get("exclude_zones", [])))
        en = cfg.get("entrainment")
        self.entrainment = dict(bed_cell_m=float(en.get("bed_cell_m", 100.0))) if en and en.get("on", True) else None
        self.pieces = self._pieces()

    @classmethod
    def from_file(cls, path):
        with open(path, "rb") as f:
            return cls(_toml.load(f), os.path.dirname(os.path.abspath(path)))

    def _file(self, name):
        return os.path.join(self.base, name)

    # ---- geometry ----
    def _zone_limits(self, z):
        z = dict(z)
        km = self.path.map_km
        if "from_point" in z: z["from_km"] = float(km[self.path.index(z["from_point"])])
        if "to_point" in z: z["to_km"] = float(km[self.path.index(z["to_point"])])
        z.setdefault("from_km", -np.inf); z.setdefault("to_km", np.inf)
        return z

    def _zone_at(self, km):
        for z in self.zones:
            if z["from_km"] <= km < z["to_km"]:
                return z
        raise ValueError("no zone covers map km %.3f" % km)

    def _pieces(self):
        """Profile sections, split where a zone limit falls inside one."""
        P = self.path; km = P.map_km; out = []
        edges = sorted({e for z in self.zones for e in (z["from_km"], z["to_km"]) if np.isfinite(e)})
        for i, (L, sl) in enumerate(zip(P.length, P.slope_deg)):
            a, b = km[i], km[i + 1]
            cuts = [a] + [e for e in edges if a < e < b] + [b]
            for c0, c1 in zip(cuts[:-1], cuts[1:]):
                if c1 - c0 < 1e-5:
                    continue
                z = self._zone_at(0.5 * (c0 + c1))
                vals = {k: z.get(k, self.defaults.get(k)) for k in ZONE_KEYS}
                out.append(Piece("%s-%s %s" % (P.names[i], P.names[i + 1], z.get("name", "")), z.get("name", ""),
                                 (c1 - c0) / (b - a) * L, sl, c0, c1, vals))
        return out

    def _place(self, o):
        d = (float(self.path.travel_at_map_km(o["map_km"])) if "map_km" in o
             else float(self.path.travel_m[self.path.index(o["point"])]))
        return dict(name=o["name"], x=d, observed_s=float(o["time_s"]))

    @property
    def edges(self):
        """Travel distance [m] of the piece limits, from the first point."""
        return np.r_[0.0, np.cumsum([pc.length for pc in self.pieces])]

    # ---- forces ----
    def value(self, v, params):
        return params[v] if isinstance(v, str) else v

    def params(self, overrides=None):
        """Start values of all free parameters, with overrides."""
        return dict({k: p["start"] for k, p in self.free.items()}, **(overrides or {}))

    def erosion_mobility(self, pc, params):
        if self.erosion is None or pc.zone in self.erosion["exclude"]:
            return 0.0
        v = {k: self.value(pc.values[k], params) for k in ZONE_KEYS}
        flow = Material(self.erosion["flow_density"], v["alpha_s"], v["gamma"], v["delta"])
        return float(mobility(pc.slope, flow, self.erosion["bed"])[2])

    def sections(self, params=None):
        """Sections with alpha (erosion included) and the mass-point drag beta."""
        params = self.params(params)
        out = []
        for pc in self.pieces:
            v = {k: self.value(pc.values[k], params) for k in ZONE_KEYS}
            a = v["alpha"] if v["alpha"] is not None else S.alpha_net(pc.slope, v["delta"], v["gamma"], v["alpha_s"], v["K"], v["h_g"])
            out.append(S.Section(pc.length, float(a) + self.erosion_mobility(pc, params), float(v["beta"]), pc.name))
        return out

    def pressure_slope(self, params=None):
        """d alpha / d h_g of each piece: -g cos(zeta) [((1 - gamma) K + gamma) alpha_s + (1 - alpha_s)]."""
        params = self.params(params)
        out = []
        for pc in self.pieces:
            v = {k: self.value(pc.values[k], params) for k in ZONE_KEYS}
            K = v["K"] if v["K"] is not None else 1.0
            out.append(-S.G * np.cos(np.radians(pc.slope)) * S.pressure_factor(v["gamma"], v["alpha_s"], K))
        return np.array(out)

    # ---- mass point ----
    def run_mass_point(self, params=None, n=400, erosion=True):
        """Centre-of-mass solution along the path: velocity u and time t at travel distance x, section by section
        (space and time solutions of Pudasaini 2026a). erosion=False drops the erosion-induced mobility P_M."""
        params = self.params(params)
        if erosion:
            secs = self.sections(params)
        else:
            keep, self.erosion = self.erosion, None
            try:
                secs = self.sections(params)
            finally:
                self.erosion = keep
        x, u, t = S.track(secs, self.u0, n)
        arr = []
        for p in self.places:
            target = p["x"] - self.front_lead
            arr.append((p["name"], p["x"], p["observed_s"], float(np.interp(target, x, t)) if x[-1] >= target else np.inf))
        return MassPointResult(params, secs, S.march(secs, self.u0), x, u, t, arr)

    def fit_mass_point(self, names=None, starts_per_param=3):
        """Fit the named free parameters (default: those with 'beta' in the name) to the arrival times by least squares
        on log(model / observed), from a grid of starting points."""
        from scipy.optimize import least_squares
        names = names or [k for k in self.free if k.startswith("beta")]
        lo = np.array([self.free[k]["min"] for k in names]); hi = np.array([self.free[k]["max"] for k in names])

        def misfit(q):
            r = self.run_mass_point(dict(zip(names, q)))
            return np.array([np.log(m / o) if np.isfinite(m) else 5.0 for _, _, o, m in r.arrivals])

        grids = []
        for k, a, b in zip(names, lo, hi):
            g = np.geomspace(a, b, starts_per_param + 2)[1:-1] if a > 0 else np.linspace(a, b, starts_per_param + 2)[1:-1]
            grids.append(sorted(set(list(g) + [self.free[k]["start"]])))
        scale = np.where(lo > 0, lo * 100, (hi - lo) / 10)
        best = None
        for q0 in itertools.product(*grids):
            r = least_squares(misfit, q0, bounds=(lo, hi), x_scale=scale)
            if best is None or r.cost < best.cost:
                best = r
        res = self.run_mass_point(dict(zip(names, best.x)))
        res.fitted = True
        return res

    # ---- inputs of the packet model ----
    def table(self, name):
        """Read a CSV file named in the case, as a dict of float arrays by column."""
        rows = list(csv.DictReader(open(self._file(name), encoding="utf-8")))
        return {k: np.array([float(r[k]) if r[k] != "" else np.nan for r in rows]) for k in rows[0]}
