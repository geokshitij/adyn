"""A flow path as straight sections between named points."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Path:
    names: list            # point names, e.g. "P1"
    s: np.ndarray          # distance of each point along the path [m]
    z: np.ndarray          # bed elevation of each point [m]
    distance: str = "travel"          # "travel": s over the ground; "map": s horizontal
    first_point_map_km: float = 0.0   # map km of the first point, the frame of the zone limits
    labels: list | None = None        # place names

    @property
    def length(self):
        """Length of each section over the ground [m]."""
        d = np.diff(self.s)
        return d if self.distance == "travel" else np.hypot(d, -np.diff(self.z))

    @property
    def drop(self):
        return -np.diff(self.z)

    @property
    def slope_deg(self):
        return np.degrees(np.arcsin(np.clip(self.drop / self.length, -1, 1)))

    @property
    def map_length(self):
        return np.sqrt(np.maximum(self.length ** 2 - self.drop ** 2, 0))

    @property
    def map_km(self):
        """Map km of each point."""
        return self.first_point_map_km + np.concatenate([[0.0], np.cumsum(self.map_length)]) / 1000

    @property
    def travel_m(self):
        """Distance of each point from the first, over the ground [m]."""
        return np.concatenate([[0.0], np.cumsum(self.length)])

    def index(self, name):
        return self.names.index(name)

    def travel_at_map_km(self, km):
        """Distance over the ground [m] at a map km (exact on straight sections)."""
        return np.interp(np.asarray(km, float), self.map_km, self.travel_m)

    def elevation_at(self, x):
        """Bed elevation at travel distance x [m], extended above the first point along the first section."""
        x = np.asarray(x, float)
        z = np.interp(x, self.travel_m, self.z)
        above = x < 0
        if np.any(above):
            z = np.where(above, self.z[0] - x * np.sin(np.radians(self.slope_deg[0])), z)
        return z


def read_points(path, distance="travel", first_point_map_km=0.0):
    """Read lines 'P<n>  <km>  <elevation m>  [place]'. Other lines are ignored; a repeated point is kept once."""
    pts = {}
    for line in open(path, encoding="utf-8"):
        f = line.split()
        if len(f) >= 3 and f[0][:1] == "P" and f[0][1:].isdigit():
            pts.setdefault(int(f[0][1:]), (float(f[1]) * 1000, float(f[2]), " ".join(f[3:])))
    n = sorted(pts)
    return Path(["P%d" % i for i in n], np.array([pts[i][0] for i in n]), np.array([pts[i][1] for i in n]),
                distance, first_point_map_km, [pts[i][2] for i in n])
