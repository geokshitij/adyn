"""The release: its volume, width and initial depth along the path from a measured thickness."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.integrate import cumulative_trapezoid, trapezoid
from scipy.ndimage import gaussian_filter1d


@dataclass
class Release:
    volume: float          # m3
    area: float            # m2, scar area
    crown: float           # travel m of the crown (negative: behind the centre of mass)
    toe: float             # travel m of the toe
    crown_z: float         # elevation of the crown [m]
    toe_z: float           # elevation of the toe [m]
    band_z: np.ndarray     # lower elevation of each height band [m]
    band_volume: np.ndarray  # volume lost in each band [m3]
    band_height: float = 50.0
    smoothing: float = 100.0  # width of the Gaussian smoothing [m]

    @classmethod
    def from_case(cls, case):
        r = case.cfg["release"]
        tb = case.table(r["bands"])
        return cls(r["volume_m3"], r["area_m2"], r["crown_m"], r["toe_m"], r["crown_elevation_m"], r["toe_elevation_m"],
                   tb["band_lower_m"], tb["volume_loss_m3"], r.get("band_height_m", 50.0), r.get("smoothing_m", 100.0))

    @property
    def length(self):
        return self.toe - self.crown

    @property
    def width(self):
        """Release width = scar area / release length [m]."""
        return self.area / self.length

    def bands(self):
        """Band centres along the path [m], band depths [m] scaled to the release volume, and band length [m].
        Bands are placed linearly by elevation between the crown and the toe."""
        zc = self.band_z + 0.5 * self.band_height
        dx = self.band_height / (self.crown_z - self.toe_z) * self.length
        xb = self.crown + (self.crown_z - zc) / (self.crown_z - self.toe_z) * self.length
        hb = self.band_volume / (self.width * dx) * self.volume / self.band_volume.sum()
        o = np.argsort(xb)
        return xb[o], hb[o], dx

    def depth(self, n=2001):
        """Smoothed initial depth h(x, 0) from crown to toe, holding the release volume: arrays x [m], h [m]."""
        xb, hb, dx = self.bands()
        x = np.linspace(self.crown, self.toe, n)
        k = np.clip(np.searchsorted(xb - dx / 2, x, side="right") - 1, 0, len(xb) - 1)
        h = gaussian_filter1d(hb[k], self.smoothing / (x[1] - x[0]), mode="nearest")
        return x, h * self.volume / (trapezoid(h, x) * self.width)

    def packets(self, n):
        """Start positions of n packets of equal volume [m]."""
        x, h = self.depth()
        cum = cumulative_trapezoid(h, x, initial=0.0)
        return np.interp((np.arange(n) + 0.5) / n, cum / cum[-1], x)
