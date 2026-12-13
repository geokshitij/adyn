"""Erosion-induced mobility of Pudasaini and Krautblatter (2021).

Erosion adds P_M to the net driving force, alpha -> alpha + P_M, with

    P_M      = (2 lambda_b - 1) E_P                                   (only where E_P > 0)
    E_P      = g cos(zeta) [(1 - gamma_m) rho_m mu_m a_m - (1 - gamma_b) rho_b mu_b a_b]
               / (rho_m lambda_m a_m - rho_b lambda_b a_b)
    lambda_m = (1 + rho_b a_b / (rho_m a_m)) lambda_b,  lambda_m = 1

m is the flow and b the erodible bed; rho is the grain density, a the solid volume fraction, gamma the fluid to solid
density ratio and mu = tan(delta) the basal friction. Where E_P <= 0 the flow cannot erode the bed and P_M = 0.

Reference: S. P. Pudasaini and M. Krautblatter (2021), The mechanics of landslide mobility with erosion,
Nat. Commun. 12, 6793, https://doi.org/10.1038/s41467-021-26959-5
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .solutions import G


@dataclass
class Material:
    density: float         # grain density, kg/m3
    alpha_s: float         # solid volume fraction
    gamma: float           # fluid to solid density ratio
    delta: float           # basal friction angle, deg


def lambda_b(flow: Material, bed: Material, lambda_m=1.0):
    return lambda_m / (1.0 + bed.density * bed.alpha_s / (flow.density * flow.alpha_s))


def mobility(zeta_deg, flow: Material, bed: Material, lambda_m=1.0, g=G):
    """Return (lambda_b, E_P, P_M) on a slope of angle zeta_deg."""
    lb = lambda_b(flow, bed, lambda_m)
    num = ((1 - flow.gamma) * flow.density * np.tan(np.radians(flow.delta)) * flow.alpha_s
           - (1 - bed.gamma) * bed.density * np.tan(np.radians(bed.delta)) * bed.alpha_s)
    ep = g * np.cos(np.radians(zeta_deg)) * num / (flow.density * lambda_m * flow.alpha_s - bed.density * lb * bed.alpha_s)
    pm = (2 * lb - 1) * ep if ep > 0 else 0.0
    return lb, ep, pm
