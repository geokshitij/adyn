"""The release as a deforming mass of packets: velocity, depth and duration of the flow.

The release is cut into N packets of equal volume V/N. Each packet i moves by the velocity equation along its path,

    du_i/dt = alpha_k + lambda_k dh/dx(x_i) - beta_i u_i^2,    dx_i/dt = u_i,

where k is the section of the packet, alpha_k the net driving force of the section (erosion included, with the
free-surface gradient of the case), lambda_k = d alpha / d h_g, so that the packet feels the extra surface slope dh/dx
of the flow itself, and beta_i the drag. By default (drag="fixed") beta_i = beta_k, a constant per zone set by the
zone key `packet_beta`, the same for every packet in the section. drag="voellmy" uses beta_i = g / (xi_k h_i) at the
depth h_i of the packet instead. The depth is

    h(x) = (V/N) / W(x) sum_j K(x - x_j),    K a Gaussian of width l = 2 L / N_moving,

with W the flow width and L the length of the moving mass. The packets start at equal volume steps of the measured
initial depth. The equations are integrated with the classical fourth-order Runge-Kutta method (default), or with
Pudasaini's velocity in time ([packets] integrator = "analytical"): over each time step dt the driving force and the
drag of every packet are held at their values at the half step and the packet follows the exact solution of
du/dt = alpha - beta u^2 (avel.exact: tanh, coth or tan branch). A packet that enters a new section during the step
continues with the driving force and drag of that section from the exact time it crosses, and the arrival time at
each place is the exact time from the inverse of x(t). The deformation of the mass is the relative displacement of
the packets.

Bed drag (optional, Pudasaini 2026, the bed friction of the fluid in Manning form). The case key
[packets] bed_manning_n = n_M adds a drag that grows as the flow thins,

    beta_i = beta_k + g n_M^2 / max(h_i, h_min)^p,    p = bed_drag_exponent (default 4/3),

Manning's bed stress rho g n^2 u^2 / h^(1/3) divided by the mass per unit area rho h. It slows the thin tail of the mass
more than the deep body, so the mass develops a deep front and a long thin tail.

Two more options of [packets]: width_slope = true uses the true depth slope dh/dx = A'/W - h W'/W of a flow whose width
W changes along the path (default false: A'/W), and keep_resting = true keeps packets that come to rest in the depth,
where they can be pushed on again; they then leave only at the end of the path (default false: a packet that stops
where alpha <= 0 leaves the flow).

With the surface push off and the drag of each section held constant (drag="section"), every packet follows the exact
mass-point solution of the section, which is the check of the method.

Entrainment (optional, off unless the case file sets it). In zones with an entrainment coefficient k_E (`entrain_k`)
the bed is taken up at the rate E = k_E |u| [m/s], where k_E is the bed lowering per metre of flow that passes over the
bed, over the bed area covered by the packet, V_i / h_i:

    dV_i/dt = k_E |u_i| V_i / max(h_i, h_min).

Packet i then carries its own volume V_i, and the depth is h(x) = sum_j V_j K(x - x_j) / W(x). An optional maximum
erodible depth per zone (`entrain_max_depth_m`) limits the volume taken from each bed cell of length bed_cell_m to
depth x width x length. The entrained material enters at rest: m du/dt = ... - u dm/dt, which keeps the momentum
V_i u_i of the packet while it takes up dV_i, so u_i -> u_i V_i / (V_i + dV_i). Volume stands for mass: the bed
material is taken to have the bulk density of the flow. The volume is added after each Runge-Kutta step of the motion
(operator splitting). The mass point does not entrain. With entrainment off, the code path and the results are those
of packets of fixed volume V/N.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import warnings

import numpy as np

from . import exact
from .release import Release
from .solutions import G


@dataclass
class PacketResult:
    params: dict
    arrivals: np.ndarray   # (packets, places): time each packet passes each place [s], nan if never
    t: np.ndarray          # saved times [s]
    x: np.ndarray          # (times, packets) positions [m]
    u: np.ndarray          # (times, packets) velocities [m/s]
    moving: np.ndarray     # (times, packets) bool
    rows: list = field(default_factory=list)
    vol: np.ndarray = None           # (times, packets) volumes [m3], saved only with entrainment
    arrival_volume: np.ndarray = None  # (packets, places): volume of each packet as it passes each place [m3]
    volumes: dict = field(default_factory=dict)   # released, entrained and final volume [m3]
    front_speed: np.ndarray = None   # (places,) speed of the first packet as it passes each place [m/s]

    def vol_at(self, i):
        """Packet volumes at saved time i, or None for packets of fixed volume."""
        return None if self.vol is None else self.vol[i]


class PacketModel:
    def __init__(self, case, params=None, n=None, dt=None, drag=None, push=True, integrator=None):
        cfg = case.cfg.get("packets", {})
        self.case = case
        self.params = case.params(params)
        self.release = Release.from_case(case)
        self.n = int(n or cfg.get("n", 81))
        self.dt = float(dt or cfg.get("dt_s", 0.25))
        self.t_end = 60.0 * cfg.get("end_min", 140.0)
        self.front_q = 100.0 * cfg.get("front_fraction", 0.05)
        self.h_min = cfg.get("min_depth_m", 1.0)
        self.l_min = cfg.get("min_kernel_m", 5.0)
        self.push = push
        self.integrator = integrator or cfg.get("integrator", "rk4")
        if self.integrator not in ("rk4", "analytical"):
            raise ValueError("packet integrator must be 'rk4' or 'analytical', not %r" % self.integrator)
        self.width_slope = bool(cfg.get("width_slope", False))
        self.keep_resting = bool(cfg.get("keep_resting", False))
        nm = cfg.get("bed_manning_n")
        self.bed_drag = None if nm is None else G * float(case.value(nm, self.params)) ** 2
        self.bed_p = float(cfg.get("bed_drag_exponent", 4.0 / 3.0))
        has_pb = any(pc.values["packet_beta"] is not None for pc in case.pieces)
        self.drag = drag or cfg.get("drag") or ("fixed" if has_pb else "voellmy")
        if self.drag not in ("fixed", "voellmy", "section"):
            raise ValueError("packet drag must be 'fixed', 'voellmy' or 'section', not %r" % self.drag)
        self.vp = self.release.volume / self.n
        secs = case.sections(self.params)
        self.edges = case.edges
        self.alpha = np.array([s.alpha for s in secs])
        self.beta = np.array([s.beta for s in secs])
        self.lam = case.pressure_slope(self.params)
        if not cfg.get("keep_case_hg", True):            # the packets resolve the surface slope themselves: drop the constant h_g
            hg = np.array([float(case.value(pc.values["h_g"], self.params) or 0.0) for pc in case.pieces])
            self.alpha = self.alpha - self.lam * hg
        self.xi = np.array([float(case.value(pc.values["xi"], self.params)) if pc.values["xi"] is not None else np.nan
                            for pc in case.pieces])
        self.beta_p = np.array([float(case.value(pc.values["packet_beta"], self.params))
                                if pc.values["packet_beta"] is not None else np.nan for pc in case.pieces])
        need = self.beta_p if self.drag == "fixed" else self.xi if self.drag == "voellmy" else self.beta
        if np.any(~np.isfinite(need)):
            raise ValueError("drag %r needs %s in every zone" % (self.drag, {"fixed": "packet_beta", "voellmy": "xi",
                                                                             "section": "beta"}[self.drag]))
        w = case.cfg.get("width", {})
        self.face_end = float(case.path.travel_m[case.path.index(w["release_width_to_point"])]) if w else np.inf
        if w:
            tb = case.table(w["file"])
            self.w_x = case.path.travel_at_map_km(0.5 * (tb["map_km_from"] + tb["map_km_to"]))
            self.w_w = tb["width_m"]
            k = int(round(w.get("smoothing_km", 0.0) / np.median(np.diff(tb["map_km_from"]))))
            if k > 1:                                   # moving average over smoothing_km
                from scipy.ndimage import uniform_filter1d
                raw = self.w_w.copy()
                self.w_w = uniform_filter1d(self.w_w, k, mode="nearest")
                if "unsmoothed_km" in w:                # keep the mapped width where the valley narrows sharply
                    a, b = w["unsmoothed_km"]
                    mid = 0.5 * (tb["map_km_from"] + tb["map_km_to"])
                    keep = (mid >= a) & (mid <= b)
                    self.w_w[keep] = raw[keep]
        self.places = np.array([p["x"] for p in case.places])
        self.k_E = None                                  # entrainment coefficient per piece, None when off
        if case.entrainment is not None:
            val = lambda k, pc, empty: empty if pc.values[k] is None else float(case.value(pc.values[k], self.params))
            self.k_E = np.array([val("entrain_k", pc, 0.0) for pc in case.pieces])
            depth = np.array([val("entrain_max_depth_m", pc, np.inf) for pc in case.pieces])
            both = sorted({pc.zone for k, pc in zip(self.k_E, case.pieces)
                           if k > 0 and case.erosion_mobility(pc, self.params) > 0})
            if both:
                warnings.warn("zones %s have both entrainment and erosion mobility P_M; the eroded bed then adds momentum "
                              "twice. Exclude these zones from [erosion] or set entrain_k = 0 there." % ", ".join(both))
            cell = self.entrainment_cell = case.entrainment["bed_cell_m"]
            self.bed_x0 = np.floor(self.release.crown / cell) * cell
            xc = np.arange(self.bed_x0, self.edges[-1] + cell, cell) + 0.5 * cell
            kc = self.section_of(xc)
            self.bed_volume = np.where(self.k_E[kc] > 0, depth[kc] * self.width(xc) * cell, 0.0)   # erodible m3 per cell

    # ---- geometry of the mass ----
    def width(self, x):
        if not hasattr(self, "w_w"):
            return np.full_like(np.asarray(x, float), self.release.width)
        return np.where(x < self.face_end, self.release.width, np.interp(x, self.w_x, self.w_w))

    def depth_and_slope(self, xq, x, moving, v=None):
        """Depth h and slope dh/dx at the points xq, from the moving packets (volumes v, default V/N each)."""
        xm = x[moving]
        if len(xm) < 2:
            return np.zeros_like(xq), np.zeros_like(xq)
        l = max(2.0 * max(xm.max() - xm.min(), 1.0) / len(xm), self.l_min)
        d = (xq[:, None] - xm[None, :]) / l
        k = np.exp(-0.5 * d * d) / (np.sqrt(2 * np.pi) * l)
        if v is not None:                               # volumes in units of V/N: exactly 1 for a packet that has not grown
            k = k * (v[moving] / self.vp)[None, :]
        W = self.width(xq)
        h, dh = self.vp * k.sum(axis=1) / W, self.vp * (-(d / l) * k).sum(axis=1) / W
        if self.width_slope:                            # dh/dx = A'/W - h W'/W
            e = 200.0
            dh = dh - h * (self.width(xq + e) - self.width(xq - e)) / (2 * e) / W
        return h, dh

    def velocity_field(self, xq, x, u, moving, v=None):
        """Packet velocities averaged with the depth kernel (weighted by the packet volumes v), at the points xq."""
        xm, um = x[moving], u[moving]
        l = max(2.0 * max(xm.max() - xm.min(), 1.0) / len(xm), self.l_min)
        k = np.exp(-0.5 * ((xq[:, None] - xm[None, :]) / l) ** 2)
        if v is not None:
            k = k * (v[moving] / self.vp)[None, :]
        return (k * um[None, :]).sum(axis=1) / np.maximum(k.sum(axis=1), 1e-12)

    def section_of(self, x):
        return np.clip(np.searchsorted(self.edges, x, side="right") - 1, 0, len(self.alpha) - 1)

    # ---- motion ----
    def _depth_terms(self, x, moving, v=None):
        """Depth and depth slope at the packets, when the driving force or the drag needs them."""
        if self.push or self.drag == "voellmy" or self.bed_drag is not None:
            return self.depth_and_slope(x, x, moving, v)
        return None, None

    def _coef(self, k, h, dh):
        """Driving force alpha and drag beta of packets in sections k with depth h and depth slope dh."""
        a = np.array(self.alpha[k], float)
        b = np.array(self.beta_p[k] if self.drag == "fixed" else self.beta[k], float)
        if h is not None:
            if self.push:
                a = a + self.lam[k] * dh
            if self.drag == "voellmy":
                b = G / (self.xi[k] * np.maximum(h, self.h_min))
            if self.bed_drag is not None:
                b = b + self.bed_drag / np.maximum(h, self.h_min) ** self.bed_p
        return a, b

    def _rhs(self, x, u, moving, v=None):
        k = self.section_of(x)
        h, dh = self._depth_terms(x, moving, v)
        a, b = self._coef(k, h, dh)
        du = np.where(moving, a - b * u * u, 0.0)
        du = np.where(moving & (u <= 0) & (du < 0), 0.0, du)
        return np.where(moving, u, 0.0), du

    def simulate(self, save_every_s=None):
        """Run the packets. Positions are saved every save_every_s seconds (default: none, arrivals only)."""
        dt = self.dt
        x = self.release.packets(self.n); u = np.zeros(self.n); moving = np.ones(self.n, bool)
        v = np.full(self.n, self.vp) if self.k_E is not None else None
        arr = np.full((self.n, len(self.places)), np.nan)
        arr_v = np.full_like(arr, np.nan)
        first_u = np.full(len(self.places), np.nan)
        keep = int(round(save_every_s / dt)) if save_every_s else 0
        T, X, U, M, Vs = [0.0], [x.copy()], [u.copy()], [moving.copy()], [None if v is None else v.copy()]
        bed = self.bed_volume.copy() if v is not None else None
        entrained = 0.0
        t, step = 0.0, 0
        while t < self.t_end and moving.any():
            if self.integrator == "analytical":
                xn, un, xa, ta, ua = self._exact_step(x, u, moving, v, dt)
            else:
                k1x, k1u = self._rhs(x, u, moving, v)
                k2x, k2u = self._rhs(x + 0.5 * dt * k1x, u + 0.5 * dt * k1u, moving, v)
                k3x, k3u = self._rhs(x + 0.5 * dt * k2x, u + 0.5 * dt * k2u, moving, v)
                k4x, k4u = self._rhs(x + dt * k3x, u + dt * k3u, moving, v)
                xn = x + dt / 6 * (k1x + 2 * k2x + 2 * k3x + k4x)
                un = u + dt / 6 * (k1u + 2 * k2u + 2 * k3u + k4u)
            kb = self.section_of(xn)
            if self.keep_resting:
                stop = moving & (xn >= self.edges[-1])
            else:
                stop = moving & (((un <= 0) & (self.alpha[kb] <= 0)) | (xn >= self.edges[-1]))
            for j, d in enumerate(self.places):
                cross = moving & np.isnan(arr[:, j]) & (x < d) & (xn >= d)
                if self.integrator == "analytical":
                    tc, uc = self._exact_arrival(d, cross, xa, ta, ua)
                    if cross.any() and np.all(np.isnan(arr[:, j])):
                        first_u[j] = float(uc.max())       # speed of the first packet to pass the place
                    arr[cross, j] = t + tc
                else:
                    if cross.any() and np.all(np.isnan(arr[:, j])):
                        first_u[j] = float(un[cross].max())   # speed of the first packet to pass the place
                    arr[cross, j] = t + dt * (d - x[cross]) / np.maximum(xn[cross] - x[cross], 1e-9)
                if v is not None:
                    arr_v[cross, j] = v[cross]
            x = np.minimum(xn, self.edges[-1]); u = np.where(stop, 0.0, np.maximum(un, 0.0))
            t += dt; step += 1
            moving = moving & ~stop
            if v is not None:
                dv = self._entrained_volumes(x, u, moving, v, bed)
                u, v = self.take_up(u, v, dv)
                entrained += float(np.sum(dv))
            if keep and step % keep == 0:
                T.append(t); X.append(x.copy()); U.append(u.copy()); M.append(moving.copy())
                Vs.append(None if v is None else v.copy())
        res = PacketResult(self.params, arr, np.array(T), np.array(X), np.array(U), np.array(M))
        res.front_speed = first_u
        if v is None:
            res.arrival_volume = np.where(np.isfinite(arr), self.vp, np.nan)
            final = self.vp * self.n
        else:
            res.vol = np.array(Vs); res.arrival_volume = arr_v
            final = float(np.sum(v))
        res.volumes = dict(released_m3=self.vp * self.n, entrained_m3=entrained, final_m3=final)
        res.rows = self.summary(res)
        return res

    def _exact_step(self, x, u, moving, v, dt):
        """One step of Pudasaini's velocity in time: alpha and beta from the depth at the half step, exact motion,
        section changes at their exact crossing time. Returns the new positions and speeds and, for the arrival
        times, the segments of the step: start positions, start times and start speeds of each segment, with their
        coefficients."""
        k = self.section_of(x)
        h, dh = self._depth_terms(x, moving, v)
        a, b = self._coef(k, h, dh)
        _, dxh = exact.step(a, b, u, 0.5 * dt)
        xh = np.minimum(x + np.where(moving, dxh, 0.0), self.edges[-1])
        h, dh = self._depth_terms(xh, moving, v)
        a, b = self._coef(k, h, dh)
        last = len(self.alpha)
        xn, un, kk = x.astype(float).copy(), np.maximum(u, 0.0).astype(float), k.copy()
        rem = np.where(moving, dt, 0.0); tloc = np.zeros_like(xn)
        segs = []                                          # (x0, t0, u0, a, b, x1) of every segment, for arrivals
        for _ in range(last + 2):
            act = rem > 0
            if not act.any():
                break
            edge = self.edges[np.minimum(kk + 1, last)]
            te = np.full_like(xn, np.inf)
            te[act] = exact.time_to(np.maximum(edge[act] - xn[act], 1e-9), a[act], b[act], un[act])
            cross = act & (te <= rem)
            span = np.where(cross, te, rem) * act
            u1, dx = exact.step(a, b, un, span)
            x1 = np.where(cross, edge, xn + dx)
            segs.append((xn.copy(), tloc.copy(), un.copy(), a.copy(), b.copy(), np.where(act, x1, xn)))
            xn = np.where(act, x1, xn); un = np.where(act, u1, un)
            tloc = tloc + span; rem = rem - span
            if cross.any():
                kk = np.where(cross, kk + 1, kk)
                out = cross & (kk >= last)
                rem = np.where(out, 0.0, rem); kk = np.minimum(kk, last - 1)
                ci = cross & ~out
                if ci.any():
                    a[ci], b[ci] = self._coef(kk[ci], None if h is None else h[ci], None if dh is None else dh[ci])
        return np.minimum(xn, self.edges[-1]), np.maximum(un, 0.0), segs, None, None

    @staticmethod
    def _exact_arrival(d, cross, segs, _t=None, _u=None):
        """Exact time within the step, and speed, at which the crossing packets pass the place d."""
        tc = np.full(int(cross.sum()), np.nan); uc = np.full_like(tc, np.nan)
        idx = np.flatnonzero(cross)
        for x0, t0, u0, a, b, x1 in segs:
            hit = (x0[idx] < d) & (x1[idx] >= d) & np.isnan(tc)
            if hit.any():
                i = idx[hit]
                tt = exact.time_to(d - x0[i], a[i], b[i], u0[i])
                tc[hit] = t0[i] + tt
                uc[hit] = exact.step(a[i], b[i], u0[i], tt)[0]
        return tc, uc

    @staticmethod
    def take_up(u, v, dv):
        """Velocity and volume after a packet of velocity u and volume v takes up the volume dv at rest: the momentum
        v u is kept, the integral of m du/dt = -u dm/dt over the step."""
        return u * (v / (v + dv)), v + dv

    def _entrained_volumes(self, x, u, moving, v, bed):
        """Bed volume taken up by each packet in this step [m3], limited by the erodible volume left in each bed cell
        (bed is updated in place)."""
        h, _ = self.depth_and_slope(x, x, moving, v)
        rate = self.k_E[self.section_of(x)] * np.abs(u) * v / np.maximum(h, self.h_min)
        dv = np.where(moving, rate * self.dt, 0.0)
        cell = np.clip(((x - self.bed_x0) // self.entrainment_cell).astype(int), 0, len(bed) - 1)
        demand = np.bincount(cell, dv, minlength=len(bed))
        share = np.ones_like(bed)
        short = demand > bed
        share[short] = bed[short] / demand[short]
        dv = dv * share[cell]
        bed -= np.bincount(cell, dv, minlength=len(bed))
        np.maximum(bed, 0.0, out=bed)
        return dv

    # ---- results ----
    def front_times(self, res):
        """Time by which the leading front fraction of the packets has passed each place [s]."""
        return np.nanpercentile(res.arrivals, self.front_q, axis=0)

    def summary(self, res):
        ft = self.front_times(res); out = []
        for j, p in enumerate(self.case.places):
            a = res.arrivals[:, j]; ok = np.isfinite(a)
            pas = float((np.nanpercentile(a, 90) - np.nanpercentile(a, 10)) / 60) if ok.sum() >= 3 else None
            out.append(dict(place=p["name"], observed_s=p["observed_s"], front_s=float(ft[j]),
                            error_pct=float(100 * (ft[j] / p["observed_s"] - 1)), share_reaching=float(ok.mean()),
                            passage_10_90_min=pas, volume_passing_m3=float(np.nansum(res.arrival_volume[:, j]))))
        return out

    def snapshot(self, res, minute):
        """Peak depth [m], front position [km] and length of the moving mass [km] at a saved time."""
        i = int(np.argmin(np.abs(res.t - 60.0 * minute)))
        x, mv = res.x[i], res.moving[i]
        xq = np.linspace(x[mv].min() - 300, x[mv].max() + 300, 800) if mv.any() else np.array([0.0])
        h, _ = self.depth_and_slope(xq, x, mv, res.vol_at(i))
        return dict(minute=minute, peak_depth_m=float(h.max()), front_km=float(x.max() / 1e3),
                    length_km=float((x[mv].max() - x[mv].min()) / 1e3) if mv.any() else 0.0)


def _misfit(q, case, names, n, dt, obs):
    m = PacketModel(case, dict(zip(names, q)), n=n, dt=dt)
    ft = m.front_times(m.simulate())
    return np.where(np.isfinite(ft), np.log(ft / obs), 5.0)


def fit_packets(case, names=None, n=41, dt=0.5, workers=1, grid=(0.5, 3.0, 6)):
    """Fit the named packet drags (default: the free parameters starting with 'packet_beta', or with 'xi' when the
    case uses drag = "voellmy") to the observed front times,
    least squares on log(front / observed): a grid of factors on the start values, then local refinement.
    The fit uses a coarser run (n packets, step dt); check the result with the full resolution."""
    import itertools
    from scipy.optimize import least_squares
    if names is None:
        prefix = "xi" if PacketModel(case, n=5).drag == "voellmy" else "packet_beta"
        names = [k for k in case.free if k.startswith(prefix)]
    lo = np.array([case.free[k]["min"] for k in names]); hi = np.array([case.free[k]["max"] for k in names])
    q0 = np.array([case.free[k]["start"] for k in names])
    obs = np.array([p["observed_s"] for p in case.places])

    from functools import partial
    misfit = partial(_misfit, case=case, names=names, n=n, dt=dt, obs=obs)

    cands = [np.clip(q0 * np.array(f), lo, hi) for f in itertools.product(*[np.geomspace(*grid)] * len(names))]
    if workers > 1:
        from multiprocessing import Pool
        with Pool(workers) as pool:
            res = pool.map(misfit, cands)
    else:
        res = [misfit(c) for c in cands]
    start = cands[int(np.argmin([float(np.sum(r * r)) for r in res]))]
    fit = least_squares(misfit, start, bounds=(lo, hi), x_scale=lo, diff_step=1e-3)
    return dict(zip(names, map(float, fit.x))), float(fit.cost)


fit_xi = fit_packets      # older name
