"""Figures, drawn at their printed size (6.5 in wide) with 12 pt text."""
from __future__ import annotations

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

WIDTH = 6.5
plt.rcParams.update({"font.size": 12, "axes.labelsize": 12, "xtick.labelsize": 12, "ytick.labelsize": 12,
                     "legend.fontsize": 12})
OBS_COLOR = "#c8102e"
# time colours: the turbo ramp without its dark ends, saturated throughout
TIME_CMAP = matplotlib.colors.LinearSegmentedColormap.from_list("time", plt.get_cmap("turbo")(np.linspace(0.12, 0.92, 256)))
# speed: blue (slow) to red (fast); depth: light to deep blue, without the pale and black ends
SPEED_CMAP = matplotlib.colors.LinearSegmentedColormap.from_list("speed", plt.get_cmap("turbo")(np.linspace(0.08, 0.95, 256)))
DEPTH_CMAP = matplotlib.colors.LinearSegmentedColormap.from_list("depth", plt.get_cmap("YlGnBu")(np.linspace(0.3, 0.95, 256)))



def _x_end_km(model):
    """End of the distance axis: the end of the path rounded up to 5 km."""
    return 5.0 * np.ceil(model.edges[-1] / 5000.0)

def _trim(path, pad=30):
    """Crop white margins of a saved PNG (3D axes keep empty space around their box)."""
    img = plt.imread(path)
    ink = np.where(np.any(img[..., :3] < 0.98, axis=2))
    r0, r1 = max(ink[0].min() - pad, 0), min(ink[0].max() + pad, img.shape[0])
    c0, c1 = max(ink[1].min() - pad, 0), min(ink[1].max() + pad, img.shape[1])
    plt.imsave(path, img[r0:r1, c0:c1], dpi=300)


def _squeeze_rows(path, keep=40):
    """Shorten blank horizontal bands inside a saved PNG to `keep` pixels (3-D axes leave empty space above them)."""
    img = plt.imread(path)
    blank = ~np.any(img[..., :3] < 0.98, axis=(1, 2))
    rows, run = [], []
    for r, b in enumerate(blank):
        if b:
            run.append(r)
            continue
        rows.extend(run[:keep]); run = []
        rows.append(r)
    rows.extend(run[:keep])
    plt.imsave(path, img[rows], dpi=300)


def scale_bar(ax, length_km, pad=0.05):
    """A plain scale bar in the lower left of a map in km."""
    x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim()
    xs, ys = x0 + pad * (x1 - x0), y0 + pad * (y1 - y0)
    ax.plot([xs, xs + length_km], [ys, ys], color="black", lw=3, solid_capstyle="butt", zorder=6)
    ax.text(xs + length_km / 2, ys + 0.015 * (y1 - y0), "%g km" % length_km, ha="center", va="bottom", fontsize=13, zorder=6)


def mass_point_velocity(case, res, path):
    """Velocity of the mass point along the path, with the observation places."""
    fig, ax = plt.subplots(figsize=(WIDTH, 3.4))
    ax.plot(res.x / 1e3, res.u, color="black", lw=2)
    for p in case.places:
        ax.axvline(p["x"] / 1e3, color="0.8", lw=1, zorder=0)
        ax.text(p["x"] / 1e3, ax.get_ylim()[1] * 1.0, p["name"], ha="center", va="bottom", fontsize=12)
    ax.set_xlabel("Travel distance x [km]"); ax.set_ylabel("Velocity u [m s$^{-1}$]")
    ax.set_xlim(0, res.x[-1] / 1e3); ax.set_ylim(bottom=0)
    fig.tight_layout(); fig.savefig(path, dpi=300); plt.close(fig)


def velocity_in_time(case, res, path, res_no_erosion=None):
    """Velocity of the mass point against time after the release, with the observed front arrivals. With
    res_no_erosion, the solution without erosion is added as a dashed line."""
    fig, ax = plt.subplots(figsize=(WIDTH, 3.4))
    ax.plot(res.t / 60, res.u, color="black", lw=2, label="with erosion" if res_no_erosion is not None else None)
    if res_no_erosion is not None:
        ax.plot(res_no_erosion.t / 60, res_no_erosion.u, color="black", lw=1.6, ls="--", label="without erosion")
        ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.45, 0.98))   # between the place lines
    top = 1.08 * max(float(res.u.max()), float(res_no_erosion.u.max()) if res_no_erosion is not None else 0.0)
    for name, _, obs, _ in res.arrivals:
        ax.axvline(obs / 60, color=OBS_COLOR, lw=1, ls=":", zorder=0)
        ax.text(obs / 60, 0.97 * top, name + " ", rotation=90, ha="right", va="top", fontsize=11)   # along the line, clear of the others
    ax.set_xlabel("Time after the release t [min]"); ax.set_ylabel("Velocity u [m s$^{-1}$]")
    ax.set_xlim(0, res.t[-1] / 60); ax.set_ylim(0, top)
    fig.tight_layout(); fig.savefig(path, dpi=300); plt.close(fig)


def initial_depth(release, path, letter=None, fs=12, short=False):
    """Measured height bands and the smoothed initial depth along the path."""
    xb, hb, dx = release.bands()
    xs, hs = release.depth()
    fig, ax = plt.subplots(figsize=(WIDTH, 3.6))
    ax.step(np.r_[xb - dx / 2, xb[-1] + dx / 2], np.r_[hb, hb[-1]], where="post", color="#7aa6d6", lw=1.4,
            label="DoD bands")
    ax.plot(xs, hs, color="#123f7a", lw=2.8, label="smoothed")
    ax.axvline(0, color="k", lw=0.8, ls=":")
    if short:
        ax.set_xlabel("x [m]"); ax.set_ylabel("h [m]")
    else:
        ax.set_xlabel("Distance along the path from the centre of mass: x [m]"); ax.set_ylabel("Initial depth: h [m]")
    ax.set_xlim(release.crown - 30, release.toe + 30); ax.set_ylim(0, 1.15 * hb.max())
    if not short:
        top = 1.02 * ax.get_ylim()[1]
        ax.text(0, top, "centre of mass", ha="center", va="bottom", fontsize=fs)
        ax.text(release.crown, top, "crown (tail)", ha="left", va="bottom", fontsize=fs)
        ax.text(release.toe, top, "toe (front)", ha="right", va="bottom", fontsize=fs)
    ax.legend(loc="lower left", frameon=False, fontsize=fs)      # clear of the curve
    if letter:
        ax.text(-0.12, 1.02, letter, transform=ax.transAxes, fontsize=fs + 2, va="bottom")
    fig.tight_layout(); fig.savefig(path, dpi=300); plt.close(fig)


def _fields(model, res, t_from_s=0.0, every_s=20.0, nq=60):
    """Velocity and depth across the moving mass, tail to front, at saved times: arrays T [min], X [km], U, H."""
    T, X, U, H = [], [], [], []
    step = max(int(round(every_s / max(res.t[1] - res.t[0], 1e-9))), 1) if len(res.t) > 1 else 1
    for i in range(0, len(res.t), step):
        t, x, u, mv, v = res.t[i], res.x[i], res.u[i], res.moving[i], res.vol_at(i)
        if t < t_from_s or mv.sum() < 3:
            continue
        xq = np.linspace(x[mv].min(), x[mv].max(), nq)
        h, _ = model.depth_and_slope(xq, x, mv, v)
        T.append(np.full(nq, t / 60)); X.append(xq / 1e3); U.append(model.velocity_field(xq, x, u, mv, v)); H.append(h)
    return tuple(np.array(a) for a in (T, X, U, H))


def deforming_mass_3d(model, res, path, times=None, letters="AB", fs=12, view=(24, -58), x_end=None, y_lower=-0.12):
    """Velocity (A) and depth (B) along the path at equal times, each curve drawn at its own time (the long axis).
    The colour along each curve is the value itself: speed in A, depth in B."""
    from mpl_toolkits.mplot3d.art3d import Line3DCollection
    times = np.r_[0.0, 0.5, np.arange(2.5, 20, 2.5), np.arange(20, 111, 5)] if times is None else np.asarray(times)   # 0, 30 s, every 2.5 min to 20 min, then every 5 min
    RISE = (1 / 6, 1 / 3)                                    # 10 and 20 s: the rise from rest, drawn in the velocity panel only
    times = np.unique(np.r_[times, RISE])
    times = times[times <= res.t[-1] / 60 + 1e-9]           # only the saved times of the run
    fig = plt.figure(figsize=(WIDTH, 6.2))
    curves = []
    for T in times:
        i = int(np.argmin(np.abs(res.t - 60 * T))); x, u, mv = res.x[i], res.u[i], res.moving[i]
        if mv.sum() < 3 and T > 0:
            continue
        xq = np.linspace(x[mv].min(), x[mv].max(), 600)
        h, _ = model.depth_and_slope(xq, x, mv, res.vol_at(i))
        curves.append((T, xq / 1e3, model.velocity_field(xq, x, u, mv, res.vol_at(i)), h))
    panels = ((letters[0], "u [m s$^{-1}$]", SPEED_CMAP), (letters[1], "h [m]", DEPTH_CMAP))
    for j, (letter, zlab, cmap) in enumerate(panels):
        use = curves if j == 0 else [c for c in curves if not np.any(np.isclose(c[0], RISE))]   # depth: 0, 30 s, ...
        vmax = max(float(np.max(c[2 + j])) for c in use)
        nrm = Normalize(0, float(np.ceil(vmax / 10) * 10))   # axis to the largest value, rounded up to 10
        ax = fig.add_axes([0.0, 0.40 if j == 0 else y_lower, 0.92, 0.72], projection="3d")
        ax.patch.set_alpha(0)
        for T, xk, uk, hk in use[::-1]:                   # far slices first
            zk = uk if j == 0 else hk
            tk = np.full_like(xk, T)
            pts = np.column_stack([tk, xk, zk]); seg = np.stack([pts[:-1], pts[1:]], axis=1)
            lc = Line3DCollection(seg, colors=cmap(nrm(0.5 * (zk[:-1] + zk[1:]))), linewidths=1.8)
            ax.add_collection3d(lc)
        ax.set_xlim(-6, times[-1]); ax.set_ylim(-6, x_end or _x_end_km(model)); ax.set_zlim(0, nrm.vmax)   # axes clear of the first curves
        ax.set_xlabel("t [min]", labelpad=14); ax.set_ylabel("x [km]", labelpad=10)
        ax.zaxis.set_rotate_label(False); ax.set_zlabel(zlab, labelpad=10, rotation=90)
        ax.set_box_aspect((2.4, 2.4, 0.9), zoom=1.1)
        ax.grid(False)
        ax.zaxis.set_ticks_position("lower"); ax.zaxis.set_label_position("lower")   # u and h on the left
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.pane.fill = False
            axis.pane.set_edgecolor("white")
        ax.view_init(elev=view[0], azim=view[1])
        ax.text2D(-0.255, 0.62, letter, transform=ax.transAxes, fontsize=fs + 2)   # above the u and h labels
        cax = fig.add_axes([0.93, (0.58 if j == 0 else y_lower + 0.19), 0.018, 0.22])
        cb = fig.colorbar(plt.cm.ScalarMappable(norm=nrm, cmap=cmap), cax=cax); cb.set_label(zlab)
    fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.05); plt.close(fig)
    _trim(path)


def depth_model_figure(model, res, path):
    """One figure for the depth model: (A) the measured initial depth, (B) velocity and (C) depth along the path in
    time. Drawn as two parts at the same printed width and stacked."""
    import os, tempfile
    with tempfile.TemporaryDirectory() as tmp:
        a, b = os.path.join(tmp, "a.png"), os.path.join(tmp, "b.png")
        with plt.rc_context({"font.size": 14, "axes.labelsize": 14, "xtick.labelsize": 14, "ytick.labelsize": 14}):
            initial_depth(model.release, a, letter="A", fs=14, short=True); _trim(a)
            deforming_mass_3d(model, res, b, letters="BC", fs=14)
        ia, ib = plt.imread(a)[..., :3], plt.imread(b)[..., :3]
    w = max(ia.shape[1], ib.shape[1])
    pad = lambda im: np.pad(im, ((0, 0), (0, w - im.shape[1]), (0, 0)), constant_values=1.0)
    gap = np.ones((60, w, 3))
    plt.imsave(path, np.vstack([pad(ia), gap, pad(ib)]), dpi=300)


def deforming_mass_lines(model, res, path):
    """Velocity and depth along the path at equal times, and front, middle and tail against time."""
    from matplotlib.cm import ScalarMappable
    times = np.r_[np.arange(2, 21, 2), np.arange(30, 111, 10)]
    cmap = TIME_CMAP; nrm = Normalize(0, times[-1])
    fig = plt.figure(figsize=(WIDTH, 8.6))
    gs = fig.add_gridspec(3, 2, width_ratios=[1, 0.03], height_ratios=[1, 1, 0.9], hspace=0.35, wspace=0.04,
                          left=0.13, right=0.88, top=0.98, bottom=0.07)
    a0 = fig.add_subplot(gs[0, 0]); a1 = fig.add_subplot(gs[1, 0], sharex=a0); a2 = fig.add_subplot(gs[2, 0])
    cax = fig.add_subplot(gs[0:2, 1])
    for T in times:
        i = int(np.argmin(np.abs(res.t - 60 * T))); x, u, mv = res.x[i], res.u[i], res.moving[i]
        if mv.sum() < 3:
            continue
        xq = np.linspace(x[mv].min(), x[mv].max(), 600)
        h, _ = model.depth_and_slope(xq, x, mv, res.vol_at(i))
        a0.plot(xq / 1e3, model.velocity_field(xq, x, u, mv, res.vol_at(i)), lw=1.6, color=cmap(nrm(T)))
        a1.plot(xq / 1e3, h, lw=1.6, color=cmap(nrm(T)))
    a0.set_ylabel("u [m s$^{-1}$]"); a1.set_ylabel("h [m]"); a1.set_xlabel("Travel distance x [km]")
    a0.set_xlim(0, _x_end_km(model)); a0.set_ylim(bottom=0); a1.set_ylim(bottom=0)
    plt.setp(a0.get_xticklabels(), visible=False)
    cb = fig.colorbar(ScalarMappable(nrm, cmap), cax=cax); cb.set_label("Time after the release [min]")
    X = res.x / 1e3; Tm = res.t / 60
    for q, lab, ls in ((100 - model.front_q, "front", "-"), (50, "middle", (0, (6, 2))), (model.front_q, "tail", (0, (2, 2)))):
        a2.plot(Tm, np.percentile(X, q, axis=1), color="black", lw=2, ls=ls, label=lab)
    a2.plot([p["observed_s"] / 60 for p in model.case.places], [p["x"] / 1e3 for p in model.case.places], "o",
            color=OBS_COLOR, ms=7, label="observed front")
    a2.set_xlabel("Time t [min]"); a2.set_ylabel("x [km]"); a2.set_xlim(0, Tm[-1]); a2.legend(frameon=False, loc="lower right")
    for a, l in zip((a0, a1, a2), "ABC"):
        a.text(0.01, 0.97, l, transform=a.transAxes, va="top", fontsize=14)
    fig.savefig(path, dpi=300); plt.close(fig)


def overview(case, mp, model, res, path, n_times=8):
    """One figure for a case: (A) the long profile with the observation places, (B) velocity and (C) depth along
    the path at times up to the last observed arrival, with the mass-point velocity in B."""
    t_end = 1.1 * max(p["observed_s"] for p in case.places)
    times = np.r_[30.0, 90.0, np.linspace(t_end / (n_times - 2), t_end, n_times - 2)]   # two early curves for the face
    x_end = min(_x_end_km(model), 5.0 * np.ceil(1.15 * max(p["x"] for p in case.places) / 5000.0))
    fig = plt.figure(figsize=(WIDTH, 8.4))
    gs = fig.add_gridspec(3, 2, width_ratios=[1, 0.03], height_ratios=[0.8, 1, 1], hspace=0.12, wspace=0.04,
                          left=0.13, right=0.86, top=0.95, bottom=0.07)
    a0 = fig.add_subplot(gs[0, 0]); a1 = fig.add_subplot(gs[1, 0], sharex=a0); a2 = fig.add_subplot(gs[2, 0], sharex=a0)
    cax = fig.add_subplot(gs[1:, 1])
    xs = np.linspace(0, x_end * 1e3, 600)
    zs = case.path.elevation_at(xs)
    a0.fill_between(xs / 1e3, zs.min() - 200, zs, color="0.88", lw=0)
    a0.plot(xs / 1e3, zs, color="black", lw=1.6)
    last = -np.inf; below = False
    for p in sorted(case.places, key=lambda q: q["x"]):
        zp = float(case.path.elevation_at(p["x"]))
        a0.plot(p["x"] / 1e3, zp, "o", color=OBS_COLOR, ms=6, zorder=5)
        below = (p["x"] / 1e3 - last < 0.12 * x_end) and not below      # alternate labels of close places
        a0.annotate(p["name"], (p["x"] / 1e3, zp), xytext=(4, 26 if below else 8), textcoords="offset points",
                    fontsize=12, va="bottom")
        last = p["x"] / 1e3
    a0.set_ylabel("z [m]"); a0.set_ylim(zs.min() - 200, zs.max() * 1.12)
    nrm = Normalize(0, t_end / 60); cmap = TIME_CMAP
    for T in times:
        i = int(np.argmin(np.abs(res.t - T))); x, u, mv = res.x[i], res.u[i], res.moving[i]
        if mv.sum() < 3:
            continue
        xq = np.linspace(x[mv].min(), x[mv].max(), 600)
        h, _ = model.depth_and_slope(xq, x, mv, res.vol_at(i))
        a1.plot(xq / 1e3, model.velocity_field(xq, x, u, mv, res.vol_at(i)), lw=1.6, color=cmap(nrm(T / 60)))
        a2.plot(xq / 1e3, h, lw=1.6, color=cmap(nrm(T / 60)))
    a1.plot(mp.x / 1e3, mp.u, color="black", lw=1.4, ls=(0, (5, 2)), label="mass point")
    a1.legend(loc="upper right", frameon=False)
    for ax in (a1, a2):
        for p in case.places:
            ax.axvline(p["x"] / 1e3, color="0.85", lw=1, zorder=0)
    a1.set_ylabel("u [m s$^{-1}$]"); a2.set_ylabel("h [m]"); a2.set_xlabel("Travel distance x [km]")
    a0.set_xlim(0, x_end); a1.set_ylim(bottom=0); a2.set_ylim(bottom=0)
    plt.setp(a0.get_xticklabels(), visible=False); plt.setp(a1.get_xticklabels(), visible=False)
    cb = fig.colorbar(matplotlib.cm.ScalarMappable(nrm, cmap), cax=cax); cb.set_label("Time after the release [min]")
    for ax, letter in ((a0, "A"), (a1, "B"), (a2, "C")):
        ax.text(-0.17, 1.0, letter, transform=ax.transAxes, fontsize=14, va="bottom")
    fig.savefig(path, dpi=300); plt.close(fig)


def _curves(model, res, times_s):
    """(T [min], x [km], u, h) across the moving mass at the saved times nearest to times_s."""
    out = []
    for T in times_s:
        i = int(np.argmin(np.abs(res.t - T))); x, u, mv = res.x[i], res.u[i], res.moving[i]
        if mv.sum() < 3:
            continue
        xq = np.linspace(x[mv].min(), x[mv].max(), 600)
        h, _ = model.depth_and_slope(xq, x, mv, res.vol_at(i))
        out.append((res.t[i] / 60, xq / 1e3, model.velocity_field(xq, x, u, mv, res.vol_at(i)), h))
    return out



SECTION_COLORS = ["#0072BD", "#D95319", "#EDB120", "#7E2F8E", "#77AC30", "#4DBEEE", "#A2142F"]   # one colour per section


def _by_section(ax, x, y, edges, lw):
    """Plot y(x) with each profile section in its own colour."""
    for k in range(len(edges) - 1):
        m = (x >= edges[k]) & (x <= edges[k + 1])
        if m.sum() > 1:
            ax.plot(x[m], y[m], color=SECTION_COLORS[k % len(SECTION_COLORS)], lw=lw)


def _profile_and_velocity(case, mp, x_end, path, fs=14):
    """(A) long profile and (B) mass-point velocity, each section in its own colour, observation places P1, P2, ..."""
    edges = case.path.travel_m / 1e3
    fig, (a0, a1) = plt.subplots(2, 1, figsize=(WIDTH, 4.6), sharex=True, gridspec_kw=dict(hspace=0.12))
    xs = np.linspace(0, x_end, 1500); zs = case.path.elevation_at(xs * 1e3); zb = zs.min() - 200
    _by_section(a0, xs, zs, edges, 2.2)
    keep = edges <= x_end
    a0.plot(edges[keep], case.path.z[keep], "o", color="black", ms=3.5, zorder=4)
    key = []
    for n, p in enumerate(sorted(case.places, key=lambda q: q["x"]), start=1):    # short labels, names in a key
        zp = float(case.path.elevation_at(p["x"]))
        a0.plot(p["x"] / 1e3, zp, "o", color=OBS_COLOR, ms=6, zorder=5)
        a0.annotate("P%d" % n, (p["x"] / 1e3, zp), xytext=(3, 7), textcoords="offset points", fontsize=fs)
        key.append("P%d  %s" % (n, p["name"]))
    a0.text(0.98, 0.94, "\n".join(key), transform=a0.transAxes, ha="right", va="top", fontsize=fs, linespacing=1.3)
    a0.set_xlim(0, x_end); a0.set_ylim(zb, zs.max() * 1.18); a0.set_ylabel("z [m]")
    _by_section(a1, mp.x / 1e3, mp.u, edges, 2.0)
    for p in case.places:
        a1.axvline(p["x"] / 1e3, color="0.85", lw=1, zorder=0)
    a1.set_ylim(bottom=0); a1.set_xlabel("x [km]"); a1.set_ylabel("u [m s$^{-1}$]")
    for ax, letter in ((a0, "A"), (a1, "B")):
        ax.text(-0.13, 1.02, letter, transform=ax.transAxes, fontsize=fs + 2, va="bottom")
    fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.05); plt.close(fig)


def case_figure(case, mp, model, res, path, every_min=None):
    """One figure for a case: (A) long profile and (B) mass-point velocity with the observation places, and (C)
    velocity and (D) depth of the deforming mass in 3-D, drawn as in the depth-model figure. Two parts, stacked."""
    import os, tempfile
    t_end = 1.1 * max(p["observed_s"] for p in case.places)
    x_end = min(_x_end_km(model), 5.0 * np.ceil(1.15 * max(p["x"] for p in case.places) / 5000.0))
    step = every_min or (2.5 if t_end < 3600 else 5.0)
    times = np.r_[0.0, 0.5, np.arange(step, t_end / 60 + 1e-9, step)]   # from rest at t = 0
    with tempfile.TemporaryDirectory() as tmp:
        a, b = os.path.join(tmp, "a.png"), os.path.join(tmp, "b.png")
        with plt.rc_context({"font.size": 14, "axes.labelsize": 14, "xtick.labelsize": 14, "ytick.labelsize": 14}):
            _profile_and_velocity(case, mp, x_end, a, fs=14); _trim(a)
            deforming_mass_3d(model, res, b, times=times, letters="CD", fs=14, x_end=x_end, y_lower=-0.02)
        ia, ib = plt.imread(a)[..., :3], plt.imread(b)[..., :3]
    w = max(ia.shape[1], ib.shape[1])
    pad = lambda im: np.pad(im, ((0, 0), (0, w - im.shape[1]), (0, 0)), constant_values=1.0)
    plt.imsave(path, np.vstack([pad(ia), np.ones((30, w, 3)), pad(ib)]), dpi=300)
    _squeeze_rows(path, keep=30)                                    # empty bands of the 3-D panels


def drag_range(case, res, path):
    """A: velocity of the mass point along the path for each drag factor, the band between the lowest and the highest
    drag shaded. B: arrival times at the observation places, the range from the lowest to the highest drag (packet
    front if run, else the mass point), with the observed times."""
    fig, (a0, a1) = plt.subplots(2, 1, figsize=(WIDTH, 6.8))
    x_path = max(x[-1] for x in res.x_m) / 1e3
    x_end = 5.0 * np.ceil(x_path * 1.03 / 5.0)          # room for the last place
    xq = np.linspace(0, x_path * 1e3, 600)
    U = np.array([np.where(xq <= x[-1], np.interp(xq, x, u), np.nan) for x, u in zip(res.x_m, res.u_ms)])
    a0.fill_between(xq / 1e3, np.nanmin(U, axis=0), np.nanmax(U, axis=0), color="#9ecae1", lw=0, label="drag range")
    i1 = int(np.argmin(np.abs(np.log(res.factors))))
    a0.plot(res.x_m[i1] / 1e3, res.u_ms[i1], color="black", lw=2, label="case drag" if np.isclose(res.factors[i1], 1) else None)
    for p in case.places:
        for ax in (a0, a1):
            ax.axvline(p["x"] / 1e3, color="0.8", lw=1, zorder=0)
    a0.set_ylabel("Velocity u [m s$^{-1}$]"); a0.set_xlim(0, x_end); a0.set_ylim(bottom=0)
    a0.legend(loc="upper right", frameon=False)
    arr = res.packets_s if res.packets_s is not None else res.mass_point_s
    xp = np.array([p["x"] for p in case.places]) / 1e3
    lo, hi = np.nanmin(arr, axis=0) / 60, np.nanmax(arr, axis=0) / 60
    a1.vlines(xp, lo, hi, color="#3182bd", lw=6, label="drag range")
    a1.plot(xp, arr[i1] / 60, "o", color="black", ms=7, label="case drag")
    a1.plot(xp, res.observed_s / 60, "D", color=OBS_COLOR, ms=7, label="observed")
    for k, (x, nm) in enumerate(zip(xp, res.places)):          # names on two levels so close places do not touch
        a1.text(x, 1.01 + 0.09 * (k % 2), nm, transform=a1.get_xaxis_transform(), ha="center", va="bottom", fontsize=12)
    a1.set_xlabel("Travel distance x [km]"); a1.set_ylabel("Arrival time [min]")
    a1.set_xlim(0, x_end); a1.set_ylim(bottom=0)
    a1.legend(loc="upper left", frameon=False)
    for ax, L in ((a0, "A"), (a1, "B")):
        ax.text(-0.11, 1.02, L, transform=ax.transAxes, fontsize=14, va="bottom")
    fig.tight_layout(); fig.savefig(path, dpi=300); plt.close(fig)
