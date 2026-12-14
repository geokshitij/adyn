"""MP4 animation of a packet run: velocity and depth along the path, one frame per saved time."""
from __future__ import annotations

import shutil

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize

from .plots import DEPTH_CMAP, SPEED_CMAP


def _ffmpeg():
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        exe = shutil.which("ffmpeg")
        if exe is None:
            raise RuntimeError("an MP4 needs ffmpeg: pip install imageio-ffmpeg, or install ffmpeg")
        return exe


def animate(model, res, path, fps=24, u_max=None, h_max=None, dynamic_depth=False):
    """Write an MP4 of velocity (top) and depth (bottom) along the path. Each saved time of `res` is one frame.
    With dynamic_depth the velocity and depth axes follow the largest values of the nearby frames; the colours keep one scale."""
    plt.rcParams["animation.ffmpeg_path"] = _ffmpeg()
    x_end = model.edges[-1] / 1e3
    xq = np.linspace(model.release.crown, model.edges[-1], 2000)
    H = []
    for i, (xp, mv) in enumerate(zip(res.x, res.moving)):
        H.append(model.depth_and_slope(xq, xp, mv, res.vol_at(i))[0] if mv.sum() >= 2 else np.zeros_like(xq))
    H = np.array(H)
    late = np.asarray(res.t) >= 60.0                 # after the first minute the release has collapsed
    h_max = h_max or float(np.ceil(H[late].max() / 10) * 10 if late.any() else np.ceil(H.max() / 10) * 10)
    peak = H.max(axis=1); w = max(3, len(peak) // 60)
    h_lim = np.array([max(5.0, 1.15 * peak[max(0, i - w):i + w + 1].max()) for i in range(len(peak))])
    up = np.array([u[m].max() if m.any() else 0.0 for u, m in zip(res.u, res.moving)])
    u_max = u_max or float(np.ceil(up.max() / 10) * 10)
    u_lim = np.array([max(5.0, 1.15 * up[max(0, i - w):i + w + 1].max()) for i in range(len(up))])

    fig, (a0, a1) = plt.subplots(2, 1, figsize=(12, 6.75), dpi=160, sharex=True)
    fig.subplots_adjust(left=0.08, right=0.97, top=0.88, bottom=0.11, hspace=0.12)
    for a in (a0, a1):
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
        for p in model.case.places:
            a.axvline(p["x"] / 1e3, color="0.85", lw=1, zorder=0)
        a.tick_params(labelsize=14)
    place_labels = [a0.text(p["x"] / 1e3, u_max * 1.02, p["name"], ha="center", va="bottom", fontsize=13, color="0.35")
                    for p in model.case.places]
    a0.set_xlim(model.release.crown / 1e3, x_end); a0.set_ylim(0, u_max); a1.set_ylim(0, h_max)
    a0.set_ylabel("Velocity u [m s$^{-1}$]", fontsize=15); a1.set_ylabel("Depth h [m]", fontsize=15)
    a1.set_xlabel("Travel distance x [km]", fontsize=15)
    nu, nh = Normalize(0, u_max), Normalize(0, h_max)
    line = LineCollection([], linewidths=3); a0.add_collection(line)
    dots = a0.scatter([], [], s=12, color="0.25", zorder=3)
    hline = LineCollection([], linewidths=3); a1.add_collection(hline)
    title = fig.text(0.08, 0.95, "", fontsize=18, va="center")

    writer = FFMpegWriter(fps=fps, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "20"])
    with writer.saving(fig, path, dpi=160):
        for i, t in enumerate(res.t):
            xp, up, mv = res.x[i], res.u[i], res.moving[i]
            if mv.sum() >= 2:
                xs = np.linspace(xp[mv].min(), xp[mv].max(), 400)
                us = model.velocity_field(xs, xp, up, mv, res.vol_at(i))
                pts = np.column_stack([xs / 1e3, us]); seg = np.stack([pts[:-1], pts[1:]], axis=1)
                line.set_segments(seg); line.set_color(SPEED_CMAP(nu(0.5 * (us[:-1] + us[1:]))))
            else:
                line.set_segments([])
            dots.set_offsets(np.column_stack([xp / 1e3, up]))
            hk = H[i]; on = hk > 0.05
            if on.sum() >= 2:
                k0, k1 = np.flatnonzero(on)[[0, -1]]
                pts = np.column_stack([xq[k0:k1 + 1] / 1e3, hk[k0:k1 + 1]]); sg = np.stack([pts[:-1], pts[1:]], axis=1)
                hline.set_segments(sg); hline.set_color(DEPTH_CMAP(nh(0.5 * (hk[k0:k1] + hk[k0 + 1:k1 + 1]))))
            else:
                hline.set_segments([])
            if dynamic_depth:
                a1.set_ylim(0, h_lim[i]); a0.set_ylim(0, u_lim[i])
                for tx in place_labels:
                    tx.set_y(u_lim[i] * 1.02)
            title.set_text("t = %d min %02d s" % (t // 60, t % 60))
            writer.grab_frame()
    plt.close(fig)


def animate_map(model, res, path, fps=24, h_max=None, to_km=None):
    """Write an MP4 of the flow on a contour map: the depth along the path line, coloured by depth, on contours of the
    DEM. Needs a [map] block in the case (dem: GeoTIFF, path: CSV with x_m, y_m, map_km) and rasterio.
    to_km: show the path only to this map km; the video ends when 95 % of the mass has passed it. The flow is drawn as an
    image as wide as the flow width of the case."""
    plt.rcParams["animation.ffmpeg_path"] = _ffmpeg()
    fig, draw, n_frames = _map_scene(model, res, h_max, to_km)
    writer = FFMpegWriter(fps=fps, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "20"])
    with writer.saving(fig, path, dpi=160):
        for i in range(n_frames):
            draw(i)
            writer.grab_frame()
    plt.close(fig)


def map_frames(model, res, minutes, path_fmt, h_max=None, to_km=None, dpi=110):
    """Still frames of the map view at the saved times nearest to `minutes`, written to path_fmt % minute (PNG).
    The trace of the flow so far is drawn under each frame. Returns the paths."""
    fig, draw, _ = _map_scene(model, res, h_max, to_km)
    out = []
    for minute in minutes:
        draw(int(np.argmin(np.abs(res.t - 60.0 * minute))), still=True)
        out.append(path_fmt % minute)
        fig.savefig(out[-1], dpi=dpi)
    plt.close(fig)
    return out


def _map_scene(model, res, h_max=None, to_km=None):
    """The map figure and a function draw(i) that sets the flow at saved time i; also the number of frames."""
    import rasterio
    from .plots import scale_bar
    case = model.case; m = case.cfg["map"]
    with rasterio.open(case._file(m["dem"])) as d:
        z = d.read(1).astype(float); tr = d.transform
        nodata = d.nodata
    if nodata is not None and np.isfinite(nodata):
        z[z == nodata] = np.nan
    gx = tr.c + tr.a * (np.arange(z.shape[1]) + 0.5); gy = tr.f + tr.e * (np.arange(z.shape[0]) + 0.5)
    tb = case.table(m["path"]); px, py, pkm = tb["x_m"], tb["y_m"], tb["map_km"]
    n_ext = 0                                            # path points added over the release
    km0 = float(np.interp(model.release.crown, case.path.travel_m, case.path.map_km, left=np.nan))
    if not np.isfinite(km0):                             # crown above the first profile point: extend along the first section
        km0 = case.path.map_km[0] + model.release.crown / 1000 * np.cos(np.radians(case.path.slope_deg[0]))
    if km0 < pkm[0] and not m.get("outline"):            # no outline: draw the release by extending the path back
        d = np.array([px[1] - px[0], py[1] - py[0]]); d /= np.hypot(*d)
        back = np.arange(pkm[0] - km0, 0, -0.03)[::-1]   # km behind the first path point
        px = np.r_[px[0] - d[0] * back[::-1] * 1000, px]; py = np.r_[py[0] - d[1] * back[::-1] * 1000, py]
        pkm = np.r_[pkm[0] - back[::-1], pkm]; n_ext = len(back)
    if to_km is not None:
        keep = pkm <= to_km; px, py, pkm = px[keep], py[keep], pkm[keep]
        x_lim = float(case.path.travel_at_map_km(to_km))
        done = (res.x >= x_lim).mean(axis=1) >= 0.95
        n_frames = int(np.argmax(done)) + 1 if done.any() else len(res.t)
    else:
        n_frames = len(res.t)
    xs = case.path.travel_at_map_km(pkm)                       # travel distance of each path point
    H = np.array([model.depth_and_slope(xs, xp, mv, res.vol_at(i))[0] if mv.sum() >= 2 else np.zeros_like(xs)
                  for i, (xp, mv) in enumerate(zip(res.x, res.moving))])
    h_max = h_max or float(np.ceil(np.percentile(H.max(axis=1), 95) / 10) * 10)
    nh = Normalize(0, h_max)

    fig, ax = plt.subplots(figsize=(9, 8), dpi=160)
    fig.subplots_adjust(left=0.02, right=0.88, top=0.92, bottom=0.02)
    gyy, gxx = np.gradient(np.where(np.isfinite(z), z, np.nanmean(z)), abs(tr.e), tr.a)
    az, alt = np.radians(315.0), np.radians(45.0)
    slope = np.arctan(np.hypot(gxx, gyy)); aspect = np.arctan2(-gxx, gyy)
    shade = np.sin(alt) * np.cos(slope) + np.cos(alt) * np.sin(slope) * np.cos(az - aspect)
    ax.imshow(np.where(np.isfinite(z), shade, np.nan), extent=(gx[0] / 1e3, gx[-1] / 1e3, gy[-1] / 1e3, gy[0] / 1e3),
              cmap="Greys_r", vmin=-0.2, vmax=1.2, alpha=0.35, interpolation="bilinear", zorder=0)
    step = float(m.get("contour_m", 250.0))
    ax.contour(gx / 1e3, gy / 1e3, z, levels=np.arange(np.floor(np.nanmin(z) / step) * step, np.nanmax(z), step),
               colors="0.72", linewidths=0.5)
    ax.plot(px / 1e3, py / 1e3, color="0.55", lw=1.0)
    for p in case.places:
        if p["x"] > xs.max() + 1.0:
            continue
        k = int(np.argmin(np.abs(xs - p["x"])))
        ax.scatter(px[k] / 1e3, py[k] / 1e3, s=60, color="white", edgecolor="black", zorder=5)
    pad = 3.0
    ax.set_xlim(px.min() / 1e3 - pad, px.max() / 1e3 + pad); ax.set_ylim(py.min() / 1e3 - pad, py.max() / 1e3 + pad)
    ax.set_aspect("equal"); ax.axis("off")
    span = max(px.max() - px.min(), py.max() - py.min()) / 1e3
    scale_bar(ax, 10.0 if span > 40 else (5.0 if span > 15 else 2.0))
    # the flow as an image: each map cell within half the flow width of the path takes the depth of the nearest path point
    from scipy.spatial import cKDTree
    cell = float(m.get("flow_cell_m", 40.0)); hw = 0.5 * model.width(xs)
    ds = np.median(np.diff(xs)); k = max(int(1500.0 / ds), 1)
    if k > 1:                                            # drawn width eased over 1.5 km (the model width is unchanged)
        from scipy.ndimage import uniform_filter1d
        hw = uniform_filter1d(hw, k, mode="nearest")
    gxs = np.arange(px.min() - hw.max(), px.max() + hw.max(), cell); gys = np.arange(py.min() - hw.max(), py.max() + hw.max(), cell)
    GX, GY = np.meshgrid(gxs, gys)
    dist, near = cKDTree(np.column_stack([px, py])).query(np.column_stack([GX.ravel(), GY.ravel()]))
    tx, ty = np.gradient(px), np.gradient(py); tn = np.hypot(tx, ty); tx, ty = tx / tn, ty / tn
    along = (GX.ravel() - px[near]) * tx[near] + (GY.ravel() - py[near]) * ty[near]
    end = ((near == 0) & (along < 0)) | ((near == len(px) - 1) & (along > 0))     # no caps beyond the path ends
    inside = (dist <= hw[near]) & ~end
    if m.get("outline"):                                 # over the release, draw the mapped outline instead of a band
        from matplotlib.path import Path as MPath
        from .build import read_polygon
        poly = MPath(read_polygon(case._file(m["outline"])))
        in_poly = poly.contains_points(np.column_stack([GX.ravel(), GY.ravel()]))
        src = in_poly.reshape(GX.shape) & ~inside.reshape(GX.shape)      # the source: cells of the outline off the band
        inside = inside & ~in_poly
    inside = inside.reshape(GX.shape); near = near.reshape(GX.shape)
    ext = (gxs[0] / 1e3, gxs[-1] / 1e3, gys[0] / 1e3, gys[-1] / 1e3)
    trace = ax.imshow(np.zeros(GX.shape + (4,)), extent=ext, origin="lower", interpolation="bilinear", zorder=3)
    flow = ax.imshow(np.zeros(GX.shape + (4,)), extent=ext, origin="lower", interpolation="bilinear", zorder=4)
    covered = np.zeros(GX.shape, bool)
    x_start = float(case.path.travel_at_map_km(pkm[0]))   # mass behind this point is still in the source
    if not m.get("outline"):
        src = np.zeros(GX.shape, bool)
    fade = float(m.get("fade_depth_m", 3.0))            # thinner flow fades out, so the front and tail taper
    cax = fig.add_axes([0.90, 0.25, 0.02, 0.4])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=nh, cmap=DEPTH_CMAP), cax=cax); cb.set_label("Depth h [m]", fontsize=14)
    cb.ax.tick_params(labelsize=12)
    title = fig.text(0.04, 0.95, "", fontsize=18, va="center")

    def draw(i, still=False):
        nonlocal covered
        t = res.t[i]
        img = np.where(inside, H[i][near], 0.0)
        back = res.x[i] < x_start                     # packets still in the source
        if src.any() and back.any():
            hs, _ = model.depth_and_slope(res.x[i][back], res.x[i], res.moving[i] | back, res.vol_at(i))
            img = np.where(src, float(np.mean(hs)) * back.mean() ** 0.5, img)
        rgba = DEPTH_CMAP(nh(img)); rgba[..., 3] = np.clip(img / fade, 0, 1)
        flow.set_data(rgba)
        if still:                                     # the trace from the largest depth up to time i
            covered = (inside & (H[:i + 1].max(axis=0)[near] > 0.5)) | src
        covered |= img > 0.5
        tr_rgba = np.zeros(GX.shape + (4,)); tr_rgba[..., :3] = (0.62, 0.72, 0.80); tr_rgba[..., 3] = 0.35 * covered
        trace.set_data(tr_rgba)
        title.set_text("t = %d min %02d s" % (t // 60, t % 60))

    return fig, draw, n_frames
