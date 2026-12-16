"""Build a case folder from four inputs: a DEM, a release (outline and volume, or a DoD), zone types, and optional
observed arrivals. The path is traced downhill on the DEM, the long profile is cut into straight sections, the release
thickness is spread over height bands, and the valley width is measured across the path.

Needs rasterio (pip install "avel[build]").
"""
from __future__ import annotations

import csv
import json
import os

import numpy as np

PRESETS = {                                   # basal friction angle [deg], solid fraction, erosion
    "face": dict(delta=25.0, alpha_s=0.60, erosion=False),
    "avalanche": dict(delta=15.0, alpha_s=0.60, erosion=True),
    "river": dict(delta=1.0, alpha_s=0.40, erosion=True),
}
DEFAULT_DRAG = dict(beta_upper=4.0e-4, beta_lower=8.0e-4, packet_beta_upper=3.2e-4, packet_beta_lower=1.0e-3)   # Lhende 2026, rounded


# ---- DEM ----
def load_dem(path, res=60.0):
    """DEM resampled to `res` m in a projected CRS (UTM chosen from the centre if the DEM is geographic).
    Returns (z, transform, crs) with nan outside the data."""
    import rasterio
    from rasterio.warp import Resampling, calculate_default_transform, reproject
    with rasterio.open(path) as src:
        crs = src.crs
        if crs.is_geographic:
            lon = 0.5 * (src.bounds.left + src.bounds.right); lat = 0.5 * (src.bounds.bottom + src.bounds.top)
            crs = rasterio.crs.CRS.from_epsg((32600 if lat >= 0 else 32700) + int((lon + 180) // 6) + 1)
        tr, w, h = calculate_default_transform(src.crs, crs, src.width, src.height, *src.bounds, resolution=res)
        z = np.full((h, w), np.nan, dtype="float32")
        reproject(rasterio.band(src, 1), z, src_transform=src.transform, src_crs=src.crs, dst_transform=tr, dst_crs=crs,
                  resampling=Resampling.average, src_nodata=src.nodata, dst_nodata=np.nan)
    return z, tr, crs


def _rc(tr, x, y):
    return int((y - tr.f) / tr.e), int((x - tr.c) / tr.a)


def _xy(tr, r, c):
    return tr.c + tr.a * (c + 0.5), tr.f + tr.e * (r + 0.5)


def sample(z, tr, x, y):
    """Bilinear DEM value at points x, y."""
    fc = (np.asarray(x) - tr.c) / tr.a - 0.5; fr = (np.asarray(y) - tr.f) / tr.e - 0.5
    c0 = np.clip(np.floor(fc).astype(int), 0, z.shape[1] - 2); r0 = np.clip(np.floor(fr).astype(int), 0, z.shape[0] - 2)
    a = np.clip(fc - c0, 0, 1); b = np.clip(fr - r0, 0, 1)
    return ((1 - a) * (1 - b) * z[r0, c0] + a * (1 - b) * z[r0, c0 + 1] + (1 - a) * b * z[r0 + 1, c0] + a * b * z[r0 + 1, c0 + 1])


# ---- path ----
def trace_path(z, tr, x0, y0, max_km=150.0, smooth_cells=5):
    """Path downhill from (x0, y0): at each step to the lowest neighbour not yet visited, so that the path also crosses
    pits and flats; stops at the edge of the data or after max_km. Returns x, y [m] smoothed over a few cells."""
    r, c = _rc(tr, x0, y0)
    seen = {(r, c)}; cells = [(r, c)]
    step = abs(tr.a); n_max = int(max_km * 1000 / step)
    nb = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    for _ in range(n_max):
        best = None
        for dr, dc in nb:
            rr, cc = r + dr, c + dc
            if not (0 <= rr < z.shape[0] and 0 <= cc < z.shape[1]) or (rr, cc) in seen or not np.isfinite(z[rr, cc]):
                continue
            v = z[rr, cc] + 1e-6 * np.hypot(dr, dc)        # prefer straight steps on ties
            if best is None or v < best[0]:
                best = (v, rr, cc)
        if best is None:
            break
        _, r, c = best; seen.add((r, c)); cells.append((r, c))
        if r in (0, z.shape[0] - 1) or c in (0, z.shape[1] - 1):
            break
    xy = np.array([_xy(tr, r, c) for r, c in cells])
    if smooth_cells > 1 and len(xy) > smooth_cells:
        k = np.ones(smooth_cells) / smooth_cells
        xs = np.convolve(np.pad(xy[:, 0], smooth_cells // 2, mode="edge"), k, "valid")
        ys = np.convolve(np.pad(xy[:, 1], smooth_cells // 2, mode="edge"), k, "valid")
        xy = np.column_stack([xs, ys]); xy[0] = (x0, y0)
    return xy[:, 0], xy[:, 1]


def route(z, tr, crs, x0, y0, smooth_m=0.0):
    """Path and drainage area with pysheds: pits and depressions filled, flats resolved, D8 directions, flow
    accumulation. The path follows the D8 directions from (x0, y0) to the edge of the data and is smoothed over
    smooth_m. Returns x, y [m] and the drainage area [km2] along the path."""
    import tempfile
    import rasterio
    if not hasattr(np, "in1d"):                          # pysheds 0.5 calls np.in1d, removed in NumPy 2
        np.in1d = np.isin
    from pysheds.grid import Grid
    with tempfile.TemporaryDirectory() as tmp:
        f = os.path.join(tmp, "dem.tif")
        with rasterio.open(f, "w", driver="GTiff", height=z.shape[0], width=z.shape[1], count=1, dtype="float32",
                           crs=crs, transform=tr, nodata=-9999.0) as d:
            d.write(np.where(np.isfinite(z), z, -9999.0).astype("float32"), 1)
        grid = Grid.from_raster(f)
        dem = grid.read_raster(f)
        filled = grid.resolve_flats(grid.fill_depressions(grid.fill_pits(dem)))
        fdir = np.asarray(grid.flowdir(filled))
        acc = np.asarray(grid.accumulation(grid.flowdir(filled)))
    step = {64: (-1, 0), 128: (-1, 1), 1: (0, 1), 2: (1, 1), 4: (1, 0), 8: (1, -1), 16: (0, -1), 32: (-1, -1)}
    r, c = _rc(tr, x0, y0); cells = [(r, c)]; seen = {(r, c)}
    while True:
        d = step.get(int(fdir[r, c]))
        if d is None:
            break
        r, c = r + d[0], c + d[1]
        if not (0 <= r < z.shape[0] and 0 <= c < z.shape[1]) or (r, c) in seen or not np.isfinite(z[r, c]):
            break
        seen.add((r, c)); cells.append((r, c))
    xy = np.array([_xy(tr, rr, cc) for rr, cc in cells])
    area = np.array([acc[rr, cc] for rr, cc in cells]) * abs(tr.a * tr.e) / 1e6
    keep = simplify_line(xy, 0.75 * abs(tr.a))          # drop the D8 zig-zag, which lengthens the path; keep the bends
    xy, area = xy[keep], area[keep]
    n = max(int(smooth_m / abs(tr.a)), 1)
    if n > 1 and len(xy) > n:
        k = np.ones(n) / n
        xy = np.column_stack([np.convolve(np.pad(xy[:, j], n // 2, mode="edge"), k, "valid")[:len(xy)] for j in (0, 1)])
        xy[0] = (x0, y0)
    return xy[:, 0], xy[:, 1], area


def simplify_line(xy, tol):
    """Douglas-Peucker in plan view: indices of the kept vertices."""
    keep = {0, len(xy) - 1}; stack = [(0, len(xy) - 1)]
    while stack:
        i, j = stack.pop()
        if j <= i + 1:
            continue
        a, b = xy[i], xy[j]; ab = b - a; L = np.hypot(*ab)
        p = xy[i + 1:j] - a
        d = np.abs(ab[0] * p[:, 1] - ab[1] * p[:, 0]) / L if L > 0 else np.hypot(p[:, 0], p[:, 1])
        k = int(np.argmax(d)) + i + 1
        if d[k - i - 1] > tol:
            keep.add(k); stack += [(i, k), (k, j)]
    return np.array(sorted(keep))


def junctions(s, area, min_tributary_km2=10.0, merge_m=1000.0):
    """Tributary junctions along the path: (map distance [m], main-stem area, tributary area [km2]). Area gains within
    merge_m of each other are one junction (a confluence is often spread over a few cells)."""
    out = []
    for i in range(1, len(area)):
        t = area[i] - area[i - 1]
        if t <= 0:
            continue
        if out and s[i] - out[-1][0] <= merge_m:
            out[-1][2] += t
        elif t >= 0.2 * min_tributary_km2:
            out.append([float(s[i]), float(area[i - 1]), float(t)])
    return [tuple(j) for j in out if j[2] >= min_tributary_km2]


def friction_steps(face_end_m, juncs, delta_reach=15.0, delta_river=1.0, river_area_km2=500.0, factor=0.8):
    """Friction along the path, never rising downstream: delta_reach below the face, multiplied by `factor` at each
    tributary junction and never below delta_river; the first junction where a tributary at least as large as the main
    stem joins and the joined catchment exceeds river_area_km2 starts the river zone.
    Returns the reach zones [(from_m, to_m, delta)] and the river start."""
    zones, start, delta = [], face_end_m, delta_reach
    for sj, a, t in juncs:
        if sj <= face_end_m:
            continue
        zones.append((start, sj, delta))
        if t >= a and a + t >= river_area_km2:
            return zones, sj
        delta = max(delta * factor, delta_river); start = sj
    zones.append((start, None, delta))
    return zones, None


def resample_path(x, y, ds=30.0):
    s = np.r_[0.0, np.cumsum(np.hypot(np.diff(x), np.diff(y)))]
    si = np.arange(0.0, s[-1], ds)
    return np.interp(si, s, x), np.interp(si, s, y), si


# ---- long profile ----
def simplify(s, z, tol):
    """Douglas-Peucker on a profile with a vertical tolerance: indices of the kept points."""
    keep = {0, len(s) - 1}; stack = [(0, len(s) - 1)]
    while stack:
        i, j = stack.pop()
        if j <= i + 1:
            continue
        line = z[i] + (z[j] - z[i]) * (s[i + 1:j] - s[i]) / (s[j] - s[i])
        k = int(np.argmax(np.abs(z[i + 1:j] - line))) + i + 1
        if abs(z[k] - line[k - i - 1]) > tol:
            keep.add(k); stack += [(i, k), (k, j)]
    return np.array(sorted(keep))


def long_profile(z, tr, x, y, s, tol=50.0, min_len=2000.0, min_drop=0.002):
    """Bed elevation along the path made non-rising, cut into straight sections with a drop of at least min_drop per m
    (flat steps from the fill are merged into the next section). Returns the map distance [m], elevation [m] and
    travel distance over the ground [m] of the section ends."""
    zb = np.minimum.accumulate(sample(z, tr, x, y))
    k = simplify(s, zb, tol)
    keep = [k[0]]
    for i in k[1:-1]:                                    # drop sections shorter than min_len
        if s[i] - s[keep[-1]] >= min_len:
            keep.append(i)
    keep.append(k[-1])
    keep = list(keep)
    while True:                                          # merge flat steps (from the non-rising fill) into the next section
        ds = np.diff(s[keep]); dz = -np.diff(zb[keep])
        flat = [i for i in range(len(ds)) if dz[i] < min_drop * ds[i]]
        if not flat or len(keep) <= 2:
            break
        i = flat[0]
        del keep[i + 1 if i + 1 < len(keep) - 1 else i]
    keep = np.array(keep)
    ds, dz = np.diff(s[keep]), np.diff(zb[keep])
    travel = np.r_[0.0, np.cumsum(np.hypot(ds, dz))]
    return s[keep], zb[keep], travel


# ---- release ----
def read_polygon(path):
    """Outer ring of the first polygon in a GeoJSON file, in its own coordinates."""
    g = json.load(open(path, encoding="utf-8"))
    geom = g["features"][0]["geometry"] if g.get("type") == "FeatureCollection" else g.get("geometry", g)
    ring = geom["coordinates"][0] if geom["type"] == "Polygon" else geom["coordinates"][0][0]
    return np.array(ring, float)[:, :2]


def polygon_cells(z, tr, ring):
    from matplotlib.path import Path as MPath
    r0, c0 = _rc(tr, ring[:, 0].min(), ring[:, 1].max()); r1, c1 = _rc(tr, ring[:, 0].max(), ring[:, 1].min())
    rr, cc = np.mgrid[max(r0, 0):min(r1 + 2, z.shape[0]), max(c0, 0):min(c1 + 2, z.shape[1])]
    xs, ys = _xy(tr, rr.ravel(), cc.ravel())
    inside = MPath(ring).contains_points(np.column_stack([xs, ys]))
    return rr.ravel()[inside], cc.ravel()[inside], xs[inside], ys[inside]


def release_from_outline(z, tr, ring, volume, thickness=None, band=50.0):
    """Release from an outline: area, centre, crown and toe elevations, and the volume per height band. Without a
    thickness grid (DoD) the thickness is uniform, volume / area."""
    rr, cc, xs, ys = polygon_cells(z, tr, ring)
    cell = abs(tr.a * tr.e)
    zc = z[rr, cc]
    th = np.full(len(rr), volume / (len(rr) * cell)) if thickness is None else np.maximum(thickness[rr, cc], 0)
    if not np.isfinite(volume):                        # volume from the DoD
        volume = float((th * cell).sum())
    w = th / th.sum()
    centre = (float((w * xs).sum()), float((w * ys).sum()))
    lo = np.floor(np.nanmin(zc) / band) * band
    edges = np.arange(lo, np.nanmax(zc) + band, band)
    vol = np.array([(th[(zc >= a) & (zc < a + band)] * cell).sum() for a in edges[:-1]])
    vol = vol * volume / vol.sum()
    return dict(area=float(len(rr) * cell), centre=centre, crown_z=float(np.nanmax(zc)), toe_z=float(np.nanmin(zc)),
                band_lower=edges[:-1], band_volume=vol, xs=xs, ys=ys)


# ---- valley width ----
def valley_width(z, tr, x, y, s, every=1000.0, above=30.0, half=1500.0, ds=30.0):
    """Width [m] of the valley floor across the path: the connected stretch of the cross-section around the path that
    is at most `above` m higher than the bed, averaged per `every` m of path."""
    tx, ty = np.gradient(x), np.gradient(y); n = np.hypot(tx, ty); nx, ny = -ty / n, tx / n
    off = np.arange(-half, half + ds, ds); mid = len(off) // 2
    wid = np.full(len(s), np.nan)
    for i in range(0, len(s), max(int(200 / max(np.median(np.diff(s)), 1)), 1)):
        prof = sample(z, tr, x[i] + off * nx[i], y[i] + off * ny[i])
        ok = prof <= prof[mid] + above
        a = mid
        while a > 0 and ok[a - 1]:
            a -= 1
        b = mid
        while b < len(off) - 1 and ok[b + 1]:
            b += 1
        wid[i] = (b - a + 1) * ds
    km = np.arange(0.0, s[-1], every)
    out = []
    for k0 in km:
        sel = (s >= k0) & (s < k0 + every) & np.isfinite(wid)
        out.append((k0 / 1000, (k0 + every) / 1000, float(np.nanmedian(wid[sel])) if sel.any() else np.nan))
    return out


# ---- zones ----
def zones_by_slope(prof_s, prof_z, travel, face_slope=15.0, river_slope=2.0, junction_km=None):
    """Zone limits in map km: face to the first section end below which the bed is gentler than face_slope, avalanche
    reach to the junction (or to the first section gentler than river_slope), river after."""
    slope = np.degrees(np.arcsin(np.clip(-np.diff(prof_z) / np.diff(travel), -1, 1)))
    i_face = next((i for i, a in enumerate(slope) if a < face_slope and i > 0), 1)
    face_end = prof_s[i_face] / 1000
    if junction_km is not None:
        river_start = junction_km
    else:
        j = next((i for i, a in enumerate(slope) if i >= i_face and a < river_slope), len(slope))
        river_start = prof_s[min(j, len(prof_s) - 1)] / 1000
    return face_end, river_start, i_face


# ---- the case ----
def build_case(out, dem, outline=None, point=None, volume=None, dod=None, junction_km=None, observations=None,
               res=60.0, name="event", outline_crs=None, min_tributary_km2=10.0, delta_reach=15.0, junction_factor=0.8):
    """Write a case folder `out` from the four inputs. Returns the path of case.toml."""
    import rasterio
    os.makedirs(out, exist_ok=True)
    z, tr, crs = load_dem(dem, res)
    if outline is not None:
        ring = read_polygon(outline)
        if outline_crs is None and abs(ring[:, 0]).max() <= 180 and abs(ring[:, 1]).max() <= 90:
            outline_crs = "EPSG:4326"
        if outline_crs is not None and str(outline_crs) != str(crs):
            from rasterio.warp import transform as wtransform
            xs, ys = wtransform(outline_crs, crs, ring[:, 0].tolist(), ring[:, 1].tolist()); ring = np.column_stack([xs, ys])
        thick = None
        if dod is not None:
            thick, _, _ = load_dem(dod, res)                # DoD on the same grid: positive = lost thickness
            thick = np.where(np.isfinite(thick), thick, 0.0)
        rel = release_from_outline(z, tr, ring, volume if volume is not None else float("nan"), thick)
        x0, y0 = rel["centre"]
    else:
        x0, y0 = point; rel = None

    try:
        px, py, area = route(z, tr, crs, x0, y0)
    except ImportError:                                  # without pysheds: lowest-neighbour walk, no junctions
        px, py = trace_path(z, tr, x0, y0); area = None
    s_raw = np.r_[0.0, np.cumsum(np.hypot(np.diff(px), np.diff(py)))]
    px, py, ps = resample_path(px, py)
    prof_s, prof_z, travel = long_profile(z, tr, px, py, ps)
    face_end, river_slope_start, i_face = zones_by_slope(prof_s, prof_z, travel)
    juncs = junctions(np.interp(ps, s_raw, s_raw), np.interp(ps, s_raw, area), min_tributary_km2) if area is not None else []
    reach, river_m = friction_steps(face_end * 1000, juncs, delta_reach, factor=junction_factor)
    if junction_km is not None:                          # the user's river start wins
        river_m = junction_km * 1000
        reach = [(a, b if b is None or b < river_m else river_m, d) for a, b, d in reach if a < river_m]
        reach[-1] = (reach[-1][0], river_m, reach[-1][2])
    elif river_m is None:
        river_m = river_slope_start * 1000
        reach = [(a, b, d) for a, b, d in reach if a < river_m]
        reach[-1] = (reach[-1][0], river_m, reach[-1][2])

    # path direction near the start, for the crown and toe positions of the release
    k = min(int(1000 / 30.0), len(px) - 1)
    d = np.array([px[k] - px[0], py[k] - py[0]]); d /= np.linalg.norm(d)
    if rel is not None:
        proj = (rel["xs"] - x0) * d[0] + (rel["ys"] - y0) * d[1]
        crown_m, toe_m = float(proj.min()), float(proj.max())
    else:
        crown_m, toe_m = -250.0, 250.0

    np.savetxt(os.path.join(out, "path_xy.csv"), np.column_stack([px, py, ps / 1000]), delimiter=",",
               header="x_m,y_m,map_km", comments="", fmt=["%.1f", "%.1f", "%.3f"])
    with open(os.path.join(out, "profile_points.txt"), "w", encoding="utf-8") as f:
        f.write("# Long profile traced on the DEM: point, distance over the ground from the release centre [km], bed elevation [m]\n")
        for i, (t, zz) in enumerate(zip(travel, prof_z)):
            f.write("P%-3d %9.3f %7.0f\n" % (i + 1, t / 1000, zz))
    with open(os.path.join(out, "flood_width.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["map_km_from", "map_km_to", "width_m"])
        for a, b, v in valley_width(z, tr, px, py, ps):
            w.writerow([f"{a:.1f}", f"{b:.1f}", f"{v:.0f}" if np.isfinite(v) else ""])
    if rel is not None:
        with open(os.path.join(out, "release_bands.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f); w.writerow(["band_lower_m", "volume_loss_m3"])
            for a, v in zip(rel["band_lower"], rel["band_volume"]):
                w.writerow([f"{a:.1f}", f"{v:.1f}"])
    zw = np.where(np.isfinite(z), z, np.nan).astype("float32")
    with rasterio.open(os.path.join(out, "dem.tif"), "w", driver="GTiff", height=z.shape[0], width=z.shape[1], count=1,
                       dtype="float32", crs=crs, transform=tr, nodata=np.nan, compress="deflate") as dst:
        dst.write(zw, 1)

    obs = []
    if observations:
        for r in csv.DictReader(open(observations, encoding="utf-8")):
            if r.get("map_km"):
                km = float(r["map_km"])
            else:
                j = int(np.argmin(np.hypot(px - float(r["x"]), py - float(r["y"])))); km = ps[j] / 1000
            obs.append((r["name"], km, float(r["time_s"])))

    def zone(nm, lo, hi, beta, pbeta, delta=None):
        p = PRESETS[nm.split()[0]]
        lines = ["[[zone]]", f'name = "{nm}"']
        if lo is not None: lines.append(f"from_km = {lo}")
        if hi is not None: lines.append(f"to_km = {hi}")
        lines += [f"delta = {round(delta if delta is not None else p['delta'], 2)}", f"alpha_s = {p['alpha_s']}",
                  f'beta = "{beta}"', f'packet_beta = "{pbeta}"', ""]
        return "\n".join(lines)

    D = DEFAULT_DRAG
    txt = [f'# Built by avel build from the DEM {os.path.basename(dem)}. Drags are defaults from Lhende 2026, not calibrated:',
           "# run `avel fit` with observed arrivals, or set them from another event.", f'name = "{name}"', "",
           "[profile]", 'file = "profile_points.txt"', 'distance = "travel"', "first_point_map_km = 0.0", "",
           "[start]", "velocity = 0.0", "", "[defaults]", "gamma = 0.4074", "K = 1.0", "h_g = -0.005", "",
           f"# friction is multiplied by {junction_factor} at each tributary junction; the river starts at the first junction with a",
           "# tributary as large as the main stem and a joined catchment of 500 km2" + (" (here set by the user)" if junction_km is not None else ""),
           "# junctions found (map km, main-stem km2, tributary km2): " + ", ".join("%.1f %.0f %.0f" % (a / 1000, b, c) for a, b, c in juncs[:12]),
           zone("face", None, round(face_end, 4), "beta_upper", "packet_beta_upper"),
           *[zone(f"avalanche {k + 1}", round(a / 1000, 4), round(b / 1000, 4), "beta_upper", "packet_beta_upper", d)
             for k, (a, b, d) in enumerate(reach)],
           zone("river", round(river_m / 1000, 4), None, "beta_lower", "packet_beta_lower"),
           "[erosion]", "on = true", "flow_density = 2700.0",
           "bed = { density = 2000.0, alpha_s = 0.5, gamma = 0.5, delta = 10.0 }", 'exclude_zones = ["face"]', ""]
    for k, v in D.items():
        lo, hi = (1e-5, 0.05) if k.startswith("beta") else (1e-6, 0.05)
        txt += [f"[parameters.{k}]", f"start = {v}", f"min = {lo}", f"max = {hi}", ""]
    txt += ["[observations]", f"front_lead_m = {toe_m:.0f}", ""]
    for nm, km, ts in obs:
        txt += ["[[observations.arrival]]", f'name = "{nm}"', f"map_km = {km:.3f}", f"time_s = {ts:.0f}", ""]
    if rel is not None:
        txt += ["[release]", f"volume_m3 = {float(rel['band_volume'].sum()):.6g}", f"area_m2 = {rel['area']:.6g}",
                f"crown_m = {crown_m:.1f}", f"toe_m = {toe_m:.1f}", f"crown_elevation_m = {rel['crown_z']:.1f}",
                f"toe_elevation_m = {rel['toe_z']:.1f}", 'bands = "release_bands.csv"', "band_height_m = 50.0",
                "smoothing_m = 100.0", ""]
    txt += ["[width]", 'file = "flood_width.csv"', f'release_width_to_point = "P{i_face + 1}"', "smoothing_km = 3.0", "",
            "[map]", 'dem = "dem.tif"', 'path = "path_xy.csv"', "contour_m = 250", "",
            "[packets]", "n = 115", "dt_s = 0.25", "end_min = 140", "front_fraction = 0.05", "min_depth_m = 1.0",
            "min_kernel_m = 5.0", ""]
    path = os.path.join(out, "case.toml")
    open(path, "w", encoding="utf-8").write("\n".join(txt))
    return path
