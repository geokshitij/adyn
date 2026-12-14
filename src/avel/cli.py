"""Command line: avel run | fit | figures | animate | build | gui"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys

from . import plots
from .case import Case
from . import outputs
from .packets import PacketModel, fit_packets


def _table(rows, cols):
    w = [max(len(c), *(len(str(r.get(c, ""))) for r in rows)) for c in cols]
    print("  ".join(c.ljust(n) for c, n in zip(cols, w)))
    for r in rows:
        print("  ".join(str(r.get(c, "")).ljust(n) for c, n in zip(cols, w)))


def _fmt(v, f="%.1f"):
    return "-" if v is None else f % v


def cmd_run(a):
    case = Case.from_file(a.case)
    mp = case.run_mass_point()
    rows = [dict(place=n, observed_s=_fmt(o, "%.0f"), model_s=_fmt(m, "%.0f"), error_pct=_fmt(100 * (m / o - 1), "%+.1f"))
            for n, _, o, m in mp.arrivals]
    print("Mass point"); _table(rows, ["place", "observed_s", "model_s", "error_pct"])
    model = res = None
    if not a.mass_point_only:
        model = PacketModel(case, n=a.packets, dt=a.dt)
        res = model.simulate(save_every_s=a.save_every)
        rows = [dict(place=r["place"], observed_s=_fmt(r["observed_s"], "%.0f"), front_s=_fmt(r["front_s"], "%.0f"),
                     error_pct=_fmt(r["error_pct"], "%+.1f"), passage_min=_fmt(r["passage_10_90_min"]),
                     reaching_pct=_fmt(100 * r["share_reaching"], "%.0f")) for r in res.rows]
        print("\nPackets (%d, step %.2f s)" % (model.n, model.dt))
        _table(rows, ["place", "observed_s", "front_s", "error_pct", "passage_min", "reaching_pct"])
        vol = res.volumes
        print("Volume [Mm3]: released %.2f, entrained %.2f, final %.2f"
              % tuple(vol[k] / 1e6 for k in ("released_m3", "entrained_m3", "final_m3")))
    if a.out:
        outputs.write_run(a.out, case, mp, model, res)
        print("\nwritten to", a.out)


def cmd_animate(a):
    from .animate import animate, animate_map
    case = Case.from_file(a.case)
    model = PacketModel(case, n=a.packets, dt=a.dt)
    res = model.simulate(save_every_s=a.every)
    view = a.view or ("map" if "map" in case.cfg else "profile")
    if view == "map":
        animate_map(model, res, a.out, fps=a.fps, to_km=a.to_km)
    else:
        animate(model, res, a.out, fps=a.fps)
    print("written", a.out)


def cmd_build(a):
    from .build import build_case
    point = tuple(map(float, a.point.split(","))) if a.point else None
    path = build_case(a.out, a.dem, outline=a.outline, point=point, volume=a.volume, dod=a.dod,
                      junction_km=a.junction_km, observations=a.observations, res=a.res, name=a.name,
                      min_tributary_km2=a.min_tributary, delta_reach=a.delta_reach, junction_factor=a.junction_factor)
    print("written", path)
    print("check the zones and the profile, then: avel run", path)


def cmd_fit(a):
    case = Case.from_file(a.case)
    if a.model == "mass-point":
        r = case.fit_mass_point()
        print({k: float(v) for k, v in r.params.items() if k.startswith("beta")})
    else:
        params, cost = fit_packets(case, workers=a.workers)
        print(params, "cost %.5f" % cost)
    print("put these values as 'start' in the case file to use them")


def cmd_figures(a):
    case = Case.from_file(a.case)
    os.makedirs(a.out, exist_ok=True)
    mp = case.run_mass_point()
    plots.mass_point_velocity(case, mp, os.path.join(a.out, "mass_point_velocity.png"))
    plots.velocity_in_time(case, mp, os.path.join(a.out, "velocity_in_time.png"),
                           case.run_mass_point(erosion=False) if case.erosion is not None else None)
    model = PacketModel(case, n=a.packets, dt=a.dt)
    plots.initial_depth(model.release, os.path.join(a.out, "initial_depth.png"))
    res = model.simulate(save_every_s=10.0)
    plots.deforming_mass_3d(model, res, os.path.join(a.out, "deforming_mass_3d.png"))
    plots.depth_model_figure(model, res, os.path.join(a.out, "depth_model.png"))
    plots.deforming_mass_lines(model, res, os.path.join(a.out, "deforming_mass_lines.png"))
    plots.overview(case, case.run_mass_point(), model, res, os.path.join(a.out, "overview.png"))
    plots.case_figure(case, case.run_mass_point(), model, res, os.path.join(a.out, "case_figure.png"))
    print("written figures to", a.out)


def cmd_range(a):
    from . import drag_range as R
    case = Case.from_file(a.case)
    lo, hi = (a.factor if a.factor else (None, None))
    fs = R.factors(case, lo, hi, a.n)
    print("drag factors:", ", ".join("%.3g" % f for f in fs))
    res = R.run_range(case, fs, packets=not a.mass_point_only, n=a.packets, dt=a.dt, workers=a.workers)
    cols = ["place", "observed_s", "mass_point_min_s", "mass_point_max_s"]
    if res.packets_s is not None:
        cols += ["packets_min_s", "packets_max_s"]
    _table([{k: (_fmt(v, "%.0f") if isinstance(v, float) else v) for k, v in r.items()} for r in res.rows()], cols)
    os.makedirs(a.out, exist_ok=True)
    R.write_csv(res, os.path.join(a.out, "arrival_range.csv"))
    plots.drag_range(case, res, os.path.join(a.out, "drag_range.png"))
    print("written arrival_range.csv and drag_range.png to", a.out)


def cmd_gui(a):
    app = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gui.py")
    cmd = [sys.executable, "-m", "streamlit", "run", app]
    if a.case:
        cmd += ["--", os.path.abspath(a.case)]
    try:
        subprocess.run(cmd, check=False)
    except KeyboardInterrupt:
        pass


def main(argv=None):
    p = argparse.ArgumentParser(prog="avel", description="Analytical velocity and depth of a landslide along its path.")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run the mass point and the packets, print arrival times")
    r.add_argument("case"); r.add_argument("--out"); r.add_argument("--packets", type=int); r.add_argument("--dt", type=float)
    r.add_argument("--mass-point-only", action="store_true")
    r.add_argument("--save-every", type=float, default=60.0, help="seconds between saved fields (default 60)")
    r.set_defaults(func=cmd_run)
    f = sub.add_parser("fit", help="fit the drag to the observed arrivals")
    f.add_argument("case"); f.add_argument("--model", choices=["mass-point", "packets"], default="packets")
    f.add_argument("--workers", type=int, default=1)
    f.set_defaults(func=cmd_fit)
    b = sub.add_parser("build", help="make a case folder from a DEM, a release, zones and observations")
    b.add_argument("out", help="case folder to write")
    b.add_argument("--dem", required=True, help="DEM GeoTIFF (any CRS; reprojected to UTM if geographic)")
    b.add_argument("--outline", help="release outline, GeoJSON polygon")
    b.add_argument("--point", help="release point x,y in the DEM CRS, if no outline")
    b.add_argument("--volume", type=float, help="release volume [m3]")
    b.add_argument("--dod", help="thickness lost in the release [m], GeoTIFF; sets the volume if --volume is not given")
    b.add_argument("--junction-km", type=float, help="map km where the river zone starts (default: by slope)")
    b.add_argument("--observations", help="CSV: name, time_s, and map_km or x, y")
    b.add_argument("--res", type=float, default=60.0, help="working DEM resolution [m]")
    b.add_argument("--name", default="event")
    b.add_argument("--min-tributary", type=float, default=10.0, help="smallest tributary [km2] that lowers the friction")
    b.add_argument("--delta-reach", type=float, default=15.0, help="friction angle below the face [deg]")
    b.add_argument("--junction-factor", type=float, default=0.8, help="friction multiplied by this at each tributary junction")
    b.set_defaults(func=cmd_build)
    an = sub.add_parser("animate", help="MP4 of the packet run (optional, slower)")
    an.add_argument("case"); an.add_argument("--out", default="flow.mp4"); an.add_argument("--view", choices=["map", "profile"])
    an.add_argument("--every", type=float, default=5.0, help="model seconds per frame"); an.add_argument("--fps", type=int, default=24)
    an.add_argument("--to-km", type=float, help="map view: show the path to this map km only, e.g. 21 for the border")
    an.add_argument("--packets", type=int); an.add_argument("--dt", type=float)
    an.set_defaults(func=cmd_animate)
    rg = sub.add_parser("range", help="arrival times and velocity for a range of drag")
    rg.add_argument("case"); rg.add_argument("--factor", type=float, nargs=2, metavar=("LOW", "HIGH"),
                                             help="low and high factor on every drag (default: [range] of the case, else 0.5 2)")
    rg.add_argument("--n", type=int, help="number of factors (default 5)")
    rg.add_argument("--out", default="results"); rg.add_argument("--workers", type=int, default=1)
    rg.add_argument("--mass-point-only", action="store_true")
    rg.add_argument("--packets", type=int); rg.add_argument("--dt", type=float)
    rg.set_defaults(func=cmd_range)
    g = sub.add_parser("figures", help="draw the figures")
    g.add_argument("case"); g.add_argument("--out", default="figures"); g.add_argument("--packets", type=int); g.add_argument("--dt", type=float)
    g.set_defaults(func=cmd_figures)
    gu = sub.add_parser("gui", help="open the graphical interface in the browser (pip install \"avel[gui]\")")
    gu.add_argument("case", nargs="?", help="case file to open first")
    gu.set_defaults(func=cmd_gui)
    a = p.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
