"""Graphical interface of AVEL: `avel gui [CASE.toml]`, or `streamlit run gui.py -- CASE.toml`.

Edits the main inputs of a case, runs the mass point and the packets with the same functions as the command line, and
shows the arrival times, velocity and depth along the path, hydrographs, the figures and the map. Needs streamlit
(pip install "avel[gui]").
"""
from __future__ import annotations

import copy
import dataclasses
import hashlib
import io
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import streamlit as st
from matplotlib.figure import Figure

from avel import Case, PacketModel, fit_packets, outputs, plots

HERE = Path(__file__).resolve().parent
ARG = next((a for a in sys.argv[1:] if a.endswith(".toml")), None)     # case file given on the command line
SAVE_S = 10.0                                                        # seconds between saved packet positions
COLORS = ["#1b5e9e", "#c8102e", "#2e8b57", "#7b3fa0", "#d97706", "#0f766e", "#6b4226", "#be185d"]


# ---- runs, cached on the inputs ----
@st.cache_resource(max_entries=8, show_spinner=False)
def model_for(base, cfg_json):
    return PacketModel(Case(json.loads(cfg_json), base))


@st.cache_data(max_entries=8, show_spinner=False)
def run(base, cfg_json):
    """Mass point, packets (positions every SAVE_S s) and the fields h, u, q along the path."""
    model = model_for(base, cfg_json)
    res = model.simulate(save_every_s=SAVE_S)
    return model.case.run_mass_point(), res, outputs.fields(model, res)


def png(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110)
    return buf.getvalue()


def minutes(s):
    return "not reached" if not np.isfinite(s) else "%.1f min" % (s / 60)


# ---- figures, cached on the run and the view ----
@st.cache_data(max_entries=64, show_spinner=False)
def fig_along(job, minute):
    mp, res, (x, t, h, u, q) = run(*job)
    model = model_for(*job)
    i = int(np.argmin(np.abs(t - 60 * minute)))
    xk, below = x / 1e3, x > model.release.toe
    fig = Figure(figsize=(10, 6.4))
    a0, a1 = fig.subplots(2, 1, sharex=True)
    for a, f, color, lab in ((a0, u, "#b2182b", "Velocity u [m s$^{-1}$]"), (a1, h, "#123f7a", "Depth h [m]")):
        env = f.max(axis=0)
        a.fill_between(xk, 0, env, color="#d9e2ec", lw=0, label="largest so far in the run")
        a.plot(xk, f[i], color=color, lw=2.2, label="t = %.1f min" % (t[i] / 60))
        for p in model.case.places:
            a.axvline(p["x"] / 1e3, color="0.55", lw=0.8, ls=":")
        top = max(env[below].max() if below.any() else env.max(), f[i].max(), 1.0)
        a.set_ylim(0, 1.08 * top); a.set_ylabel(lab)
    a0.plot(mp.x / 1e3, mp.u, color="black", ls="--", lw=1.2, label="mass point (centre of mass)")
    for p in model.case.places:
        a0.text(p["x"] / 1e3, 1.01, p["name"], transform=a0.get_xaxis_transform(), ha="center", va="bottom", fontsize=11)
    a0.legend(frameon=False, loc="upper right", fontsize=11)
    a1.set_xlabel("Travel distance x [km]"); a1.set_xlim(xk[0], xk[-1])
    fig.tight_layout()
    return png(fig)


@st.cache_data(max_entries=8, show_spinner=False)
def fig_arrivals(job):
    mp, res, (x, t, h, u, q) = run(*job)
    model = model_for(*job); case = model.case
    xg = x[::5]
    front = outputs.passage(res, xg, fractions=(model.front_q / 100,))[0]
    fig = Figure(figsize=(10, 5))
    ax = fig.subplots()
    ax.plot(front / 60, xg / 1e3, color="#123f7a", lw=2.2, label="packets: front")
    ax.plot(mp.t / 60, (mp.x + case.front_lead) / 1e3, color="black", ls="--", lw=1.2, label="mass point: front")
    ax.plot([p["observed_s"] / 60 for p in case.places], [p["x"] / 1e3 for p in case.places], "o", ms=8,
            color=plots.OBS_COLOR, label="observed front")
    for p in case.places:
        ax.annotate(p["name"], (p["observed_s"] / 60, p["x"] / 1e3), xytext=(8, -4), textcoords="offset points", fontsize=11)
    ax.set_xlabel("Time after the release t [min]"); ax.set_ylabel("Travel distance x [km]")
    ax.set_xlim(0, t[-1] / 60); ax.set_ylim(0, x[-1] / 1e3); ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    return png(fig)


@st.cache_data(max_entries=8, show_spinner=False)
def fig_hydrographs(job):
    mp, res, (x, t, h, u, q) = run(*job)
    places = model_for(*job).case.places
    fig = Figure(figsize=(10, 7.5))
    axs = fig.subplots(3, 1, sharex=True)
    for k, p in enumerate(places):
        j = int(np.argmin(np.abs(x - p["x"])))
        for a, f in zip(axs, (h, u, q)):
            a.plot(t / 60, f[:, j], color=COLORS[k % len(COLORS)], lw=1.8, label=p["name"])
    for a, lab in zip(axs, ("Depth h [m]", "Velocity u [m s$^{-1}$]", "Discharge q [m$^3$ s$^{-1}$]")):
        a.set_ylabel(lab); a.set_ylim(bottom=0)
    axs[0].legend(frameon=False, loc="upper right", fontsize=11)
    axs[-1].set_xlabel("Time after the release t [min]"); axs[-1].set_xlim(0, t[-1] / 60)
    fig.tight_layout()
    return png(fig)


@st.cache_data(max_entries=8, show_spinner=False)
def fig_3d(job):
    mp, res, _ = run(*job)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "deforming_mass_3d.png")
        plots.deforming_mass_3d(model_for(*job), res, path)
        return Path(path).read_bytes()


@st.cache_data(max_entries=4, show_spinner=False)
def map_pngs(job, mins):
    from avel.animate import map_frames
    mp, res, _ = run(*job)
    with tempfile.TemporaryDirectory() as tmp:
        paths = map_frames(model_for(*job), res, mins, os.path.join(tmp, "map_%g.png"))
        return {m: Path(p).read_bytes() for m, p in zip(mins, paths)}


@st.cache_data(max_entries=8, show_spinner=False)
def result_files(job):
    mp, res, _ = run(*job)
    model = model_for(*job)
    with tempfile.TemporaryDirectory() as tmp:
        outputs.write_run(tmp, model.case, mp, model, res)
        return {f: Path(tmp, f).read_bytes() for f in ("results.json", "fields.nc", "hydrographs.csv", "along_path.csv")}


def make_video(job, view, every_s):
    from avel.animate import animate, animate_map
    mp, res, _ = run(*job)
    k = max(int(round(every_s / SAVE_S)), 1)
    sub = dataclasses.replace(res, t=res.t[::k], x=res.x[::k], u=res.u[::k], moving=res.moving[::k])
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "flow.mp4")
        (animate_map if view == "map" else animate)(model_for(*job), sub, path)
        return Path(path).read_bytes()


# ---- sidebar ----
def bundled_cases():
    found = {}
    for root in (Path.cwd() / "cases", HERE.parents[1] / "cases"):
        for f in sorted(root.glob("*/case.toml")):
            found.setdefault(f.parent.name, str(f.resolve()))
    return found


def choose_case():
    cases = bundled_cases()
    opts = (["Bundled case"] if cases else []) + ["Case file path", "Upload case files"]
    src = st.radio("Case", opts, index=opts.index("Case file path") if ARG else 0, key="source")
    if src == "Bundled case":
        return cases[st.selectbox("Bundled case", list(cases), key="bundled", label_visibility="collapsed")]
    if src == "Case file path":
        p = st.text_input("Path to case.toml", ARG or "", key="path").strip()
        if p and not os.path.isfile(p):
            st.warning("No such file.")
        return os.path.abspath(p) if p and os.path.isfile(p) else None
    files = st.file_uploader("case.toml and the files it names", accept_multiple_files=True, key="upload")
    if not files or "case.toml" not in [f.name for f in files]:
        st.caption("Select case.toml together with its profile, release and width files.")
        return None
    digest = hashlib.sha1(b"".join(f.name.encode() + f.getvalue() for f in files)).hexdigest()[:12]
    folder = Path(tempfile.gettempdir(), "avel_upload", digest)
    folder.mkdir(parents=True, exist_ok=True)
    for f in files:
        (folder / Path(f.name).name).write_bytes(f.getvalue())
    return str(folder / "case.toml")


def num(label, key, default, **kw):
    """A number input whose value lives in the session under in:<key> (so a fit can set it)."""
    key = "in:" + key
    if key not in st.session_state:
        st.session_state[key] = default
    return st.number_input(label, key=key, **kw)


def zone_inputs(cfg, k, step, fmt, lo=None, hi=None):
    """Inputs for the zone value k: one per free parameter (shared by its zones) or per zone with a number."""
    zones, params, done = cfg.get("zone", []), cfg.get("parameters", {}), set()
    for i, z in enumerate(zones):
        v = z.get(k, cfg.get("defaults", {}).get(k))
        if isinstance(v, str) and v not in done:
            done.add(v)
            users = ", ".join(zz.get("name", "?") for zz in zones if zz.get(k) == v)
            p = params[v]
            p["start"] = num("%s (%s)" % (v, users), "p:" + v, float(p["start"]), step=step, format=fmt,
                             min_value=float(p.get("min", lo)) if p.get("min", lo) is not None else None,
                             max_value=float(p.get("max", hi)) if p.get("max", hi) is not None else None)
        elif v is not None and not isinstance(v, str):
            z[k] = num(z.get("name", "zone %d" % (i + 1)), "z%d:%s" % (i, k), float(v), step=step, format=fmt,
                       min_value=lo, max_value=hi)


def edit_inputs(cfg):
    """The case configuration with the values of the sidebar inputs."""
    new = copy.deepcopy(cfg)
    if "release" in new:
        r = new["release"]
        r["volume_m3"] = 1e6 * num("Release volume [Mm³]", "volume", float(r["volume_m3"] / 1e6), min_value=0.01,
                                   step=1.0, format="%.2f")
    pk = new.setdefault("packets", {})
    pk["n"] = int(num("Number of packets", "n", int(pk.get("n", 81)), min_value=5, max_value=2000, step=10))
    pk["end_min"] = num("End time [min]", "end", float(pk.get("end_min", 140.0)), min_value=0.5, step=10.0, format="%.1f")
    st.session_state.setdefault("in:hg", True)
    if not st.checkbox("Free-surface gradient h_g of the case", key="in:hg", help="off: h_g = 0 in every zone"):
        new.setdefault("defaults", {})["h_g"] = 0.0
        for z in new.get("zone", []):
            if "h_g" in z:
                z["h_g"] = 0.0
    if any(z.get("packet_beta", new.get("defaults", {}).get("packet_beta")) is not None for z in new.get("zone", [])):
        with st.expander("Packet drag β [m⁻¹]", expanded=True):
            zone_inputs(new, "packet_beta", 1e-4, "%.2e", lo=1e-7)
    elif any(z.get("xi", new.get("defaults", {}).get("xi")) is not None for z in new.get("zone", [])):
        with st.expander("Drag ξ (Voellmy) [m s⁻²]", expanded=True):
            zone_inputs(new, "xi", 10.0, "%.1f", lo=1.0)
    with st.expander("Friction angle δ per zone [deg]"):
        zone_inputs(new, "delta", 0.5, "%.2f", lo=0.0, hi=60.0)
    return new


def sidebar():
    """Case and inputs; returns (path, original cfg, edited cfg)."""
    with st.sidebar:
        st.header("AVEL")
        path = choose_case()
        if path is None:
            return None, None, None
        if st.session_state.get("case_path") != path:              # a new case: inputs start from its values
            for k in [k for k in st.session_state if str(k).startswith("in:")]:
                del st.session_state[k]
            st.session_state.pop("fit_note", None)
            st.session_state["case_path"] = path
        st.session_state.update(st.session_state.pop("fitted_inputs", {}))
        try:
            case = Case.from_file(path)
        except Exception as e:                                        # show a broken case file, keep the app alive
            st.error("Cannot read the case: %s" % e)
            return None, None, None
        st.subheader("Inputs")
        new = edit_inputs(case.cfg)
        job = (case.base, json.dumps(new, sort_keys=True))
        if st.button("Run", type="primary", key="run"):
            st.session_state["job"] = job
        if st.session_state.get("job") not in (None, job):
            st.caption("Inputs changed: press Run to update the results.")
        prefix = "packet_beta" if any(k.startswith("packet_beta") for k in case.free) else "xi"
        xi_names = [k for k in case.free if k.startswith(prefix)]
        if st.button("Fit the packet drag to the observations", key="fit", disabled=not (xi_names and case.places)):
            workers = min(8, os.cpu_count() or 1)
            with st.spinner("Fitting %s with %d workers on coarse runs (41 packets, 0.5 s step): several minutes."
                            % (", ".join(xi_names), workers)):
                params, cost = fit_packets(Case(new, case.base), names=xi_names, workers=workers)
            st.session_state["fitted_inputs"] = {"in:p:" + k: v for k, v in params.items()}
            st.session_state["fit_note"] = "Fitted: " + ", ".join("%s = %.4g" % kv for kv in params.items()) + \
                                           " (cost %.4f). Press Run to see the result." % cost
            st.rerun()
        if "fit_note" in st.session_state:
            st.success(st.session_state["fit_note"])
        return path, case.cfg, new


# ---- main area ----
def key_numbers(job):
    mp, res, (x, t, h, u, q) = run(*job)
    model = model_for(*job)
    below = x > model.release.toe
    cols = st.columns(len(res.rows) + 2)
    for c, r in zip(cols, res.rows):
        ok = np.isfinite(r["front_s"])
        c.metric(r["place"], minutes(r["front_s"]),
                 ("%+.1f %% vs %s observed" % (r["error_pct"], minutes(r["observed_s"]))) if ok else None,
                 delta_color="off", help="front arrival of the packets (leading %g %% of the mass)" % model.front_q)
    for c, f, name, unit in ((cols[-2], u, "Peak speed", "m/s"), (cols[-1], h, "Peak depth", "m")):
        fb = f[:, below] if below.any() else f
        j = np.unravel_index(int(np.argmax(fb)), fb.shape)[1]
        c.metric(name, "%.1f %s" % (fb.max(), unit), "at x = %.1f km" % (x[below][j] / 1e3 if below.any() else x[j] / 1e3),
                 delta_color="off", help="largest value on the path below the release")


def arrival_table(job):
    mp, res, _ = run(*job)
    mpt = {n: m for n, _, _, m in mp.arrivals}
    return [{"Place": r["place"], "Observed [min]": round(r["observed_s"] / 60, 1),
             "Packets front [min]": round(r["front_s"] / 60, 1), "Packets error [%]": round(r["error_pct"], 1),
             "Mass point [min]": round(mpt[r["place"]] / 60, 1),
             "Mass point error [%]": round(100 * (mpt[r["place"]] / r["observed_s"] - 1), 1),
             "Passage 10-90 % [min]": None if r["passage_10_90_min"] is None else round(r["passage_10_90_min"], 1),
             "Mass reaching [%]": round(100 * r["share_reaching"])} for r in res.rows]


def download(label, data, name, mime="image/png"):
    st.download_button(label, data, file_name=name, mime=mime, key="dl:" + name)


def results(job):
    mp, res, (x, t, h, u, q) = run(*job)
    model = model_for(*job); case = model.case
    key_numbers(job)
    has_map = "map" in case.cfg
    names = ["Velocity & depth", "Arrival times", "Hydrographs", "3-D figure"] + (["Map"] if has_map else [])
    tabs = st.tabs(names)
    with tabs[0]:
        end = float(t[-1] / 60)
        m = st.slider("Time after the release [min]", 0.0, end, min(5.0, end), step=0.5, key="minute")
        img = fig_along(job, m)
        st.image(img); download("Figure (PNG)", img, "velocity_depth_%gmin.png" % m)
    with tabs[1]:
        if case.places:
            st.dataframe(arrival_table(job), hide_index=True)
        img = fig_arrivals(job)
        st.image(img); download("Figure (PNG)", img, "arrival_times.png")
    with tabs[2]:
        if case.places:
            img = fig_hydrographs(job)
            st.image(img); download("Figure (PNG)", img, "hydrographs.png")
        else:
            st.info("The case has no observation places.")
    with tabs[3]:
        st.caption("Velocity (A) and depth (B) across the moving mass at equal times.")
        try:
            with st.spinner("Drawing the 3-D figure"):
                img = fig_3d(job)
            st.image(img); download("Figure (PNG)", img, "deforming_mass_3d.png")
        except ValueError:
            st.info("The run is too short for the 3-D figure.")
    if has_map:
        with tabs[4]:
            map_tab(job, t)
    st.subheader("Downloads")
    files = result_files(job)
    cols = st.columns(len(files))
    for c, (name, data) in zip(cols, files.items()):
        with c:
            download(name, data, name, "application/octet-stream")
    video_box(job, has_map)


def map_tab(job, t):
    try:
        import rasterio  # noqa: F401
    except ImportError:
        st.info('The map needs rasterio: pip install "avel[map]".')
        return
    mins = tuple(m for m in (1, 2, 5, 10, 15, 20, 30, 45, 60, 90, 120) if m <= t[-1] / 60) or (float(t[-1] / 60),)
    if st.session_state.get("map_job") != job:
        if not st.button("Draw the map", key="draw_map"):
            st.caption("The flow on the DEM at %s min (takes a few seconds)." % ", ".join("%g" % m for m in mins))
            return
        st.session_state["map_job"] = job
    with st.spinner("Drawing the map frames"):
        frames = map_pngs(job, mins)
    m = st.select_slider("Time after the release [min]", options=list(mins), value=mins[min(2, len(mins) - 1)], key="map_min")
    st.image(frames[m]); download("Map (PNG)", frames[m], "map_%gmin.png" % m)


def video_box(job, has_map):
    with st.expander("Video (MP4, slower)"):
        views = (["map"] if has_map else []) + ["profile"]
        c0, c1 = st.columns(2)
        view = c0.radio("View", views, horizontal=True, key="video_view")
        every = c1.select_slider("Flow seconds per frame", [10, 20, 30, 60], value=20, key="video_every")
        if st.button("Make video", key="make_video"):
            try:
                with st.spinner("Rendering the video"):
                    st.session_state["video_out"] = (job, view, every, make_video(job, view, float(every)))
            except (RuntimeError, ImportError) as e:
                st.error(str(e))
        v = st.session_state.get("video_out")
        if v and v[0] == job:
            st.video(v[3]); download("Video (MP4)", v[3], "flow_%s.mp4" % v[1], "video/mp4")


def main():
    st.set_page_config(page_title="AVEL", layout="wide")
    path, cfg, new = sidebar()
    if path is None:
        st.title("AVEL")
        st.info("Choose a case in the sidebar.")
        return
    st.title(cfg.get("name", "case"))
    st.caption("Velocity, depth and arrival times of the landslide along its path: mass point and packets.")
    job = st.session_state.get("job")
    if job is None or job[0] != os.path.dirname(os.path.abspath(path)):
        st.info("Set the inputs in the sidebar and press Run. The full Lhende run takes about a minute; fewer packets "
                "or a shorter end time run faster.")
        return
    with st.spinner("Running the mass point and %d packets" % json.loads(job[1])["packets"]["n"]):
        run(*job)
    results(job)


main()
