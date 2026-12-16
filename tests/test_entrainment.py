"""Volume growth of the packets by entrainment of the bed."""
import copy
import os

import numpy as np
import pytest

from avel import Case, PacketModel

try:
    import tomllib as _toml
except ModuleNotFoundError:
    import tomli as _toml

DIR = os.path.join(os.path.dirname(__file__), "..", "cases", "lhende_2026")
CASE = os.path.join(DIR, "case_entrain.toml")   # with its entrainment taken out: the Lhende case with the Voellmy drag

# Front times [s] of the Lhende case with packets of fixed volume, before volume growth was added to the code
# (21 packets, step 0.5 s; and the default 115 packets, step 0.25 s).
FIXED_VOLUME_COARSE = [440.0422591221878, 1102.9199682958135, 3118.054183066248, 7274.331039728014]
FIXED_VOLUME_FULL = [429.66963756553156, 1078.495952505349, 2927.8366834302383, 6564.839281017799]


def reference_cfg():
    """The Lhende case with the Voellmy packet drag and no entrainment, the case these reference numbers were made with."""
    with open(CASE, "rb") as f:
        c = _toml.load(f)
    c.pop("entrainment", None)
    for z in c["zone"]:
        z.pop("entrain_k", None); z.pop("entrain_max_depth_m", None)
    return c


@pytest.fixture(scope="module")
def cfg():
    return reference_cfg()


def make(cfg, entrain_k=None, max_depth=None, end_min=None):
    """The Lhende case with entrainment in the zones below the border."""
    c = copy.deepcopy(cfg)
    if entrain_k is not None:
        c["entrainment"] = {"on": True, "bed_cell_m": 100.0}
        for z in c["zone"]:
            if z["name"].startswith("river"):
                z["entrain_k"] = entrain_k
                if max_depth is not None:
                    z["entrain_max_depth_m"] = max_depth
    if end_min is not None:
        c["packets"]["end_min"] = end_min
    return Case(c, DIR)


def test_volume_is_kept_with_entrainment_off(cfg):
    m = PacketModel(make(cfg), n=21, dt=0.5)
    assert m.k_E is None
    res = m.simulate(save_every_s=60.0)
    v = res.volumes
    assert res.vol is None and v["entrained_m3"] == 0.0
    assert v["final_m3"] == v["released_m3"] == m.vp * m.n
    assert res.rows[-1]["volume_passing_m3"] == pytest.approx(res.rows[-1]["share_reaching"] * m.n * m.vp, rel=1e-12)


def test_lhende_unchanged_with_entrainment_off():
    """Equal to the fixed-volume code (to rounding: numpy versions differ in the last digit)."""
    res = PacketModel(make(reference_cfg()), n=21, dt=0.5).simulate()
    assert [r["front_s"] for r in res.rows] == pytest.approx(FIXED_VOLUME_COARSE, rel=1e-12)


@pytest.mark.slow
def test_lhende_unchanged_with_entrainment_off_full():
    res = PacketModel(make(reference_cfg())).simulate()
    assert [r["front_s"] for r in res.rows] == pytest.approx(FIXED_VOLUME_FULL, rel=1e-12)


def test_entrainment_at_zero_rate_is_bit_identical(cfg):
    """The entrainment code path with k_E = 0 gives the fixed-volume result bit for bit."""
    off = PacketModel(make(cfg), n=21, dt=0.5).simulate(save_every_s=30.0)
    m = PacketModel(make(cfg, entrain_k=0.0), n=21, dt=0.5)
    assert m.k_E is not None
    on = m.simulate(save_every_s=30.0)
    for a in ("arrivals", "x", "u", "moving"):
        assert np.array_equal(getattr(off, a), getattr(on, a), equal_nan=True)
    assert np.all(on.vol == m.vp) and on.volumes["entrained_m3"] == 0.0


def test_mass_bookkeeping(cfg):
    m = PacketModel(make(cfg, entrain_k=1e-4, max_depth=2.0), n=21, dt=0.5)
    res = m.simulate(save_every_s=30.0)
    v = res.volumes
    assert v["entrained_m3"] > 0
    assert v["released_m3"] + v["entrained_m3"] == pytest.approx(v["final_m3"], rel=1e-12)
    assert res.vol[-1].sum() == pytest.approx(v["final_m3"], rel=1e-12)
    assert v["entrained_m3"] <= m.bed_volume.sum() * (1 + 1e-12)        # no more than the erodible bed


def test_bed_depth_limits_entrainment(cfg):
    m = PacketModel(make(cfg, entrain_k=1e-3, max_depth=0.5, end_min=60), n=21, dt=0.5)
    res = m.simulate()
    assert res.volumes["entrained_m3"] <= m.bed_volume.sum() * (1 + 1e-12)
    unlimited = PacketModel(make(cfg, entrain_k=1e-3, end_min=60), n=21, dt=0.5).simulate()
    assert unlimited.volumes["entrained_m3"] > res.volumes["entrained_m3"]


def test_entraining_packets_slow_down(cfg):
    """Material taken up at rest slows the packets. With the surface push off and the section drag, the momentum
    taken up is the only difference between the two runs: every packet is slower at each place below the start of
    entrainment, so it arrives later, and the packets are untouched above it."""
    kw = dict(n=11, dt=0.5, drag="section", push=False)
    off = PacketModel(make(cfg, end_min=40), **kw).simulate(save_every_s=10.0)
    m = PacketModel(make(cfg, entrain_k=1e-3, end_min=40), **kw)
    on = m.simulate(save_every_s=10.0)
    x_e = m.edges[np.argmax(m.k_E > 0)]                 # start of the entrainment zones
    up = on.x < x_e
    assert up.any() and np.array_equal(on.u[up], off.u[up]) and np.array_equal(on.x[up], off.x[up])
    j = [p["name"] for p in m.case.places].index("Syabrubesi")
    a_on, a_off = on.arrivals[:, j], off.arrivals[:, j]
    ok = np.isfinite(a_off)
    assert ok.sum() >= 5 and np.all(a_on[ok] > a_off[ok])
    assert on.volumes["entrained_m3"] > 0


def test_taken_up_at_rest_keeps_the_momentum(cfg):
    m = PacketModel(make(cfg, entrain_k=1e-4), n=11)
    u, v, dv = np.array([30.0, 10.0, 0.0]), np.array([1e6, 2e6, 1e6]), np.array([5e4, 0.0, 1e5])
    un, vn = m.take_up(u, v, dv)
    assert np.allclose(un * vn, u * v, rtol=1e-15) and np.array_equal(vn, v + dv)
    assert un[0] < u[0] and un[1] == u[1] and un[2] == 0.0


def test_volumes_in_netcdf(cfg, tmp_path):
    from scipy.io import netcdf_file
    from avel import outputs
    m = PacketModel(make(cfg, entrain_k=1e-4, end_min=20), n=11, dt=0.5)
    res = m.simulate(save_every_s=30.0)
    x, t, h, u, q = outputs.fields(m, res)
    outputs.write_netcdf(tmp_path / "f.nc", x, t, h, u, q, volumes=res.volumes)
    with netcdf_file(tmp_path / "f.nc", "r", mmap=False) as f:
        for k, val in res.volumes.items():
            assert getattr(f, "volume_" + k) == val
