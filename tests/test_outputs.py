import os

import numpy as np
from scipy.io import netcdf_file

from avel import Case, PacketModel, outputs

CASE = os.path.join(os.path.dirname(__file__), "..", "cases", "lhende_2026", "case.toml")


def test_outputs(tmp_path):
    case = Case.from_file(CASE)
    m = PacketModel(case, n=21, dt=0.5)
    res = m.simulate(save_every_s=5.0)
    x, t, h, u, q = outputs.fields(m, res)
    assert h.shape == (len(t), len(x)) and np.all(h >= 0)
    outputs.write_netcdf(tmp_path / "f.nc", x, t, h, u, q)
    with netcdf_file(tmp_path / "f.nc", "r", mmap=False) as f:
        assert f.variables["h"].shape == h.shape
    outputs.write_hydrographs(tmp_path / "hy.csv", case, x, t, h, u, q)
    outputs.write_along_path(tmp_path / "ap.csv", res, x, h, u, q)
    # front arrival along the path agrees with the packet arrivals at the observation places (5 s saving)
    tp = outputs.passage(res, np.array([p["x"] for p in case.places]))[0]
    assert np.allclose(tp, [r["front_s"] for r in res.rows], atol=6.0)
