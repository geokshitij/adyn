import numpy as np

from avel.build import friction_steps, junctions, simplify, simplify_line


def test_profile_simplify_keeps_breaks():
    s = np.linspace(0, 10000, 1001); z = np.where(s < 4000, 3000 - 0.3 * s, 1800 - 0.02 * (s - 4000))
    k = simplify(s, z, 5.0)
    assert 0 in k and 1000 in k and np.any(np.abs(s[k] - 4000) <= 10)


def test_line_simplify_drops_zigzag():
    x = np.arange(0, 600, 60.0); y = np.where(np.arange(len(x)) % 2, 30.0, 0.0)
    assert len(simplify_line(np.column_stack([x, y]), 45.0)) == 2


def test_junctions_merge_and_friction_never_rises():
    s = np.arange(0, 30000, 100.0); area = np.full(len(s), 50.0)
    area[s >= 6900] += 40; area[s >= 7000] += 40          # one confluence spread over two cells
    area[s >= 20000] += 900                              # the main river
    j = junctions(s, area, 10.0)
    assert len(j) == 2 and abs(j[0][2] - 80) < 1e-9
    zones, river = friction_steps(3000.0, j, 15.0, factor=0.8)
    d = [z[2] for z in zones]
    assert all(b <= a for a, b in zip(d, d[1:])) and river == 20000.0
