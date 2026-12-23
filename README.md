# S-Adyn: The Sonic Avalanche Dynamics

[![views this week](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/geokshitij/adyn/traffic/views_week.json)](https://github.com/geokshitij/adyn/blob/traffic/TRAFFIC.md) [![views this month](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/geokshitij/adyn/traffic/views_month.json)](https://github.com/geokshitij/adyn/blob/traffic/TRAFFIC.md) [![views](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/geokshitij/adyn/traffic/views_total.json)](https://github.com/geokshitij/adyn/blob/traffic/TRAFFIC.md) [![clones](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/geokshitij/adyn/traffic/clones_total.json)](https://github.com/geokshitij/adyn/blob/traffic/TRAFFIC.md)

Velocity, depth and arrival times of a rock-ice avalanche or debris flow along its path, 100s of km in seconds.

Code for *Rapid dynamics of the 2026 Lhende rock-ice avalanche flood, Langtang, Nepal* (Dahal, Dangol, Khatiwada and
Pudasaini, 2026), EarthArXiv preprint, [doi:10.31223/X5RR8V](https://doi.org/10.31223/X5RR8V).

S-Adyn follows the flow down a long profile with the exact solutions of the landslide velocity equation of Pudasaini
(2026), du/dt = α − βu², and cuts the release into packets of equal volume that each move by the same equation. The
packets give the flow depth along the path, the length of the moving mass and the time it takes to pass each place.

![The deforming mass of the 2026 Lhende rock-ice avalanche flood, Nepal, from the release to about 400 min](docs/media/lhende_2026.gif)

*The 2026 Lhende rock-ice avalanche flood, Nepal, from the release to about 400 min, with two viscous drags (above and below the border) and the bed drag (Manning n = 0.04): the flow on the bed profile, flow depth, packet velocity and kinetic energy per metre of path ([MP4](docs/media/lhende_2026.mp4)).*

![The deforming mass of the 2021 Chamoli rock-ice avalanche, India, from the release to about 2 h](docs/media/chamoli_2021.gif)

*The 2021 Chamoli rock-ice avalanche, India, from the release to about 2 h, with the viscous drags set from its four observed arrivals and the same bed drag ([MP4](docs/media/chamoli_2021.mp4)).*

[Open the example in Google Colab](https://colab.research.google.com/github/geokshitij/adyn/blob/main/examples/avel_colab.ipynb)

## Install

```
git clone https://github.com/geokshitij/adyn.git
cd adyn
pip install .
```

The command and the Python package are named `avel`.

Optional extras: `".[gui]"` (browser interface), `".[video]"` and `".[map]"` (MP4 animations), `".[build]"` (cases
from a DEM), `".[test]"`.

## Run

```
avel run cases/lhende_2026/case.toml --out results     # arrival times and output files
avel figures cases/lhende_2026/case.toml                 # figures in ./figures
avel fit cases/lhende_2026/case.toml --workers 8         # fit the drag to the observed arrivals
avel animate cases/lhende_2026/case.toml --out flow.mp4  # map video (optional)
avel range cases/lhende_2026/case.toml --workers 5     # arrival times for a range of drag
avel gui cases/lhende_2026/case.toml                     # browser interface
```

`--out` writes `results.json` (arrival times and errors), `fields.nc` (depth, velocity and discharge along the path
in time), `hydrographs.csv` (at each observation place) and `along_path.csv` (peaks, arrival and passage time per km).

From Python:

```python
import avel
case = avel.Case.from_file("cases/lhende_2026/case.toml")
mp = case.run_mass_point()
res = avel.PacketModel(case).simulate(save_every_s=10)
```

## Cases

| Case | Event | Arrivals |
|---|---|---|
| `cases/lhende_2026` | 2026 Lhende rock-ice avalanche and flood, Nepal, 102 km | within 7 % at four places |
| `cases/chamoli_2021` | 2021 Chamoli rock-ice avalanche, India, 35 km | within 2 % at four places |

`cases/lhende_2026/case_bed_drag.toml` is the packet model of the Lhende paper, with the Manning bed drag. It solves each packet with Pudasaini's velocity in time (`integrator = "analytical"` in `[packets]`: the exact tanh, coth or tan solution over each time step); the default `integrator = "rk4"` gives the same front times within 0.2 %.

The drag β of the packets is constant in each zone (`packet_beta`) and fitted to the observed arrivals of each
event. A new case needs a DEM, the release (outline and volume, or a DEM of difference) and, for fitting, observed
arrival times:

```
avel build cases/my_event --dem dem.tif --outline scar.geojson --volume 25e6 --observations arrivals.csv
```

Every input of a case is in its `case.toml`; see `docs/inputs.md`.

## Drag range

A new event has no observed arrivals to fit the drag. `avel range` multiplies every drag of the case by factors from
low to high and gives the earliest and latest arrival at each place, in `arrival_range.csv` and `drag_range.png`. The
range is set in the case file (`[range] factor = [low, high]`) or with `--factor LOW HIGH`. The two cases span the
drag of both events: Chamoli needed 2.7 to 4.4 times the Lhende drag.

| Lhende 2026, drag ×1 to ×4.4 | Observed [min] | Packet front [min] |
|---|---|---|
| Border (RG) | 7 | 7 to 17 |
| Syabrubesi | 18 | 17 to 39 |
| Betrawati | 49 | 52 to 113 |
| Galchhi | 116 | 111 to 237 |

![Velocity and arrival times of the Lhende case for drag times 1 to 4.4](docs/media/drag_range_lhende_2026.png)

## Tests

```
pip install ".[test]"
pytest
```

## References

- S. P. Pudasaini (2026). The complete landslide velocity. Eur. Phys. J. Plus 141, 801.
  https://doi.org/10.1140/epjp/s13360-026-07969-y
- S. P. Pudasaini and M. Krautblatter (2021). The mechanics of landslide mobility with erosion. Nat. Commun. 12, 6793.
  https://doi.org/10.1038/s41467-021-26959-5

## How to cite

Please cite the paper: Dahal, K., Dangol, B. R., Khatiwada, S., & Pudasaini, S. P. (2026). Rapid dynamics of the 2026 Lhende
rock-ice avalanche flood, Langtang, Nepal. EarthArXiv (preprint). https://doi.org/10.31223/X5RR8V

and the code:
Dahal, K., & Pudasaini, S. P. (2026). S-Adyn (Sonic Avalanche Dynamics): analytical velocity and depth of rock-ice avalanches and debris flows
along their path (Version 0.1.0) [Computer software]. https://github.com/geokshitij/adyn

Please also cite the velocity model: Pudasaini, S. P. (2026). The complete landslide velocity. The European Physical
Journal Plus, 141, 801. https://doi.org/10.1140/epjp/s13360-026-07969-y

## Developers and contributors

Kshitij Dahal and Shiva P. Pudasaini.

## Visitors

<!-- traffic:start -->
| | 👀 Views | 👤 Unique visitors |
|:--|--:|--:|
| 📅 Last 7 days | **126** | 47 |
| 🗓️ Last 30 days | **233** | 57 |
| 📈 Since 2026-12-03 | **233** | 57 |
| 📥 Clones since 2026-12-03 | **536** | 232 |

🌐 **Where visitors came from** (last 14 days): ![GitHub](https://img.shields.io/badge/GitHub-26-555?logo=github&logoColor=white) ![Facebook](https://img.shields.io/badge/Facebook-11-555?logo=facebook&logoColor=white) ![Google](https://img.shields.io/badge/Google-2-555?logo=google&logoColor=white) ![Facebook](https://img.shields.io/badge/Facebook-1-555?logo=facebook&logoColor=white) ![Web](https://img.shields.io/badge/Web-1-555?logo=web&logoColor=white)

<sub>Updated 2026-12-23 from GitHub's traffic counts. GitHub reports the referring site, not the country. Daily history: [TRAFFIC.md](https://github.com/geokshitij/adyn/blob/traffic/TRAFFIC.md).</sub>
<!-- traffic:end -->

## License

GPL-3.0-or-later. See `LICENSE`. Citation metadata is in `CITATION.cff`.
