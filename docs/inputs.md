# Inputs

Every input of a run is in the case file (`case.toml`) and the files it names. A new case needs only four things from
the user; `avel build` makes the rest from them (see the end of this page).

## 1. Path (required)

| Input | Unit | How to get it | Lhende 2026 |
|---|---|---|---|
| Flow path line (x, y) | m | digitised, or traced downhill on the DEM from the release | `path_xy.csv`, 110 km |
| Long profile: points with distance along the path and elevation | km, m | from the DEM along the path, as straight sections | 17 points, P1 to P17 |

## 2. Material zones along the path (required)

| Input | Unit | How to get it | Lhende 2026 |
|---|---|---|---|
| Zone limits | map km or point | by process: face, avalanche reach, gorge, river | 5 zones |
| Basal friction angle δ | deg | set by material | 25, 15, 15, 1 |
| Solid volume fraction α_s | – | set | 0.60 above the border, 0.40 below |
| Fluid to solid density ratio γ | – | set | 1100/2700 |
| Earth pressure coefficient K, free-surface gradient h_g | – | set | 1, −0.005 |

## 3. Erosion (optional)

| Input | Unit | Lhende 2026 |
|---|---|---|
| On or off, zones without erosion | – | on, none on the face |
| Bed: grain density, solid fraction, γ, δ | kg/m³, –, –, deg | 2000, 0.5, 0.5, 10 |
| Flow grain density | kg/m³ | 2700 |

### Entrainment: volume growth of the packets (optional, off by default)

The erosion above changes the driving force only. Entrainment also adds volume: in a zone with `entrain_k`, packet i
takes up bed material at the rate dV_i/dt = k_E |u_i| V_i / max(h_i, h_min), the entrainment rate E = k_E |u| over the
bed area V_i / h_i that the packet covers. k_E is the bed lowering per metre of flow that passes over the bed: a bed
under L metres of passing flow is lowered by about k_E L. The material enters at rest, so the packet keeps its
momentum V_i u_i and slows down; it has the bulk density of the flow. The mass point does not entrain.

| Input | Where | Unit | Lhende 2026 (`case_entrain.toml` only) |
|---|---|---|---|
| `on` | `[entrainment]` | – | true (absent or false: off) |
| `bed_cell_m`: length of the bed cells that hold the erodible volume | `[entrainment]` | m | 100 (default) |
| `entrain_k`: entrainment coefficient k_E; a number or a free parameter | `[[zone]]` or `[defaults]` | – | 1e-4 below the border, none above |
| `entrain_max_depth_m`: maximum erodible depth (absent: no limit) | `[[zone]]` or `[defaults]` | m | 4 below the border |

The run reports the released, entrained and final volume (`avel run`, `results.json`, and global attributes of
`fields.nc`), and the volume that passes each place.

## 4. Drag (set or fitted)

| Input | Unit | Used by | Lhende 2026 |
|---|---|---|---|
| β per zone | 1/m | mass point | 2 fitted, 1 set |
| β per zone (packets) | 1/m | packets | 3 fitted |

In the case file the mass-point drag is the zone key `beta` and the packet drag is `packet_beta`, a number or the
name of a free parameter. `[packets] drag = "voellmy"` uses β = g / (ξ h) with the zone key `xi` instead.

## 5. Release (required for the packets)

| Input | Unit | How to get it | Lhende 2026 |
|---|---|---|---|
| Volume, scar area | m³, m² | DoD, scar outline | 115 Mm³, 0.819 km² |
| Crown and toe: position along the path, elevation | m | scar outline on the path | −457 / +684 m, 5190 / 4350 m |
| Volume lost per height band | m³ | DoD inside the scar | 17 bands of 50 m |
| Smoothing of the initial depth | m | set | 100 |
| Start velocity, front lead (mass point) | m/s, m | set | 0, 684 |

## 6. Flow width (required for the packets)

| Input | Unit | How to get it | Lhende 2026 |
|---|---|---|---|
| Width per map km | m | mapped flood extent, or the valley width from the DEM | `flood_width.csv` |
| Smoothing; release width down to a point | km; point | set | 3 km; P2 |

## 7. Observations (optional, for fitting and checks)

Front arrival times at places: map km (or a point) and time in seconds. Lhende 2026 has four.

## 8. Numerical settings (defaults)

115 packets, 0.25 s time step, 140 min, front = leading 5 % of the mass, minimum depth 1 m, minimum kernel width 5 m.

## 9. Map and video (optional)

DEM (GeoTIFF), path coordinates, contour interval (250 m).

## The four inputs of a new case

1. **DEM**: GeoTIFF in a projected coordinate system, metres.
2. **Release**: an outline (GeoJSON polygon) or a point, and a volume; or a DoD raster of the scar.
3. **Zones**: the material of each reach, from presets, with optional limits in km (default: by slope).
4. **Observations** (optional): arrival times at places, for fitting the drag.

`avel build` traces the path on the DEM, makes the long profile, the release bands and the valley width, writes the
zones with preset values, and sets default drags that are marked as not calibrated.
