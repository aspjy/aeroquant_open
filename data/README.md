# AeroQuant demo data

Each file contains 500 aircraft-state snapshots with regional demand labels for AP and AC. Each snapshot contains at most one state per aircraft at the query time. Incomplete aircraft records are excluded. Only the location, kinematic, and control-intent features are standardized using the training partition.

## Demand labels

For each region, interval demand counts distinct aircraft present during `(t, t + H]`. Instantaneous demand counts aircraft present at the forecast valid time `t + H`. Region membership follows the operational region labels. For each horizon, both tasks use the same queries on the one-minute grid.

## Files

| Task | Demo file |
| --- | --- |
| `Int15` | [`aeroquant_demo_500.pkl`](aeroquant_demo_500.pkl) |
| `Int30` | [`aeroquant_demo_int30_500.pkl`](aeroquant_demo_int30_500.pkl) |
| `Int60` | [`aeroquant_demo_int60_500.pkl`](aeroquant_demo_int60_500.pkl) |
| `Int90` | [`aeroquant_demo_int90_500.pkl`](aeroquant_demo_int90_500.pkl) |
| `Ins15` | [`aeroquant_demo_ins15_500.pkl`](aeroquant_demo_ins15_500.pkl) |
| `Ins30` | [`aeroquant_demo_ins30_500.pkl`](aeroquant_demo_ins30_500.pkl) |
| `Ins60` | [`aeroquant_demo_ins60_500.pkl`](aeroquant_demo_ins60_500.pkl) |
| `Ins90` | [`aeroquant_demo_ins90_500.pkl`](aeroquant_demo_ins90_500.pkl) |

## Pickle format

| Field | Description |
| --- | --- |
| `X` | 500 `float32` arrays, one `[aircraft, 18]` matrix per snapshot |
| `y` | `[500, 2]` array of regional demand counts in `[AP, AC]` order |
| `timestamps` | 500 chronologically ordered query timestamps |
| `feature_names` | The 18 column names in the order listed below |
| `split` | Per-query split name with counts of 400 train, 50 validation, and 50 test |
| `metadata` | Task name, target type, horizon in minutes, target order, feature dimension, and sample counts |

## Feature order

```text
latitude, longitude, height, speed, climbOrDescendSpeed, direction,
dialSpeed, dialHeight, dist2area_AP, dist2area_AR,
hour_sin, hour_cos, minute_sin, minute_cos,
is_in_AP, is_in_AR, approach_factor_AP, approach_factor_AR
```

| Group | Columns in encoder order |
| --- | --- |
| Location | `latitude`, `longitude`, `height` |
| Kinematics | `speed`, `climbOrDescendSpeed`, `direction` |
| Control intent | `dialSpeed`, `dialHeight` |
| Boundary interaction | `dist2area_AP`, `dist2area_AR`, `is_in_AP`, `is_in_AR`, `approach_factor_AP`, `approach_factor_AR` |
| Temporal context | `hour_sin`, `hour_cos`, `minute_sin`, `minute_cos` |

The `_AR` feature suffix denotes the Airspace Control Region (AC). Boundary distances are the shortest Euclidean distances to the regional boundaries in a local metric projection, reported in kilometers. The approach factor measures the alignment of aircraft velocity with the direction from the aircraft to the projected region centroid. Hour and minute encodings use the query time and are shared by all aircraft in the snapshot.

Load pickle files only from sources you trust.

## Custom datasets

The exporter accepts an NPZ file with `X_flat`, `offsets`, `y`, `timestamps`, `feature_names`, and `split`. For snapshot `i`, its aircraft matrix is `X_flat[offsets[i]:offsets[i+1]]`. Use ISO 8601 timestamps and store `timestamps`, `feature_names`, and `split` as string arrays. Use the feature and target order documented above.

```bash
python tools/export_processed_data.py --input snapshots.npz --output custom_ins90.pkl --task Ins90
```

Set `data_files.Ins90` in `optDir/opt.json` to `custom_ins90.pkl` to train with that file.
