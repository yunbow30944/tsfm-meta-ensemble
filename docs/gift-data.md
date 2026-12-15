# Prepare the five GIFT-Eval tasks

Run these commands from the release directory with Python 3.11, 3.12, or 3.13. The preparation tool verifies the byte size and SHA-256 of every Arrow shard before materializing any partition. The two public Salesforce dataset revisions and exact file lists are in `configs/gift/files.lock.json`. The ordered window coordinates, exclusions, and expected coverage are in `configs/gift/panel.json`.

## Download from Hugging Face

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install numpy==2.2.6 pyarrow==21.0.0 huggingface_hub==0.34.4

python tools/prepare_gift.py --role task   --download --output DATA
python tools/prepare_gift.py --role mixed  --download --output DATA
python tools/prepare_gift.py --role source --download --output DATA
```

After fitting, export the pre-origin test histories for issuing forecasts.

```sh
python tools/prepare_gift.py --role test --download --output DATA
```

After saving the forecasts, run the separate scoring export. Give the scorer access to the resulting `DATA/score/` directory.

```sh
python tools/prepare_gift.py --score-only --download --output DATA
```

The download option fetches the locked Arrow files for the requested role and reuses the Hugging Face cache. Each command publishes its complete role directory together and refuses to overwrite an existing one.

## Use a local snapshot

Set `GIFT` and `PRETRAIN` to the local directories containing the repository-relative Arrow files. This example assumes the pinned snapshots are under `snapshots/` in the current directory. The same file checks apply, and the snapshot option runs offline with NumPy and PyArrow.

```sh
GIFT=snapshots/30841734ac5cfddbd0c3bad6d09d2b6b32becbb0
PRETRAIN=snapshots/6830b624de7ed2b3d3e5b85bb6959d81dcc5d874

python tools/prepare_gift.py --role task   --snapshot "$GIFT" --output DATA
python tools/prepare_gift.py --role mixed  --snapshot "$GIFT" --output DATA
python tools/prepare_gift.py --role source --snapshot "$PRETRAIN" --output DATA

# After fitting
python tools/prepare_gift.py --role test --snapshot "$GIFT" --output DATA

# After saving forecasts
python tools/prepare_gift.py --score-only --snapshot "$GIFT" --output DATA
```

The raw shards carry complete series, including official test values. The preparation process verifies the full shard bytes and can map whole Arrow batches. Give fitting and forecasting processes access only to their exported files. Each test row ends just before its own forecast origin, so a later rolling window can include observations released after an earlier origin.

## Output arrays

Load the archives with `numpy.load(path, allow_pickle=False)`. All files in a partition use the same ordered Unicode window IDs. `N` is the row count, `H` is the number of predictions per row, and `T` is the total number of history points in the partition.

| File under `DATA/` | Arrays |
|---|---|
| `{task,mixed,source,test}/KEY/history.npz` | `ids` `(N,)`, `offsets` `(N+1,)` int64, `raw` and `context` `(T,)` float32, `adjacent` `(T,)` bool |
| `{task,mixed,source}/KEY/truth.npz` | `ids` `(N,)`, `y` `(N,H)` float32, `mask` `(N,H)` bool |
| `score/KEY/targets.npz` | `ids` `(N,)`, `y` `(N,H)` float32, `mask` `(N,H)` bool, `seasonal_scale` `(N,)` float64 |

For row `i`, slice the history arrays from `offsets[i]` to `offsets[i+1]`. Each row contains up to 512 points. In `raw`, missing observations are `NaN`. In `context`, a missing point takes the preceding observed value within that window, with zeros before its first observation. `adjacent` is true throughout each row because the sampling grid retains slots for missing observations. Histories for identical IDs are identical across the task and mixed roles. A truth mask is true at finite observations.

The scoring scale is the mean absolute difference between two finite observations one seasonal lag apart, using the complete series prefix before the row’s forecast origin. The lags in the table are in sampling steps. Zero scales are preserved, including the 36 in COVID Deaths. The scoring files use the exact same row IDs and order as the test histories.

## Frozen coverage

`task` uses rolling windows inside the official training portion of each task. `mixed` uses the common training cutoffs across same-source tasks, which move the Loop Seattle and Solar windows earlier. Both roles omit the same four Electricity training windows for `MT_178`. All Electricity test windows are retained.

| Task key | Horizon | Seasonal lag | Task rows | Mixed rows | Test and score rows |
|---|---:|---:|---:|---:|---:|
| `covid_deaths_D_short` | 30 | 1 | 1,064 | 1,064 | 266 |
| `electricity_H_medium` | 480 | 24 | 1,476 | 1,476 | 2,960 |
| `loop_seattle_5T_medium` | 480 | 288 | 1,292 | 1,292 | 6,460 |
| `m4_hourly_H_short` | 48 | 24 | 1,656 | 1,656 | 414 |
| `solar_10T_medium` | 480 | 144 | 548 | 548 | 1,507 |

`source` contains independent GiftEvalPretrain fitting windows grouped by sampling frequency and horizon. Its Bitcoin partition omits the four original `hashrate` windows. The separate source development data is outside these fitting partitions.

| Source key | Data | Source rows |
|---|---|---:|
| `D_30` | Bitcoin | 68 |
| `H_48` | BuildingsBench Panther | 128 |
| `H_480` | BuildingsBench Panther | 128 |
| `5T_480` | PeMS03 | 128 |
| `10T_480` | KDD Cup 2022 wind turbines | 128 |
