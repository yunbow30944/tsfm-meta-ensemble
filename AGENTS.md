# Agent guide

## Start here

- [README.md](README.md) explains the original pool, refreshed pool and demo.
- [docs/method-zh.pdf](docs/method-zh.pdf) is the external method document. Its experiment table is the **original** pool.
- [configs/gift-k10.json](configs/gift-k10.json) pins task keys, fit roles, horizons, quantiles and seasons. The two `configs/models-*.json` files pin the ordered checkpoint inventories.
- [docs/reproduce.md](docs/reproduce.md) documents the full run and array contracts. [docs/models.md](docs/models.md) lists the separate model environments.

## Execution map

| Operation | Entry point | Reads | Writes |
|---|---|---|---|
| Prepare GIFT | `tools/prepare_gift.py` | Pinned source Arrow and frozen origin plan | Per-role histories, Train targets, isolated scoring inputs |
| List forecast jobs | `tools/gift_bank_plan.py` | Roster and task config | TSV fields `role`, `key`, `frequency`, `horizon`, `slot`, `model` |
| Generate a model column | `tools/predict_bank.py` | One history file and one checkpoint | One ordered nine-quantile `.npz` |
| Fit K10 | `src/pipeline.py fit` | Only `task`, `mixed` or `source` histories, prediction columns and Train labels | `fit.json` |
| Plan weights | `src/pipeline.py select` | Fitted state and Test history only | `selection.json`, `weights.npz` |
| Fuse | `src/pipeline.py issue` | Locked weights and the ten Test columns | Four forecasts and `issue.json` |
| Score | `src/pipeline.py score` | Issued curves and separate `score/<key>/targets.npz` | `scores.json` |
| Aggregate | `tools/reference_table.py` | Frozen reference CSV or all per-role task scores | Geometric means by method and metric |

## Invariants

- Keep raw datasets, test targets, checkpoint weights and generated prediction banks outside Git. Store assets in the local cache or ignored directories. Track their small version manifests and reference score summaries for reproduction.
- Keep ordered Unicode window IDs, pinned model/revision fields and the `history_sha256` binding identical across stages. Store the final axis in `[0.1, …, 0.9]` order. Reject missing windows, crossing bank columns and silent model substitutions.
- Test targets and scoring scales are only opened by the scoring step. Never tune a weight, select a model or change a split using a Test metric. A MASE window with zero seasonal scale stays in the test set and contributes to the nine-quantile score.
- Keep each pool, training source and output root separate. A role called `mixed` uses the official training portions of all five tasks. `source` uses the independent pinned dataset, matched to a target by frequency and horizon.
- [src/frozen_fit.py](src/frozen_fit.py) owns the fitted model and optimization math. [src/stage.py](src/stage.py) implements the C++ scoring kernel and configuration risk weights. The CLI adds file and order checks.

## Checks

Run `python tools/demo.py --output runs/demo-new` and `python tools/reference_table.py --pool original` from the repository root. The PDF's task-trained nine-quantile aggregate is `0.45990`; its mixed-trained MASE is `0.71116`. Report a synthetic run, a table recomputation and a real-data rerun as distinct levels of verification.
