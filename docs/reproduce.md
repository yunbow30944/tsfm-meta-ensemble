# Reproduce the first-five GIFT-Eval experiment

Choose the original pool for the PDF's table or the refreshed pool for the current model list. Use separate data and run roots for distinct experiments. Base prediction generation and the CPU fitter can use different environments. The repositories and revisions in the two model configs describe the executed checkpoint snapshots where these are known, with a different leaderboard selection revision recorded separately.

## 1. Prepare the environments and training inputs

Run the blocks below in order from the repository root in Bash. Choose `pool=refresh` to use the current roster. Activate the CPU fitting environment from the [README](../README.md), then install the data preparation dependencies there. For each of the ten zero-based roster slots, create a model environment at `.model-envs/$pool/<slot>` and install the corresponding runtime from [models.md](models.md), along with NumPy and `huggingface_hub`. The model environment and the fitting environment can use different Python versions.

```bash
set -euo pipefail
pool=original
data=runs/gift-data
banks=runs/gift-$pool-banks
run=runs/gift-$pool
roster=configs/models-$pool.json

python -m pip install pyarrow==21.0.0 huggingface_hub==0.34.4
for role in task mixed source; do
  python tools/prepare_gift.py --role "$role" --download --output "$data"
done
```

See [gift-data.md](gift-data.md) for using local snapshots and for the exact splits. When running both rosters, prepare each data role once and reuse that same data root. A task fit trains one network per dataset. A mixed fit shares its network across the five early official training partitions, with a separate fixed weight vector and feature centering per configuration. An independent-source fit shares a network across five source partitions and maps each evaluation task to a source configuration by frequency and horizon.

## 2. Generate training forecasts and fit the ensemble

The job list uses the pinned roster order. The predictor records the exact input history hash in each column. Retain the same model revision, prediction settings and history when reusing predictions. `DEVICE=cuda:0` can be exported before running the commands if the runtimes and hardware support it.

```bash
mkdir -p "$run"
generate_banks() {
  python tools/gift_bank_plan.py --pool "$pool" --roles "$@" > "$run/bank-jobs.tsv"
  while IFS=$'\t' read -r role key frequency horizon slot model; do
    ".model-envs/$pool/$slot/bin/python" tools/predict_bank.py \
      --models "$roster" --model "$model" --history "$data/$role/$key/history.npz" \
      --frequency "$frequency" --horizon "$horizon" --device "${DEVICE:-cpu}" \
      --output "$banks/$role/$key/$slot.npz"
  done < "$run/bank-jobs.tsv"
}

generate_banks task mixed source
for role in task mixed source; do
  python src/pipeline.py fit --data "$data" --banks "$banks" \
    --models "$roster" --role "$role" --output "$run/$role/fit"
done
```

## 3. Lock test weights, fuse and score

Use the history-only test partition to plan per-window weights. The test target export is a separate step after the forecasts have been saved.

```bash
keys=(covid_deaths_D_short electricity_H_medium loop_seattle_5T_medium m4_hourly_H_short solar_10T_medium)
python tools/prepare_gift.py --role test --download --output "$data"
for role in task mixed source; do
  for key in "${keys[@]}"; do
    python src/pipeline.py select --data "$data" --fit "$run/$role/fit" \
      --task "$key" --output "$run/$role/$key/selection"
  done
done

generate_banks test
for role in task mixed source; do
  for key in "${keys[@]}"; do
    python src/pipeline.py issue --banks "$banks" --selection "$run/$role/$key/selection" \
      --output "$run/$role/$key/issued"
  done
done

python tools/prepare_gift.py --score-only --download --output "$data"
for role in task mixed source; do
  for key in "${keys[@]}"; do
    python src/pipeline.py score --data "$data" --issued "$run/$role/$key/issued" \
      --output "$run/$role/$key/score"
  done
done

python tools/reference_table.py --pool "$pool" --score-root "$run"
```

Each task's nine-quantile score is twice the mean of nine summed pinball losses divided by the sum of absolute observations. MASE averages pointwise absolute median errors divided by the seasonal scale from complete pre-origin history. For COVID, 230 windows contribute to MASE and all 266 contribute to the nine-quantile score.

For a task-only pilot, use `--keys "$key"` with `fit --role task`, generate prediction columns for that key, and run the corresponding select, issue and score commands once. The geometric table requires five tasks and all three roles. Fitting a shared role with `--keys` changes its training data.

## Data contracts

Files use NumPy `.npz` with pickle disabled. Use little-endian arrays on transfer, preserve the original units and keep window IDs in source order. The role and task directory names are part of the interface.

| Path | Arrays |
|---|---|
| `DATA/<role>/<key>/history.npz` | `ids`: Unicode `[N]`; `offsets`: `[N+1]`; `raw`, `context`: packed history vectors; `adjacent`: packed Boolean continuity flags |
| `DATA/<train-role>/<key>/truth.npz` | `ids`, `y`: `[N,H]`, `mask`: Boolean `[N,H]` |
| `BANKS/<role>/<key>/<slot:02>.npz` | `ids`, `q`: float32 `[N,H,9]`, `model`, `revision` and `history_sha256`: scalar Unicode |
| `DATA/score/<key>/targets.npz` | `ids`, `y`: `[N,H]`, `mask`: Boolean `[N,H]`, `seasonal_scale`: `[N]` |

`N` is the number of windows and `H` is the forecasting horizon. Column slots are zero-based in the config's model order. `raw` preserves missing historical observations; `context` is the finite causally filled history. Scores, inputs and forecasts are written to independent paths so the fitter can run without access to the test targets.

## Verification levels

The included reference scores reproduce the PDF's geometric means at the published precision. The pinned real-data exports and a generated CPU run have been exercised with the public runner. The published experiments used GluonTS 0.15.1 for scoring. The portable scorer implements its aggregation formulas for these five tasks with NumPy, using the exported seasonal scales. A full clean-environment replay of all ten prediction columns has yet to be verified. Numerical parity depends on the checkpoint runtime, hardware and batch settings. The reference CSV carries both published and independently recomputed Seasonal Naive denominators. `reference_table.py` uses the published denominators for the PDF table.
