# Regenerate one base forecast column

Run these commands from the repository root. Start in a Python environment that
can install the selected model's runtime, then install `numpy` and
`huggingface_hub`. Use a separate environment per model where dependencies
conflict. For example, Tafsut accepts Python 3.10 or later.

```sh
python -m pip install numpy huggingface_hub 'tafsut==0.2.0'
python tools/predict_bank.py \
  --models configs/models-refresh.json \
  --model Tafsut-FM/tafsut-gift \
  --history runs/gift-data/test/covid_deaths_D_short/history.npz \
  --frequency D --horizon 30 --device cpu \
  --output runs/gift-refresh-banks/test/covid_deaths_D_short/06.npz
```

Use the prepared `history.npz` for the intended role and task. In the first
five GIFT-Eval tasks, pass the following cadence and number of forecast steps.
For a source partition, use the cadence and horizon of that source partition.

| Task directory | `--frequency` | `--horizon` |
|---|---|---:|
| `covid_deaths_D_short` | `D` | 30 |
| `electricity_H_medium` | `h` | 480 |
| `loop_seattle_5T_medium` | `5min` | 480 |
| `m4_hourly_H_short` | `h` | 48 |
| `solar_10T_medium` | `10min` | 480 |

Use `configs/models-original.json` for the original ten models and
`configs/models-refresh.json` for the refreshed ten. Run one command per model
and role/task, writing a separate file for each. The model roster order is the
order to use when assembling the columns. The CLI passes the finite,
pre-origin `context` vector for each window to the model. The same archive also
holds `raw` and `adjacent` for downstream use. The CLI hashes the archive bytes
without decoding those two members and opens no truth or scoring archive.

The CLI obtains the checkpoint from Hugging Face at the exact `revision` in
the chosen roster. `--offline` uses the pinned revision already in the
Hugging Face cache. If upstream access requires authentication or a license
agreement, use your own authorized account and follow the upstream terms.
This project distributes predictor code and roster metadata. Obtain weights
from their authors and keep restricted weights and artifacts local.

The output contains the original `ids` in order, float32 `q` with shape
`[windows, horizon, 9]`, and scalar Unicode `model`, `revision`, and
`history_sha256`. The digest binds the prediction to the exact input archive
bytes. The CLI checks that the archive has stayed the same before it writes the
column, and it rejects an existing output path. The nine
quantiles represent probabilities 0.1 through 0.9. The runner checks the shape
and finiteness of every batch. When two quantiles cross, it sorts that lead's
values along the quantile axis as in the released bank and reports the number
of adjacent crossings before sorting. The default batch size is one so that
each history is processed on its own. Increase `--batch-size` only after
checking that your model and environment match singleton outputs.

## Runtime by model

Install the checkpoint's author runtime as shown below. The package pins and
source commits identify compatible starting points for the inference APIs.
Package dependencies, numerical modes and hardware can also change the
forecast. A successful load and a valid output shape establish that the
column can be generated in that environment. To claim numerical parity with
the archived bank, also compare equivalent canary forecasts and record the
weight and config digests, code versions, device, precision, and batch size.

| Model | Python dependency for `pip install` |
|---|---|
| Chronos-3 Large | `chronos-forecasting==3.0.0` |
| Timestral-209M | `git+https://github.com/mistralai/timestral.git@a534bdbd244d64f3d9d743f46c7bf6fc330ed4ff` |
| Zitra-Core-3.5 | `tfc-t0[torch]==0.6.1`. The CLI imports the inference code from the pinned checkpoint snapshot. |
| t0-gamma | `tfc-t0[torch]==0.6.0` |
| TimesFM 3.0 | `timesfm[torch]==3.0.2`. Use the PyTorch runtime. |
| Simons-297M | `git+https://github.com/Abel-ai-lab/Simons.git@d70a6ed565bc59222b5907b65f9f769e5ac67d56` |
| Tafsut-GIFT | `tafsut==0.2.0` |
| Toto 2.5B and Toto 2.5B FT | `toto-2==2.0.0`. Use Python 3.12 or later and sufficient memory for FP32 inference. |
| iAmTime | `git+https://github.com/anishsaha12/iAmTime.git@169951be4e207f94e8d92c543d3f18421ce09a2f` |
| TiRex-2 GIFT Pretrain | `tirex-2==0.3.0`. This loader uses the pinned `model.ckpt` and `model-config.yaml`. |
| Granite PatchTST-FM r2 | `granite-tsfm==0.3.10` |
| Tabby-Pretrain | `git+https://github.com/huawei-noah/trustworthyAI.git@5ecb647160e44984bf5eefb53b248b8237ec7ed9#subdirectory=TabbyTSFM` |

The inference paths use one univariate history per forecast and supply no
covariates or demonstrations. Chronos-3 and Zitra explicitly disable
cross-learning. The portable runner uses the published runtime APIs, including
the Tabby predictor with FP32 and the native TiRex-2 PyTorch mLSTM backend.
The original Toto route uses the same portable padding and mask implementation
as Toto FT. It still needs a numerical parity check against the original bank.

TimesFM 3.0 weights are governed by the upstream TimesFM Non-Commercial
License v1.0, which limits use to internal noncommercial, nonproduction
research. Timestral weights use Modified MIT with a revenue threshold, and the
Tabby-Pretrain weights are licensed CC BY-NC 4.0. Consult the license at the
exact revision before use or redistribution. Toto FT is a separate checkpoint
with benchmark-related training data, including the GIFT-Eval training split.

## Revision and verification scope

For GIFT in the refreshed roster, the `revision` fields for t0-gamma and
Simons-297M come from the execution records. Each differs from its
`selected_revision`, which records the checkpoint revision initially listed
when selecting the roster. The Hugging Face metadata for the two t0-gamma
revisions lists the same SHA-256 for `model.safetensors`, and the saved config
files match byte for byte. The two Simons revisions also list the same
weight-file SHA-256, with different config bytes. Use the actual execution
revision when regenerating these columns. These file comparisons do not
establish that every partition used identical runtime settings or produced
identical numbers.

The release command has been checked on synthetic histories with the pinned
Tafsut-GIFT checkpoint at horizon 30 and the pinned Zitra-Core-3.5 checkpoint
at horizon 480. Both runs verified the output IDs, finite ordered deciles, and
the recorded history digest. The remaining model adapters still need a run
with their pinned checkpoint in the listed runtime. Some archived runs used
task-specific batching or device settings. Keep regenerated forecasts separate
from an archived bank until their provenance and values have been verified.
