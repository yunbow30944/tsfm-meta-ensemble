# Meta-Learning for Adaptive Ensembling of Time Series Foundation Models

基于元学习的时间序列基础模型自适应集成

This repository accompanies the [method PDF](docs/method-zh.pdf). The method learns how to reweight ten frozen forecasting models from the observed history of each forecast window. A fixed per-configuration weight vector provides the starting point. An ensemble of three centered meta-learners adjusts those weights before the base forecasts are read. The final distribution is the weighted sum of the nine corresponding quantiles.

| What to reproduce | Inputs | Command or entry point |
|---|---|---|
| Verify the method runs end to end | Generated histories, labels and forecasts, CPU and C++17 | `python tools/demo.py --output runs/demo` |
| Recalculate the PDF's GIFT-Eval table | Included per-task reference scores, standard-library Python | `python tools/reference_table.py --pool original` |
| Train and score on GIFT-Eval | Pinned public data and forecasts from licensed checkpoints | [Full recipe](docs/reproduce.md) |
| Read the repository as an agent | Code map, file formats and checks | [AGENTS.md](AGENTS.md) |

## Run the CPU demo

Create a Python 3.11 or 3.12 environment with a C++17 compiler available as `c++`. The CPU demo needs no GPU, model downloads or credentials. The example uses an installed Python 3.11 interpreter.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python tools/demo.py --output runs/demo
python tools/reference_table.py --pool original
```

The demo runs the same optimizer, history feature extractor, selection and fusion code as the real-data entry points. It prints a check for each of two synthetic tasks and leaves fit states, weights, fused predictions and scores under `runs/demo`. The demo numbers are synthetic.

## Match the PDF to the correct pool

- **Original pool** reproduces the PDF's experiment table. Its pinned ten members are in [configs/models-original.json](configs/models-original.json).
- **Refreshed pool** is the model list in the PDF's current-model section. It adds TimesFM-3, Zitra-Core-3.5 and Toto-FT. The separate pinned list is in [configs/models-refresh.json](configs/models-refresh.json).
- Both score references cover the same five GIFT-Eval tasks and 11,607 official test windows. The [reference CSV](results/gift-k10-reference.csv) preserves the raw task scores, training sources and normalization denominators for both pools. `python tools/reference_table.py --pool refresh` summarizes the refreshed results.

The repo covers K=10 direct fusion and its same-budget controls. Official task, official mixed and independent-source training use separate fitted states. Forecasts and learned weights must stay paired with the roster used for training.

Model weights, timestamped dataset values and test labels come from pinned upstream sources under their respective terms. Recreate prediction banks with the model runners. The release includes the Chinese PDF, a CPU demo, tested data export scripts and reference scores. Check [model setup](docs/models.md) for runtime requirements and [verification scope](docs/reproduce.md#verification-levels) for the status of the ten-model replay.
