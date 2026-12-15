"""Published inference APIs for the frozen base model families."""

import sys
from contextlib import ExitStack, contextmanager, nullcontext
from unittest.mock import patch

import numpy as np


DECILES = tuple(level / 10 for level in range(1, 10))


def decile_indices(levels):
    grid = np.asarray(levels, dtype=np.float64)
    if grid.ndim != 1 or not np.isfinite(grid).all() or np.any(grid[1:] <= grid[:-1]):
        raise ValueError("Upstream quantile grid must be finite and strictly increasing")
    selected = []
    for level in DECILES:
        matched = np.flatnonzero(np.isclose(grid, level, rtol=0, atol=1e-7))
        if len(matched) != 1:
            raise ValueError(f"Upstream quantile grid does not provide decile {level}")
        selected.append(int(matched[0]))
    return selected


def left_pad(windows):
    padded = np.full((len(windows), max(map(len, windows))), np.nan, dtype=np.float32)
    for index, window in enumerate(windows):
        padded[index, -len(window):] = window
    return padded


def chronos3(asset, torch, device, horizon, frequency, batch):
    from chronos import Chronos3Pipeline

    model = Chronos3Pipeline.from_pretrained(asset, device_map=device, local_files_only=True, dtype=torch.float32)
    model.model.eval()

    def forward(windows):
        output, _ = model.predict_quantiles(
            [torch.from_numpy(window) for window in windows], prediction_length=horizon,
            quantile_levels=list(DECILES), cross_learning=False, batch_size=len(windows), nan_context_fallback=None,
        )
        return np.stack([value[0].detach().cpu().float().numpy() for value in output])

    return forward


def timestral(asset, torch, device, horizon, frequency, batch):
    from timestral import TimestralForecaster

    model = TimestralForecaster.from_pretrained(str(asset), device=device, local_files_only=True)
    indices = decile_indices(model.quantile_levels)

    def forward(windows):
        output = model.forecast(left_pad(windows), prediction_length=horizon,
                                symmetric_averaging=True, clip_nonnegative=True)
        return output.quantiles[:, 0].detach().cpu().float().numpy()[..., indices]

    return forward


def timesfm3(asset, torch, device, horizon, frequency, batch):
    from timesfm3 import TimesFM3Forecaster

    model = TimesFM3Forecaster.from_pretrained(str(asset), device=device, local_files_only=True,
                                               per_core_batch_size=batch)
    if len(model.config.quantiles) != len(DECILES):
        raise ValueError("TimesFM 3 must expose the expected native deciles")
    decile_indices(model.config.quantiles)

    def forward(windows):
        output = model.predict_batch(contexts=windows, horizon=horizon, return_quantiles=True)
        return np.stack([row.quantiles for row in output])

    return forward


def zitra(asset, torch, device, horizon, frequency, batch):
    from zitra_core_3_5_forecaster import ZitraCoreV4Forecaster

    model = ZitraCoreV4Forecaster.from_pretrained(asset, device=device, compile=False,
                                                 policy_overrides={"t0_bf16_amp": False})

    def forward(windows):
        curves = []
        for window in windows:
            prediction = model.forecast(window[None, None, :], prediction_length=horizon,
                                        cross_learning=False, fast=False)
            if any(model.last_cross_learning_used.values()):
                raise ValueError("Zitra unexpectedly enabled cross-learning")
            indices = decile_indices(prediction.quantile_levels)
            curves.append(prediction.quantiles[0, 0].detach().cpu().float().numpy()[:, indices])
        return np.stack(curves)

    return forward


def tafsut(asset, torch, device, horizon, frequency, batch):
    from tafsut import TafsutModel, forecast

    model = TafsutModel.from_pretrained(str(asset), device=device).eval()

    def forward(windows):
        padded = torch.from_numpy(left_pad(windows)).to(device)
        return forecast(model, padded, horizon=horizon).detach().cpu().float().numpy()

    return forward


def toto(asset, torch, device, horizon, frequency, batch):
    from toto2 import Toto2Model

    model = Toto2Model.from_pretrained(str(asset), strict=True).to(device=device, dtype=torch.float32).eval()
    indices = decile_indices(model.output_head.knots)

    def forward(windows):
        curves = []
        for window in windows:
            length = max(512, (len(window) + 31) // 32 * 32)
            target = torch.zeros((1, 1, length), dtype=torch.float32, device=device)
            mask = torch.zeros_like(target, dtype=torch.bool)
            target[0, 0, -len(window):] = torch.from_numpy(window).to(device)
            mask[0, 0, -len(window):] = True
            example = {"target": target, "target_mask": mask,
                       "series_ids": torch.zeros((1, 1), dtype=torch.long, device=device)}
            output = model.forecast(example, horizon=horizon, decode_block_size=768,
                                    has_missing_values=len(window) != length)
            curves.append(output[indices, 0, 0, :].T.detach().cpu().float().numpy())
        return np.stack(curves)

    return forward


def simons(asset, torch, device, horizon, frequency, batch):
    from simons import Simons

    model = Simons.from_pretrained(str(asset), device=device).eval()

    def forward(windows):
        curves = []
        for window in windows:
            result = model.forecast(torch.from_numpy(window[None]), horizon=horizon, covariates=None,
                                    views=None, mixed=False)
            curves.append(result[0].detach().cpu().float().numpy())
        return np.stack(curves)

    return forward


def t0_gamma(asset, torch, device, horizon, frequency, batch):
    from t0 import T0Forecaster

    model = T0Forecaster.from_pretrained(str(asset)).to(device).eval()

    def forward(windows):
        curves = []
        for window in windows:
            result = model.predict(torch.from_numpy(window[None]).to(device), horizon=horizon,
                                   quantile_levels=list(DECILES), symmetric_averaging=True,
                                   clip_nonnegative=True, snap_integers=True)
            curves.append(result.quantiles[0].detach().cpu().float().numpy())
        return np.stack(curves)

    return forward


def iamtime(asset, torch, device, horizon, frequency, batch):
    from iAmTime.pipeline import iAmTimePipeline

    model = iAmTimePipeline.from_pretrained(str(asset), device_map=device, torch_dtype=torch.float32,
                                           local_files_only=True)

    def forward(windows):
        curves = []
        for window in windows:
            output, _ = model.predict_quantiles(window[None, :], prediction_length=horizon,
                                                quantile_levels=list(DECILES))
            curves.append(output[0].detach().cpu().float().numpy())
        return np.stack(curves)

    return forward


def tirex2(asset, torch, device, horizon, frequency, batch):
    from tirex2 import TimeseriesType, load_model

    model = load_model(asset, device=device, use_flex_attention=False, compile=False)
    indices = decile_indices(model._quantile_levels())

    def forward(windows):
        series = [TimeseriesType(target=torch.from_numpy(window[None]), past_covariates=None,
                                 future_covariates=None) for window in windows]
        output = model.forecast(series, prediction_length=horizon, output_type="numpy",
                                batch_size=len(windows), tta_sign_flip=True)
        return np.stack([row[0, indices].T for row in output])

    return forward


def granite(asset, torch, device, horizon, frequency, batch):
    from tsfm_public import PatchTSTFMForPrediction

    model = PatchTSTFMForPrediction.from_pretrained(asset, local_files_only=True).to(device).eval()

    def forward(windows):
        output = model(past_values=[torch.as_tensor(window, device=device) for window in windows],
                       prediction_length=horizon, quantile_levels=list(DECILES))
        return np.stack([value.detach().cpu().float().numpy().reshape(9, horizon).T
                         for value in output.quantile_outputs])

    return forward


def tabby(asset, torch, device, horizon, frequency, batch):
    import pandas as pd
    from tabby.predictor import PatchTSTFMPredictor

    start = pd.Period("2000-01-01", freq=frequency)
    model = PatchTSTFMPredictor(str(asset), prediction_length=horizon, batch_size=batch,
                               device=device, precision="fp32", quantile_levels=list(DECILES))
    decile_indices(model.quantile_levels)

    def forward(windows):
        output = model.predict([{"target": window, "start": start} for window in windows])
        return np.stack([row.forecast_array.T for row in output])

    return forward


LOADERS = {
    "amazon/chronos-3-large": chronos3,
    "mistralai/Timestral-209M": timestral,
    "google/timesfm-3.0-pytorch": timesfm3,
    "tomcupr/Zitra-Core-3.5": zitra,
    "Tafsut-FM/tafsut-gift": tafsut,
    "Datadog/Toto-2.0-2.5B": toto,
    "Datadog/Toto-2.0-2.5B-FT": toto,
    "abel-lab/Simons-297M": simons,
    "theforecastingcompany/t0-gamma": t0_gamma,
    "anishsaha/iAmTime-base-forecast": iamtime,
    "NX-AI/TiRex-2-gifteval-pretrain": tirex2,
    "ibm-granite/granite-timeseries-patchtst-fm-r2": granite,
    "paris-noah/Tabby-Pretrain": tabby,
}

CHECKPOINT_FILES = {
    "tomcupr/Zitra-Core-3.5": ["*.json", "*.py", "model.safetensors"],
    "NX-AI/TiRex-2-gifteval-pretrain": ["model-config.yaml", "model.ckpt"],
}


@contextmanager
def load_predictor(model_id, asset, device, horizon, frequency, batch):
    import torch

    loader = LOADERS[model_id]
    with ExitStack() as stack:
        stack.enter_context(torch.inference_mode())
        device = str(torch.device(device))
        torch.manual_seed(20261031)
        if loader in {chronos3, iamtime, simons} or (model_id == "Datadog/Toto-2.0-2.5B" and horizon > 48):
            from torch.nn.attention import SDPBackend, sdpa_kernel

            stack.enter_context(sdpa_kernel(SDPBackend.MATH))
        if loader is zitra:
            stack.enter_context(patch.object(sys, "path", [str(asset), *sys.path]))
        if loader is granite:
            from tsfm_public.models.patchtst_fm import modeling_patchtst_fm

            stack.enter_context(patch.object(modeling_patchtst_fm, "get_autocast_context",
                                             lambda device: nullcontext()))
        if loader is tirex2:
            from tirex2.model.component import mlstm_block

            original = mlstm_block._mlstm_backend_config
            stack.enter_context(patch.object(mlstm_block, "_mlstm_backend_config",
                                             lambda config, device: original(config, "cpu")))
        if loader is simons and torch.device(device).type != "cpu":
            from simons import model

            detect_periods = model.detect_periods
            stack.enter_context(patch.object(model, "detect_periods",
                                             lambda values, *args, **kwargs: detect_periods(
                                                 values.cpu(), *args, **kwargs).to(values.device)))
        forward = loader(asset, torch, device, horizon, frequency, batch)
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        yield forward
