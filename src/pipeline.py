import argparse
import ctypes
import hashlib
import json
import os
import re
import subprocess
import warnings
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import torch

import stage
from extract_features import extract_features
from frozen_fit import choices, fit_universe, logits, static_controls, train_grams
from scoring_math import fuse
from stage import require


ROOT = Path(__file__).resolve().parents[1]
BUDGET = 10
LEVELS = np.arange(1, 10, dtype=np.float64) / 10
HISTORY_FIELDS = ("ids", "offsets", "context", "raw", "adjacent")
METHODS = ("DistRoute-H", "Fixed-Group-H", "Fixed-Single", "Equal-10")
torch.set_num_threads(1)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


@contextmanager
def new_output(destination):
    require(not destination.exists(), f"Output exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temp:
        pending = Path(temp) / "output"
        pending.mkdir()
        yield pending
        pending.rename(destination)


def load_npz(path, fields):
    with np.load(path, allow_pickle=False) as archive:
        require(set(fields) <= set(archive.files), f"Missing arrays in {path}")
        return {key: archive[key] for key in fields}


def load_models(path):
    models = read_json(path)["models"]
    require(len(models) == BUDGET and len({model["id"] for model in models}) == BUDGET,
            "The K10 roster must contain ten distinct models")
    for model in models:
        require(re.fullmatch(r"[a-f0-9]{40}", model["revision"]), f"Unpinned model: {model['id']}")
    return models


def check_ids(ids, observed, name):
    require(observed.dtype.kind == "U" and np.array_equal(ids, observed), f"Window IDs or ordering differ: {name}")


def load_history(path, horizon):
    history = load_npz(path, HISTORY_FIELDS)
    ids, offsets, context, raw, adjacent = (history[key] for key in HISTORY_FIELDS)
    require(ids.ndim == 1 and len(ids) > 0 and ids.dtype.kind == "U" and len(set(ids)) == len(ids),
            f"Missing or duplicate window IDs: {path}")
    require(offsets.dtype.kind in "iu" and offsets.shape == (len(ids) + 1,)
            and offsets[0] == 0 and offsets[-1] == context.size and (np.diff(offsets) > 0).all(),
            f"Invalid history offsets: {path}")
    require(context.ndim == 1 and raw.shape == adjacent.shape == context.shape and adjacent.dtype == bool
            and np.isfinite(context).all() and not np.isinf(raw).any(), f"Invalid history values: {path}")
    fallback = Counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        warnings.simplefilter("ignore", FutureWarning)
        features, scales = zip(*[
            stage.history_features(extract_features, context[left:right], raw[left:right],
                                   adjacent[left:right], horizon, fallback)
            for left, right in zip(offsets[:-1], offsets[1:], strict=True)
        ], strict=True)
    return ids, np.asarray(features), np.asarray(scales), dict(fallback)


def load_bank(directory, roster, ids, horizon, history_sha256):
    curves, hashes = [], {}
    for slot, model in enumerate(roster):
        path = directory / f"{slot:02}.npz"
        row = load_npz(path, ("ids", "q", "model", "revision", "history_sha256"))
        check_ids(ids, row["ids"], path)
        require(row["model"].item() == model["id"] and row["revision"].item() == model["revision"],
                f"Checkpoint or column order differs: {path}")
        require(row["history_sha256"].item() == history_sha256, f"Forecast input history differs: {path}")
        values = row["q"]
        require(values.shape == (len(ids), horizon, len(LEVELS)) and values.dtype == np.float32
                and np.isfinite(values).all() and (np.diff(values, axis=-1) >= 0).all(),
                f"Nonfinite, crossing or invalid float32 quantiles: {path}")
        curves.append(values)
        hashes[model["id"]] = digest(path)
    return np.stack(curves, axis=2), hashes


def masked_targets(path, ids, horizon, fields=()):
    truth = load_npz(path, ("ids", "y", "mask", *fields))
    check_ids(ids, truth["ids"], path)
    actual, valid = truth["y"], truth["mask"]
    require(actual.shape == valid.shape == (len(ids), horizon) and valid.dtype == bool
            and np.isfinite(actual[valid]).all(), f"Invalid targets or mask: {path}")
    return truth


class TrainingScorer:
    def __init__(self, directory):
        self.stage = stage
        source = directory / "kernels.cpp"
        library = directory / "kernels.so"
        source.write_text(stage.CPP)
        subprocess.run([os.environ.get("CXX", "c++"), "-O2", "-std=c++17",
                        "-shared", "-fPIC", str(source), "-o", str(library)], check=True)
        self.kernel = stage.Kernels()
        self.kernel.lib = ctypes.CDLL(str(library))

    def rows(self, curves, truth, mask, scales):
        curves, truth, mask, scales = (
            np.ascontiguousarray(array, dtype=dtype) for array, dtype in
            ((curves, np.float64), (truth, np.float64), (mask, bool), (scales, np.float64))
        )
        result = np.zeros((len(truth), 9))
        self.kernel.call("score", *truth.shape, curves, curves, truth, mask, scales, 0., 0., 0., result)
        require(np.isfinite(result).all(), "Nonfinite Train score")
        return result


def fit(args):
    config = read_json(args.config)
    roster = load_models(args.models)
    role_keys = config["fit_roles"][args.role]
    keys = args.keys or list(role_keys)
    require(len(keys) == len(set(keys)) and set(keys) <= set(role_keys),
            f"Choose distinct {args.role} keys from the experiment config")
    with new_output(args.output) as output, TemporaryDirectory() as build:
        scorer = TrainingScorer(Path(build))
        statics, fits, shared, inputs = {}, {}, {}, {}
        for key in keys:
            horizon = role_keys[key]
            partition = args.data / args.role / key
            past, target = partition / "history.npz", partition / "truth.npz"
            ids, features, scales, fallbacks = load_history(past, horizon)
            truth = masked_targets(target, ids, horizon)
            require(truth["mask"].any(axis=1).all(), f"All-missing training target: {key}")
            history_sha256 = digest(past)
            curves, hashes = load_bank(args.banks / args.role / key, roster, ids, horizon, history_sha256)
            part = {"features": features, "scales": scales, "q": curves.astype(np.float64),
                    "y": truth["y"].astype(np.float64), "mask": truth["mask"]}
            part["G"], part["distance"] = train_grams(scorer, part)
            statics[key] = static_controls(scorer, part, (BUDGET,), matched=True)
            inputs[key] = {"windows": len(ids), "horizon": horizon, "history_sha256": history_sha256,
                           "truth_sha256": digest(target), "column_sha256": hashes, "fallbacks": fallbacks}
            groups = {key: {"domain": key}}
            if args.role == "task":
                fits[key] = fit_universe(scorer, groups, {key: part}, statics, matched=True, workers=args.workers)
            else:
                shared[key] = part
        if shared:
            groups = {key: {"domain": key} for key in shared}
            fits["shared"] = fit_universe(scorer, groups, shared, statics, matched=True, workers=args.workers)
        write_json(output / "fit.json", {
            "schema": "k10-fit-v1", "role": args.role, "models": roster,
            "config_sha256": digest(args.config), "inputs": inputs, "fits": fits, "statics": statics,
        })


def select(args):
    fit_path = args.fit / "fit.json"
    state = read_json(fit_path)
    config = read_json(args.config)
    require(state["schema"] == "k10-fit-v1" and state["config_sha256"] == digest(args.config),
            "Fit and experiment config differ")
    task = config["eval_tasks"][args.task]
    role, horizon = state["role"], task["horizon"]
    key = task["source_key"] if role == "source" else args.task
    fitted = state["fits"][key if role == "task" else "shared"]
    require(key in fitted["keys"] and key in state["statics"], f"No trained configuration for {key}")
    static = state["statics"][key]
    bias = np.asarray(static["by_budget"][str(BUDGET)]["bias"])
    history = args.data / "test" / args.task / "history.npz"
    ids, features, _, fallbacks = load_history(history, horizon)
    adaptive = logits(fitted, key, features, bias, BUDGET)
    mass = {METHODS[0]: choices(adaptive, BUDGET)["weights"],
            METHODS[1]: choices(np.broadcast_to(bias, adaptive.shape), BUDGET)["weights"],
            METHODS[2]: np.broadcast_to(np.eye(BUDGET)[static["single_slot"]], adaptive.shape),
            METHODS[3]: np.full(adaptive.shape, 1. / BUDGET)}
    with new_output(args.output) as output:
        np.savez(output / "weights.npz", ids=ids, **mass)
        write_json(output / "selection.json", {
            "schema": "k10-selection-v1", "task": args.task, "role": role, "horizon": horizon,
            "models": state["models"], "windows": len(ids), "fallbacks": fallbacks,
            "fit_sha256": digest(fit_path), "history_sha256": digest(history),
            "weights_sha256": digest(output / "weights.npz"),
        })


def issue(args):
    selection_file = args.selection / "selection.json"
    selection = read_json(selection_file)
    require(selection["schema"] == "k10-selection-v1", "Unexpected selection format")
    weights_path = args.selection / "weights.npz"
    require(digest(weights_path) == selection["weights_sha256"], "Selection weights changed")
    weights = load_npz(weights_path, ("ids", *METHODS))
    ids = weights["ids"]
    require(len(ids) == selection["windows"], "Window count differs from the selection")
    curves, hashes = load_bank(
        args.banks / "test" / selection["task"], selection["models"], ids,
        selection["horizon"], selection["history_sha256"],
    )
    with new_output(args.output) as output:
        files = {}
        for method in METHODS:
            mass = weights[method]
            require(mass.shape == (len(ids), BUDGET) and np.isfinite(mass).all()
                    and (mass >= 0).all() and np.allclose(mass.sum(axis=-1), 1.), f"Invalid weights: {method}")
            if method == "Fixed-Single":
                curve = curves[:, :, np.flatnonzero(mass[0])[0], :].astype(np.float64)
            else:
                curve, repaired = fuse(curves, mass, None)
                require(repaired == 0, f"Unexpected quantile crossing: {method}")
            path = output / f"{method}.npz"
            np.savez(path, ids=ids, q=curve)
            files[method] = digest(path)
        write_json(output / "issue.json", {
            **selection, "schema": "k10-issue-v1", "selection_sha256": digest(selection_file),
            "column_sha256": hashes, "curves_sha256": files,
        })


def score_metrics(curves, truth, mask, seasonal):
    require(seasonal.shape == (len(truth),) and not (seasonal < 0.).any(), "Invalid seasonal scales")
    errors = curves - truth[..., None]
    valid_mase = mask & (np.isfinite(seasonal) & (seasonal > 0.))[:, None]
    row_index, lead_index = np.nonzero(valid_mase)
    mase = (np.mean(np.abs(errors[row_index, lead_index, 4]) / seasonal[row_index])
            if len(row_index) else None)
    absolute = np.abs(truth[mask]).sum(dtype=np.float64)
    valid_error = errors[mask]
    losses = 2. * np.maximum((1. - LEVELS) * valid_error, -LEVELS * valid_error)
    nine_quantile = losses.sum(axis=0).mean() / absolute if absolute > 0. else None
    return {"mase": float(mase) if mase is not None else None,
            "nine_quantile_score": float(nine_quantile) if nine_quantile is not None else None,
            "valid_targets": int(mask.sum()), "valid_mase_points": len(row_index),
            "zero_seasonal_scale_windows": int((seasonal == 0.).sum())}


def score(args):
    manifest_path = args.issued / "issue.json"
    manifest = read_json(manifest_path)
    require(manifest["schema"] == "k10-issue-v1", "Unexpected issue format")
    curves = {}
    ids = None
    for method in METHODS:
        path = args.issued / f"{method}.npz"
        require(digest(path) == manifest["curves_sha256"][method], f"Sealed curve changed: {method}")
        archive = load_npz(path, ("ids", "q"))
        ids = archive["ids"] if ids is None else ids
        check_ids(ids, archive["ids"], path)
        values = archive["q"]
        require(values.shape == (manifest["windows"], manifest["horizon"], len(LEVELS))
                and np.isfinite(values).all() and (np.diff(values, axis=-1) >= 0).all(),
                f"Invalid curve: {method}")
        curves[method] = values
    targets = args.data / "score" / manifest["task"] / "targets.npz"
    truth = masked_targets(targets, ids, manifest["horizon"], ("seasonal_scale",))
    metrics = {method: score_metrics(array, truth["y"].astype(np.float64), truth["mask"], truth["seasonal_scale"])
               for method, array in curves.items()}
    with new_output(args.output) as output:
        write_json(output / "scores.json", {
            "task": manifest["task"], "role": manifest["role"], "windows": manifest["windows"],
            "issue_sha256": digest(manifest_path), "target_sha256": digest(targets), "methods": metrics,
        })


def main():
    parser = argparse.ArgumentParser(description="Fit, select, issue and score the K10 adaptive ensemble.")
    commands = parser.add_subparsers(dest="command", required=True)
    for operation in (fit, select, issue, score):
        command = commands.add_parser(operation.__name__)
        command.set_defaults(operation=operation)
        command.add_argument("--output", type=Path, required=True)
        if operation in (fit, select, score):
            command.add_argument("--data", type=Path, required=True)
        if operation in (fit, select):
            command.add_argument("--config", type=Path, default=ROOT / "configs/gift-k10.json")
        if operation in (fit, issue):
            command.add_argument("--banks", type=Path, required=True)
        if operation == fit:
            command.add_argument("--models", type=Path, default=ROOT / "configs/models-original.json")
            command.add_argument("--role", choices=("task", "mixed", "source"), required=True)
            command.add_argument("--keys", nargs="+")
            command.add_argument("--workers", type=int, default=1)
        if operation == select:
            command.add_argument("--fit", type=Path, required=True)
            command.add_argument("--task", required=True)
        if operation == issue:
            command.add_argument("--selection", type=Path, required=True)
        if operation == score:
            command.add_argument("--issued", type=Path, required=True)
    options = parser.parse_args()
    options.operation(options)


if __name__ == "__main__":
    main()
