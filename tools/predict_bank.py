"""Generate one base-model prediction column from a history-only archive."""

import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

if __package__:
    from .model_adapters import CHECKPOINT_FILES, LOADERS, load_predictor
else:
    from model_adapters import CHECKPOINT_FILES, LOADERS, load_predictor


def read_model(path, model_id):
    models = json.loads(path.read_text(encoding="utf-8"))["models"]
    matches = [entry for entry in models if entry["id"] == model_id]
    if len(matches) != 1:
        raise ValueError(f"{model_id!r} must occur exactly once in {path}")
    model = matches[0]
    if not re.fullmatch(r"[a-f0-9]{40}", model["revision"]):
        raise ValueError(f"{model_id} needs a full Hugging Face commit in the model config")
    if model_id not in LOADERS:
        raise ValueError(f"No public prediction adapter for {model_id}")
    return model


def history_digest(stream):
    digest = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(chunk)
    return digest.hexdigest()


def read_history(path):
    with path.open("rb") as stream:
        digest = history_digest(stream)
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as archive:
            if set(archive.files) != {"ids", "offsets", "context", "raw", "adjacent"}:
                raise ValueError("Expected a history archive with ids, offsets, context, raw and adjacent")
            ids, offsets, context = (archive[field] for field in ("ids", "offsets", "context"))
    if (ids.ndim != 1 or ids.dtype.kind != "U" or not len(ids)
            or np.any(ids == "") or len(np.unique(ids)) != len(ids)):
        raise ValueError("History IDs must be a nonempty vector of unique Unicode strings")
    if context.ndim != 1 or context.dtype.kind != "f" or not np.isfinite(context).all():
        raise ValueError("Context must be a finite floating-point vector")
    if (offsets.dtype.kind not in "iu" or offsets.shape != (len(ids) + 1,)
            or offsets[0] != 0 or offsets[-1] != len(context)
            or np.any(offsets[1:] <= offsets[:-1])):
        raise ValueError("Offsets must partition the context into one nonempty window per ID")
    with np.errstate(over="ignore"):
        context = context.astype(np.float32, copy=False)
    if not np.isfinite(context).all():
        raise ValueError("Context cannot be represented as finite float32 values")
    return ids, [context[left:right] for left, right in zip(offsets[:-1], offsets[1:])], digest


def forecast_column(predict, windows, horizon, batch_size):
    q = np.empty((len(windows), horizon, 9), dtype=np.float32)
    crossings = 0
    for left in range(0, len(windows), batch_size):
        batch = windows[left:left + batch_size]
        with np.errstate(over="ignore"):
            values = np.asarray(predict(batch), dtype=np.float32)
        if values.shape != (len(batch), horizon, 9) or not np.isfinite(values).all():
            raise ValueError(
                f"Expected finite {(len(batch), horizon, 9)} quantiles at window {left}, "
                f"got shape {values.shape}"
            )
        crossed = np.count_nonzero(values[..., :-1] > values[..., 1:])
        crossings += crossed
        q[left:left + len(batch)] = np.sort(values, axis=-1) if crossed else values
    if np.any(q[..., :-1] > q[..., 1:]):
        raise ValueError("Output deciles are out of order")
    return q, crossings


def write_column(path, ids, q, model, input_digest):
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent, prefix=".predict-") as work:
        stage = Path(work) / "column.npz"
        np.savez(stage, ids=ids, q=q, model=np.asarray(model["id"]), revision=np.asarray(model["revision"]),
                 history_sha256=np.asarray(input_digest))
        os.link(stage, path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", "--config", dest="models", type=Path, required=True,
                        help="Model roster JSON, e.g. configs/models-refresh.json")
    parser.add_argument("--model", required=True, help="Exact Hugging Face model ID from that roster")
    parser.add_argument("--history", type=Path, required=True, help="Prepared history.npz for one role and task")
    parser.add_argument("--horizon", type=int, required=True, help="Forecast horizon in time steps")
    parser.add_argument("--frequency", "--freq", dest="frequency", required=True,
                        help="Task cadence, e.g. D, h, 5min or 10min")
    parser.add_argument("--output", type=Path, required=True, help="Destination .npz for this model and task")
    parser.add_argument("--device", default="cpu", help="PyTorch device, e.g. cpu or cuda:0")
    parser.add_argument("--batch-size", type=int, default=1, help="Independent histories per call (default 1)")
    parser.add_argument("--offline", action="store_true", help="Require a cached pinned Hugging Face snapshot")
    args = parser.parse_args(argv)
    if args.horizon <= 0 or args.batch_size <= 0 or not args.frequency.strip():
        parser.error("Provide a positive horizon, a positive batch size and the task frequency")
    if args.output.suffix != ".npz" or args.output.resolve() == args.history.resolve():
        parser.error("Output must be a different .npz file from the history")

    try:
        if args.output.exists() or args.output.is_symlink():
            raise FileExistsError(f"Output already exists: {args.output}")
        model = read_model(args.models, args.model)
        ids, windows, input_digest = read_history(args.history)
        from huggingface_hub import snapshot_download

        snapshot = snapshot_download(
            repo_id=model["id"], revision=model["revision"], local_files_only=args.offline,
            allow_patterns=CHECKPOINT_FILES.get(model["id"], ["config.json", "model.safetensors"]),
        )
        with load_predictor(model["id"], Path(snapshot), args.device, args.horizon,
                            args.frequency, args.batch_size) as predict:
            q, crossings = forecast_column(predict, windows, args.horizon, args.batch_size)
        with args.history.open("rb") as stream:
            if history_digest(stream) != input_digest:
                raise ValueError("History archive changed during prediction")
        write_column(args.output, ids, q, model, input_digest)
    except (ImportError, OSError, ValueError, RuntimeError, TypeError, AttributeError, KeyError) as error:
        parser.exit(1, f"{args.model}: {error}\nSee docs/models.md for upstream runtime and access requirements.\n")
    print(f"Wrote {len(ids)} windows for {model['id']}@{model['revision']} to {args.output}. "
          f"Adjacent decile crossings before ordering: {crossings}.", file=sys.stderr)


if __name__ == "__main__":
    main()
