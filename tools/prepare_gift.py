#!/usr/bin/env python3
import argparse
import json
from collections import defaultdict
from dataclasses import dataclass
from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa


CONFIG = Path(__file__).resolve().parents[1] / "configs" / "gift"
FIT_ROLES = ("task", "mixed", "source")


@dataclass(frozen=True)
class Window:
    identifier: str
    item: str
    start: int
    origin: int
    stop: int


def item_ids(items, named_lists):
    if isinstance(items, str):
        return named_lists[items]
    if isinstance(items, list):
        return items
    start, count, width = items["start"], items["count"], items.get("width", 0)
    return [items["prefix"] + str(index).zfill(width) for index in range(start, start + count)]


def partition_windows(panel, partition, role, key):
    index_role = "test" if role == "score" else role
    horizon = partition["horizon"]
    rolls = partition["test_rolls"] if index_role == "test" else 4
    prefix = f"source_fit-{partition['directory']}-{key}" if role == "source" else key
    excluded = set(partition.get("excluded", {}).get(index_role, []))
    windows = []
    seen = set()
    for group in partition["groups"]:
        first = group["first"][index_role]
        for item in item_ids(group["items"], panel["item_lists"]):
            for origin in range(first, first + rolls * horizon, horizon):
                identifier = f"{prefix}/{item}/dim0/pos{origin}"
                if identifier in seen or origin <= 0:
                    raise ValueError(f"Invalid frozen window {role}/{identifier}")
                seen.add(identifier)
                if identifier not in excluded:
                    windows.append(Window(identifier, item, max(0, origin - panel["history_cap"]),
                                          origin, origin + horizon))
    shape = [len(windows), sum(window.origin - window.start for window in windows)]
    if excluded - seen or shape != partition["coverage"][index_role]:
        raise ValueError(f"Frozen window coverage differs for {role}/{key}: {shape}")
    return windows


def locked_inputs(repository, directories, snapshot):
    files = defaultdict(list)
    for filename, (size, sha256) in repository["files"].items():
        relative = Path(filename)
        directory = relative.parent.as_posix()
        if directory not in directories:
            continue
        if snapshot is None:
            from huggingface_hub import hf_hub_download

            path = Path(hf_hub_download(repo_id=repository["repo"], repo_type="dataset", filename=filename,
                                        revision=repository["revision"]))
        else:
            path = snapshot / relative
        with path.open("rb") as stream:
            if path.stat().st_size != size or file_digest(stream, "sha256").hexdigest() != sha256:
                raise ValueError(f"Arrow shard differs from file lock: {filename}")
        files[directory].append(path)
    if files.keys() != directories:
        raise ValueError(f"Missing locked Arrow directories: {sorted(directories - files.keys())}")
    return files


def read_segment(series, start, stop):
    if not 0 <= start < stop <= len(series):
        raise ValueError(f"Invalid Arrow slice: {start}:{stop} of {len(series)}")
    values = series.slice(start, stop - start).to_numpy(zero_copy_only=False).astype("<f4", copy=True)
    values[~np.isfinite(values)] = np.nan
    return values


def causal_context(raw, identifier):
    valid = np.isfinite(raw)
    if not valid.any():
        raise ValueError(f"All-missing history: {identifier}")
    last = np.maximum.accumulate(np.where(valid, np.arange(raw.size), -1))
    return np.where(last >= 0, raw[last], np.float32(0))


def seasonal_scale(full_history, lag):
    if lag > full_history.size:
        lag = 1
    if lag >= full_history.size:
        return np.nan
    values = np.ma.masked_invalid(full_history)
    scale = np.ma.abs(values[lag:] - values[:-lag]).mean()
    return np.nan if np.ma.is_masked(scale) else float(scale)


def series_values(target):
    values = target.values
    if any(check(values.type) for check in (pa.types.is_list, pa.types.is_large_list,
                                           pa.types.is_fixed_size_list)):
        values = values[0].values
    return values


def materialize(windows, files, role, partition, directory):
    by_item = defaultdict(list)
    for position, window in enumerate(windows):
        by_item[window.item].append((position, window))
    ids = np.asarray([window.identifier for window in windows], dtype=str)
    histories = {} if role != "score" else None
    labels = np.empty((len(windows), partition["horizon"]), dtype="<f4") if role != "test" else None
    scales = np.empty(len(windows), dtype="<f8") if role == "score" else None
    seen = set()
    for path in files:
        with pa.memory_map(str(path), "r") as stream, pa.ipc.open_stream(stream) as reader:
            for batch in reader:
                targets = batch.column("target")
                for index, item in enumerate(batch.column("item_id").to_pylist()):
                    if item not in by_item:
                        continue
                    if item in seen:
                        raise ValueError(f"Repeated Arrow item: {partition['directory']}/{item}")
                    seen.add(item)
                    series = series_values(targets[index])
                    for position, window in by_item[item]:
                        if histories is not None:
                            histories[position] = read_segment(series, window.start, window.origin)
                        if labels is not None:
                            labels[position] = read_segment(series, window.origin, window.stop)
                        if scales is not None:
                            scales[position] = seasonal_scale(read_segment(series, 0, window.origin),
                                                              partition["season"])
    if seen != by_item.keys():
        raise ValueError(f"Missing Arrow items in {partition['directory']}: {sorted(by_item.keys() - seen)}")

    directory.mkdir()
    if histories is not None:
        raw = [histories[index] for index in range(len(windows))]
        offsets = np.cumsum([0, *map(len, raw)], dtype="<i8")
        context = [causal_context(history, identifier) for history, identifier in zip(raw, ids, strict=True)]
        np.savez(directory / "history.npz", ids=ids, offsets=offsets, raw=np.concatenate(raw),
                 context=np.concatenate(context), adjacent=np.ones(offsets[-1], dtype=bool))
    if labels is not None:
        mask = np.isfinite(labels)
        if role in FIT_ROLES:
            if not mask.any(axis=1).all():
                raise ValueError(f"All-missing training target: {ids[~mask.any(axis=1)][0]}")
            np.savez(directory / "truth.npz", ids=ids, y=labels, mask=mask)
        else:
            coverage = [int(mask.sum()), int((scales == 0).sum()), int((~np.isfinite(scales)).sum())]
            if coverage != partition["score_coverage"]:
                raise ValueError(f"Frozen score coverage differs for {partition['directory']}: {coverage}")
            np.savez(directory / "targets.npz", ids=ids, y=labels, mask=mask, seasonal_scale=scales)


def prepare(role, output, snapshot, panel, repository):
    destination = output / role
    if destination.exists():
        raise FileExistsError(f"Output role already exists: {destination}")
    partitions = panel["sources" if role == "source" else "tasks"]
    windows = {key: partition_windows(panel, partition, role, key) for key, partition in partitions.items()}
    files = locked_inputs(repository, {part["directory"] for part in partitions.values()}, snapshot)
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output, prefix=".gift-") as directory:
        stage = Path(directory) / role
        stage.mkdir()
        for key, partition in partitions.items():
            materialize(windows[key], files[partition["directory"]], role, partition, stage / key)
        if destination.exists():
            raise FileExistsError(f"Output role already exists: {destination}")
        stage.rename(destination)
    count = sum(map(len, windows.values()))
    print(f"Prepared {len(partitions)} partitions with {count} windows under {destination}")


def main():
    parser = argparse.ArgumentParser(description="Prepare one role of the frozen five-task GIFT-Eval panel.")
    operation = parser.add_mutually_exclusive_group(required=True)
    operation.add_argument("--role", choices=(*FIT_ROLES, "test"))
    operation.add_argument("--score-only", action="store_true", help="Export test targets for scoring after issuance.")
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--download", action="store_true", help="Fetch the locked Arrow files from Hugging Face.")
    inputs.add_argument("--snapshot", type=Path, help="Local root containing the locked repository's Arrow files.")
    parser.add_argument("--output", type=Path, required=True, help="Output data root for the selected role.")
    args = parser.parse_args()
    panel = json.loads((CONFIG / "panel.json").read_text())
    lock = json.loads((CONFIG / "files.lock.json").read_text())
    role = "score" if args.score_only else args.role
    try:
        prepare(role, args.output, args.snapshot, panel, lock["pretrain" if role == "source" else "gift"])
    except (OSError, ValueError, ImportError) as error:
        parser.exit(1, f"prepare_gift: {error}\n")


if __name__ == "__main__":
    main()
