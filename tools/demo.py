import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def create_data(root, models):
    rng = np.random.default_rng(2026)
    tasks = {"demo_one": 6, "demo_two": 9}
    config = {"fit_roles": {"mixed": tasks}, "eval_tasks": {
        key: {"horizon": horizon} for key, horizon in tasks.items()
    }}
    (root / "toy-config.json").write_text(json.dumps(config))
    for role, count in (("mixed", 16), ("test", 8)):
        for task, horizon in tasks.items():
            path = root / "data" / role / task
            path.mkdir(parents=True)
            cache = root / "banks" / role / task
            cache.mkdir(parents=True)
            ages = np.arange(96 + horizon)
            trend = rng.normal(0.01, 0.05, size=(count, 1))
            values = 7 + trend * ages + np.sin(ages * 2 * np.pi / 12) + .1 * rng.normal(size=(count, len(ages)))
            context, truth = values[:, :96].astype(np.float32), values[:, 96:].astype(np.float32)
            ids = np.asarray([f"synthetic/{role}/{task}/{number}" for number in range(count)])
            np.savez(path / "history.npz", ids=ids, offsets=np.arange(count + 1) * 96, context=context.ravel(),
                     raw=context.ravel(), adjacent=np.ones(context.size, dtype=bool))
            history_sha256 = hashlib.sha256((path / "history.npz").read_bytes()).hexdigest()
            mask = np.ones_like(truth, dtype=bool)
            if role == "mixed":
                np.savez(path / "truth.npz", ids=ids, y=truth, mask=mask)
            else:
                scope = root / "data" / "score" / task
                scope.mkdir(parents=True)
                scales = np.abs(context[:, 12:] - context[:, :-12]).mean(axis=1)
                np.savez(scope / "targets.npz", ids=ids, y=truth, mask=mask, seasonal_scale=scales)
            steps = 1 + np.arange(horizon)
            for slot, identity in enumerate(models):
                bias = (slot - 4.5) * .045 + rng.normal(0., .08, size=(count, 1))
                center = context[:, -1:] + (.01 + (slot - 4.5) * .011) * steps + bias
                quantiles = center[..., None] + np.linspace(-1., 1., 9) * (.5 + .032 * slot)
                np.savez(cache / f"{slot:02}.npz", ids=ids, q=quantiles.astype(np.float32),
                         model=identity["id"], revision=identity["revision"], history_sha256=history_sha256)


def main():
    parser = argparse.ArgumentParser(description="Run the real K10 fitter and scoring stages on generated data.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True)
    models_path = ROOT / "configs/models-refresh.json"
    models = json.loads(models_path.read_text())["models"]
    create_data(output, models)

    def run(*options):
        subprocess.run([sys.executable, str(ROOT / "src/pipeline.py"), *map(str, options)], check=True)

    common = ("--data", output / "data", "--config", output / "toy-config.json")
    run("fit", *common, "--models", models_path, "--banks", output / "banks",
        "--role", "mixed", "--output", output / "fit")
    for task in ("demo_one", "demo_two"):
        run("select", *common, "--fit", output / "fit", "--task", task, "--output", output / task / "selection")
        run("issue", "--selection", output / task / "selection", "--banks", output / "banks",
            "--output", output / task / "issued")
        run("score", "--issued", output / task / "issued", "--data", output / "data",
            "--output", output / task / "score")
        scores = json.loads((output / task / "score/scores.json").read_text())
        assert scores["windows"] == 8 and all(
            values["valid_mase_points"] == values["valid_targets"] and np.isfinite(values["nine_quantile_score"])
            for values in scores["methods"].values()
        )
        print(f"{task}: {scores['windows']} synthetic windows, {len(scores['methods'])} scored methods")
    print(f"Synthetic run complete. Artifacts: {output}")


if __name__ == "__main__":
    main()
