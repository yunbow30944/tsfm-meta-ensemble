import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import geometric_mean


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description="Recreate the five-task GIFT-Eval table from released scores.")
    parser.add_argument("--pool", choices=("original", "refresh"), default="original")
    parser.add_argument("--score-root", type=Path,
                        help="Use locally reproduced ROLE/TASK/score/scores.json in place of reference scores")
    args = parser.parse_args()
    roles = {"Task": "task", "Mixed": "mixed", "Source": "source"}
    tasks = set(json.loads((ROOT / "configs/gift-k10.json").read_text())["eval_tasks"])
    results = defaultdict(dict)
    with (ROOT / "results/gift-k10-reference.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["pool"] != args.pool:
                continue
            name, task, metric = (row[key] for key in ("method", "task", "metric"))
            score = float(row["absolute_score"])
            if args.score_root:
                if name == "Equal-10":
                    role, method = "task", name
                else:
                    prefix, method = name.split("-", maxsplit=1)
                    role = roles[prefix]
                    method = method.removeprefix("K10-")
                path = args.score_root / role / task / "score/scores.json"
                result = json.loads(path.read_text())
                if (result["role"], result["task"], result["windows"]) != (role, task, int(row["windows"])):
                    raise ValueError(f"Unexpected score scope: {path}")
                score = result["methods"][method][metric]
            bucket = results[name, metric]
            if task in bucket or not math.isfinite(score) or score < 0:
                raise ValueError(f"Duplicate task or undefined score: {name}/{task}/{metric}")
            bucket[task] = score / float(row["published_seasonal_naive"])
    if len(results) != 20 or any(set(bucket) != tasks for bucket in results.values()):
        raise ValueError("Expected five tasks, ten methods and two metrics")
    print("method,mase,nine_quantile_score")
    for name in sorted({name for name, _ in results}):
        pooled = [geometric_mean(results[name, metric].values()) if all(results[name, metric].values()) else 0.
                  for metric in ("mase", "nine_quantile_score")]
        print(f"{name},{pooled[0]:.5f},{pooled[1]:.5f}")


if __name__ == "__main__":
    main()
