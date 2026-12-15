"""Print the forecast jobs for one frozen GIFT-Eval model roster as TSV."""

import argparse
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", choices=("original", "refresh"), required=True)
    parser.add_argument("--model", help="Limit output to this Hugging Face model ID")
    parser.add_argument("--roles", nargs="+", choices=("task", "mixed", "source", "test"),
                        default=("task", "mixed", "source", "test"))
    args = parser.parse_args()
    roster = json.loads((ROOT / "configs" / f"models-{args.pool}.json").read_text())["models"]
    models = [(f"{slot:02}", model["id"]) for slot, model in enumerate(roster)
              if args.model is None or model["id"] == args.model]
    if not models:
        parser.error(f"{args.model} is not in the {args.pool} roster")
    config = json.loads((ROOT / "configs" / "gift-k10.json").read_text())
    tasks = config["eval_tasks"]
    sources = {task["source_key"]: task for task in tasks.values()}
    for role in args.roles:
        keys = tasks if role == "test" else config["fit_roles"][role]
        metadata = sources if role == "source" else tasks
        for key in keys:
            for slot, model in models:
                task = metadata[key]
                print(role, key, task["frequency"], task["horizon"], slot, model, sep="\t")


if __name__ == "__main__":
    main()
