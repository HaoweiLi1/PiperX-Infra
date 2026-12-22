"""Fine-tune pi0.5 or LaWAM on a training set with the recipe of config/bench.yaml.

    python -m scripts.bench.finetune pi05 datasets/refined/<name>/train --dry-run
    python -m scripts.bench.finetune lawam datasets/refined/<name>/train --sample-indices <starts.npz>

Input: the model, the `train` split of scripts.data_collection.export, and the base checkpoint of
`python -m install.weights` (weights/<base>). Output: weights/finetuned/<model>/<MMDD_HHMM>/ (bench/run.py);
every checkpoint in it can be served by scripts.bench.serve. `--smoke` runs 200 steps and saves weights only,
to check the pipeline; `--dry-run` prints the schedule and the command and starts nothing. Both refuse a training
set without one complete action chunk, a base whose `config.json` is missing or names another model, and sample
starts of another training set; no weights are read for that. Uses the GPUs of `run.gpus`.
"""

import argparse
import json
from pathlib import Path

from bench import recipe
from bench.run import finetune
from bench.sampling import load_starts
from src.utils.config import load
from src.utils.paths import FINETUNED_DIR, WEIGHTS_DIR, record_path


def main() -> None:
    """Prepare and, unless dry, run one fine-tune."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", choices=recipe.MODELS)
    parser.add_argument("dataset", type=Path, help="LeRobot training split, e.g. datasets/refined/<name>/train")
    parser.add_argument("--base", type=Path, help="base checkpoint folder (default: weights/<base> of the recipe)")
    parser.add_argument("--sample-indices", type=Path,
                        help="starts selected by scripts.bench.sample (default: every frame is a start)")
    parser.add_argument("--instruction-mode", choices=("scenario", "neutral"), default="scenario",
                        help="scenario: each episode's task text; neutral: the recipe's one instruction")
    parser.add_argument("--steps", type=int, help="steps of micro_batch frames per GPU (default: the budget)")
    parser.add_argument("--smoke", action="store_true", help="short run that saves inference weights only")
    parser.add_argument("--dry-run", action="store_true", help="print the schedule and the command only")
    args = parser.parse_args()
    config = load("bench")
    dataset = args.dataset.resolve()
    base = (args.base or WEIGHTS_DIR / config[args.model]["base"]).resolve()
    tokenizer = (WEIGHTS_DIR / config["tokenizer"]["directory"]).resolve() if args.model == "pi05" else None
    indices = args.sample_indices.resolve() if args.sample_indices else None
    steps = recipe.SMOKE_STEPS if args.smoke and args.steps is None else args.steps
    info = recipe.admit_dataset(dataset, config["data"], config[args.model]["action_horizon"])
    if json.loads((base / "config.json").read_text())["type"] != args.model:
        raise ValueError(f"{base} is not a {args.model} checkpoint")
    if indices:
        load_starts(dataset, indices)
    if args.dry_run:
        print(json.dumps(dict(
            schedule=recipe.schedule(config, args.model, steps, smoke=args.smoke),
            instruction_mode=args.instruction_mode, sample_indices=str(indices) if indices else None,
            command=recipe.command(args.model, dataset, base, Path("<run>"), config, steps, smoke=args.smoke,
                                   tokenizer=tokenizer)), indent=2))
        return
    output = record_path(FINETUNED_DIR / args.model)
    checkpoints = finetune(args.model, dataset, info, base, output, config, tokenizer=tokenizer,
                           sample_indices=indices, instruction_mode=args.instruction_mode, steps=steps,
                           smoke=args.smoke)
    print(f"Training completed: {output}; checkpoints {[path.parent.name for path in checkpoints]}", flush=True)


if __name__ == "__main__":
    main()
