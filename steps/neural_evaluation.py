"""Evaluate saved early-stopped neural models on the held-out test set."""

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from analysis.experiment_utils import evaluate_methods, experiment_splits
from analysis.individual_tests import load_neural_method


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, required=True,
                        help="Directory containing run.json, cnn.pt, rnn.pt and gan.pt")
    parser.add_argument("--limit", type=positive_int, help="Evaluate only the first N test files")
    args = parser.parse_args()
    checkpoint_dir = args.checkpoint_dir.resolve()
    training_run = json.loads((checkpoint_dir / "run.json").read_text(encoding="utf-8"))
    mode = training_run["mode"]
    _, _, test_pairs = experiment_splits("full")
    if args.limit is not None:
        if args.limit > len(test_pairs):
            parser.error(f"--limit exceeds the {len(test_pairs)} available test files")
        test_pairs = test_pairs[:args.limit]

    methods = {}
    checkpoints = {}
    for name in ("cnn", "rnn", "gan"):
        path = checkpoint_dir / f"{name}.pt"
        methods[name], metadata = load_neural_method(name, mode, test_pairs, checkpoint_path=path)
        metadata["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        checkpoints[name] = metadata

    run_name = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid4().hex[:8]
    output_dir = ROOT / "steps_output" / "neural_evaluation" / run_name
    output_dir.mkdir(parents=True, exist_ok=False)
    run_path = output_dir / "run.json"
    provenance = {
        "checkpoint_dir": str(checkpoint_dir),
        "checkpoints": checkpoints,
        "test_limit": args.limit,
        "test_files": [pair.name for pair in test_pairs],
    }
    run_path.write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    print(f"Evaluating {len(test_pairs)} test files; output: {output_dir}", flush=True)
    evaluate_methods(
        test_pairs, methods, output_dir, "full" if args.limit is None else "limited",
        example_name=test_pairs[0].name, checkpoint_path=output_dir / "metrics_partial.csv",
    )
    metadata = json.loads(run_path.read_text(encoding="utf-8"))
    metadata.update(provenance)
    run_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Finished. Results: {output_dir}", flush=True)


if __name__ == "__main__":
    main()
