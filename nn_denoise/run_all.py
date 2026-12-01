"""Run only what is missing: train -> evaluate for each model, then compare.

  python run_all.py                       # all models, seed 0
  python run_all.py --models rnn gan --seeds 0 1 2
Every unknown option is passed on to train.py (e.g. --epochs, --channels, --tag).
Finished runs / evaluations are skipped by train.py and evaluate.py themselves.
"""
import argparse
import subprocess
import sys
from pathlib import Path

from utils import ALL_MODELS, MODELS, ROOT


def run(cmd):
    print(">>", " ".join(cmd), flush=True)
    if subprocess.run(cmd, cwd=ROOT).returncode != 0:
        sys.exit(f"Command failed: {' '.join(cmd)}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--models", nargs="+", choices=ALL_MODELS, default=list(MODELS), help="default: cnn unet rnn gan")
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--tag", default="")
    p.add_argument("--out_dir", default=None)
    args, extra = p.parse_known_args()
    shared = ["--tag", args.tag] + (["--out_dir", args.out_dir] if args.out_dir else [])
    seeds = [str(s) for s in args.seeds]
    py = sys.executable
    run([py, "prepare_data.py"])
    for m in args.models:
        run([py, "train.py", "--model", m, "--seeds", *seeds, *shared, *extra])
        run([py, "evaluate.py", "--model", m, "--seeds", *seeds, *shared,
             *(["--force"] if "--force" in extra else [])])
    run([py, "compare.py", *(["--out_dir", args.out_dir] if args.out_dir else []),
         "--models", *[f"{m}_{args.tag}" if args.tag else m for m in args.models]])


if __name__ == "__main__":
    main()
