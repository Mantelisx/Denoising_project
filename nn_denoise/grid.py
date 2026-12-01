"""Small grid search over learning rate and model size. NOT part of run_all.py - run it yourself when you want it.

  python grid.py --model cnn --dry_run      # only prints the commands
  python grid.py --model cnn                # trains every grid point, then prints the validation ranking

Every grid point is a normal train.py run in its own folder runs/<model>_grid_lr<lr>_s<size>/seed<seed>/,
so finished points are skipped and interrupted ones resume. Short runs (--epochs 15) keep it cheap.
The ranking uses VALIDATION numbers only (best epoch by val SI-SDR improvement), never the test set.
"""
import argparse
import subprocess
import sys
from itertools import product

import pandas as pd

from utils import ALL_MODELS, ROOT, latest_experiment, model_name

SIZE_FLAG = {"cnn": "--channels", "gan": "--channels", "unet": "--unet_channels", "rnn": "--rnn_hidden",
             "rnn_v2": "--lstm_hidden", "rnn_2d": "--rnn2d_hidden"}
DEFAULT_SIZES = {"cnn": [64, 128], "gan": [64, 128], "unet": [16, 32], "rnn": [128, 208], "rnn_v2": [128, 180],
                 "rnn_2d": [64, 96]}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--model", choices=ALL_MODELS, required=True)
    p.add_argument("--lrs", type=float, nargs="+", default=[1e-3, 3e-4])
    p.add_argument("--sizes", type=int, nargs="+", default=None, help="channels / unet_channels / rnn_hidden")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out_dir", default=str(ROOT / "runs"))
    p.add_argument("--dry_run", action="store_true", help="print the commands, train nothing")
    args = p.parse_args()
    sizes = args.sizes or DEFAULT_SIZES[args.model]

    rows = []
    for lr, size in product(args.lrs, sizes):
        tag = f"grid_lr{lr:g}_s{size}"
        cmd = [sys.executable, "train.py", "--model", args.model, "--seeds", str(args.seed), "--epochs", str(args.epochs),
               "--lr", str(lr), SIZE_FLAG[args.model], str(size), "--tag", tag, "--out_dir", args.out_dir]
        print(">>", " ".join(cmd), flush=True)
        if args.dry_run:
            continue
        if subprocess.run(cmd, cwd=ROOT).returncode != 0:
            sys.exit(f"train.py failed for {tag}")
        log = pd.read_csv(latest_experiment(args.out_dir, model_name(args.model, tag)) / f"seed{args.seed}" / "train_log.csv")
        best = log.loc[log.val_sisdr_improvement.idxmax()]
        rows.append(dict(lr=lr, size=size, best_epoch=int(best.epoch), val_sisdr_imp=best.val_sisdr_improvement,
                         val_pesq=best.val_pesq, val_loss=best.val_loss, train_loss=best.train_loss))

    if rows:
        table = pd.DataFrame(rows).sort_values("val_sisdr_imp", ascending=False)
        table.to_csv(f"{args.out_dir}/grid_{args.model}.csv", index=False)
        print(table.to_string(index=False))


if __name__ == "__main__":
    main()
