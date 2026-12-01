"""Evaluate on the 824-file Valentini test set. Finished evaluations (EVAL_DONE) are skipped.

  python evaluate.py --model cnn            # every finished seed of cnn (+ cached baselines)
  python evaluate.py --model gan --seeds 0
  python evaluate.py --model baselines      # noisy input + Wiener filter only
Metrics per file: SNR, SI-SDR (+improvement), PESQ-WB, STOI, ESTOI, DNSMOS SIG/BAK/OVRL.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import sys
import tempfile
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

# one thread per metric worker; otherwise BLAS/ONNX oversubscribe the CPU (set before numpy is imported)
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from pesq import pesq
from pystoi import stoi
from torchmetrics.functional.audio import scale_invariant_signal_distortion_ratio as si_sdr
from torchmetrics.functional.audio import signal_noise_ratio as snr

import data
from models import build_net
from utils import (ALL_MODELS, ROOT, SNR_LEVELS, SR, STFT, add_common_args, count_params, enhance, get_logger,
                   latest_experiment, latex_table, load_splits, model_name, plot_model_curves, remove_dir)

sys.path.insert(0, str(ROOT.parent))
METRICS = ["snr_db", "si_sdr", "si_sdr_imp", "pesq", "stoi", "estoi", "dnsmos_sig", "dnsmos_bak", "dnsmos_ovrl"]
DNSMOS_DIR = ROOT.parent / "analysis" / "external" / "microsoft_dnsmos"  # same pinned copy as the earlier experiments
DNSMOS_COMMIT = "591184a9fcb2cbdec02520fed81a32bbbf9d73ff"
DNSMOS_FILES = {
    "DNSMOS/dnsmos_local.py": "e32032e97541fde9a98fdc12745d5c1e09e5c7f1",
    "DNSMOS/DNSMOS/model_v8.onnx": "15f1da4d9142bffa65ac6e9dc2e89857fc85b845",
    "DNSMOS/DNSMOS/sig_bak_ovr.onnx": "814b8dc6dafa729c0b821a64bef2e7156dc0c01a",
}


# ------------------------------------------------------------------- DNSMOS
def ensure_dnsmos(single_thread=False):
    """Official Microsoft DNSMOS (P.835, non-personalized); files are downloaded once and checksum-verified."""
    base = f"https://raw.githubusercontent.com/microsoft/DNS-Challenge/{DNSMOS_COMMIT}/"
    for name, expected in DNSMOS_FILES.items():
        path = DNSMOS_DIR / name
        if not path.exists():
            print(f"Downloading official DNSMOS file: {name}")
            path.parent.mkdir(parents=True, exist_ok=True)
            with urllib.request.urlopen(base + name, timeout=120) as r:
                path.write_bytes(r.read())
        content = path.read_bytes()
        if hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest() != expected:
            raise ValueError(f"DNSMOS checksum mismatch: {path}")
    spec = importlib.util.spec_from_file_location("microsoft_dnsmos", DNSMOS_DIR / "DNSMOS" / "dnsmos_local.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    models = DNSMOS_DIR / "DNSMOS" / "DNSMOS"
    scorer = module.ComputeScore(str(models / "sig_bak_ovr.onnx"), str(models / "model_v8.onnx"))
    if single_thread:
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        scorer.onnx_sess = ort.InferenceSession(str(models / "sig_bak_ovr.onnx"), opts)
        scorer.p808_onnx_sess = ort.InferenceSession(str(models / "model_v8.onnx"), opts)
    return scorer


_scorer = None


def _init_worker():
    global _scorer
    _scorer = ensure_dnsmos(single_thread=True)


def score_file(item):
    """All metrics for one file (runs in a worker process). item = (name, clean, noisy, est)."""
    name, clean, noisy, est = item
    est = np.clip(est, -1, 1).astype(np.float32)
    clean_t, noisy_t, est_t = (torch.from_numpy(x) for x in (clean, noisy, est))
    snr_in = snr(noisy_t, clean_t).item()
    row = dict(file=name, input_snr_db=snr_in, input_snr_level=min(SNR_LEVELS, key=lambda l: abs(l - snr_in)),
               snr_db=snr(est_t, clean_t).item(), si_sdr=si_sdr(est_t, clean_t).item())
    row["si_sdr_imp"] = row["si_sdr"] - si_sdr(noisy_t, clean_t).item()
    for key, fn in (("pesq", lambda: pesq(SR, clean, est, "wb")),
                    ("stoi", lambda: stoi(clean, est, SR, extended=False)),
                    ("estoi", lambda: stoi(clean, est, SR, extended=True))):
        try:
            row[key] = float(fn())
        except Exception:
            row[key] = float("nan")
    with tempfile.TemporaryDirectory(prefix="dnsmos_") as tmp:
        path = Path(tmp) / "x.wav"
        sf.write(path, est, SR, subtype="FLOAT")
        dns = _scorer(str(path), SR, False)
    row.update(dnsmos_sig=float(dns["SIG"]), dnsmos_bak=float(dns["BAK"]), dnsmos_ovrl=float(dns["OVRL"]))
    return row


# ------------------------------------------------------------ enhancement
def classical_wiener(cache, names):
    from steps.denoise_lib.filters import wiener_decision_directed
    outs = []
    for n in names:
        noisy, _ = cache.get_by_name(n)
        outs.append(wiener_decision_directed(noisy.numpy().astype(np.float64), SR).astype(np.float32))
    return outs, None


def noisy_input(cache, names):
    return [cache.get_by_name(n)[0].numpy() for n in names], None


def neural_enhancer(rdir, device):
    """Loads best.pt (epoch with the highest validation SI-SDR improvement), never last.pt."""
    cfg = json.loads((rdir / "config.json").read_text())
    net = build_net(cfg).to(device)
    ck = torch.load(rdir / "best.pt", map_location=device)
    net.load_state_dict(ck["net"])
    net.eval()
    print(f"[{rdir.parent.name} {rdir.name}] using best.pt from epoch {ck['epoch']} "
          f"(val SI-SDR improvement {ck['val_sisdr_improvement']:.2f} dB)")
    stft = STFT(cfg["n_fft"], cfg["hop"]).to(device)

    def run(cache, names):
        outs = []
        enhance(net, stft, cache.get_by_name(names[0])[0].to(device)[None])  # warm-up
        torch.cuda.synchronize()
        total_time, total_audio = 0.0, 0.0
        for n in names:
            noisy = cache.get_by_name(n)[0].to(device)[None]
            t0 = time.time()
            est, _ = enhance(net, stft, noisy)
            torch.cuda.synchronize()
            total_time += time.time() - t0
            total_audio += noisy.shape[-1] / SR
            outs.append(est[0].cpu().numpy())
        return outs, total_time / total_audio

    return run, count_params(net), ck["epoch"]


# ------------------------------------------------------------- evaluation
def evaluate_system(label, edir, enhancer, cache, names, args, extra, force=False):
    """Writes per_file_metrics.csv, summary.csv, examples/, EVAL_DONE into edir unless already done."""
    if force:
        remove_dir(edir)
    if (edir / "EVAL_DONE").exists():
        print(f"[{label}] evaluation already finished, skipping ({edir})")
        return
    edir.mkdir(parents=True, exist_ok=True)
    log = get_logger(edir / "eval.log", f"eval_{label}")
    ensure_dnsmos()  # download/verify once before the worker processes start
    log.info(f"[{label}] enhancing {len(names)} test files")
    ests, rtf = enhancer(cache, names)
    items = []
    for n, e in zip(names, ests):
        noisy, clean = cache.get_by_name(n)
        items.append((n, clean.numpy(), noisy.numpy(), e))
    log.info(f"[{label}] computing metrics with {args.metric_workers} workers")
    rows = []
    with ProcessPoolExecutor(args.metric_workers, initializer=_init_worker) as ex:
        for i, row in enumerate(ex.map(score_file, items, chunksize=4), 1):
            rows.append(row)
            if i % 100 == 0:
                log.info(f"  {i}/{len(items)}")
    df = pd.DataFrame(rows)
    df.to_csv(edir / "per_file_metrics.csv", index=False)
    summary = {"system": label, "n_files": len(df), **{m: df[m].mean() for m in METRICS}, **extra,
               "inference_rtf": rtf if rtf is not None else float("nan")}
    pd.DataFrame([summary]).to_csv(edir / "summary.csv", index=False)
    (edir / "examples").mkdir(exist_ok=True)
    for n in load_splits()["example_files"]:
        i = names.index(n)
        kinds = [("noisy", items[i][2]), ("clean", items[i][1])]
        if label != "noisy":  # the noisy input is not denoised
            kinds.append(("denoised", np.clip(ests[i], -1, 1)))
        for kind, sig in kinds:
            sf.write(edir / "examples" / f"{n[:-4]}_{kind}.wav", sig, SR, subtype="PCM_16")
    (edir / "EVAL_DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
    log.info(f"[{label}] done: " + ", ".join(f"{m}={df[m].mean():.3f}" for m in METRICS))


def eval_baselines(args, test_cache, names):
    for name, fn in (("noisy", noisy_input), ("wiener", classical_wiener)):
        edir = Path(args.out_dir) / "baselines" / name / "eval"
        evaluate_system(name, edir, fn, test_cache, names, args, {}, force=args.force and args.model == "baselines")


def summarize_model(mdir):
    """runs/<model>/summary.csv: mean and std (across finished+evaluated seeds) of every summary column."""
    frames = [pd.read_csv(p / "eval" / "summary.csv") for p in sorted(Path(mdir).glob("seed*"))
              if (p / "eval" / "EVAL_DONE").exists()]
    if not frames:
        return
    d = pd.concat(frames).drop(columns=["system"])
    out = {"n_seeds": len(d)}
    for c in d.columns:
        out[f"{c}_mean"] = d[c].mean()
        out[f"{c}_std"] = d[c].std(ddof=1) if len(d) > 1 else float("nan")
    pd.DataFrame([out]).to_csv(Path(mdir) / "summary.csv", index=False)
    cols = [("si_sdr_imp", "SI-SDR impr. (dB)", 2), ("pesq", "PESQ", 3), ("stoi", "STOI", 3), ("estoi", "ESTOI", 3),
            ("dnsmos_sig", "DNSMOS SIG", 2), ("dnsmos_bak", "DNSMOS BAK", 2), ("dnsmos_ovrl", "DNSMOS OVRL", 2)]
    cell = lambda c, nd: f"{out[c + '_mean']:.{nd}f}" + ("" if len(d) < 2 else f" ± {out[c + '_std']:.{nd}f}")
    (Path(mdir) / "summary.tex").write_text(latex_table(
        [h for _, h, _ in cols] + ["Best epoch"], [[cell(c, nd) for c, _, nd in cols] + [cell("best_epoch", 1)]],
        f"{Path(mdir).name}: test results, mean over {len(d)} seed(s) (best checkpoint per seed).",
        f"tab:{Path(mdir).name}"), encoding="utf-8")
    plot_model_curves(mdir)


def eval_neural(args, test_cache, names):
    base = model_name(args.model, args.tag)
    mdir = Path(args.out_dir) / args.run if args.run else latest_experiment(args.out_dir, base)
    if mdir is None or not mdir.is_dir():
        print(f"No finished runs for {base} - train first: python train.py --model {args.model}")
        return
    print(f"experiment folder: {mdir}")
    seeds = args.seeds
    if seeds is None:
        seeds = sorted(int(p.name[4:]) for p in mdir.glob("seed*") if (p / "DONE").exists())
    if not seeds:
        print(f"No finished seeds in {mdir.name} - train first: python train.py --model {args.model}")
        return
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for seed in seeds:
        rdir = mdir / f"seed{seed}"
        if not (rdir / "DONE").exists():
            print(f"WARNING: {rdir} is not finished (no DONE), skipping evaluation")
            continue
        edir = rdir / "eval"
        if args.force:
            remove_dir(edir)
        if (edir / "EVAL_DONE").exists():
            print(f"[{mdir.name} seed {seed}] evaluation already finished, skipping")
            continue
        enhancer, n_params, best_epoch = neural_enhancer(rdir, device)
        log = pd.read_csv(rdir / "train_log.csv")
        extra = dict(params=n_params, epoch_time_s=log.epoch_time_s.mean(), train_time_total_s=log.epoch_time_s.sum(),
                     best_epoch=best_epoch)
        evaluate_system(f"{mdir.name}/seed{seed}", edir, enhancer, test_cache, names, args, extra)
    summarize_model(mdir)


def main():
    p = add_common_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter))
    p.add_argument("--model", choices=(*ALL_MODELS, "baselines"), required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=None, help="default: every finished seed")
    p.add_argument("--run", default=None, help="experiment folder name in runs/ (default: newest finished one)")
    p.add_argument("--metric_workers", type=int, default=8, help="CPU processes for PESQ/STOI/DNSMOS")
    args = p.parse_args()
    splits = load_splits()
    test_cache, names = data.Cache(args.cache_dir, "test"), splits["test"]
    eval_baselines(args, test_cache, names)  # cached: only computed once
    if args.model != "baselines":
        eval_neural(args, test_cache, names)


if __name__ == "__main__":
    main()
