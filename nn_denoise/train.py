"""Train one model (cnn | rnn | gan) for one or more seeds.

  python train.py --model cnn                 # seed 0 (default)
  python train.py --model cnn --seeds 0 1 2
Finished runs (DONE) are skipped, interrupted runs resume from last.pt.
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from pesq import pesq

import data
from models import STFT, Discriminator, build_net, compress, count_params, enhance, spectral_loss
from utils import (MODELS, SR, add_common_args, add_train_args, check_config, get_logger, load_splits,
                   make_config, model_dir, plot_model_curves, plot_run_curves, plot_spectrograms, remove_dir,
                   run_dir, set_seed, si_sdr_torch, write_env)

GRAD_CLIP = 5.0
LOG_COLS = ["epoch", "train_loss", "val_loss", "val_sisdr_improvement", "val_pesq", "lr", "epoch_time_s"]


@torch.no_grad()
def validate(net, stft, loader, pesq_names, device):
    net.eval()
    torch.backends.cudnn.benchmark = False  # every file has a different length: autotuning would re-run each time
    loss, imp, pesq_scores, n = 0.0, 0.0, [], 0
    for noisy, clean, name in loader:
        noisy, clean = noisy.to(device), clean.to(device)
        l1, mask, Y = spectral_loss(net, stft, noisy, clean)
        loss += l1.item()
        est = stft.inverse(mask * Y, noisy.shape[-1])
        imp += (si_sdr_torch(clean, est) - si_sdr_torch(clean, noisy)).item()
        if name[0] in pesq_names:
            try:
                pesq_scores.append(pesq(SR, clean[0].cpu().numpy(), est[0].clamp(-1, 1).cpu().numpy(), "wb"))
            except Exception:
                pass
        n += 1
    net.train()
    torch.backends.cudnn.benchmark = True
    return loss / n, imp / n, float(np.mean(pesq_scores)) if pesq_scores else float("nan")


def train_epoch(cfg, net, disc, opt_g, opt_d, stft, loader, device, epoch, log):
    """Returns mean L1 train loss (+ generator / discriminator loss for the GAN)."""
    is_gan = cfg["model"] == "gan"
    adversarial = is_gan and epoch > cfg["pretrain_epochs"]
    sums = torch.zeros(3, device=device)
    for step, (noisy, clean) in enumerate(loader, 1):
        noisy, clean = noisy.to(device, non_blocking=True), clean.to(device, non_blocking=True)
        l1, mask, Y = spectral_loss(net, stft, noisy, clean)

        d_loss = torch.zeros((), device=device)
        if not adversarial:  # cnn, unet, rnn, and GAN generator pretraining: L1 only
            g_loss = l1
        else:
            noisy_c = compress(Y).unsqueeze(1)
            with torch.no_grad():
                clean_c = compress(stft(clean)).unsqueeze(1)
            est_c = compress(mask * Y).unsqueeze(1)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                d_real = disc(noisy_c, clean_c).float()
                d_fake = disc(noisy_c, est_c.detach()).float()
            d_loss = 0.5 * (F.mse_loss(d_real, torch.ones_like(d_real)) + F.mse_loss(d_fake, torch.zeros_like(d_fake)))
            opt_d.zero_grad(set_to_none=True)
            d_loss.backward()
            opt_d.step()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                g_score = disc(noisy_c, est_c).float()
            adv = F.mse_loss(g_score, torch.ones_like(g_score))
            g_loss = adv + cfg["l1_weight"] * l1

        opt_g.zero_grad(set_to_none=True)
        g_loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), GRAD_CLIP)
        opt_g.step()
        sums += torch.stack([l1.detach(), g_loss.detach(), d_loss.detach()])
        if step % 1000 == 0:
            m = (sums / step).tolist()
            if not np.isfinite(m[1]):
                raise RuntimeError("Non-finite loss during training")
            log.info(f"  epoch {epoch} step {step}/{len(loader)} l1={m[0]:.4f} g={m[1]:.4f} d={m[2]:.4f}")
    m = (sums / len(loader)).tolist()
    if not np.isfinite(m[1]):
        raise RuntimeError("Non-finite loss during training")
    return m


def save_atomic(obj, path):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def make_spectrogram_plot(rdir, cfg, net, stft, test_cache, plot_files, device):
    net.load_state_dict(torch.load(rdir / "best.pt", map_location=device)["net"])
    net.eval()
    rows = []
    for name in plot_files:
        noisy, clean = (t.to(device)[None] for t in test_cache.get_by_name(name))
        est, mask = enhance(net, stft, noisy)
        mags = [stft(w)[0].abs().cpu().numpy() for w in (noisy, clean, est)]
        rows.append((name[:-4], *mags, mask[0].cpu().numpy()))
    plot_spectrograms(rdir / "plots" / "spectrograms.png", rows)


def train_one(args, seed, splits):
    cfg = make_config(args, seed)
    rdir = run_dir(args.out_dir, args.model, args.tag, seed)
    if args.force and rdir.exists():
        print(f"--force: deleting {rdir}")
        remove_dir(rdir)
    check_config(rdir, cfg)
    if (rdir / "DONE").exists():
        print(f"[{args.model} seed {seed}] already finished, skipping ({rdir})")
        return
    rdir.mkdir(parents=True, exist_ok=True)
    (rdir / "config.json").write_text(json.dumps(cfg, indent=1))
    write_env(rdir / "env.txt")
    log = get_logger(rdir / "train.log", f"train_{args.model}_{seed}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(seed)
    torch.backends.cudnn.benchmark = True
    stft = STFT(cfg["n_fft"], cfg["hop"]).to(device)
    net = build_net(cfg).to(device)
    is_gan = cfg["model"] == "gan"
    betas = (0.5, 0.999) if is_gan else (0.9, 0.999)
    opt_g = torch.optim.Adam(net.parameters(), lr=cfg["lr"], betas=betas)
    disc = opt_d = None
    if is_gan:
        disc = Discriminator().to(device)
        opt_d = torch.optim.Adam(disc.parameters(), lr=cfg["lr"], betas=betas)

    log.info(f"run {rdir} | config {json.dumps(cfg)}")
    log.info(f"params: network={count_params(net):,}" + (f" discriminator={count_params(disc):,}" if is_gan else ""))
    log.info(f"train: {len(splits['train'])} files ({len(splits['train_speakers'])} speakers) | "
             f"validation: {len(splits['val'])} files, speakers {splits['val_speakers']} | "
             f"test (not used here): {len(splits['test'])} files, speakers {splits['test_speakers']}")

    log.info(f"data handling: TRAIN = random {cfg['crop_seconds']} s crop ({int(cfg['crop_seconds'] * SR)} samples, "
             f"{int(cfg['crop_seconds'] * SR) // cfg['hop'] + 1} STFT frames) per file per epoch, cut at the same random "
             f"position from noisy and clean, new position every epoch, shorter files zero-padded | "
             f"VALIDATION and TEST = whole files, batch size 1, no cropping")
    start, best, rows = 0, -float("inf"), []
    last = rdir / "last.pt"
    if last.exists():
        ck = torch.load(last, map_location=device)
        net.load_state_dict(ck["net"])
        opt_g.load_state_dict(ck["opt_g"])
        if is_gan:
            disc.load_state_dict(ck["disc"])
            opt_d.load_state_dict(ck["opt_d"])
        start, best = ck["epoch"], ck["best"]
        rows = pd.read_csv(rdir / "train_log.csv").query("epoch <= @start").to_dict("records")
        log.info(f"resuming from {last} after epoch {start}")

    train_cache = data.Cache(args.cache_dir, "train")  # validation files live in the same packed cache
    crop = int(cfg["crop_seconds"] * SR)
    val_loader = data.full_loader(train_cache, splits["val"])
    pesq_names = set(splits["val_pesq_files"])

    for epoch in range(start + 1, cfg["epochs"] + 1):
        t0 = time.time()
        loader = data.train_loader(train_cache, splits["train"], crop, cfg["batch_size"], args.num_workers,
                                   seed * 1000 + epoch)
        l1, g_loss, d_loss = train_epoch(cfg, net, disc, opt_g, opt_d, stft, loader, device, epoch, log)
        val_loss, val_imp, val_pesq = validate(net, stft, val_loader, pesq_names, device)
        row = dict(epoch=epoch, train_loss=l1, val_loss=val_loss, val_sisdr_improvement=val_imp, val_pesq=val_pesq,
                   lr=cfg["lr"], epoch_time_s=time.time() - t0)
        if is_gan:
            row.update(g_loss=g_loss, d_loss=d_loss)
        rows.append(row)
        pd.DataFrame(rows).to_csv(rdir / "train_log.csv", index=False)
        is_best = val_imp > best
        if is_best:
            best = val_imp
            save_atomic(dict(net=net.state_dict(), epoch=epoch, val_sisdr_improvement=val_imp), rdir / "best.pt")
        ck = dict(net=net.state_dict(), opt_g=opt_g.state_dict(), epoch=epoch, best=best)
        if is_gan:
            ck.update(disc=disc.state_dict(), opt_d=opt_d.state_dict())
        save_atomic(ck, last)
        log.info(f"epoch {epoch}/{cfg['epochs']} train_l1={l1:.4f} val_l1={val_loss:.4f} "
                 f"val_sisdr_imp={val_imp:.2f} dB val_pesq={val_pesq:.3f} time={row['epoch_time_s']:.0f}s"
                 + (f" g={g_loss:.4f} d={d_loss:.4f}" if is_gan else "") + (" *best" if is_best else ""))

    plot_run_curves(rdir)
    make_spectrogram_plot(rdir, cfg, net, stft, data.Cache(args.cache_dir, "test"), splits["plot_files"], device)
    plot_model_curves(model_dir(args.out_dir, args.model, args.tag))
    (rdir / "DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
    log.info(f"finished {rdir} | best checkpoint: epoch {torch.load(rdir / 'best.pt', map_location='cpu')['epoch']} "
             f"(highest val SI-SDR improvement), evaluation will use best.pt, not last.pt")


def main():
    p = add_common_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter))
    p.add_argument("--model", choices=MODELS, required=True)
    args = add_train_args(p).parse_args()
    splits = load_splits()
    for seed in args.seeds:
        train_one(args, seed, splits)


if __name__ == "__main__":
    main()
