# Speech denoising on spectrograms: CNN vs RNN vs GAN (Valentini)

Run everything from this folder with the dedicated environment:

```powershell
cd nn_denoise
..\.venv_denoise\Scripts\Activate.ps1      # torch+CUDA, pesq, pystoi, onnxruntime, ...
# new machine: pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu126 ; pip install -r requirements.txt
```

## Data and splits
- Raw 48 kHz data stays in `..\sound_data` (read only). `prepare_data.py` resamples to 16 kHz mono **once** into
  `cache_16k\` (git-ignored) and writes `splits.json`; it skips whatever already exists.
- Train: 56-speaker set minus validation speakers (21,225 pairs, 53 speakers, random aligned crops of 1 s by default (`--crop_seconds 2` is 2x slower; ~6.8 min/epoch for the CNN on an RTX 3070 Laptop)).
- Validation: last 10% of sorted training speakers = p361, p363, p364, p374, p376 (1,850 full files; checkpoint selection).
- Test: 824 pairs, speakers p232, p257. Used **only** by `evaluate.py` and the 3 spectrogram plots.

## Commands
```powershell
python prepare_data.py                          # once
python train.py --model cnn                     # seed 0 (default). More seeds later: --seeds 0 1 2
python evaluate.py --model cnn                  # best.pt of every finished seed (+ baselines if missing)
python compare.py                               # CNN only
python train.py --model rnn ; python evaluate.py --model rnn ; python compare.py
python train.py --model gan ; python evaluate.py --model gan ; python compare.py
python run_all.py                               # only what is still missing, then compare.py
python run_all.py --models gan --seeds 0 1 2    # add seeds later: seed 0 is skipped, 1 and 2 are trained
python evaluate.py --model baselines            # noisy input + Wiener filter only
```
Different hyper-parameters = new folder: `python train.py --model cnn --channels 64 --tag c64`
(-> `runs\cnn_c64\`). Compare it with `python compare.py --models cnn cnn_c64`.

## No recomputation
| Situation | Behaviour |
|---|---|
| `runs/<model>/seed<N>/DONE` exists | `already finished, skipping` |
| folder without `DONE` (crash / Ctrl+C) | resumes from `last.pt` (model, optimizers, epoch, best score) |
| `config.json` differs from the new arguments | stops with a message: use `--tag` or `--force` |
| `--force` | deletes and reruns only the selected model/seeds |
| `eval/EVAL_DONE` exists | evaluation skipped |
| baselines | evaluated once into `runs\baselines\{noisy,wiener}\eval\`, reused by every model |
| `compare.py` | reads cached results only, skips missing models with a warning |

## Best epoch
`best.pt` is saved whenever the validation SI-SDR improvement reaches a new maximum. Evaluation, spectrograms and
all result tables use **`best.pt`, never `last.pt`**. The chosen epoch is printed, logged and stored as `best_epoch`.

## Cropping (what the model sees)
- **Training:** each epoch, every training file gives one random `--crop_seconds` slice (default 1.0 s = 16,000 samples =
  126 STFT frames). The noisy and clean slices are cut at the *same* random start, so they stay aligned. The start changes
  every epoch (seeded, so runs are reproducible). Files shorter than the crop are zero-padded. Nothing is saved to disk:
  slices are cut on the fly from the 16 kHz cache.
- **Validation and test:** whole files, batch size 1, no cropping or padding. All reported metrics are on complete recordings.
- Why crops: equal-length batches, much lower GPU memory and time per epoch. 2 s crops (`--crop_seconds 2`) give more
  context but cost about 2x time (~6.8 min/epoch for the CNN on an RTX 3070 Laptop).

## Models (all: input `|STFT|^0.3` (n_fft 512, hop 128), sigmoid mask * noisy complex STFT, noisy phase, L1 on compressed magnitudes)
- **CNN**: Conv(1->C) + ReLU, residual blocks `h = h + ReLU(Conv3x3(h, dilation d))` for d = 1,2,4,8,16,32 (padding = d),
  Conv(C->1) + Sigmoid. C = 128, ~0.89 M parameters.
- **RNN**: per frame Linear(257->256) -> 2-layer GRU(256) -> Linear(256->257) -> Sigmoid, ~0.92 M parameters.
- **GAN**: generator = the CNN; conditional discriminator (noisy + candidate magnitudes as 2 channels, 4 x Conv stride 2 +
  LeakyReLU, global average pooling, 1 score); LSGAN, G loss = adv + 100 * L1, Adam 2e-4 / betas (0.5, 0.999),
  5 epochs of L1-only generator pretraining.
- Adam lr 1e-3 (CNN, RNN), batch 16, 50 epochs, bf16 for the network forward (the GRU runs in fp32: much faster on cuDNN),
  STFT/iSTFT in float32.

## Outputs
`runs\<model>\seed<N>\`: `config.json`, `train_log.csv`, `train.log`, `env.txt`, `best.pt`, `last.pt`, `plots\`
(loss_curve, val_sisdr, val_pesq, gan_losses, spectrograms), `eval\` (per_file_metrics.csv, summary.csv, examples\, EVAL_DONE),
`DONE`. `runs\<model>\`: `summary.csv`, `summary.tex` (mean ± std across seeds), `plots\training_curves.png`.

`results\`: `results.csv/.md/.tex`, `results_by_snr.csv/.tex`, `significance.csv/.tex` (paired Wilcoxon, Holm-corrected),
`plots\` (training curves, bar charts, boxplots, metrics vs input SNR). The `.tex` files are `table` environments using
`booktabs` (`\usepackage{booktabs}`); include them with `\input{results/results.tex}`.

## Progress
```powershell
Get-Content runs\cnn\seed0\train.log -Wait -Tail 20      # live log
Import-Csv runs\cnn\seed0\train_log.csv | Select -Last 5  # per-epoch numbers
```
