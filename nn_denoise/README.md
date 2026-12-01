# Speech denoising on spectrograms: CNN vs U-Net vs RNN vs GAN (Valentini)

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
python train.py --model unet ; python evaluate.py --model unet ; python compare.py
python train.py --model gan ; python evaluate.py --model gan ; python compare.py
python run_all.py                               # only what is still missing (cnn, unet, rnn, gan), then compare.py
python run_all.py --models gan --seeds 0 1 2    # add seeds later: seed 0 is skipped, 1 and 2 are trained
python evaluate.py --model baselines            # noisy input + Wiener filter only
```
Different hyper-parameters automatically get their own new folder, e.g. `python train.py --model cnn --channels 64`
(-> `runs\cnn_2026_11_23_18_30\`). A readable name helps: `--tag c64` -> `runs\cnn_c64_<date>\`.
Compare it with `python compare.py --models cnn cnn_c64` (each name means its newest evaluated folder, or give the
full folder name). To evaluate an older folder: `python evaluate.py --model cnn --run cnn_2026_11_23_18_30`.

## Run folders and no recomputation
Every training experiment is `runs\<model>[_<tag>]_<YYYY_MM_DD_HH_MM>\` with `seed0`, `seed1`, ... inside. Nothing is ever
overwritten or deleted. (The first CNN run is an older undated folder `runs\cnn\`; it is still recognised.)

| Situation | Behaviour |
|---|---|
| same settings as an existing experiment folder | that folder is reused: finished seeds print `already finished, skipping`, new seeds are added |
| seed folder without `DONE` (crash / Ctrl+C) | resumes from `last.pt` (model, optimizers, epoch, best score) |
| different settings (epochs, channels, lr, ...) | a new dated experiment folder is created |
| `--force` | a new dated experiment folder is created and trained again; the old one is kept |
| `eval/EVAL_DONE` exists | evaluation skipped (`evaluate.py` uses the newest finished folder, or `--run <folder>`) |
| baselines | evaluated once into `runs\baselines\{noisy,wiener}\eval\` (no date), reused by every model |
| `compare.py` | reads cached results only, uses each model's newest evaluated folder, skips missing models with a warning |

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
- **CNN**: Conv(1->128)+ReLU, then 3 x [Conv(128->128, dilation 2, 4, 8)+ReLU], then Conv(128->1)+Sigmoid. 445,185 parameters.
- **U-Net (2D)**: spectrogram treated as an image. 2 x [2 convs + MaxPool] down, a middle block, 2 x [ConvTranspose + skip
  connection + 2 convs] up, 1x1 conv + Sigmoid. First level 32 channels (`--unet_channels`), 465,953 parameters.
- **RNN**: per frame Linear(257->208) -> 2-layer GRU(208) -> Linear(208->257) -> Sigmoid, 629,041 parameters.
- **rnn_v2**: like the RNN with a 2-layer LSTM(180) instead of the GRU, 614,237 parameters.
- **rnn_2d**: LSTM on the 2D spectrogram (ReNet style): 4 neighbouring frequency bins form a patch (257 -> 65 rows),
  Linear(4->96), an LSTM along time for every patch row, a bidirectional LSTM along frequency for every time frame,
  Linear(192->4)+Sigmoid back to 257 bins (`--rnn2d_hidden`).
  Train/evaluate with `python train.py --model rnn_2d ; python evaluate.py --model rnn_2d`.
- **GAN**: generator = the CNN; conditional discriminator (noisy + candidate magnitudes as 2 channels, 4 x Conv stride 2 +
  LeakyReLU, global average pooling, 1 score, 172,913 parameters); LSGAN, G loss = adv + 100 * L1,
  Adam 2e-4 / betas (0.5, 0.999), 5 epochs of L1-only generator pretraining.
- Adam lr 1e-3 (CNN, U-Net, RNN), batch 16, 50 epochs, bf16 for the network forward (the GRU runs in fp32: much faster on
  cuDNN), STFT/iSTFT in float32. The networks are in `models.py` (plain `nn.Sequential` stacks); every helper (reading audio,
  STFT, compression, loss, enhance, metrics, plots, run folders) is in `utils.py`.

## Outputs
`runs\<model>_<date>\seed<N>\`: `config.json`, `train_log.csv`, `train.log`, `env.txt`, `best.pt`, `last.pt`, `plots\`
(loss_curve, val_sisdr, val_pesq, gan_losses, spectrograms), `eval\` (per_file_metrics.csv, summary.csv, `summary.tex`
of the model folder, examples\ with the same 10 random test files for every system, EVAL_DONE), `DONE`.
`runs\<model>_<date>\`: `summary.csv`, `summary.tex` (mean ± std across seeds), `plots\training_curves.png`.

`results\`: `results.csv/.md/.tex`, `results_by_snr.csv/.tex`, `significance.csv/.tex` (paired Wilcoxon, Holm-corrected),
`plots\` (training curves, bar charts, boxplots, metrics vs input SNR) and `spectrograms\<file>.png`: noisy, clean and every
system's denoised spectrogram side by side for the 10 fixed example files (made by `compare.py` from the saved example WAVs,
no model is run). The `.tex` files are `table` environments using
`booktabs` (`\usepackage{booktabs}`); include them with `\input{results/results.tex}`.

## Spectrograms in a notebook
```python
import sys; sys.path.append(r"C:\Users\manta\Desktop\VU\Magistras\Denoising_project\nn_denoise")
from spectrograms import show_spectrograms
show_spectrograms("p232_016")                     # noisy, clean, wiener, cnn, unet, rnn, gan (those that are evaluated)
show_spectrograms("p232_016", ["cnn", "rnn"])     # only some systems
```
The 10 example files are listed in `splits.json` (`example_files`). `python spectrograms.py` saves all of them as PNGs.

## Progress
```powershell
Get-Content runs\<model>_<date>\seed0\train.log -Wait -Tail 20      # live log (train.py prints "run folder: ..." at the start)
Import-Csv runs\cnn\seed0\train_log.csv | Select -Last 5  # per-epoch numbers
```
