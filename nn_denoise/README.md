# Speech denoising models

This branch contains the model code, six dated trained experiments and dataset
metadata. Raw WAV recordings and the generated `cache_16k` folder are not
included. The models are CNN, U-Net, GRU, LSTM, RNN 2D and GAN.

## Code to review

- `models.py`: network architectures and model construction.
- `utils.py`: audio loading, STFT/iSTFT, magnitude compression, mask estimation,
  reconstruction loss and enhancement.
- `data.py`: aligned random crops and full-recording data loaders.
- `prepare_data.py`: resampling and train/validation/test preparation.
- `train.py`: training, validation and checkpoint selection.
- `evaluate.py`: test metrics and enhanced WAV examples.
- `compare.py`, `spectrograms.py`: comparisons and saved-example figures.
- `run_all.py`, `grid.py`: experiment runners.
- `..\steps\denoise_lib\filters.py`: Wiener baseline used by evaluation.

All six networks receive compressed STFT magnitudes and predict real masks
between 0 and 1. The masks multiply the noisy complex STFT, preserving its phase.
The STFT uses a 512-sample Hann window and a 128-sample hop at 16 kHz.
The common loss is L1 between compressed enhanced and clean magnitudes; GAN
additionally uses an adversarial objective after reconstruction-only pretraining.
`best.pt` is selected by maximum mean validation SI-SDR improvement.

## 1. Install Python and dependencies

Use 64-bit Python (for example Python 3.11). Open PowerShell in the repository
root, then run:

```powershell
cd nn_denoise
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Choose **one** PyTorch installation:

```powershell
# CPU:
python -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu

# OR NVIDIA GPU with CUDA 12.6:
python -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu126
```

For GPU use, install an NVIDIA driver compatible with CUDA 12.6 first. PyTorch
wheels include their CUDA runtime; a separate CUDA Toolkit installation is not
required for these scripts. If this wheel is unsuitable for the machine, use
the matching command from <https://pytorch.org/get-started/locally/>.

Then install the remaining dependencies:

```powershell
python -m pip install -r requirements.txt
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA runtime:', torch.version.cuda); print('GPU available:', torch.cuda.is_available())"
```

GPU training is recommended. The training scripts select CUDA when available,
otherwise CPU. Package versions are not pinned: the original experiment
environment is recorded in each saved run's `seed0\env.txt`.
If installing `pesq` on Windows requires a compiler, install the Visual Studio
Build Tools with the C++ build tools workload, then repeat the dependency command.

## 2. Download and prepare the dataset

Dataset source and expected WAV folder names:
[sound_data instructions](../sound_data/README.md).

Keep the four extracted WAV directories directly inside `..\sound_data`, then
run from this folder:

```powershell
python prepare_data.py
```

This creates `cache_16k` (approximately 4.2 GiB) from the 48 kHz recordings.
The supplied `splits.json` preserves the experiment split:
21,225 training pairs, 1,850 validation pairs and 824 test pairs.
Both training and test WAV sets are needed by the preparation command.

## 3. Train a model from scratch

```powershell
python train.py --model rnn_2d --force
```

`--force` creates a new experiment rather than skipping the supplied completed
run. Without it, `python train.py --model rnn_2d` reuses a matching experiment,
skips completed seeds and resumes interrupted ones when `last.pt` is available.
Defaults are 50 epochs, batch size 16 and aligned one-second training crops.
Validation and test use complete recordings.

Available model names:
`cnn`, `unet`, `rnn`, `rnn_v2`, `rnn_2d`, `gan`.

## 4. Evaluate a trained model

```powershell
python evaluate.py --model rnn_2d
```

The correct model name is `rnn_2d`, not `rnn_2`. Evaluation uses `best.pt`.
The included experiments already contain evaluation results, so completed
evaluations are skipped. To recalculate a supplied experiment while retaining
the original results, make a copy first and evaluate the copy:

```powershell
Copy-Item -Recurse runs\rnn_2d_2026_11_24_08_38 runs\rnn_2d_review
Remove-Item runs\rnn_2d_review\seed0\eval\EVAL_DONE
python evaluate.py --model rnn_2d --run rnn_2d_review
```

The first metric evaluation needs internet access to download the
checksum-verified Microsoft DNSMOS code and ONNX models. They are stored in
`..\analysis\external\microsoft_dnsmos` automatically. The `analysis` folder is
not otherwise required. Wiener and noisy baselines are also evaluated if absent.

Optional comparison of saved evaluations:

```powershell
python compare.py --models cnn unet rnn rnn_v2 rnn_2d gan
```

## Included trained experiments

All contents of these original dated experiment folders are included:

```text
runs\
  cnn_2026_11_23_18_10\
  gan_2026_11_23_20_59\
  rnn_2026_11_23_19_57\
  rnn_2d_2026_11_24_08_38\
  rnn_v2_2026_11_23_23_45\
  unet_2026_11_24_01_05\
```

Each includes its saved configuration, best and last checkpoints, training
logs, environment information, figures and evaluation outputs. The undated
experiments, generated audio cache, raw WAV dataset, report, notebooks and
virtual environments are deliberately excluded.
