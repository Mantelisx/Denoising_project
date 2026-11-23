# Speech enhancement experiments

The experiments use the paired clean and noisy 48 kHz WAV files from
Valentini-Botinhao (2017), [Noisy speech database](https://doi.org/10.7488/ds/2117).
Place the extracted `clean_trainset_56spk_wav`, `noisy_trainset_56spk_wav`,
`clean_testset_wav`, and `noisy_testset_wav` folders in `sound_data`.
Clean and noisy filenames must match exactly.

## Setup

Use Python 3.11 and an isolated environment. From the project root in PowerShell:

```powershell
py -3.11 -m venv .\analysis\.venv
.\analysis\.venv\Scripts\python.exe -m pip install -r .\analysis\requirements.txt
```

In VS Code, select `analysis\.venv\Scripts\python.exe` as the notebook kernel.
The DNSMOS setup downloads the pinned Microsoft implementation and ONNX model
files into the ignored `analysis\external` folder. Scoring is performed
locally and the recordings are not uploaded.

## Notebooks

1. `descriptive_statistics.ipynb` and `list_56_speaker_ids.ipynb` analyze the
   noisy 56-speaker training split. The descriptive notebook also compares mean
   WAV durations for noisy 56-speaker training, 28-speaker training, and test
   folders. It reports the 28-speaker folder if missing and includes it when
   available. The notebook regenerates the slide figure.
2. `cnns.ipynb` trains a 2D spectrogram CNN, a spectrogram RNN, and a 2D
   spectrogram GAN. Quick mode defaults to one epoch. Training and validation
   are speaker-disjoint. A small quick run demonstrates the workflow and is
   not a representative benchmark. In the first code cell, set
   `QUICK_TRAIN_SAMPLES = 1000` (or another positive number) to use more
   training pairs in quick mode. Validation and test each use 25% of that
   count, rounded up: 1,000 training pairs gives 250 validation and 250 test
   pairs. Validation and test counts must fit their available datasets; an
   error explains the limit if they do not. For example, 16 training pairs
   give 4 validation and 4 test pairs.
3. `original_filters.ipynb` evaluates the existing Wiener and spectral
   subtraction filters on the same test selection when `QUICK_TRAIN_SAMPLES`
   matches the training notebook.
   `original_filters_imported.ipynb` evaluates library alternatives for the
   Wiener, mild and strong spectral subtraction, adaptive NLMS and wavelet
   filters. It reads the saved full-run original scores from `filters` and
   `additional_filters`, compares matching recordings, and never reruns the
   originals or the noisy baseline. Outputs go to
   `result\experiments\<mode>\imported_filters\`.
   The pyroomacoustics Wiener is iterative rather than decision-directed, and
   its spectral subtraction uses a moving noise minimum and gain floor rather
   than the original initial noise estimate and noise-relative floor. Padasip
   NLMS uses the original delay, taps, step size and stabilizer. The
   scikit-image wavelet alternative uses a single initial noise estimate and
   VisuShrink instead of the original per-band thresholds. The notebook links
   to the library documentation and records installed library versions. A
   uniquely named `metrics_partial_*.csv` is updated after each recording so
   progress remains available if a full run is interrupted.
4. `test_cnn_2d.ipynb`, `test_rnn.ipynb`, `test_gan.ipynb`,
   `test_wiener.ipynb`, `test_spectral_subtraction_mild.ipynb`, and
   `test_spectral_subtraction_strong.ipynb`, `test_adaptive_nlms.ipynb`, and
   `test_wavelet.ipynb`
   evaluate one method each. Their
   tables compare that method with the noisy baseline. Neural tests
   load the saved checkpoints rather than retraining. The quick checkpoints
   come from the demonstration run. Run `cnns.ipynb` in `full` mode first to
   produce full-mode checkpoints, or explicitly select a quick checkpoint
   while testing the full set. Set `QUICK_TRAIN_SAMPLES` in each notebook to
   the same value as the training notebook for the same quick test files.
   The test notebooks do not retrain models; they load the existing checkpoint.

The adaptive baseline is a single-channel delayed-input normalized LMS line
enhancer, not a two-microphone noise canceller. It uses 32 taps, a 2 ms delay,
step size 0.1 and denominator stabilizer 1e-8 at 16 kHz. The first
delay-plus-taps-minus-one samples are passed through before prediction starts.
It estimates predictable components and may suppress unvoiced speech as well
as noise. These fixed illustrative settings are not tuned on the test set.

The wavelet baseline uses PyWavelets, a four-level `db4` decomposition and
soft thresholding of each detail band. The median absolute deviation of each
band in the first 200 ms estimates its noise level; the threshold is
`sigma * sqrt(2 * log(number_of_detail_coefficients))`. The approximation
coefficients are kept. This assumes the initial segment represents the
noise; speech there and changing noise can degrade the result. The separate
full-run snapshot for the adaptive and wavelet filters is stored under
`result\experiments\full\additional_filters\`; its evaluation uses the same
test split and metrics as the existing full-run comparison.

Set `RUN_MODE` to `full` in each experiment notebook for all recordings.
`QUICK_TRAIN_SAMPLES` applies only to quick mode.
Notebook outputs saved from an earlier run remain visible until rerun.
Full neural training defaults to five epochs. Change `EPOCHS` if needed.
Full training, PESQ and DNSMOS evaluation can take many hours. The full and
quick outputs are kept separately in `result\experiments\<mode>\`.
Rerunning training in the same mode overwrites that mode's neural checkpoints
and evaluation results. Copy results you want to keep before rerunning.
The individual outputs are under
`result\experiments\<mode>\individual\<method>\`. A different checkpoint mode
is included in the output directory name to avoid overwriting another run.

## Early-stopped neural training step

For NVIDIA GPU training, install a CUDA-enabled PyTorch build in `steps\.venv`
using the command from the [PyTorch installation guide](https://pytorch.org/get-started/locally/).
The script selects CUDA automatically when PyTorch can use it and reports the
selected device at startup. Install or update packages only when training is
not running. Otherwise, training uses the CPU. PyTorch uses at most 12 CPU
threads; audio loading uses a single data-loader process.

From `steps`, run `make setup` once and then:

```powershell
make generate OUTPUTS=neural_training
```

`make generate` without `OUTPUTS` also runs this step alongside the other
steps. By default it trains on the full speaker-disjoint split, for up to 50
epochs per CNN, RNN and GAN. Full training may take many hours, especially on
CPU. Each model stops separately after 5 epochs without a validation spectral
L1 decrease of at least 0.0001 from the last qualifying improvement. The
checkpoint is the epoch with the lowest validation loss, even if an improvement
was too small to reset patience. These settings are heuristics, not a guarantee
of optimal speech quality. The held-out test set is not used to select epochs.

### Real-time progress monitoring

During training, a progress bar with live metrics is displayed in the console:

```
Models:  33%|###3      | 1/3 [00:02<00:04,  2.33s/it]

cnn_2d epoch 2/10: train=0.998001 | val=0.990000 | best=0.990000 | patience=0/2
cnn_2d:  10%|#         | 1/10 [00:00<00:02,  3.25it/s, train=1.0000, val=1.0000, best=1.0000, no_imp=0]
```

The outer progress bar shows which model is training (CNN, RNN, or GAN).
The inner progress bar shows the current epoch with live metrics:
- `train`: current epoch's training loss
- `val`: current epoch's validation spectral L1 loss
- `best`: best validation loss seen so far
- `no_imp`: number of epochs without improvement (patience counter)

The epoch summary line updates when each epoch completes, showing whether it improved the best loss.

### Output artifacts

Override settings on the command line, for example:

```powershell
make generate OUTPUTS=neural_training TRAIN_MODE=quick QUICK_TRAIN_SAMPLES=16 MAX_EPOCHS=10 PATIENCE=3 MIN_DELTA=0.0001 SEED=42
```

Each invocation creates a distinct ignored folder under
`steps_output\neural_training\`. `run.json` records settings and split
filenames; `<model>.pt` contains the best model weights and, for the GAN, its
discriminator weights. `epochs.csv` includes one row per model and epoch, with
training and validation spectral L1, total training loss, GAN discriminator
loss, elapsed seconds, best epoch and stopping state. GAN total training loss
also includes the adversarial term, so use spectral L1 for comparable curves.
`summary.csv` and `summary.tex` summarize the latest epoch for each model;
`<model>_loss`, `<model>_training_loss` and `<model>_validation_loss` plots
show the combined and separate loss curves for each model.
`validation_loss_comparison` compares validation curves across models, even
when their epoch counts differ. All plots use a common y-axis range based on
the recorded spectral L1 losses and are saved as PNG and PDF. This range can
change as more epochs or models are recorded. Files are updated after each
epoch, so a stopped run can contain partial results. The LaTeX table uses
`booktabs`. These checkpoints are separate from
the notebook checkpoints; the individual evaluation notebooks do not load them
automatically. `make clean` does not delete these run folders.

### Evaluate early-stopped checkpoints

From `steps` in PowerShell, evaluate all held-out test files without retraining:

```powershell
.\.venv\Scripts\python.exe neural_evaluation.py --checkpoint-dir ..\steps_output\neural_training\<run>
```

Use `--limit N` for a small smoke test; such results are not full-test
results. The step checks checkpoint parameters and test-speaker separation.
It computes SNR, wideband PESQ, STOI and DNSMOS for the noisy baseline and
each model using the complete recordings. Each invocation writes to a new
`steps_output\neural_evaluation\<run>` folder. `metrics_partial.csv` is
updated after each recording; final per-file and mean scores are written as
CSV and LaTeX, with checkpoint hashes and test filenames in `run.json`.
DNSMOS runs locally using the pinned files described above. For make, use
`make generate OUTPUTS=neural_evaluation CHECKPOINT_DIR="../steps_output/neural_training/<run>"`.
Evaluation is not included in the default `make generate` because it requires
an explicit checkpoint directory.

All signals are resampled to 16 kHz. Training uses the first two seconds,
padding shorter recordings. Evaluation uses the complete recording. SNR, PESQ
wideband and STOI use the matched clean reference. DNSMOS is the official
non-personalized P.835 implementation, reporting OVRL, SIG, BAK and P.808.
The official implementation repeats clips shorter than 9.01 seconds.

Each experiment exports per-file and mean scores as CSV and LaTeX `.tex`
tables, along with run metadata and spectrogram/SNR plots for `p232_001.wav`.
The comparison spectrogram shows noisy and enhanced audio. A separate figure
shows the clean reference. SNR, PESQ and STOI still use clean speech as their
reference for both noisy and enhanced audio, whereas DNSMOS is reference-free.
LaTeX tables use the `booktabs` package. Existing results under
`result\apply_filters` are preserved and are not part of the new comparison.

DNSMOS source: [Microsoft DNS-Challenge, DNSMOS](https://github.com/microsoft/DNS-Challenge/tree/master/DNSMOS),
commit `591184a9fcb2cbdec02520fed81a32bbbf9d73ff`. Cite Reddy, Gopal and Cutler,
*DNSMOS P.835: A Non-Intrusive Perceptual Objective Speech Quality Metric to
Evaluate Noise Suppressors*, ICASSP 2022.

## Literature-based models

The separate `literature_cnn`, `literature_rnn` and `literature_gan` steps
train adaptations of the papers described in
`literature_bibliography\speech_denoising_comparison.txt`. They are not exact
reproductions. In particular, the LSTM uses STFT features rather than a
gammatone filterbank and the GAN discriminator omits virtual batch
normalization. Their losses and training recipes differ, so their loss values
should not be compared directly. All use batch size 1, no data-loader workers,
the existing speaker-disjoint split and at most 12 CPU threads.

From the project root in PowerShell, activate the existing steps environment:

```powershell
.\steps\.venv\Scripts\Activate.ps1
cd steps
python literature_cnn.py
python literature_rnn.py
python literature_gan.py
```

Run each command separately; full training can take many hours and the models
are substantially larger than the original baselines. CUDA is selected when
available. Each step uses at most 50 epochs, patience 5 and minimum
improvement 0.0001 by default. Override these, or do a small nonrepresentative
smoke test, for example:

```powershell
python literature_cnn.py --mode quick --quick-train-samples 16 --max-epochs 1
```

When GNU Make is available, the equivalent full commands are:

```powershell
make generate OUTPUTS=literature_cnn
make generate OUTPUTS=literature_rnn
make generate OUTPUTS=literature_gan
```

Use the existing `TRAIN_MODE`, `QUICK_TRAIN_SAMPLES`, `MAX_EPOCHS`, `PATIENCE`,
`MIN_DELTA` and `SEED` variables to override make defaults. These additional
steps are excluded from the default `make generate`; request them explicitly.
Each run saves `model.pt`, `run.json`, epoch CSV, summary CSV/LaTeX and loss
plots in a new `steps_output\literature_<model>\<run>` folder. The checkpoint
has the lowest validation loss, even when a small improvement does not reset
patience. GAN training loss includes an adversarial term, while its validation
loss is waveform L1; their plots are intentionally separate.

To evaluate a checkpoint later on all test recordings:

```powershell
python literature_evaluation.py --checkpoint "..\steps_output\literature_cnn\<run>\model.pt" --baseline-csv "..\steps_output\neural_evaluation\20261115T173834Z_4fb398d5\metrics_per_file.csv"
```

Replace the checkpoint with the RNN or GAN checkpoint to evaluate that model.
The optional baseline CSV adds comparison tables for the original CNN, RNN,
GAN and noisy audio using exactly the matching test files. Without it, the
evaluation still reports the literature model and noisy audio. Use `--limit 1`
only for a smoke test. Output is written to a new
`steps_output\literature_evaluation\<run>` folder with per-file and mean SNR,
wideband PESQ, STOI and DNSMOS results in CSV and LaTeX. The step rejects
training/test speaker overlap and mismatched or duplicate comparison files.
Quick-mode checkpoints are recorded as such and are not full training results.
The corresponding make command uses `OUTPUTS=literature_evaluation`, `CHECKPOINT`
and optional `BASELINE_CSV`.

To add the full evaluation's summary table to the final page of the thesis,
run the same command with `--report-table`, then rebuild `report\main.tex`.
This option supports the literature CNN, RNN and GAN and cannot be used with
`--limit`. It replaces the existing generated report table for that model
only after evaluation succeeds. Evaluation outputs remain in their separate
run folders. The GAN run can be evaluated, but a saturated generator output
or poor validation loss should be disclosed when interpreting its scores.

### Park and Lee spectral CNN and RNN

The `park_cnn` and `park_rnn` steps implement separate adaptations of
Park and Lee's 16-layer R-CED and three-layer ReLU RNN. The R-CED has no
bypass connections. Both use a 256-point STFT at 16 kHz, per-recording
noisy-spectrum normalization and a phase-aware spectral MSE objective.
Unlike the paper, training does not use 8 kHz, silence removal,
recurrent pretraining or its learning-rate schedule. The adaptations use
the current split, two-second segments, batch size one and early stopping.
The R-CED processes eight frames and uses same-length frequency padding.

After the currently running training finishes, from `steps` run:

```powershell
python park_cnn.py
python park_rnn.py
```

With GNU Make available, use `make generate OUTPUTS=park_cnn` and
`make generate OUTPUTS=park_rnn`. These steps are not included in the
default `make generate`. Their checkpoints and training tables are saved
separately under `steps_output\literature_park_cnn` and
`steps_output\literature_park_rnn`.

Evaluate either model with the existing `literature_evaluation.py` step,
passing its `model.pt` via `--checkpoint` and optionally `--baseline-csv`
as above. This produces the same PESQ, SNR, STOI and DNSMOS outputs.
