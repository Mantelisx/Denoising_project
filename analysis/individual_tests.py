"""Evaluate one saved neural model or classical filter at a time."""

import json
from pathlib import Path

from analysis.experiment_utils import ROOT, SAMPLE_RATE, evaluate_methods, experiment_splits
from steps.denoise_lib.filters import (
    adaptive_line_enhancer, spectral_subtraction, wavelet_threshold, wiener_decision_directed,
)


NEURAL_METHODS = {"cnn_2d", "rnn", "gan"}
FILTER_METHODS = {
    "adaptive_nlms": lambda noisy: adaptive_line_enhancer(noisy, SAMPLE_RATE),
    "wavelet": lambda noisy: wavelet_threshold(noisy, SAMPLE_RATE),
    "wiener": lambda noisy: wiener_decision_directed(noisy, SAMPLE_RATE),
    "spectral_subtraction_mild": lambda noisy: spectral_subtraction(
        noisy, SAMPLE_RATE, p=2, a=1.0, b=0.05
    ),
    "spectral_subtraction_strong": lambda noisy: spectral_subtraction(
        noisy, SAMPLE_RATE, p=2, a=4.0, b=0.01
    ),
}


def load_neural_method(name, checkpoint_mode, test_pairs, *, checkpoint_path=None):
    if name not in NEURAL_METHODS | {"cnn"}:
        raise ValueError(f"Unknown neural method: {name}")
    if checkpoint_mode not in {"quick", "full"}:
        raise ValueError("Checkpoint mode must be 'quick' or 'full'")
    path = (ROOT / "result" / "experiments" / checkpoint_mode / "neural" / f"{name}.pt"
            if checkpoint_path is None else Path(checkpoint_path))
    if not path.is_file():
        if checkpoint_path is None:
            raise FileNotFoundError(
                f"Checkpoint not found: {path}. Run cnns.ipynb with "
                f"RUN_MODE = '{checkpoint_mode}' first."
            )
        raise FileNotFoundError(f"Checkpoint not found: {path}.")

    import torch
    from analysis.neural_models import CNNMask, HOP, N_FFT, RNNMask, enhance

    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if (checkpoint["mode"], checkpoint["sample_rate_hz"], checkpoint["n_fft"], checkpoint["hop"]) != (
        checkpoint_mode, SAMPLE_RATE, N_FFT, HOP
    ):
        raise ValueError(f"Checkpoint configuration does not match the evaluation: {path}")
    training_speakers = {filename.split("_")[0] for filename in checkpoint["training_files"]}
    validation_speakers = {filename.split("_")[0] for filename in checkpoint["validation_files"]}
    if (training_speakers | validation_speakers) & {pair.speaker for pair in test_pairs}:
        raise ValueError(f"Checkpoint training or validation speakers overlap the test set: {path}")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = RNNMask() if name == "rnn" else CNNMask()
    model.load_state_dict(checkpoint["model"])
    model.to(device).eval()
    metadata = {
        "checkpoint": str(path),
        "checkpoint_mode": checkpoint_mode,
        "epochs": checkpoint["epochs"],
        "training_file_count": len(checkpoint["training_files"]),
        "validation_file_count": len(checkpoint["validation_files"]),
    }
    return lambda noisy: enhance(model, noisy, device), metadata


def run_individual(
    method_name, run_mode, checkpoint_mode=None, example_name="p232_001.wav",
    *, quick_train_samples=16,
):
    if method_name not in NEURAL_METHODS | FILTER_METHODS.keys():
        raise ValueError(f"Unknown method: {method_name}")
    _, _, test_pairs = experiment_splits(run_mode, quick_train_samples=quick_train_samples)
    metadata = {"method": method_name}
    output_name = method_name
    if method_name in NEURAL_METHODS:
        if checkpoint_mode is None:
            checkpoint_mode = run_mode
        method, checkpoint_metadata = load_neural_method(method_name, checkpoint_mode, test_pairs)
        metadata.update(checkpoint_metadata)
        if checkpoint_mode != run_mode:
            output_name += f"_checkpoint_{checkpoint_mode}"
    else:
        if checkpoint_mode is not None:
            raise ValueError("Classical filters do not use neural checkpoints")
        method = FILTER_METHODS[method_name]
    output_dir = ROOT / "result" / "experiments" / run_mode / "individual" / output_name
    print(f"Method: {method_name}. Test files: {len(test_pairs)}. Output: {output_dir}")
    if "checkpoint" in metadata:
        print(f"Checkpoint: {metadata['checkpoint']} ({metadata['epochs']} epochs)")
    per_file, summary = evaluate_methods(
        test_pairs, {method_name: method}, output_dir, run_mode,
        example_name, include_noisy=True,
    )
    run_path = output_dir / "run.json"
    run_metadata = json.loads(run_path.read_text(encoding="utf-8"))
    run_metadata.update(metadata)
    run_path.write_text(json.dumps(run_metadata, indent=2), encoding="utf-8")
    return per_file, summary, output_dir
