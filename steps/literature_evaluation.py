"""Evaluate one saved literature-model checkpoint on held-out recordings."""

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
import numpy as np
import torch

from analysis.experiment_utils import SAMPLE_RATE, evaluate_methods, experiment_splits
from analysis.literature_models import MODELS, enhance
from steps.neural_training import positive_int


def load_method(path, test_pairs):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    name = checkpoint["architecture"]
    if name not in MODELS or checkpoint["sample_rate_hz"] != SAMPLE_RATE:
        raise ValueError(f"Unsupported checkpoint configuration: {path}")
    used = checkpoint["training_files"] + checkpoint["validation_files"]
    speakers = {filename.split("_")[0].lower() for filename in used}
    if speakers & {pair.speaker.lower() for pair in test_pairs}:
        raise ValueError("Checkpoint training or validation speakers overlap the test set")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(min(12, torch.get_num_threads()))
    model = MODELS[name]()
    model.load_state_dict(checkpoint["model"])
    model.to(device).eval()
    return name, checkpoint, lambda noisy: enhance(name, model, noisy, device)


def validated_baseline(baseline_path, files):
    baseline = pd.read_csv(baseline_path)
    baseline = baseline[baseline["file"].isin(files)]
    expected_methods = {"noisy", "cnn", "rnn", "gan"}
    if set(baseline["method"]) != expected_methods:
        raise ValueError("Baseline must contain noisy, cnn, rnn and gan scores")
    for method, data in baseline.groupby("method"):
        if set(data["file"]) != files or data["file"].duplicated().any():
            raise ValueError(f"Baseline recordings do not match evaluation for {method}")
    metrics = ["snr_db", "pesq_wb", "stoi", "dnsmos_ovrl", "dnsmos_sig", "dnsmos_bak", "dnsmos_p808"]
    if not np.isfinite(baseline[metrics].to_numpy(dtype=float)).all():
        raise ValueError("Baseline contains non-finite metric values")
    return baseline


def compare_baseline(per_file, baseline_path, output):
    baseline = validated_baseline(baseline_path, set(per_file["file"]))
    combined = pd.concat([baseline, per_file[per_file["method"] != "noisy"]], ignore_index=True)
    metrics = ["snr_db", "pesq_wb", "stoi", "dnsmos_ovrl", "dnsmos_sig", "dnsmos_bak", "dnsmos_p808"]
    if not np.isfinite(combined[metrics].to_numpy(dtype=float)).all():
        raise ValueError("Comparison contains non-finite metric values")
    summary = combined.groupby("method", sort=False)[metrics].mean().reset_index()
    summary.insert(1, "n_files", combined.groupby("method", sort=False).size().to_numpy())
    combined.to_csv(output / "comparison_per_file.csv", index=False)
    summary.to_csv(output / "comparison_summary.csv", index=False)
    summary.to_latex(output / "comparison_summary.tex", index=False, float_format="%.3f")


def write_report_table(summary, name, report_dir):
    labels = {"cnn": "CNN", "rnn": "RNN", "gan": "GAN"}
    if name not in labels:
        raise ValueError(f"No report table configured for model: {name}")
    table = summary.rename(columns={
        "method": "Method", "n_files": "Files", "snr_db": "SNR (dB)",
        "pesq_wb": "PESQ", "stoi": "STOI", "dnsmos_ovrl": "OVRL",
        "dnsmos_sig": "SIG", "dnsmos_bak": "BAK", "dnsmos_p808": "P.808",
    }).copy()
    table["Method"] = table["Method"].replace({
        "noisy": "Noisy", f"literature_{name}": labels[name],
    })
    tabular = table.to_latex(index=False, float_format="%.3f", escape=True)
    content = (
        "\\begin{table}[H]\n"
        " \\centering\n"
        f" \\caption{{Mean test-set scores for the literature-based {labels[name]} "
        "and noisy baseline. OVRL, SIG, BAK and P.808 are DNSMOS predictions.}\n"
        " \\resizebox{\\textwidth}{!}{%\n"
        f"{tabular}"
        " }\n"
        "\\end{table}\n"
    )
    path = report_dir / f"literature_{name}_evaluation.tex"
    path.write_text(content, encoding="utf-8")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--limit", type=positive_int)
    parser.add_argument("--baseline-csv", type=Path,
                        help="Existing per-file metrics CSV for the original models")
    parser.add_argument("--report-table", action="store_true",
                        help="Include the completed full evaluation table in the thesis")
    args = parser.parse_args()
    if args.report_table and args.limit is not None:
        parser.error("--report-table requires a full evaluation without --limit")
    _, _, test_pairs = experiment_splits("full")
    if args.limit is not None:
        if args.limit > len(test_pairs):
            parser.error("--limit exceeds the number of test recordings")
        test_pairs = test_pairs[:args.limit]
    if args.baseline_csv is not None:
        validated_baseline(args.baseline_csv, {pair.name for pair in test_pairs})
    name, checkpoint, method = load_method(args.checkpoint, test_pairs)
    if args.report_table and name not in {"cnn", "rnn", "gan"}:
        parser.error("--report-table supports the literature CNN, RNN and GAN")
    run_name = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid4().hex[:8]
    output = ROOT / "steps_output" / "literature_evaluation" / run_name
    output.mkdir(parents=True, exist_ok=False)
    print(f"Evaluating {name} on {len(test_pairs)} recordings; output: {output}", flush=True)
    per_file, summary = evaluate_methods(
        test_pairs, {f"literature_{name}": method}, output,
        "full" if args.limit is None else "limited", example_name=test_pairs[0].name,
        checkpoint_path=output / "metrics_partial.csv",
    )
    run_path = output / "run.json"
    metadata = json.loads(run_path.read_text(encoding="utf-8"))
    metadata.update({
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        "checkpoint_mode": checkpoint["mode"], "best_epoch": checkpoint["best_epoch"],
        "baseline_csv": str(args.baseline_csv.resolve()) if args.baseline_csv else None,
    })
    run_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    if args.baseline_csv is not None:
        compare_baseline(per_file, args.baseline_csv, output)
    if args.report_table:
        report_path = write_report_table(summary, name, ROOT / "report" / "5_results")
        print(f"Thesis table: {report_path}", flush=True)
    print(f"Finished. Results: {output}", flush=True)


if __name__ == "__main__":
    main()
