"""Compare all finished + evaluated systems. Reads cached results only (never trains / evaluates).

  python compare.py                      # noisy, wiener, cnn, rnn, gan (whatever exists)
  python compare.py --models cnn cnn_wide
Outputs in results/: results.csv/.md/.tex, results_by_snr.csv/.tex, significance.csv/.tex, plots/*.png
"""
import argparse
import itertools
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from utils import ALL_MODELS, DPI, ROOT, SNR_LEVELS, latest_experiment, latex_table, load_splits

TABLE_COLS = [("si_sdr_imp", "SI-SDR impr. (dB)", 2), ("pesq", "PESQ", 3), ("stoi", "STOI", 3),
              ("estoi", "ESTOI", 3), ("dnsmos_sig", "DNSMOS SIG", 2), ("dnsmos_bak", "DNSMOS BAK", 2),
              ("dnsmos_ovrl", "DNSMOS OVRL", 2)]
SIG_METRICS = ["pesq", "si_sdr", "stoi", "estoi", "dnsmos_ovrl"]


def load_systems(out_dir, models):
    """name -> dict(summaries=[DataFrame per seed], files=[per-file DataFrame per seed], logs=[...]).
    A model name (cnn, cnn_tag, or a full dated folder name) means its newest evaluated experiment folder."""
    runs = Path(out_dir)
    found = {}
    for name in ["noisy", "wiener", *models]:
        if name in ("noisy", "wiener"):
            dirs = [runs / "baselines" / name]
        else:
            experiment = latest_experiment(runs, name, "eval/EVAL_DONE")
            dirs = sorted(experiment.glob("seed*")) if experiment else []
            if experiment:
                print(f"{name}: using {experiment.name}")
        dirs = [d for d in dirs if (d / "eval" / "EVAL_DONE").exists()]
        if not dirs:
            print(f"WARNING: no finished evaluation for '{name}', skipping")
            continue
        found[name] = dict(
            summaries=[pd.read_csv(d / "eval" / "summary.csv") for d in dirs],
            files=[pd.read_csv(d / "eval" / "per_file_metrics.csv").set_index("file") for d in dirs],
            logs=[pd.read_csv(d / "train_log.csv") for d in dirs if (d / "train_log.csv").exists()])
    return found


def mean_std(frames):
    d = pd.concat(frames).drop(columns=["system"])
    return d.mean(), (d.std(ddof=1) if len(d) > 1 else d.mean() * np.nan)


def build_results(systems):
    rows = []
    for name, s in systems.items():
        m, sd = mean_std(s["summaries"])
        row = {"system": name, "n_seeds": len(s["summaries"])}
        for c in m.index:
            row[f"{c}_mean"], row[f"{c}_std"] = m[c], sd[c]
        rows.append(row)
    return pd.DataFrame(rows)


def fmt(m, s, nd):
    if pd.isna(m):
        return "-"
    return f"{m:.{nd}f}" if pd.isna(s) else f"{m:.{nd}f} ± {s:.{nd}f}"


def table_rows(res):
    out = []
    for _, r in res.iterrows():
        row = [r.system] + [fmt(r[f"{c}_mean"], r[f"{c}_std"], nd) for c, _, nd in TABLE_COLS]
        row += ["-" if pd.isna(r.get("params_mean")) else f"{r.params_mean / 1e6:.2f}",
                fmt(r.get("inference_rtf_mean"), r.get("inference_rtf_std"), 4),
                "-" if pd.isna(r.get("epoch_time_s_mean")) else f"{r.epoch_time_s_mean:.0f}"]
        out.append(row)
    return out


def write_tables(res, rdir):
    res.to_csv(rdir / "results.csv", index=False)
    header = ["System"] + [h for _, h, _ in TABLE_COLS] + ["Params (M)", "RTF", "s/epoch"]
    rows = table_rows(res)
    md = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    md += ["| " + " | ".join(r) + " |" for r in rows]
    (rdir / "results.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    # bold = best system per quality metric (higher is better for all of them)
    bold = {(int(res[f"{c}_mean"].reset_index(drop=True).idxmax()), j + 1) for j, (c, _, _) in enumerate(TABLE_COLS)
            if res[f"{c}_mean"].notna().any()}
    (rdir / "results.tex").write_text(latex_table(
        header, rows, "Denoising results on the Valentini test set (824 files), mean $\\pm$ std across seeds. "
        "Neural models use the best checkpoint (by validation SI-SDR improvement). Best value per column in bold.",
        "tab:results", bold), encoding="utf-8")


def write_snr_table(files, rdir):
    """results_by_snr.tex / .csv: PESQ, SI-SDR improvement and STOI per input SNR level (seed-averaged)."""
    metrics = [("pesq", "PESQ", 3), ("si_sdr_imp", "SI-SDR impr. (dB)", 2), ("stoi", "STOI", 3)]
    header = ["System", "Input SNR (dB)"] + [h for _, h, _ in metrics]
    rows, flat = [], []
    for name, f in files.items():
        g = f.groupby("input_snr_level")[[m for m, _, _ in metrics]].mean()
        for level in SNR_LEVELS:
            if level in g.index:
                rows.append([name, f"{level}"] + [f"{g.loc[level, m]:.{nd}f}" for m, _, nd in metrics])
                flat.append(dict(system=name, input_snr_level=level, **{m: g.loc[level, m] for m, _, _ in metrics}))
    pd.DataFrame(flat).to_csv(rdir / "results_by_snr.csv", index=False)
    (rdir / "results_by_snr.tex").write_text(latex_table(
        header, rows, "Metrics by input SNR level (mean over test files and seeds).", "tab:results_snr"),
        encoding="utf-8")


def seed_averaged_files(systems):
    """Per-file metrics averaged over seeds, one DataFrame per system."""
    return {n: pd.concat(s["files"]).groupby(level=0).mean(numeric_only=True) for n, s in systems.items()}


def holm(p):
    order = np.argsort(p)
    adj = np.empty(len(p))
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def significance(files, rdir):
    """Paired Wilcoxon signed-rank test on per-file metrics (seed-averaged), Holm-corrected per metric."""
    rows = []
    for metric in SIG_METRICS:
        part = []
        for a, b in itertools.combinations(files, 2):
            x, y = files[a][metric], files[b][metric]
            ok = x.notna() & y.notna()
            x, y = x[ok].values, y[ok].values
            diff = x - y
            p = 1.0 if np.all(diff == 0) else wilcoxon(x, y).pvalue
            part.append(dict(metric=metric, system_a=a, system_b=b, n_files=len(x), mean_a=x.mean(), mean_b=y.mean(),
                             mean_diff=diff.mean(), p_value=p))
        adj = holm(np.array([r["p_value"] for r in part]))
        for r, q in zip(part, adj):
            r["p_holm"] = q
        rows += part
    sig = pd.DataFrame(rows)
    sig.to_csv(rdir / "significance.csv", index=False)
    pfmt = lambda p: "$<$0.001" if p < 0.001 else f"{p:.3f}"
    (rdir / "significance.tex").write_text(latex_table(
        ["Metric", "System A", "System B", "Mean diff (A-B)", "p (Holm)"],
        [[r.metric, r.system_a, r.system_b, f"{r.mean_diff:+.3f}", pfmt(r.p_holm)] for r in sig.itertuples()],
        "Paired Wilcoxon signed-rank tests on per-file metrics (Holm-corrected within each metric).",
        "tab:significance"), encoding="utf-8")


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def plot_training(systems, pdir):
    cols = [("train_loss", "train L1 loss"), ("val_loss", "val L1 loss"),
            ("val_sisdr_improvement", "val SI-SDR improvement (dB)"), ("val_pesq", "val PESQ (50 files)")]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for name, s in systems.items():
        if not s["logs"]:
            continue
        n = min(len(l) for l in s["logs"])
        x = np.arange(1, n + 1)
        for ax, (c, t) in zip(axes.ravel(), cols):
            v = np.stack([l[c].values[:n] for l in s["logs"]])
            ax.plot(x, v.mean(0), label=f"{name} (n={len(v)})")
            if len(v) > 1:
                sd = v.std(0, ddof=1)
                ax.fill_between(x, v.mean(0) - sd, v.mean(0) + sd, alpha=0.2)
            ax.set(xlabel="epoch", title=t)
    axes[0, 0].legend()
    save(fig, pdir / "training_curves.png")


def plot_bars(res, pdir):
    metrics = [("si_sdr_imp", "SI-SDR improvement (dB)"), ("pesq", "PESQ"), ("stoi", "STOI"), ("estoi", "ESTOI"),
               ("dnsmos_sig", "DNSMOS SIG"), ("dnsmos_bak", "DNSMOS BAK"), ("dnsmos_ovrl", "DNSMOS OVRL"),
               ("snr_db", "SNR (dB)")]
    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    for ax, (m, title) in zip(axes.ravel(), metrics):
        ax.bar(res.system, res[f"{m}_mean"], yerr=res[f"{m}_std"].fillna(0), capsize=4,
               color=plt.cm.tab10.colors[:len(res)])
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=45)
    fig.suptitle("Mean ± std across seeds (no error bar: single seed or deterministic baseline)")
    save(fig, pdir / "bar_metrics.png")


def plot_box(files, pdir):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, (m, t) in zip(axes, (("pesq", "PESQ (per file)"), ("si_sdr", "SI-SDR (dB, per file)"))):
        ax.boxplot([f[m].dropna().values for f in files.values()], tick_labels=list(files), showfliers=False)
        ax.set_title(t)
    save(fig, pdir / "boxplot_pesq_sisdr.png")


def plot_by_snr(files, pdir):
    metrics = [("pesq", "PESQ"), ("si_sdr_imp", "SI-SDR improvement (dB)"), ("stoi", "STOI"),
               ("dnsmos_ovrl", "DNSMOS OVRL")]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for ax, (m, t) in zip(axes.ravel(), metrics):
        for name, f in files.items():
            g = f.groupby("input_snr_level")[m].mean().reindex(SNR_LEVELS)
            ax.plot(SNR_LEVELS, g.values, marker="o", label=name)
        ax.set(xlabel="input SNR level (dB)", title=t, xticks=SNR_LEVELS)
    axes[0, 0].legend()
    save(fig, pdir / "metrics_vs_snr.png")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--out_dir", default=str(ROOT / "runs"))
    p.add_argument("--results_dir", default=str(ROOT / "results"))
    p.add_argument("--models", nargs="+", default=list(ALL_MODELS), help="run folder names, e.g. cnn rnn rnn_v2 gan cnn_wide")
    args = p.parse_args()
    systems = load_systems(args.out_dir, args.models)
    if not systems:
        raise SystemExit("Nothing evaluated yet - run: python evaluate.py --model cnn")
    rdir = Path(args.results_dir)
    pdir = rdir / "plots"
    pdir.mkdir(parents=True, exist_ok=True)
    res = build_results(systems)
    write_tables(res, rdir)
    files = seed_averaged_files(systems)
    write_snr_table(files, rdir)
    if len(files) > 1:
        significance(files, rdir)
    plot_training(systems, pdir)
    plot_bars(res, pdir)
    plot_box(files, pdir)
    plot_by_snr(files, pdir)
    from spectrograms import show_spectrograms  # same 10 example files for every system
    for example in load_splits()["example_files"]:
        name = example.replace(".wav", "")
        plt.close(show_spectrograms(name, [m for m in systems if m != "noisy"], rdir / "spectrograms" / f"{name}.png",
                                    runs=Path(args.out_dir)))
    print(f"Compared {list(systems)} -> {rdir}")
    print((rdir / "results.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
