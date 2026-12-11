#!/usr/bin/env python3
from __future__ import annotations
import csv, re
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
if not hasattr(np, "Inf"):
    np.Inf = np.inf

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "CycleGAN" / "Models"
LOGS = ROOT / "logs" / "cyclegan_jobs"
OUT = MODELS / "plots"
OUT.mkdir(exist_ok=True)
ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")

def csv_data(path: Path):
    """Read a run's training_log.csv; return (1-based epochs, [(epoch, ckpt_score)] for rows with a score, whether a ckpt_score column exists)."""
    epochs, scores, has_score = [], [], False
    with path.open(newline="") as fh:
        rows = csv.DictReader(fh, delimiter=";")
        has_score = bool(rows.fieldnames and "ckpt_score" in rows.fieldnames)
        for row in rows:
            e = int(row["epoch"]) + 1
            epochs.append(e)
            try:
                scores.append((e, float(row.get("ckpt_score", ""))))
            except (TypeError, ValueError):
                pass
    return epochs, scores, has_score

def run_stdout(run: Path):
    """Find the SLURM stdout file in logs/cyclegan_jobs that mentions this run folder or its config file name (best match), or None."""
    cfg_path = run / "config.yaml"
    cfg = yaml.safe_load(cfg_path.read_text()) if cfg_path.exists() else {}
    cfg_name = Path(str((cfg or {}).get("config_yaml_path", ""))).name
    hits = []
    for path in LOGS.glob("*.out"):
        text = path.read_text(errors="ignore")
        score = (run.name in text) * 3 + (cfg_name and cfg_name in text) * 2
        if score:
            hits.append((score, path))
    return max(hits)[1] if hits else None

def epoch_times(path: Path | None):
    """Parse per-epoch seconds from a Keras progress log (lines ending the 100/100 step bar); empty list if no log."""
    if not path:
        return []
    text = ANSI.sub("", path.read_text(errors="ignore")).replace("\b", "")
    times = []
    for line in re.split(r"[\r\n]+", text):
        if "100/100" not in line or "learning_rate:" not in line:
            continue
        match = re.search(r"100/100.*?([0-9]+)s\s+[0-9.]+[a-z]*s/step - d_a", line)
        if match:
            times.append(int(match.group(1)))
    return times

def polish(ax):
    """Light axis styling: grid, no top/right spines."""
    ax.grid(alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

def draw(run: Path, axes):
    """Plot the checkpoint score and epoch time of one run on two axes; returns (n epochs, n scores, n times, mean epoch seconds)."""
    epochs, scores, has_score = csv_data(run / "training_log.csv")
    times = epoch_times(run_stdout(run))
    if scores:
        x, y = zip(*scores)
        axes[0].plot(x, y, marker=".", lw=1.2)
    else:
        msg = "No ckpt_score values" if has_score else "No ckpt_score column"
        axes[0].text(0.5, 0.5, msg, ha="center", va="center", transform=axes[0].transAxes)
    if times:
        axes[1].plot(range(1, len(times) + 1), times, marker=".", lw=1.2, color="#c24e3a")
        axes[1].axhline(sum(times) / len(times), ls="--", lw=1, color="0.25")
    else:
        axes[1].text(0.5, 0.5, "No epoch times", ha="center", va="center", transform=axes[1].transAxes)
    axes[0].set(title=f"{run.name} score", xlabel="Epoch", ylabel="ckpt_score")
    axes[1].set(title=f"{run.name} epoch time", xlabel="Epoch", ylabel="Seconds")
    for ax in axes:
        polish(ax)
    return len(epochs), len(scores), len(times), (sum(times) / len(times) if times else None)

def main():
    """Plot every run in CycleGAN/Models that has a training_log.csv: one overview figure and one PNG per run, under CycleGAN/Models/plots."""
    runs = sorted(p for p in MODELS.iterdir() if (p / "training_log.csv").exists())
    fig, grid = plt.subplots(len(runs), 2, figsize=(15, 3.5 * len(runs)), constrained_layout=True)
    print("run,csv_epochs,scores,time_epochs,avg_time_s")
    for axes, run in zip(np.atleast_2d(grid), runs):
        n, ns, nt, avg = draw(run, axes)
        one, ax = plt.subplots(2, 1, figsize=(11, 8), constrained_layout=True)
        one.suptitle(f"CycleGAN run {run.name}", fontweight="bold")
        draw(run, ax)
        one.savefig(OUT / f"{run.name}_score_time.png", dpi=160)
        plt.close(one)
        print(f"{run.name},{n},{ns},{nt},{avg:.1f}" if avg else f"{run.name},{n},{ns},{nt},")
    fig.savefig(OUT / "all_runs_score_time.png", dpi=160)
    print(f"wrote {OUT}")

if __name__ == "__main__":
    main()
