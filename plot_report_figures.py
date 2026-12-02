"""从已保存的实验指标生成报告的三张分析图。

在项目根目录运行：python plot_report_figures.py
仅读取 metrics.json，不重新训练或评估模型。
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


RUNS = Path("outputs/runs")
DEST = Path("outputs/report_figures")


def metrics(run: str) -> dict:
    return json.loads((RUNS / run / "metrics.json").read_text(encoding="utf-8"))


def style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.dpi": 220,
    })


def class_gain() -> None:
    baseline = metrics("20261119-102748_baseline")
    final = metrics("20261126-184411_gpu_r18_pre_s42")
    classes = list(baseline["per_class_acc"])
    gain = np.array([
        (final["per_class_acc"][name] - baseline["per_class_acc"][name]) * 100
        for name in classes
    ])
    order = np.argsort(gain)
    names = [classes[i] for i in order]
    values = gain[order]
    colors = ["#b35b39" if name in {"cat", "dog"} else "#346a99" for name in names]

    fig, ax = plt.subplots(figsize=(7.1, 4.1), constrained_layout=True)
    ax.barh(names, values, color=colors)
    ax.set_xlim(0, max(values) + 3.2)
    ax.set_xlabel("Recall gain on official test set (percentage points)")
    ax.set_title("Per-class gain: baseline SmallCNN to final ResNet-18", loc="left", weight="bold")
    for y, value in enumerate(values):
        ax.text(value + 0.2, y, f"+{value:.1f}", va="center", fontsize=9)
    fig.savefig(DEST / "class_recall_gain.png")
    plt.close(fig)


def paired_reflect() -> None:
    pairs = [
        (42, "20261122-163814_abl_ref20", "20261122-174139_abl_pad_reflect"),
        (43, "20261122-184610_abl_ref20_s43", "20261122-190543_abl_pad_reflect_s43"),
        (44, "20261122-192640_abl_ref20_s44", "20261122-194604_abl_pad_reflect_s44"),
    ]
    seeds, base, reflect = [], [], []
    for seed, base_run, reflect_run in pairs:
        seeds.append(seed)
        base.append(metrics(base_run)["best_val_acc"] * 100)
        reflect.append(metrics(reflect_run)["best_val_acc"] * 100)
    base, reflect = np.array(base), np.array(reflect)
    delta = reflect - base

    fig, ax = plt.subplots(figsize=(6.7, 3.5), constrained_layout=True)
    for i in range(len(seeds)):
        ax.plot([base[i], reflect[i]], [i, i], color="#7294ac", lw=2, zorder=1)
        ax.scatter(base[i], i, color="#7d8790", s=70, zorder=2,
                   label="constant padding" if i == 0 else None)
        ax.scatter(reflect[i], i, color="#227f75", s=70, zorder=2,
                   label="reflect padding" if i == 0 else None)
        ax.text(reflect[i] + 0.08, i, f"+{delta[i]:.2f} pp", va="center", fontsize=9)
    ax.set_yticks(range(len(seeds)), [f"seed {seed}" for seed in seeds])
    ax.invert_yaxis()
    ax.set_xlim(min(base) - 0.5, max(reflect) + 1.2)
    ax.set_xlabel("Best validation accuracy (%) | 20 epochs")
    ax.set_title("Reflect padding: paired validation gains", loc="left", weight="bold")
    ax.legend(loc="lower right", frameon=False)
    fig.savefig(DEST / "reflect_paired_validation.png")
    plt.close(fig)


def gpu_tradeoff() -> None:
    cases = [
        ("SmallCNN", "20261126-184005_gpu_smallcnn_s42", "#6f8295", (-38, 12)),
        ("ResNet-18 scratch", "20261126-185213_gpu_r18_scratch_s42", "#346a99", (9, -20)),
        ("ResNet-18 pretrained", "20261126-184411_gpu_r18_pre_s42", "#227f75", (9, 12)),
    ]
    fig, ax = plt.subplots(figsize=(7.0, 4.2), constrained_layout=True)
    for name, run, color, offset in cases:
        row = metrics(run)
        minutes = row["train_time_s"] / 60
        val = row["best_val_acc"] * 100
        ax.scatter(minutes, val, s=140, color=color, edgecolor="white", lw=1, zorder=3)
        ax.annotate(f"{name}\n{val:.2f}% val / {row['epochs_run']} epochs",
                    (minutes, val), xytext=offset, textcoords="offset points",
                    ha="left", va="center", fontsize=9)
    ax.set_xlim(2.6, 10.9)
    ax.set_ylim(89.5, 98)
    ax.set_xlabel("Training time on NVIDIA A10 (minutes)")
    ax.set_ylabel("Best validation accuracy (%)")
    ax.set_title("GPU model recipes: quality and training cost", loc="left", weight="bold")
    ax.text(0.02, 0.02, "Recipes differ in architecture, initialization, LR and epochs.",
            transform=ax.transAxes, fontsize=8, color="#555555")
    fig.savefig(DEST / "gpu_accuracy_time.png")
    plt.close(fig)


def main() -> None:
    DEST.mkdir(parents=True, exist_ok=True)
    style()
    class_gain()
    paired_reflect()
    gpu_tradeoff()
    for path in sorted(DEST.glob("*.png")):
        print(path)


if __name__ == "__main__":
    main()
