"""通用工具：随机种子、指标统计、各种可视化。"""

from __future__ import annotations

import csv
import json
import random
import time
from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")  # 服务器/无界面环境下必须用非交互后端
import matplotlib.pyplot as plt  # noqa: E402

from .config import CIFAR10_MEAN, CIFAR10_STD  # noqa: E402


def set_seed(seed: int) -> None:
    """固定所有随机源，保证可复现。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class Timer:
    def __init__(self):
        self.t0 = time.time()

    def elapsed(self) -> float:
        return time.time() - self.t0

    def __str__(self) -> str:
        s = self.elapsed()
        return f"{int(s // 60)}m{s % 60:04.1f}s"


# ----------------------------- 指标 -----------------------------
def confusion_matrix(preds: np.ndarray, labels: np.ndarray, num_classes: int = 10) -> np.ndarray:
    """行是真实类别、列是预测类别的混淆矩阵（不依赖 sklearn）。"""
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(cm, (labels, preds), 1)
    return cm


def per_class_accuracy(cm: np.ndarray) -> np.ndarray:
    """每一类的召回率（该类正确数 / 该类总数）。"""
    total = cm.sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        acc = np.where(total > 0, cm.diagonal() / np.maximum(total, 1), 0.0)
    return acc


def per_class_precision(cm: np.ndarray) -> np.ndarray:
    total = cm.sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(total > 0, cm.diagonal() / np.maximum(total, 1), 0.0)


# ----------------------------- 可视化 -----------------------------
def _denormalize(t: torch.Tensor) -> np.ndarray:
    """反归一化到 [0,1]，用于显示原图。t 形状 (3,H,W)。"""
    mean = torch.tensor(CIFAR10_MEAN).view(3, 1, 1)
    std = torch.tensor(CIFAR10_STD).view(3, 1, 1)
    return (t * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()


def plot_curves(history: dict, path: str | Path) -> None:
    """loss / accuracy 双曲线，训练集和验证集画在同一张图里对比。"""
    ep = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    axes[0].plot(ep, history["train_loss"], "o-", label="train", ms=3)
    axes[0].plot(ep, history["val_loss"], "s-", label="val", ms=3)
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("loss")
    axes[0].set_title("Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(ep, history["train_acc"], "o-", label="train", ms=3)
    axes[1].plot(ep, history["val_acc"], "s-", label="val", ms=3)
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("accuracy")
    axes[1].set_title("Accuracy")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_confusion_matrix(cm: np.ndarray, classes, path: str | Path, normalize: bool = True) -> None:
    """混淆矩阵热力图；normalize=True 时按行归一化，更容易看出哪几类互相混淆。"""
    m = cm.astype(np.float64)
    if normalize:
        m = m / np.maximum(m.sum(axis=1, keepdims=True), 1)

    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    im = ax.imshow(m, cmap="Blues", vmin=0, vmax=1 if normalize else None)
    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=45, ha="right")
    ax.set_yticklabels(classes)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title("Confusion matrix" + (" (row-normalized)" if normalize else ""))

    thresh = m.max() / 2
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            ax.text(
                j, i, f"{m[i, j]:.2f}" if normalize else f"{int(m[i, j])}",
                ha="center", va="center", fontsize=7,
                color="white" if m[i, j] > thresh else "black",
            )
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def select_misclassified(preds, labels, probs, per_class: int = 2, n: int = 16):
    """挑出用于误差分析的误分类样本。

    单纯按置信度排序会挑出一堆同一类的错例（比如全是 airplane→ship），
    对分析没帮助。这里限制每个真实类别最多取 per_class 张，兼顾「错得自信」和多样性。
    返回 [(样本下标, 置信度), ...]。
    """
    wrong = np.where(preds != labels)[0]
    if len(wrong) == 0:
        return []
    conf = probs[wrong, preds[wrong]]
    order = np.argsort(-conf)  # 置信度从高到低

    picked, used = [], {}
    for k in order:
        i = int(wrong[k])
        t = int(labels[i])
        if used.get(t, 0) >= per_class:
            continue
        used[t] = used.get(t, 0) + 1
        picked.append((i, float(conf[k])))
        if len(picked) >= n:
            break
    return picked


def plot_misclassified(images, true_labels, pred_labels, probs, classes, path: str | Path, n: int = 16):
    """把分错的样本画出来，并在标题里标上「真实 / 预测 / 置信度」，供报告做误差分析。"""
    n = min(n, len(images))
    if n == 0:
        return
    cols = 4
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.4, rows * 2.7))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.axis("off")
    for i in range(n):
        axes[i].imshow(_denormalize(images[i]))
        axes[i].set_title(
            f"T:{classes[true_labels[i]]}\nP:{classes[pred_labels[i]]} {probs[i]:.2f}", fontsize=8
        )
    fig.suptitle("Misclassified samples (T=true, P=predicted)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_augmented_grid(rows, path: str | Path, n: int = 8, seed: int = 0):
    """同一张图在不同增强策略下的对比，用来在报告里说清每一档到底改了什么。

    rows 是 [(行标签, dataset), ...]，各 dataset 必须下标一一对应
    （见 data.build_aug_preview）。默认三行：original / basic / strong。
    """
    rng = random.Random(seed)
    n_rows = len(rows)
    fig, axes = plt.subplots(n_rows, n, figsize=(n * 1.6, n_rows * 2.0))
    axes = np.atleast_2d(axes)
    for col in range(n):
        idx = rng.randrange(len(rows[0][1]))
        for r, (label, ds) in enumerate(rows):
            axes[r, col].imshow(_denormalize(ds[idx][0]))
            axes[r, col].axis("off")
            if col == 0:
                axes[r, col].set_ylabel(label, fontsize=9)
    for r, (label, _ds) in enumerate(rows):
        fig.text(0.005, 1 - (r + 0.5) / n_rows, label, rotation=90, va="center", fontsize=9)
    fig.suptitle(
        "Augmentation preview: same images, different strategies\n"
        "basic = random crop (translate ±4px) + hflip;  strong = + color jitter + random erasing",
        fontsize=10,
    )
    fig.tight_layout(rect=(0.03, 0, 1, 0.92))
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ----------------------------- 落盘 -----------------------------
def save_history_csv(history: dict, path: str | Path) -> None:
    path = Path(path)
    keys = list(history.keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["epoch"] + keys)
        for i in range(len(history[keys[0]])):
            w.writerow([i + 1] + [history[k][i] for k in keys])


def save_json(obj: dict, path: str | Path) -> None:
    path = Path(path)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
