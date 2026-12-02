"""训练入口。

用法示例：
    python train.py --tag baseline
    python train.py --tag smoke --epochs 1 --max-train-batches 20 --max-val-batches 10
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from src.config import Config
from src.data import build_loaders
from src.engine import evaluate, fit
from src.models import build_model, count_parameters
from src.utils import (
    Timer,
    confusion_matrix,
    per_class_accuracy,
    per_class_precision,
    plot_confusion_matrix,
    plot_curves,
    plot_misclassified,
    save_json,
    select_misclassified,
    set_seed,
)
import torch.nn as nn


def parse_args() -> Config:
    """命令行参数只暴露最常改的项，其余走 Config 默认值。"""
    p = argparse.ArgumentParser(description="CIFAR-10 图像分类训练脚本")
    p.add_argument("--tag", default="baseline", help="实验名，用于命名输出目录")
    p.add_argument("--arch", default="smallcnn", choices=["smallcnn", "resnet18"])
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=5e-4)
    p.add_argument("--optimizer", default="adamw", choices=["adamw", "sgd"])
    p.add_argument("--scheduler", default="cosine", choices=["none", "cosine", "step"])
    p.add_argument("--aug", default="basic", choices=["none", "basic", "strong"])
    p.add_argument("--pad-mode", default="constant", choices=["constant", "reflect"],
                   help="随机裁剪的填充方式，constant 会补黑边")
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--label-smoothing", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-threads", type=int, default=0, help="CPU 线程数，0=torch 默认")
    p.add_argument("--num-workers", type=int, default=0,
                   help="DataLoader 进程数。GPU 上建议 4~8，否则数据加载会饿死 GPU；CPU 上建议 0")
    p.add_argument("--val-ratio", type=float, default=0.1)
    p.add_argument("--pretrained", action="store_true", help="arch=resnet18 时加载 ImageNet 权重")
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--max-train-batches", type=int, default=0)
    p.add_argument("--max-val-batches", type=int, default=0)
    p.add_argument("--out-root", default="outputs")
    p.add_argument("--no-test", action="store_true",
                   help="跳过测试集评估。调参/搜索阶段必须加，避免测试集参与选型")
    args = p.parse_args()

    cfg = Config(
        tag=args.tag,
        arch=args.arch,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        optimizer=args.optimizer,
        scheduler=args.scheduler,
        aug=args.aug,
        pad_mode=args.pad_mode,
        dropout=args.dropout,
        label_smoothing=args.label_smoothing,
        seed=args.seed,
        num_threads=args.num_threads,
        num_workers=args.num_workers,
        val_ratio=args.val_ratio,
        pretrained=args.pretrained,
        device=args.device,
        max_train_batches=args.max_train_batches,
        max_val_batches=args.max_val_batches,
        no_test=args.no_test,
        out_root=args.out_root,
    )
    return cfg


def pick_device(cfg: Config) -> torch.device:
    if cfg.device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(cfg.device)


def main() -> None:
    cfg = parse_args()
    set_seed(cfg.seed)
    if cfg.num_threads > 0:
        torch.set_num_threads(cfg.num_threads)
    timer = Timer()

    device = pick_device(cfg)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    run_dir = Path(cfg.out_root) / "runs" / f"{stamp}_{cfg.tag}"
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg.to_json(run_dir / "config.json")

    print(f"设备: {device}   线程数: {torch.get_num_threads()}")
    print(f"输出目录: {run_dir}")

    # ---------- 数据 ----------
    train_loader, val_loader, test_loader, classes = build_loaders(cfg)
    print(
        f"训练集 {len(train_loader.dataset)} 张 | 验证集 {len(val_loader.dataset)} 张 | "
        f"测试集 {len(test_loader.dataset)} 张 | 类别 {classes}"
    )
    save_json({"classes": classes}, run_dir / "classes.json")

    # ---------- 模型 ----------
    model = build_model(cfg).to(device)
    print(f"模型: {cfg.arch}  可训练参数: {count_parameters(model)/1e6:.3f} M")

    # ---------- 训练 ----------
    history = fit(cfg, model, train_loader, val_loader, device, run_dir)
    plot_curves(history, run_dir / "curves.png")
    print(f"训练结束，最优验证准确率 {history['best_val_acc']:.4f}（第 {history['best_epoch']} 轮）")

    # ---------- 测试集评估：只评一次，用验证集选出的最优权重 ----------
    criterion = nn.CrossEntropyLoss()
    if cfg.no_test:
        # 调参/搜索阶段：只记录验证集结果，完全不碰测试集，避免测试集参与选型
        metrics = {
            "tag": cfg.tag,
            "arch": cfg.arch,
            "test_evaluated": False,
            "best_val_acc": round(float(history["best_val_acc"]), 4),
            "best_epoch": int(history["best_epoch"]),
            "epochs_run": len(history["train_loss"]),
            "num_params_m": round(count_parameters(model) / 1e6, 3),
            "train_time_s": round(timer.elapsed(), 1),
            "config": vars(cfg) | {"channels": list(cfg.channels)},
        }
        save_json(metrics, run_dir / "metrics.json")
        print("\n[--no-test] 已跳过测试集评估，只记录验证集结果。")
        print(f"最优验证准确率 {history['best_val_acc']:.4f}  |  总耗时 {timer}")
        print(f"结果已保存到 {run_dir}")
        return

    test_loss, test_acc, preds, labels, probs, images = evaluate(
        model, test_loader, criterion, device, collect=True
    )
    cm = confusion_matrix(preds, labels)
    cls_acc = per_class_accuracy(cm)
    cls_prec = per_class_precision(cm)

    plot_confusion_matrix(cm, classes, run_dir / "confusion_matrix.png", normalize=True)
    plot_confusion_matrix(cm, classes, run_dir / "confusion_matrix_counts.png", normalize=False)

    # 误分类样本：每类最多取 2 张，且优先取「错得很自信」的样本，供报告做误差分析
    picked = select_misclassified(preds, labels, probs, per_class=2, n=16)
    if picked:
        idx = np.array([i for i, _ in picked])
        conf = np.array([c for _, c in picked])
        plot_misclassified(
            images[idx], labels[idx], preds[idx], conf, classes, run_dir / "misclassified.png"
        )

    metrics = {
        "tag": cfg.tag,
        "arch": cfg.arch,
        "test_loss": round(float(test_loss), 4),
        "test_acc": round(float(test_acc), 4),
        "best_val_acc": round(float(history["best_val_acc"]), 4),
        "best_epoch": int(history["best_epoch"]),
        "epochs_run": len(history["train_loss"]),
        "num_params_m": round(count_parameters(model) / 1e6, 3),
        "per_class_acc": {c: round(float(a), 4) for c, a in zip(classes, cls_acc)},
        "per_class_precision": {c: round(float(a), 4) for c, a in zip(classes, cls_prec)},
        "confusion_matrix": cm.tolist(),
        "train_time_s": round(timer.elapsed(), 1),
        "config": vars(cfg) | {"channels": list(cfg.channels)},
    }
    save_json(metrics, run_dir / "metrics.json")
    np.savetxt(run_dir / "confusion_matrix.csv", cm, fmt="%d", delimiter=",")

    print(f"\n===== 测试集结果 =====")
    print(f"测试准确率: {test_acc:.4f}   测试 loss: {test_loss:.4f}")
    print("每类准确率:")
    for c, a in zip(classes, cls_acc):
        print(f"  {c:<10s} {a:.4f}")
    print(f"\n总耗时 {timer}")
    print(f"结果已保存到 {run_dir}")


if __name__ == "__main__":
    main()
