"""对 --no-test 训练得到的最佳权重做最终测试评估。"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from src.config import Config
from src.data import build_eval_loaders
from src.engine import evaluate
from src.models import build_model
from src.utils import (
    confusion_matrix,
    per_class_accuracy,
    per_class_precision,
    plot_confusion_matrix,
    plot_misclassified,
    save_json,
    select_misclassified,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="评估已有运行目录的验证集最佳权重")
    parser.add_argument("--run", required=True, type=Path, help="包含 config.json 和 best.pt 的目录")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = parser.parse_args()

    run_dir = args.run
    cfg = Config.from_json(run_dir / "config.json")
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    # best.pt 包含全部参数；加载时无需再次下载 ImageNet 初始化权重。
    model = build_model(replace(cfg, pretrained=False)).to(device)
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device, weights_only=True))
    # 只建测试集 loader：评估不需要训练集，也不需要多进程（省时间、省内存）
    _, test_loader, classes = build_eval_loaders(cfg)

    loss, accuracy, preds, labels, probs, images = evaluate(
        model, test_loader, nn.CrossEntropyLoss(), device, collect=True
    )
    cm = confusion_matrix(preds, labels)
    class_acc = per_class_accuracy(cm)
    class_precision = per_class_precision(cm)
    plot_confusion_matrix(cm, classes, run_dir / "confusion_matrix.png", normalize=True)
    plot_confusion_matrix(cm, classes, run_dir / "confusion_matrix_counts.png", normalize=False)
    np.savetxt(run_dir / "confusion_matrix.csv", cm, fmt="%d", delimiter=",")

    picked = select_misclassified(preds, labels, probs, per_class=2, n=16)
    if picked:
        indices = np.array([index for index, _ in picked])
        confidence = np.array([value for _, value in picked])
        plot_misclassified(
            images[indices], labels[indices], preds[indices], confidence,
            classes, run_dir / "misclassified.png"
        )

    metrics_path = run_dir / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    metrics.update({
        "test_evaluated": True,
        "test_loss": round(float(loss), 4),
        "test_acc": round(float(accuracy), 4),
        "per_class_acc": {name: round(float(value), 4) for name, value in zip(classes, class_acc)},
        "per_class_precision": {
            name: round(float(value), 4) for name, value in zip(classes, class_precision)
        },
        "confusion_matrix": cm.tolist(),
    })
    save_json(metrics, metrics_path)
    print(f"{run_dir.name}: 测试准确率 {accuracy:.4f}，测试 loss {loss:.4f}")


if __name__ == "__main__":
    main()
