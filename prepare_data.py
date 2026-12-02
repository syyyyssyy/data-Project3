"""下载并自检 CIFAR-10 数据集。

只需跑一次：数据会缓存到 data/ 目录（约 170MB），之后训练脚本直接复用。
脚本会先检查本地是否已有数据，没有才下载，并且优先走速度快的镜像源。
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from src.config import Config
from src.data import build_aug_preview, build_datasets, build_transform
from src.utils import plot_augmented_grid


def main() -> None:
    p = argparse.ArgumentParser(description="下载并自检 CIFAR-10")
    p.add_argument("--plot-aug", action="store_true", help="额外导出一张数据增强示意图")
    args = p.parse_args()

    cfg = Config()
    train_ds, val_ds, test_ds, classes = build_datasets(cfg)

    print(f"训练集: {len(train_ds)} 张 | 验证集: {len(val_ds)} 张 | 测试集: {len(test_ds)} 张")
    print(f"类别 ({len(classes)}): {classes}")

    img, label = train_ds[0]
    print(f"单张图像: shape={tuple(img.shape)} dtype={img.dtype} label={label}({classes[label]})")
    print(f"归一化后取值范围: [{img.min():.3f}, {img.max():.3f}]  应在 [-2.5, 2.5] 附近")

    # 抽样统计各类别数量，确认切分后仍然均衡
    labels = np.array([train_ds[i][1] for i in range(0, len(train_ds), 97)])
    counts = np.bincount(labels, minlength=len(classes))
    print("训练集（每 97 张抽 1 张）每类数量:", dict(zip(classes, counts.tolist())))

    print("\n训练集 transform:\n" + str(build_transform(cfg.aug, train=True)))
    print("\n测试集 transform:\n" + str(build_transform(cfg.aug, train=False)))

    if args.plot_aug:
        out = Path("outputs") / "aug_examples.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        plot_augmented_grid(build_aug_preview(cfg), out, n=8)
        print(f"\n数据增强示意图已保存: {out}")

    print("\n数据准备完成，可以开始训练：python train.py --tag baseline")


if __name__ == "__main__":
    main()
