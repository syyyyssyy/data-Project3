"""在**干净（不含增强）**的数据上重新评估已训练模型。

为什么需要它：
训练日志里的 train_acc 是在「训练集 + 随机增强」上算出来的，而不同实验的
增强强度不同，所以不同实验的 train_acc 之间不可直接比较——增强越强，
train_acc 被压低得越多。要比较过拟合程度，必须在同一套干净数据上评估：
    干净训练集准确率  vs  验证集准确率   ->  才是可比的过拟合指标

用法：
    python eval_clean.py                                  # 评估 outputs/runs 下所有实验
    python eval_clean.py --runs outputs/runs/xxx_abl_ref20
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets

from src.config import Config
from src.data import build_transform, split_indices
from src.engine import evaluate
from src.models import build_model


def clean_loaders(cfg: Config, batch_size: int = 512):
    """构造「无增强」的训练/验证/测试集，划分方式与训练时完全一致。"""
    eval_tf = build_transform("none", train=False)
    full = datasets.CIFAR10(root=cfg.data_dir, train=True, download=True, transform=eval_tf)
    test = datasets.CIFAR10(root=cfg.data_dir, train=False, download=True, transform=eval_tf)

    train_idx, val_idx = split_indices(len(full), cfg.val_ratio, cfg.seed)
    train_ds = Subset(full, train_idx.tolist())
    val_ds = Subset(full, val_idx.tolist())

    kw = dict(batch_size=batch_size, shuffle=False, num_workers=0)
    return (
        DataLoader(train_ds, **kw),
        DataLoader(val_ds, **kw),
        DataLoader(test, **kw),
    )


def eval_run(run_dir: Path, device: torch.device) -> dict:
    cfg = Config.from_json(run_dir / "config.json")
    model = build_model(cfg).to(device)
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device))
    model.eval()

    train_loader, val_loader, test_loader = clean_loaders(cfg)
    criterion = nn.CrossEntropyLoss()
    _, train_acc = evaluate(model, train_loader, criterion, device)
    _, val_acc = evaluate(model, val_loader, criterion, device)
    _, test_acc = evaluate(model, test_loader, criterion, device)

    return {
        "run": run_dir.name,
        "tag": cfg.tag,
        "clean_train_acc": round(train_acc, 4),
        "val_acc": round(val_acc, 4),
        "test_acc": round(test_acc, 4),
        # 真正的过拟合指标：在同一套干净数据上比较
        "gap_train_minus_val": round(train_acc - val_acc, 4),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="在干净数据上评估模型")
    p.add_argument("--runs", nargs="*", default=None, help="实验目录，默认评估全部")
    p.add_argument("--device", default="cpu")
    args = p.parse_args()

    device = torch.device(args.device)
    if args.runs:
        run_dirs = [Path(r) for r in args.runs]
    else:
        run_dirs = sorted(
            d for d in Path("outputs/runs").iterdir() if (d / "best.pt").exists()
        )

    rows = []
    for d in run_dirs:
        if not (d / "best.pt").exists():
            print(f"跳过（没有 best.pt）: {d}")
            continue
        row = eval_run(d, device)
        rows.append(row)
        print(
            f"{row['tag']:<18} 干净训练集 {row['clean_train_acc']:.4f} | "
            f"验证 {row['val_acc']:.4f} | 测试 {row['test_acc']:.4f} | "
            f"差距 {row['gap_train_minus_val']:+.4f}",
            flush=True,
        )

    out = Path("docs/干净数据评估.csv")
    if rows:
        # 按 tag 合并已有结果，避免只评估一部分时把整张表覆盖掉
        merged: dict[str, dict] = {}
        if out.exists():
            import csv as _csv

            for old in _csv.DictReader(out.open(encoding="utf-8")):
                merged[old["tag"]] = old
        merged.update({r["tag"]: r for r in rows})

        import csv

        with out.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            for tag in sorted(merged):
                w.writerow(merged[tag])
        print(f"\n已写入 {out}（共 {len(merged)} 个实验）")


if __name__ == "__main__":
    main()
