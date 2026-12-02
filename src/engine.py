"""训练 / 评估循环。"""

from __future__ import annotations

import copy
import time
from pathlib import Path
from typing import Dict, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .utils import save_history_csv


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    max_batches: int = 0,
) -> Tuple[float, float]:
    """跑一个 epoch，返回 (平均 loss, 准确率)。"""
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for i, (images, labels) in enumerate(loader):
        if max_batches and i >= max_batches:
            break
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * labels.size(0)
        correct += (logits.argmax(1) == labels).sum().item()
        total += labels.size(0)
    return total_loss / max(total, 1), correct / max(total, 1)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    max_batches: int = 0,
    collect: bool = False,
):
    """评估。collect=True 时额外返回预测、标签和概率，用于混淆矩阵和误差分析。"""
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_preds, all_labels, all_probs, all_images = [], [], [], []

    for i, (images, labels) in enumerate(loader):
        if max_batches and i >= max_batches:
            break
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        loss = criterion(logits, labels)

        total_loss += loss.item() * labels.size(0)
        preds = logits.argmax(1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

        if collect:
            all_preds.append(preds.cpu())
            all_labels.append(labels.cpu())
            all_probs.append(torch.softmax(logits, dim=1).cpu())
            all_images.append(images.cpu())

    acc = correct / max(total, 1)
    if not collect:
        return total_loss / max(total, 1), acc

    return (
        total_loss / max(total, 1),
        acc,
        torch.cat(all_preds).numpy(),
        torch.cat(all_labels).numpy(),
        torch.cat(all_probs).numpy(),
        torch.cat(all_images),
    )


def build_optimizer(cfg, model: nn.Module) -> torch.optim.Optimizer:
    if cfg.optimizer == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    if cfg.optimizer == "sgd":
        return torch.optim.SGD(
            model.parameters(), lr=cfg.lr, momentum=0.9, weight_decay=cfg.weight_decay, nesterov=True
        )
    raise ValueError(f"未知优化器: {cfg.optimizer}")


def build_scheduler(cfg, optimizer):
    """支持「warmup + 余弦退火」，这是提升方向里明确提到的训练技巧。"""
    if cfg.scheduler == "none":
        return None

    total = max(cfg.epochs, 1)
    warmup = min(cfg.warmup_epochs, total - 1)
    if cfg.scheduler == "cosine":
        main = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(total - warmup, 1))
    elif cfg.scheduler == "step":
        main = torch.optim.lr_scheduler.StepLR(optimizer, step_size=max(total // 3, 1), gamma=0.1)
    else:
        raise ValueError(f"未知调度器: {cfg.scheduler}")

    if warmup <= 0:
        return main

    warm = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup
    )
    return torch.optim.lr_scheduler.SequentialLR(
        optimizer, schedulers=[warm, main], milestones=[warmup]
    )


def fit(cfg, model, train_loader, val_loader, device, run_dir: str | Path) -> Dict:
    """完整训练流程：逐轮训练 + 验证 + 记录 + 早停 + 保存最优权重。"""
    run_dir = Path(run_dir)
    criterion = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    optimizer = build_optimizer(cfg, model)
    scheduler = build_scheduler(cfg, optimizer)

    history = {
        "train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "lr": [], "epoch_time_s": [],
    }
    best_acc, best_epoch, best_state = 0.0, 0, None

    for epoch in range(1, cfg.epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device, cfg.max_train_batches
        )
        va_loss, va_acc = evaluate(
            model, val_loader, criterion, device, cfg.max_val_batches, collect=False
        )
        dt = time.time() - t0
        lr_now = optimizer.param_groups[0]["lr"]
        if scheduler is not None:
            scheduler.step()

        history["train_loss"].append(tr_loss)
        history["train_acc"].append(tr_acc)
        history["val_loss"].append(va_loss)
        history["val_acc"].append(va_acc)
        history["lr"].append(lr_now)
        history["epoch_time_s"].append(round(dt, 1))

        flag = ""
        if va_acc > best_acc:
            best_acc, best_epoch = va_acc, epoch
            best_state = copy.deepcopy(model.state_dict())
            torch.save(best_state, run_dir / "best.pt")
            flag = "  *best"

        print(
            f"[{epoch:3d}/{cfg.epochs}] lr={lr_now:.2e} "
            f"train {tr_loss:.4f}/{tr_acc:.4f}  val {va_loss:.4f}/{va_acc:.4f}  "
            f"{dt:.1f}s{flag}",
            flush=True,
        )
        # 每轮都落盘，中途断电也不至于全白跑
        save_history_csv(history, run_dir / "history.csv")

        if cfg.early_stop_patience and epoch - best_epoch >= cfg.early_stop_patience:
            print(f"早停：验证准确率 {cfg.early_stop_patience} 轮没有提升，停在第 {epoch} 轮。")
            break

    history["best_val_acc"] = best_acc
    history["best_epoch"] = best_epoch
    if best_state is not None:
        model.load_state_dict(best_state)
    return history
