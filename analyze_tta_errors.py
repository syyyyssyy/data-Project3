"""复核已有权重的普通/TTA 逐类召回率与混淆矩阵。

示例：python analyze_tta_errors.py --run outputs/runs/20261126-184411_gpu_r18_pre_s42 --data-dir ../data
数据目录可在提交包外；只读数据与权重，输出到运行目录的 tta_error_analysis.json。
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import torch

from src.config import Config
from src.data import build_eval_loaders
from src.models import build_model


def main() -> None:
    parser = argparse.ArgumentParser(description="逐类比较普通推理与水平翻转 TTA")
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()

    run = args.run
    cfg = Config.from_json(run / "config.json")
    if args.data_dir is not None:
        cfg = replace(cfg, data_dir=str(args.data_dir))
    device = torch.device(args.device)
    model = build_model(replace(cfg, pretrained=False)).to(device)
    model.load_state_dict(torch.load(run / "best.pt", map_location=device, weights_only=True))
    model.eval()
    _, loader, classes = build_eval_loaders(cfg, num_workers=0)

    plain = torch.zeros((10, 10), dtype=torch.long)
    tta = torch.zeros((10, 10), dtype=torch.long)
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            normal_probs = torch.softmax(model(images), dim=1).cpu()
            flipped_probs = torch.softmax(model(torch.flip(images, dims=(3,))), dim=1).cpu()
            for matrix, predictions in (
                (plain, normal_probs.argmax(1)),
                (tta, ((normal_probs + flipped_probs) / 2).argmax(1)),
            ):
                for actual, predicted in zip(labels.tolist(), predictions.tolist()):
                    matrix[actual, predicted] += 1

    totals = plain.sum(1)
    assert torch.equal(totals, tta.sum(1)) and totals.sum().item() == 10000
    plain_acc = plain.diag().sum().item() / 10000
    tta_acc = tta.diag().sum().item() / 10000
    saved = json.loads((run / "tta_metrics.json").read_text(encoding="utf-8"))
    if abs(plain_acc - saved["plain_test_acc"]) > 1e-8 or abs(tta_acc - saved["tta_test_acc"]) > 1e-8:
        raise RuntimeError("复算结果与已有 tta_metrics.json 不一致")

    recall_plain = plain.diag().float() / totals
    recall_tta = tta.diag().float() / totals
    result = {
        "run": run.name,
        "split": "official_test",
        "plain_test_acc": plain_acc,
        "tta_test_acc": tta_acc,
        "classes": classes,
        "per_class_recall_plain": {name: round(float(value), 4) for name, value in zip(classes, recall_plain)},
        "per_class_recall_tta": {name: round(float(value), 4) for name, value in zip(classes, recall_tta)},
        "confusion_matrix_plain": plain.tolist(),
        "confusion_matrix_tta": tta.tolist(),
    }
    target = run / "tta_error_analysis.json"
    target.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    cat, dog = classes.index("cat"), classes.index("dog")
    print(f"ordinary {plain_acc:.4%}; TTA {tta_acc:.4%}")
    print(f"cat recall: {recall_plain[cat]:.4%} -> {recall_tta[cat]:.4%}")
    print(f"dog recall: {recall_plain[dog]:.4%} -> {recall_tta[dog]:.4%}")
    print(f"cat -> dog: {plain[cat, dog]} -> {tta[cat, dog]}")
    print(f"dog -> cat: {plain[dog, cat]} -> {tta[dog, cat]}")
    print(target)


if __name__ == "__main__":
    main()
