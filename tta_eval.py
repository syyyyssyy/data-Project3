"""测试时增强（TTA）：对同一张图做水平翻转，把两次的预测概率平均。

为什么翻转是标签保持的：CIFAR-10 的 10 个类别（飞机、汽车、鸟、猫……）翻转后
语义不变，而训练时的 RandomHorizontalFlip 已经教会模型翻转不变性，
所以推理时把这个不变性利用起来是自洽的。

TTA 没有需要挑的超参（只有「翻不翻转」这一种固定做法），因此不构成
"在测试集上选择方案"，可以直接报告。

用法：
    python tta_eval.py                          # 评估 outputs/runs 下最新一次实验
    python tta_eval.py --run outputs/runs/xxx --split both
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import torch
import torch.nn as nn

from src.config import Config
from src.data import build_eval_loaders
from src.models import build_model


@torch.no_grad()
def predict_probs(model, loader, device, tta: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """返回 (概率, 标签)。tta=True 时把原图和翻转图的概率平均。"""
    model.eval()
    probs, labels = [], []
    for images, ys in loader:
        images = images.to(device)
        p = torch.softmax(model(images), dim=1)
        if tta:
            p = (p + torch.softmax(model(torch.flip(images, dims=[3])), dim=1)) / 2
        probs.append(p.cpu())
        labels.append(ys)
    return torch.cat(probs), torch.cat(labels)


def acc(probs: torch.Tensor, labels: torch.Tensor) -> float:
    return (probs.argmax(1) == labels).float().mean().item()


def main() -> None:
    p = argparse.ArgumentParser(description="TTA（水平翻转平均）评估")
    p.add_argument("--run", default=None, help="实验目录，默认取最新一次")
    p.add_argument("--device", default="cpu")
    args = p.parse_args()

    run_dir = Path(args.run) if args.run else sorted(
        d for d in Path("outputs/runs").iterdir() if (d / "best.pt").exists()
    )[-1]
    cfg = Config.from_json(run_dir / "config.json")
    device = torch.device(args.device)

    # best.pt 包含全部参数；评估无需再次下载预训练初始化权重。
    model = build_model(replace(cfg, pretrained=False)).to(device)
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device))
    print(f"实验: {run_dir.name}  (arch={cfg.arch}, epochs={cfg.epochs}, pad={cfg.pad_mode})\n")

    val_loader, test_loader, _ = build_eval_loaders(cfg)

    rows = []
    for split, loader in (("val", val_loader), ("test", test_loader)):
        plain_p, y = predict_probs(model, loader, device, tta=False)
        tta_p, _ = predict_probs(model, loader, device, tta=True)
        a_plain, a_tta = acc(plain_p, y), acc(tta_p, y)
        rows.append((split, a_plain, a_tta, a_tta - a_plain))
        print(f"{split:>5}: 普通 {a_plain:.4f}  |  TTA {a_tta:.4f}  |  变化 {a_tta-a_plain:+.4f}")

    # ---------- 落盘：没有这一步，TTA 数字就只存在于终端输出里，无法复核 ----------
    import json as _json

    result = {
        "tag": cfg.tag,
        "run": run_dir.name,
        "epochs": cfg.epochs,
        "arch": cfg.arch,
        "pad_mode": cfg.pad_mode,
        "plain_val_acc": round(rows[0][1], 4),
        "tta_val_acc": round(rows[0][2], 4),
        "plain_test_acc": round(rows[1][1], 4),
        "tta_test_acc": round(rows[1][2], 4),
        "delta_val": round(rows[0][3], 4),
        "delta_test": round(rows[1][3], 4),
    }
    out_json = run_dir / "tta_metrics.json"
    out_json.write_text(_json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    # 同时写入全局汇总表（同一个 tag 重复评估时覆盖旧行，避免重复记录）
    summary = Path("docs/TTA结果.csv")
    summary.parent.mkdir(parents=True, exist_ok=True)
    import csv

    old: dict[str, dict] = {}
    if summary.exists():
        for r in csv.DictReader(summary.open(encoding="utf-8")):
            old[r["tag"]] = r
    old[result["tag"]] = {k: str(v) for k, v in result.items()}

    with summary.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(result.keys()))
        w.writeheader()
        for tag in sorted(old):
            w.writerow({k: old[tag].get(k, "") for k in result})

    print(f"\n已保存: {out_json}")
    print(f"已追加: {summary}")
    print("说明：TTA 不需要重训，只是推理时多一次前向，成本约 +100%。")


if __name__ == "__main__":
    main()
