"""Grad-CAM 可视化：看模型到底在关注图像的哪个区域。

加分项「模型可解释性分析」的素材来源。用法：

    python gradcam.py                                  # 自动用 outputs/runs 下最新一次实验
    python gradcam.py --run outputs/runs/xxx_baseline  # 指定某次实验
    python gradcam.py --split test --n 8 --use-misclassified

原理：取最后一层卷积输出的特征图 A 和它对目标类别分数的梯度，
梯度在空间上做全局平均得到每个通道的权重 α，再对特征图加权求和并 ReLU：
    L = ReLU( Σ_k α_k · A_k ),  α_k = (1/Z) Σ_ij ∂y/∂A_k(i,j)
结果归一化到 [0,1] 后叠在原图上，越红表示对当前预测贡献越大。
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import matplotlib
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.config import Config  # noqa: E402
from src.data import build_loaders  # noqa: E402
from src.models import build_model  # noqa: E402
from src.utils import _denormalize  # noqa: E402


def latest_run(root: str = "outputs/runs") -> Path:
    runs = sorted(p for p in Path(root).iterdir() if (p / "best.pt").exists())
    if not runs:
        raise SystemExit("outputs/runs 下没有找到训练好的实验，请先跑 train.py")
    return runs[-1]


def target_layer_of(model: torch.nn.Module, arch: str, stage: int = 3):
    """SmallCNN 按 stage 取（stage3 的特征图是 4x4，stage2 是 8x8，后者更细）；ResNet-18 取 layer4。"""
    if arch == "smallcnn":
        return model.stage3 if stage >= 3 else model.stage2
    return model.layer4


def compute_gradcam(model, layer, images, class_idx):
    """对一批图像算 Grad-CAM，返回 (cam, logits)，cam 形状 (N,H,W)。"""
    store = {}

    def hook(_module, _inp, out):
        store["act"] = out

    handle = layer.register_forward_hook(hook)
    try:
        model.zero_grad(set_to_none=True)
        logits = model(images)
        score = logits.gather(1, class_idx.view(-1, 1)).sum()
        act = store["act"]
        grad = torch.autograd.grad(score, act)[0]
    finally:
        handle.remove()

    weights = grad.mean(dim=(2, 3), keepdim=True)          # (N,C,1,1) 每个通道的权重
    cam = (weights * act).sum(dim=1).clamp(min=0)          # (N,H,W) 加权求和 + ReLU
    cam = cam / cam.amax(dim=(1, 2), keepdim=True).clamp(min=1e-8)
    return cam.detach(), logits.detach()


def main() -> None:
    p = argparse.ArgumentParser(description="Grad-CAM 可视化")
    p.add_argument("--run", default=None, help="实验目录，默认取最新一次")
    p.add_argument("--split", default="test", choices=["train", "val", "test"])
    p.add_argument("--n", type=int, default=8, help="画多少张图")
    p.add_argument("--stage", type=int, default=3, choices=[2, 3], help="SmallCNN 用哪个 stage 的特征图")
    p.add_argument("--use-misclassified", action="store_true", help="专门画分错的样本")
    p.add_argument("--device", default="cpu")
    args = p.parse_args()

    run_dir = Path(args.run) if args.run else latest_run()
    cfg = Config.from_json(run_dir / "config.json")
    device = torch.device(args.device)
    print(f"使用实验: {run_dir}")

    model = build_model(replace(cfg, pretrained=False)).to(device)
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device))
    model.eval()

    train_loader, val_loader, test_loader, classes = build_loaders(
        replace(cfg, num_workers=0)  # 本地评估强制单进程：GPU 实验的 config 里是 4/8
    )
    loader = {"train": train_loader, "val": val_loader, "test": test_loader}[args.split]

    images, labels = next(iter(loader))
    images = images.to(device)
    with torch.no_grad():
        preds = model(images).argmax(1)

    if args.use_misclassified:
        mask = (preds.cpu() != labels)
        idx = torch.where(mask)[0]
        title = "Grad-CAM on misclassified samples"
        if len(idx) == 0:
            print("这批数据里没有分错的样本，换 --split train 或去掉该参数")
            return
    else:
        idx = torch.arange(len(images))
        title = "Grad-CAM on test samples"

    idx = idx[: args.n]
    layer = target_layer_of(model, cfg.arch, args.stage)
    cam, logits = compute_gradcam(model, layer, images[idx], preds[idx])
    prob = torch.softmax(logits, dim=1)

    row_imgs, row_cams = [], []
    for k, i in enumerate(idx.tolist()):
        base = _denormalize(images[i].cpu())
        heat = cam[k].cpu().numpy()
        # 把低分辨率热图上采样到 32x32，便于和原图对齐
        heat = torch.nn.functional.interpolate(
            torch.tensor(heat)[None, None], size=(base.shape[0], base.shape[1]), mode="bilinear",
            align_corners=False,
        )[0, 0].numpy()
        row_imgs.append(base)
        row_cams.append(heat)

    n = len(idx)
    fig, axes = plt.subplots(2, n, figsize=(n * 1.9, 4.6))
    for k, i in enumerate(idx.tolist()):
        t, pr = int(labels[i]), int(preds[i])
        conf = float(prob[k, pr])
        axes[0, k].imshow(row_imgs[k])
        axes[0, k].set_title(f"T:{classes[t]}\nP:{classes[pr]} {conf:.2f}", fontsize=8)
        axes[1, k].imshow(row_imgs[k])
        axes[1, k].imshow(row_cams[k], cmap="jet", alpha=0.5)
        for r in (0, 1):
            axes[r, k].axis("off")

    # 行标签放在左侧，避免和上图标题挤在一起（图里统一用英文，避免 matplotlib 缺中文字体）
    fig.text(0.005, 0.72, "input", rotation=90, va="center", fontsize=9)
    fig.text(0.005, 0.28, "Grad-CAM", rotation=90, va="center", fontsize=9)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout(rect=(0.03, 0, 1, 0.95))
    out = run_dir / ("gradcam_misclassified.png" if args.use_misclassified else "gradcam.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"已保存: {out}")


if __name__ == "__main__":
    main()
