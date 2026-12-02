"""CIFAR-10 数据加载、训练/验证集划分、数据增强策略。"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from .config import CIFAR10_MEAN, CIFAR10_STD, Config

# CIFAR-10 官方源在国内经常只有几十 KB/s，170MB 要下几个小时。
# 这里放一个 Google 上 Keras 用的镜像（数据内容与官方完全一致，只是重新打过包，
# 所以整包 md5 不同，解压后逐个数据文件校验即可），下载失败会自动回退到官方地址。
CIFAR10_MIRRORS = (
    "https://storage.googleapis.com/tensorflow/tf-keras-datasets/cifar-10-python.tar.gz",
    datasets.CIFAR10.url,
)

CIFAR10_TGZ = "cifar-10-python.tar.gz"
CIFAR10_DIR = "cifar-10-batches-py"


def cifar10_complete(root: str) -> bool:
    """检查 root 下是否已有一份**内容正确**的 CIFAR-10。

    校验的是 6 个 batch 文件和 batches.meta 各自的 md5（torchvision 内置的那张表），
    而不是整包 md5，这样换了打包方式的镜像也能用。
    """
    from torchvision.datasets.utils import check_integrity

    folder = Path(root) / CIFAR10_DIR
    files = datasets.CIFAR10.train_list + datasets.CIFAR10.test_list + [
        (datasets.CIFAR10.meta["filename"], datasets.CIFAR10.meta["md5"])
    ]
    return all(check_integrity(str(folder / name), md5) for name, md5 in files)


def _stream_download(url: str, dest: Path, chunk: int = 1 << 20) -> None:
    """流式下载到 dest.tmp，校验长度后再改名，避免半截文件被当成下载成功。"""
    import urllib.request

    tmp = dest.with_suffix(dest.suffix + ".tmp")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        expected = int(resp.headers.get("Content-Length") or 0)
        got = 0
        next_report = 0.25
        with tmp.open("wb") as f:
            while True:
                buf = resp.read(chunk)
                if not buf:
                    break
                f.write(buf)
                got += len(buf)
                if expected and got / expected >= next_report:
                    print(f"  {got/1e6:.0f}/{expected/1e6:.0f} MB", flush=True)
                    next_report += 0.25
    if expected and got != expected:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"下载不完整：{got}/{expected} 字节")
    tmp.replace(dest)


def ensure_cifar10(root: str, mirrors=CIFAR10_MIRRORS) -> None:
    """保证 root 下有可用的 cifar-10-batches-py，没有就按镜像顺序下载并校验。"""
    d = Path(root)
    d.mkdir(parents=True, exist_ok=True)
    if cifar10_complete(str(d)):
        return

    from torchvision.datasets.utils import extract_archive

    errors = []
    for url in mirrors:
        try:
            print(f"下载 CIFAR-10: {url}")
            _stream_download(url, d / CIFAR10_TGZ)
            extract_archive(str(d / CIFAR10_TGZ), str(d))
            if cifar10_complete(str(d)):
                print("数据校验通过。")
                return
            print("  数据文件校验失败，换下一个源")
            errors.append(f"{url}: 数据文件 md5 不符")
        except Exception as exc:  # 换下一个镜像
            print(f"  失败（{type(exc).__name__}: {exc}），尝试下一个源")
            errors.append(f"{url}: {exc}")

    raise RuntimeError(
        "所有源都下载失败，请手动把 cifar-10-python.tar.gz 放到 data/ 下再重跑。\n" + "\n".join(errors)
    )


def build_transform(aug: str, train: bool, pad_mode: str = "constant") -> transforms.Compose:
    """按 aug 名称构造 transform。

    aug: none / basic / strong。验证集和测试集永远只用 ToTensor+Normalize，
    保证评估口径一致。

    pad_mode 只影响训练时的随机裁剪：
      - "constant"：补 0（黑边）。经典 ResNet-CIFAR 配方就是这种，但会额外引入黑边，
        平均约 14% 的像素是黑的，而测试集没有黑边，存在分布差异。
      - "reflect" ：镜像填充，平移效果相同但没有黑边。
    """
    ops = []
    if train:
        if aug == "basic":
            ops += [
                transforms.RandomCrop(32, padding=4, padding_mode=pad_mode),
                transforms.RandomHorizontalFlip(),
            ]
        elif aug == "strong":
            ops += [
                transforms.RandomCrop(32, padding=4, padding_mode=pad_mode),
                transforms.RandomHorizontalFlip(),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            ]
            # RandomErasing 作用在 Tensor 上，所以放在 ToTensor 之后（见下）
        elif aug != "none":
            raise ValueError(f"未知的数据增强策略: {aug}")

    ops += [transforms.ToTensor(), transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD)]

    if train and aug == "strong":
        ops.append(transforms.RandomErasing(p=0.25, scale=(0.02, 0.15)))

    return transforms.Compose(ops)


def split_indices(n_total: int, val_ratio: float, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """按固定随机种子打乱后切分，保证每次运行的划分完全相同。"""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_total)
    n_val = int(round(n_total * val_ratio))
    return perm[n_val:], perm[:n_val]  # train_idx, val_idx


def build_datasets(cfg: Config):
    """返回 (train_ds, val_ds, test_ds, classes)。

    训练集和验证集必须用不同的 transform，而 torch 的 random_split 只能共享同一个
    dataset，所以这里开两个 CIFAR10 实例（磁盘上只下一份），再用同一组下标取子集。
    """
    root = cfg.data_dir
    ensure_cifar10(root)  # 先确认本地有数据，避免 torchvision 去连很慢的官方源
    train_tf = build_transform(cfg.aug, train=True, pad_mode=cfg.pad_mode)
    eval_tf = build_transform(cfg.aug, train=False)

    train_full = datasets.CIFAR10(root=root, train=True, download=True, transform=train_tf)
    val_full = datasets.CIFAR10(root=root, train=True, download=True, transform=eval_tf)
    test_ds = datasets.CIFAR10(root=root, train=False, download=True, transform=eval_tf)

    train_idx, val_idx = split_indices(len(train_full), cfg.val_ratio, cfg.seed)
    train_ds = Subset(train_full, train_idx.tolist())
    val_ds = Subset(val_full, val_idx.tolist())
    return train_ds, val_ds, test_ds, train_full.classes


def build_aug_preview(cfg: Config, names=("original", "basic", "strong")):
    """构造用于画增强示意图的几组数据集。

    返回 [(名字, dataset), ...]，每组都是完整的 50000 张训练集、顺序一致，
    所以同一个下标取到的是同一张原图，只是经过了不同的增强。
    """
    rows = []
    for name in names:
        if name == "original":
            tf = build_transform("none", train=False)
        else:
            tf = build_transform(name, train=True, pad_mode=cfg.pad_mode)
        rows.append((name, datasets.CIFAR10(root=cfg.data_dir, train=True, download=True, transform=tf)))
    return rows


def build_eval_loaders(cfg: Config, num_workers: int = 0):
    """只构建验证集与测试集的 loader。

    评估脚本（eval_checkpoint.py / tta_eval.py）不需要训练集，用这个可以避免
    白建一个 45000 张的 loader、也避免多起 worker 进程。
    验证集的划分方式与训练时完全一致（同一个 seed 与 val_ratio）。
    """
    ensure_cifar10(cfg.data_dir)
    eval_tf = build_transform(cfg.aug, train=False)
    full = datasets.CIFAR10(root=cfg.data_dir, train=True, download=True, transform=eval_tf)
    test_ds = datasets.CIFAR10(root=cfg.data_dir, train=False, download=True, transform=eval_tf)

    _, val_idx = split_indices(len(full), cfg.val_ratio, cfg.seed)
    val_ds = Subset(full, val_idx.tolist())

    pin = torch.cuda.is_available()
    kw = dict(batch_size=cfg.batch_size * 2, shuffle=False, num_workers=num_workers, pin_memory=pin)
    return DataLoader(val_ds, **kw), DataLoader(test_ds, **kw), full.classes


def build_loaders(cfg: Config):
    train_ds, val_ds, test_ds, classes = build_datasets(cfg)
    g = torch.Generator()
    g.manual_seed(cfg.seed)
    # 有 GPU 时开 pin_memory 加速 host->device 拷贝；CPU 上无需
    pin = torch.cuda.is_available()

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=pin,
        drop_last=False,
        generator=g,
        persistent_workers=cfg.num_workers > 0,
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg.batch_size * 2, shuffle=False,
        num_workers=cfg.num_workers, pin_memory=pin,
    )
    test_loader = DataLoader(
        test_ds, batch_size=cfg.batch_size * 2, shuffle=False,
        num_workers=cfg.num_workers, pin_memory=pin,
    )
    return train_loader, val_loader, test_loader, classes
