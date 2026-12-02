"""全局实验配置。

所有超参数集中在这里，训练脚本通过命令行覆盖其中少数几项。
每次实验都会把最终配置存成 JSON，保证结果可复现（评分要求之一）。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, asdict, fields
from pathlib import Path

# CIFAR-10 训练集的逐通道均值/标准差（在 50000 张图上统计得到），
# 比 PDF 里示例的 (0.5, 0.5, 0.5) 更贴近真实分布，收敛更快。
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)


@dataclass
class Config:
    # ---------- 数据 ----------
    data_dir: str = "data"
    val_ratio: float = 0.1          # 从 50000 张训练集里切出 10% 做验证集
    num_workers: int = 0            # Windows 下 0 最稳，也利于结果复现
    # ---------- 模型 ----------
    arch: str = "smallcnn"          # smallcnn | resnet18
    channels: tuple = (32, 64, 128)  # smallcnn 三个 stage 的通道数
    dropout: float = 0.3
    pretrained: bool = False        # arch=resnet18 时是否加载 ImageNet 预训练权重
    # ---------- 训练 ----------
    epochs: int = 20
    batch_size: int = 128
    lr: float = 1e-3
    weight_decay: float = 5e-4
    optimizer: str = "adamw"        # adamw | sgd
    scheduler: str = "cosine"       # none | cosine | step
    warmup_epochs: int = 1
    early_stop_patience: int = 8    # 验证集准确率连续多少轮不升就停
    label_smoothing: float = 0.0
    aug: str = "basic"              # none | basic | strong
    pad_mode: str = "constant"      # 随机裁剪的填充方式：constant(黑边) | reflect(镜像)
    seed: int = 42
    num_threads: int = 0            # CPU 线程数，0 表示用 torch 默认值
    # ---------- 运行控制 ----------
    tag: str = "baseline"           # 实验名，用于输出目录命名和实验日志
    out_root: str = "outputs"
    device: str = "auto"            # auto | cpu | cuda
    max_train_batches: int = 0      # >0 时只跑这么多 batch，用于快速冒烟测试
    max_val_batches: int = 0
    no_test: bool = False           # True 时跳过测试集评估（调参/搜索阶段用）

    # ---------- 序列化 ----------
    def to_json(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = asdict(self)
        data["channels"] = list(self.channels)  # tuple -> list，便于 JSON 读写
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def from_json(cls, path: str | Path) -> "Config":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if "channels" in data:
            data["channels"] = tuple(data["channels"])
        # 只保留当前 Config 认识的字段，这样以后增删字段也能读旧实验的 config.json
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})
