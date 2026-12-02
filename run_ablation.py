"""批量跑消融 / 对比实验，并把结果汇总成一张表。

用法：
    python run_ablation.py --epochs 20            # 跑下面 EXPERIMENTS 里的全部实验
    python run_ablation.py --epochs 20 --only aug_none sgd
    python run_ablation.py --list                 # 只打印实验清单

每个实验都调用 train.py 完成，结果汇总写到 docs/实验结果汇总.csv，
可以直接贴进报告。已经跑过的实验（metrics.json 存在）会自动跳过，方便中断后续跑。
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

RUNS_DIR = Path("outputs/runs")
SUMMARY_CSV = Path("docs/实验结果汇总.csv")

# (实验名, 额外命令行参数, 一句话说明)
EXPERIMENTS = [
    # 消融都是 20 轮，所以需要一个同样 20 轮的 baseline 作为对照基准
    ("abl_ref20", [], "20 轮版的 baseline，作为下面所有消融实验的对照基准"),
    ("abl_aug_none", ["--aug", "none"], "不用数据增强，作为增强效果的对照组"),
    ("abl_aug_strong", ["--aug", "strong"], "更强增强（颜色抖动 + RandomErasing）"),
    ("abl_pad_reflect", ["--pad-mode", "reflect"], "随机裁剪改用镜像填充，去掉黑边"),
    # 多种子复验：pad_reflect 的 +0.70 是否稳定，需要在两个种子下各跑两臂配对比较
    ("abl_ref20_s43", ["--seed", "43"], "对照基准，种子 43"),
    ("abl_pad_reflect_s43", ["--pad-mode", "reflect", "--seed", "43"], "镜像填充，种子 43"),
    ("abl_ref20_s44", ["--seed", "44"], "对照基准，种子 44"),
    ("abl_pad_reflect_s44", ["--pad-mode", "reflect", "--seed", "44"], "镜像填充，种子 44"),
    ("abl_sgd", ["--optimizer", "sgd", "--lr", "0.05"], "SGD + 动量 0.9 替代 AdamW"),
    ("abl_no_sched", ["--scheduler", "none"], "去掉余弦退火，固定学习率"),
    ("abl_label_smooth", ["--label-smoothing", "0.1"], "标签平滑 0.1"),
    ("abl_dropout_0", ["--dropout", "0.0"], "去掉 Dropout"),
    # ---- B 阶段：把 A 阶段筛选出的胜者组合起来 ----
    ("combo_sgd_reflect", ["--optimizer", "sgd", "--lr", "0.05", "--pad-mode", "reflect"],
     "B1：SGD + 镜像填充（两个已证实的胜者组合），dropout 仍为 0.3"),
    ("combo_sgd_reflect_nodrop", ["--optimizer", "sgd", "--lr", "0.05", "--pad-mode", "reflect",
                                  "--dropout", "0.0"],
     "B2：B1 基础上再去掉 Dropout（dropout 的筛选证据较弱，单独隔离验证）"),
    # ---- 学习率三点扫描：与 combo_sgd_reflect_nodrop 完全同配置，只改 lr ----
    # lr=0.05 一档已由 combo_sgd_reflect_nodrop 提供，这里补 0.02 和 0.10
    ("combo_lr002", ["--optimizer", "sgd", "--lr", "0.02", "--pad-mode", "reflect", "--dropout", "0.0"],
     "学习率扫描：lr=0.02（其余与 B2 完全相同）"),
    ("combo_lr010", ["--optimizer", "sgd", "--lr", "0.10", "--pad-mode", "reflect", "--dropout", "0.0"],
     "学习率扫描：lr=0.10（其余与 B2 完全相同）"),
    ("cmp_resnet18", ["--arch", "resnet18", "--pretrained", "--lr", "3e-4"], "ResNet-18 预训练微调（需要 GPU 才跑得动）"),
]


def find_metrics(tag: str) -> Path | None:
    if not RUNS_DIR.exists():
        return None
    hits = sorted(RUNS_DIR.glob(f"*_{tag}/metrics.json"))
    return hits[-1] if hits else None


def run_one(name: str, extra: list[str], epochs: int, seed: int) -> dict | None:
    metrics_path = find_metrics(name)
    if metrics_path is not None:
        print(f"[跳过] {name} 已有结果: {metrics_path}")
    else:
        cmd = [
            sys.executable, "train.py",
            "--tag", name, "--epochs", str(epochs), "--seed", str(seed), *extra,
        ]
        print(f"\n{'='*70}\n[开始] {name}: {' '.join(cmd[1:])}\n{'='*70}", flush=True)
        # 不捕获子进程输出：受限环境下管道可能被禁止，直接继承终端
        ret = subprocess.run(cmd).returncode
        if ret != 0:
            print(f"[失败] {name} 退出码 {ret}")
            return None
        metrics_path = find_metrics(name)

    if metrics_path is None:
        return None
    m = json.loads(metrics_path.read_text(encoding="utf-8"))
    return {
        "experiment": name,
        "arch": m.get("arch"),
        "params_m": m.get("num_params_m"),
        "best_val_acc": m.get("best_val_acc"),
        "test_acc": m.get("test_acc"),
        "best_epoch": m.get("best_epoch"),
        "epochs_run": m.get("epochs_run"),
        "time_min": round((m.get("train_time_s") or 0) / 60, 1),
        "run_dir": str(metrics_path.parent),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="批量跑消融实验")
    p.add_argument("--epochs", type=int, default=20, help="每个实验训练多少轮（建议与 baseline 一致）")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--only", nargs="*", default=None, help="只跑名字里包含这些关键词的实验")
    p.add_argument("--list", action="store_true", help="只打印实验清单")
    args = p.parse_args()

    selected = EXPERIMENTS
    if args.only:
        selected = [e for e in EXPERIMENTS if any(k in e[0] for k in args.only)]

    if args.list:
        for name, extra, desc in selected:
            print(f"{name:<20s} {' '.join(extra):<45s} {desc}")
        return

    rows = []
    for name, extra, desc in selected:
        print(f"\n>>> {name}: {desc}")
        row = run_one(name, extra, args.epochs, args.seed)
        if row:
            rows.append(row)

    if not rows:
        print("没有产生任何结果。")
        return

    SUMMARY_CSV.parent.mkdir(parents=True, exist_ok=True)
    exists = SUMMARY_CSV.exists()
    with SUMMARY_CSV.open("a" if exists else "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        if not exists:
            w.writeheader()
        w.writerows(rows)

    print(f"\n汇总已写入 {SUMMARY_CSV}")
    print(f"{'实验':<20s}{'验证acc':>10s}{'测试acc':>10s}{'用时(min)':>12s}")
    for r in rows:
        print(f"{r['experiment']:<20s}{r['best_val_acc']:>10.4f}{r['test_acc']:>10.4f}{r['time_min']:>12.1f}")


if __name__ == "__main__":
    main()
