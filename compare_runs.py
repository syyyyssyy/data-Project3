"""对比两次实验的每类准确率，输出分组柱状图 + 差值图。

用法：
    python compare_runs.py --a outputs/runs/xxx_baseline --b outputs/runs/xxx_final_reflect
    python compare_runs.py --a ... --b ... --out outputs/compare.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def load(run_dir: str | Path) -> dict:
    p = Path(run_dir) / "metrics.json"
    if not p.exists():
        raise SystemExit(f"找不到 {p}，请先完成该实验")
    return json.loads(p.read_text(encoding="utf-8"))


def main() -> None:
    ap = argparse.ArgumentParser(description="对比两个实验的每类准确率")
    ap.add_argument("--a", required=True, help="基准实验目录")
    ap.add_argument("--b", required=True, help="对比实验目录")
    ap.add_argument("--label-a", default=None)
    ap.add_argument("--label-b", default=None)
    ap.add_argument("--out", default="outputs/compare_per_class.png")
    args = ap.parse_args()

    ma, mb = load(args.a), load(args.b)
    classes = list(ma["per_class_acc"].keys())
    acc_a = np.array([ma["per_class_acc"][c] for c in classes]) * 100
    acc_b = np.array([mb["per_class_acc"][c] for c in classes]) * 100
    la = args.label_a or ma.get("tag", "A")
    lb = args.label_b or mb.get("tag", "B")

    x = np.arange(len(classes))
    w = 0.38

    fig, axes = plt.subplots(2, 1, figsize=(11, 7.5), height_ratios=[2.2, 1])
    ax = axes[0]
    ax.bar(x - w / 2, acc_a, w, label=f"{la} ({ma['test_acc']*100:.2f}%)", color="#4C78A8")
    ax.bar(x + w / 2, acc_b, w, label=f"{lb} ({mb['test_acc']*100:.2f}%)", color="#F58518")
    ax.axhline(ma["test_acc"] * 100, ls="--", lw=1, color="#4C78A8", alpha=0.7)
    ax.axhline(mb["test_acc"] * 100, ls="--", lw=1, color="#F58518", alpha=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(classes, rotation=20, ha="right")
    ax.set_ylabel("per-class accuracy (%)")
    ax.set_ylim(60, 100)
    ax.set_title("Per-class accuracy comparison (dashed lines = overall test accuracy)")
    ax.legend(loc="lower right")
    ax.grid(axis="y", alpha=0.3)

    ax2 = axes[1]
    delta = acc_b - acc_a
    colors = ["#54A24B" if d >= 0 else "#E45756" for d in delta]
    ax2.bar(x, delta, color=colors, width=0.6)
    ax2.axhline(0, color="black", lw=1)
    ax2.set_xticks(x)
    ax2.set_xticklabels(classes, rotation=20, ha="right")
    ax2.set_ylabel("Δ accuracy (B − A, pp)")
    ax2.set_title(f"Per-class change;  overall Δ = {(mb['test_acc']-ma['test_acc'])*100:+.2f} pp")
    ax2.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"已保存: {out}")
    print(f"总测试准确率: {la} {ma['test_acc']*100:.2f}% -> {lb} {mb['test_acc']*100:.2f}%"
          f" ({(mb['test_acc']-ma['test_acc'])*100:+.2f} pp)")


if __name__ == "__main__":
    main()
