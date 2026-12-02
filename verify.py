"""把报告里引用的关键数字，从各实验目录的落盘文件里重新读出来核对。

用途：报告/README 里的每个数字都应该能在这里找到出处，否则就是手抄或口述。
不重新训练、不重新推理，只读 metrics.json / tta_metrics.json / CSV。

用法：
    python verify.py              # 打印全部实验与关键汇总
    python verify.py --check      # 额外检查"报告引用的数字是否都有文件出处"
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

RUNS = Path("outputs/runs")


def load_json(p: Path) -> dict | None:
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def collect() -> list[dict]:
    rows = []
    for d in sorted(RUNS.iterdir()):
        if not d.is_dir():
            continue
        m = load_json(d / "metrics.json")
        if m is None:
            continue
        t = load_json(d / "tta_metrics.json")
        rows.append(
            {
                "tag": m.get("tag", d.name),
                "run": d.name,
                "epochs": m.get("epochs_run"),
                "val_acc": m.get("best_val_acc"),
                "test_acc": m.get("test_acc") if m.get("test_evaluated", True) else None,
                "tta_val": t.get("tta_val_acc") if t else None,
                "tta_test": t.get("tta_test_acc") if t else None,
                "source": str(d / "metrics.json"),
            }
        )
    return rows


def fmt(x) -> str:
    if x is None:
        return "  —  "
    return f"{x*100:5.2f}%"


def main() -> None:
    p = argparse.ArgumentParser(description="核对报告数字")
    p.add_argument("--check", action="store_true", help="检查关键结论是否有文件出处")
    args = p.parse_args()

    rows = collect()
    print(f"{'实验':<28}{'轮数':>5}{'验证':>8}{'测试':>8}{'TTA验证':>9}{'TTA测试':>9}   出处")
    print("-" * 96)
    for r in rows:
        print(
            f"{r['tag']:<28}{r['epochs']!s:>5}{fmt(r['val_acc']):>8}{fmt(r['test_acc']):>8}"
            f"{fmt(r['tta_val']):>9}{fmt(r['tta_test']):>9}   {r['run']}"
        )

    print("\n===== 汇总文件 =====")
    for name in ("docs/实验结果汇总.csv", "docs/干净数据评估.csv", "docs/TTA结果.csv"):
        pth = Path(name)
        if pth.exists():
            n = sum(1 for _ in pth.open(encoding="utf-8")) - 1
            print(f"  {name:<28} {n} 行")
        else:
            print(f"  {name:<28} 缺失！")

    if not args.check:
        return

    print("\n===== 关键结论核对 =====")
    by_tag = {r["tag"]: r for r in rows}
    checks = [
        # (结论描述, 实验 tag, 字段, 报告里写的值, 容差)
        ("baseline 测试准确率", "baseline", "test_acc", 0.8725, 0.00005),
        ("SmallCNN 60 轮 测试准确率（CPU）", "final_sgd_60", "test_acc", 0.9046, 0.00005),
        ("SmallCNN 60 轮 + TTA 测试准确率", "final_sgd_60", "tta_test", 0.9163, 0.00005),
        ("GPU: SmallCNN 测试准确率", "gpu_smallcnn_s42", "test_acc", 0.9039, 0.00005),
        ("GPU: ResNet-18 从零 测试准确率", "gpu_r18_scratch_s42", "test_acc", 0.9342, 0.00005),
        ("GPU: ResNet-18 预训练 验证准确率", "gpu_r18_pre_s42", "val_acc", 0.9620, 0.00005),
        ("GPU: ResNet-18 预训练 测试准确率", "gpu_r18_pre_s42", "test_acc", 0.9594, 0.00005),
        ("最终模型 + TTA 测试准确率", "gpu_r18_pre_s42", "tta_test", 0.9625, 0.00005),
    ]
    ok = True
    for desc, tag, field, expect, tol in checks:
        got = by_tag.get(tag, {}).get(field)
        if got is None:
            print(f"  [缺文件] {desc}: {tag}.{field} 无落盘数据")
            ok = False
        elif abs(got - expect) <= tol:
            print(f"  [一致]   {desc}: {got*100:.2f}%  (报告写 {expect*100:.2f}%)")
        else:
            print(f"  [不一致] {desc}: 文件 {got*100:.2f}% vs 报告 {expect*100:.2f}%")
            ok = False
    print("\n结论：", "全部一致 [OK]" if ok else "存在需要修正的地方 [FAIL]")


if __name__ == "__main__":
    main()
