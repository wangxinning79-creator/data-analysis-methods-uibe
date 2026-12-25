"""一键复现：依次跑完清洗、KNN、ANN、对比、图表、报告。

用法（工作目录为作业根目录）：
    python code/run_all.py
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

STEPS = [
    ("01_audit_clean.py", "数据审计与清洗"),
    ("02_knn.py", "KNN 实验（含特征消融、计时）"),
    ("03_ann.py", "神经网络实验（四组学习率 + 梯度校验）"),
    ("04_model_compare.py", "两模型对比（McNemar、Wilson、配对 t）"),
    ("05_figures.py", "生成全部图表"),
    ("06_build_report.py", "生成实验报告 HTML 与 PDF"),
    ("07_build_guide.py", "生成指导报告 PDF"),
]


def main() -> int:
    total = time.time()
    for name, desc in STEPS:
        script = HERE / name
        if not script.exists():
            print(f"[跳过] {name} 不存在")
            continue
        print(f"\n{'=' * 70}\n>>> {name}  {desc}\n{'=' * 70}")
        t0 = time.time()
        proc = subprocess.run([sys.executable, str(script)], cwd=ROOT)
        if proc.returncode != 0:
            print(f"\n[失败] {name} 退出码 {proc.returncode}")
            return proc.returncode
        print(f"<<< {name} 完成，用时 {time.time() - t0:.1f}s")
    print(f"\n全部完成，总用时 {time.time() - total:.1f}s")
    pdfs = sorted(ROOT.glob("*.pdf"))
    print("报告：" + ("、".join(p.name for p in pdfs) if pdfs else "（未找到 PDF）"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
