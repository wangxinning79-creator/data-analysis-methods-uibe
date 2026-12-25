"""Read heading locations from the rendered PDF and update the manual TOC map."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "work" / "pylibs"))

from pypdf import PdfReader

ENTRIES = [
    ("4.1", "4.1任务理解"),
    ("4.2", "4.2算法设计与实验设置"),
    ("4.2.1", "4.2.1数据协议与评价指标"),
    ("4.2.2", "4.2.2时序统计模型与特征构造"),
    ("4.2.3", "4.2.3机器学习对比模型"),
    ("4.2.4", "4.2.4因果门控循环网络与集成"),
    ("4.3", "4.3实验结果"),
    ("4.3.1", "4.3.1总体性能比较"),
    ("4.3.2", "4.3.2误差结构与预测轨迹"),
    ("4.4", "4.4算法各版本改进方法与效果"),
    ("4.4.1", "4.4.1从模式基线到非线性分布滞后模型"),
    ("4.4.2", "4.4.2有效的改动、无效的尝试及原因"),
    ("4.4.3", "4.4.3循环状态模型与集成的增益"),
    ("4.5", "4.5结论、局限与提交说明"),
    ("appA", "附录A可复现代码与文件清单"),
]


def norm(s: str) -> str:
    return re.sub(r"[\s\u3000]+", "", s)


def main(pdf: str, out: str = "results/page_map.json"):
    reader = PdfReader(pdf)
    texts = [norm(p.extract_text() or "") for p in reader.pages]
    # Cover is physical page 0; section 1 begins with the TOC on physical page 1
    # and uses decimal page numbering starting at 1. Printed number = physical index.
    print("physical pages:", len(texts), "first page starts:", texts[0][:35], "TOC starts:", texts[1][:25])
    result = {}
    cursor = 2
    for key, heading in ENTRIES:
        found = None
        for i in range(cursor, len(texts)):
            if heading in texts[i]:
                found = i
                cursor = i
                break
        if found is None:
            raise RuntimeError(f"Heading not found: {heading}")
        result[key] = int(found)
    Path(out).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "results/page_map.json")
