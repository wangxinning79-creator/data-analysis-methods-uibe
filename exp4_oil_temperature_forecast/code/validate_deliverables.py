"""Final integrity checks for submission.csv, DOCX and PDF deliverables."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "work" / "pylibs"))

import numpy as np
import pandas as pd
from docx import Document
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"


def main():
    sample = pd.read_csv(ROOT / "extracted_student" / "sample_submission.csv")
    csv_path = ROOT / "submission.csv"
    raw = csv_path.read_bytes()
    text = raw.decode("utf-8")
    lines = text.splitlines()
    assert text.splitlines()[0] == ",".join(sample.columns.tolist())
    assert len(lines) == 1 + 3389
    assert all(line.count(",") == 96 for line in lines)
    df = pd.read_csv(csv_path)
    assert df.shape == (3389, 97)
    assert df.columns.tolist() == sample.columns.tolist()
    assert df["sample_id"].dtype.kind in "iu"
    assert df["sample_id"].tolist() == list(range(3389))
    vals = df.iloc[:, 1:].to_numpy(dtype=np.float64)
    assert np.isfinite(vals).all()
    assert not df.isna().any().any()
    assert vals.min() > 10 and vals.max() < 80
    ens = np.load(ROOT / "work" / "pred_ensemble.npz")["test"].astype(np.float64)
    max_rounding_error = float(np.max(np.abs(vals - ens)))
    assert max_rounding_error <= 5.01e-7
    assert not re.search(r"(?i)(^|[,\s])(nan|inf|-inf)([,\s]|$)", text)
    submission = {
        "path": "submission.csv", "bytes": len(raw), "sha256": __import__("hashlib").sha256(raw).hexdigest(),
        "encoding": "UTF-8 (no BOM)", "header_exact": True, "data_rows": 3389, "columns": 97,
        "total_prediction_cells": int(vals.size), "sample_id_min": int(df.sample_id.min()), "sample_id_max": int(df.sample_id.max()),
        "duplicate_ids": int(df.sample_id.duplicated().sum()), "missing_values": int(df.isna().sum().sum()),
        "all_finite": True, "min_prediction": float(vals.min()), "max_prediction": float(vals.max()),
        "mean_prediction": float(vals.mean()), "max_abs_rounding_error_vs_model": max_rounding_error,
    }
    (RES / "submission_validation.json").write_text(json.dumps(submission, ensure_ascii=False, indent=2), encoding="utf-8")

    doc_path = ROOT / "实验四_变压器油温预测_多模型实验报告.docx"
    doc = Document(doc_path)
    parts = [p.text for p in doc.paragraphs]
    for t in doc.tables:
        for row in t.rows:
            for cell in row.cells:
                parts.append(cell.text)
    full = "\n".join(parts)
    (ROOT / "work" / "final_report_text.txt").write_text(full, encoding="utf-8")
    forbidden = ["Titanic", "长尾图像", "污染数据", "蓝色提示框", "报告说明", "请在使用本模板前阅读", "本目录为报告结构示意", "— i —", "None", "NaN", "nan°C"]
    hits = {w: full.count(w) for w in forbidden}
    assert all(v == 0 for v in hits.values()), hits
    assert "$" not in full, "unparsed math delimiter"
    assert "\\frac" not in full and "\\alpha" not in full and "\\beta" not in full
    metrics = {r["id"]: r for r in json.loads((RES / "master_metrics.json").read_text(encoding="utf-8"))}
    required = [metrics[k][f] for k in ["global_median", "future_mode_median", "ridge_linear", "poly18", "gru_raw", "gru_phys", "ensemble"] for f in ["val_mae", "test_mae"]] + [metrics["ensemble"]["val_rmse"], metrics["ensemble"]["test_rmse"]]
    missing_numbers = [f"{v:.4f}" for v in required if f"{v:.4f}" not in full]
    assert not missing_numbers, missing_numbers
    pdf_path = ROOT / "实验四_变压器油温预测_多模型实验报告.pdf"
    reader = PdfReader(pdf_path)
    assert len(reader.pages) == 19
    pdf_text = "\n".join((p.extract_text() or "") for p in reader.pages)
    pdf_title_ok = "实验四" in pdf_text and "油温" in pdf_text and "参考文献" not in pdf_text
    report = {
        "docx": doc_path.name, "docx_bytes": doc_path.stat().st_size, "paragraphs": len(doc.paragraphs),
        "tables": len(doc.tables), "inline_images": len(doc.inline_shapes), "pdf_pages": len(reader.pages),
        "forbidden_template_text_hits": hits, "all_required_key_figures_present": not missing_numbers,
        "toc_page_map": json.loads((RES / "page_map.json").read_text(encoding="utf-8")),
        "pdf_sha256": __import__("hashlib").sha256(pdf_path.read_bytes()).hexdigest(),
    }
    (RES / "report_validation.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(submission, ensure_ascii=False, indent=2))
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
