"""校验生成的课程报告：结构、表格、图片、关键数字。"""

from __future__ import annotations

import sys
from pathlib import Path

from docx import Document
from docx.oxml.ns import qn

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "课程报告_大模型推理路径搜索.docx"


def main() -> int:
    doc = Document(DOC)
    paras = doc.paragraphs

    headings = [(p.style.name, p.text.strip()) for p in paras if p.style.name.startswith("Heading")]
    print(f"段落 {len(paras)}  表格 {len(doc.tables)}  标题 {len(headings)}")

    print("\n== 一级标题 ==")
    for style, text in headings:
        if style == "Heading 1":
            print("  " + text)

    # 图片数量
    blips = doc.element.body.findall(".//" + qn("a:blip"))
    print(f"\n内嵌图片 {len(blips)} 张")

    # 关键数字是否出现
    full = "\n".join(p.text for p in paras)
    for t in doc.tables:
        for row in t.rows:
            for cell in row.cells:
                full += "\n" + cell.text
    checks = ["88.9", "12.34", "14.73", "35.0%", "44.91", "5 914", "27 821", "450"]
    print("\n== 关键数字 ==")
    for c in checks:
        print(f"  {'OK ' if c in full else 'MISS'} {c}")

    # 表格行列
    print("\n== 表格 ==")
    for i, t in enumerate(doc.tables, 1):
        print(f"  表{i}: {len(t.rows)} 行 × {len(t.columns)} 列 | 首行: {t.rows[0].cells[0].text[:16]}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
