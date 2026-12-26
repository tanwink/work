"""校验 PPT：页数、每页文字量、备注讲稿长度、图片数。"""

from __future__ import annotations

from pptx import Presentation
from pptx.util import Emu

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PPT = ROOT / "课程报告_汇报2分钟.pptx"


def main() -> int:
    prs = Presentation(PPT)
    print(f"尺寸 {prs.slide_width/914400:.2f} x {prs.slide_height/914400:.2f} 英寸（16:9）")
    print(f"页数 {len(prs.slides)}\n")

    total_notes = 0
    pics = 0
    for i, slide in enumerate(prs.slides, 1):
        texts = []
        for sh in slide.shapes:
            if sh.shape_type == 13:  # picture
                pics += 1
            if sh.has_text_frame and sh.text_frame.text.strip():
                texts.append(sh.text_frame.text.strip().replace("\n", " "))
        notes = slide.notes_slide.notes_text_frame.text if slide.has_notes_slide else ""
        total_notes += len(notes)
        head = texts[0][:34] if texts else "（无文字）"
        print(f"第 {i} 页  形状 {len(slide.shapes):2d}  文本块 {len(texts):2d}  讲稿 {len(notes):3d} 字 | {head}")

    print(f"\n图片总数 {pics}")
    print(f"讲稿总字数 {total_notes} 字  ≈ {total_notes/260:.1f} 分钟（按 260 字/分钟）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
