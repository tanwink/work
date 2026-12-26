"""把 build_ppt.py 生成的 PPTX 渲染成 1920x1080 PNG（近似还原）。

只覆盖本 PPT 用到的元素：矩形、文本框、图片、细线。
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu

ROOT = Path(__file__).resolve().parents[1]
PPT = ROOT / "课程报告_汇报2分钟.pptx"
OUT = ROOT / "video" / "slides"

W, H = 1920, 1080
EMU_PER_INCH = 914400
FONT_REG = "C:/Windows/Fonts/msyh.ttc"
FONT_BOLD = "C:/Windows/Fonts/msyhbd.ttc"


def px(emu) -> int:
    return int(round(emu / EMU_PER_INCH * 144))  # 144 dpi → 13.333in = 1920px


def get_rgb(color_format, default=None):
    try:
        rgb = color_format.rgb
        return (rgb[0], rgb[1], rgb[2])
    except Exception:  # noqa: BLE001
        return default


def font_for(size_pt: float, bold: bool) -> ImageFont.FreeTypeFont:
    size_px = max(8, int(round(size_pt * 2)))  # 1pt ≈ 2px @144dpi
    path = FONT_BOLD if bold else FONT_REG
    try:
        return ImageFont.truetype(path, size_px)
    except Exception:  # noqa: BLE001
        return ImageFont.load_default()


def wrap(draw, text, font, max_w):
    lines, cur = [], ""
    for ch in text:
        if ch == "\n":
            lines.append(cur)
            cur = ""
            continue
        if draw.textlength(cur + ch, font=font) <= max_w:
            cur += ch
        else:
            lines.append(cur)
            cur = ch
    lines.append(cur)
    return lines


def draw_text_frame(draw, shape, img_w, img_h):
    tf = shape.text_frame
    left, top, width = px(shape.left), px(shape.top), px(shape.width)
    height = px(shape.height)

    blocks = []
    total_h = 0
    for para in tf.paragraphs:
        runs = [r for r in para.runs if r.text]
        if not runs:
            continue
        run = runs[0]
        size_pt = run.font.size.pt if run.font.size else 18
        bold = bool(run.font.bold)
        color = get_rgb(run.font.color, (0, 0, 0))
        font = font_for(size_pt, bold)
        text = "".join(r.text for r in runs)
        ls = para.line_spacing or 1.2
        lines = wrap(draw, text, font, width)
        line_h = int(font.size * (ls if isinstance(ls, float) else 1.2))
        blocks.append((lines, font, color, line_h, para.alignment))
        total_h += line_h * len(lines)

    if not blocks:
        return

    anchor = tf.vertical_anchor
    y = top
    if anchor == MSO_ANCHOR.MIDDLE:
        y = top + max(0, (height - total_h) // 2)
    elif anchor == MSO_ANCHOR.BOTTOM:
        y = top + max(0, height - total_h)

    for lines, font, color, line_h, align in blocks:
        for line in lines:
            w = draw.textlength(line, font=font)
            if align == PP_ALIGN.CENTER:
                x = left + (width - w) / 2
            elif align == PP_ALIGN.RIGHT:
                x = left + width - w
            else:
                x = left
            draw.text((x, y), line, font=font, fill=color)
            y += line_h


def render() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    prs = Presentation(PPT)
    for i, slide in enumerate(prs.slides, 1):
        img = Image.new("RGB", (W, H), (255, 255, 255))
        draw = ImageDraw.Draw(img)

        for shape in slide.shapes:
            st = shape.shape_type
            if st == 13:  # picture
                try:
                    pic = Image.open(shape.image.blob and __import__("io").BytesIO(shape.image.blob))
                    pic = pic.convert("RGB").resize((px(shape.width), px(shape.height)))
                    img.paste(pic, (px(shape.left), px(shape.top)))
                except Exception:  # noqa: BLE001
                    pass
                continue

            if shape.shape_type == 1 or shape.shape_type is None or str(st).startswith("AUTO"):
                fill = get_rgb(shape.fill.fore_color, None) if shape.fill.type is not None else None
                line_color = None
                try:
                    if shape.line.color and shape.line.width:
                        line_color = get_rgb(shape.line.color, None)
                except Exception:  # noqa: BLE001
                    line_color = None
                box = [px(shape.left), px(shape.top), px(shape.left + shape.width), px(shape.top + shape.height)]
                if box[2] - box[0] > 0 and box[3] - box[1] > 0:
                    draw.rectangle(box, fill=fill, outline=line_color, width=2 if line_color else 0)

            if shape.has_text_frame:
                draw_text_frame(draw, shape, W, H)

        img.save(OUT / f"slide_{i}.png")
        print(f"  slide_{i}.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(render())
