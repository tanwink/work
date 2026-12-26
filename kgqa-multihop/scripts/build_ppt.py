"""生成 2 分钟汇报用 PPT（python-pptx）。

用法（bundled python）：
    <python> scripts/build_ppt.py
产物：课程报告_汇报2分钟.pptx（16:9，7 页，含逐页讲稿备注）
"""

from __future__ import annotations

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "experiments" / "results" / "figs"
VIZ = ROOT / "experiments" / "results" / "viz"
OUT = ROOT / "课程报告_汇报2分钟.pptx"

NAVY = RGBColor(0x1F, 0x3A, 0x5F)
AMBER = RGBColor(0xE8, 0xA3, 0x3D)
GREEN = RGBColor(0x2E, 0x9E, 0x5B)
RED = RGBColor(0xC0, 0x39, 0x2B)
GRAY = RGBColor(0x5B, 0x66, 0x73)
LIGHT = RGBColor(0xF4, 0xF6, 0xF8)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

FONT = "微软雅黑"
W, H = Inches(13.333), Inches(7.5)


def cn(run, size, bold=False, color=NAVY):
    run.font.name = FONT
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    # 中文字体需要显式设置 eastAsia
    rpr = run._r.get_or_add_rPr()
    from pptx.oxml.ns import qn

    ea = rpr.find(qn("a:ea"))
    if ea is None:
        ea = rpr.makeelement(qn("a:ea"), {})
        rpr.append(ea)
    ea.set("typeface", FONT)


def textbox(slide, left, top, width, height, text, size=20, bold=False, color=NAVY,
            align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, spacing=1.1):
    box = slide.shapes.add_textbox(left, top, width, height)
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    para = tf.paragraphs[0]
    para.alignment = align
    para.line_spacing = spacing
    run = para.add_run()
    run.text = text
    cn(run, size, bold, color)
    return box


def bullets(slide, left, top, width, height, items, size=18, color=NAVY, gap=8):
    box = slide.shapes.add_textbox(left, top, width, height)
    tf = box.text_frame
    tf.word_wrap = True
    for i, item in enumerate(items):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.space_after = Pt(gap)
        para.line_spacing = 1.25
        run = para.add_run()
        run.text = item
        cn(run, size, False, color)
    return box


def accent_line(slide, left, top, width=Inches(1.6), color=AMBER):
    shape = slide.shapes.add_shape(1, left, top, width, Inches(0.06))
    shape.fill.solid()
    shape.fill.fore_color.rgb = color
    shape.line.fill.background()
    return shape


def page_title(slide, title, kicker=None):
    if kicker:
        textbox(slide, Inches(0.9), Inches(0.45), Inches(11.5), Inches(0.35), kicker,
                size=13, color=GRAY)
        top = Inches(0.8)
    else:
        top = Inches(0.55)
    textbox(slide, Inches(0.9), top, Inches(11.6), Inches(0.9), title, size=30, bold=True)
    accent_line(slide, Inches(0.92), top + Inches(0.82), Inches(1.2))


def add_pic(slide, path, left, top, max_w, max_h):
    if not Path(path).exists():
        return None
    from PIL import Image

    with Image.open(path) as im:
        iw, ih = im.size
    scale = min(max_w / iw, max_h / ih)
    return slide.shapes.add_picture(str(path), left, top, int(iw * scale), int(ih * scale))


def blank(prs):
    return prs.slides.add_slide(prs.slide_layouts[6])


def note(slide, text):
    slide.notes_slide.notes_text_frame.text = text


# ---------------------------------------------------------------- 各页


def s1_cover(prs):
    s = blank(prs)
    bg = s.shapes.add_shape(1, 0, 0, W, H)
    bg.fill.solid()
    bg.fill.fore_color.rgb = NAVY
    bg.line.fill.background()

    textbox(s, Inches(1.0), Inches(1.5), Inches(11.3), Inches(0.4),
            "人工智能课程项目 · 汇报", size=16, color=AMBER)
    textbox(s, Inches(1.0), Inches(2.05), Inches(11.3), Inches(1.2),
            "大模型推理路径搜索", size=52, bold=True, color=WHITE)
    textbox(s, Inches(1.0), Inches(3.3), Inches(11.3), Inches(1.2),
            "基于 A*/MCTS 启发式搜索与遗传算法优化的\n知识图谱多跳推理智能体",
            size=22, color=RGBColor(0xD5, 0xDD, 0xE6), spacing=1.3)
    accent_line(s, Inches(1.02), Inches(4.75), Inches(1.6))

    textbox(s, Inches(1.0), Inches(5.2), Inches(11.3), Inches(0.4),
            "汇报人：【填写】　　日期：【填写】", size=15, color=RGBColor(0xB8, 0xC4, 0xD2))
    note(s, "各位老师好。我们做的是把多跳问答，变成知识图谱上的一条路径搜索。")


def s2_problem(prs):
    s = blank(prs)
    page_title(s, "多跳问答不是“查一下”，而是“走几步”", "问题")

    textbox(s, Inches(0.9), Inches(1.75), Inches(6.1), Inches(0.9),
            "“高血压的并发症常用什么药？\n这些药还能治什么病？”", size=22, bold=True)
    textbox(s, Inches(0.9), Inches(2.85), Inches(6.1), Inches(0.4),
            "答案不在一条边上，必须连续走四步。", size=16, color=GRAY)

    chain = [
        ("高血压", 2.55), ("冠心病", 3.5), ("阿司匹林", 4.45), ("心肌梗死", 5.4),
    ]
    labels = ["并发症", "常用药", "还治"]
    for i, (name, _) in enumerate(chain):
        left = Inches(1.0 + i * 2.5)
        box = s.shapes.add_shape(1, left, Inches(4.35), Inches(1.7), Inches(0.72))
        box.fill.solid()
        box.fill.fore_color.rgb = LIGHT
        box.line.color.rgb = NAVY
        box.line.width = Pt(1)
        tf = box.text_frame
        tf.text = ""
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        run = p.add_run()
        run.text = name
        cn(run, 15, True)
        if i < 3:
            arrow = s.shapes.add_textbox(left + Inches(1.72), Inches(4.45), Inches(0.85), Inches(0.4))
            ap = arrow.text_frame.paragraphs[0]
            ap.alignment = PP_ALIGN.CENTER
            r1 = ap.add_run()
            r1.text = "→"
            cn(r1, 20, False, AMBER)
            lab = s.shapes.add_textbox(left + Inches(1.55), Inches(5.12), Inches(1.2), Inches(0.3))
            lp = lab.text_frame.paragraphs[0]
            lp.alignment = PP_ALIGN.CENTER
            r2 = lp.add_run()
            r2.text = labels[i]
            cn(r2, 11, False, GRAY)

    textbox(s, Inches(0.9), Inches(6.0), Inches(11.6), Inches(0.8),
            "难点：分支因子约 10，走 4 步就是上万个候选——盲目搜索会爆炸。",
            size=17, bold=True, color=RED)
    note(s, "比如这个问题，答案不在一条边上，要连续走四步。而每个疾病平均十条出边，"
            "四步就是上万个候选，盲目搜索会直接爆炸。")


def s3_method(prs):
    s = blank(prs)
    page_title(s, "把它变成图上搜索：三套内核，一个接口", "方法")

    cards = [
        ("BFS", "所有路都走一遍", "基线：慢，但只要预算够，一定找得到", GRAY),
        ("A*", "看启发函数挑路走", "主力：同样答对，翻的节点数少一个数量级", GREEN),
        ("MCTS", "随机试走很多次", "对照：奖励稀疏，2000 次模拟才追平", AMBER),
    ]
    for i, (name, sub, desc, color) in enumerate(cards):
        left = Inches(0.9 + i * 4.0)
        card = s.shapes.add_shape(1, left, Inches(1.95), Inches(3.7), Inches(3.3))
        card.fill.solid()
        card.fill.fore_color.rgb = WHITE
        card.line.color.rgb = RGBColor(0xDD, 0xE3, 0xEA)
        card.line.width = Pt(1)
        accent_line(s, left + Inches(0.3), Inches(2.2), Inches(0.9), color)
        textbox(s, left + Inches(0.3), Inches(2.4), Inches(3.1), Inches(0.6), name, size=34, bold=True, color=color)
        textbox(s, left + Inches(0.3), Inches(3.15), Inches(3.1), Inches(0.5), sub, size=15, bold=True)
        textbox(s, left + Inches(0.3), Inches(3.7), Inches(3.1), Inches(1.3), desc, size=13, color=GRAY, spacing=1.3)

    textbox(s, Inches(0.9), Inches(5.55), Inches(11.6), Inches(1.0),
            "三者共用同一份状态、动作、预算与随机种子——否则扩展节点数不可比。",
            size=16, color=NAVY)
    note(s, "所以我们把它建模成状态空间搜索：状态是当前实体和剩余跳数，动作是沿一条边走出去。"
            "在这个接口上实现了三套内核：BFS 作基线，A* 用启发式挑路，MCTS 随机采样。")


def s4_formula(prs):
    s = blank(prs)
    page_title(s, "关键设计：启发函数只做一件事——给节点打置信度", "方法")

    formula = s.shapes.add_shape(1, Inches(0.9), Inches(1.9), Inches(11.5), Inches(1.25))
    formula.fill.solid()
    formula.fill.fore_color.rgb = LIGHT
    formula.line.fill.background()
    tf = formula.text_frame
    tf.text = ""
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    run = p.add_run()
    run.text = "h(s) = k − α · σ(s)　　f = g + h = K − α·σ"
    cn(run, 30, True, NAVY)

    bullets(s, Inches(0.95), Inches(3.45), Inches(7.3), Inches(2.6), [
        "k 是剩余跳数，可采纳；σ 是“这个节点通向答案”的置信度",
        "α = 0 时 f 恒为常数，A* 退化成 BFS——用来证明“有 h ≠ h 有用”",
        "6 个权重交给遗传算法进化，40 代、56 秒",
        "结果：扩展数 24.5 → 14.7，主信号从“类型匹配”变成“关系-问句重叠”",
    ], size=15, gap=10)

    add_pic(s, FIG / "fig_ga.png", Inches(8.45), Inches(3.35), Inches(4.1), Inches(2.9))
    note(s, "关键是这个公式：启发值等于剩余跳数减去置信度。系数取零时它退化成 BFS，"
            "这给了我们一个干净的对照组。六个权重交给遗传算法去调，四十代之后，"
            "扩展数从二十四点五降到十四点七。")


def s5_llm(prs):
    s = blank(prs)
    page_title(s, "大模型能帮忙，但绝不能让它剪枝", "引导")

    textbox(s, Inches(0.9), Inches(1.85), Inches(5.4), Inches(0.4), "合法性判断的误剪率", size=15, color=GRAY)
    textbox(s, Inches(0.9), Inches(2.2), Inches(2.6), Inches(1.0), "35%", size=64, bold=True, color=RED)
    textbox(s, Inches(3.5), Inches(2.35), Inches(2.9), Inches(0.9),
            "严格提示下，三分之一的\n正确路径被判成非法", size=13, color=GRAY, spacing=1.3)

    textbox(s, Inches(6.9), Inches(1.85), Inches(5.4), Inches(0.4), "换成宽松提示后", size=15, color=GRAY)
    textbox(s, Inches(6.9), Inches(2.2), Inches(2.6), Inches(1.0), "0%", size=64, bold=True, color=GREEN)
    textbox(s, Inches(9.5), Inches(2.35), Inches(2.9), Inches(0.9),
            "但对错误动作的拒绝率\n也从 70% 掉到 37%", size=13, color=GRAY, spacing=1.3)

    accent_line(s, Inches(0.92), Inches(3.75), Inches(11.4), RGBColor(0xDD, 0xE3, 0xEA))

    bullets(s, Inches(0.95), Inches(3.95), Inches(11.4), Inches(2.2), [
        "打分有信号但不够强：根节点 top-1 命中 53.8%（随机约 14%）",
        "接入搜索后全量 +1.8%，分跳数看：2 跳 −18%、3 跳 +28%、4 跳 −4%",
        "结论：只做软打分，不做硬剪枝；同样的结论也适用于机器学习打分器",
    ], size=15, gap=10)
    note(s, "大模型能不能引导？我们做了逐边审计。严格提示下，它把三成五的正确路径判成非法；"
            "换宽松提示，误剪率归零，但它对错误动作也不再拒绝。所以只能软打分，不能剪枝。")


def s6_result(prs):
    s = blank(prs)
    page_title(s, "结果：准确率不变，扩展节点数降到 1/7", "实验")

    textbox(s, Inches(0.9), Inches(1.8), Inches(2.2), Inches(0.4), "平均扩展节点数", size=14, color=GRAY)
    textbox(s, Inches(0.85), Inches(2.15), Inches(2.4), Inches(1.2), "88.9", size=54, bold=True, color=GRAY)
    textbox(s, Inches(2.55), Inches(2.75), Inches(0.8), Inches(0.5), "→", size=32, color=AMBER)
    textbox(s, Inches(3.15), Inches(2.15), Inches(2.6), Inches(1.2), "12.34", size=54, bold=True, color=GREEN)
    textbox(s, Inches(0.9), Inches(3.35), Inches(4.6), Inches(0.5), "准确率全程 100%　−86%", size=17, bold=True, color=NAVY)

    add_pic(s, FIG / "fig_budget.png", Inches(5.6), Inches(1.75), Inches(7.1), Inches(3.6))

    textbox(s, Inches(0.9), Inches(4.3), Inches(4.6), Inches(1.6),
            "预算收紧时差距更大：\n预算 50 次 → BFS 54% vs A* 88%", size=14, color=GRAY, spacing=1.3)

    textbox(s, Inches(0.9), Inches(5.9), Inches(11.8), Inches(0.9),
            "不是同样的题做得更快，而是小得多的预算下还能做对。",
            size=20, bold=True, color=NAVY)
    note(s, "结果：准确率全程百分之百，平均扩展节点数从八十八点九降到十二点三四。"
            "预算只给五十次时，BFS 剩五成四，A* 还有八成八。不是更快，是预算小得多还能做对。")


def s7_conclusion(prs):
    s = blank(prs)
    page_title(s, "三条结论", "总结")

    items = [
        ("01", "确定性的硬约束最值钱", "把“最后一跳必须是答案类型”写成剪枝，扩展数再降 16%", GREEN),
        ("02", "加模块 ≠ 加信息", "机器学习、大模型、软降权都没有增益，全混合反而最差", RED),
        ("03", "智能体把准确率保住了", "不知道跳数也能 100% 答对，代价是 3.6 倍扩展量", NAVY),
    ]
    for i, (num, title, desc, color) in enumerate(items):
        top = Inches(1.95 + i * 1.45)
        textbox(s, Inches(0.9), top, Inches(0.9), Inches(0.8), num, size=28, bold=True, color=color)
        textbox(s, Inches(1.85), top - Inches(0.05), Inches(4.6), Inches(0.5), title, size=20, bold=True)
        textbox(s, Inches(6.5), top, Inches(6.0), Inches(0.9), desc, size=14, color=GRAY, spacing=1.25)

    textbox(s, Inches(0.9), Inches(6.5), Inches(11.6), Inches(0.5),
            "代码、数据、报告与可视化均已开源可复现。谢谢老师。", size=14, color=GRAY)
    note(s, "三条结论：确定性的硬约束最值钱；加模块不等于加信息，机器学习和大模型都没有增益；"
            "智能体在不知道跳数时也能全对，代价是三点六倍扩展量。谢谢老师。")


def main():
    prs = Presentation()
    prs.slide_width, prs.slide_height = W, H

    for fn in (s1_cover, s2_problem, s3_method, s4_formula, s5_llm, s6_result, s7_conclusion):
        fn(prs)

    prs.save(OUT)
    print(f"已生成：{OUT}")
    print(f"共 {len(prs.slides)} 页")


if __name__ == "__main__":
    main()
