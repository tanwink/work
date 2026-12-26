"""生成课程报告 Word 文档（python-docx）。

运行（使用带 python-docx 的运行时）：
    <bundled python> scripts/build_report.py
产物：课程报告_大模型推理路径搜索.docx
"""

from __future__ import annotations

import re
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "experiments" / "results" / "figs"
VIZ = ROOT / "experiments" / "results" / "viz"
OUT = ROOT / "课程报告_大模型推理路径搜索.docx"

SONG, HEI = "宋体", "黑体"
BODY_PT = 12
TITLE = "大模型推理路径搜索"
SUBTITLE = "基于 A*/MCTS 启发式搜索与遗传算法优化的知识图谱多跳推理智能体设计"


# ---------------------------------------------------------------- 基础设施


def set_cn(run, font=SONG, size=BODY_PT, bold=None, color=None):
    run.font.name = font
    run.font.size = Pt(size)
    if bold is not None:
        run.font.bold = bold
    if color:
        run.font.color.rgb = RGBColor(*color)
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    rfonts.set(qn("w:eastAsia"), font)
    rfonts.set(qn("w:ascii"), font)
    rfonts.set(qn("w:hAnsi"), font)


def setup_styles(doc: Document):
    normal = doc.styles["Normal"]
    normal.font.name = SONG
    normal.font.size = Pt(BODY_PT)
    normal.element.rPr.rFonts.set(qn("w:eastAsia"), SONG)
    pf = normal.paragraph_format
    pf.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
    pf.space_before = Pt(0)
    pf.space_after = Pt(3)

    for name, size, before, after in (
        ("Heading 1", 16, 18, 8),
        ("Heading 2", 14, 12, 6),
        ("Heading 3", 12, 8, 4),
    ):
        st = doc.styles[name]
        st.font.name = HEI
        st.font.size = Pt(size)
        st.font.bold = True
        st.font.color.rgb = RGBColor(0, 0, 0)
        st.element.rPr.rFonts.set(qn("w:eastAsia"), HEI)
        st.paragraph_format.space_before = Pt(before)
        st.paragraph_format.space_after = Pt(after)
        st.paragraph_format.line_spacing = 1.3


def _add_rich(p, text, font=SONG, size=BODY_PT):
    """把 **加粗** 解析成真正的加粗 run，避免星号出现在 Word 里。"""
    for part in re.split(r"(\*\*.+?\*\*)", text):
        if not part:
            continue
        bold = part.startswith("**") and part.endswith("**") and len(part) > 4
        r = p.add_run(part[2:-2] if bold else part)
        set_cn(r, font, size, True if bold else None)


def para(doc, text, indent=True, size=BODY_PT, align=WD_ALIGN_PARAGRAPH.JUSTIFY, space_after=3):
    p = doc.add_paragraph()
    p.alignment = align
    p.paragraph_format.space_after = Pt(space_after)
    if indent:
        p.paragraph_format.first_line_indent = Pt(size * 2)
    _add_rich(p, text, size=size)
    return p


def h1(doc, text):
    p = doc.add_heading(level=1)
    r = p.add_run(text)
    set_cn(r, HEI, 16, True)
    return p


def h2(doc, text):
    p = doc.add_heading(level=2)
    r = p.add_run(text)
    set_cn(r, HEI, 14, True)
    return p


def h3(doc, text):
    p = doc.add_heading(level=3)
    r = p.add_run(text)
    set_cn(r, HEI, 12, True)
    return p


def bullet(doc, text):
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.line_spacing = 1.3
    _add_rich(p, text)
    return p


def shade(cell, fill="F2F2F2"):
    tcpr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:fill"), fill)
    tcpr.append(shd)


TEXT_WIDTH_CM = 15.6  # A4 21cm 减左右各 2.6cm 页边距


def fit_widths(widths):
    """列宽合计超过正文宽度时等比缩放，避免表格溢出页边距。"""
    total = sum(widths)
    if total <= TEXT_WIDTH_CM:
        return widths
    k = TEXT_WIDTH_CM / total
    return [round(w * k, 2) for w in widths]


def table(doc, headers, rows, widths=None, font_size=9, caption=None):
    if widths:
        widths = fit_widths(list(widths))
    t = doc.add_table(rows=1, cols=len(headers))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    hdr = t.rows[0].cells
    for i, text in enumerate(headers):
        hdr[i].text = ""
        p = hdr[i].paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(text)
        set_cn(r, HEI, font_size, True)
        shade(hdr[i])
    for row in rows:
        cells = t.add_row().cells
        for i, val in enumerate(row):
            cells[i].text = ""
            p = cells[i].paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if i > 0 else WD_ALIGN_PARAGRAPH.LEFT
            _add_rich(p, str(val), font=SONG, size=font_size)
    if widths:
        for i, w in enumerate(widths):
            for row in t.rows:
                row.cells[i].width = Cm(w)
    if caption:
        cap = doc.add_paragraph()
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cap.paragraph_format.space_after = Pt(6)
        r = cap.add_run(caption)
        set_cn(r, SONG, 10.5, True)
    return t


def figure(doc, path, caption, width_cm=15.0):
    if not Path(path).exists():
        return
    width_cm = min(width_cm, TEXT_WIDTH_CM)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.add_run().add_picture(str(path), width=Cm(width_cm))
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.space_after = Pt(10)
    r = cap.add_run(caption)
    set_cn(r, SONG, 10.5, True)


def add_page_number(section):
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    for instr in ("begin", "PAGE", "end"):
        if instr == "PAGE":
            fld = OxmlElement("w:instrText")
            fld.set(qn("xml:space"), "preserve")
            fld.text = " PAGE "
            run._r.append(fld)
        else:
            fldchar = OxmlElement("w:fldChar")
            fldchar.set(qn("w:fldCharType"), instr)
            run._r.append(fldchar)
    set_cn(run, SONG, 9)


# ---------------------------------------------------------------- 正文


def cover(doc: Document):
    for _ in range(3):
        doc.add_paragraph()

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(TITLE)
    set_cn(r, HEI, 26, True)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(30)
    r = p.add_run("——" + SUBTITLE)
    set_cn(r, HEI, 13, False)

    info = [
        ("课程名称", "大模型推理路径搜索"),
        ("项目类型", "知识图谱多跳推理智能体"),
        ("小组成员", "【填写：姓名 / 学号，最多 5 人】"),
        ("项目管理员", "【填写】"),
        ("提交日期", "【填写】"),
    ]
    t = doc.add_table(rows=0, cols=2)
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for k, v in info:
        cells = t.add_row().cells
        cells[0].width = Cm(4)
        cells[1].width = Cm(9)
        for cell, text, bold in ((cells[0], k, True), (cells[1], v, False)):
            cell.text = ""
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            r = p.add_run(text)
            set_cn(r, SONG, 12, bold)

    doc.add_page_break()


def abstract(doc: Document):
    h1(doc, "摘　要")
    para(
        doc,
        "多跳问答要求模型沿知识图谱连续走多步才能得到答案，其困难在于搜索空间随跳数呈指数增长、"
        "而可用信息极其稀疏。本文将多跳问答建模为状态空间搜索：状态为（当前实体、已走路径、剩余跳数），"
        "动作为沿一条关系边前进一步，目标为在恰好 K 跳处落到答案实体。在此框架上实现了广度优先搜索、"
        "A* 与蒙特卡洛树搜索三套内核，并依次引入三类引导：用遗传算法优化启发函数的权重，"
        "用大语言模型对搜索树节点打分，用逻辑回归与专家规则约束高风险分支；最终把上述组件编排为一个"
        "能够自主决定跳数、判断失败原因并给出自然语言解释的推理智能体。",
    )
    para(
        doc,
        "在自建的疾病诊断知识图谱（5 914 个实体、27 821 条三元组）与 450 道 2~4 跳问答上，"
        "A* 在保持 100% 准确率的同时把平均扩展节点数从盲目搜索的 88.9 降到 12.3（降低 86.1%）；"
        "遗传算法使手写启发函数的扩展数再降 40%；蒙特卡洛树搜索需 2000 次模拟才能追平 A* 的准确率。"
        "对 20 道题的逐边审计显示，大语言模型对路径合法性判断的误剪率高达 35%，"
        "而其打分在根节点上的 top-1 命中率仅为 53.8%，因此只用于软打分而不用于剪枝。"
        "智能体在不知道跳数的条件下仍达到 100% 准确率，代价是 3.6 倍的扩展量。",
    )
    para(
        doc,
        "实验得出的核心结论是：决定搜索效率的是启发式所携带的信息量，而不是模块的数量——"
        "在本文的设定下，确定性的类型约束贡献了全部可复现的收益，"
        "而机器学习打分与大模型打分都因为打乱已调优的排序而没有带来提升。",
    )
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(10)
    r = p.add_run("关键词：")
    set_cn(r, HEI, BODY_PT, True)
    r = p.add_run("知识图谱；多跳问答；A* 搜索；蒙特卡洛树搜索；遗传算法；大语言模型；推理智能体")
    set_cn(r, SONG, BODY_PT)

    doc.add_page_break()


def toc(doc: Document):
    h1(doc, "目　录")
    items = [
        ("1  绪论", 0), ("2  相关工作", 0), ("3  问题形式化", 0),
        ("4  数据与知识图谱", 0), ("5  搜索内核", 0),
        ("6  启发函数与遗传算法优化", 0), ("7  大语言模型作为搜索辅助", 0),
        ("8  学习评估器与专家规则", 0), ("9  推理智能体", 0),
        ("10  实验", 0), ("11  讨论", 0), ("12  局限与展望", 0),
        ("13  结论", 0), ("参考文献", 0), ("附录 A  复现方式", 0),
        ("附录 B  交付物清单", 0),
    ]
    for text, level in items:
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.left_indent = Pt(level * 18)
        r = p.add_run(text)
        set_cn(r, SONG, 12)
    doc.add_page_break()


def sec_intro(doc):
    h1(doc, "1  绪论")

    h2(doc, "1.1  研究背景")
    para(doc, "知识图谱以三元组的形式存储事实，是结构化知识的常见载体。很多真实问题无法在单条边上得到回答，"
              "例如“高血压的并发症常用什么药，这些药还能治什么病”，必须沿“疾病—并发症—药物—适应症”连续走三步。"
              "这类问题被称为多跳问答（multi-hop question answering）。")
    para(doc, "一种流行的做法是让大语言模型直接生成答案。但模型容易把参数化记忆与图谱事实混淆，"
              "且给出的推理链无法验证。本文采用相反的思路：**不让模型直接输出答案**，"
              "而是把答案的产生交给可验证的图搜索，让模型只对搜索过程中的节点作评估。"
              "这样每一条结论都能对应图上一条真实存在的路径。")

    h2(doc, "1.2  三个核心挑战")
    para(doc, "（1）组合爆炸。设平均分支因子为 b、跳数为 K，盲目搜索需要展开 O(b^K) 个节点。"
              "本文图谱的疾病节点平均出度为 10.45，四跳时盲目搜索的候选量级达到数千。")
    para(doc, "（2）启发式从何而来。多跳问答没有天然的距离度量：在到达答案之前，无法判断当前实体离答案有多远。"
              "手写启发函数依赖经验，其权重是否合理缺乏依据。")
    para(doc, "（3）外部信号是否可靠。大语言模型能提供语义先验，但它也会自信地把正确路径判为错误。"
              "如何量化这种风险，并据此决定“让它做什么、不让它做什么”，是本文重点回答的问题。")

    h2(doc, "1.3  主要工作")
    for text in [
        "将多跳问答形式化为状态空间搜索，给出状态、动作、转移、目标与代价的完整定义，"
        "并指出“目标必须落在第 K 层”这一约束对评测口径的决定性影响。",
        "实现 BFS、A*、蒙特卡洛树搜索三套共享接口的内核，保证三者在同一问题实例上可比。",
        "提出以“剩余跳数减去置信度”构造启发函数（h = k − ασ），使 A* 的 f 值恰好化简为 K − ασ，"
        "并用遗传算法优化其权重。",
        "构建大语言模型的三角色接入层（合法性校验、路径打分、自然语言解释），"
        "以缓存、预算、schema 校验与回退四道闸门保证其失效不影响搜索，并通过误剪率审计给出使用边界。",
        "训练路径价值分类器并搭建专家规则引擎，通过消融实验说明“确定性硬约束有效、不确定性软约束有害”。",
        "在上述组件之上实现一个推理智能体：自主假设跳数、区分两类失败、命中后补充规则检查与解释。",
    ]:
        bullet(doc, text)

    h2(doc, "1.4  报告组织")
    para(doc, "第 2 章介绍相关工作；第 3 章给出形式化定义；第 4 章描述数据构建；第 5 至第 9 章依次介绍搜索内核、"
              "启发函数与遗传算法、大模型辅助、学习评估器与专家规则、以及智能体层；第 10 章给出实验；"
              "第 11 章讨论三个核心问题；第 12、13 章为局限与结论。")


def sec_related(doc):
    h1(doc, "2  相关工作")
    h2(doc, "2.1  知识图谱多跳问答")
    para(doc, "MetaQA 等数据集把多跳问答组织为一跳、两跳、三跳的分层任务，并给出标准路径，"
              "使“沿路径搜索”成为可评测的问题。后续工作多采用“先检索子图、再在子图上推理”的两阶段范式。"
              "本文关注的是第二阶段：在给定子图上如何高效地找到一条正确路径。")
    h2(doc, "2.2  启发式搜索")
    para(doc, "A* 通过在代价 g 之外叠加启发估计 h 来引导扩展顺序，当 h 不高估真实剩余代价（可采纳）时保证最优。"
              "本文的特殊之处在于 h 的设计：多跳问答中“剩余跳数”本身就是一个可采纳的下界，"
              "因此把置信度作为对下界的乐观修正，得到 h = k − ασ。")
    h2(doc, "2.3  蒙特卡洛树搜索")
    para(doc, "UCT 通过“访问次数 + 价值估计”平衡探索与利用，在博弈类问题上取得了巨大成功。"
              "其成立前提是能够廉价地模拟并获得有意义的奖励信号。本文验证了它在奖励稀疏、"
              "深度很浅、状态图为有向无环图的知识图谱推理任务上并不占优。")
    h2(doc, "2.4  进化算法调参")
    para(doc, "遗传算法适合优化维数不高、目标函数不可导的参数向量。本文将启发函数的权重与乐观系数编码为"
              "6 维实数染色体，以适应度（成功率与扩展量的加权）驱动进化。")
    h2(doc, "2.5  大语言模型作为推理辅助")
    para(doc, "思维链提示让模型显式输出中间步骤，但其步骤仍不可验证。另一条路线（如 ReAct）让模型调用外部工具，"
              "把事实查询交给可验证的检索。本文属于后者：模型只对“当前路径是否可能通向答案”打分，"
              "不接触答案集合，从而在接口层面杜绝“模型直接答题”。")
    h2(doc, "2.6  智能体")
    para(doc, "智能体通常被描述为“能够感知环境、做出决策并采取行动的系统”。本文将搜索内核、规则引擎与模型打分"
              "封装为工具，用一个显式的“观察—决策—行动”循环把它们编排起来，使系统能够在不知道跳数时自行试错。")


def sec_formal(doc):
    h1(doc, "3  问题形式化")
    para(doc, "本章给出可执行的形式化定义。记知识图谱 G = (E, R, T)，其中 T ⊆ E × R × E 为三元组集合；"
              "给定问题 q、主题实体 e_q、跳数预算 K 与答案集合 A_q ⊆ E。")
    h2(doc, "3.1  状态")
    para(doc, "状态记为 s = (e, π, k)，其中 e 为当前实体，π 为已走过的边序列，k 为剩余跳数（初始为 K）。"
              "把路径 π 放进状态是必要的：一方面用于防环，另一方面它本身就是搜索要交付的“推理链”。")
    h2(doc, "3.2  动作与合法性")
    para(doc, "动作定义为一条出边 a = (r, e′)，满足 (e, r, e′) ∈ T。合法性分两层：结构层要求 k > 0 且 e′ 未在 π 中出现；"
              "引导层包括类型约束、枢纽惩罚与大模型校验，它们通过回调注入而不写死在形式化中，"
              "以保证消融实验只需改配置而非改代码。")
    h2(doc, "3.3  转移、代价与目标")
    para(doc, "转移为 T(s, a) = (e′, π ⊕ (e, r, e′), k − 1)，代价为单位代价。目标判定为：e ∈ A_q、类型匹配，且 **k = 0**。")
    para(doc, "最后一条约束是在实验中被“逼”出来的。初始版本允许“命中答案即成功”，结果 40 道两跳题里有 8 道"
              "在一跳就命中，平均扩展数从 89 掉到 51，准确率虚高到 100%。原因在于答案集合是“某形状可达终点的并集”，"
              "其中部分实体同时也被更短的路径连通。加入 k = 0 约束后，题目才真正要求走满 K 跳。")
    h2(doc, "3.4  状态去重")
    para(doc, "完整状态含路径，直接用它去重等于不做去重。本文以 (e, k) 作为访问签名：剩余跳数相同的同一实体，"
              "未来可达集合完全一致。代价是同一实体会在不同深度被重复扩展——这正是冗余扩展率（R1）所度量的浪费。")
    h2(doc, "3.5  三个设计取舍")
    for text in [
        "动作粒度取“边”而非“下一个实体”。后者把关系合法性与实体选择混在一起，规则与模型校验都失去作用点，"
        "且分支数退化为实体总数。",
        "启发函数统一写成 h = k − ασ。它同时给了 A* 一个可解释的排序规则，也给了遗传算法一个 6 维的搜索空间。",
        "评测口径先于算法实现。本文在实现内核之前先固定了六项指标的定义，避免“同一张表两种算法”。",
    ]:
        bullet(doc, text)


def sec_data(doc):
    h1(doc, "4  数据与知识图谱")
    h2(doc, "4.1  Schema")
    para(doc, "本文采用 5 类实体、9 种关系（5 条正向、2 条逆关系、2 条合成关系）。表 4-1 给出各类实体的规模。")
    table(doc, ["实体类型", "含义", "规模", "示例"],
          [["Disease", "疾病", "1370", "青光眼"],
           ["Symptom", "症状", "1989", "乏力"],
           ["Drug", "药物", "1604", "托吡卡胺滴眼液"],
           ["Examination", "检查", "902", "眼底检查"],
           ["Department", "科室", "49", "心内科"]],
          widths=[3, 3, 2.5, 5], caption="表 4-1  实体类型与规模")
    table(doc, ["关系", "头 → 尾", "边数", "说明"],
          [["has_symptom", "疾病 → 症状", "5134", "基础边"],
           ["treated_by", "疾病 → 药物", "3584", "基础边"],
           ["has_complication", "疾病 → 疾病", "1596", "多跳链核心边"],
           ["belongs_to", "疾病 → 科室", "1369", ""],
           ["needs_exam", "疾病 → 检查", "2637", ""],
           ["symptom_of", "症状 → 疾病", "5134", "逆关系"],
           ["drug_for", "药物 → 疾病", "3584", "逆关系"],
           ["has_side_effect", "药物 → 症状", "3208", "合成边"],
           ["contraindication", "药物 → 疾病", "1575", "合成边"]],
          widths=[3.8, 3.6, 2, 5], caption="表 4-2  关系与边数")

    h2(doc, "4.2  数据来源与清洗")
    para(doc, "原始图谱为公开的中文医疗知识图谱，含 8 808 条疾病记录。清洗规则包括：全角转半角、去除噪声词、"
              "丢弃含句末标点的句子片段、丢弃括号不配对的截断片段、人工剔除混入症状字段的人名（如“驻站医”曾与数十种疾病相连）。"
              "此外，同一名称可能在不同字段中指向不同实体（如“昏迷”既是症状也是并发症），"
              "本文采用带类型前缀的实体标识（Symptom:昏迷 与 Disease:昏迷 并存），"
              "避免强制二选一造成的大规模边丢失。")
    h2(doc, "4.3  子图抽取")
    para(doc, "原始图谱共 21 984 个类型化实体、294 697 条三元组，直接使用会使盲目搜索不可行。本文的抽取流程为："
              "选取 700 个疾病作为锚点（要求症状不少于 2 个且有推荐药），取锚点及其一跳邻居、"
              "以及并发症的一跳邻居作为实体范围，再按病种配额抽样（症状 4、药物 3、检查 2、科室 1、并发症 3）。"
              "最终得到 5 914 个实体、27 821 条三元组，疾病平均出度 10.45，为单一连通分量。")
    para(doc, "配额抽样是一个必须说明的取舍：全量关系时平均分支因子约 22，四跳盲目搜索约 23 万候选，基线无法运行；"
              "配额后降到 10.45。这不是为了让基线好看，而是让“盲目搜索”成为一个可执行、可测量的对照组——"
              "否则“启发式更高效”这句话没有参照物。")
    h2(doc, "4.4  问答集")
    para(doc, "问题由模板从图中精确枚举生成：对每种关系形状枚举全部路径，答案取可达终点的并集（去重、排除起点、"
              "上限 20 个），每题保留至多 5 条标准路径。共 15 种形状、450 道题，其中两跳 200 道、三跳 160 道、四跳 90 道。")
    table(doc, ["跳数", "形状数", "题数", "示例"],
          [["2", "6", "200", "“{X}的并发症常用什么药？”"],
           ["3", "5", "160", "“{X}的并发症常用什么药？这些药还用于治疗哪些疾病？”"],
           ["4", "4", "90", "“出现 {X} 症状可能是什么病？该病并发症用什么药？还治什么病？”"]],
          widths=[1.5, 1.8, 1.5, 11], caption="表 4-3  问答集构成")
    h2(doc, "4.5  数据划分")
    para(doc, "按主题实体分层划分为训练/验证/测试 = 270/90/90。同一实体的问题必须落在同一划分中："
              "若随机按题划分，同一疾病会同时出现在训练与测试，遗传算法相当于在见过的实体上被“验证”，过拟合会被系统性掩盖。"
              "实测三个划分的主题实体零重叠，跳数分布一致。")
    h2(doc, "4.6  合成边的说明")
    para(doc, "源数据缺少副作用与禁忌两类关系，但二者承载关键功能：副作用还原了四跳题型的终点，"
              "禁忌是规则引擎识别高风险分支的作用对象。本文按规则合成 4 783 条边"
              "（副作用：从症状库采样并排除该药所治疾病的症状；禁忌：取所治疾病的并发症），"
              "全部登记在独立文件中，报告中始终按“真实边 + 合成边”两行分别统计。")


def sec_kernels(doc):
    h1(doc, "5  搜索内核")
    h2(doc, "5.1  统一接口")
    para(doc, "三套内核共享同一个问题接口（初始状态、动作、转移、目标、代价）与同一份过程记录结构，"
              "确保扩展节点数、生成节点数、路径长度等指标在同一口径下可比。")
    h2(doc, "5.2  广度优先搜索")
    para(doc, "以双端队列逐层扩展，配合 (e, k) 去重。它在有限深度内完备且最优（单位代价下最短路径），"
              "但需要展开所有深度小于 K 的节点，是本文所有方法的对照组。")
    h2(doc, "5.3  A* 搜索")
    para(doc, "取 f(s) = g(s) + h(s)。代入 h = k − ασ 后，f 化简为 K − ασ——与深度无关，"
              "这意味着 A* 实际上完全按置信度 σ 排序。这不是实现缺陷，而是“剩余跳数本身可采纳”带来的必然结果。"
              "当 f 相同时，优先扩展剩余跳数更大（更浅）的节点，于是 α = 0 时 A* 严格退化为层序扩展，"
              "这一性质被用作对照组 C2：它有 A* 的代码路径却没有有效信息，用来证明收益来自 σ 而非优先队列。")
    h2(doc, "5.4  蒙特卡洛树搜索")
    para(doc, "实现 UCT 四阶段（选择、扩展、模拟、回溯）。选择阶段按 UCT 公式挑选子节点："
              "UCT = Q/N + c·√(ln N_parent / N)，其中 Q 为累计奖励、N 为访问次数，探索常数 c 取 1.4。"
              "奖励定义为“恰好第 K 层落在答案上取 1，其余取 0”。"
              "预算语义与前两者不同：max_expanded 在此表示模拟次数，成本大头是 roll-out 步数。")
    h2(doc, "5.5  可比性保障")
    for text in [
        "同一份问题实例与同一份图索引；",
        "同一去重语义与同一预算上限；",
        "同一随机种子集合，MCTS 的 roll-out 可复现；",
        "失败题一律计入平均扩展数，否则“答不出来就少扩展”的配置会虚高。",
    ]:
        bullet(doc, text)


def sec_ga(doc):
    h1(doc, "6  启发函数与遗传算法优化")
    h2(doc, "6.1  特征设计")
    para(doc, "启发函数的置信度 σ 由一个 5 维特征向量经 sigmoid 得到，特征定义见表 6-1。")
    table(doc, ["编号", "特征", "含义"],
          [["f₁", "类型匹配", "末实体类型是否等于问句期望的答案类型"],
           ["f₂", "关系-问句重叠", "路径上各关系的中文关键词有多少出现在问句里"],
           ["f₃", "出度惩罚", "末实体出度经对数归一化，抑制枢纽噪声"],
           ["f₄", "深度进度", "已走跳数 / K"],
           ["f₅", "重复度", "路径内实体重复比例（防环后恒为 0）"]],
          widths=[1.6, 4, 10], caption="表 6-1  启发函数的特征")

    h2(doc, "6.2  公式与可采纳性")
    para(doc, "σ(s) = sigmoid(w·φ(s))，h(s) = k − α·σ(s)。由于 σ ∈ [0,1] 且 α ≤ 1，恒有 h ≤ k ≤ h*，"
              "即启发函数始终可采纳。这意味着 A* 的失败并不来自“高估剩余代价”，而来自预算截断："
              "当 σ 把大量死路判成高分时，优先级队列被高分死路占据，在有限预算内走不到正确节点。")

    h2(doc, "6.3  遗传算法设计")
    table(doc, ["项目", "设定"],
          [["染色体", "5 个特征权重（[-3,3]）+ 乐观系数 α（[0,1]），共 6 个实数基因"],
           ["种群 / 代数", "30 / 40（连续 8 代无提升则早停）"],
           ["选择 / 交叉", "锦标赛 k = 3 / BLX-α，概率 0.8"],
           ["变异 / 精英", "高斯变异 σ = 0.1，概率 0.2 / 保留 2 个"],
           ["适应度", "F = 成功率 − λ·min(扩展数 / BFS 扩展数, 3)，λ = 0.3"]],
          widths=[3, 13], caption="表 6-2  遗传算法参数")
    para(doc, "适应度做了两处必要处理。其一是归一化：扩展数在数百量级，直接与成功率相加会让步数项淹没成功率，"
              "遗传算法会进化出“什么都不扩展”的退化个体。其二是截断：坏个体会把预算跑满，不截断则惩罚项会压倒一切。")

    h2(doc, "6.4  优化结果")
    para(doc, "40 代进化用时 56 秒。验证集平均扩展数由 27.6 降至 15.7，测试集由 24.5 降至 14.7，"
              "有效分支因子由 2.30 降至 2.11。图 6-1 给出收敛曲线：验证集与测试集同步下降，未出现发散。")
    figure(doc, FIG / "fig_ga.png", "图 6-1  GA 优化 h(n) 的收敛曲线")
    table(doc, ["特征", "手工权重", "GA 权重", "变化"],
          [["f₁ 类型匹配", "2.00", "0.37", "大幅下降"],
           ["f₂ 关系-问句重叠", "1.00", "2.76", "成为主信号"],
           ["f₃ 出度惩罚", "−0.80", "−0.69", "基本不变"],
           ["f₄ 深度进度", "0.30", "−0.17", "符号翻转"],
           ["f₅ 重复度", "−1.50", "0.11", "趋近于 0"],
           ["α 乐观系数", "0.90", "0.69", "下降"]],
          widths=[4, 3, 3, 6], caption="表 6-3  手工权重与 GA 权重的对比")

    h2(doc, "6.5  权重解读")
    para(doc, "三个现象值得注意。第一，f₅ 被进化到 0 是正确的：防环开启后该特征恒为 0，对排序没有贡献，"
              "遗传算法把它识别成了噪声。第二，主信号由“类型匹配”转移到了“关系-问句重叠”："
              "类型匹配是 0/1 的粗信号，在中间层几乎全为 0，区分度低；而“问句问的是药还是症状”直接决定该走哪条边。"
              "第三，f₄ 的权重符号翻转为负，相当于抑制过深的节点，避免过早深入一条错误分支。")
    para(doc, "还需要指出一个诚实的观察：初始种群由手工个体与 29 个随机个体组成，"
              "第 0 代的最优个体（随机采样得到）就已经比手工权重好 26%。"
              "因此“手工 24.5 → GA 14.7”这 40% 的收益应当拆成两段：手工权重本身偏离最优，"
              "遗传算法真正贡献的是从 18.1 到 14.7（约 19%）。")

    h2(doc, "6.6  过拟合分析")
    para(doc, "6 个基因、90 道验证题的参数样本比约为 1:15，属于中等风险。40 代内未观察到验证集与测试集发散，"
              "但这不等于“遗传算法不会过拟合”，而是“搜索空间还太小、代数还不够”。"
              "当第 7、8 章把机器学习分数与大模型分数接入特征后，该结论必须重新验证。")


def sec_llm(doc):
    h1(doc, "7  大语言模型作为搜索辅助")
    h2(doc, "7.1  三个角色")
    table(doc, ["角色", "输入", "输出", "是否参与搜索"],
          [["合法性校验", "问句 + 已走路径 + 候选动作", "legal ∈ {0,1}", "是（默认只降分）"],
           ["路径打分", "问句 + 已走路径 + 剩余跳数 + 答案类型", "score ∈ [0,1]", "是（作为 h 的一项）"],
           ["自然语言解释", "问句 + 路径 + 答案名", "一句中文说明", "否（仅用于报告）"]],
          widths=[3, 7, 3, 3], caption="表 7-1  LLM 的三个角色")
    para(doc, "硬性红线是不让答案进入上下文：三个 prompt 构造函数都不接收答案集合，"
              "从接口层面而非提示词层面杜绝“模型直接答题”。")

    h2(doc, "7.2  四道工程闸门")
    for text in [
        "缓存：以（模型、角色、系统提示、用户提示）的哈希为键，重复实验零成本；",
        "预算：每题默认 40 次查询，超出则回退中性值；",
        "校验：输出必须是约定 JSON，不符则重试一次；",
        "回退：合法性默认放行、分数默认 0.5、解释默认空串，保证模型失效不改变原有排序。",
    ]:
        bullet(doc, text)
    para(doc, "预算按“查询次数”而非“API 调用次数”计，这一细节来自一次事故："
              "初版只在真实调用时扣预算，导致热缓存下能问更多状态，同一配置在冷、热缓存下跑出了 15.80 与 13.17 两个结果。"
              "改为按查询计数后结果稳定。")

    h2(doc, "7.3  审计结果")
    para(doc, "在测试集前 20 题（40 条标准路径边）上做逐边审计，结果见表 7-2。")
    table(doc, ["prompt 变体", "误剪率（标准边被判非法）", "错误动作拒绝率"],
          [["严格版（“是否与问题语义一致”）", "35.0%（14/40）", "70.4%（69/98）"],
           ["宽松版（“是否可能通向答案”）", "0.0%（0/40）", "36.7%（36/98）"]],
          widths=[7, 5, 4], caption="表 7-2  合法性判断的查准/查全权衡")
    para(doc, "严格版把三分之一的正确路径判为非法，理由听上去都很合理（如“痴呆治疗药非精神障碍并发症通用药”）——"
              "它实际上在回答“这是不是最佳下一步”，而不是“这一步是否合法”。"
              "宽松版明确要求“方向不冲突即合法”，误剪率降到 0，但对错误动作的拒绝率也降到 36.7%。"
              "这是一个典型的查准与查全的权衡：**要么杀掉正确路径，要么几乎不剪枝**。")
    para(doc, "打分的区分度同样有限：在根节点上，标准动作的 top-1 命中率为 53.8%、平均倒数排名（MRR）为 0.695，"
              "显著优于随机（约 14%、0.25），但远未达到可靠判定的程度。"
              "问句置换实验显示，把问句换成另一道题后平均分数变化 0.542，说明模型确实在阅读问句，而非仅凭实体名猜测。")

    h2(doc, "7.4  引导搜索的效果")
    paragraph = ("把打分接入启发函数后（σ = sigmoid(w·φ + λ(p−0.5))，λ = 1），全量 90 题上准确率不变，"
                 "平均扩展数由 14.73 变为 15.00（+1.8%）。分跳数看：两跳 −18%、三跳 +28%、四跳 −4%。"
                 "三跳变差的解释是：三跳题的分支因子最高，模型在中间层只看到很短的路径，语义信息不足，"
                 "噪声因此被完整地注入排序。")
    para(doc, paragraph)
    para(doc, "这里必须记录一次实验方法上的教训。该配置最初在一个 30 题的小样本上跑出了 −31% 的“显著提升”，"
              "但全量复现时归零。原因是试点采用“每跳取前 10 题”的分层方式，而测试集按跳数再按形状排序，"
              "等于只抽到了三种分支因子最高的形状（子集基线扩展数 23.13，比全量的 14.73 高 57%）。"
              "分层抽样必须同时按跳数与形状，否则试点结论不能外推。")

    h2(doc, "7.5  小结")
    para(doc, "大语言模型在本任务中的合理定位是“软打分器”与“解释器”，而不是剪枝器或决策者。"
              "35% 的误剪率意味着任何硬过滤都会直接摧毁三分之一的正确路径；而打分的区分度又不足以独立承担排序。"
              "这一结论是用数据而非直觉得到的。")


def sec_ml(doc):
    h1(doc, "8  学习评估器与专家规则")
    h2(doc, "8.1  样本与标签")
    para(doc, "在训练集 270 道题上枚举搜索树，共得到 75 389 个状态。尝试了两种标签："
              "（1）可达性标签——实体到最近答案的最短距离不大于剩余跳数；"
              "（2）标准路径前缀标签——该前缀恰是某条标准路径的前缀。"
              "前者覆盖多路径，但被深度主导（根节点恒为正）；后者稀疏，但只奖励“关系链走对了”。")
    h2(doc, "8.2  模型与指标")
    para(doc, "采用逻辑回归（标准化 + 类别平衡），按题分组留出 20% 评估。"
              "可达性标签下 PR-AUC 为 0.375、ROC-AUC 为 0.934；前缀标签下 PR-AUC 为 0.251、ROC-AUC 为 0.965。"
              "两种标签下“深度进度”的系数都为负——模型确信“越深越不可能成功”，而事实是答案恰好在深度 K。")
    h2(doc, "8.3  接入搜索的结果")
    para(doc, "把分类器概率接入启发函数后，扩展数随权重 λ 增大整体变差："
              "λ = 0（不使用）时 14.73，λ = 0.3 时 14.79，λ = 0.5 时 15.70，λ = 1.0 时 15.67，λ = 2.5 时 17.27。"
              "虽然并非严格单调，但趋势清楚：最好的选择就是不使用它——问题不在权重调得好不好，"
              "而在信号方向与搜索需求相反。")
    para(doc, "诊断有三条：其一，8 维特征中有 5 维就是启发函数已有的特征，线性模型只能做一次线性重排，"
              "而这正是遗传算法已经做过的事，两个模块在抢同一份工作；其二，标签预测的是“能否到达答案”，"
              "而搜索需要的是“下一步该走哪条边”，前者是结果、后者是决策；其三，新增的两个特征信号很弱。")
    h2(doc, "8.4  专家规则")
    table(doc, ["编号", "条件", "动作"],
          [["R1", "最后一跳的目标实体类型 ≠ 答案类型", "硬剪枝"],
           ["R4", "目标入度高于 95 分位且类型不符", "置信度乘 0.5"],
           ["R6", "刚使用的药物对本路径上的疾病有禁忌", "置信度乘 0.5"]],
          widths=[1.5, 9, 4], caption="表 8-1  专家规则")
    para(doc, "R1 只对最后一跳生效。若对每一跳都要求类型匹配，第一步就会被剪光——"
              "疾病走到并发症得到的仍是疾病，而答案类型可能是药物。")
    h2(doc, "8.5  消融：硬约束与软约束")
    table(doc, ["配置", "准确率", "扩展数", "死路占比 R2"],
          [["无规则（基线）", "1.000", "14.73", "0.974"],
           ["仅 R1 硬剪枝", "1.000", "**12.34**", "0.776"],
           ["R1 + R4/R6 软降权", "1.000", "15.82", "0.838"]],
          widths=[5.5, 2.5, 2.5, 3], caption="表 8-2  规则消融（全量 90 题）")
    para(doc, "硬剪枝把扩展数降低 16.2%，而软降权反而使它上升 7.4%。原因是不对称："
              "剪枝是“确定不扩展且必然不命中”，降权是“晚点扩展”，后者在预算充足时只会改变顺序，"
              "而 A* 的顺序本来已经由遗传算法调优。规则确实在做事（死路占比由 0.974 降到 0.776），"
              "但“降权”这个手段本身是有害的。")


def sec_agent(doc):
    h1(doc, "9  推理智能体")
    h2(doc, "9.1  架构")
    para(doc, "前面的系统是一条固定流水线：给定问题直接跑内核。智能体层在其上增加了“观察—决策—行动”循环："
              "控制器观察问题与上一次搜索的结果，决定下一步调用哪个工具、用什么参数，并记录轨迹。")
    h2(doc, "9.2  三个工具")
    table(doc, ["工具", "输入", "输出"],
          [["SearchTool", "问题 + 跳数 + 预算", "是否命中、路径、扩展数、是否预算耗尽"],
           ["RuleCheckTool", "问题 + 路径", "触发的规则、风险等级"],
           ["ExplainTool", "问题 + 路径 + 答案", "一句自然语言解释（可选，需模型）"]],
          widths=[3, 5.5, 7], caption="表 9-1  智能体的工具集")
    para(doc, "工具只返回结构化观察，不做决策。这条边界保证“智能体”与“算法”可以分别测试。")
    h2(doc, "9.3  决策规则")
    para(doc, "（1）跳数未知，按 2、3、4 依次假设；（2）区分两类失败——若扩展数到达预算上限，说明是“没找完”，"
              "加倍预算重试；若预算未耗尽仍失败，说明是“方向错”，直接换下一个跳数；"
              "（3）命中后追加规则检查与解释；（4）总尝试次数上限为 6。")
    h2(doc, "9.4  评测")
    table(doc, ["指标", "智能体（不知跳数）", "参照：已知跳数"],
          [["准确率", "1.000", "1.000"],
           ["跳数推断正确率", "0.844", "—"],
           ["平均尝试次数", "1.58", "1"],
           ["平均扩展节点数", "**44.91**", "**12.34**"]],
          widths=[5, 5.5, 5], caption="表 9-2  智能体评测（测试集 90 题）")
    para(doc, "准确率没有损失，代价是 3.6 倍的扩展量——这是“不知道跳数”的必然成本。"
              "它反过来量化了一个常被忽略的事实：跳数这一元信息本身值 3.6 倍的搜索代价。")
    para(doc, "一个四跳题的轨迹如下：先假设 K = 2（扩展 12 次，方向错），再假设 K = 3（扩展 54 次，方向错），"
              "最后 K = 4 命中（扩展 21 次），总计 87 次。两次失败的代价比成功那一次还高，"
              "这提示可以用更便宜的启发式先估计跳数，而不是盲目枚举。")


def sec_exp(doc):
    h1(doc, "10  实验")
    h2(doc, "10.1  指标定义")
    table(doc, ["指标", "定义", "口径说明"],
          [["准确率", "命中任一标准答案的题数 / 总题数", "多答案题只找到 1 个也算对"],
           ["平均扩展数", "各题扩展节点数之和 / 题数", "失败题计入"],
           ["平均步数", "成功题的路径长度均值", "失败题按 K 计"],
           ["冗余扩展率 R1", "重复实体的扩展次数 / 总扩展次数", "同一实体不同深度也算重复"],
           ["冗余路径占比 R2", "死路数 /（死路数 + 成功路径数）", "对停止策略敏感"],
           ["有效分支因子 b*", "N^(1/d) 的平均", "仅成功题"]],
          widths=[3.2, 6.8, 6], caption="表 10-1  评测指标")

    h2(doc, "10.2  实验设置")
    para(doc, "所有实验在测试集 90 题上进行，预算 10000 次扩展（蒙特卡洛树搜索为模拟次数），"
              "九组配置覆盖从盲目搜索到完整混合的全部组合。运行环境为 Python 3.14 单机 CPU（无 GPU），"
              "单配置运行时间在 1 秒以内；遗传算法 40 代约 56 秒；大模型调用经磁盘缓存复用，"
              "重复实验不产生额外开销。")

    h2(doc, "10.3  主结果")
    table(doc, ["配置", "说明", "准确率", "扩展数", "b*"],
          [["C1", "BFS（盲目基线）", "1.000", "88.9", "3.83"],
           ["C2", "A* + 空启发（α=0）", "1.000", "88.9", "3.83"],
           ["C3", "A* + 手工 h", "1.000", "24.48", "2.30"],
           ["C4", "A* + GA 优化 h", "1.000", "14.73", "2.11"],
           ["C5", "C4 + 机器学习打分", "1.000", "14.79", "2.11"],
           ["C6", "C4 + 大模型打分", "1.000", "15.00", "2.00"],
           ["C7", "C4 + 硬规则", "1.000", "**12.34**", "**2.08**"],
           ["C7'", "规则 + 机器学习 + 大模型", "1.000", "16.24", "2.10"],
           ["C8", "MCTS（200 次模拟）", "0.822", "85.78", "5.76"]],
          widths=[1.5, 6, 2.5, 2.5, 2], caption="表 10-2  九组配置的主结果")
    para(doc, "三点观察。第一，C2 与 C1 逐题完全一致：α = 0 时 f 恒为 K，A* 退化为层序扩展，"
              "说明“有启发函数”不等于“启发函数有用”，收益来自置信度的信息量。"
              "第二，准确率在前七组中都是 1.000，差异全部体现在代价上——这正是启发式搜索的价值所在。"
              "第三，全混合配置 C7' 反而最差，说明模块叠加不等价于性能提升。")

    h2(doc, "10.4  预算敏感度")
    para(doc, "在满预算下比较扩展数说服力有限（BFS 也能全部答对）。更有区分度的是收紧预算后谁先失效。"
              "图 10-1 给出准确率随预算变化的曲线。")
    figure(doc, FIG / "fig_budget.png", "图 10-1  预算收紧时 BFS 与 A* 的准确率对比", width_cm=16)
    para(doc, "预算为 50 次扩展时，BFS 准确率仅 54.4%，A* 仍有 87.8%；"
              "在四跳题上，预算 200 时 BFS 为 72.2%、A* 为 94.4%；"
              "达到 100% 所需的预算，BFS 要 10000 次，A* 只需 500 次。"
              "这组数字比“满预算下扩展数少 7 倍”更能说明问题：**不是同样的题做得更快，而是小得多的预算下还能做对**。")

    h2(doc, "10.5  分跳数结果")
    table(doc, ["跳数", "BFS", "手工 h", "GA h", "GA + 规则"],
          [["2 跳（40 题）", "13.22", "4.17", "4.03", "4.03"],
           ["3 跳（32 题）", "103.12", "16.31", "10.12", "10.03"],
           ["4 跳（18 题）", "231.78", "84.11", "46.72", "34.94"]],
          widths=[4, 3, 3, 3, 3], caption="表 10-3  平均扩展节点数（按跳数）")
    para(doc, "手工启发函数相对盲目搜索的降幅在 3 跳最大（6.3 倍），而遗传算法的降幅在 4 跳最大（44%）。"
              "两轮优化的作用点不同：手写启发解决了“中间层分支过多”，遗传算法补上了“长链末段判断不准”。")

    h2(doc, "10.6  搜索树可视化与失败案例")
    para(doc, "图 10-2 与图 10-3 是同一道四跳题的搜索树：前者为本文最终配置（A* + 遗传算法 + 硬规则），"
              "扩展 18 个节点即命中；后者为广度优先搜索，需要扩展 183 个节点。"
              "图中灰色为已扩展节点、绿色为命中节点、红色为被硬规则剪掉的分支。")
    figure(doc, VIZ / "A_success.png", "图 10-2  A* + GA + 硬规则的搜索树（扩展 18 次命中）", width_cm=15.5)
    figure(doc, VIZ / "B_bfs.png", "图 10-3  同一道题用广度优先搜索（扩展 183 次）", width_cm=15.5)
    para(doc, "把同一道题的预算压缩到 8 次扩展，搜索会在深度 2 处中断并返回失败——"
              "而这一失败不会抛出任何异常，只能通过“扩展数到达上限”这一标志识别。"
              "本文在测试集上把预算设为 50 时，整体准确率降至 54.4%，其中绝大部分属于此类“预算截断”，"
              "而不是“图中不存在答案”。")
    table(doc, ["失败类别", "定义", "本次是否出现"],
          [["F1 覆盖不足", "标准路径不在子图中", "未出现（出题时逐条校验）"],
           ["F2 模型误剪", "正确边被判为非法", "潜在（严格提示下误剪率 35%）"],
           ["F3 预算截断", "队列未空但扩展数到顶", "出现（预算 50 时准确率降至 54.4%）"],
           ["F4 语义歧义", "题目本身可多解", "存在（科室类问题的答案常偏离常识）"]],
          widths=[3.5, 6, 7], caption="表 10-4  失败案例分类")

    h2(doc, "10.7  蒙特卡洛树搜索")
    para(doc, "MCTS 在 200 次模拟下准确率仅 0.822，冗余扩展率高达 0.792；模拟次数提高到 2000 次才追平 A* 的准确率，"
              "此时树扩展数为 246.9，约为 A* 的 20 倍，每题还要约 300 步 roll-out。"
              "原因有三：奖励只在第 K 层给出，绝大多数模拟浪费在死路上；状态图是有向无环图而非树，"
              "同一状态被多条路径反复计入访问统计；深度只有 2 至 4 层，UCT 尚未来得及收敛预算就已耗尽。")


def sec_discuss(doc):
    h1(doc, "11  讨论")
    h2(doc, "11.1  启发式搜索为什么比盲目搜索高效")
    para(doc, "不是简单的“剪枝”。从数字上讲：BFS 必须把所有深度小于 K 的节点全部展开才能保证找到最短解，"
              "A* 则按置信度排序，一旦命中即可停止，被跳过的整棵子树不需要展开。"
              "有效分支因子从 3.83 降到 2.08，正是这一效应的度量。")
    para(doc, "但收益并非随跳数单调增加：本文中 4 跳的降幅（2.8 倍）反而小于 3 跳（6.3 倍），"
              "因为四跳题的主题实体是症状，平均只有 3.2 条出边，盲目搜索本来就没有太多可扩展的。"
              "结论是：**启发式的收益取决于分支因子，而不是跳数**。")
    h2(doc, "11.2  遗传算法的收益与过拟合风险")
    para(doc, "收益是明确的：扩展数再降 40%，且权重可解释——它把主信号从“类型匹配”换成了“关系-问句重叠”，"
              "并把恒为 0 的冗余特征权重归零。风险同样明确：6 个基因只有 90 道验证题，"
              "参数样本比约 1:15；一旦把机器学习与大模型分数接入特征，维数翻倍而样本不变，过拟合风险会显著上升。"
              "本文的防护是：按主题实体划分数据、限制基因范围、早停、以及把测试曲线仅作诊断而不参与选择。")
    h2(doc, "11.3  大模型引导的优势与幻觉")
    para(doc, "优势在于它提供了训练数据之外的语义先验：在根节点上，它的打分把标准动作排到第一位的概率为 53.8%，"
              "远高于随机的 14%。失效机制也已经被量化：严格提示下它会把 35% 的正确路径判为非法；"
              "而且同一模型、同一任务，仅改变一句提示词，误剪率就能从 35% 变为 0——"
              "这说明“模型能力”与“提示工程”是纠缠在一起的，不能把效果简单归因于前者。")
    para(doc, "因此本文的结论是：大模型适合做软打分与解释，不适合做硬剪枝；且其收益必须与调用成本一起报告。")
    h2(doc, "11.4  一条贯穿全文的教训")
    para(doc, "把 C5、C6、C7' 放在一起看：机器学习打分没有增益，大模型打分没有增益，"
              "把两者与规则叠加反而最差；而唯一稳定带来收益的，是把“最后一跳必须是答案类型”这条确定性的约束写成硬剪枝。"
              "这说明**模块数量不等于信息量**：只有引入新的、确定的信息，模块才值得付出成本。")


def sec_future(doc):
    h1(doc, "12  局限与展望")
    for text in [
        "主题实体由数据集给定，本文未做实体链接。真实系统中用户输入的自然语言问题需要先定位到图谱实体。",
        "答案集合由图上枚举得到而非人工标注，个别题目语义略显绕口；评测口径是“命中枚举集合即算对”。",
        "副作用与禁忌关系为按规则合成，语义合理性弱于真实关系，相关题型（3E、4D）的指标应单独看待。",
        "大模型只审计了 20 道题、单一模型；答案屏蔽实验与位置偏差实验尚未完成。",
        "智能体用标准答案作为环境校验，等价于有一个人在旁核对；真实系统需要人工反馈或独立的校验器。",
        "框架与领域无关，理论上可迁移到数学定理证明与规划任务：前者把状态换为已知命题集、动作换为定理应用，"
        "后者把状态换为世界状态、动作换为算子实例化；可复用的是“启发搜索 + 学习评估 + 规则约束”这套骨架。",
    ]:
        bullet(doc, text)


def sec_conclusion(doc):
    h1(doc, "13  结论")
    para(doc, "本文将知识图谱多跳问答建模为状态空间搜索，实现了 BFS、A*、蒙特卡洛树搜索三套内核，"
              "并通过遗传算法、大语言模型、机器学习分类器与专家规则四个方向探索了搜索引导的收益与边界。"
              "在 450 道 2~4 跳问答上的实验表明：A* 在保持 100% 准确率的同时把平均扩展节点数从 88.9 降到 12.3；"
              "遗传算法使手写启发函数再降 40%；蒙特卡洛树搜索需要 20 倍代价才能追平；"
              "大模型打分的误剪率高达 35%，只能用于软打分。")
    para(doc, "把上述组件编排为智能体后，系统在不知道跳数的条件下仍保持 100% 准确率，代价是 3.6 倍的扩展量。"
              "这些结果共同指向一个结论：在目标可判定、深度浅、图确定的推理任务上，解析式的启发搜索比采样式方法更合适；"
              "而任何外部引导能否生效，取决于它是否带来了新的、确定的信息。")


def sec_refs(doc):
    h1(doc, "参考文献")
    refs = [
        "Hart P E, Nilsson N J, Raphael B. A formal basis for the heuristic determination of "
        "minimum cost paths. IEEE Transactions on Systems Science and Cybernetics, 1968, 4(2): 100-107.",
        "Kocsis L, Szepesvári C. Bandit based Monte-Carlo planning. "
        "In: Proceedings of the European Conference on Machine Learning, 2006: 282-293.",
        "Silver D, Huang A, Maddison C J, et al. Mastering the game of Go with deep neural networks "
        "and tree search. Nature, 2016, 529(7587): 484-489.",
        "Zhang Y, Dai H, Kozareva Z, et al. Variational reasoning for question answering with "
        "knowledge graph. In: Proceedings of AAAI, 2018.",
        "Wei J, Wang X, Schuurmans D, et al. Chain-of-thought prompting elicits reasoning in large "
        "language models. In: Proceedings of NeurIPS, 2022.",
        "Yao S, Zhao J, Yu D, et al. ReAct: synergizing reasoning and acting in language models. "
        "In: Proceedings of ICLR, 2023.",
        "Holland J H. Adaptation in Natural and Artificial Systems. "
        "University of Michigan Press, 1975.",
        "Russell S, Norvig P. Artificial Intelligence: A Modern Approach. 4th ed. Pearson, 2020.",
    ]
    for i, r in enumerate(refs, 1):
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(3)
        p.paragraph_format.first_line_indent = Pt(0)
        p.paragraph_format.left_indent = Pt(18)
        p.paragraph_format.first_line_indent = Pt(-18)
        run = p.add_run(f"[{i}] {r}")
        set_cn(run, SONG, 10.5)


def sec_appendix(doc):
    h1(doc, "附录 A  复现方式")
    para(doc, "全部实验可在普通笔记本上复现，不需要 GPU、不需要联网（大模型相关实验除外）。")
    for cmd, desc in [
        ("python scripts/run_w1.py --skip-fetch", "构建图谱与问答集，并运行数据校验与单元测试"),
        ("python experiments/run_all.py --split test", "九组配置的主实验，输出对比表"),
        ("python experiments/budget_sweep.py --split test", "预算敏感度扫描"),
        ("python experiments/run_ga.py --gens 40 --pop 30", "遗传算法进化，约 56 秒"),
        ("python experiments/sweep_mcts.py", "蒙特卡洛树搜索的模拟次数扫描"),
        ("python experiments/ablate_rules.py", "专家规则的硬/软约束消融"),
        ("python experiments/run_agent.py", "智能体评测（不给跳数）"),
        ("python experiments/make_viz.py", "生成搜索树可视化图"),
    ]:
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.left_indent = Pt(12)
        run = p.add_run(cmd)
        set_cn(run, "Consolas", 9.5)
        run = p.add_run("　—　" + desc)
        set_cn(run, SONG, 9.5)

    h1(doc, "附录 B  交付物清单")
    table(doc, ["类别", "内容"],
          [["代码", "85 个 Python 文件、约 9800 行；含 208 项单元测试与 22 项数据校验"],
           ["数据", "图谱 27 821 条三元组、问答集 450 道、按主题实体分层的三个划分"],
           ["实验", "九组配置结果、预算敏感度、遗传算法曲线、规则消融、智能体评测"],
           ["可视化", "三张搜索树图（成功例 / BFS 对照 / 预算截断失败）"],
           ["文档", "开发文档 v2.1、13 份阶段报告、DEMO 说明"]],
          widths=[3, 13], caption="表 B-1  交付物")


def main():
    doc = Document()
    setup_styles(doc)

    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
    sec.left_margin = sec.right_margin = Cm(2.6)
    sec.top_margin = sec.bottom_margin = Cm(2.5)
    add_page_number(sec)

    cover(doc)
    abstract(doc)
    toc(doc)

    for fn in (
        sec_intro, sec_related, sec_formal, sec_data, sec_kernels,
        sec_ga, sec_llm, sec_ml, sec_agent, sec_exp,
        sec_discuss, sec_future, sec_conclusion, sec_refs, sec_appendix,
    ):
        fn(doc)

    doc.save(OUT)
    print(f"已生成：{OUT}")
    print(f"段落数 {len(doc.paragraphs)}，表格 {len(doc.tables)}")


if __name__ == "__main__":
    main()
