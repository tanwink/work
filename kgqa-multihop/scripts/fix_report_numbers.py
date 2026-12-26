"""修正课程报告脚本中与实际结果不一致的数字（一次性脚本）。"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "scripts" / "build_report.py"

REPLACEMENTS = [
    ("降低 86.2%", "降低 86.1%"),
    ("（如“驻站医”覆盖 67 个疾病）", "（如“驻站医”曾与数十种疾病相连）"),
    ("原始图谱约 22 003 个实体、294 697 条三元组",
     "原始图谱约 2.2 万个实体、29.5 万条三元组"),
    ("达到 100% 所需预算，BFS 超过 10000，A* 只需 500。",
     "达到 100% 所需的预算，BFS 要 10000 次，A* 只需 500 次。"),
    ("这组数字比“扩展数少 3.6 倍”更能说明问题",
     "这组数字比“满预算下扩展数少 7 倍”更能说明问题"),
    ('[["2 跳（40 题）", "13.22", "4.17", "4.03", "3.80"],',
     '[["2 跳（40 题）", "13.22", "4.17", "4.03", "4.03"],'),
    ('["3 跳（32 题）", "103.12", "16.31", "10.12", "9.60"],',
     '["3 跳（32 题）", "103.12", "16.31", "10.12", "10.03"],'),
    ('["4 跳（18 题）", "231.78", "84.11", "46.72", "38.20"]],',
     '["4 跳（18 题）", "231.78", "84.11", "46.72", "34.94"]],'),
    ('"78 个 Python 文件、约 8300 行；含 208 项单元测试与 22 项数据校验"',
     '"84 个 Python 文件、约 9700 行；含 208 项单元测试与 22 项数据校验"'),
    (
        "把分类器概率接入启发函数后，随权重 λ 增大，扩展数单调变差："
        "λ = 0（即不使用）时 14.73，λ = 0.3 时 14.79，λ = 0.5 时 15.70，λ = 2.5 时 17.27。"
        "单调退化说明问题不在权重调得好不好，而在信号方向与搜索需求相反。",
        "把分类器概率接入启发函数后，扩展数随权重 λ 增大整体变差："
        "λ = 0（不使用）时 14.73，λ = 0.3 时 14.79，λ = 0.5 时 15.70，λ = 1.0 时 15.67，λ = 2.5 时 17.27。"
        "虽然并非严格单调，但趋势清楚：最好的选择就是不使用它——"
        "说明问题不在权重调得好不好，而在信号方向与搜索需求相反。",
    ),
]

NEW_REFS = '''    refs = [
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
'''


def main() -> int:
    text = SRC.read_text(encoding="utf-8")
    applied = 0
    for old, new in REPLACEMENTS:
        if old in text:
            text = text.replace(old, new)
            applied += 1
        else:
            print(f"[未命中] {old[:40]}...")

    # 参考文献整段替换
    pattern = re.compile(r"    refs = \[\n.*?\n    \]\n", re.S)
    if pattern.search(text):
        text = pattern.sub(NEW_REFS, text, count=1)
        applied += 1
    else:
        print("[未命中] 参考文献块")

    SRC.write_text(text, encoding="utf-8")
    print(f"已应用 {applied} 处修改")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
