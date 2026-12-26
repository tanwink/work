"""Prompt 构造。

硬性红线（开发文档 §7.1）：
- 输入里**不出现候选答案集**，只给问句 + 已走路径 + 候选动作；
- 输出只允许数字与理由，不允许答案实体；
- 三个角色各自独立的 system prompt，防止模型"顺手答题"。

这里的构造函数刻意不接收 answers 参数——从接口层就堵死泄漏。
"""

from __future__ import annotations

from ..kg.query import KGIndex
from .client import LLMRequest

SYSTEM = {
    "legality": (
        "你是医学知识图谱的路径校验器。判断给定的候选动作是否与问题语义一致。"
        "只输出 JSON：{\"legal\": 0或1, \"reason\": \"不超过20字\"}。"
        "不要输出答案，不要解释推理过程。"
    ),
    # 宽松版：把"语义一致"改成"是否可能通向答案"。
    # 实测严格版会把 35% 的 gold 边误判为非法（模型拿"是不是最佳答案"当标准），
    # 这版明确要求"方向不冲突就算合法"。
    "legality_loose": (
        "你是医学知识图谱的路径校验器。判断沿候选动作继续搜索，是否**可能**通向答案。"
        "只要该关系方向与问题不冲突就判为合法（1）；"
        "不要因为「不是最佳答案」「不够具体」「只是其中一种可能」而判非法。"
        "只输出 JSON：{\"legal\": 0或1, \"reason\": \"不超过20字\"}。"
        "不要输出答案。"
    ),
    "score": (
        "你是医学知识图谱的路径评估器。评估沿当前路径继续搜索、"
        "能否在剩余跳数内到达符合答案类型要求的实体。"
        "只输出 JSON：{\"score\": 0到1之间的小数, \"reason\": \"不超过20字\"}。"
        "不要输出答案。"
    ),
    "explain": (
        "你是推理路径的解释器。用一句话说明这条路径如何从起点走到答案。"
        "只输出 JSON：{\"explanation\": \"不超过60字\"}。"
    ),
}


def render_path(path: tuple[tuple[str, str, str], ...], kg: KGIndex) -> str:
    """把路径渲染成「起始实体 -[关系]→ 实体 ...」。"""
    if not path:
        return "（空路径）"
    parts = [kg.name(path[0][0])]
    for _, rel, tail in path:
        parts.append(f"-[{rel}]→ {kg.name(tail)}")
    return " ".join(parts)


def legality_request(
    question: str, path_text: str, relation: str, tail_name: str, variant: str = "strict"
) -> LLMRequest:
    user = (
        f"【问题】{question}\n"
        f"【已走路径】{path_text}\n"
        f"【候选动作】沿关系 {relation} 走向实体「{tail_name}」\n"
        f"请判断该动作是否与问题语义一致。"
    )
    system = SYSTEM["legality_loose"] if variant == "loose" else SYSTEM["legality"]
    # role 保持 "legality"（parser/回退表按它索引）；两个变体靠 system 文本区分，
    # 缓存 key 含 system，因此不会互相污染。
    return LLMRequest("legality", system, user)


def score_request(question: str, path_text: str, remaining: int, answer_type: str | None) -> LLMRequest:
    user = (
        f"【问题】{question}\n"
        f"【已走路径】{path_text}\n"
        f"【剩余跳数】{remaining}\n"
        f"【答案类型】{answer_type or '不限'}\n"
        f"请给出 0~1 的分数，1 表示非常可能到达符合要求的答案。"
    )
    return LLMRequest("score", SYSTEM["score"], user)


def explain_request(question: str, path_text: str, answer_name: str) -> LLMRequest:
    user = (
        f"【问题】{question}\n"
        f"【推理路径】{path_text}\n"
        f"【答案】{answer_name}\n"
        f"请用一句话解释这条路径。"
    )
    return LLMRequest("explain", SYSTEM["explain"], user)
