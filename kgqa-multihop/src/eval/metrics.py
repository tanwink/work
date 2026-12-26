"""评测指标（开发文档 §9.1 的可执行版本）。

所有指标都定义在 EpisodeResult 序列上，口径写死在 docstring 里，
避免「同一张表两种算法」这种报告事故。

| 指标 | 定义 |
|---|---|
| Acc | 命中任一 gold 答案的题数 / 总题数 |
| Acc_all | 命中全部 gold 答案的题数 / 总题数 |
| E | 每题平均扩展节点数，**失败题计入** |
| L | 平均推理步数：成功取路径长度，失败取 hop |
| R1 | 冗余扩展率 = 重复实体的扩展次数 / 总扩展次数 |
| R2 | 冗余路径占比 = 死路数 /（死路数 + 成功路径数） |
| b* | 有效分支因子 = N^(1/d)，N=扩展数，d=解路径长度；仅成功题 |
"""

from __future__ import annotations

from .types import EpisodeResult


def _safe_div(num: float, den: float) -> float:
    return round(num / den, 4) if den else 0.0


def accuracy(results: list[EpisodeResult]) -> float:
    """命中任一 gold 答案的比例。"""
    if not results:
        return 0.0
    return _safe_div(sum(1 for r in results if r.success), len(results))


def accuracy_all(results: list[EpisodeResult]) -> float:
    """命中全部 gold 答案的比例（多答案题才可能 < 1）。"""
    if not results:
        return 0.0
    ok = 0
    for r in results:
        if r.success and set(r.answer_set) <= set(r.found):
            ok += 1
    return _safe_div(ok, len(results))


def avg_expanded(results: list[EpisodeResult]) -> float:
    """平均扩展节点数，失败题计入。"""
    if not results:
        return 0.0
    return round(sum(r.expanded for r in results) / len(results), 2)


def avg_steps(results: list[EpisodeResult]) -> float:
    """平均推理步数（失败题按 hop 计）。"""
    if not results:
        return 0.0
    return round(sum(r.steps for r in results) / len(results), 2)


def avg_steps_success(results: list[EpisodeResult]) -> float:
    """仅成功题的平均推理步数。"""
    ok = [r for r in results if r.success]
    if not ok:
        return 0.0
    return round(sum(len(r.path) for r in ok if r.path) / len(ok), 2)


def redundant_expansion_rate(results: list[EpisodeResult]) -> float:
    """R1：同一实体被重复扩展的次数 / 总扩展次数。

    图搜索下 visited 用 (entity, k) 去重，同一实体在不同深度仍会被扩展，
    这部分就是 R1 度量的浪费；启发式越弱、分支越宽，R1 越高。
    """
    total = 0
    redundant = 0
    for r in results:
        seen: set[str] = set()
        for ent in r.expansions:
            total += 1
            if ent in seen:
                redundant += 1
            else:
                seen.add(ent)
    return _safe_div(redundant, total)


def redundant_path_ratio(results: list[EpisodeResult]) -> float:
    """R2：死路占全部终止路径的比例。

    死路 = 走到 k=0 仍未命中答案的完整路径。没有终止路径的题不计入分母。

    注意口径：R2 对「内核何时停止」敏感。若内核提前终止、根本不生成深度 K 的
    节点，R2 会天然偏低。因此所有内核必须按同一口径记录 complete_paths
    （生成即记录，见 EpisodeResult 的字段说明），否则该指标不可横向比较。
    """
    dead = 0
    terminal = 0
    for r in results:
        dead += len(r.complete_paths)
        terminal += len(r.complete_paths) + len(r.goal_paths)
    return _safe_div(dead, terminal)


def effective_branching_factor(results: list[EpisodeResult]) -> float:
    """b* = N^(1/d)，仅成功题，取平均。

    这是「搜索效率」最直观的单一数字：BFS 的 b* 接近原始分支因子，
    好的启发式能把 b* 压到 2~3。
    """
    vals: list[float] = []
    for r in results:
        if not r.success or r.path is None or r.expanded <= 0:
            continue
        d = len(r.path)
        if d <= 0:
            continue
        vals.append(r.expanded ** (1.0 / d))
    if not vals:
        return 0.0
    return round(sum(vals) / len(vals), 2)


def budget_exhausted_rate(results: list[EpisodeResult]) -> float:
    """因扩展预算耗尽而失败的题占比（用来识别「预算截断」型失败）。"""
    if not results:
        return 0.0
    return _safe_div(sum(1 for r in results if r.budget_exhausted), len(results))


def summarize(results: list[EpisodeResult]) -> dict:
    """汇总成一行指标，直接对应报告里的一张表行。"""
    if not results:
        return {
            "n": 0, "acc": 0.0, "acc_all": 0.0, "expanded": 0.0, "steps": 0.0,
            "steps_success": 0.0, "r1": 0.0, "r2": 0.0, "b_star": 0.0,
            "budget_exhausted": 0.0, "llm_calls": 0.0, "elapsed_ms": 0.0,
        }
    n = len(results)
    return {
        "n": n,
        "acc": accuracy(results),
        "acc_all": accuracy_all(results),
        "expanded": avg_expanded(results),
        "steps": avg_steps(results),
        "steps_success": avg_steps_success(results),
        "r1": redundant_expansion_rate(results),
        "r2": redundant_path_ratio(results),
        "b_star": effective_branching_factor(results),
        "budget_exhausted": budget_exhausted_rate(results),
        "llm_calls": round(sum(r.llm_calls for r in results) / n, 2),
        "elapsed_ms": round(sum(r.elapsed_ms for r in results) / n, 1),
    }


def summarize_by_hop(results: list[EpisodeResult], hops: tuple[int, ...] = (2, 3, 4)) -> dict[int, dict]:
    """按跳数分组汇总——长链才能看出启发式的真实价值。"""
    return {h: summarize([r for r in results if r.hop == h]) for h in hops}


COLUMNS = ("n", "acc", "acc_all", "expanded", "steps", "r1", "r2", "b_star")


def markdown_table(rows: dict[str, dict], columns: tuple[str, ...] = COLUMNS) -> str:
    """把 {配置名: summarize() 结果} 渲染成 Markdown 表。"""
    header = "| 配置 | " + " | ".join(columns) + " |"
    sep = "|---|" + "|".join(["---"] * len(columns)) + "|"
    lines = [header, sep]
    for name, m in rows.items():
        cells = []
        for c in columns:
            v = m.get(c, 0)
            cells.append(f"{v:.3f}" if isinstance(v, float) and c in ("acc", "acc_all", "r1", "r2") else str(v))
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)
