"""用 matplotlib 渲染搜索树（无 Graphviz 依赖）。

布局：按深度分层（根在顶部），叶子按 DFS 顺序占位，父节点居中。
节点用 scatter 画——大小以"点"为单位，不会被坐标轴比例压成椭圆。
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# 中文字体：Windows 自带雅黑；缺了会渲染成方框
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

COLORS = {
    "expanded": "#9aa5b1",
    "goal": "#2e9e5b",
    "pruned": "#c0392b",
    "frontier": "#cfe3f7",
}
DEFAULT_MAX_NODES = 70


def _filter(nodes: list[dict], max_nodes: int) -> tuple[list[dict], int]:
    """树太大时只保留有信息量的节点（扩展过 / 目标 / 被剪）。"""
    if len(nodes) <= max_nodes:
        return nodes, 0
    keep = [n for n in nodes if n["status"] in ("expanded", "goal", "pruned")]
    ids = {n["id"] for n in keep}
    keep = [n for n in keep if n["parent"] is None or n["parent"] in ids][:max_nodes]
    return keep, len(nodes) - len(keep)


def _layout(nodes: list[dict]) -> dict[int, tuple[float, float]]:
    children: dict[int, list[int]] = defaultdict(list)
    for n in nodes:
        if n["parent"] is not None:
            children[n["parent"]].append(n["id"])

    xs: dict[int, float] = {}
    counter = [0.0]

    def dfs(nid: int) -> None:
        ch = children.get(nid, [])
        if not ch:
            xs[nid] = counter[0]
            counter[0] += 1.0
        else:
            for c in ch:
                dfs(c)
            xs[nid] = (xs[ch[0]] + xs[ch[-1]]) / 2.0

    for n in nodes:
        if n["parent"] is None:
            dfs(n["id"])

    max_k = max((n["k"] for n in nodes), default=0)
    return {n["id"]: (xs.get(n["id"], 0.0), max_k - n["k"]) for n in nodes}


def _short(name: str, limit: int = 10) -> str:
    return name if len(name) <= limit else name[: limit - 1] + "…"


def render(tree: dict, out_path: Path, title: str | None = None,
           max_nodes: int = DEFAULT_MAX_NODES) -> Path:
    nodes, dropped = _filter(tree["nodes"], max_nodes)
    pos = _layout(nodes)
    by_id = {n["id"]: n for n in nodes}
    n_leaves = max(1, sum(1 for n in nodes if n["id"] not in {c["parent"] for c in nodes}))
    depth = max((y for _, y in pos.values()), default=1) + 1

    fig, ax = plt.subplots(figsize=(min(22.0, 0.9 * n_leaves + 3), 1.5 * depth + 2.2))
    ax.set_axis_off()

    label_edges = len(nodes) <= 28
    for n in nodes:
        pid = n["parent"]
        if pid is None or pid not in by_id:
            continue
        x0, y0 = pos[pid]
        x1, y1 = pos[n["id"]]
        ax.plot([x0, x1], [y0, y1], color="#b8c0c9", linewidth=0.7, zorder=1)
        if label_edges and n.get("relation"):
            ax.annotate(
                n["relation"], ((x0 + x1) / 2, (y0 + y1) / 2), fontsize=5,
                color="#666", ha="center", va="center", zorder=2,
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.8),
            )

    xs = [pos[n["id"]][0] for n in nodes]
    ys = [pos[n["id"]][1] for n in nodes]
    colors = [COLORS.get(n["status"], "#ccc") for n in nodes]
    ax.scatter(xs, ys, s=260, c=colors, edgecolors="#333", linewidths=0.6, zorder=3)

    for n in nodes:
        if n["status"] == "pruned":
            continue  # 被剪的分支只保留颜色，不标名字，否则标签会糊成一片
        x, y = pos[n["id"]]
        ax.annotate(
            _short(n.get("name", n["entity"])), (x, y), textcoords="offset points",
            xytext=(0, 13), ha="center", fontsize=6.5, zorder=4,
        )
        ax.annotate(
            f"{n['f']:.1f}", (x, y), textcoords="offset points", xytext=(0, 0),
            ha="center", va="center", fontsize=5.5,
            color="white" if n["status"] in ("expanded", "goal") else "#222", zorder=4,
        )

    ax.invert_yaxis()

    stats = tree["stats"]
    note = f"（已省略 {dropped} 个未展开节点）" if dropped else ""
    ax.set_title(
        (title or tree["qid"]) + "\n"
        f"{tree['question']}\n"
        f"扩展 {stats['expanded']} · 生成 {stats['generated']} · 剪枝 {stats['pruned']} · "
        f"{'成功' if stats['success'] else '失败'}{note}",
        fontsize=9,
    )

    handles = [
        plt.Line2D([], [], marker="o", color="w", markerfacecolor=c, markersize=7, label=lbl)
        for lbl, c in (("已扩展", COLORS["expanded"]), ("命中", COLORS["goal"]),
                       ("被剪枝", COLORS["pruned"]), ("未扩展", COLORS["frontier"]))
    ]
    ax.legend(handles=handles, loc="upper right", fontsize=6.5, frameon=False)

    ax.margins(0.08)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", dpi=160)
    plt.close(fig)
    return out_path
