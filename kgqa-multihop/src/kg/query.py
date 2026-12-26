"""知识图谱只读索引。

搜索内核每次扩展都要问「当前实体有哪些出边」，因此把 kg.jsonl 预编译成
邻接表（正向 + 反向），并提供类型、名称查询。构建一次，多次复用。

设计约束：
- 不可变：所有对外返回的序列都是 tuple，避免搜索过程意外改坏索引；
- 确定性：出边按 (关系, 尾实体) 排序，同一 seed 下搜索结果可复现；
- 轻量：只依赖标准库，5,914 实体 / 23,038 条边在内存中约几 MB。
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from .schema import EType, split_id

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class OutEdge:
    relation: str
    tail: str


class KGIndex:
    """不可变图索引。"""

    __slots__ = ("_out", "_in", "_types", "_names", "_triples", "_max_out")

    def __init__(self, triples: list[tuple[str, str, str]], entity_types: dict[str, str]):
        out: dict[str, list[OutEdge]] = defaultdict(list)
        inn: dict[str, list[tuple[str, str]]] = defaultdict(list)
        for h, r, t in triples:
            out[h].append(OutEdge(r, t))
            inn[t].append((h, r))
        self._out = {
            k: tuple(sorted(v, key=lambda e: (e.relation, e.tail))) for k, v in out.items()
        }
        self._in = {
            k: tuple(sorted(v, key=lambda e: (e[0], e[1]))) for k, v in inn.items()
        }
        self._types = dict(entity_types)
        self._names = {eid: split_id(eid)[1] for eid in entity_types}
        self._triples = tuple(sorted(triples))
        self._max_out: int = max((len(v) for v in self._out.values()), default=0)

    # ---------------- 构造 ----------------

    @classmethod
    def from_files(cls, kg_path: Path | str | None = None, ent_path: Path | str | None = None) -> "KGIndex":
        kg_p = Path(kg_path) if kg_path else ROOT / "data" / "processed" / "kg.jsonl"
        ent_p = Path(ent_path) if ent_path else ROOT / "data" / "processed" / "entities.jsonl"

        triples: list[tuple[str, str, str]] = []
        with kg_p.open(encoding="utf-8") as f:
            for line in f:
                t = json.loads(line)
                triples.append((t["head"], t["relation"], t["tail"]))

        types: dict[str, str] = {}
        with ent_p.open(encoding="utf-8") as f:
            for line in f:
                e = json.loads(line)
                types[e["id"]] = e["type"]
        return cls(triples, types)

    # ---------------- 查询 ----------------

    def out_edges(self, entity: str) -> tuple[OutEdge, ...]:
        return self._out.get(entity, ())

    def in_edges(self, entity: str) -> tuple[tuple[str, str], ...]:
        return self._in.get(entity, ())

    def has_edge(self, head: str, relation: str, tail: str) -> bool:
        return any(e.relation == relation and e.tail == tail for e in self._out.get(head, ()))

    def entity_type(self, entity: str) -> str | None:
        return self._types.get(entity)

    def name(self, entity: str) -> str:
        return self._names.get(entity, split_id(entity)[1])

    def out_degree(self, entity: str) -> int:
        return len(self._out.get(entity, ()))

    @property
    def max_out_degree(self) -> int:
        """全图最大出度。预计算，供启发式反复使用（GA 每代要构造上千次）。"""
        return max(self._max_out, 1)

    def in_degree(self, entity: str) -> int:
        return len(self._in.get(entity, ()))

    def entities(self) -> tuple[str, ...]:
        return tuple(self._types)

    def entities_of_type(self, etype: EType | str) -> list[str]:
        want = etype.value if isinstance(etype, EType) else etype
        return sorted(e for e, t in self._types.items() if t == want)

    def triples(self) -> tuple[tuple[str, str, str], ...]:
        return self._triples

    def __len__(self) -> int:
        return len(self._triples)

    def __contains__(self, entity: object) -> bool:
        return entity in self._types

    def stats(self) -> dict:
        return {
            "entities": len(self._types),
            "triples": len(self._triples),
            "avg_out_degree": round(len(self._triples) / max(len(self._types), 1), 3),
            "max_out_degree": max((len(v) for v in self._out.values()), default=0),
        }
