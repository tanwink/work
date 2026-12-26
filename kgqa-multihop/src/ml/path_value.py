"""路径价值分类器：样本挖掘、特征、训练、打分。

标签怎么来（开发文档 §8.1）：对每道题先从答案集做**反向 BFS**，得到每个实体到最近
答案的最短距离 dist(e)；前缀状态 (e, k) 为正样本 ⇔ dist(e) ≤ k。
这比「是否在 gold 路径前缀上」更准：它承认同一答案可能有多条可行路径。

特征：复用启发式的 5 个特征 + 入度（枢纽识别），共 6 维。
模型：逻辑回归（可解释，系数能直接看），类别不平衡用 class_weight=balanced。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..kg.query import KGIndex
from ..search.heuristics import RELATION_KEYWORDS, HandHeuristic, HeuristicContext
from ..search.problem import KGSearchProblem, ProblemSpec, State

ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "models" / "path_value.joblib"
# 前 5 个是启发式已有特征；后 3 个是分类器专属的新信息（否则线性模型只能做一次
# 加权重排，收益会被 GA 完全覆盖）。
FEATURE_NAMES = ("类型匹配", "关系重叠", "出度惩罚", "深度进度", "重复度", "入度", "出边相关率", "答案可达率")


# ---------------------------------------------------------------- 距离与状态


def dist_to_answers(kg: KGIndex, answers: frozenset[str], max_hops: int) -> dict[str, int]:
    """反向 BFS：每个实体到最近答案的最短距离（只算 max_hops 以内）。"""
    dist: dict[str, int] = {a: 0 for a in answers}
    frontier = list(answers)
    for d in range(1, max_hops + 1):
        nxt: list[str] = []
        for e in frontier:
            for head, _rel in kg.in_edges(e):
                if head not in dist:
                    dist[head] = d
                    nxt.append(head)
        frontier = nxt
        if not frontier:
            break
    return dist


def enumerate_states(problem: KGSearchProblem, max_states: int = 1200) -> list[State]:
    """按层枚举可达状态（与内核同样的 visited 语义），用于挖样本。"""
    from collections import deque

    start = problem.initial_state()
    seen = {start.signature()}
    out = [start]
    q = deque([start])
    while q and len(out) < max_states:
        s = q.popleft()
        for a in problem.actions(s):
            s2 = problem.transition(s, a)
            if s2.signature() in seen:
                continue
            seen.add(s2.signature())
            out.append(s2)
            q.append(s2)
            if len(out) >= max_states:
                break
    return out


# ---------------------------------------------------------------- 特征


@dataclass
class FeatureExtractor:
    kg: KGIndex

    def __post_init__(self) -> None:
        self.base = HandHeuristic(kg=self.kg)
        # 只算一次：否则每个样本都要遍历 5,914 个实体
        self._log_max_in = math.log1p(
            max((self.kg.in_degree(e) for e in self.kg.entities()), default=1)
        )

    def __call__(self, s: State, ctx: HeuristicContext) -> list[float]:
        phi = self.base.features(s, ctx)
        edges = self.kg.out_edges(s.entity)
        n = max(len(edges), 1)

        indeg = math.log1p(self.kg.in_degree(s.entity)) / self._log_max_in

        # 出边相关率：当前实体有多少条出边的关系名与问句对得上
        relevant = 0
        # 答案可达率：当前实体有多少条出边直接落到「答案类型」的实体上
        to_answer_type = 0
        for e in edges:
            words = RELATION_KEYWORDS.get(e.relation, ())
            if any(w in ctx.question for w in words):
                relevant += 1
            if ctx.answer_type and self.kg.entity_type(e.tail) == ctx.answer_type:
                to_answer_type += 1

        return [*phi, indeg, relevant / n, to_answer_type / n]


# ---------------------------------------------------------------- 打分器


@dataclass
class PathScorer:
    """把训练好的模型包装成 (state, ctx) → [0,1] 的打分函数。"""

    model: object
    extractor: FeatureExtractor

    def __call__(self, s: State, ctx: HeuristicContext) -> float:
        x = np.asarray([self.extractor(s, ctx)], dtype=float)
        return float(self.model.predict_proba(x)[0, 1])

    @classmethod
    def load(cls, kg: KGIndex, path: Path = MODEL_PATH) -> "PathScorer":
        model = joblib.load(path)
        return cls(model=model, extractor=FeatureExtractor(kg))


# ---------------------------------------------------------------- 训练


def build_matrix(
    questions: list[dict],
    kg: KGIndex,
    max_states: int = 1200,
    label_mode: str = "reach",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """返回 X, y, qid 索引（qid 用整数编码，便于按题分组划分）。

    label_mode:
      - "reach"       : dist(实体, 答案) ≤ 剩余跳数 → 正样本。覆盖多路径，但被深度主导；
      - "gold_prefix" : 该路径前缀恰好是某条 gold 路径的前缀 → 正样本。稀疏，但只奖励
                        「关系链走对了」，不会被「快到终点了」这种深度先验带偏。
    """
    extractor = FeatureExtractor(kg=kg)
    rows: list[list[float]] = []
    labels: list[int] = []
    groups: list[int] = []

    for gi, q in enumerate(questions):
        problem = KGSearchProblem(ProblemSpec.from_question(q), kg)
        ctx = HeuristicContext(question=q["question"], answer_type=q.get("answer_type"), K=q["hop"])

        gold_prefixes: set[tuple] = set()
        if label_mode == "gold_prefix":
            for path in q["gold_paths"]:
                path = tuple(tuple(e) for e in path)
                for i in range(1, len(path) + 1):
                    gold_prefixes.add(path[:i])
        else:
            dist = dist_to_answers(kg, problem.spec.answers, q["hop"])

        for s in enumerate_states(problem, max_states=max_states):
            if label_mode == "gold_prefix":
                label = 1 if s.path in gold_prefixes else 0
            else:
                label = 1 if dist.get(s.entity, 10**6) <= s.k else 0
            rows.append(extractor(s, ctx))
            labels.append(label)
            groups.append(gi)

    return np.asarray(rows, dtype=float), np.asarray(labels, dtype=int), np.asarray(groups, dtype=int)


def train_model(
    X: np.ndarray, y: np.ndarray, groups: np.ndarray, seed: int = 42
) -> tuple[object, dict]:
    """按题分组留出 20% 做评估，其余训练。返回 (pipeline, metrics)。"""
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    rng.shuffle(uniq)
    n_eval = max(1, int(len(uniq) * 0.2))
    eval_groups = set(uniq[:n_eval].tolist())
    mask = np.array([g in eval_groups for g in groups])

    X_tr, y_tr = X[~mask], y[~mask]
    X_ev, y_ev = X[mask], y[mask]

    clf = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed),
    )
    clf.fit(X_tr, y_tr)

    prob = clf.predict_proba(X_ev)[:, 1]
    metrics = {
        "n_samples": int(len(y)),
        "n_train": int(len(y_tr)),
        "n_eval": int(len(y_ev)),
        "positive_rate": round(float(y.mean()), 4),
        "pr_auc": round(float(average_precision_score(y_ev, prob)), 4),
        "roc_auc": round(float(roc_auc_score(y_ev, prob)), 4),
    }
    prec, rec, _ = precision_recall_curve(y_ev, prob)
    idx = int(np.argmax(rec >= 0.8))
    metrics["precision_at_recall80"] = round(float(prec[idx]), 4)

    coef = clf.named_steps["logisticregression"].coef_[0]
    metrics["coef"] = {n: round(float(c), 3) for n, c in zip(FEATURE_NAMES, coef)}
    metrics["intercept"] = round(float(clf.named_steps["logisticregression"].intercept_[0]), 3)
    return clf, metrics


def save_model(model: object, path: Path = MODEL_PATH) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    return path
