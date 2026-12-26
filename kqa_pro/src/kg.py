import collections
import json


class KG:
    """KQA Pro 子图：实体、关系三元组（双向邻接）、属性。"""

    def __init__(self, path):
        raw = json.load(open(path, encoding="utf-8"))
        self.entities = raw["entities"]
        self.concepts = raw.get("concepts", {})
        self.name2ids = collections.defaultdict(list)
        for qid, e in self.entities.items():
            self.name2ids[e.get("name", "")].append(qid)
        self._adj = None

    def name(self, qid):
        e = self.entities.get(qid)
        return e.get("name", qid) if isinstance(e, dict) else str(qid)

    def concept_names(self, qid):
        e = self.entities.get(qid) or self.concepts.get(qid) or {}
        out = []
        for c in e.get("instanceOf") or []:
            cc = self.concepts.get(c)
            if isinstance(cc, dict) and cc.get("name"):
                out.append(cc["name"])
        return out

    def _closure(self, cid):
        seen, stack = set(), [cid]
        while stack:
            c = stack.pop()
            if c in seen:
                continue
            seen.add(c)
            cc = self.concepts.get(c)
            if isinstance(cc, dict):
                stack.extend(cc.get("instanceOf") or [])
        return seen

    def concept_names_full(self, qid):
        """含上位概念的 instanceOf 闭包（FilterConcept 需要）。"""
        e = self.entities.get(qid) or {}
        names = set()
        for c in e.get("instanceOf") or []:
            for cid in self._closure(c):
                cc = self.concepts.get(cid)
                if isinstance(cc, dict) and cc.get("name"):
                    names.add(cc["name"])
        return names

    @property
    def adj(self):
        if self._adj is None:
            adj = collections.defaultdict(list)
            for qid, e in self.entities.items():
                for r in e.get("relations") or []:
                    pred = r.get("predicate")
                    obj = r.get("object")
                    direc = r.get("direction", "forward")
                    if not pred or not isinstance(obj, str) or obj not in self.entities:
                        continue
                    adj[qid].append({"predicate": pred, "direction": direc, "other": obj})
                    back = "backward" if direc == "forward" else "forward"
                    adj[obj].append({"predicate": pred, "direction": back, "other": qid})
            self._adj = adj
        return self._adj

    def relations_of(self, qid):
        return self.adj.get(qid, [])

    def relation_options(self, qid, limit=40):
        cnt = collections.Counter()
        for r in self.relations_of(qid):
            cnt[(r["predicate"], r["direction"])] += 1
        return [{"predicate": p, "direction": d, "count": c} for (p, d), c in cnt.most_common(limit)]

    def neighbors(self, qid, predicate, direction, limit=20):
        seen, out = set(), []
        for r in self.relations_of(qid):
            if r["predicate"] == predicate and r["direction"] == direction and r["other"] not in seen:
                seen.add(r["other"])
                out.append(r["other"])
        return out[:limit]

    def attribute_texts(self, qid):
        out = []
        for a in self.entities.get(qid, {}).get("attributes") or []:
            v = a.get("value") or {}
            out.append(f"{a.get('key')}: {v.get('value')}")
        return out
