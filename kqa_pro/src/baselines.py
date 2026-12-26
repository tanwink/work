"""三条对照基线：LLM-only / RAG / CoT。"""
import re

from sklearn.feature_extraction.text import TfidfVectorizer

from .llm import chat

ANS_SYS = "你是知识图谱问答模型。只输出答案实体的英文原名，不要解释、不要标点以外的多余文字。"


def build_docs(kg, max_rel=60):
    docs, ids = [], []
    for qid, e in kg.entities.items():
        parts = [e.get("name", "")]
        for r in (e.get("relations") or [])[:max_rel]:
            obj = r.get("object")
            oname = kg.name(obj) if isinstance(obj, str) and obj in kg.entities else ""
            parts.append(f"{r.get('predicate')}: {oname}")
        for a in (e.get("attributes") or [])[:20]:
            v = (a.get("value") or {}).get("value")
            parts.append(f"{a.get('key')}: {v}")
        docs.append(", ".join(p for p in parts if p))
        ids.append(qid)
    return docs, ids


class Rag:
    def __init__(self, kg):
        self.kg = kg
        self.docs, self.ids = build_docs(kg)
        self.vec = TfidfVectorizer(lowercase=True, stop_words="english", max_features=200000, sublinear_tf=True)
        self.mat = self.vec.fit_transform(self.docs)

    def retrieve(self, query_en, k=5):
        from sklearn.metrics.pairwise import cosine_similarity

        qv = self.vec.transform([query_en])
        sims = cosine_similarity(qv, self.mat)[0]
        idx = sims.argsort()[::-1][:k]
        return [(self.ids[i], self.docs[i], float(sims[i])) for i in idx]


def llm_only(q, lang="bo"):
    prompt = f"问题（{'藏语' if lang == 'bo' else '英语'}）: {q}\n直接给出答案实体的英文原名。"
    return chat(prompt, system=ANS_SYS, temperature=0.0, max_tokens=40)


def cot(q, lang="bo"):
    prompt = (
        f"问题（{'藏语' if lang == 'bo' else '英语'}）: {q}\n"
        "请一步步推理（不超过 80 字），最后一行只写「答案: <英文实体原名>」。"
    )
    txt = ""
    for _ in range(2):
        try:
            txt = chat(prompt, system="你是知识图谱问答模型，最后必须给出英文实体名答案。", temperature=0.0, max_tokens=260)
            if txt.strip():
                break
        except Exception:  # noqa: BLE001
            pass
    txt = (txt or "").strip()
    if not txt:
        return ""
    m = re.search(r"答案[:：]\s*([^\n]+)", txt)
    if m:
        return m.group(1).strip()
    lines = [l.strip() for l in txt.splitlines() if l.strip()]
    return lines[-1] if lines else ""


def rag_answer(rag, q, q_en=None, k=5, lang="bo"):
    ctx = "\n".join(f"- {d[:400]}" for _, d, _ in rag.retrieve(q_en or q, k=k))
    prompt = (
        f"问题（{'藏语' if lang == 'bo' else '英语'}）: {q}\n"
        f"参考知识图谱片段：\n{ctx}\n\n"
        "请根据片段给出答案实体的英文原名，只输出这个名字。"
    )
    return chat(prompt, system=ANS_SYS, temperature=0.0, max_tokens=40)


def norm(s):
    s = str(s or "").lower()
    s = re.sub(r"^(the|a|an)\s+", "", s.strip())
    s = re.sub(r"[^a-z0-9]+", " ", s).strip()
    return " ".join(s.split())


def match(pred, gold_set):
    p = norm(pred)
    if not p:
        return False
    for g in gold_set:
        gg = norm(g)
        if not gg:
            continue
        if p == gg or p.endswith(" " + gg) or p.startswith(gg + " "):
            return True
    return False
