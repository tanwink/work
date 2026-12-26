"""藏语 100 题上跑四条：LLM-only / CoT / RAG / 本文（A*）。

流程：先回译（藏→英，缓存 backtrans.jsonl），再分别评测。
"""
import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.baselines import Rag, cot, llm_only, match, rag_answer  # noqa: E402
from src.config import KB_PATH  # noqa: E402
from src.kg import KG  # noqa: E402
from src.pipeline import answer as ours_answer  # noqa: E402
from src.tibetan import to_english  # noqa: E402


def load_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")] if Path(p).exists() else []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--which", default="llm_only,cot,rag,ours")
    ap.add_argument("--tag", default="tibetan")
    ap.add_argument("--eval-file", default="tibetan_eval.jsonl")
    ap.add_argument("--bt-file", default="backtrans.jsonl")
    args = ap.parse_args()
    methods = args.which.split(",")

    rows = load_jsonl(ROOT / "data" / "kqa_pro" / args.eval_file)[: args.limit or None]
    print("items:", len(rows), flush=True)

    # 1) 回译（藏->英），缓存
    bt_path = ROOT / "data" / "kqa_pro" / args.bt_file
    bt = {r["en"]: r["bt"] for r in load_jsonl(bt_path) if r.get("bt")}
    todo = [r for r in rows if r["en"] not in bt]
    if todo:
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            for r, b in zip(todo, ex.map(lambda x: to_english(x["bo"]), todo)):
                bt[r["en"]] = b
        print(f"backtranslated {len(todo)} in {time.time()-t0:.0f}s", flush=True)
        with open(bt_path, "w", encoding="utf-8") as f:
            for k, v in bt.items():
                f.write(json.dumps({"en": k, "bt": v}, ensure_ascii=False) + "\n")

    kg = KG(KB_PATH)
    rag = None
    if "rag" in methods:
        t0 = time.time()
        rag = Rag(kg)
        print(f"RAG index built in {time.time()-t0:.0f}s", flush=True)

    def run(r):
        q = r["bo"]
        e = bt.get(r["en"], r["en"])
        out = {"en": r["en"], "bo": q, "bt": e, "gold_set": r["gold_set"], "hop": r["hop"]}
        def safe(fn, name):
            try:
                return fn()
            except Exception as ex:  # noqa: BLE001
                out[name] = {"pred": None, "hit": False, "err": repr(ex)[:120]}
                return None
        if "llm_only" in methods:
            p = safe(lambda: llm_only(q, lang="bo"), "llm_only")
            if p is not None:
                out["llm_only"] = {"pred": str(p).strip()[:120], "hit": match(p, r["gold_set"])}
        if "cot" in methods:
            p = safe(lambda: cot(q, lang="bo"), "cot")
            if p is not None:
                out["cot"] = {"pred": str(p).strip()[:120], "hit": match(p, r["gold_set"])}
        if "rag" in methods:
            p = safe(lambda: rag_answer(rag, q, q_en=e, k=5, lang="bo"), "rag")
            if p is not None:
                out["rag"] = {"pred": str(p).strip()[:120], "hit": match(p, r["gold_set"])}
        if "ours" in methods:
            res = safe(lambda: ours_answer(kg, e), "ours")
            if res is not None:
                p = res.get("answer")
                out["ours"] = {"pred": p, "hit": match(p, r["gold_set"]), "path": res.get("path"), "score": res.get("score"), "starts": res.get("starts"), "link": res.get("link")}
        return out

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        res = list(ex.map(run, rows))
    print(f"done {len(res)} in {time.time()-t0:.0f}s", flush=True)

    print("\n== Tibetan 100 questions ==")
    n = len(res)
    for m in methods:
        if m not in res[0]:
            continue
        hit = sum(r[m]["hit"] for r in res)
        s = f"{m:9s} hit@1 = {hit}/{n} = {hit/n:.1%}"
        for h in (1, 2):
            rs = [r for r in res if r.get("hop") == h]
            if rs:
                hh = sum(r[m]["hit"] for r in rs)
                s += f" | hop{h}: {hh}/{len(rs)}={hh/len(rs):.0%}"
        print(s)

    out_file = ROOT / "results" / f"eval_{args.tag}.jsonl"
    with open(out_file, "w", encoding="utf-8") as f:
        for r in res:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("saved:", out_file)


if __name__ == "__main__":
    main()
