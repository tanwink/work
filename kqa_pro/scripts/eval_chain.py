import argparse
import json
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import KB_PATH, VAL_PATH, DATA_DIR  # noqa: E402
from src.kg import KG  # noqa: E402
from src.pipeline import answer  # noqa: E402
from src.program_exec import exec_program  # noqa: E402

ALLOWED = {"Find", "Relate", "FilterConcept", "What"}


def clean_chain_subset(data, names):
    out = []
    for x in data:
        fs = [p["function"] for p in x["program"]]
        if set(fs) <= ALLOWED and "Relate" in fs and x["answer"] in names:
            out.append(x)
    return out


def norm_ans(s):
    return " ".join(str(s).lower().split())


def hop_of(x):
    return sum(1 for p in x["program"] if p["function"] == "Relate")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n1", type=int, default=70)
    ap.add_argument("--n2", type=int, default=30)
    ap.add_argument("--method", default="astar")
    ap.add_argument("--budget", type=int, default=5)
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="run")
    args = ap.parse_args()

    kg = KG(KB_PATH)
    names = set(kg.name2ids)
    pool = []
    for fn in ("train.json", "val.json"):
        data = json.load(open(DATA_DIR / fn, encoding="utf-8"))
        for x in clean_chain_subset(data, names):
            x["_split"] = fn.replace(".json", "")
            pool.append(x)
    p1 = [x for x in pool if hop_of(x) == 1]
    p2 = [x for x in pool if hop_of(x) == 2]
    rng = random.Random(args.seed)
    rng.shuffle(p1)
    rng.shuffle(p2)
    subset = p1[: args.n1] + p2[: args.n2]
    rng.shuffle(subset)
    print(f"pool: hop1={len(p1)} hop2={len(p2)} -> sampling n1={len(subset)-min(args.n2,len(p2))} n2={min(args.n2,len(p2))}", flush=True)

    def run_one(x):
        t0 = time.time()
        gold_ids = exec_program(kg, x["program"]) or set()
        gold_names = {kg.name(i) for i in gold_ids} or {x["answer"]}
        try:
            res = answer(kg, x["question"], method=args.method, max_depth=args.depth, budget=args.budget)
        except Exception as e:  # noqa: BLE001
            res = {"answer": None, "note": repr(e), "score": 0, "path": [], "starts": [], "calls": 0}
        pred = res.get("answer")
        res["question"] = x["question"]
        res["gold"] = x["answer"]
        res["gold_set"] = sorted(gold_names)
        res["hop"] = hop_of(x)
        res["split"] = x["_split"]
        res["hit"] = pred is not None and norm_ans(pred) in {norm_ans(g) for g in gold_names}
        res["hit_exact"] = norm_ans(pred) == norm_ans(x["answer"])
        res["secs"] = round(time.time() - t0, 1)
        return res

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        rows = list(ex.map(run_one, subset))
    for h in (1, 2):
        rs = [r for r in rows if r["hop"] == h]
        if rs:
            print(f"  hop{h}: n={len(rs)} set-hit={sum(r['hit'] for r in rs)}/{len(rs)} = {sum(r['hit'] for r in rs)/len(rs):.1%}")
    hit = sum(r["hit"] for r in rows)
    exact = sum(r["hit_exact"] for r in rows)
    calls = sum(r.get("calls") or 0 for r in rows)
    print(f"[{args.method}] n={len(rows)} set-hit@1={hit}/{len(rows)} = {hit/len(rows):.1%} | exact@1={exact}/{len(rows)} = {exact/len(rows):.1%} | llm_calls={calls} | {time.time()-t0:.0f}s")
    for r in rows:
        if not r["hit"]:
            print(f"  XX hop{r['hop']} gold={r['gold']!r} pred={r.get('answer')!r} score={r.get('score')} path={r.get('path')} starts={r.get('starts')} link={r.get('link')}")
            print("      Q:", r["question"][:140])

    out_dir = ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    out_file = out_dir / f"eval_{args.method}_{args.tag}.jsonl"
    with open(out_file, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("saved:", out_file)


if __name__ == "__main__":
    main()
