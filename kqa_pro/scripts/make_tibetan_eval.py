"""把 100 题评测集的问题用 LLM 译成藏语，产出 data/kqa_pro/tibetan_eval.jsonl"""
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.llm import chat  # noqa: E402

SYS = "你是专业翻译，只输出藏语句子，不要解释、不要加引号。"


def translate(en):
    prompt = (
        "把下面的英文问句翻译成藏语（藏文书面语）。人名、地名、作品名请按藏语习惯音译或保留通用译名。"
        "只输出藏文译文：\n" + en
    )
    for _ in range(3):
        try:
            txt = chat(prompt, system=SYS, temperature=0.0, max_tokens=200).strip()
            if any("\u0f00" <= ch <= "\u0fff" for ch in txt):
                return txt
        except Exception:  # noqa: BLE001
            time.sleep(2)
    return ""


def main():
    rows = [json.loads(l) for l in open(ROOT / "results" / "eval_astar_astar100.jsonl", encoding="utf-8")]
    out_path = ROOT / "data" / "kqa_pro" / "tibetan_eval.jsonl"
    done = {}
    if out_path.exists():
        for l in open(out_path, encoding="utf-8"):
            r = json.loads(l)
            if r.get("bo"):
                done[r["en"]] = r
    todo = [r for r in rows if r["question"] not in done]
    print("todo:", len(todo), "done:", len(done), flush=True)

    def one(r):
        bo = translate(r["question"])
        return {
            "en": r["question"],
            "bo": bo,
            "answer": r["gold"],
            "gold_set": r.get("gold_set") or [r["gold"]],
            "hop": r.get("hop"),
            "split": r.get("split"),
        }

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=6) as ex:
        new = list(ex.map(one, todo))
    with open(out_path, "a", encoding="utf-8") as f:
        for r in new:
            if r["bo"]:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    ok = sum(1 for r in new if r["bo"])
    print(f"translated {ok}/{len(new)} in {time.time()-t0:.0f}s -> {out_path}")
    for r in new[:5]:
        print("- EN:", r["en"][:80])
        print("  BO:", r["bo"][:80])


if __name__ == "__main__":
    main()
