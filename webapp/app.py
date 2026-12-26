"""知识图谱多跳推理路径搜索系统 · 后端（零第三方依赖，仅标准库）。

启动：
    python webapp/app.py            # 默认 http://127.0.0.1:8020

接口：
    GET  /                前端页面
    GET  /api/samples     样例问题列表（来自测试集）
    POST /api/ask         {"q": "问题文本 或 题号"}  → 五种配置对比推理结果

说明：搜索内核、图谱索引、启发式与规则均直接复用报告三的代码
（materials/kgqa/kgqa-multihop-agent/src），本文件只做 HTTP 封装与可视化数据整理。
"""

from __future__ import annotations

import json
import sys
import traceback
from difflib import SequenceMatcher
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
# 兼容两种目录：课程工作区（materials/...）与公开仓库（kgqa-multihop/）
REPORT3 = next(
    (c for c in (ROOT / "materials" / "kgqa" / "kgqa-multihop-agent", ROOT / "kgqa-multihop") if c.exists()),
    ROOT / "kgqa-multihop",
)
sys.path.insert(0, str(REPORT3))

from src.eval.runner import SearchConfig, run_config  # noqa: E402
from src.kg.query import KGIndex  # noqa: E402

CONFIG_DIR = REPORT3 / "experiments" / "configs"
SPLIT_DIR = REPORT3 / "data" / "splits"

# 演示用的五种配置：盲目搜索 → 启发式 → GA 调参 → 学习评估器 → 规则硬约束 → MCTS
DEMO_CONFIGS = [
    ("c1_bfs", "BFS（盲目搜索）"),
    ("c3_astar_hand", "A* + 手写 h"),
    ("c4_astar_ga", "A* + GA 优化 h"),
    ("c5_astar_ml", "A* + GA + ML 路径分类器"),
    ("c7_rules_hard", "A* + GA + 专家规则"),
    ("c8_mcts", "MCTS（200 次模拟预算）"),
]


class Service:
    def __init__(self) -> None:
        self.kg = KGIndex.from_files()
        self.questions: list[dict] = []
        seen = set()
        for split in ("test", "val", "train"):
            path = SPLIT_DIR / f"{split}.jsonl"
            if not path.exists():
                continue
            for line in path.open(encoding="utf-8"):
                q = json.loads(line)
                if q["qid"] not in seen:
                    seen.add(q["qid"])
                    self.questions.append(q)
        self.by_qid = {q["qid"]: q for q in self.questions}
        self.configs = []
        for fname, label in DEMO_CONFIGS:
            raw = json.loads((CONFIG_DIR / f"{fname}.json").read_text(encoding="utf-8"))
            raw["name"] = label
            self.configs.append(SearchConfig.from_dict(raw))

    # ---------- 问题匹配 ----------
    def match_question(self, text: str) -> dict | None:
        text = (text or "").strip()
        if not text:
            return None
        if text in self.by_qid:
            return self.by_qid[text]
        # 直接包含题干实体名的优先
        exact = [q for q in self.questions if q["question"].strip() == text]
        if exact:
            return exact[0]
        scored = []
        for q in self.questions:
            r = SequenceMatcher(None, text, q["question"]).ratio()
            # 主题实体名被完整提到时加权
            if q.get("topic_name") and q["topic_name"] in text:
                r += 0.15
            scored.append((r, q))
        scored.sort(key=lambda x: -x[0])
        best_score, best = scored[0]
        return best if best_score >= 0.45 else None

    # ---------- 单题推理 ----------
    def solve(self, q: dict) -> dict:
        out = {
            "qid": q["qid"],
            "question": q["question"],
            "hop": q["hop"],
            "topic": q.get("topic_name"),
            "answer_type": q.get("answer_type"),
            "gold": q.get("answer_names") or q.get("answers") or [],
            "methods": [],
        }
        for cfg in self.configs:
            try:
                res = run_config([q], self.kg, cfg)[0]
            except Exception as exc:  # noqa: BLE001
                out["methods"].append({"name": cfg.name, "error": repr(exc)[:200]})
                continue
            path = []
            if res.path:
                for head, rel, tail in res.path:
                    path.append({
                        "from": self.kg.name(head), "rel": rel, "to": self.kg.name(tail),
                    })
            out["methods"].append({
                "name": cfg.name,
                "success": bool(res.success),
                "expanded": res.expanded,
                "generated": res.generated,
                "steps": res.steps,
                "elapsed_ms": round(res.elapsed_ms, 2),
                "budget_exhausted": bool(res.budget_exhausted),
                "answers": [self.kg.name(x) for x in res.found][:8],
                "path": path,
            })
        return out

    def samples(self, n: int = 12) -> list[dict]:
        # 演示优先选“BFS 与 A* 差距大”的题，便于一屏看出启发式收益
        demo_qids = ["4hop_4B_0387", "3hop_3E_0352", "4hop_4A_0369", "3hop_3A_0208", "2hop_2A_0012"]
        out, seen = [], set()
        for qid in demo_qids:
            q = self.by_qid.get(qid)
            if q:
                out.append({"qid": q["qid"], "question": q["question"], "hop": q["hop"]})
                seen.add(qid)
        for q in self.questions:
            if len(out) >= n:
                break
            if q["qid"] not in seen:
                out.append({"qid": q["qid"], "question": q["question"], "hop": q["hop"]})
                seen.add(q["qid"])
        return out[:n]


SERVICE: Service | None = None
INDEX_HTML = (Path(__file__).resolve().parent / "index.html")


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):  # 安静一点
        pass

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, obj) -> None:
        self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"),
                   "application/json; charset=utf-8")

    def do_GET(self):  # noqa: N802
        path = urlsplit(self.path).path
        if path in ("/", "/index.html"):
            self._send(200, INDEX_HTML.read_bytes(), "text/html; charset=utf-8")
        elif path == "/api/samples":
            self._json(200, {"samples": SERVICE.samples()})
        elif path == "/api/stats":
            self._json(200, {"kg": SERVICE.kg.stats() if hasattr(SERVICE.kg, "stats") else {}})
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self):  # noqa: N802
        if self.path != "/api/ask":
            self._json(404, {"error": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
            payload = json.loads(self.rfile.read(length) or b"{}")
            q = SERVICE.match_question(payload.get("q", ""))
            if q is None:
                self._json(200, {"ok": False, "error": "未在知识库中匹配到该问题，请从样例中选择或改写。"})
                return
            self._json(200, {"ok": True, "result": SERVICE.solve(q)})
        except Exception:  # noqa: BLE001
            self._json(500, {"ok": False, "error": traceback.format_exc()[-500:]})


def main() -> None:
    global SERVICE
    print("加载图谱与题目 ...", flush=True)
    SERVICE = Service()
    print(f"图谱三元组 {len(SERVICE.kg)}，题目 {len(SERVICE.questions)}，配置 {len(SERVICE.configs)}", flush=True)
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8020)
    args = ap.parse_args()
    host, port = "127.0.0.1", args.port
    srv = ThreadingHTTPServer((host, port), Handler)
    print(f"系统已启动： http://{host}:{port}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
