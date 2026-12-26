"""磁盘缓存：key = sha256(model + role + system + user)。

为什么要缓存：同一路径在 GA 的多个个体、多个配置里会被反复打分；
实测路径重复率很高，缓存能把调用量压掉一大半（报告里要报命中率）。
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CACHE_DIR = ROOT / "data" / "cache" / "llm"


@dataclass
class LLMCache:
    cache_dir: Path = DEFAULT_CACHE_DIR
    model: str = "mock"
    hits: int = 0
    misses: int = 0
    _mem: dict[str, str] = field(default_factory=dict, init=False)

    def __post_init__(self) -> None:
        self.cache_dir = Path(self.cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _key(self, fingerprint: str) -> str:
        return hashlib.sha256(f"{self.model}\u0000{fingerprint}".encode("utf-8")).hexdigest()

    def get(self, fingerprint: str) -> str | None:
        k = self._key(fingerprint)
        if k in self._mem:
            self.hits += 1
            return self._mem[k]
        path = self.cache_dir / f"{k}.json"
        if path.exists():
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
                self._mem[k] = payload["response"]
                self.hits += 1
                return payload["response"]
            except (json.JSONDecodeError, KeyError):
                pass
        self.misses += 1
        return None

    def put(self, fingerprint: str, role: str, response: str) -> None:
        k = self._key(fingerprint)
        self._mem[k] = response
        (self.cache_dir / f"{k}.json").write_text(
            json.dumps(
                {"role": role, "response": response, "ts": int(time.time())},
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return round(self.hits / total, 4) if total else 0.0

    def stats(self) -> dict:
        return {"hits": self.hits, "misses": self.misses, "hit_rate": self.hit_rate}
