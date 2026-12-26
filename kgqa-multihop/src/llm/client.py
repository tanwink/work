"""LLM 客户端：OpenAI 兼容接口 + 确定性 Mock。

只做「发请求、拿文本」，解析与校验在 schema/service 层。
环境变量约定：
    DEEPSEEK_API_KEY  或  OPENAI_API_KEY
    LLM_BASE_URL      默认 https://api.deepseek.com/v1
    LLM_MODEL         默认 deepseek-chat
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

ROOT = Path(__file__).resolve().parents[2]
ENV_FILE = ROOT / ".env.local"


def read_env_file(path: Path = ENV_FILE) -> dict[str, str]:
    """读取 .env.local（KEY=VALUE，支持 # 注释）。文件不存在则返回空。"""
    if not path.exists():
        return {}
    out: dict[str, str] = {}
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, _, v = line.partition("=")
            out[k.strip()] = v.strip().strip('"').strip("'")
    except OSError:
        return {}
    return out


@dataclass(frozen=True)
class LLMRequest:
    role: str  # legality | score | explain
    system: str
    user: str

    def fingerprint(self) -> str:
        return f"{self.role}\u0000{self.system}\u0000{self.user}"


class LLMClient(Protocol):
    def complete(self, req: LLMRequest) -> str: ...


@dataclass
class LLMConfig:
    model: str = field(default_factory=lambda: os.environ.get("LLM_MODEL", "deepseek-chat"))
    base_url: str = field(
        default_factory=lambda: os.environ.get("LLM_BASE_URL", "https://api.deepseek.com/v1").rstrip("/")
    )
    api_key_env: str = "DEEPSEEK_API_KEY"
    temperature: float = 0.0
    max_tokens: int = 160
    timeout_s: float = 30.0
    retries: int = 2

    def api_key(self) -> str | None:
        for name in (self.api_key_env, "OPENAI_API_KEY", "DEEPSEEK_API_KEY"):
            v = os.environ.get(name)
            if v:
                return v
        return read_env_file().get(self.api_key_env) or read_env_file().get("DEEPSEEK_API_KEY")

    def key_source(self) -> str:
        for name in (self.api_key_env, "OPENAI_API_KEY", "DEEPSEEK_API_KEY"):
            if os.environ.get(name):
                return f"环境变量 {name}"
        if read_env_file().get(self.api_key_env) or read_env_file().get("DEEPSEEK_API_KEY"):
            return f"文件 {ENV_FILE.name}"
        return "未找到"


class OpenAICompatibleClient:
    """最小实现：POST {base_url}/chat/completions。"""

    def __init__(self, cfg: LLMConfig | None = None):
        self.cfg = cfg or LLMConfig()

    def complete(self, req: LLMRequest) -> str:
        key = self.cfg.api_key()
        if not key:
            raise RuntimeError(
                f"未设置 API key（环境变量 {self.cfg.api_key_env} / OPENAI_API_KEY / DEEPSEEK_API_KEY）"
            )
        body = json.dumps(
            {
                "model": self.cfg.model,
                "messages": [
                    {"role": "system", "content": req.system},
                    {"role": "user", "content": req.user},
                ],
                "temperature": self.cfg.temperature,
                "max_tokens": self.cfg.max_tokens,
            },
            ensure_ascii=False,
        ).encode("utf-8")

        last_err: Exception | None = None
        for attempt in range(self.cfg.retries + 1):
            http = urllib.request.Request(
                f"{self.cfg.base_url}/chat/completions",
                data=body,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {key}",
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(http, timeout=self.cfg.timeout_s) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                return payload["choices"][0]["message"]["content"]
            except (urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError) as e:
                last_err = e
                time.sleep(0.8 * (attempt + 1))
        raise RuntimeError(f"LLM 调用失败: {last_err}")


class MockClient:
    """确定性 Mock：按 role 返回固定结构的 JSON，用于离线开发与单元测试。

    fail_times > 0 时前 N 次调用抛错，用来测试重试与回退。
    """

    def __init__(self, scores: dict[str, float] | None = None, fail_times: int = 0):
        self.calls: list[LLMRequest] = []
        self.fail_times = fail_times
        self.scores = scores or {}

    def complete(self, req: LLMRequest) -> str:
        self.calls.append(req)
        if self.fail_times > 0:
            self.fail_times -= 1
            raise RuntimeError("mock failure")

        if req.role == "legality":
            return json.dumps({"legal": 1, "reason": "mock：动作与问句语义一致"}, ensure_ascii=False)
        if req.role == "score":
            # 从 user prompt 里抄一个稳定的伪分数，保证同一输入同一输出
            h = sum(ord(c) for c in req.user) % 100
            return json.dumps({"score": round(0.3 + 0.6 * h / 100, 2), "reason": "mock"}, ensure_ascii=False)
        if req.role == "explain":
            return json.dumps({"explanation": "mock：沿关系链逐步缩小范围后命中答案。"}, ensure_ascii=False)
        return "{}"


class BrokenJSONClient:
    """总是返回非 JSON，用来测试 schema 校验与回退。"""

    def __init__(self):
        self.calls = 0

    def complete(self, req: LLMRequest) -> str:
        self.calls += 1
        return "抱歉，我无法回答这个问题。"
