"""验证 API key 是否可用 —— 不打印 key，只打印来源与一次最小调用的结果。

用法:
    python scripts/check_llm.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.llm.client import ENV_FILE, LLMConfig, LLMRequest, read_env_file  # noqa: E402
from src.llm.client import OpenAICompatibleClient  # noqa: E402


def main() -> int:
    cfg = LLMConfig()
    source = cfg.key_source()
    print(f"key 来源: {source}")
    print(f"base_url: {cfg.base_url}")
    print(f"model   : {cfg.model}")

    if cfg.api_key() is None:
        print(f"\n[未配置] 没有找到 key。两种方式任选其一：")
        print(f"  1) 在 {ENV_FILE} 写入一行：DEEPSEEK_API_KEY=sk-xxxx")
        print(f"  2) 设置环境变量 DEEPSEEK_API_KEY 后重启终端 / 应用")
        return 1

    client = OpenAICompatibleClient(cfg)
    req = LLMRequest(
        role="ping",
        system='你是连通性测试程序，只输出 JSON，不要解释。',
        user='请输出 {"ok": 1}',
    )
    t0 = time.perf_counter()
    try:
        text = client.complete(req)
    except Exception as e:  # noqa: BLE001
        print(f"\n[失败] {type(e).__name__}: {e}")
        print("常见原因：key 错误 / 余额不足 / 网络不通 / base_url 不匹配")
        return 1

    dt = time.perf_counter() - t0
    preview = text.strip().replace("\n", " ")[:80]
    print(f"\n[成功] 延迟 {dt:.2f}s，返回 {len(text)} 字符")
    print(f"  响应预览: {preview}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
