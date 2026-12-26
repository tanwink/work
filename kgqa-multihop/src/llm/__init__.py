"""LLM 接入层：契约、缓存、校验、回退。

对外只暴露 LLMService 的三个方法：
    legality(...) -> {"legal": 0/1, "reason": str}
    score(...)    -> float ∈ [0,1]
    explain(...)  -> str

所有调用都可缓存、可预算、可回退；模型不接触答案集，只对搜索树节点打分。
"""

from .cache import LLMCache
from .client import LLMConfig, LLMRequest, MockClient, OpenAICompatibleClient
from .service import LLMService, LLMStats

__all__ = [
    "LLMCache",
    "LLMConfig",
    "LLMRequest",
    "MockClient",
    "OpenAICompatibleClient",
    "LLMService",
    "LLMStats",
]
