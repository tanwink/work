"""pytest 共享夹具。

不使用 pytest 内置的 tmp_path：它在沙箱里对 basetemp 做 rmdir 会触发 PermissionError。
这里统一在工作区内建临时目录，且不做删除（体积很小）。
"""

from __future__ import annotations

import uuid
from pathlib import Path

import pytest

WORK_ROOT = Path(".test_work")


@pytest.fixture
def tmp_work() -> Path:
    d = WORK_ROOT / uuid.uuid4().hex[:12]
    d.mkdir(parents=True, exist_ok=True)
    return d
