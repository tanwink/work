"""生成提交压缩包：只打包要交的内容，控制在 5 MB 以内。

用法: python scripts/make_submission.py
产物: 提交_kgqa-multihop-agent.zip
"""

from __future__ import annotations

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "提交_kgqa-multihop-agent.zip"
TOP = "kgqa-multihop-agent"

# 整目录打包
DIRS = [
    "src", "scripts", "tests", "docs", "models",
    "experiments/configs", "experiments/results",
    "data/processed", "data/splits",
]
# 单独文件
FILES = [
    "README.md", "开发文档.md", "DEMO说明.md", "demo.py", "运行DEMO.bat",
    ".gitignore", "pytest.ini", ".env.example",
    "课程报告_大模型推理路径搜索.docx",
]
# experiments 下的脚本
EXTRA_GLOB = ["experiments/*.py"]

EXCLUDE_PARTS = {"__pycache__", ".pytest_cache", ".git"}
EXCLUDE_SUFFIX = {".pyc", ".pyo"}


def keep(path: Path) -> bool:
    if any(p in EXCLUDE_PARTS for p in path.parts):
        return False
    if path.suffix in EXCLUDE_SUFFIX:
        return False
    if path.name == ".env.local":
        return False
    return True


def main() -> int:
    entries: list[Path] = []
    for d in DIRS:
        base = ROOT / d
        if base.is_dir():
            entries += [p for p in base.rglob("*") if p.is_file() and keep(p)]
    for f in FILES:
        p = ROOT / f
        if p.is_file():
            entries.append(p)
    for pattern in EXTRA_GLOB:
        entries += [p for p in ROOT.glob(pattern) if p.is_file() and keep(p)]

    readme = f"""# 提交包说明

本包为课程项目「{TOP}」的完整源代码与实验材料。

## 内容

| 目录 | 说明 |
|---|---|
| src/ | 源代码（搜索内核、GA、LLM 接入、机器学习、规则、智能体、可视化） |
| scripts/ | 数据构建、校验、训练、演示脚本 |
| tests/ | 208 项单元测试 |
| experiments/ | 实验脚本、配置与全部结果表 |
| data/processed/ | 知识图谱（27821 条三元组）与 450 道问答 |
| data/splits/ | 训练/验证/测试划分 |
| docs/ | 13 份阶段实施报告 |
| 课程报告_大模型推理路径搜索.docx | 课程报告正文 |

## 运行

```bash
python -m pip install numpy pandas scikit-learn matplotlib pytest
python scripts/run_w1.py --skip-fetch      # 重建并校验（已有 data/processed 可跳过）
python experiments/run_all.py --split test # 主实验，输出九组配置对比
python demo.py                             # 交互式演示
```

## 说明

- 大模型相关实验需要 `DEEPSEEK_API_KEY`（写入 `.env.local`），未提供时其余部分全部可离线运行。
- 原始图谱 `data/raw/medical.json`（45 MB）未包含在本包中，可用 `python scripts/run_w1.py` 重新下载。
- 演示视频与汇报 PPT 单独作为作业附件提交。
"""

    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        z.writestr(f"{TOP}/提交说明.md", readme)
        for p in sorted(set(entries)):
            z.write(p, f"{TOP}/{p.relative_to(ROOT).as_posix()}")

    size_mb = OUT.stat().st_size / 1024 / 1024
    print(f"生成：{OUT}")
    print(f"体积：{size_mb:.2f} MB   文件数：{len(set(entries)) + 1}")
    print(f"是否超 5MB：{'是（需要精简）' if size_mb > 5 else '否'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
