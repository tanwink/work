# 知识图谱多跳推理路径搜索（KGQA-Multihop）

《人工智能》期末课程论文与配套系统 / 代码。

**论文题目**：融合启发式路径搜索与特征校准的知识图谱多跳推理方法

核心思想：把多跳问答建模为知识图谱上的**状态空间搜索**，用 A*/MCTS + 遗传算法优化启发函数 + 大模型语义引导（只做评分与解释）+ 规则约束完成可溯源的路径推理。

## 目录

```
paper/            论文（docx + markdown）
webapp/           演示系统（后端 + 前端，零额外框架）
kgqa-multihop/    主实验代码（疾病诊断知识图谱，5,914 实体 / 27,821 三元组 / 450 题）
kqa_pro/          公开数据集 KQA Pro 复现代码与结果
docs/             复现核查说明、DEMO 录屏脚本
```

## 演示系统（离线运行，无需 API Key）

```bash
cd webapp
python app.py            # 打开 http://127.0.0.1:8020
```

输入问题（或点样例）后返回：
- 预测答案与金标答案、跳数、答案类型；
- 推理路径“实体 —关系→ 实体 → …”（可在图谱中逐步核对）；
- 同一题上 BFS / A*+手写 h / A*+GA / +ML 分类器 / +专家规则 / MCTS 六种配置的**命中、扩展节点数、生成节点数、耗时**对比。

依赖：`numpy`、`scikit-learn`、`joblib`（路径分类器用）；其余为标准库。

## 复现主实验（测试集 90 题）

```bash
cd kgqa-multihop
python experiments/run_all.py --split test          # C1–C8 → experiments/results/summary_test.md
python experiments/run_ga.py --gens 40 --pop 30 --seed 42   # GA 优化 h（约 35 秒）
python scripts/llm_audit.py --n 20                  # LLM 逐边审计（需 DEEPSEEK_API_KEY）
```

主要结果（测试集，Acc 均为 1.000 的配置）：

| 配置 | 平均扩展节点数 | 相对 BFS |
|---|---|---|
| C1 BFS | 88.9 | — |
| C3 A* + 手写 h | 24.48 | −72% |
| C4 A* + GA 优化 h | 14.73 | −83% |
| C5 A* + GA + ML 分类器 | 14.79 | −83% |
| C7′ A* + GA + 专家规则 | **12.34** | **−86%** |
| C8 MCTS（2,000 次模拟） | 246.9 | +178% |

LLM 审计（20 题、40 条候选边）：严格校验误剪率 35%（本地重跑 37.5%），根节点打分 top-1 命中 53.85%。

## 公开集复现（KQA Pro，跨语言）

`kqa_pro/` 提供在 KQA Pro（16,960 实体 / 415,334 三元组）上的 A* 路径搜索与四条基线（LLM-only / CoT / RAG / 本文）。数据未随仓库分发，请从 [drt/kqa_pro](https://huggingface.co/datasets/drt/kqa_pro) 下载 `kb.json`、`val.json`、`train.json`、`test.json` 放到 `kqa_pro/data/kqa_pro/`，在 `kqa_pro/.env` 写入 `LLM_API_KEY` 后运行：

```bash
cd kqa_pro
python scripts/eval_chain.py --n1 70 --n2 30 --method astar --tag repro
python scripts/eval_all.py --workers 8 --tag tibetan
```

已跑结果（100 题）：英文题 A* 67%（1 跳 87.1% / 2 跳 20%），RAG 67%；藏语题 LLM-only 24% / CoT 27% / RAG 53% / 本文 25%。

## 复现核查

本仓库的主实验结果已按 `kgqa-multihop` 原始配置在本机重跑复核（C1–C5、C8 逐题一致，C7 含 LLM 分支差异 16.24 vs 15.82），详见 `docs/复现核查.md`。

## 学术声明

- 疾病诊断知识图谱的问题集为模板化合成数据（来自 `kgqa-multihop` 实验设置）；
- KQA Pro 的藏语问题由大模型翻译生成，专有名词保留英文，未做母语者全量校验；
- 小样本特征校准与对比式检索子实验的原始数字来自课程小组报告，本文已标注口径说明（仿真/小规模）。
