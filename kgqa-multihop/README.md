# KGQA-Search：基于状态空间搜索的多跳知识图谱问答

把多跳问答建模为**知识图谱上的状态空间搜索**，实现 BFS / A\* / MCTS 三套内核，并用
GA 优化启发函数、LLM 与学习评估器引导搜索、专家规则约束高风险分支。

- 领域：疾病诊断小图谱（实体 5 类 / 关系 9 种）
- 规模：5,914 实体 / 27,821 三元组（真实 23,038 + 合成 4,783）/ 450 道 2~4 跳问题
- 文档：[开发文档.md](开发文档.md) | [数据统计表](data/processed/stats.md) | [数据质量说明](docs/data_quality.md)

## 当前进度

| 阶段 | 状态 | 产物 |
|---|---|---|
| W1-D1/2 schema、子图、问答集 | ✅ 完成 | `data/processed/*.jsonl`、`data/splits/*`、`stats.md` |
| W1-D3/4 形式化、problem.py、指标 | ✅ 完成 | `src/search/problem.py`、`src/eval/metrics.py`、104 项测试 |
| W1-D5/7 BFS + A\* + 手工 h（C1/C3 基线） | ✅ 完成 | `src/search/kernels/*`、`experiments/results/*`、预算敏感度曲线 |
| W2-D8/9 GA 优化 h(n)（C4） | ✅ 完成 | `src/ga/*`、`experiments/results/ga_*`、GA 曲线 |
| W2-D9/10 LLM 接入层（契约/缓存/回退） | ✅ 完成 | `src/llm/*`、`src/search/hybrid.py`、`scripts/llm_demo.py` |
| W2-D11 LLM 真实审计（误剪率/区分度） | ✅ 完成 | `scripts/llm_audit.py`、`experiments/results/llm_audit_test.json` |
| W2-D12 ML 路径分类器（C5） | ✅ 完成（负结果） | `src/ml/*`、`models/path_value.joblib`、`docs/D12_ML路径分类器.md` |
| W2-D13 LLM 引导搜索（C6） | ✅ 完成（负结果） | `experiments/run_c6.py`、`docs/D13_LLM引导搜索.md` |
| W2-D14 专家规则 + C7 | ✅ 完成 | `src/rules/*`、`experiments/configs/c7_rules_hard.json`、`docs/D14_专家规则与C7.md` |
| W2-D15 MCTS（C8） | ✅ 完成 | `src/search/kernels/mcts.py`、`experiments/sweep_mcts.py`、`docs/D15_MCTS.md` |
| W3-D16 搜索树可视化 + 失败案例 | ✅ 完成 | `src/viz/*`、`experiments/results/viz/*`、`docs/D16_可视化与失败案例.md` |
| W3-D17 推理智能体层 | ✅ 完成 | `src/agent/*`、`experiments/run_agent.py`、`docs/D17_智能体层.md` |

## 实验结果速览（全量 test 90 题）

| 配置 | Acc | 扩展数 | b\* | 相对 BFS |
|---|---|---|---|---|
| C1 BFS | 1.000 | 88.9 | 3.83 | — |
| C3 A\*-手工 h | 1.000 | 24.48 | 2.30 | −72% |
| C4 A\*-GA | 1.000 | 14.73 | 2.11 | −83% |
| C5 A\*-GA+ML | 1.000 | 14.79 | 2.11 | −83% |
| C6 A\*-GA+LLM | 1.000 | 15.00 | 2.00 | −83% |
| C7 全混合（规则+ML+LLM） | 1.000 | 16.24 | 2.10 | −82% |
| **C7 A\*-GA+规则** | 1.000 | **12.34** | **2.08** | **−86%** |
| C8 MCTS（2000 模拟才追平） | 1.000 | 246.9 | 6.72 | +178% |

## 快速开始

**只想看效果？双击 `运行DEMO.bat`**（或 `python demo.py`），四个演示：
症状检索 → 智能体试错 → BFS vs A\* 对比 → 生成搜索树图。

完整流程：

```bash
# 全流程（下载 → 建图 → 生成问答 → 校验 → 单测），首次约 2 分钟
python scripts/run_w1.py

# 已有 data/raw/medical.json 时跳过下载
python scripts/run_w1.py --skip-fetch

# 小规模快速验证
python scripts/run_w1.py --skip-fetch --anchors 300 --total 200
```

单步执行：

```bash
python scripts/fetch_raw.py          # 下载原始图谱（断点续传）
python -m src.kg.build_graph         # 建子图 + 统计
python -m src.data.build_questions   # 生成问答集 + 划分 + 统计表
python scripts/verify_data.py        # 端到端校验（22 项）
python -m pytest tests -q            # 单元测试（164 项）

# 跑实验
python experiments/run_all.py --split test           # C1/C2/C3/C4 → results/summary_test.md
python experiments/budget_sweep.py --split test      # 预算敏感度 → results/budget_sweep_test.md
python experiments/run_ga.py --gens 40 --pop 30      # GA 进化 → results/ga_report.md（约 55 秒）
python scripts/llm_demo.py --n 3                     # LLM 三角色（Mock，离线）
python scripts/llm_demo.py --live --n 3              # 真实 API（需 DEEPSEEK_API_KEY）
python experiments/make_viz.py                       # 搜索树可视化 → results/viz/*.png

# 演示层（非实验内容）：输入症状 → 候选疾病，纯 1 跳检索
python scripts/diagnose_demo.py --symptoms 咳嗽,乏力,恶心

# 智能体：不给跳数，自己推断 + 重试 + 解释
python scripts/agent_demo.py --n 3
python experiments/run_agent.py          # 90 题评测 → results/agent_eval.json
```

## 数据产物

| 文件 | 内容 |
|---|---|
| `data/raw/medical.json` | 原始公开医疗图谱（8,808 疾病记录，45 MB） |
| `data/processed/schema.json` | schema v1.1：5 类实体、9 种关系（含 2 条合成）、类型约束、清洗规则 |
| `data/processed/kg.jsonl` | 三元组 `{"head","relation","tail"}`，27,821 条 |
| `data/processed/synthetic_edges.json` | 合成边登记（副作用 3,208 + 禁忌 1,575）与生成规则 |
| `data/processed/entities.jsonl` | 实体 `{"id","name","type","out_degree","in_degree"}`，5,914 个 |
| `data/processed/questions.jsonl` | 450 道题，含 gold 路径、答案、干扰项、split |
| `data/processed/stats.json` | 全量统计（机器可读） |
| `data/processed/stats.md` | 统计表（报告可直接引用） |
| `data/splits/{train,val,test}.jsonl` | 270 / 90 / 90，按主题实体分层，零泄漏 |

### 题目格式

```json
{
  "qid": "4hop_4C_0432",
  "question": "有夜盲表现的人可能患什么病？该病并发症还会并发什么？这些病常用什么药？",
  "hop": 4,
  "shape_id": "4C",
  "shape": ["symptom_of", "has_complication", "has_complication", "treated_by"],
  "topic_entity": "Symptom:夜盲",
  "topic_name": "夜盲",
  "topic_type": "Symptom",
  "answer_type": "Drug",
  "answers": ["Drug:...", "..."],
  "answer_names": ["..."],
  "gold_paths": [[["Symptom:夜盲", "symptom_of", "Disease:..."], "..."]],
  "distractors": ["Drug:..."],
  "split": "test"
}
```

跳数 = 边数。`gold_paths` 保证完整落在 `kg.jsonl` 内，`verify_data.py` 会逐条校验。

## 目录结构

```
src/
  kg/      schema.py（schema 定义与清洗） loader.py（原始数据读取） build_graph.py（子图抽取）
  data/    build_questions.py（多跳问题生成、划分、统计表）
scripts/   fetch_raw.py  run_w1.py  verify_data.py
tests/     test_schema.py  test_build_graph.py  test_questions.py
data/      raw/  processed/  splits/
docs/      data_quality.md
```

## 环境

- Python 3.14（仅用标准库 + pytest；建图与生成无第三方依赖）
- 网络：需能访问 GitHub 镜像（`scripts/fetch_raw.py` 内置多镜像与断点续传）

## 关键设计决策

1. **实体 id = `类型:名称`**，同名不同型互不覆盖 —— 强制二选一会丢 1.1 万条边；
2. **逆关系 `symptom_of` / `drug_for`** 由正向边派生 —— 否则以症状/药物为主题的问题没有出边；
3. **子图用「锚点 + 配额」而非「闭包 + 预算」** —— 超级节点会把预算全耗在疾病上；
4. **划分按主题实体分组** —— 防止同一疾病同时出现在 train/test 掩盖过拟合；
5. **关键功能缺数据就按规则合成** —— 副作用 / 禁忌症是合成边（单独登记）；BodyPart / Population 属于附加功能，不做。
