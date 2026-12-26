# D9–D10 实施报告：LLM 接入层（契约 / 缓存 / 校验 / 回退）

> 对应开发文档 §7（LLM 作为搜索辅助），W2 第 9–10 天。
> 本阶段只搭**接入层**：三角色契约、磁盘缓存、schema 校验、预算与回退。
> C6（把 LLM 分数接进 h、跑全量对比）留给下一阶段。

## 1. 交付物

| 文件 | 作用 |
|---|---|
| `src/llm/client.py` | OpenAI 兼容客户端（urllib 实现）+ 确定性 Mock + 坏 JSON 客户端 |
| `src/llm/cache.py` | 磁盘缓存，key = sha256(model + role + system + user) |
| `src/llm/schema.py` | 宽容提取 JSON + 严格校验（范围、类型） |
| `src/llm/prompts.py` | 三个角色的 prompt 构造，**接口层不接收 answers** |
| `src/llm/service.py` | 预算 → 缓存 → 调用 → 校验 → 回退 |
| `src/search/hybrid.py` | `σ = sigmoid(w·φ + λ(llm−0.5))`，留给 C6 |
| `scripts/llm_demo.py` | 三角色 + 缓存命中演示 |
| `tests/test_llm.py` | 31 项测试 |

## 2. 三个角色的契约

| 角色 | 输入 | 输出 schema | 回退值 |
|---|---|---|---|
| legality | 问句 + 已走路径 + 候选动作 (关系, 实体名) | `{"legal": 0\|1, "reason": str}` | `legal=1`（默认放行） |
| score | 问句 + 已走路径 + 剩余跳数 + 答案类型 | `{"score": 0~1, "reason": str}` | `0.5`（中性，不改变排序） |
| explain | 问句 + 路径 + 答案名 | `{"explanation": str}` | `""` |

`explain` 不参与搜索，只用于报告和可视化。

## 3. 三道闸门

```
调用请求
  ├─ 预算检查（每题 ≤ 40 次）──── 超了 → 回退值
  ├─ 缓存查询 ─────────────────── 命中 → 直接用（不消耗调用数）
  ├─ 真实调用（失败重试 1 次）
  ├─ schema 校验 ──────────────── 不合法 → 重试 1 次 → 仍失败则回退
  └─ 写缓存
```

设计理由：LLM 是不可靠外部依赖，**搜索不能因为模型抽风而崩**。
回退值的选择都偏向"不干预"：合法性默认放行、分数默认中性、解释默认空。

## 4. 防泄漏：从接口上堵死

`prompts.py` 的三个构造函数**不接受 answers 参数**。这不是靠 prompt 里写"不要输出答案"
来约束模型，而是让答案根本没有进入上下文的通道。

单元测试 `TestPromptLeakage` 用了一个名字很显眼的答案实体 `Drug:SECRET_NAME`，
断言三个角色的 system/user prompt 里都不出现它。

## 5. 实测（Mock 后端，离线）

```
python scripts/llm_demo.py --n 2

首轮: calls=6  cache_hits=2  fallbacks=0  hit_rate=0.25
二轮: calls=6  cache_hits=6  fallbacks=0  hit_rate=0.50
```

- 首轮的 2 次命中来自"同一路径连续打两次分"，说明缓存 key 设计有效；
- 二轮把相同题目重跑一遍，**新增调用 0 次**——重复实验的成本会被缓存摊平；
- 这两个数字是真实 API 跑批时的成本基线：缓存命中率越高，C6 的 token 账单越低。

Mock 的返回值是确定性的（按 prompt 哈希出分），所以整套单元测试可以在无网络、无 key 的环境下跑。

## 6. 真实 API 进度（D11 已补）

| 事项 | 状态 | 结果 |
|---|---|---|
| 真实 API 冒烟 | ✅ 完成 | 0.67s 返回，9 次调用 0 回退 |
| A2 问句敏感性 | ✅ 完成 | 平均 \|Δscore\| = 0.542（模型在看问句） |
| A4 误剪率 | ✅ 完成 | strict **35%** / loose **0%**，见 `docs/D911_LLM审计.md` |
| score 区分度 | ✅ 完成 | top-1 53.8%、MRR 0.695 |
| A1 答案屏蔽 | ⏸ 未跑 | 需要构造"删除 gold 实体"的屏蔽版图谱 |
| A5 位置偏差 | ⏸ 未跑 | 需要多候选排列组合 |
| C6 全量对比 | ⏸ 未跑 | 下一步，配置已定（score 必开、legality 关） |

**接通方式**（已内置，无需改代码）：

```bash
export DEEPSEEK_API_KEY=sk-xxxx          # 或 OPENAI_API_KEY
export LLM_BASE_URL=https://api.deepseek.com/v1
export LLM_MODEL=deepseek-chat
python scripts/llm_demo.py --live --n 3
```

## 7. 一个设计取舍要写进报告

`score` 角色和 `legality` 角色的调用粒度不同：

- `score` 按**状态**调用（每条路径前缀一次），路径重复率高 → 缓存命中率高；
- `legality` 按**动作**调用（每个候选边一次），组合爆炸风险大 → 必须靠预算压住。

因此 C6 里建议：`score` 必开（作为 h 的一项），`legality` 只在预算充裕时开，
且**默认只降分不剪枝**——这条与开发文档 §2.3 的决策一致，现在有了成本依据。

## 8. 下一步

1. 配置 key 后跑 A1–A5 审计，拿到误剪率（这是第 7 章结论的支撑数字）；
2. 把 `HybridHeuristic` 接进 `run_config`，产出 C6 配置；
3. C6 与 C4 对比，重点看：4 跳题是否受益、缓存命中率、每题平均调用数。
