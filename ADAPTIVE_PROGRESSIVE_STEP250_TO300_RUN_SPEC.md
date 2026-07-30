# Step250→300 Adaptive Progressive Frontier 实验说明

## 目标与起点

- 从已归档且受保护的 `global_step_250_fork` 原样恢复：
  - 模型、optimizer、scheduler/extra state、global step；
  - dataloader、episode 队列及 RNG；
  - navigation AMR buffer 与 RNG。
- step250 固定官方 500 unseen 基线：
  - SR 50.2%
  - SPL 41.622%
  - OSR 61.8%
- 本分支只训练 step251–300。优化器总 horizon 仍为 350，不在 step250
  重新初始化，也不把 50-step 分支错误地当成新的 50-step 学习率计划。

## 保持不变的训练合同

- seed：2026
- train：R2R 固定 4000 条 parquet
- batch：每个 optimizer step 8 个 initial group，每组 4 条 rollout
- reward：`weighted_success_ndtw`，success reward 15，nDTW reward 0
- normal budget：`min(2 * GT length, 120)`，最多 40 turns
- official dynamic sampling：最多 2 轮 retry
- PPO/GRPO、temperature、模型、学习率和其他原训练超参数均不改
- replay 后物理状态与模型历史上下文执行严格一致性检查
- replay prefix actor mask 为 0，不参与策略 loss
- AMR 每 step 最多替换一个 first-retry group；仍为 4 条当前策略新 suffix
- completion AMR 从 step250 空池开始，navigation AMR 恢复原状态

## Progressive Frontier

长度桶继续使用已冻结的 raw GT action 长度：

| 桶 | raw GT actions |
|---|---:|
| B0 | ≤ 42 |
| B1 | 43–51 |
| B2 | 52–60 |
| B3 | 61–73 |
| B4 | ≥ 74 |

控制器只观察 normal initial group，retry 和 AMR 不更新 episode
难度统计。每组方向性进展分数为：

| K（4 条中成功数） | 0 | 1 | 2 | 3 | 4 |
|---|---:|---:|---:|---:|---:|
| progress score | 0 | 1 | 1 | 0.5 | 0 |

这保留了 1/4 与 3/4 的方向差异。真实 actor advantage、reward std、
actor tokens、生成 tokens 和 simulator actions 仍逐组记录为诊断量，但
不直接控制采样；当前 GRPO 的归一化 advantage 平方量在 mixed group
之间接近定值，直接用它选桶容易把 3/4 当成比 1/4 更强的获取信号。

控制参数：

- 历史窗口：最近 50 optimizer steps；
- 控制更新：每累计 20 个新 optimizer steps；
- 每桶至少 20 个 group、至少 5 个 mixed group 才可判定；
- 每桶做 1000 次 group-level bootstrap；
- 80% 区间使用 10%/90% 分位数；
- 最难、但区间仍与最佳桶重叠的桶作为当前 Frontier；
- 晋升需连续 2 个窗口，回退需连续 3 个窗口；
- 每次最多移动一个相邻桶，移动后 cooldown 20 steps。

## 自适应难度槽

默认布局：

```text
5 uniform + 1 main frontier + 1 adjacent probe + 1 coverage
```

当连续两个完整 20-step 窗口同时满足：

```text
frontier >= B3
branch R >= 0.50
q3 + q4 >= q0 + q1 + 0.03
```

说明当前训练组整体偏易，增加一个 hard frontier 槽：

```text
4 uniform + 1 main frontier + 1 adjacent probe
+ 1 hard-extra frontier + 1 coverage
```

hard-extra 选择 main/probe 中更难的桶。最多 3 个 Frontier 槽，始终
保留一半 batch 的 uniform 采样和一个 coverage 槽。

若连续两个窗口出现任一条件：

```text
branch R <= 0.45
q0 >= q4 + 0.03
```

则从 3 槽退回 2 槽。槽位变化只使用训练 initial group，不读取
500 unseen 评测结果。

## Step250 历史恢复审计

从 step201–250 的真实 initial group 重建了 400 个 group：

| 桶 | group 数 | K=0/1/2/3/4 |
|---|---:|---|
| B0 | 130 | 16 / 22 / 23 / 34 / 35 |
| B1 | 90 | 10 / 17 / 26 / 22 / 15 |
| B2 | 70 | 17 / 13 / 17 / 12 / 11 |
| B3 | 65 | 13 / 17 / 19 / 7 / 9 |
| B4 | 45 | 16 / 15 / 8 / 3 / 3 |

真实 bootstrap 初始化结果为：

- 初始 main Frontier：B4；
- 相邻巩固/probe：B3；
- 初始仍为 2 个 Frontier 槽；
- step231–250 已满足一次偏易条件；
- 只有 step251–270 的新完整窗口再次满足条件，第三个难度槽才从
  step271 开始生效。

该初始化由历史数据和置信区间计算得到，不手工写死 B4。

## 评测、保存与故障防护

- step300 使用 ActiveVLN 官方 `eval_vlnce.py`；
- 固定同一 seed2026 的 500 个 val-unseen episode IDs；
- official eval：temperature 0.2、top-p 0.8、max turns 120；
- 每个 episode 原子落盘，评测失败最多重试 3 次，已完成 episode 可续跑；
- step250 与 step300 比较顺序：SR、SPL、最终距离；
- 评测完成后只保留二者中最优 checkpoint；
- 若评测失败，不执行 best 更新或 checkpoint 删除；
- 所有训练、评测只使用 GPU 0–3：
  - Habitat：0,1
  - trainer 或 eval vLLM：2,3
- GPU 4–7 不读取、不停止、不占用。

## 路径与启动

- 训练目录：
  `/userdata/chenkq/rae_vln/logs/activevln_progressive_completion/activevln_progressive_completion_step250_to300_seed2026_20260730_progressive_frontier_v3_completion_v1`
- 评测目录：
  `/userdata/chenkq/rae_vln/eval_results/activevln_progressive_completion_step250_to300_seed2026_20260730_progressive_frontier_v3_completion_v1`
- 启动脚本：
  `scripts/run_activevln_progressive_completion_step250_to300.sh`

该控制器提高的是后期有效难例和方向性对比信号密度，不能数学保证
官方 500 SR 单调上升；因此保留 step250 并只留官方评测最优权重。
