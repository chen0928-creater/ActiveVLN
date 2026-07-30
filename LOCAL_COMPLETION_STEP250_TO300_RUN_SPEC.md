# Local Frontier v2 + Goal Completion：step250 → step300

## 起点与对照

- 起点：受保护的 `global_step_250_fork`，包含模型、optimizer、LR
  scheduler、rank-local RNG、dataloader、Length Frontier 和 Navigation AMR。
- 起点官方固定 500 unseen：SR 50.2%，SPL 41.622%，OSR 61.8%。
- optimizer 的完整 schedule 仍固定为 350 step；本次只运行到 step300，
  因此不会把 250→300 错当成一个重新开始的 50-step schedule。
- 原 step250 fork 不修改；新分支用 hard link 复用只读大文件。

## 改动一：Local Length Frontier v2

每个 optimizer step 固定：

```text
5 uniform + 2 local-frontier + 1 coverage-exploration
```

- slot1 只在 B1/B2 选；二者都不可用且 `R_B0 <= 0.55` 时才允许 B0。
- slot2 只在 B2/B3 选。
- 两个 local slot 在约束允许时必须来自不同桶。
- B4 只从 uniform 或 coverage 进入。
- coverage 按归一化欠访问量选择，不再先按 sampled-B 选择。
- 每桶最多 3 个 group、同 scene 最多 2 个 group，保持不变。
- `R/D/A` 只记录，不控制 slot 数量，不改 loss。

step250 状态迁移：

- 保留原 episode 队列、桶游标/周期、scene 约束、累计访问量和 sampler RNG。
- 用 201–250 的 400 个真实 normal-initial group 重建
  `alpha[b][K] = 1 + N[b][K]`。
- rolling window 重建为 231–250。
- 旧 100 个 Frontier 槽的桶分布为 `[71, 22, 5, 2, 0]`。

## 改动二：Dual-State Maturation

两个独立缓冲：

1. Navigation：保留 step250 原 AMR 状态和原配置。
2. Completion：从空缓冲开始，只收集 normal initial 的失败分支。

Completion 候选硬条件：

- 当前分支最终 `task_success=false`；
- 来源不是 replay/retry/AMR；
- 使用首次真实进入 `distance_to_goal <= 3m` 后的非 terminal 决策状态；
- remaining actions ≥ 4、remaining turns ≥ 2；
- 每个 source initial group 最多 1 个候选；
- 必须具备完整 physical signature、图像 hash、response/action history。

恢复时：

- 严格 replay 物理状态和完整模型因果上下文；
- replay prefix 的 actor mask 为 0，只有新 suffix 的 mask 为 1；
- 生成 4 条当前策略 suffix，不保留历史 anchor；
- 原 reward、GRPO、PPO、temperature 和预算均不修改。

调度：

```text
completion, completion, navigation
```

- 首选队列为空时回退到另一个队列；
- 每 step 全局最多 1 个 maturation group；
- 只替换一个原本就存在的 official first-retry 槽；
- 不增加 initial group、retry round 或环境预算；
- K=0 冷却后最多回收一次，其他 K 直接消费。

## 训练与评测

- Habitat：物理 GPU 0,1。
- trainer / eval vLLM：物理 GPU 2,3。
- train：R2R 4000，batch=8 groups，rollout.n=4。
- 正常预算：`min(2 * compressed_GT, 120)`，turns=40，retries=2。
- actor LR：`1e-6`，从 step250 optimizer 状态继续。
- step300：使用 ActiveVLN 官方 `eval_vlnce.py`，固定 seed2026 的同一
  500 unseen，max turns=120。
- 评测完成后只保留官方500排序最优的 checkpoint；外部受保护 step250
  fork 永久不受影响。

## 已完成的启动前检查

- Python 编译与 Bash 语法通过。
- Local Frontier、Completion candidate、双次成熟回收直接测试通过。
- 真实 step250 迁移得到 400 个 initial groups、20-step 窗口、100 个旧
  Frontier 访问，原状态文件 SHA256 未改变。
- 新分支完整 checkpoint、optimizer、AMR、官方500基线均通过审计。
