# Length-Calibrated Dual-Frontier GRPO：正式运行清单

## 目标

- 从官方 ActiveVLN R2R SFT 权重重新训练 350 optimizer steps。
- 每 50 step 使用同一组 500 个 `val-unseen` episode，按官方 ActiveVLN sampling evaluator 评测。
- 最优顺序：SR 高者优先，SR 相同时 SPL 高者优先，再比较更低的终点距离。
- 训练期间只保留“当前可恢复 checkpoint + 历史最优 checkpoint”；step350 评测后只保留最优 checkpoint。

## 输入与输出

```text
SFT:
/userdata/chenkq/rae_vln/hf_cache/activevln/Qwen2.5-VL-3B_sft_r2r_envdrop_multiturn

train:
/userdata/chenkq/rae_vln/data/activevln_training/r2r_4000_train.parquet

raw GT length:
/userdata/chenkq/rae_vln/data/datasets/R2R_VLNCE_v1-3_preprocessed/train/train_gt.json.gz

scene metadata:
/userdata/chenkq/rae_vln/data/datasets/R2R_VLNCE_v1-3_preprocessed/train/train.json.gz

fixed official500:
/userdata/chenkq/rae_vln/data/activevln_training/r2r_val_unseen_seed2026_500.parquet

run:
/userdata/chenkq/rae_vln/logs/activevln_length_dual_frontier_grpo350/activevln_length_dual_frontier_sft_seed2026_step350_official500_20260728_length_dual_v1

evaluation:
/userdata/chenkq/rae_vln/eval_results/activevln_length_dual_frontier_sft_seed2026_step350_official500_20260728_length_dual_v1
```

所有写入、状态、日志、checkpoint 和临时目录均位于
`/userdata/chenkq`。物理 GPU 0、1 用于 Habitat，2、3 用于训练或评测
vLLM；不会访问 GPU 4–7 上的他人进程。

## 保持不变的官方训练项

```text
train batch groups = 8
rollout group size = 4
rollout temperature = 1.2
optimizer lr = 1e-6
PPO clip low/high = 0.20/0.28
entropy coefficient = 0
KL coefficient = 0
reward = ActiveVLN weighted success
success reward base = 15
nDTW reward base = 0
normal turn budget = 40
normal step budget = min(2 * parquet compressed GT length, 120)
initial + maximum two retry rounds
fallback/SFT/expert action loss = disabled
```

没有加入 STOP bonus、loop penalty、PCGrad、新 advantage、reward shaping、
temperature 修改或 optimizer 修改。

## 外层：Direction-Aware Length Frontier

分桶字段只使用：

```python
len(train_gt[episode_id]["actions"])  # 包含 STOP
```

固定五桶及启动校验：

| 桶 | raw GT 动作长度 | 4000 条中的数量 |
|---|---:|---:|
| B0 | `<= 42` | 813 |
| B1 | `43–51` | 822 |
| B2 | `52–60` | 799 |
| B3 | `61–73` | 809 |
| B4 | `>= 74` | 757 |

- step1–20：8 uniform。
- step21 后默认：2 frontier + 5 uniform + 1 exploration。
- 每 20 step 更新一次；Dirichlet 衰减为
  `alpha = 1 + 0.85 * (alpha - 1)`。
- 连续两个漂移窗口才把 frontier 增加一个，最大 5；连续两个健康窗口才减少一个，最小 2。
- 健康约束：`0.47 <= R <= 0.53` 且 `D <= 0.10`。
- 主目标：最大化 `B`；`B` 差小于 0.01 时优先更小的原始分布 KL，再用更高 `A` 打破近似平局。
- 每批同一长度桶最多 3 条、同一 scene 最多 2 条、episode ID 不放回。
- 只用 initial normal group 的 K 更新长度后验；retry 和 AMR 不更新。

## 内层：Adaptive Maturation State Frontier

- 候选只来自 initial `0/4` normal group。
- 每个 source group 最多保存一个已验证恢复点。
- fresh age 桶：2–3、4–5、6–8、9–12、13–20。
- recycled gap 桶：3–5、6–8、9–12。
- fresh 最大年龄 20，recycled 绝对 TTL 24，最小重试冷却 3。
- 每个 candidate 最多尝试两次，recycled 使用比例上限 25%。
- 全局每个 logical step 最多一个 AMR first-retry 替换；两个 rollout rank 交替拥有该槽位。
- AMR group 为同一历史恢复状态上的 4 条当前策略全新 suffix，不使用历史 anchor。
- AMR `K>0`：消费 candidate，当前 initial episode 不再 second retry。
- AMR `K=0`：第一次进入 recycled，第二次删除；对应当前 initial episode 回到起点做官方 second retry。
- 其他 initial `0/4` 保持官方 first/second retry。

Replay 从 episode 起点执行历史 action groups，并核对：

```text
物理 state signature
RGB/model observation hash
历史 assistant responses
完整 causal model token prefix
action/turn count
保存的官方总预算与剩余预算
```

任何核心 mismatch 直接终止，不静默丢弃。Replay prefix 的 actor mask 为 0；
当前 suffix 的 actor mask 为 1，并在 rollout 和 trainer 两处断言 prefix 不进入
policy loss。

## 断点状态

每个 `global_step_N` 同时包含：

```text
actor model
optimizer
FSDP extra state
Hugging Face export
data.pt
length_frontier.pt
method_state/amr_rank0.pt
method_state/amr_rank1.pt
```

AMR rank 状态使用临时文件、`fsync` 和原子 rename。分段恢复缺少任何一项或
step 不一致都会拒绝启动。

## 防止 step49/50 退出

- 训练、Habitat server、评测 vLLM 均由同一个 tmux controller 管理。
- 每个 50-step 阶段先验证完整 checkpoint，再停训练 server。
- 官方500评测最多重试 3 次；每个 episode 原子保存，重试跳过已完成项。
- 评测失败时保留 checkpoint，不执行 best 更新或删除。
- 只有评测和汇总均成功后才比较 best 并删除明确列出的非 best checkpoint。

## 启动与查看

正式启动脚本：

```bash
bash scripts/run_activevln_length_dual_frontier350_controller.sh
```

controller 将在 tmux 中由启动命令运行。常用查看方式：

```bash
tmux attach -t activevln_length_dual350
```

或者：

```bash
tail -f /userdata/chenkq/rae_vln/logs/activevln_length_dual_frontier_grpo350/activevln_length_dual_frontier_sft_seed2026_step350_official500_20260728_length_dual_v1/controller.log
```
