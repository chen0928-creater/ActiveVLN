# Online RBS-GRPO 350-step 运行清单（2026-07-21）

这份文件记录的是 **2026-07-21 08:27:27 UTC 已经实际启动的正式进程**，不是计划配置。配置来源包括正在运行的 `main_ppo` 命令、启动时输出的 Hydra resolved config、当前运行日志和相关源文件哈希。

## 1. 先确认：这次到底在跑什么

当前实验是：

> **Qwen2.5-VL-3B SFT 权重 → 从 step 0 重新进行 350-step Online Recoverable Best-State Branch GRPO**

它满足以下定义：

- 从原始 SFT 权重重新开始，不从 39.6%、40.6% 或 43.2% 的 GRPO 权重续训。
- 不是“先跑普通 GRPO，再单独跑离线 RBS”的分阶段实验。
- 不读取以前离线挖出的几百条恢复状态。
- 可恢复状态由本次训练的当前策略 rollout 在线产生，并进入短期 replay buffer。
- Online RBS 只替换本来就要执行的 zero-success dynamic retry，不额外增加第三轮采样。
- replay prefix 恢复环境和模型上下文，但 prefix token 不参与策略 loss。
- 训练每 50 step 在固定的 500 条 R2R `val_unseen` 上验证。
- 只保留验证 SR 最优的 checkpoint；checkpoint 包括模型、优化器和继续训练所需状态。

当前实验 **不是** 同时运行一条新的 350-step normal-GRPO baseline。若要做严格的 350-step 因果对照，之后仍需用同一起点和同一配置运行 `baseline` 模式。已有的 100-step baseline 可以与本实验的 step 50/100 做同 step 比较，但不能直接充当 step 350 的同训练长度对照。

## 2. 实验身份与路径

| 项目 | 实际值 |
|---|---|
| 实验名 | `activevln_online_rbs_sft_seed2026_step350_unseen500_20260721_buffer_v1` |
| Git 分支 | `codex/rae-dual-a800` |
| Git HEAD | `bff35b8a8f42014976bd00fb139b94008c70eed6` |
| 工作树 | 有未提交改动，因此复现不能只依赖 Git HEAD；关键文件哈希见文末 |
| 随机种子 | `2026` |
| 训练开始时间 | `2026-07-21 08:27:27 UTC` |
| 训练 tmux | `activevln_online_rbs350_train` |
| Habitat tmux | `activevln_online_rbs350_server` |
| 正式训练日志 | `/userdata/chenkq/rae_vln/logs/activevln_online_rbs_grpo350/activevln_online_rbs_sft_seed2026_step350_unseen500_20260721_buffer_v1/train.log` |
| 队列/启动日志 | `/userdata/chenkq/rae_vln/logs/activevln_online_rbs_grpo350/queue_20260721_buffer_v1.log` |
| Habitat 日志 | `/userdata/chenkq/rae_vln/logs/activevln_online_rbs_grpo350/server_restart1_20260721_buffer_v1.log` |
| checkpoint 根目录 | `/userdata/chenkq/rae_vln/logs/activevln_online_rbs_grpo350/activevln_online_rbs_sft_seed2026_step350_unseen500_20260721_buffer_v1/checkpoints` |

实际外层启动命令：

```bash
cd /userdata/chenkq/rae_vln/code/VLN/ActiveVLN
CUDA_VISIBLE_DEVICES=2,3 \
TRAIN_STEPS=350 \
RUN_TAG=20260721_buffer_v1 \
LOG_ROOT=/userdata/chenkq/rae_vln/logs/activevln_online_rbs_grpo350 \
bash scripts/queue_activevln_online_rbs_pair.sh
```

队列先完成强制 Online RBS 的 1-step GPU 冒烟测试，所有断言通过后才启动正式 350-step。

## 3. 模型与数据

### 3.1 起始模型

```text
/userdata/chenkq/rae_vln/hf_cache/activevln/Qwen2.5-VL-3B_sft_r2r_envdrop_multiturn
```

- 模型：Qwen2.5-VL-3B 的 R2R EnvDrop multiturn SFT 权重。
- 两个权重分片大小分别为 `4,997,750,760` 和 `2,511,587,184` bytes。
- `model.safetensors.index.json` SHA256：`eafcf7eb80f0e63f73ef902b792726372d9a5ac90f7c724898006882705360da`
- `config.json` SHA256：`9e259a64de67f56b23a616e241b8cd130923d2a2759f294b6e1a2471465889f9`
- `resume_mode=disable`：本次明确从上述 SFT 权重重新初始化训练，不加载旧 GRPO optimizer。

### 3.2 训练数据

```text
/userdata/chenkq/rae_vln/data/activevln_training/r2r_4000_train.parquet
```

- 行数：4000。
- SHA256：`f83cd5f6210f1ecba84ddc9993de53662d0fbfc5feeba815363c40692868d94a`
- `shuffle=false`。
- 每 step 8 个 instruction/episode 起点，350 step 会消费前 `350 × 8 = 2800` 个起点；不会在本次 350 step 内遍历完全部 4000 行。
- 每个起点初采 4 条 rollout，因此最多产生 `2800 × 4 = 11200` 条初采轨迹；dynamic retry 轨迹另计。

### 3.3 固定验证数据

```text
/userdata/chenkq/rae_vln/data/activevln_training/r2r_val_unseen_seed2026_500.parquet
```

- 行数：固定 500 条 R2R `val_unseen`。
- SHA256：`08e2664ae0a7b96135f814d72eb717714876f0e5858a5ea0df66a209453efbb3`
- 验证 `n=1`、`do_sample=false`、`temperature=0.2`、`top_p=0.95`。
- 验证不是训练的 60-action 上限：验证使用 `max_step_budget=120`、`max_turn_budget=40`。

## 4. GPU、进程与环境布局

| 物理 GPU | 用途 | 配置 |
|---|---|---|
| 0, 1 | Habitat VLN-CE 服务 | 每卡 16 个 simulator，总计 32 |
| 2, 3 | FSDP2 actor + vLLM rollout | `CUDA_VISIBLE_DEVICES=2,3` |
| 4–7 | 本实验不使用 | 不启动任何本实验进程 |

Habitat 服务：

- 地址：`http://127.0.0.1:5001`
- R2R pool：32 个环境，GPU plan `[16,16]`
- RXR pool：0
- 启动前必须通过 coverage 检查以及 `active_envs=0 / free=32 / in_use=0` 容量门禁。
- 服务只绑定 `127.0.0.1`，不会暴露到外部网络。

运行环境：

| 部分 | Python | 主要版本 |
|---|---|---|
| 训练 | `/userdata/chenkq/rae_vln/envs/activevln_vllm/bin/python` | Python 3.10.20, torch 2.6.0+cu124, Ray 2.55.1, Transformers 4.51.3 |
| Habitat | `/userdata/chenkq/rae_vln/envs/activevln_server_017/bin/python` | Python 3.10.20 |

## 5. GRPO 与 rollout 有效配置

### 5.1 优化配置

| 参数 | 实际值 |
|---|---:|
| `adv_estimator` | `grpo` |
| train batch size | 8 个 GRPO group |
| rollout `n` | 4 条/组 |
| optimizer LR | `1e-6` |
| weight decay | `0.01` |
| LR warmup | 0，constant |
| PPO epochs | 1 |
| PPO mini batch | 8 |
| PPO micro batch/GPU | 1 |
| loss aggregation | `token-mean` |
| clip low/high | `0.20 / 0.28` |
| grad clip | `1.0` |
| entropy coefficient | `0.0` |
| KL loss | 关闭，系数 `0.0` |
| FSDP | 2-way FSDP2 |
| parameter offload | 开启 |
| optimizer offload | 开启 |
| gradient checkpointing | 开启 |
| attention | `sdpa` |

### 5.2 生成与导航配置

| 参数 | 实际值 |
|---|---:|
| rollout temperature | `1.2` |
| 单次模型响应 token 上限 | 512 |
| 每次响应最多动作 | 3 |
| prompt 格式 | `no_think_no_tag` |
| max prompt length | 1024 |
| max response length | 25480 |
| vLLM GPU memory utilization | `0.42` |
| 训练总 action budget | 60 |
| 训练总 turn budget | 20 |
| zero-success group retry | 恰好最多 1 次 |
| expert fallback | 关闭 |
| GT action unmask | 关闭 |
| SFT/state-action imitation loss | 关闭 |
| legacy recovery sampling | 关闭 |
| SGCA clause state | 关闭 |

训练中的 60 actions 是 **整条 episode 的总预算**。如果 RBS prefix 有 18 个动作，则分支剩余 action budget 是 `60 - 18 = 42`，不是 replay 完再免费获得 60 步。这一点保证 RBS 不因 prefix 获得更高的单轨迹动作上限。

### 5.3 Reward

```text
reward_type = weighted_success_ndtw
success_reward_base = 15
ndtw_reward_base = 0
```

实际终止奖励为：成功时 `15 × (1 - final_distance / 3)`（距离截断到 `[0,3]`），失败为 0；因为 `ndtw_reward_base=0`，没有额外 nDTW reward。

## 6. Online RBS 的准确算法

### 6.1 每个训练 step

1. 对 8 个普通 episode-start prompt 各生成 `n=4` 条当前策略 rollout，共 32 条初采。
2. 从初采中的失败轨迹在线挖 recoverable best state。
3. 每个源 GRPO group 最多保留 1 个候选，避免同源轨迹淹没 buffer。
4. 所有初采均失败的目标 group 才进入 dynamic retry；每组最多 retry 一次。
5. 若 buffer 有候选且本 step 有 RBS quota，则用候选替换一个普通 retry group；否则保持普通 episode-start retry。
6. 同一个候选状态生成 4 条分支，组成一个完整 GRPO group。这就是日志中同一 `candidate_id` 正常出现 4 次的原因，不是候选被重复消费 4 次。

候选可以来自“4 条中已有其他成功轨迹”的 mixed-success 源 group，只要候选本身是一条失败轨迹。这样能提高在线候选供给；但它只会被放入另一个本来需要 retry 的 zero-success 目标 group。

### 6.2 recoverable state 筛选

| 条件 | 正式值 |
|---|---:|
| 从起点到候选的进步 | `progress_gain ≥ 1.0 m` |
| 候选到原失败终点的退化 | `regression ≥ 0.5 m` |
| 候选距目标 | `3.0 m < distance ≤ 6.0 m` |
| 候选后原失败轨迹剩余动作 | `≥ 6` |
| replay prefix 动作数 | `1–30` |
| near-best tolerance | `0.5 m` |
| 来源 | 当前策略失败轨迹，不含专家轨迹 |

候选不是机械选择最后一个最小距离点。实现先求该轨迹最小距离，然后在 `minimum_distance + 0.5 m` 范围内选择 **最早到达的 near-best turn boundary**。这样牺牲最多 0.5 m 的接近程度，换取更短 prefix 和更多可学习后缀。

若同一个 source group 有多个候选，排序顺序是：

1. regression 越大越优先；
2. progress 越大越优先；
3. best distance 越小越优先；
4. prefix 越短越优先；
5. candidate ID 用于确定性 tie-break。

### 6.3 Online buffer

| 参数 | 正式值 |
|---|---:|
| 目标 RBS group 比例 | 25% |
| 每个训练 rank 容量 | 256 候选 |
| 两个 rank 理论总容量 | 512 候选（buffer 不跨 rank 共享） |
| TTL | 50 training steps |
| warmup | 0 step |
| 去重 | 基于 candidate ID |
| 重用 | single-use；消费、过期或淘汰后均不会再次加入该 worker |

本配置下每个 rank 的 local batch 是 4，因此目标是每 rank 每 step 调度 1 个 RBS group，即全局最多 2/8 groups = 25%。这是目标上限，不是强行配额：若本 step 没有 zero-success retry group，或 buffer 暂时没有合格状态，实际比例可以是 0%、12.5% 等，不会放宽筛选条件凑数。

## 7. replay 一致性是怎样保证的

每个候选 bundle 原子保存并恢复：

- 原 instruction 对应的 prompt tensors；
- prompt non-tensor metadata；
- vLLM input；
- multimodal input；
- `history_actions`；
- 每轮 action group；
- 每轮模型 response 文本；
- 从 episode start 到候选点的完整 replay trace。

因此不会出现“环境来自 episode A，但 instruction/prompt 来自 episode B”的交叉 group 错配。

Habitat replay 会逐轮验证：

- episode ID 和 split；
- position/rotation/path length/distance/nDTW 对应的 state signature；
- RGB hash；
- model observation hash；
- state key；
- replay 后模型可见的历史 response 与 action group。

任一 physical state 或 model context 不一致都会 fail closed，直接抛错，不会静默继续训练。严格 replay 不再错误依赖 expert trajectory 长度，因为 policy prefix 可以合法长于或不同于 expert path。

## 8. replay prefix 为什么不会参与策略 loss

replay prefix 只用于重建模型历史和物理状态：

1. prefix observation/response token 被加入 attention context；
2. 对应 `action_mask` 全部设为 0；
3. 单独生成 `replay_prefix_mask`；
4. rollout 输出前断言 `action_mask ∩ replay_prefix_mask = ∅`；
5. trainer 生成 GRPO `response_mask` 后再次断言 `response_mask ∩ replay_prefix_mask = ∅`。

因此模型可以看见 prefix，但梯度只来自本次重新采样的 suffix。

另外启用了对称的：

```text
rbs.mask_zero_success_groups = true
rbs.require_success_group = true
```

如果一次 retry 后整个 group 仍然 0 success，则该 group 的所有 policy action mask 置零。这个规则同时作用于普通 retry group 和 RBS retry group，避免只处罚 RBS 或让全失败 group 通过 token 数影响归一化。

## 9. 与 normal baseline 的计算预算关系

当前 launcher 的 `baseline` 和 `rbs` 模式共享：

- 同一 SFT 起点；
- batch 8；
- rollout `n=4`；
- 相同 seed；
- 相同 LR/PPO/FSDP；
- 相同 60-action/20-turn 训练上限；
- 相同 zero-success group 判断；
- 相同 `max_sample_attempts=1`；
- 相同 reward；
- 相同训练/验证数据和验证频率。

唯一方法差异应是：

- baseline：zero-success group 从普通 episode start 重试；
- Online RBS：在最多 25% 的 group 中，把这次普通 retry 替换为 buffer 中的 recoverable-state retry。

候选挖掘复用已产生的初采 trace，不调用专家、不额外生成一组 LLM rollout。RBS prefix 计入同一个 60-action 总预算。

需要准确表述“公平”：两者拥有相同的 **超参数和最大采样预算**，但由于策略成功率和轨迹长度不同，实际执行的 simulator actions、生成 token 数和 wall-clock 不可能逐项完全相等。因此日志额外记录：

- `compute/total_sampled_policy_tokens`
- `compute/discarded_simulator_actions`
- `recovery/extra_simulator_steps`
- `rbs/sample_rate`
- `rbs/policy_loss_tokens_mean`

正式汇报时应同时给这些实际计算量，而不只写“都是 350 step”。

## 10. 验证与 checkpoint 策略

| 参数 | 实际值 |
|---|---|
| 总训练步数 | 350 |
| 验证频率 | 每 50 step，加最后 step |
| 验证点 | 50, 100, 150, 200, 250, 300, 350 |
| 主指标 | `val/nav/sr`，越高越好 |
| tie-break | `val/nav/distance_to_goal/mean`，越低越好 |
| 保存策略 | 仅当当前验证优于历史 best 时保存 |
| 保留数量 | 只保留一个 best checkpoint 目录 |
| 保存内容 | `model`, `optimizer`, `extra`, `hf_model`, dataloader state |

step 50 是第一次验证，因此正常情况下会成为第一个 best 并保存。以后如果 SR 没提高且 distance tie-break 也没改善，则跳过保存；如果改善，保存新 checkpoint 后删除旧 best。

注意：在 step 50 的训练更新完成后，进度条要等 500 条验证结束才从 49 更新到 50。因此终端长时间显示 49 通常是在验证，不是退出。代码已增加：

```text
[Validation] starting after completed training step 50/350 ...
[Validation] finished for training step 50/350.
```

当前是 best-only checkpoint。若机器在两个验证点之间故障，只能从最近的 best checkpoint 恢复，无法从每个普通 step 恢复。当前 launcher 设置为 fresh run 的 `resume_mode=disable`；真正续训时必须显式指定 `resume_mode=resume_path` 和具体 `global_step_*`，不能直接重复当前启动命令覆盖目录。

## 11. 已修改的核心代码

| 文件 | 与本实验有关的改动 |
|---|---|
| `tools/rbs/common.py` | 在线候选提取、near-best 选择、group 内排序、TTL/容量/去重/single-use buffer |
| `verl/workers/agent/parallel_env_vlnce.py` | 在线挖掘、原子 prompt/state bundle、将 RBS 安装到 retry group、prefix mask、对称 zero-success mask、诊断指标 |
| `vlnce_server/replay.py` | replay model-context 与 trace 校验 |
| `vlnce_server/env.py` | 严格物理 replay、状态签名、避免错误的 expert-length 约束 |
| `vlnce_server/env_config.py` | RBS replay 所需环境字段 |
| `verl/workers/agent/rbs_mask.py` | prefix/loss mask fail-closed 断言 |
| `verl/trainer/ppo/ray_trainer.py` | 可变长度历史的稳定 object array、trainer 二次 prefix mask 断言、best-only checkpoint、验证阶段提示 |
| `verl/trainer/ppo/metric_utils.py` | RBS/计算预算/恢复效果诊断指标 |
| `tools/rbs/build_rbs_pair.py` | 修复同 episode 两行 metadata alias；当前 online run 不读取离线 pair 数据 |
| `examples/vlnce/train_vlnce_official_2gpu_h800.yaml` | 两卡 H800 的 official-style GRPO 主配置和 RBS 配置 schema |
| `scripts/run_activevln_online_rbs_grpo.sh` | 固定模型、数据、预算、GPU、验证与 best-only 参数；启动前容量/覆盖/属主检查 |
| `scripts/queue_activevln_online_rbs_pair.sh` | 强制 1-step Online RBS smoke，通过后才启动 350-step |
| `examples/vlnce/start_server_h800.sh` | 限定两张显式 GPU、用户环境、用户目录、32 simulator |
| `vlnce_server/server.py`, `service.py`, `client.py` | 服务容量检查和批量环境生命周期支持 |

仓库在本次修改前已有较多未提交文件。本次没有执行 `git reset/clean/restore`，没有丢弃那些已有改动。正式进程使用的是启动时工作树中的代码，而非纯 Git HEAD。

## 12. 启动前和正式运行证据

### 12.1 强制 replay smoke

冒烟测试临时放宽候选阈值，以保证单步一定覆盖 Online RBS 代码路径；正式 350-step 随后恢复第 6.2 节的严格阈值。

smoke 结果：

- 32 条最终 rollout 中有 8 条 RBS 分支，即 2 个 candidate × 每组 4 branches。
- exact replay 成功，未出现 physical/model-context mismatch。
- 完成真实 optimizer step：`actor/grad_norm=0.834`。
- 无 traceback、OOM 或 NCCL error。
- smoke 的 RBS 分支全部失败，所以按规则 `rbs/policy_loss_tokens_mean=0`；这验证了全失败组屏蔽路径。

### 12.2 正式严格配置已经实际触发 RBS

截至本清单生成时，正式 run 已完成 step 5：

- step 3：`rbs/sample_rate=0.250`，`rbs/group_accept_rate=1.000`，RBS 分支成功率 50%。
- step 4：`rbs/sample_rate=0.125`，该 RBS group 全失败，`rbs/policy_loss_tokens_mean=0`。
- step 5：`rbs/sample_rate=0.250`，`rbs/group_accept_rate=1.000`，RBS 分支成功率 50%。
- step 5 的 RBS prefix 平均 856 tokens，而策略 loss 平均只包含新采 suffix 的 88.625 tokens，说明 prefix 在上下文中但没有进入 policy loss。
- step 5 两个训练 rank 都成功挖出并调度候选，日志显示 `scheduled=1, shortage=0`。

因此当前运行不是“普通 GRPO 但 RBS 开关没有生效”。

## 13. 当前运行检查命令

查看完整实时日志：

```bash
tail -f /userdata/chenkq/rae_vln/logs/activevln_online_rbs_grpo350/activevln_online_rbs_sft_seed2026_step350_unseen500_20260721_buffer_v1/train.log
```

只看进度、RBS、验证和错误：

```bash
grep -aE 'training/global_step|\[Online RBS\]|\[Validation\]|Traceback|CUDA out|NCCL' \
  /userdata/chenkq/rae_vln/logs/activevln_online_rbs_grpo350/activevln_online_rbs_sft_seed2026_step350_unseen500_20260721_buffer_v1/train.log | tail -50
```

查看进程：

```bash
tmux attach -t activevln_online_rbs350_train
```

检查 Habitat 容量：

```bash
curl -s http://127.0.0.1:5001/capacity
```

## 14. 复现哈希

这些 SHA256 对应正式进程启动时使用、且本清单生成前未再改动的关键文件：

```text
07bc96344f770852670a7cb7d780a8e445313a543327600648bd241620f559e7  tools/rbs/common.py
2a1158ae38d4278ffb5a08404011599d12501dc2f05eaf445b7cdb1a4b313eb8  tools/rbs/build_rbs_pair.py
74a3ea3aa0cc0caa79be90f4ee5992fe91bc80065dd8201fc750f777db999e76  verl/workers/agent/parallel_env_vlnce.py
543ce446faa8723d10c3ae93e433cbb0a580a27a01f15c554dc26b44d1807ada  verl/workers/agent/rbs_mask.py
643d3dc86252ed9f8adafe6b667151c1d11e2ac245ce5129c0bd968e931d362e  verl/trainer/ppo/ray_trainer.py
086af79c2068c884337a2b47825712a44112f7a9690fff080fc4525a8fe0030b  verl/trainer/ppo/metric_utils.py
4a5bbb63621bc4f1b6dd7422df4d9a142a8c96911399a125d834666dee824899  verl/workers/actor/dp_actor.py
5450793b9b79cb9f20805effcfda58a06bd45ab7be0df602eaf5e2e1bf03d3aa  verl/workers/rollout/vllm_rollout/vllm_rollout_spmd.py
a88601ac9bbe86a21db9659afb01fb1a64e66d62093e8054d6b6e46d430aa030  vlnce_server/replay.py
5b02d0783944b63da4e78b295b7029debb84bd9043752130ae43f6026671916e  vlnce_server/env.py
a94d0bc484855c41986c41f7a7b6462b41ad2d376c63d128c359a8499ac515ba  vlnce_server/env_config.py
fcbef09c0b42aca4f7f1fe73b5aa82dc1393ec5da8c5fcf005f9a4a1bc8c61d0  vlnce_server/client.py
b0e60f516f32cf9427ea363cb6e7c3ca84c78f5f72a50733bd72542ade097774  vlnce_server/server.py
130728e057ed1dfc3a589f476169d0df7bfd7ac06e64406772d8ef1caaeb50c3  vlnce_server/service.py
a104edcace602a5653ae112309ec47fbb75ca432eb49111a2fe3982d45949e80  examples/vlnce/train_vlnce_official_2gpu_h800.yaml
7409181cf37fa451495b8e5266df501cdf6da314351835aaa41a128c673744e7  vlnce_server/config/server_h800.yaml
4d40ff61eb73ec25d2c94db811668d1c17fce559fad0f150b821fe571961ac26  examples/vlnce/start_server_h800.sh
546461a29d25ed3a4eec986f536590358ea28c11ca1fb387ec2a32aca7aca960  scripts/run_activevln_online_rbs_grpo.sh
28064a2e29c73014df8c0c9439a63705acefe4c1b3940791132db987fc10c4f3  scripts/queue_activevln_online_rbs_pair.sh
```

## 15. 最终人工核对清单

如果你的目标是“从 SFT 开始，普通 GRPO 与在线 recoverable-state retry 一起训练 350 step”，当前配置是匹配的。重点逐项确认：

- [x] 从 SFT 开始，而不是从 39.6/40.6/43.2 开始。
- [x] 总训练 350 step。
- [x] Online RBS，而不是离线固定几百个状态。
- [x] 目标 25%，供给不足时不伪造候选。
- [x] prefix 最多 30 actions，且计入总 60-action budget。
- [x] replay 后物理状态和模型历史均严格验证。
- [x] replay prefix 不进入策略 loss。
- [x] 无专家 fallback、无 GT unmask、无 SFT loss、无 SGCA 辅助项。
- [x] 固定 500 条 unseen，每 50 step 验证。
- [x] 只保留验证最优 checkpoint，并保存 optimizer 以便续训。
- [x] GPU 0–1 只跑 Habitat，GPU 2–3 只跑训练。
- [ ] 若论文需要“同为 350 step”的严格 paired baseline，之后仍需单独补跑 normal baseline 350。

