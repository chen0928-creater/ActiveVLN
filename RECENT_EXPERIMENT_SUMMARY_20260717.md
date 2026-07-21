# ActiveVLN 近期实验总结（截至 2026-07-17）

## 1. 结论摘要

近期实验形成了两层结论：

1. 将论文式 GRPO 的可变长训练 rollout 改为固定 `60 actions / 20 turns`，并将零成功组的动态重采限制为一次后，100-step 的 R2R `val_unseen` 500 条评测从 `33.6%` 提升到 `39.6%`。
2. 从同一个 `39.6%` 权重出发，再进行完全匹配的 50-step 对照，普通 GRPO 达到 `40.6%`，RBS25 达到 `43.2%`。因此，在当前匹配实验中可归因于 RBS25 的净 SR 增益为 `+2.6` 个百分点。

核心结果如下：

| 实验 | 起始权重 | 后续训练 | SR | OSR | SR-OSR 差距 | 平均终点距离 ↓ | 平均轨迹长度 |
|---|---|---:|---:|---:|---:|---:|---:|
| 论文式配置，本地复现 Step 50 | ActiveVLN SFT | 普通 GRPO 50 step | 37.0% | 39.4% | 2.4 pp | 6.714 m | 68.826 |
| 论文式配置，本地复现 Step 100 | ActiveVLN SFT | 普通 GRPO 100 step | 33.6% | 37.0% | 3.4 pp | 6.751 m | 73.674 |
| 固定预算普通 GRPO Step 50 | ActiveVLN SFT | 普通 GRPO 50 step | 37.0% | 39.0% | 2.0 pp | 6.729 m | 62.146 |
| 固定预算普通 GRPO Step 100 | ActiveVLN SFT | 普通 GRPO 100 step | **39.6%** | **40.8%** | **1.2 pp** | **6.321 m** | **59.604** |
| 匹配普通 GRPO +50 | 39.6% 权重 | 普通 GRPO 50 step | **40.6%** | 41.6% | 1.0 pp | 6.554 m | 58.876 |
| 匹配 RBS25 +50 | 39.6% 权重 | RBS25 GRPO 50 step | **43.2%** | **44.0%** | **0.8 pp** | **6.194 m** | 60.328 |

> 注意：`39.6 - 33.6 = 6.0 pp` 是训练预算与动态重采协议改变后的 100-step 终点差异，不是 RBS 的收益。当前严格匹配的 RBS 收益是 `43.2 - 40.6 = 2.6 pp`。

## 2. 固定实验环境

### 2.1 模型与数据

- 基础 SFT 模型：
  `/userdata/chenkq/rae_vln/hf_cache/activevln/Qwen2.5-VL-3B_sft_r2r_envdrop_multiturn`
- 训练数据：
  `/userdata/chenkq/rae_vln/data/activevln_training/r2r_4000_train.parquet`
- 固定验证集：
  `/userdata/chenkq/rae_vln/data/activevln_training/r2r_val_unseen_seed2026_500.parquet`
- 验证集规模：R2R `val_unseen` 固定抽样 500 条。
- 随机种子：`2026`。
- 动作空间：R2R；模型每个 turn 最多生成 3 个高层动作。

这里的 `step_budget` 统计模型解析后的高层动作数，不完全等于 Habitat 的 25 cm/15° 原子动作次数。例如 `move forward 75cm` 在策略层只计 1 个动作，但模拟器内部会执行 3 次 25 cm 前进。

### 2.2 训练资源

- Habitat / VLN-CE 服务：物理 GPU `0,1`，`SERVER_GPU_PLAN=16,16`，端口 `5001`。
- GRPO 训练：物理 GPU `2,3`，`CUDA_VISIBLE_DEVICES=2,3`，2 个训练进程。
- Python：
  `/userdata/chenkq/rae_vln/envs/activevln_vllm/bin/python`
- 长任务均在 `tmux` 中运行。
- 训练结束后 GPU `0,1,2,3` 已全部释放。

## 3. 实验一：论文式 ActiveVLN GRPO 本地复现

### 3.1 目的

在相同本地环境和固定 unseen500 验证集上，复现论文式 ActiveVLN GRPO 训练行为，作为后续修改的参照。

### 3.2 配置

| 配置项 | 数值 |
|---|---:|
| 起始模型 | ActiveVLN SFT |
| train batch size | 8 |
| rollout `n` | 4 |
| total training steps | 100 |
| 动态重采 | 开启 |
| `max_sample_attempts` | 2，即初采后最多再重采两轮 |
| 训练 step budget | `min(2 × GT动作数, 120)` |
| 最大 turn budget | 40 |
| expert/GT action prefix | 关闭；从 episode 起点采样 |
| expert fallback | 关闭 |
| reward | `weighted_success_ndtw` |
| success reward base | 15 |
| nDTW reward base | 0 |
| validation | Step 50、Step 100，各评测同一 unseen500 |

入口脚本：`scripts/run_activevln_official_grpo.sh`。

### 3.3 结果与现象

- Step 50：SR `37.0%`，OSR `39.4%`。
- Step 100：SR 降至 `33.6%`，OSR 降至 `37.0%`。
- 验证平均轨迹长度从 `68.826` 增加到 `73.674`。

该实验的主要现象不是一开始性能低，而是 Step 50 到 Step 100 发生明显退化：轨迹变长，但 SR 和 OSR 同时下降。它支持“后半程出现更多无效游走与停止退化”的解释。

如果固定比较 Step 100，后续固定预算版本相对它提高 6.0 pp；如果双方都取前 100 step 中的最好结果，则参照值应是本实验 Step 50 的 `37.0%`，相对提升为 2.6 pp。

日志：

`/userdata/chenkq/rae_vln/logs/activevln_official_grpo100/activevln_official_r2r_seed2026_step100_unseen500_20260715/train.log`

Checkpoint：

- Step 50：
  `/userdata/chenkq/rae_vln/logs/activevln_official_grpo100/activevln_official_r2r_seed2026_step100_unseen500_20260715/checkpoints/global_step_50`
- Step 100：
  `/userdata/chenkq/rae_vln/logs/activevln_official_grpo100/activevln_official_r2r_seed2026_step100_unseen500_20260715/checkpoints/global_step_100`

## 4. 实验二：固定预算普通 GRPO，得到 39.6% 权重

### 4.1 这次训练实际是什么

该运行目录名称中含 `rbs_candidate_mining`，因为同时记录了后续挖掘 RBS state 所需的轨迹信息；但这 100 step 的训练样本全部从普通 episode 起点开始：

- 没有 RBS replay 起点；
- 没有 recovery branch；
- 没有 SFT loss；
- 没有专家 fallback；
- 没有将 GT action 放入 policy loss。

因此，`39.6%` 应被定义为“固定预算、一次动态重采的普通 GRPO 强 baseline”，而不是 RBS 结果。

### 4.2 为什么改成固定 60/20 和一次重采

修改首先是为了后续 baseline/RBS 公平比较：

1. 去掉根据 GT 路径长度分配训练预算的依赖，避免将专家路径长度作为隐含特权信息。
2. 让普通 episode 起点和 recoverable-best 起点都拥有相同的可学习 suffix 预算。
3. 将每组最大采样上限固定为 `初采 n=4 + 最多重采 n=4`，防止 RBS 与 baseline 出现不同的最大采样轮数。
4. 缩短稀疏终端奖励下的信用分配链条，减少到达目标附近后继续游走的长尾动作。

### 4.3 配置

| 配置项 | 数值 |
|---|---:|
| 起始模型 | ActiveVLN SFT |
| train batch size | 8 |
| rollout `n` | 4 |
| total training steps | 100 |
| 每条训练 suffix step budget | 固定 60 |
| 每条训练 suffix turn budget | 固定 20 |
| 动态重采 | 开启，仅零成功 group 触发 |
| `max_sample_attempts` | 1，即初采后最多再重采一轮 |
| reward | `weighted_success_ndtw` |
| success reward base | 15 |
| nDTW reward base | 0 |
| expert fallback | 关闭 |
| validation 上限 | 最高 120 actions / 40 turns |

`max_sample_attempts=1` 的准确语义是：每个 prompt 先采 4 条；如果 4 条全部失败，再完整采 4 条；不会进行第二轮 retry。

### 4.4 结果

- Step 50：SR `37.0%`，OSR `39.0%`，平均轨迹长度 `62.146`。
- Step 100：SR `39.6%`，OSR `40.8%`，平均轨迹长度 `59.604`。
- SR 与 OSR 仅差 `1.2 pp`。在 500 条中，相当于约 204 条曾进入成功半径，其中 198 条正确 STOP，只有约 6 条“到过但没有成功结束”。

与论文式配置相比，两者 Step 50 都是 `37.0%`，差距主要发生在 Step 50 到 Step 100：论文式配置退化至 `33.6%`，固定预算配置继续上升至 `39.6%`。这支持固定预算对训练稳定性和停止行为有正面作用。

源 checkpoint：

`/userdata/chenkq/rae_vln/logs/rbs_grpo_100_unseen500/rbs_candidate_mining_seed2026_step100_unseen500_g23_samplingfix_20260715/checkpoints/global_step_100`

合并后的 Hugging Face 权重，也是后续匹配实验的共同起点：

`/userdata/chenkq/rae_vln/models/activevln_rbs/rbs_grpo_step100_sr39p6_merged_20260716`

日志：

`/userdata/chenkq/rae_vln/logs/rbs_grpo_100_unseen500/rbs_candidate_mining_seed2026_step100_unseen500_g23_samplingfix_20260715/train.log`

## 5. RBS25 数据构造

### 5.1 Recoverable-best state 的定义

RBS candidate 只从普通起点产生的失败 rollout 中挖掘，并选择完整、非终止的模型 turn 边界。默认筛选条件为：

- rollout 最终失败；
- 从起点到 best state 至少前进 `1.0 m`；
- 最终状态相对 best state 至少退化 `0.5 m`；
- best state 距目标大于成功半径 `3.0 m`，且不超过 `6.0 m`；
- best state 后至少又执行 3 个动作；
- prefix 中不能包含 STOP；
- 必须保存完整的动作分组、assistant response、RGB/观察哈希、位置、旋转、距离、路径长度与 nDTW trace。

这类状态表示：模型曾经走到一个较好且仍可恢复的位置，之后继续走偏，最终失败。RBS 不使用专家轨迹把模型带到恢复点，而是重放模型自己以前生成的 policy prefix。

### 5.2 Paired 数据

Pair manifest：

`/userdata/chenkq/rae_vln/data/activevln_training/rbs/rbs25_from39p6_horizon100_seed2026_20260716/pair_manifest.json`

Run contract：

`/userdata/chenkq/rae_vln/data/activevln_training/rbs/rbs25_from39p6_horizon100_seed2026_20260716/run_contract.json`

构造结果：

- schedule 共 800 rows，对应 100 step × batch size 8；
- RBS rows 共 200，占 25%；
- 每个完整 batch 固定为 2 个 recoverable-best + 6 个 normal；
- candidate unit 为 state；
- baseline parquet 与 RBS parquet 的行顺序和普通字段完全配对，只允许 RBS metadata 不同；
- 当前正式实验只运行前 50 step，即消费前 400 rows，使用 `ALLOW_PARTIAL_HORIZON=true`。

数据文件：

- 匹配普通组：
  `/userdata/chenkq/rae_vln/data/activevln_training/rbs/rbs25_from39p6_horizon100_seed2026_20260716/baseline_paired.parquet`
- RBS25 组：
  `/userdata/chenkq/rae_vln/data/activevln_training/rbs/rbs25_from39p6_horizon100_seed2026_20260716/rbs_paired.parquet`

## 6. RBS replay 与 loss 约束

正式 RBS 运行强制满足以下不变量：

1. replay 后的物理位置、旋转、距离、路径长度、nDTW 和 RGB 必须与记录 trace 一致。
2. replay 后模型看到的 observation、图像哈希、assistant response 和动作分组必须一致。
3. 任一 mismatch 立即终止，不允许静默继续。
4. replay prefix 作为模型上下文保留，但 prefix token 的 policy-loss mask 为 0。
5. GRPO 只奖励或惩罚恢复点之后由当前策略新采样的 suffix。
6. 不使用专家 fallback，不混入 SFT/IL loss。
7. RBS group 在一次 retry 后仍没有任何成功 branch 时，不进入 actor policy loss。

直观表示：

```text
episode start -> policy replay prefix -> recoverable-best state -> newly sampled suffix
                 context only, mask=0                          GRPO loss, mask=1
```

prefix 不参与策略 loss，是为了避免把旧 policy 轨迹当成当前策略动作进行模仿，否则实验会混入 off-policy/SFT 效应。

## 7. 实验三：同一 39.6% 权重上的匹配普通 GRPO 与 RBS25

### 7.1 两组完全相同的配置

| 配置项 | 数值 |
|---|---:|
| 起始模型 | 同一 39.6% merged checkpoint |
| optimizer | 两组均重新初始化，公平匹配 |
| train steps | 50 |
| batch size | 8 |
| rollout `n` | 4 |
| seed | 2026 |
| data shuffle | false |
| suffix step budget | 60 |
| suffix turn budget | 20 |
| dynamic retry | 零成功 group 最多一轮 |
| expert fallback | false |
| SFT/IL | false |
| reward | weighted success，base 15，nDTW base 0 |
| validation | 同一个 R2R unseen500 |
| save/test | Step 50 |
| checkpoint policy | best-only，最多保留 1 个 |
| trainer GPU count | 2 |

唯一的实验变量是训练起点分布：

- 匹配普通组：每个 batch 8/8 都从 episode 起点开始。
- RBS25 组：每个 batch 2/8 从 recoverable-best state 开始，6/8 从普通起点开始。

### 7.2 结果

| 指标 | 39.6% 起点 | 普通 GRPO +50 | RBS25 +50 | RBS25 相对普通 |
|---|---:|---:|---:|---:|
| SR ↑ | 39.6% | 40.6% | **43.2%** | **+2.6 pp** |
| OSR ↑ | 40.8% | 41.6% | **44.0%** | **+2.4 pp** |
| 平均终点距离 ↓ | 6.321 m | 6.554 m | **6.194 m** | **-0.360 m** |
| 平均轨迹长度 | 59.604 | 58.876 | 60.328 | +1.452 |

相对共同起点：

- 普通 GRPO：`39.6 -> 40.6`，增加 `1.0 pp`。
- RBS25：`39.6 -> 43.2`，增加 `3.6 pp`。
- 在匹配对照下，RBS25 的净 SR 增益为 `2.6 pp`。

RBS25 同时提高 SR、OSR，并降低平均终点距离；因此当前收益不只是停止阈值变化，也包含更好的最终导航位置。

### 7.3 有效 checkpoint

普通 GRPO 40.6%，含模型、optimizer 和 extra state：

`/userdata/chenkq/rae_vln/logs/rbs25_from39p6_20260716/rbs_pair_baseline_seed2026_from39p6_horizon100_stage50_normal_20260716/checkpoints/global_step_50`

RBS25 43.2%，含模型、optimizer 和 extra state：

`/userdata/chenkq/rae_vln/logs/rbs25_from39p6_20260716/rbs_pair_rbs25_seed2026_from39p6_horizon100_stage50_longprefixfix_20260716/checkpoints/global_step_50`

对应日志：

- 普通组：
  `/userdata/chenkq/rae_vln/logs/rbs25_from39p6_20260716/rbs_pair_baseline_seed2026_from39p6_horizon100_stage50_normal_20260716/train.log`
- RBS25：
  `/userdata/chenkq/rae_vln/logs/rbs25_from39p6_20260716/rbs_pair_rbs25_seed2026_from39p6_horizon100_stage50_longprefixfix_20260716/train.log`

## 8. 计算预算与公平性说明

两组具有相同的配置上限，而不是逐项完全相同的实际计算量：

- 每组初采 `n=4`；
- 只有初采 4 条全部失败的 group 才 retry；
- 每组最多 retry 一轮 `n=4`；
- 普通组 50 step 中实际 retry 了 119 个 group；
- RBS25 50 step 中实际 retry 了 154 个 group；
- RBS 还需要额外执行物理 replay，并将 replay context 输入模型。

因此，最准确的描述是：

> baseline 与 RBS 使用相同模型、数据顺序、更新数、超参数、每组最大策略采样预算、GPU 数和验证集；实际条件重采次数、replay 开销和 wall-clock 并非完全相同。

不应声称两组 simulator actions 或实际 token FLOPs 完全相等。如果需要更严格的 compute-matched 结论，应额外报告生成 token、policy-loss token、retry group、simulator action 和 wall-clock，或设计固定总 action/token 数的实验。

## 9. 60-step 预算与长轨迹

- 训练集全部 4,000 条中，GT action 长度超过 60 的约 `4.08%`；当前前 800 条 schedule 中约 `3.62%`。
- 这不代表只有约 4% 的策略轨迹会因 60 步失败。模型可能绕路，因此实际固定预算训练中约 `14.7%` 的保留轨迹以“number of steps exceeded”结束。
- 反过来，模型可以使用 50/75 cm 前进和 30/45° 转向，因此部分 GT action 超过 60 的路径仍可能在 60 个高层动作内完成。
- 当前 `39.6%`、`40.6%` 和 `43.2%` 的正式验证不是 60-step eval；验证仍允许最高 120 actions / 40 turns。
- 验证集中确实存在达到 120 actions 的轨迹，因此验证上限并非无限，但对 R2R 长路线比训练时更宽松。

当前证据支持将固定 60 视为一种训练正则化：它减少长时间无效游走和稀疏奖励下的信用分配噪声。但如果迁移到更长的 RxR 或其他长指令任务，应重新消融 60/90/120，而不能直接假设 60 足够。

## 10. 无效或不应纳入正式表格的运行

第一次 RBS25 50-step 运行在较长 replay prefix 上触发了不适用于 policy prefix 的“不得长于专家轨迹”断言，未完成正式训练。该运行目录为：

`/userdata/chenkq/rae_vln/logs/rbs25_from39p6_20260716/rbs_pair_rbs25_seed2026_from39p6_horizon100_stage50_20260716`

修复后使用严格物理状态与模型 observation trace 作为正确 replay 不变量，从头正式重跑 50 step，得到 `longprefixfix` 目录和 `43.2%`。正式结果只采用后者。

该修复没有放松 replay 一致性；它只是移除了错误的专家轨迹长度假设。RBS prefix 是旧 policy 轨迹，不一定是专家路径前缀，因此可能比 GT 路径更长。

## 11. 结果应如何表述

推荐使用以下分层表述：

1. **训练协议改进**：在同一 SFT、训练数据、seed 和 unseen500 下，固定 60/20 并限制一次动态 retry，使 100-step 终点 SR 从 `33.6%` 提升到 `39.6%`，同时减少后半程退化和 SR/OSR gap。
2. **更保守的 checkpoint 表述**：论文式配置前 100 step 最好值是 Step 50 的 `37.0%`，因此 best-within-horizon 的提升是 `+2.6 pp`，不是 `+6.0 pp`。
3. **RBS 方法增益**：从同一 `39.6%` 权重出发，在匹配 50-step 配置下，RBS25 `43.2%` 相对普通 GRPO `40.6%` 提升 `+2.6 pp`。
4. **泛化范围**：结果证明的是 R2R 相同任务分布下的 unseen-scene generalization 改善，不足以单独证明跨数据集或跨任务的广义 OOD。
5. **统计结论**：当前主要结果为 seed 2026、固定 unseen500 的单次实验。数值提升明显，但在完成多 seed 或逐 episode 配对检验前，不应写成已证明“统计显著”。

## 12. 后续最有价值的消融

为了分离固定长度和 retry 次数的贡献，建议完成以下 2 × 2 实验，全部从同一 SFT 开始：

| 训练预算 | retry 1 | retry 2 |
|---|---:|---:|
| 固定 60/20 | 已完成：39.6% | 待跑 |
| 论文式可变长度/最高120 | 待跑 | 已完成：33.6%（Step 100） |

之后对普通 GRPO 与 RBS25 至少补 3 个 seed，并记录：

- SR、OSR、SPL、nDTW、平均终点距离；
- SR-OSR gap；
- retry group 数；
- sampled policy token 与 policy-loss token；
- replay prefix token 与 simulator action；
- wall-clock 与峰值显存；
- 按 GT 长度分桶的短/中/长轨迹结果。

## 13. 匹配 50-step 实验命令模板

以下命令用于复现实验结构。由于现有 run 目录包含正式结果，重新运行时必须使用新的 `RUN_TAG` 和 `LOG_ROOT`，不得覆盖原目录。

先创建日志目录并进入 Habitat 服务的 `tmux`（物理 GPU 0、1）：

```bash
mkdir -p /userdata/chenkq/rae_vln/logs/<new_log_root>
mkdir -p /userdata/chenkq/tmp/activevln_pair
tmux new-session -s activevln_pair_server
```

进入 `tmux` 后，在该会话中启动服务：

```bash
source /userdata/chenkq/rae_vln/rae_env.sh
cd /userdata/chenkq/rae_vln/code/VLN/ActiveVLN
export CUDA_VISIBLE_DEVICES=0,1
export SERVER_GPU_PLAN=16,16
export SERVER_PORT=5001
bash examples/vlnce/start_server_h800.sh \
  2>&1 | tee /userdata/chenkq/rae_vln/logs/<new_log_root>/server.log
```

服务健康后，按 `Ctrl-b`、再按 `d` detach。然后创建普通组训练会话：

```bash
tmux new-session -s activevln_pair_baseline
```

进入普通组 `tmux` 后设置公共变量：

```bash
cd /userdata/chenkq/rae_vln/code/VLN/ActiveVLN

export CUDA_VISIBLE_DEVICES=2,3
export TMPDIR=/userdata/chenkq/tmp/activevln_pair
export PYTHON=/userdata/chenkq/rae_vln/envs/activevln_vllm/bin/python
export MODEL_PATH=/userdata/chenkq/rae_vln/models/activevln_rbs/rbs_grpo_step100_sr39p6_merged_20260716
export VAL_PARQUET=/userdata/chenkq/rae_vln/data/activevln_training/r2r_val_unseen_seed2026_500.parquet
export PAIR_MANIFEST=/userdata/chenkq/rae_vln/data/activevln_training/rbs/rbs25_from39p6_horizon100_seed2026_20260716/pair_manifest.json
export TRAIN_CONFIG_NAME=train_vlnce_official_2gpu_h800.yaml
export TRAIN_STEPS=50
export ALLOW_PARTIAL_HORIZON=true
export SEED=2026
export SAVE_FREQ=50
export TEST_FREQ=50
export SAVE_BEST_ONLY=true
export SERVER_URL=http://127.0.0.1:5001
export RUN_TAG=<new_tag>
export LOG_ROOT=/userdata/chenkq/rae_vln/logs/<new_log_root>
```

然后启动普通匹配组：

```bash
bash scripts/run_activevln_rbs_grpo.sh baseline \
  2>&1 | tee /userdata/chenkq/rae_vln/logs/<new_log_root>/baseline_launcher.log
```

RBS25 组应在普通组完成并锁定 run contract 后再启动。新建 RBS `tmux`，在其中重新执行上面的全部公共变量 `export`，并保证除了 mode 之外没有改动：

```bash
tmux new-session -s activevln_pair_rbs25

# 进入 tmux 后，先重新执行公共变量 export，再运行：
bash scripts/run_activevln_rbs_grpo.sh rbs \
  2>&1 | tee /userdata/chenkq/rae_vln/logs/<new_log_root>/rbs25_launcher.log
```

正式启动前仍需按照 `AGENTS.md` 检查 `nvidia-smi`、`/dev/shm`、磁盘、GPU 授权、服务健康状态和现有进程归属。
