# PAC-GRPO v1：官方 RL350 后期干预实验

日期：2026-08-01  
状态：代码审计与冒烟阶段；正式任务尚未启动

## 1. 首轮为什么从官方 RL350 开始

首轮从以下官方模型权重开始：

```text
/userdata/chenkq/rae_vln/hf_cache/activevln/Qwen2.5-VL-3B_rl_r2r_4000
```

目标不是替代完整 SFT→RL350 主实验，而是用最小预算回答已经由日志提出的后期问题：

1. 已学会的 4/4 成功行为是否在后续 GRPO 更新中发生似然下降；
2. 能否降低 B0/B1 与 `oracle success -> task failure` 的退化；
3. 能否在不改变官方 success-only reward 的前提下提高 SR、SPL 和 OSR→SR 转换率。

重要限制：官方目录只有 Hugging Face 模型权重，没有原训练 optimizer、scheduler 和 RNG 状态。因此本实验是**同一官方权重起点的后期干预**，optimizer 会按冻结配置重新初始化；它不是官方 step350 optimizer 的严格无缝续训。后续 vanilla 对照也必须从同一权重、同样 fresh optimizer 开始。

若这轮机制成立，再从 SFT 权重运行完整 350 step，作为最终主结果。

## 2. 冻结训练设置

```text
起点                 official ActiveVLN RL350 model-only checkpoint
逻辑训练步            100
训练集                R2R train 4000 parquet
每步 initial groups   8
每组 rollout          4
训练 GPU              2,3
Habitat GPU           0,1
GRPO reward            success=15, nDTW=0（不改官方训练目标）
rollout temperature   1.2
normal step budget    min(2*GT, 120)
normal turn budget    40
official retries      max_sample_attempts=2
保存/评测             step0、step50、step100
最终保留              step0/50/100 中同协议 SR 最优者
```

除本文件明确列出的数据调度、AMR 和成功行为约束外，不修改学习率、PPO clip、reward、batch/group 大小、动作预算与重试上限。

## 3. PAC-v1 实际做了什么

### 3.1 数据层：固定 6+1+1

每个 8-group initial batch：

```text
6 Uniform
+ 1 Cost-aware Progress discovery
+ 1 Behavioral Regression/Completion discovery
```

Progress 槽仅使用 normal initial mixed groups 的真实成功分支正优势：

```text
sum(mask * success_branch * relu(A)^2) / actual simulator actions
```

按最近 50 step、每 20 step 更新的 group bootstrap 10% LCB 选长度桶。0/4、4/4 的扩展信号强制为零。

Regression/Completion 槽使用独立准入条件：只要求该桶近期 group 数充足，按 `oracle_success_count - task_success_count` 的比例选择。它不要求 mixed group，因此不会漏掉二值 GRPO 为 0/4 的完成失败。B0/B1 仅作为冷启动与平分时先验。

这两个槽是**发现槽**：它们增加相应长度桶的 normal episode 覆盖；真正的状态级恢复由 AMR 完成。

### 3.2 状态层：成熟 AMR/RBS

normal 0/4 失败轨迹产生 Navigation 和 Completion 候选。候选延迟成熟后，一次最多使用一个全局 retry 槽，并生成 4 条当前策略新 suffix：

```text
replay physical state == saved physical state
replay model observation/context == saved model context
replay prefix actor mask == 0
```

历史失败 suffix 不参与 actor loss；失败状态最多受限回收一次，不能无限重放。

### 3.3 更新层：成功 STOP 行为锚点

仅从 normal initial 4/4、真实 task success、包含 STOP 的当前策略轨迹收集锚点。每个 episode 只保留一条参考概率最低的成功最终 action chunk；视觉、指令、动作历史与模型 token 上下文完整保存，但只有最终当前策略 action chunk 的 token mask 为 1。

约束为：

```text
drift = mean(logp_reference - logp_current)
violation = relu(drift - 0.02)
loss = lambda * violation
lambda <- clip(lambda + 0.02 * (violation - 0.005), 0, 0.5)
```

冻结参数：

```text
capacity=16
max_per_scene=2
dual_init=0.05
warmup_steps=2
```

同一个 anchor 被放到两个 FSDP rank 的每个 PPO mini-batch中；每次 mini-batch额外做一次 anchor forward/backward，不改变 simulator group 数。代码会拒绝 dynamic actor batching 或 PPO shuffle，避免两个 rank 进入额外 FSDP collective 的时刻不同。

PAC-v1 使用的是**尾部优先单锚点 surrogate**，不是已经完成的精确 CVaR 算法。当前不能把论文表述写成完整 CVaR；本轮数据用于判断下一版是否值得实现分位数/CVaR、多锚点或更底层约束。

## 4. 官方协议代理评测

固定代理集：

```text
/userdata/chenkq/rae_vln/data/activevln_training/
r2r_val_unseen_stratified613_seed5552.parquet
```

它按 `scene × raw GT length B0..B4 × initial geodesic distance` 从完整 1839 条分层抽取 613 条。评测使用官方 ActiveVLN evaluator、temperature=0.2、top_p=0.8、max_turns=120；每个 episode/turn 派生固定 request seed，使结果不受 16 chunks 并发顺序影响。

在三份已有 full1839 日志上重算得到：

| 已有完整评测 | full SR | 613 SR | 613-full |
|---|---:|---:|---:|
| official RL350 | 50.41% | 51.39% | +0.98 pp |
| old ours step300 | 42.90% | 42.25% | -0.65 pp |
| progressive-v3.1 step350 | 47.63% | 46.98% | -0.65 pp |

因此 613 适合 step0/50/100 开发选择，但最终提升仍需对最优 checkpoint 做一次完整 1839 确认。

## 5. 为后续算法保留的证据

训练会保留：

```text
checkpoints/rollout.jsonl
checkpoints/length_frontier.jsonl
checkpoints/pac_mechanism.jsonl
```

其中包含：

- 每个 normal initial group 的 episode、桶、角色、K、oracle K、completion gap；
- 真实 actor token、sampled token、simulator action、reward std；
- `G_all`、`G_acq`、成功正优势平方、单位动作扩展信号；
- Progress 与 Regression 槽选择、bootstrap 区间、各桶 q0..q4；
- AMR queue/attempt/age/recycle/K 与完整 replay 因果记录；
- anchor 来源、参考 logp、使用次数、确认次数、drift、violation、lambda；
- 每步额外 anchor forward 的 causal-context token 数，避免把 PAC 的模型计算开销当成免费；
- step0/50/100 同一 613 episode 的逐 episode 结果，可做 gained/lost success paired bootstrap。

这些数据用于回答下一版是否需要：精确 CVaR、多锚点 batch、gradient-conflict sketch、episode-level frontier，或 Completion 专用状态调度。当前没有直接加入这些高风险模块，避免无法判断提升来自哪里。

## 6. 明确没有加入的内容

- 不做 reward shaping、STOP bonus、distance reward 或 expert/SFT loss；
- 不做 PCGrad/GEM 投影；
- 不让历史失败 anchor 进入 GRPO group；
- 不把 replay prefix 加入策略 loss；
- 不动态增加第三个 Frontier 槽；
- 不依据 613 验证结果在线控制训练；
- 不声称一次实验即可“保证顶会”或保证 SR 上升。

## 7. 正式启动前硬门禁

正式任务只有在以下条件全部通过后才能启动：

1. Python/Bash 语法、Frontier/AMR/replay/PAC 单元测试通过；
2. 6-step GPU smoke 至少采到一个 4/4 STOP anchor；
3. 两个 FSDP rank 均实际进入额外 anchor forward；
4. checkpoint 同时含 actor/model、optimizer、scheduler/RNG extra、dataloader、Frontier、AMR 与 PAC 状态；
5. smoke 日志无 OOM、NCCL、物理 replay、模型上下文或 prefix-mask 错误；
6. step0 同协议评测完成并进入 best 候选；
7. GPU 0/1/2/3 没有其他用户或未知任务。

## 8. 启动入口

正式入口：

```bash
bash scripts/run_activevln_pac_rl350_intervention100.sh
```

长任务必须由外层在 tmux 中启动。controller 会依次执行：

```text
6-step disposable smoke
-> step0 official613 eval
-> continuous train 0..100（save step50 + step100）
-> step50 official613 eval
-> step100 official613 eval
-> only retain the best of step0/50/100
```

正式训练不会为了中点评测而重建 vLLM 随机流。只有外部中断后的补救恢复才从 step50 的完整 optimizer/RNG/method checkpoint继续。
