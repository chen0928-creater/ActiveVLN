# Capability-Constrained Dual-Frontier GRPO v4

## 目标与实验依据

这版不是继续调长度阈值，也不把训练侧大 advantage 直接解释成泛化提升。它针对已有日志中三个可重复问题：

1. 后期 B0/B1/B3 能力会交换或退化，固定 Frontier 不能保证基础覆盖；
2. 普通 token-mean 更新让长轨迹在 actor token 中占比过高，B2 等中间能力反而可能曝光不足；
3. 旧 guard 在 `g_cap · g_intervention < 0` 时就投影，但“来源不同意”不等于“总更新伤害基础能力”。

保留已有正证据：Navigation-AMR/RBS 能以较低 prefix 成本制造 1/4、2/4 mixed group；replay 后的物理状态与模型上下文严格一致；replay prefix 始终不进入策略 loss。

## 算法组成

### 1. 能力参考覆盖

每个 8-group step 先分配：

```text
1 × B0 capability reference
1 × B1 capability reference
1 × B2 capability reference
1 × B3 capability reference
1 × B4 capability reference
1 × recent actor-token/group coverage deficit reference
0–1 × direct acquisition frontier
其余 × reference fallback
```

在线 Navigation-AMR 最多替换 1 个 initial group。因此总干预预算严格为 0–2：

```text
direct Frontier ≤ 1
Navigation-AMR ≤ 1
```

Completion-AMR 关闭，避免把上游 Route 退化错误归因于 STOP。

### 2. 完整成本的保守 Frontier

对每个 B0–B4 统计最近 50 step 的 mixed-group 正向更新能量：

```text
E+ = successful actor tokens 上的 positive advantage squared numerator
η_sim = E+ / 实际 simulator actions
η_tok = E+ / sampled model tokens
```

零信号组也进入 bootstrap，避免只保留成功样本造成幸存者偏差。候选必须同时满足：

- 至少 8 groups、2 mixed groups；
- `LCB10%(η_sim) > 0`；
- `LCB10%(η_tok) > 0`；
- 平均 simulator/token 成本不超过全体最近样本均值的 1.5 倍。

没有候选通过时，槽位自动退回 reference，不强行干预。

计划桶受 scene/bin 约束暂时不可用时，只能按同一排序尝试其他已经通过上述全部 gate 的桶；如果所有 eligible 桶都不可用，则该槽直接变成 `reference_fallback`。未通过 gate 的相邻桶绝不能继承 intervention 身份。日志逐次保存 `planned_bin`、`eligible_bins`、`actual_bin` 与 `fallback_reason`。

这里的量只称为 training update-energy efficiency，不宣称等于 unseen learning progress。

### 3. 能力平衡策略目标

对当前仍有 actor token 的参考桶：

```text
L_cap = mean_b(token_mean_loss(reference_bin_b))
rho = M_intervention / 8
L = (1-rho) L_cap + rho L_intervention
```

每个参考桶总权重相同，长轨迹不能仅凭 token 多自动垄断梯度。若某桶本步没有有效 actor token，只从 active reference bins 平均，并记录 active-bin 数；不会伪造零梯度。

### 4. 实际能力伤害门控

第二次 backward 只重建带正式 `rho` 权重的 intervention gradient：

```text
g_total = g_cap + g_I
m_cap = g_cap · g_total
```

- `m_cap >= 0`：即使 `g_cap · g_I < 0`，也不修改更新；
- `m_cap < 0` 且最小修正比例 `<= 0.10`：只沿 `g_cap` 做最小边界修正；
- `m_cap < 0` 且修正比例 `> 0.10`：丢弃本步 intervention，使用 `g_cap`；
- diagnostic 模式：计算全部证据，但始终恢复 `g_total`。

这避免旧版“检测到来源冲突就投影”和“修正太大仍做截断投影”两种错误。

## 不改的配置

- SFT 起点与 ActiveVLN 模型；
- reward、GRPO/PPO clip、LR、optimizer；
- rollout `n=4`、temperature、step/turn budget；
- Navigation-AMR replay、严格因果校验、prefix loss mask；
- 训练集 4000 条；
- 50 step 保存与官方评测；
- 仅保留当前最优 checkpoint 的控制器逻辑。

## 评测协议

主开发集改为固定 stratified 613：

```text
/userdata/chenkq/rae_vln/data/activevln_training/
r2r_val_unseen_stratified613_seed5552.parquet
```

该 613 条的长度桶比例按 full val-unseen 1839 条构造，比历史临时 500 更适合判断完整集趋势。评测仍使用 ActiveVLN 官方 `eval_vlnce.py`、temperature 0.2、top-p 0.8、同一 episode ID 清单。历史控制脚本内部的 `official500` 函数名/JSON 文件名是兼容旧实验的遗留命名，实际 episode 数由 `EVAL_EPISODES=613` 强校验。

## 证据日志

每 step 原子追加：

- `length_frontier.jsonl`：episode IDs、角色、B0–B4、控制器 LCB/成本/槽位；
- `frontier_gradient_evidence.jsonl`：rho、每桶 loss coefficient、source norms/cosine、实际 harm margin、projection/fallback、每层 block cosine；
- `rollout.jsonl`：初采/官方 retry/Navigation-AMR、K、动作与 token 成本；
- checkpoint 中的五路 RNG、bin queues、controller history、AMR rank state、model/optimizer/scheduler。

这些数据支持后续判断：提升来自覆盖、成本门控还是伤害约束；也能做 diagnostic 与 project 的严格消融。

## 启动与消融

控制器先运行 6-step preflight。仅在这个临时冒烟目录中，constrained
证据阈值降为 1 group / 1 mixed group，使短测试能实际产生一个经过成本
门控的 direct intervention，并端到端验证梯度保护；这样不依赖 AMR
随机恰好恢复成功。正式 350-step 训练仍严格使用 8 groups / 2 mixed
groups，冒烟的 sampler、optimizer 和 checkpoint 状态全部销毁，不会迁移
到正式实验。

完整 C 版：

```bash
tmux new-session -d -s activevln_ccv4_350 \
  "cd /userdata/chenkq/rae_vln/code/VLN/ActiveVLN && \
   CUDA_VISIBLE_DEVICES=0,1,2,3 \
   bash scripts/run_activevln_constrained_v4_350_controller.sh"
```

相同数据/损失、只记录不修正梯度的 B 消融：

```bash
FRONTIER_GRADIENT_GUARD_MODE=diagnostic \
RUN_TAG=20260815_capability_constrained_v4_diagnostic \
EXPERIMENT_NAME=activevln_capability_constrained_v4_diagnostic_seed2026_step350_official613 \
bash scripts/run_activevln_constrained_v4_350_controller.sh
```

正式比较优先从同一 SFT 起点跑 50-step B/C 配对；只有 C 的实际 harm gate 被触发且相对 B 不降，才把投影称为有效算法组件。单条 C 曲线不能独立证明每个模块都有效。

## 运行恢复与保留策略

- 正式训练只在 50/100/150/200/250/300/350 step 原子保存完整状态；checkpoint 频率与官方固定 613 条评测边界一致。
- 每次新候选评测前最多允许 3 份完整状态共存：历史官方最优、当前续训点和尚未评测的新候选，避免保存新候选时提前误删历史最优。
- 每次官方评测后立即删除非最优且非续训必需的 checkpoint；10-step 中间权重不保存。
- 350 step 结束后只长期保留官方 613 指标最优权重。
