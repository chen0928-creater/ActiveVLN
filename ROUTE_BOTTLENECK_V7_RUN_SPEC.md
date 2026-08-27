# Closed-Loop Route-Bottleneck V7：step350→400 匹配分叉

## 目的

在保留 Moving-Anchor V6.1 前 350 步快速学习能力的同时，针对日志中
step350→400 的 `gain=88 / loss=92` 成功轨迹交换，直接约束历史成功路线的
关键决策，而不是继续增加长度桶规则或修改奖励。

闭环失败风险不是只记日志。关键动作约束会从无闭环风险时允许的小幅漂移，
连续插值到风险为 1 时最多 `0.10 nat` 的安全动作正增益。这修复了
teacher-forcing 漏洞：采样执行已经退化时，某一条历史成功动作的平均概率
仍可能没有下降。精确一阶梯度投影与 trust fallback 仍是更新安全边界。
主动修复项另行限制为主 GRPO 梯度范数的最多 10%；这个上限不截断保证
一阶无回归所必需的最小投影，只防止 dual 修复项反客为主。

本轮是严格的局部因果实验：从同一个 V6.1 step350 完整状态继续 50 步，
与已经完成的 V6.1 step350→400 比较。

## 起点与不变项

- 起点：V6.1 `global_step_350`，官方 613：SR 48.1240%，OSR 60.3589%，
  SPL 36.7632%。
- 完整恢复：model、optimizer、scheduler/extra state、dataloader、所有 rank
  RNG、Length Frontier 队列、AMR buffer、24 条 PAC memory。
- 不变：学习率 `1e-6`、PPO/GRPO、reward、8 groups × 4 rollouts、训练集、
  rollout 温度与预算、Moving Main/Probe、Navigation-AMR、官方评测协议。
- 评测：固定同一 613 val-unseen episode IDs，官方 `eval_vlnce.py`，
  temperature 0.2、top-p 0.8、max turns 120、16 chunks、seed 2026。
- 不启用：Completion-RBS、旧 source aggregate gradient guard、RACT gradient、
  SFT/IL、reward shaping、验证集在线控制。

## 唯一算法改动

### 1. Critical Route Memory

每条成功路线只保护 4 个环境动作块，不按 BPE token 数量给长轨迹更大权重：

1. 同一 initial group 中成功/失败 sibling 的首个动作分歧；
2. 终止决策；
3. 其余位置按成功策略参考 log-prob 低者补齐。

旧 step350 PAC 状态确定性迁移，不丢弃任何上下文；replay prefix 始终不进入
策略 loss 或保护 loss。

### 2. Action-chunk CVaR

先在每个动作块内平均 token drift，再取 4 个关键块中漂移最大的 50%：

```text
route_drift = mean(top-50%(mean_token(ref_logp-current_logp)))
effective_margin = (1-route_risk)*0.02 - route_risk*0.10
violation = relu(route_drift - effective_margin)
```

`route_risk=0` 时完全退化为原 0.02 nat 容忍区；闭环失败才逐步要求正增益。
约束一旦满足，旧 risk 不再长期垄断唯一 Anchor forward，只有新的 sentinel
证据或尚未归零的 violation 才继续打开。这样既避免稳定 token 掩盖真正的
路线分岔点，也避免对一个旧失败 episode 反复 BC。

### 3. Exact No-regression Gradient Repair

主 GRPO backward 完成并释放 activation graph 后：

1. 将本 rank 的 FSDP 主梯度 shard 快照到 CPU；
2. 清空 GPU gradient；
3. 顺序执行一次关键路线 violation backward；
4. 统计全局 `dot(g_main,g_retention)` 与逐层 cosine；
5. 若 dot<0，施加最小正交修正，再叠加自适应 dual gradient；
6. 若所需修正超过主梯度范数的 1.0 倍，本次丢弃 acquisition gradient，
   仅走有界 retention gradient；不会使用仍然有害的截断投影。

最小正交修正不截断；额外 dual 主动修复分量单独限制为主梯度范数的 0.10。

CPU shard 以 1M elements 分块回传，避免整块 FP32 临时张量导致显存峰值。

### 4. Closed-loop Sentinel

每 10 optimizer steps，最多用 1/8 group 重跑一个训练集历史成功 episode：

- 有 Probe 时替换 Probe；没有 Probe 时占第二个干预上限；
- 不改变 normal queue 的顺序或游标；
- 只用训练 episode，固定官方 613 从不参与控制；
- 结果更新 route risk，后续优先保护真实发生 success→failure 的路线。

## 保存与判定

- 正式只生成 step400 新 checkpoint；`save_freq=50`。
- 外部 step350 永久作为安全基线。
- step400 官方 613 的 SR/SPL/NE 排名更好才成为 best；否则删除新 step400，
  `best_checkpoint` 仍指向完整可恢复的外部 step350。
- 不会删除或改写旧 V6.1 step350。

主要机制证据：

```text
route_bottleneck_mechanism.jsonl
actor/pac_route_grad_dot, cosine, conflict
projection_applied, reference_fallback, correction_ratio, post_margin
逐层 gradient cosine/norm
critical chunk 原因与 sibling 反事实动作
closed-loop sentinel 的 K/4、OSR/4、route risk
gain/loss episode 与长度桶变化
```

## 启动

```bash
TMUX_TMPDIR=/userdata/chenkq/tmp/tmux \
tmux attach -t activevln_route_bottleneck_v7_formal
```

控制器入口：

```bash
bash scripts/run_activevln_route_bottleneck_v7_400_controller.sh
```
