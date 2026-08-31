# Completion-Aligned V15：step300→350 同起点分叉实验

## 实验问题

V9 step300 在固定官方 613 条上的指标为：SR 48.94%、SPL 41.24%、OSR 59.05%。
原 V9 继续到 step350 后 SR 降至 47.96%，同时 OSR 升至 59.71%，说明后期主要问题是：

1. 低边际价值 Frontier 仍强制占两个 group；
2. 局部 milestone 信用不保证后续 milestone 或最终任务完成；
3. 已进入目标区的失败分支没有直接的 on-policy 完成信用。

V15 从完全相同的 step300 模型、Adam、scheduler、rank RNG、episode 队列和 AMR buffer
继续 50 个 optimizer step，只修改以下三处。

## 1. 0–2 槽 Marginal Frontier

- 默认是 8 Uniform；不再强制 Main。
- 候选仍是当前边界 B3 与相邻 B4，不跨桶跳跃。
- 无可靠证据时，使用至多一个 `moving_frontier_trial` 槽做平衡随机对照；其余为 Uniform。
- 只有随机 trial 相对同长度桶 Uniform 同时满足：
  - simulator-action 归一化 uplift 的 10% bootstrap LCB > 0；
  - sampled-token 归一化 uplift 的 10% bootstrap LCB >= 0；
  - 后续同桶 Uniform/reference 成功率增量相对 control 的 sim/token 成本 LCB
    也分别满足 `>0`/`>=0`；
  - trial 和同桶 reference 各至少 8 个 group，trial 至少 2 个 mixed group；
  才能部署该槽。
- 缺失证据永远按不安全处理；每个槽独立举证，最多部署两个。
- 旧 Main/Probe 轨迹仅用于诊断，不能给新门控投票。

## 2. Downstream-consistent Structural Credit

- 保留 V9 的同 milestone、同组相对局部效率信用。
- 对每个非终点 milestone，计算局部效率与“是否完成下一个有序 milestone”的组内相关性。
- 仅保留正相关部分，scale 自动限制在 `[0,1]`；不相关或负相关则该局部信用为 0。
- task GRPO、reward、PPO、KL、优化器超参数均不变。

## 3. 零额外交互 Terminal Bridge

若同一 normal on-policy group 中：

- 至少两条分支已触发 Habitat `goal_entry`；
- entrant 中既有最终成功也有最终失败；

则只在各 entrant 的 `goal_entry` action chunk 到当前 rollout 末尾之间加入中心化成功对比。
`goal_entry` 之前 token 的 Bridge mask 严格为 0；RBS replay prefix 仍由原 actor mask 排除。
它不调用专家轨迹、不增加 rollout、不增加 simulator 动作。

## 不参与控制的机制

- 无聚合梯度投影；
- 无 structural gradient guard；
- Route-CVaR 仅保留 diagnostic 状态，不修改 actor 梯度；
- 不启用 Completion-RBS；
- 不读取验证集指标在线调参。

## 固定实验协议

- 起点：V9 `global_step_300` 完整状态；
- 终点：step350，共 50 optimizer steps；
- 训练：8 initial groups/step，4 rollouts/group，原 V9/ActiveVLN 超参数；
- 评测：固定 `r2r_val_unseen_stratified613_seed5552.parquet`；
- 官方 `eval_vlnce.py`，16 chunks，固定 episode IDs；
- GPU：Habitat 0,1；trainer/eval-vLLM 2,3；
- checkpoint：保留 step300 受保护起点与官方 613 最优状态。

## 判定标准

主要成功条件：

- step350 SR > step300 的 48.94%；
- SPL >= 41.24%；
- OSR−SR gap 不再扩大。

机制证据同时报告：

- 每窗口 0/1/2 部署槽、trial 数、同桶 sim/token uplift CI；
- downstream scale、被抑制的局部 segment 比例；
- Bridge eligible group、entrant 成功/失败数、actor token 和正负能量；
- 每百万 simulator actions / sampled tokens 的 task 与 structural 信号。

## 启动命令

```bash
cd /userdata/chenkq/rae_vln/code/VLN/ActiveVLN
CUDA_VISIBLE_DEVICES=0,1,2,3 \
  bash scripts/run_activevln_completion_aligned_v15_from300_350_controller.sh
```
