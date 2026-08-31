# Structural-Milestone V9：当前最优 step200 → step350

## 目的

从 Task-Signal-Deficit V14 当前官方固定 613 最优的 `global_step_200`
完整状态分叉，复用已经在 V6 step350→400 得到正结果的原始 V9 固定分段信用，
验证同一机制能否更早把 SR 从 `48.45%` 继续向上推。

这不是继续 V14：V14 的 task-energy 自适应结构 scale 被关闭。

## 起点

- 完整 checkpoint：V14 `global_step_200`，约 58GB；
- 固定 613 基线：SR `48.4502%`、SPL `40.9306%`、OSR `56.9331%`；
- 完整恢复 model、optimizer、scheduler/extra、dataloader/RNG、Length Frontier、
  两 rank AMR 状态和 Route-CVaR memory；
- 固定 episode ID SHA256：
  `aa89657d8e9917c2fa020d8ab4b91604cad7373b34c5e70b43bae4b9e36692b9`。

源 step200 是由 V14 产生的，所以它保存的 Frontier 决策指纹属于
task-primary，不能伪装成 V9 直接加载。启动器会创建一个显式、轻量的
`global_step_200` 算法分叉：

- actor/optimizer/scheduler/rank RNG、dataloader、AMR 和 PAC 文件只读链接到
  受保护的源 checkpoint，不复制大权重；
- 五个 episode 桶队列、游标、访问计数、各独立 sampler RNG，以及最近完整
  50 步观察窗口全部保留；
- 只把 V14 task-primary 决策指纹替换为原始 V9，并用已保存的 V9
  `e_expand` 观察在 step200 重新计算一次 Main/Probe；
- 后 V9 才增加的 adaptive lifecycle/retention 决策显式复位为未激活。

源 checkpoint 永不修改。迁移清单写入
`global_step_200/V9_FORK_MANIFEST.json`；只要源 schema、step、历史长度或
超参数有任何不符就拒绝启动，而不是静默重置。

## 唯一训练目标变化

启用原始单次 backward 的 V9：

```text
A_final = A_task + A_segment
lambda = 1
gamma = 0.95
min_completers = 2
relative RMS cap = 1
```

明确关闭：

- V14 `task_energy_deficit` 自适应 scale；
- lifecycle objective；
- structural/frontier gradient projection；
- moving structural/task-primary sampling feedback；
- Completion-RBS、SFT/IL 和 reward shaping。

GT 路径只定义训练侧有序、Habitat 可验证 milestone；不提供专家动作，
没有完成 milestone 不受额外惩罚。replay prefix 继续严格恢复物理状态和模型历史，
且 policy loss mask 为 0。

## 公平性与评测

- 训练仍为每步 8 groups、每组 4 rollouts；
- reward、LR、PPO/GRPO、预算、Moving Main/Probe、Navigation AMR/RBS 不变；
- GPU：Habitat 1/2，trainer 与 eval-vLLM 3/4；
- step250、300、350 均在同一固定 613 上用官方评测；
- temperature `0.2`、top-p `0.8`、max turns `120`、16 chunks、seed `2026`。

## 保存策略

训练器最多临时保留 3 份 checkpoint，避免在新 checkpoint 评测前误删上一个最优。
每次官方评测后，controller 只保留“当前最优 + 下一阶段恢复点”；step350 完成后
只保留一个最佳可续训状态。外部源 step200 永远受保护，不会被新 controller 删除。

启动入口：

```bash
CUDA_VISIBLE_DEVICES=1,2,3,4 \
  bash scripts/run_activevln_structural_milestone_v9_from200_350_controller.sh
```
