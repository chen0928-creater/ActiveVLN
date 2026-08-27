# Structural-Milestone V9：V6 step350 → step400

## 目标

保留 Moving-Anchor V6.1 已验证的高学习信号来源（Main/Probe + Navigation
AMR/RBS），同时修复长程 GRPO 的局部 credit 误归因：一条轨迹最后失败时，
已经正确完成的转向、长走廊推进和进入目标区决策不再只收到整轨迹负优势。

本轮不是把 GT 路径做成 imitation reward。GT 只在训练环境中定义有序、可验证
的阶段边界；没有到达 milestone 不受额外惩罚，官方评测完全不读取 GT。

## 起点与不变项

- 起点：受保护的 V6.1 `global_step_350` 完整状态。
- 起点官方固定 613：SR 48.1240%，OSR 60.3589%，SPL 36.7632%。
- 完整恢复：model、optimizer、scheduler/extra、dataloader/RNG、Length
  Frontier、AMR 和 24 条历史 Route-CVaR memory。
- 不变：训练集、reward、LR `1e-6`、GRPO/PPO clip、每步 8 groups、每组
  4 rollouts、动态重采、预算、Moving Main/Probe、Navigation AMR/RBS。
- replay prefix 继续严格重放物理状态与模型上下文，且 actor loss 始终为 0。
- 评测：同一固定 613、官方 `eval_vlnce.py`、temperature 0.2、top-p 0.8、
  max turns 120、16 chunks、seed 2026。

## 唯一新增：结构里程碑双尺度优势

### 1. 训练侧结构规划

GT locations 先按 0.25m 弧长重采样；使用前后 0.75m 的平滑方向检测
大于等于 35° 的转向，并把事件放在转完后的 0.625m。相邻结构事件至少
间隔 1.5m，结构间隔超过 4m 时才插入 straight-progress fallback。末尾另有：

- `goal_entry`：实际进入 Habitat 3m success region；
- `correct_stop`：模型真正执行成功 STOP。

### 2. 在线验证和 replay 一致性

MilestoneTracker 每次只沿有序列表向前推进。结构点以 Habitat geodesic
distance ≤ 1m 验证，不以欧氏距离最终判定。RBS prefix 在 reset 时顺序恢复
tracker cursor，但 prefix 已经过的 milestone 不产生新 credit；恢复 checkpoint
同时恢复 cursor 和 event history。

### 3. 精确 token 对齐

每个 VLM 决策使用权威 policy mask（有 `loss_mask` 时用它，
当前 ActiveVLN 在线路径使用 `action_mask`）中连续的 actor-token run
得到精确 token span；
observation、padding、prompt、历史 replay prefix 均不在 span 中。任何 milestone
找不到对应 actor span 时普通 V6/AMR 路径立即失败，而不是猜测 token 边界。

### 4. Segment relative advantage

一个完成的 segment 在 milestone 决策处奖励 1，向前按 `gamma=0.95` 衰减。
同 prompt 的 4 条分支按同一有序 milestone index 比较：

```text
branch_segment_mean = sum(shaped_reward) / segment_turns
baseline_k = mean(branch_segment_mean among completers)
A_seg(turn) = shaped_reward(turn) - baseline_k
A_final(token) = A_task(token) + A_seg(turn)
```

同一 milestone 至少两条当前策略分支完成才产生 segment gradient；单例只记
日志。unfinished tail 的 `A_seg=0`。同一决策同时触发 goal-entry 和 STOP 时取
平均贡献，避免双倍放大。保留 BEACON 的 `lambda=1`，并以 RMS≤1 的硬安全
上限捕捉 detector/实现异常，正常数据不改变比例。

## 为什么仍保留 Route-CVaR

Segment credit 解决“本轮轨迹中，早期正确动作被后续失败连带惩罚”；它并不
观察已经不再采到的历史成功轨迹。V6 的历史 Route-CVaR 因此继续负责跨窗口
能力保留。旧的 source-aggregate gradient projection、Completion-RBS、SFT/IL、
reward shaping 均不启用。

## 机制证据

每步原子追加 `structural_milestone_evidence.jsonl`：

- planned/completed milestones、partial-success ratio；
- completed/comparable/singleton segments；
- mean segment turns；
- 被 segment credit 覆盖的 actor token 比例及 RBS 覆盖；
- `|A_task|`、`|A_seg|`、segment RMS、effective lambda；
- 每个 group 的 K/4、milestone type、completer 数和 baseline；
- 现有 PAC/Frontier/AMR/梯度证据日志继续保留。

这些数据可以直接判断：快速学习来自更多 partial-success credit，还是 detector
过松、单例过多、segment 信号过强，给下一轮深层算法提供可证伪依据。

## 资源与保存

- 用户授权物理 GPU：Habitat 1/2，trainer 或 eval-vLLM 3/4。
- 不开 activation offload 的真实反传 smoke 峰值约为
  81.0/81.1 GiB；正式运行开启 activation offload 作为纯执行层显存保护，
  不改 rollout、reward、loss、batch、LR 或 optimizer 语义。
- 训练 step350→400，正式只产生 step400 新 checkpoint。
- 新 checkpoint 只有官方613优于 step350 才成为 best；否则删除新 step400，
  `best_checkpoint` 仍指向完整可恢复的外部 step350。
- 不删除、不改写任何旧 V6 step350，也不接触 `/userdata/chenkq` 外的文件。

启动入口：

```bash
bash scripts/run_activevln_structural_milestone_v9_400_controller.sh
```
