# Causal-Consolidation V8 Auto：step350→400 匹配实验

## 目标

保留 V6.1 已验证的 Moving-Anchor 获取机制，修复 V7 的错误保护对象：旧 PAC
成功轨迹不具备“哪个动作导致成功”的同前缀反事实证据，不能直接形成梯度约束。

## 唯一算法变量

用户侧没有需要搜索的巩固窗口、阻断阈值或释放阈值；V8 Auto 直接从哨兵结果学习短期退化概率。其余数值均沿用已完成实验的训练配置，或属于显存/容量安全上限。

- 旧 step350 的 24 条 PAC 轨迹迁移为 `frozen_core`：旧保存 token/prefix 本身的策略 loss 和保护梯度均为 0，只用训练集 episode ID 发起低频、当前策略的闭环哨兵/复习组。
- 旧 PAC 按整轨迹代理学习出的 dual/漂移 EMA/累计约束统计不迁入新因果控制器；它们写入迁移审计后清零，新 dual 从配置中固定的先验 `0.04` 开始在线学习。模型、optimizer、scheduler、RNG、Frontier 和 AMR 状态不受影响。
- 新梯度锚点只来自正常组 `K=1/2`。
- 至少两个最终未到达目标（oracle failure）的兄弟分支，必须在同一决策处与成功分支首次分歧。
- 分歧前必须严格匹配 `state_key + rgb_sha256 + model_observation_sha256`；正常首决策由同一 episode 的确定性 reset 保证。
- 不再使用 terminal 或 low-logp fallback 产生梯度锚点。
- 冻结旧轨迹按长度桶自动组成 `ceil(sqrt(N))` 大小的分层哨兵面板；恢复 checkpoint 后、第一次 optimizer update 前就预排首个哨兵，用原始 step350 策略校准闭环 oracle K。旧轨迹没有决策因果标签，因此其单次下降只按损失的 `oracle 分支数/4` 形成低增益控制信号，永不形成梯度。
- 新因果锚点先处于只测不干预的 `fragile` 状态。复测时冻结 retry 之前的四条初采轨迹，并逐分支核对保存的前决策签名。只有当前分支确实到达同一物理/模型前缀、没有任何路线成功分支保留、且至少两个分支在该处改选动作后 route failure，才判为可归因 regression 并开放梯度；仅仅 episode K 下降、在锚点前跑偏或执行旧安全动作后才失败，都不会触发投影。
- 重新出现安全路线成功或等价替代路线成功时，锚点退役为 `consolidated`；前缀不可达或失败发生在下游时只保留诊断，不错误归因给局部动作。
- 哨兵根据证据量自动选择短期统计范围，在线学习 regression 概率；它连续折减 Probe 的现有 bootstrap readiness/efficiency，而不是使用一组手调的阻断/释放阈值。Main 保持，Probe 不再划算时槽位自动回到 uniform，能力稳定后自动恢复。
- 梯度操作仍针对完整 GRPO 更新做精确一阶投影，不只处理 Frontier 子梯度。

## 保持不变

- 起点：V6.1 `global_step_350` 完整训练状态。
- optimizer、scheduler、AMP、sampler 队列/RNG、AMR 状态全部恢复。
- Moving-Anchor Main/Probe 获取逻辑、GRPO/PPO、reward、每组 4 条、每步 8 组、预算 60 均不变。
- 训练 50 optimizer steps，到 global step400。
- official ActiveVLN 评测，固定同一 613 个 val-unseen episode，16 chunks，seed2026。
- GPU：Habitat 0/1，trainer 或 eval-vLLM 2/3；不会占用 4–7。
- 只保留 official613 最优的可恢复 checkpoint；逐 episode `stats_*.json` 保留供 gain/loss 和 bootstrap 分析。

## 关键证据日志

`route_bottleneck_mechanism.jsonl` 每步保存：

- frozen/fragile/regression/consolidated 数量；
- 严格因果锚点、兄弟投票、失败竞争动作和物理/模型前缀哈希；
- 各类拒绝原因；
- 哨兵基线、相对 regression risk、巩固门控状态；
- 总 GRPO 梯度与 retention 梯度的 dot/cosine、投影、修正比例和分层统计。

## 启动

```bash
bash scripts/run_activevln_causal_consolidation_v8_smoke.sh
bash scripts/run_activevln_causal_consolidation_v8_400_controller.sh
```
