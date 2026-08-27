# ActiveVLN 阶段性最佳结果与研究进展

更新时间：2026-08-27  
任务：R2R VLN-CE `val_unseen`  
基座：Qwen2.5-VL-3B ActiveVLN SFT

## 1. 当前最重要的结论

目前已经形成了一条有实验支持的两阶段证据链：

1. **Moving-Anchor V6 能显著加快前期能力获取。**在固定官方 613 条评测上，SR 从 SFT 的 `36.54%` 提高到 step50 的 `43.23%`，50 步提升 `+6.69 pp`。
2. **V6 在约 step100 后进入平台，单纯继续原目标会发生能力交换。**step100–250 的 SR 基本停留在 `44.70%–45.51%`；从 step350 继续到 step400 时，SR 从 `48.12%` 降到 `47.47%`。
3. **Structural-Milestone V9 已经在严格同起点、同后续 50 步预算下突破该平台。**从同一份 V6 step350 完整训练状态出发，V9 达到 `50.41% SR`；对应的普通 V6 continuation 为 `47.47%`，两者净差 `+2.94 pp`。
4. **RBS 本身已有独立的严格匹配正结果。**在历史固定 unseen500 对照中，从同一 `39.6%` 权重继续 50 步，普通 GRPO 为 `40.6%`，RBS25 为 `43.2%`，净增益 `+2.6 pp`。
5. **当前最需要解决的不是“有没有学习信号”，而是何时从快速 task 学习切换到局部结构信用。**前期过早加入结构目标或梯度投影会明显压低学习速度；后期完全不加入结构信用又会平台或退化。正在运行的 V14 用训练侧 task 信号衰减自动决定结构补偿强度。

当前最好的正式开发集结果为：

> **Structural-Milestone V9，step400：SR 50.41%，SPL 42.27%，OSR 57.75%。**

这个结果高于本地同一 613 协议下官方 RL350 权重的一次评测 `48.78% SR`，但 V9 多训练了 50 步，因此该比较只能作为性能参照。当前最严格的算法对照仍是“同一 V6 step350 起点、同样继续 50 步”的 V9 与普通 V6 continuation。

---

## 2. 当前主实验协议

### 2.1 模型与数据

| 项目 | 配置 |
|---|---|
| 起始模型 | `Qwen2.5-VL-3B_sft_r2r_envdrop_multiturn` |
| 训练集 | R2R train 4000 parquet |
| 开发评测集 | 固定分层抽样的 613 条 R2R `val_unseen` |
| 分层条件 | scene × GT 路径长度桶 × 初始 geodesic distance |
| 训练 batch | 每步 8 个 episode group |
| 每组 rollout | 4 条当前策略分支 |
| 训练目标 | ActiveVLN success GRPO；不增加 SFT/IL loss |
| 训练评测间隔 | 每 50 optimizer steps |

### 2.2 官方评测协议

| 项目 | 配置 |
|---|---:|
| evaluator | 官方 `eval_vlnce.py` |
| temperature | 0.2 |
| top-p | 0.8 |
| max turns | 120 |
| chunks | 16 |
| seed | 2026 |
| episode 集合 | 每个 checkpoint 使用同一组 613 个 episode IDs |
| 保存方式 | 逐 episode 原子结果 + 聚合 SR/SPL/OSR |

613 条是固定开发代理集，适合频繁比较 checkpoint；最终论文结果仍需要对完整 1839 条 `val_unseen` 复核。

---

## 3. 正结果一：V6 前期学习速度明显提高

### 3.1 V6 官方 613 曲线

| Step | SR ↑ | SPL ↑ | OSR ↑ | OSR−SR | 平均终点距离 ↓ | 平均路径长度 ↓ |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 36.54% | 33.37% | 41.11% | 4.57 pp | 7.043 m | 9.170 m |
| 50 | **43.23%** | **39.86%** | 46.66% | 3.43 pp | 6.224 m | 9.222 m |
| 100 | 45.19% | 39.23% | 53.34% | 8.16 pp | 6.394 m | 11.611 m |
| 150 | 44.70% | 34.79% | 59.71% | 15.01 pp | 6.470 m | 16.294 m |
| 200 | 45.35% | 36.86% | 57.91% | 12.56 pp | 6.080 m | 14.129 m |
| 250 | 45.51% | 37.77% | 57.59% | 12.07 pp | 6.122 m | 14.582 m |
| 300 | 47.15% | 39.19% | 57.42% | 10.28 pp | 5.807 m | 13.974 m |
| 350 | **48.12%** | 36.76% | 60.36% | 12.24 pp | 6.005 m | 15.909 m |

关键增量：

- step0 → step50：`+6.69 pp SR`；
- step0 → step100：`+8.65 pp SR`；
- step100 → step250：仅 `+0.33 pp SR`，进入主要平台区；
- step250 → step350：又缓慢增加 `+2.61 pp SR`，但 SPL 与 OSR−SR gap 仍不好。

### 3.2 前期为什么快

V6 前 20 步保持 8 个 Uniform group；从 step21 开始，持续将 1–2 个槽位分配给当前能力边界的 Main/Probe，同时保留 6–7 个 Uniform/reference group。Main 只能相邻移动，定向样本不能给自己的控制器投票。

历史日志显示，step21–50 主要把训练集中到 B0/B1；最终 accepted group 中只有约 `2.5%` 来自 RBS。因此前 50 步的快速增长主要来自：

> **持续在当前可学边界上制造 mixed group 和正向 task update，而不是大量恢复重放。**

训练后期的单位 sampled-token 正向 task update-energy 也证明 Frontier 确实选到了比 Uniform 更高信号的组：

| Step | Uniform task energy/token | Frontier task energy/token | Frontier / Uniform |
|---:|---:|---:|---:|
| 160 | 0.194 | 0.213 | 1.10× |
| 200 | 0.157 | 0.203 | 1.29× |
| 250 | 0.199 | 0.288 | 1.45× |
| 350 | 0.152 | 0.214 | 1.40× |

这说明 Frontier 的“高学习信号选择”是有效的。但高训练信号不等于 SR 必然单调上升：如果信用仍然只由整条轨迹最后成功/失败决定，高信号也可能伴随能力交换和长程误归因。

---

## 4. 平台期的实际证据与底层解释

### 4.1 评测侧现象

step100 → step150 出现了很典型的能力错位：

- SR：`45.19% → 44.70%`，下降 `0.49 pp`；
- OSR：`53.34% → 59.71%`，上升 `6.36 pp`；
- SPL：`39.23% → 34.79%`，下降 `4.44 pp`；
- 平均路径长度：`11.61 m → 16.29 m`，增加 `4.68 m`。

模型更经常到达过成功区域，但并没有稳定地把这些轨迹转化为最终成功，同时轨迹显著变长。这不是简单的“完全学不会”，而是：

> **导航过程中已经完成的正确局部决策，容易被后续绕路、错误转向或错误 STOP 连带判成整条失败。**

### 4.2 训练侧现象

Uniform/reference group 的单位 sampled-token 正向 task update-energy 随训练明显下降：

| Step | task update-energy/token |
|---:|---:|
| 100 | 0.241 |
| 120 | 0.243 |
| 140 | 0.214 |
| 160 | 0.194 |
| 200 | **0.157** |
| 250 | 0.199 |
| 300 | 0.191 |
| 350 | **0.152** |

因此平台的更精确描述是：

1. Frontier 仍能找到高于 Uniform 的训练信号；
2. 但原始终局 success GRPO 的可用 task 信号总体衰减；
3. 对长轨迹而言，整轨迹 advantage 无法区分“前半段正确、后半段失败”；
4. 已学到的新能力和历史能力发生 success→failure 交换，导致 aggregate SR 上升缓慢。

---

## 5. 正结果二：V9 在同起点、同预算下突破后期平台

### 5.1 严格对照设计

两条分支都从同一个 V6.1 `global_step_350` 完整状态继续，包括：

- model weights；
- optimizer、scheduler 与 extra state；
- dataloader 与 RNG；
- Moving Frontier 状态；
- AMR/RBS buffer；
- Route-CVaR memory。

两边均继续训练 50 步。V9 唯一新增的是有序结构里程碑 segment credit；reward、LR、PPO、batch/group、rollout、预算、Frontier 和 RBS 均保持不变。

### 5.2 核心结果

| 方法 | Step | SR ↑ | SPL ↑ | OSR ↑ | OSR−SR | 终点距离 ↓ | 路径长度 ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| 共同起点 V6 | 350 | 48.12% | 36.76% | 60.36% | 12.24 pp | 6.005 m | 15.909 m |
| 普通 V6 continuation | 400 | 47.47% | 36.59% | 61.99% | 14.52 pp | 5.687 m | 15.769 m |
| **Structural-Milestone V9** | 400 | **50.41%** | **42.27%** | 57.75% | **7.34 pp** | **5.629 m** | **12.698 m** |

V9 相对相同预算的普通 V6 continuation：

- SR：`+2.94 pp`；
- SPL：`+5.68 pp`；
- 平均路径缩短 `3.07 m`，约 `19.5%`；
- OSR−SR gap 缩小 `7.18 pp`；
- 终点距离再降低 `0.058 m`。

V9 的 OSR 较低，但 SR 和 SPL 同时更高。这说明它不是通过更多漫游来提高“曾经接近目标”的概率，而是把更少、更短的到达过程转化为更多最终成功。

### 5.3 逐 episode 配对结果

在同一 613 个 episode 上比较 V9 step400 与普通 V6 continuation step400：

| 项目 | 数值 |
|---|---:|
| V9 新获得成功 | 101 条 |
| V9 丢失成功 | 83 条 |
| 成败不变 | 429 条 |
| SR 配对净增益 | +2.94 pp |
| 50,000 次 paired bootstrap：提升概率 | 90.3% |
| 95% bootstrap CI | `[-1.31, +7.34] pp` |

点估计和多个效率指标都支持 V9，但 95% CI 仍跨 0。当前只能表述为“单 seed、固定 613 上的强正结果”，还不能表述为统计显著。

### 5.4 V9 的结构信用做法

训练 GT 路径只用于定义有序、可物理验证的阶段边界，不把专家动作放入 policy loss：

- 转向完成 `turn_completion`；
- 长直线推进 `straight_progress`；
- 进入 3 m 成功区域 `goal_entry`；
- 真正正确执行 STOP `correct_stop`。

同一 prompt 的 4 条当前策略分支只在相同 milestone index 上比较。至少两条分支完成同一 milestone 才产生 segment-relative advantage；单例只记录，不训练。最终 token advantage 为：

```text
A_final = A_task + A_segment
```

未完成的尾部不获得结构 credit，也不会因为“没到达某个 milestone”额外受罚。

### 5.5 机制日志证明结构目标确实进入了训练

V9 的 50 个 optimizer steps 共记录：

| 机制量 | 数值 |
|---|---:|
| 训练 group | 400 |
| 完成的 milestone segments | 3,901 |
| 可做组内相对比较的 segments | 1,118 |
| 获得结构 credit 的 actor tokens | 261,801 |
| 平均 actor-token 覆盖率 | 49.1% |
| partial-success rate | 25.8% |
| invalid rows | 0 |
| masked rows | 0 |

因此 V9 的提升不是“模块打开但没有真实参与”的假阳性；结构信号实际覆盖了约一半 actor token，并且 token 对齐没有出现 invalid/masked 异常。

---

## 6. RBS 的独立正证据

这组结果来自历史固定 unseen500，与当前 613 结果不能混表直接比较，但它是目前最干净的 RBS 因果证据。

从同一个 `39.6%` checkpoint、同样训练 50 步：

| 指标 | 普通 GRPO | RBS25 | RBS25 净变化 |
|---|---:|---:|---:|
| SR ↑ | 40.6% | **43.2%** | **+2.6 pp** |
| OSR ↑ | 41.6% | **44.0%** | **+2.4 pp** |
| 平均终点距离 ↓ | 6.554 m | **6.194 m** | **−0.360 m** |

RBS25 每个 batch 使用 6 个 normal group + 2 个 recoverable-best-state group。它满足三个关键不变量：

1. replay 后位置、旋转、距离、RGB、观察文本和模型历史上下文严格一致；
2. replay prefix 只用于恢复模型因果上下文，策略 loss mask 恒为 0；
3. GRPO 只优化恢复点之后由当前策略新生成的 suffix，不混入专家轨迹或 SFT loss。

限制：两组的最大采样预算和超参数相同，但条件 retry 次数不同，RBS 还增加了 replay 成本，因此不能声称真实 simulator actions、token FLOPs 或 wall time 完全相同。

---

## 7. 负结果带来的关键收敛

| 版本 | 结果 | 得到的结论 |
|---|---|---|
| 普通 V6：350→400 | 48.12% → 47.47% | 后期继续原 success-only 目标会退化 |
| Route-Bottleneck V7：350→400 | 48.12% → 47.80% | 只加强历史 route 保护不足以突破平台 |
| 投影式 V12：0→50 | 37.68% → 39.64% | 从前期持续加入结构目标/投影，没有继承 V6 的快速获取 |
| Structural-Milestone V9：350→400 | 48.12% → **50.41%** | 结构信用在 task 信号衰减后的后期有效 |

因此当前最可靠的判断不是“永远使用结构梯度”或“永远只用 task 梯度”，而是：

> **前期保留 V6 的高效 task 获取；当正常 task update-energy 明显衰减时，再连续加入 V9 的局部结构信用。**

旧的聚合梯度投影不再作为主方法：它不能可靠表示历史行为损失，而且过早投影可能压掉本来有效的新能力获取方向。

---

## 8. 当前正在验证：Task-Signal-Deficit V14

V14 的目标是把“V6 前期快”和“V9 后期高”统一为一个自动机制，而不是手工指定 step100、150 或 350 切换。

### 8.1 自动控制信号

只使用最近 50 步 Uniform/reference initial group 的真实 task advantage，计算：

```text
eta_task = sum(success_positive_advantage^2) / sum(sampled_policy_tokens)
```

第一个完整高信号窗口形成在线 anchor。只有当当前 task energy 在 80% 置信度下持续低于 anchor，才启用结构补偿。

### 8.2 连续补偿强度

```text
structural_scale = sqrt(max(0, 1 - (eta_current / eta_anchor)^2))
```

- task 信号充足：`scale = 0`，完全保持 V6 获取路径；
- task 信号开始衰减：逐渐加入 V9 milestone advantage；
- task 信号恢复：连续满足恢复证据后自动关闭结构补偿；
- task advantage 始终完整保留，不被结构目标缩小或投影掉。

### 8.3 防止控制器自我强化

- Main/Probe 定向组不能给 task-energy 控制器投票；
- Frontier 仍只依据原始 task signal 选数据；
- structural credit 不能提高自身被采样的概率；
- 不读取 613 验证结果，不存在 validation feedback leakage；
- 不做 gradient snapshot、第二次 backward、cosine gate 或参数投影。

### 8.4 当前运行状态

截至本文生成时：

- 6-step GPU smoke 已通过；
- 正式 350-step 任务已启动；
- 正式训练已完成前 6 步，尚未到第一个 step50 评测点；
- `adaptive structural scale = 0`；
- `effective structural lambda = 0`；
- `applied structural actor tokens = 0`。

这说明前期硬门禁生效：V14 当前没有提前用结构目标干扰 V6 的 acquisition 阶段。V14 尚无正式性能结果，不能把 smoke 状态写成算法提升。

---

## 9. 当前可以与不可以声称的内容

### 可以声称

1. Moving-Anchor V6 在固定官方 613 上具有明显的前期训练效率：50 步 SR `+6.69 pp`。
2. 严格 replay 与 prefix loss masking 的 RBS25 在历史匹配 unseen500 实验中相对普通 GRPO 提高 `+2.6 pp SR`。
3. 从同一 V6 step350 完整状态继续相同 50 步，V9 相对普通 continuation 提高 `+2.94 pp SR` 和 `+5.68 pp SPL`。
4. 日志同时证明后期 task energy 衰减、Frontier 高信号、结构 credit 真正进入 actor token，形成了连贯的机制证据链。

### 暂时不能声称

1. 不能声称已达到统计显著：当前主结果仍是单 seed，paired 95% CI 跨 0。
2. 不能仅凭 613 条代理集声称完整 1839 或测试服务器上的最终 SOTA。
3. 不能把 V9 step400 与官方 RL350 的差值写成严格同预算增益；两者训练步数不同。
4. 不能声称已证明跨基座、跨数据集鲁棒性；还需要其他 VLM 基座和至少 3 个 seed。
5. V14 当前只是通过工程门禁并开始训练，尚未产生正式效果结论。

---

## 10. 下一步最关键的实验

1. 完成 V14 的 350-step 曲线，重点检查它是否同时满足：
   - step50 接近 V6 的快速增长；
   - step100–250 不再长时间平台；
   - 后期超过 V9 的 `50.41%`；
   - SPL 与 OSR−SR gap 不恶化。
2. 对 V6、V9/V14 补至少 3 个 seed，并进行逐 episode paired bootstrap。
3. 只对最优 checkpoint 运行完整 1839 条官方评测，避免用代理集重复调参。
4. 在主基座结论稳定后，再补同系列更大基座和另一种 VLM 架构，验证方法是否迁移。

---

## 11. 关键结果与日志位置

### V6 曲线与 checkpoint

```text
/userdata/chenkq/rae_vln/logs/activevln_moving_anchor_v6/
activevln_moving_anchor_v6_1_sft_seed2026_step350_official613_20260816_moving_anchor_v6_1
```

```text
/userdata/chenkq/rae_vln/eval_results/
activevln_moving_anchor_v6_1_sft_seed2026_step350_official613_20260816_moving_anchor_v6_1
```

### V9 最佳结果

```text
/userdata/chenkq/rae_vln/logs/activevln_structural_milestone_v9/
activevln_structural_milestone_v9_from350_seed2026_step400_official613_20260825_structural_milestone_v9_from350
```

```text
/userdata/chenkq/rae_vln/eval_results/
activevln_structural_milestone_v9_from350_seed2026_step400_official613_20260825_structural_milestone_v9_from350/step400/metrics.json
```

### 当前 V14

```text
/userdata/chenkq/rae_vln/logs/activevln_task_signal_deficit_v14/
activevln_task_signal_deficit_v14_sft_seed2026_step350_official613_20260827_task_signal_deficit_v14
```

### 历史 RBS25 匹配结果

```text
/userdata/chenkq/rae_vln/code/VLN/ActiveVLN/RECENT_EXPERIMENT_SUMMARY_20260717.md
```

## 12. 最简总结

当前工作已经不再只是一个 RBS trick，而是形成了三个相互衔接的层次：

```text
Moving Frontier：把训练预算集中到当前可学能力边界
        ↓
Recoverable-State Branching：从模型自己的可恢复失败状态高效学习
        ↓
Structural Milestone Credit：在终局 task 信号衰减时保留局部正确决策
```

现有数据分别支持“前期快”和“后期突破平台”。V14 正在验证的核心命题是：

> **能否仅依据训练侧 task 信息衰减，自动在快速能力获取与结构信用补偿之间连续切换，从而得到一条既快、又高、且不依赖手工 step 阈值的完整 350-step 训练曲线。**

---

## 13. 给后续 GPT 的完整问题定义

### 13.1 研究目标不是单纯“继续堆模块”

当前研究试图解决 ActiveVLN success-only GRPO 中两个相互耦合的问题：

1. **训练信息效率不足**：随机抽到的 group 容易是 0/4 或 4/4，二值 success 的组内相对信号很少；完整失败轨迹中已经走对的前半段也无法被有效利用。
2. **长程能力交换与信用误归因**：新训练能够学会一批 episode，但同时让另一批原来成功的 episode 失败，特别是多阶段转向、地标序列、多房间切换和隐式终点轨迹。

希望得到的最终范式是：

```text
高效选择当前可学问题
        +
利用模型自己的可恢复失败状态
        +
在终局信号不足时给局部正确行为信用
        +
不因保护旧能力而压掉新能力学习
```

也就是说，最终目标不是让每个 optimizer step 的训练 SR 都高，而是在固定 simulator/model 预算下：

- 提高产生有效相对梯度的概率；
- 缩短信号到动作的信用链；
- 减少 success→failure 交换；
- 同时提高最终 SR 和 SPL；
- 所有开关只依据训练侧信息，不读取 val_unseen 指标。

### 13.2 当前最核心的科学假设

可以把当前假设写成三层：

#### 假设 H1：能力边界采样提高早期信息密度

对于当前策略成功率适中的 episode，4 条 rollout 更容易形成 1/4、2/4 或 3/4 mixed group，从而产生 task-relative advantage。持续采样相邻能力边界能够使有限 batch 中的有效 task signal 增多。

V6 的 step0→50 `+6.69 pp` 和 Frontier/Uniform task energy ratio 为这一假设提供了正证据。

#### 假设 H2：可恢复状态能够降低学习成本

一个完整失败轨迹可能先走到较好状态，随后跑偏。严格重放模型自己的 prefix，从该状态重新生成当前策略 suffix，可在不引入专家动作的情况下缩短信号链。

RBS25 相对普通 GRPO `+2.6 pp SR` 为这一假设提供了严格匹配的正证据。

#### 假设 H3：终局 task 信号衰减后，需要局部结构信用

当模型已经能完成许多局部步骤但最终 success 不稳定时，整轨迹二值 advantage 会把早期正确动作与后期错误绑在一起。按物理有序 milestone 做同组 segment-relative comparison，可以保留局部正确行为，又不需要专家 action imitation。

V9 相对普通 continuation `+2.94 pp SR / +5.68 pp SPL` 为这一假设提供了同起点、同预算正证据。

V14 正在检验的联合假设是：

> H3 不应该从 step0 固定启用；应当由 H1 对应的真实 task update-energy 是否衰减来连续控制。

---

## 14. 算法演化与每次实验真正说明了什么

### 14.1 固定 60/20 + 一次 retry：先建立强普通 GRPO baseline

早期固定 unseen500 实验中，论文式训练配置在 step50 为 `37.0% SR`，step100 降到 `33.6%`。改成固定 `60 actions / 20 turns`，并把零成功 group 的 retry 限制为一次后：

```text
step50  = 37.0%
step100 = 39.6%
```

这 `39.6%` 不是 RBS 结果，而是一个更稳定的普通 GRPO baseline。其意义是：

- 固定训练后缀预算减少长时间无效游走；
- 缩短信号信用链；
- 一次 retry 避免大量反复采样改变计算分布；
- 验证仍允许 120 actions / 40 turns，所以 39.6% 不是靠缩短评测上限得到。

不能把 `39.6−33.6=6.0 pp` 全部归因于 RBS。

### 14.2 离线 RBS25：证明恢复分支本身有价值

随后从同一个 39.6% checkpoint 做了普通 GRPO 与 RBS25 的配对实验。唯一核心变量是每 batch 是否有 2/8 group 从严格 recoverable state 开始。

```text
普通 GRPO +50 = 40.6%
RBS25    +50 = 43.2%
净增益        = +2.6 pp
```

这是 RBS 目前最干净的因果结果。后来的 Online-RBS 350-step 曲线包含采样、调度和训练阶段变化，不能取代这条配对证据。

### 14.3 Online RBS / Dual Frontier：证明“状态少”和“绝对高信号”并非完整答案

Online RBS 中，从正常失败轨迹产生候选的比例约 13%，不是先前离线测试直觉中的 25%。状态数量不是唯一瓶颈：

- prefix 过长会增加 replay 与上下文 token 成本；
- replay 后剩余动作预算过少，会让恢复分支即使更接近目标也难以成功；
- 过难的 0/4 状态立即重放，通常仍是 0/4；
- 过易的 3/4、4/4 恢复组不一定值得占昂贵 RBS 槽位；
- 仅按绝对 advantage energy 选 intervention，会混入 episode/scene/训练阶段的选择偏差。

因此形成了“成熟后再恢复”“状态最多受限回收一次”“成本必须含 replay prefix”的认识。

### 14.4 固定 6+2 Frontier/PAC：发现固定干预配额会伤害原分布

PAC-v1 使用固定：

```text
6 Uniform + 1 Progress + 1 Completion/Regression
```

从官方 RL350 model-only checkpoint 继续时，613 SR 从 `48.78%` 降至 step50 的 `47.31%`、step100 的 `47.15%`。同时 Anchor loss 只占 PG loss 的极小部分，不能把全部下降归因于 PAC gradient。

这次主要否定的是：

- 固定两个 intervention 槽一定优于 Uniform；
- 绝对 `A²/token` 高就等于 intervention 对泛化有正增量；
- Completion/STOP 是当时最主要瓶颈。

真实退化更多发生在上游 route，而非只有 STOP。

### 14.5 Moving-Anchor V6：恢复持续 Frontier 压力并加上 reference-only 移动

V5 的保守 gate 可能把全部 directed slot 关闭，使方法退化为近似 Uniform。V6 修正为：

- 前 20 步完全 Uniform；
- step21 后 Main 永不完全关闭；
- Probe 只有在相邻更难桶有足够 reference-side learnability 时启用；
- Main/Probe 定向样本不能参与自己的转移判定；
- Main 每次只能移动一个相邻桶；
- 保留 Navigation AMR/RBS；
- 用 Route-CVaR 行为锚点尝试保护历史成功 route。

V6 恢复了最强的前期速度，但 step100–250 仍平台，证明单纯选更多高信号 group 无法解决信用误归因。

### 14.6 Route-Bottleneck V7：只保护历史路线仍不足

V7 从同一个 V6 step350 继续 50 步，得到 `47.80% SR`，低于起点 `48.12%`。这说明只做历史行为似然保护并不能制造新的局部学习信号。

Route anchor 解决的是跨窗口漂移；它无法回答当前失败轨迹中哪些早期动作其实是正确的。

### 14.7 Structural-Milestone V9：第一次在后期同时提高 SR 和 SPL

V9 直接解决当前轨迹内部的 credit assignment：终局失败不再自动把所有已完成的结构段都视为同等错误。它不做第二次 backward，也不投影参数梯度，只是在同一次 actor loss 中加入 segment-relative advantage。

V9 是迄今后期最强正结果：`48.12% → 50.41% SR`，同时 SPL `36.76% → 42.27%`。

### 14.8 V10/V11/V12：证明“从前期强制结构化”会损失快速获取

代表性负结果：

- V10 step0 `38.17%` → step50 `39.15%`；
- V12 step0 `37.68%` → step50 `39.64%`；
- 对比 V6 step0 `36.54%` → step50 `43.23%`。

V12 前 73 步中约 69 步结构目标活跃，31 步执行冲突投影；平均投影系数约 `0.0072`。因此不能简单说“只是投影太强”，更直接的问题是：

> 结构目标在 task signal 尚充足的早期持续参与，改变了 V6 原本高效的 acquisition dynamics。

这也是当前版本彻底移除参数级梯度投影的原因。

### 14.9 V13：阶段思想正确，但基于 K 组成的触发过晚

V13 试图先完全运行 V6，再在 group 从 acquisition-dominated 变成 mature-dominated 时切到 V9。历史回放表明该规则约到 step330 才触发，但 V6 的主平台实际从 step100 附近已开始。

因此 V13 没有继续正式跑完，不能把它作为结果。它暴露的错误是：

- `K=3/4、4/4` 增多不是唯一的平台指标；
- group composition 不等价于真实 task gradient 是否枯竭；
- 控制信号必须更贴近实际进入 actor 的 task advantage。

### 14.10 V14：用真实 task update-energy 代替手工阶段与 K 阈值

V14 保留 V6 acquisition 与 V9 refinement，但用真实成功正优势能量控制结构强度。它不手写固定启用 step，也不依赖验证 SR。

这是当前代码和实验主线。

---

## 15. V6 的完整技术细节

### 15.1 长度桶与边界移动

训练 episode 按 raw GT action length 划分 B0–B4。桶的作用不是把“长=难”当成绝对真理，而是提供稳定、可解释、低维的分层条件。

V6 每 10 步使用最近 50 步的 Uniform/reference initial groups 更新控制器：

- Main 初始为 B1；
- Main 每次最多向相邻桶移动一档；
- harder candidate 必须有足够 mixed group、失败率不过高、并达到 Main 的最低双资源效率比例；
- promotion 连续满足两个窗口；
- rollback 连续满足三个窗口；
- cooldown 为 10 步；
- Probe 只探测 Main 的相邻更难桶。

实际 batch 结构为：

```text
warmup：8 Uniform
之后：7 Uniform + 1 Main
或：  6 Uniform + 1 Main + 1 Probe
```

### 15.2 为什么定向组不能给控制器投票

如果 Main/Probe 自己产生的数据直接缩小自身置信区间、决定自己是否继续被选，会产生反馈环：

```text
被选得多 → 统计更多 → 看起来更可靠 → 继续被选得多
```

因此 V6/V14 的阶段与移动控制只读 Uniform/reference initial group；directed group 可以训练 actor、可以被记录，但不能控制自己的采样概率。

### 15.3 能量指标的正确含义

当前日志中的成功正优势平方：

```text
E_positive = sum(mask * success_branch * relu(A_task)^2)
```

除以 sampled policy token 后，是一个 **positive update-energy proxy**，不是“真实泛化进步”。它可用于测量当前 batch 给 actor 的正向任务更新强度，但不能单独证明 unseen SR 会提高。

V6 的后期结果已经说明：Frontier/Uniform energy ratio 可以高于 1，而 SR 仍可能平台。这一事实必须保留，不能让后续算法再次把绝对能量当成 validation improvement。

### 15.4 Route-CVaR 的作用与边界

V6 会从成功的 normal current-policy route 保存 scene-diverse anchors，保护最差 20% action-token 的成功行为似然漂移。它的目标是跨窗口减少历史成功行为被冲掉。

但 Route-CVaR 不能替代 V9：

- 它只看已经保存的成功 route；
- 它不知道当前失败轨迹哪些中间段是正确的；
- 4/4 成熟行为可以被保护，但新的局部能力仍需要学习信号；
- 固定或过强的行为约束还可能抑制必要策略更新。

---

## 16. RBS / AMR 的完整技术边界

### 16.1 Recoverable state 的来源

候选只来自模型自己的 normal failure rollout，不来自专家轨迹。典型候选表示：

```text
起点 → 当前/历史 policy 自己走到较好位置 → 后续跑偏 → 最终失败
```

best state 必须位于完整、非终止的模型 turn boundary，并有足够剩余动作预算。

### 16.2 replay 一致性

恢复时校验：

- position 与 rotation；
- distance-to-goal、path length、nDTW；
- RGB hash；
- model observation hash；
- assistant response；
- action grouping；
- 完整历史动作与模型因果上下文。

任何 mismatch 都 fail closed，不能静默训练。

### 16.3 prefix loss mask

```text
episode start
  → old-policy replay prefix        actor mask = 0
  → exact recoverable state
  → current-policy sampled suffix   actor mask = 1
```

prefix 保留是为了让物理状态与模型历史完全对应；mask 为 0 是为了避免把旧 policy 动作当作当前策略行为做隐式 SFT/off-policy imitation。

### 16.4 AMR 成熟与受限回收

在线 0/4 候选不立即无限重放。更合理的生命周期是：

```text
fresh 0/4 state
→ 等待策略成熟
→ 第一次恢复
→ 若仍0/4，冷却后最多再尝试一次
→ 仍不可恢复则退休
```

恢复状态的价值应同时考虑：

- 当前分支是否形成 1/4 或 2/4；
- 成功正优势能量；
- prefix replay simulator 成本；
- prefix context token；
- suffix sampled token；
- discarded retry 成本。

不能只用“至少一条成功”作为高价值标准，因为 3/4、4/4 虽然成功多，却未必值得昂贵恢复成本。

---

## 17. Structural-Milestone V9 的完整技术细节

### 17.1 它解决的是当前轨迹内部的时间信用

普通 success GRPO 对同一条 rollout 使用整轨迹相对 advantage。若最后失败，较早发生的正确转向、走廊推进或进入正确房间可能一起收到失败方向更新。

V9 额外建立局部有序事件，使“完成到第几个结构阶段”可以在同一 group 的 4 条当前策略分支之间比较。

### 17.2 milestone 规划

训练 GT locations 按 0.25 m 弧长重采样：

- 前后 0.75 m 平滑方向变化达到 35°：生成 `turn_completion`；
- 结构点间隔过长：插入 `straight_progress`；
- 进入 Habitat 3 m success region：`goal_entry`；
- 模型真实执行成功 STOP：`correct_stop`。

相邻事件至少间隔 1.5 m，结构空白超过 4 m 才插 straight fallback，避免密集重复奖励。

### 17.3 在线物理验证

MilestoneTracker 只能按计划顺序推进；最终使用 Habitat geodesic distance 验证，而不是只用欧氏距离。

RBS replay 会恢复 tracker cursor，但 prefix 已完成的 milestone 不重复发 credit。

### 17.4 token 对齐

每次 VLM 决策从权威 `action_mask/loss_mask` 的连续 actor-token span 中精确定位。以下 token 永不获得结构 credit：

- prompt；
- observation；
- padding；
- replay prefix；
- 非当前动作 token。

如果事件找不到对应 actor span，训练应报错而不是猜测。

### 17.5 segment-relative advantage

对于 milestone `k`：

```text
segment_reward(turn) = gamma^(distance_to_milestone_turn), gamma=0.95
branch_segment_mean = sum(segment_reward) / segment_turns
baseline_k = mean(branch_segment_mean over branches completing k)
A_segment = branch_segment_mean - baseline_k
A_final = A_task + lambda * A_segment
```

至少两条当前策略分支完成同一 milestone 才训练，保证是组内相对信号。unfinished tail 的结构 advantage 为 0。

V9 使用 `lambda=1`，并有 RMS 安全上限；这一设置只在后期 350→400 获得正验证，不能无条件从 step0 使用。

### 17.6 它不是什么

V9 不是：

- expert action SFT；
- dense distance reward；
- 每个未完成 milestone 的负惩罚；
- 使用验证集选择每步 credit；
- 参数梯度投影；
- 给 replay prefix 反传。

---

## 18. V14 控制器的精确定义

### 18.1 输入统计

只使用最新 50 步 normal Uniform/reference initial groups。对每个 group 记录：

- 当前策略 4 条分支；
- task success K；
- 真实 actor action mask；
- sampled policy tokens；
- 成功分支正 task advantage 平方和。

窗口 task efficiency：

```text
eta_task = Σ success-positive A_task² / Σ sampled_policy_tokens
```

计算使用真实 per-group row；directed Main/Probe、retry、AMR/RBS 不参与 phase vote。

### 18.2 在线 anchor

第一个完整且高可靠窗口建立 `eta_anchor`。后续只有新窗口在置信意义上更好，才允许 anchor 上移；不能因单个高噪声 step 随意刷新。

这样 anchor 表示当前 run 自己曾经达到的高效 task-learning 状态，不需要从旧 V6 日志写死一个数。

### 18.3 衰减证据累积

对每个受控窗口计算 task energy 低于 anchor 的 bootstrap 概率 `p_decline`。当其超过现有 0.8 置信门限时，不是立即硬切换，而是累积：

```text
decline_mass += max(0, 2*p_decline - 1)
```

矛盾证据会清零。累计质量达到已有 `promotion_windows=2` 后才激活结构补偿。这能拒绝 step60–80 一类短暂波动。

恢复时同理累计 recovery mass；连续达到已有 `rollback_windows=3` 后关闭结构补偿并更新 anchor。

### 18.4 连续 scale

```text
ratio = eta_current / eta_anchor
scale = sqrt(max(0, 1 - ratio²))
A_final = A_task + scale * A_milestone_v9
```

性质：

- `eta_current >= eta_anchor`：scale 为 0；
- 轻微衰减：只加入小幅结构 credit；
- task signal 大幅衰减：逐渐接近完整 V9；
- task advantage 不乘缩放，始终完整保留。

### 18.5 为什么不做梯度投影

过去尝试的聚合梯度投影有三个问题：

1. 当前 batch aggregate gradient 不能代表已经不再出现的历史成功能力；
2. 4/4 组在 success-only GRPO 下可能近似零梯度，无法成为可靠保护方向；
3. 前期 task gradient 本身是 V6 快速增长的来源，投影可能删除真正需要的新能力方向。

V14 的结构信用与 task advantage 在同一 backward 中相加，不做：

- gradient snapshot；
- 第二次 backward；
- cosine gate；
- PCGrad/GEM parameter projection。

### 18.6 必须观察的 V14 机制量

后续 GPT 分析 V14 时不能只看 SR，应同时读取：

```text
structural_phase/reference_group_count
structural_phase/evidence_ready
structural_phase/active
structural_phase/structural_scale
structural_milestone/effective_lambda
structural_milestone/applied_actor_tokens
structural_milestone/task_positive_energy
structural_milestone/segment_positive_energy
length_frontier/task_expand_per_sampled_token
length_frontier/frontier_to_uniform_ratio
```

需要回答：

1. 第一个 task-energy anchor 何时建立；
2. task efficiency 从何时开始有置信下降；
3. controller 是否在约 step100–200 而非 step330 才激活；
4. scale 是否连续增长而非突然饱和；
5. structural token 是否只在 active 后真正进入 actor；
6. 激活后 SR/SPL 是否改善，同时不破坏 early V6 curve。

---

## 19. 评测协议中最容易犯的错误

### 19.1 不同 500/613/1839 不能直接混表

历史实验使用过：

- 固定 seed2026 unseen500；
- 临时固定 500；
- 分层固定 613；
- 完整 1839。

不同集合难度不同，不能把某次 500 的 43.2% 和另一次 613 的 43.23% 当成同一条曲线，也不能用固定 500 直接外推 full1839。

### 19.2 同一权重也可能因采样协议得到不同数值

评测 temperature 为 0.2，不是 greedy。并发 chunks、vLLM seed、请求顺序、是否逐 episode 派生固定 seed 都可能改变 action sampling。

例如旧 full1839 日志重算的官方 RL350 固定 613 交集约为 `51.39%`，而后来按固定 per-episode seed 重新独立评测该权重得到 `48.78%`。这两个数字来自不同随机采样实现，不能混成严格模型差异。

当前开发比较必须只使用：

```text
同一613 IDs
同一eval_vlnce.py
同一temperature/top-p/max turns
同一chunks
同一per-episode seed规则
```

### 19.3 官方 full 结果与开发代理的边界

已有旧日志统计中：

| 权重 | full1839 SR | 同一日志抽出的 613 SR |
|---|---:|---:|
| official RL350 | 50.41% | 51.39% |
| old ours step300 | 42.90% | 42.25% |
| progressive-v3.1 step350 | 47.63% | 46.98% |

这说明分层 613 对不同权重相对 full 的误差约在 1 pp 内，但它仍只是 proxy。最终主模型需要 full1839 复核。

### 19.4 “官方最好结果”必须说明本地复现协议

不要把论文表格的官方数字、作者发布权重的本地随机评测、固定代理集结果混为一个 baseline。文档中应明确：

- 权重来源；
- 是否 model-only；
- 评测 episode 集合；
- sampling seed；
- training step 与额外 continuation budget。

---

## 20. 公平性与统计边界

### 20.1 最强的同预算结论

当前最强的同预算比较是：

```text
V6 step350 完整状态
├─ 普通V6继续50步 → 47.47 SR
└─ V9继续50步     → 50.41 SR
```

这隔离了后期 structural milestone credit 的作用，比“V9 step400 vs 官方 RL350”更适合作为算法主证据。

### 20.2 RBS 公平性的准确说法

RBS25 与普通组具有相同：

- 起始权重；
- optimizer 初始化；
- seed 与数据顺序；
- batch/group 大小；
- 每组最大策略采样轮数；
- suffix budget；
- reward 与 PPO；
- GPU 数和验证集。

但实际 retry、replay simulator actions、context token 和 wall time不同。因此应写“same configured budget cap / matched hyperparameters”，不能写“actual FLOPs 完全相同”。

### 20.3 当前统计强度

V9 vs V6 continuation 的逐 episode paired bootstrap：

```text
delta SR              +2.94 pp
probability positive  90.3%
95% CI                [-1.31, +7.34] pp
```

当前结果方向明确但 95% CI 跨 0。后续至少需要 3 seeds；更理想的是按 episode 与 seed 做层次 bootstrap，而非只在单 seed 内重采 episode。

---

## 21. 当前代码与状态恢复要求

### 21.1 关键实现文件

| 模块 | 文件 |
|---|---|
| Moving Frontier / task-energy controller | `tools/rbs/length_frontier.py` |
| Structural milestone advantage | `verl/trainer/ppo/structural_milestone.py` |
| Trainer 集成与 phase scale | `verl/trainer/ppo/ray_trainer.py` |
| RBS/AMR rollout 与 metadata | `verl/workers/agent/parallel_env_vlnce.py` |
| replay prefix mask | `verl/workers/agent/rbs_mask.py` |
| 严格物理 replay | `vlnce_server/replay.py`、`vlnce_server/env.py` |
| milestone 物理 tracker | `vlnce_server/utils/structural_milestones.py` |
| V14 启动入口 | `scripts/run_activevln_task_signal_deficit_v14_350_controller.sh` |
| 公共训练入口 | `scripts/run_activevln_counterfactual_rbs_grpo.sh` |
| 350-step controller | `scripts/run_activevln_counterfactual_rbs350_controller.sh` |
| 主训练配置 | `examples/vlnce/train_vlnce_official_2gpu_h800.yaml` |

### 21.2 checkpoint 必须包含什么

为了能严格继续训练，不能只保存 Hugging Face model weights。至少需要：

- 两个 rank 的 actor model state；
- optimizer；
- scheduler / extra state；
- global optimizer step；
- dataloader 与 RNG；
- Length Frontier controller；
- AMR fresh/recycled buffer；
- PAC/Route anchor memory（若启用）；
- phase/task-energy anchor、累计 decline/recovery mass；
- method state 与 rollout evidence logs。

V9 的 step350→400 对照之所以可信，是因为它从 V6 step350 完整状态恢复，而不是只加载 HF 权重并重置 optimizer。

### 21.3 当前 V14 日志

正式运行目录：

```text
/userdata/chenkq/rae_vln/logs/activevln_task_signal_deficit_v14/
activevln_task_signal_deficit_v14_sft_seed2026_step350_official613_20260827_task_signal_deficit_v14
```

重点文件：

```text
train_step0_to50.log
checkpoints/rollout.jsonl
checkpoints/length_frontier.jsonl
checkpoints/structural_milestone_evidence.jsonl
checkpoints/pac_mechanism.jsonl
checkpoints/best_official500.json
run_manifest.txt
controller_state.txt
```

`best_official500.json` 的名字是历史兼容命名，V14 实际评测规模是 613；必须读取其中 `metrics.episodes` 确认，不能被文件名误导。

---

## 22. 已知的易退化轨迹类型与解释边界

历史逐 episode 分析中，最典型的易退化轨迹包括：

| 类型 | 典型语言结构 | 为什么对终局 GRPO 脆弱 |
|---|---|---|
| 多分岔路线 | “左转→经过地标→右转进房间→再左转→门口停” | 任一中后段分岔错误都会把前面正确转向一起归为失败 |
| 地标序列 | “到脚凳→床→衣柜→玻璃门” | 需要记住已完成 clause，视觉相似地标会导致顺序状态漂移 |
| 多房间切换 | “离开浴室→走廊→厨房→另一房间” | 门口与走廊局部观测相似，错误一次会进入不同拓扑分支 |
| 隐式终点 | “在床和衣柜附近结束/在门口等待” | 没有明确 STOP 单词，需要联合空间关系、子句完成度和历史判断 |

这些类型与 VLN 的闭环、部分可观测和长程历史依赖一致，也与 V9 的结构段设计高度对应。但目前它们主要是逐轨迹描述性证据，不应写成已完成大样本因果统计。

后续可对同一 613 的 gained/lost episodes 做：

- instruction clause 数；
- turn/door/room-transition 词数量；
- landmark 序列长度；
- GT path turns；
- geodesic length；
- hidden-stop / explicit-stop；
- scene 与起始距离；
- paired logistic regression 或分层 bootstrap。

这样才能把“V9 为什么有效”从机制推断升级为类别级统计证据。

---

## 23. 后续 GPT 不应重复建议的无效方向

除非有新证据，不要直接建议：

1. **从 step0 固定开启完整 V9 structural lambda。**V10/V12 已说明会损失 V6 早期速度。
2. **恢复旧聚合梯度投影。**它无法代表 4/4 历史能力，并可能投掉有效 acquisition gradient。
3. **固定每步 6+2 intervention。**PAC/Frontier 负结果表明固定干预槽可能改变原分布并伤害 SR。
4. **只按绝对 `A²/token` 选样本。**高 update energy 不等于高 unseen uplift。
5. **把 Completion/STOP 当成唯一问题。**平台期同时包含上游 route 决策与多阶段信用错误。
6. **立即重放所有 0/4。**当前模型不会因为重新起采就自动具备恢复能力，应有 maturity delay 与有界回收。
7. **让 directed group 控制自己的采样概率。**会产生自我强化选择偏差。
8. **用固定 500 或 613 在线控制训练。**这是验证泄漏；控制器只能读训练 rollout。
9. **只看训练 rollout SR 判断泛化。**训练 SR 上升曾与 unseen SR 下降同时发生。
10. **把不同 seed/chunks/episode 集合的评测直接比较。**temperature 0.2 下结果会因采样顺序改变。

---

## 24. 建议后续 GPT 优先回答的问题

收到本文后，下一步分析应按下面顺序进行：

### 第一优先级：V14 是否继承 V6 前期曲线

在 step50 评测后比较：

```text
V6 step50：SR 43.23 / SPL 39.86 / OSR 46.66
V14 step50：待填
```

同时确认 step1–50 structural scale 始终为 0 或只在有充分衰减证据后出现；若过早非零，先检查 controller，而不是调 LR/reward。

### 第二优先级：V14 是否在真实平台前后激活

理想激活区间应由数据决定，但基于 V6 历史 task energy，约 step100–200 应开始出现持续衰减证据。若直到 300+ 才激活，说明控制器仍然过迟；若 50 前激活，说明 anchor/置信累积过敏。

### 第三优先级：激活后是否改善 SR/SPL 而非只提高结构能量

必须联合比较：

- step100/150/200/250 SR；
- SPL；
- OSR−SR gap；
- path length；
- task energy 与 scale；
- segment comparable count；
- gained/lost episode。

不能因为 structure token 多或 segment energy 高就认定成功。

### 第四优先级：完成多 seed 与 full1839

只有 V14 单 seed 曲线达到预期后，才补多 seed 和完整集；不要在单 seed 主机制尚未成立时继续增加第三、第四个控制器。

---

## 25. 可直接交给下一位 GPT 的一句话上下文

> 我们在 ActiveVLN/Qwen2.5-VL-3B 的 R2R 训练上已经分别验证：Moving-Anchor Frontier 能让 SFT→step50 的固定官方613 SR 从36.54%快速升到43.23%；严格 RBS25 在历史 matched unseen500 上相对普通GRPO有+2.6 pp；而从同一V6 step350完整状态继续50步，Structural-Milestone V9把SR从48.12%升到50.41%，普通V6 continuation反而降到47.47%。失败实验表明结构目标或梯度投影从step0持续介入会失去前期速度，固定6+2 intervention和绝对高能量选样也不可靠。当前V14保留完整V6 task advantage，只用最近50步Uniform/reference group的真实成功正优势能量检测task信号衰减，并以连续scale逐渐加入原V9 segment advantage；不读验证集、不做参数梯度投影、directed group不能给控制器投票。请先依据V14每50步官方613结果与task-energy/scale日志验证它是否同时继承早期速度和突破100–250平台，再讨论新模块。
