# ActiveVLN Online RBS-GRPO 350-step 最终实验报告

> 更新时间：2026-07-23  
> 实验：`activevln_online_rbs_sft_seed2026_step350_unseen500_20260721_buffer_v1`  
> 本报告记录已经实际完成的运行结果，不是后续实验计划。

## 1. 结论摘要

本次实验从 ActiveVLN 的 R2R SFT 权重出发，完成了逻辑上的 350-step Online Recoverable Best-State Branch GRPO，并每 50 step 在固定的 500 条 R2R `val_unseen` 上进行确定性验证。

核心结果：

- 最优 checkpoint 出现在 **step 300**：
  - SR：**48.2%**，即 `241 / 500`
  - OSR：**49.2%**，即 `246 / 500`
  - 平均终点距离：**5.486 m**
  - 平均轨迹长度：**58.860**
- step 350 最终验证：
  - SR：**47.4%**，即 `237 / 500`
  - OSR：**48.0%**，即 `240 / 500`
  - 平均终点距离：**5.788 m**
  - 平均轨迹长度：**51.552**
- step 350 相对 step 300 的 SR 下降 `0.8 pp`，对应固定 500 条中的 **4 条成功轨迹**。
- `save_best_only=true` 正常生效，较差的 step 350 没有覆盖最优权重；最终只保留 step 300。
- 两段正式日志中没有发现 CUDA OOM、Traceback 或 RuntimeError。
- 训练结束后，本实验的训练、Ray、Habitat 和状态监控进程均已退出，GPU 0–3 已释放。

最重要的结论边界：

1. 当前可以确认该 Online RBS 训练在固定 unseen500 上将 SR 提升到 48.2%，并在 step 300 左右进入平台期。
2. 当前**不能**把 `48.2%` 与论文完整 R2R Val-Unseen 的 `50.1%` 当作完全相同口径的直接输赢。
3. 当前没有一条从相同 SFT、使用相同固定预算配置、同样跑满 350 step 的 Online-RBS-off baseline，因此本次 350-step 曲线本身不能单独给出 Online RBS 的严格因果增益。
4. 现有最干净的 RBS 因果证据仍是之前从同一个 39.6% 权重出发的匹配实验：RBS25 `43.2%` 对普通 GRPO `40.6%`，净增益 `+2.6 pp`。

## 2. 实验目标

本次运行测试的是端到端 Online RBS：

```text
ActiveVLN SFT
  -> 普通起点采样 n=4
  -> 从失败 rollout 在线挖掘 recoverable-best state
  -> 将候选放入短期 replay buffer
  -> 用一部分 zero-success group 的唯一 retry 做 RBS replay
  -> 仅对 replay 后新采样 suffix 计算 GRPO policy loss
```

它不是：

- 从 39.6%、40.6% 或 43.2% 权重继续的分阶段实验；
- 使用以前离线挖出的几百个 RBS 状态；
- SFT、DAgger 或专家 fallback；
- 给 RBS 额外增加第三轮 rollout；
- 将 replay prefix 当成当前策略动作学习。

## 3. 实验身份与关键路径

| 项目 | 实际值 |
|---|---|
| 起始模型 | `/userdata/chenkq/rae_vln/hf_cache/activevln/Qwen2.5-VL-3B_sft_r2r_envdrop_multiturn` |
| 训练数据 | `/userdata/chenkq/rae_vln/data/activevln_training/r2r_4000_train.parquet` |
| 固定验证集 | `/userdata/chenkq/rae_vln/data/activevln_training/r2r_val_unseen_seed2026_500.parquet` |
| 随机种子 | `2026` |
| 实验目录 | `/userdata/chenkq/rae_vln/logs/activevln_online_rbs_grpo350/activevln_online_rbs_sft_seed2026_step350_unseen500_20260721_buffer_v1` |
| 初始运行日志 | `train.log` |
| step 150 续训日志 | `train_resume_step150_to350.log` |
| 最优记录 | `checkpoints/best_checkpoint.json` |
| rollout 记录 | `checkpoints/rollout.jsonl` |
| 完整启动清单 | `ONLINE_RBS_GRPO350_RUN_MANIFEST_20260721.md` |

## 4. 实际训练配置

### 4.1 GRPO 与优化器

| 配置项 | 数值 |
|---|---:|
| 算法 | GRPO |
| train batch size | 8 groups |
| 每组初采 rollout | `n=4` |
| 总逻辑训练步数 | 350 |
| 优化器 | AdamW |
| 学习率 | `1e-6`，constant |
| weight decay | `0.01` |
| PPO epochs | 1 |
| PPO mini batch | 8 |
| PPO micro batch/GPU | 1 |
| clip low/high | `0.20 / 0.28` |
| grad clip | `1.0` |
| entropy coefficient | `0.0` |
| KL loss | 关闭 |
| reward | `weighted_success_ndtw` |
| success reward base | 15 |
| nDTW reward base | 0 |

### 4.2 Rollout 与预算

| 配置项 | 数值 |
|---|---:|
| 训练 action budget | 固定 60 |
| 训练 turn budget | 固定 20 |
| 验证 action budget | 最高 120 |
| 验证 turn budget | 最高 40 |
| 每次回复最多动作 | 3 |
| rollout temperature | `1.2` |
| zero-success retry | 最多 1 轮 |
| expert fallback | 关闭 |
| GT action unmask | 关闭 |
| SFT / IL loss | 关闭 |
| validation rollout | `n=1`、`do_sample=false` |

`max_sample_attempts=1` 的含义是：先为每个 group 采 4 条；如果 group 零成功，则最多再采完整的一组 4 条。Online RBS 只替换这个本来就存在的 retry，不增加额外 retry 轮数。

### 4.3 Online RBS

| 配置项 | 数值 |
|---|---:|
| target fraction | `0.25` |
| buffer capacity | 256 |
| buffer TTL | 50 training steps |
| warmup | 0 |
| 最小进展 | 1.0 m |
| 最小回退 | 0.5 m |
| best state 最大目标距离 | 6.0 m |
| 成功距离 | 3.0 m |
| best 后最少动作 | 6 |
| replay prefix 最大动作数 | 30 |
| 每个源 group 最多候选 | 1 |
| strict replay validation | 开启 |
| RBS 必须有成功 branch 才进入 loss | 开启 |
| zero-success RBS group policy mask | 全零 |

## 5. Replay 和 loss 不变量

本次实验代码强制以下约束：

1. replay 后的位置、旋转、目标距离、路径长度、nDTW 和 RGB 哈希必须与记录状态一致。
2. replay 后的 observation、动作分组、assistant response 和模型历史上下文必须一致。
3. 任一严格校验失败均应报错退出，不能静默继续。
4. replay prefix 只作为当前模型的上下文，`replay_prefix_mask` 与 policy-loss mask 不允许重叠。
5. GRPO 只更新恢复点之后由当前策略新采样的 suffix。
6. RBS retry 一轮后仍为零成功的 group 不进入 actor policy loss。
7. 不使用专家轨迹、专家 fallback、SFT 或 IL 辅助损失。

形式化表示：

```text
episode start
  -> old-policy replay prefix
     physical state + model context exact replay
     policy loss mask = 0
  -> recoverable-best state
  -> current-policy suffix
     policy loss mask = 1
```

## 6. 中断与续训记录

本次实验发生过一次人为 `Ctrl-C`：

- 初始进程从 step 1 实际执行到 step 199；
- 当时最后一个持久化 checkpoint 是 step 150；
- step 151–199 的未保存更新随进程退出而丢失；
- 随后从 `global_step_150` 恢复，并重新执行 step 151–350。

恢复日志确认加载了：

- 两个 rank 的模型分片；
- optimizer；
- RNG state；
- LR scheduler；
- dataloader state；
- best-checkpoint 状态；
- global step 被设置回 150。

因此最终 step 300/350 权重的**有效更新链**仍是：

```text
SFT -> step 1 ... 150 -> resumed step 151 ... 350
```

但需要明确两个复现限制：

1. 从实际消耗的 GPU/模拟器计算量看，本次执行了约 `199 + 200 = 399` 个 step，其中中断前的 49 个未保存 step 不属于最终权重链。若比较真实 wall-clock 或物理计算预算，不能把它说成只消耗了 350-step 的计算。
2. Online RBS replay buffer 是 worker 进程内存中的 `_ONLINE_RBS_BUFFERS`，当前没有写入 checkpoint。恢复时模型、优化器、RNG 和 dataloader 会恢复，但 Online RBS 短期 buffer 会从空状态重新建立。因此本次续训不是与“完全不中断的 bitwise 复现”严格等价。buffer TTL 为 50 step，影响主要集中在恢复后的早期窗口。

## 7. 完整 unseen500 验证曲线

验证集固定为同一份 seed-2026 的 500 条 R2R `val_unseen`；验证为确定性生成。

| Step | SR | 成功数 | OSR | 曾进入3m数 | OSR-SR | 平均终点距离 ↓ | 平均轨迹长度 | 平均验证 reward | 相对上次 SR |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 50 | 35.4% | 177 | 36.8% | 184 | 1.4 pp | 6.922 m | 65.932 | 2.944 | — |
| 100 | 40.2% | 201 | 42.2% | 211 | 2.0 pp | 6.388 m | 65.214 | 3.474 | +4.8 pp |
| 150 | 42.6% | 213 | 45.0% | 225 | 2.4 pp | 6.162 m | 59.530 | 3.696 | +2.4 pp |
| 200 | 46.0% | 230 | 46.4% | 232 | 0.4 pp | 5.840 m | 55.618 | 3.982 | +3.4 pp |
| 250 | 47.2% | 236 | 48.2% | 241 | 1.0 pp | 5.760 m | 57.308 | 4.262 | +1.2 pp |
| **300** | **48.2%** | **241** | **49.2%** | **246** | **1.0 pp** | **5.486 m** | **58.860** | **4.350** | **+1.0 pp** |
| 350 | 47.4% | 237 | 48.0% | 240 | 0.6 pp | 5.788 m | 51.552 | 3.909 | -0.8 pp |

曲线解释：

- step 50–200 是主要增长区间；
- step 200–300 仍在提升，但边际增益逐渐缩小；
- step 300 达到本次最优；
- step 350 出现轻微回落，说明后期已进入平台或轻微过优化区间；
- best-only checkpoint 策略正确阻止了 step 350 覆盖 step 300。

## 8. Online RBS 实际使用情况

`target_fraction=0.25` 是对可调度 retry 的目标配额，不代表每个训练 batch 必然有 25% 样本最终成为 RBS。RBS 只能用于：

- 当前确实需要 zero-success retry 的 group；
- replay buffer 中存在满足严格条件且未过期的候选；
- 候选通过 exact replay；
- recovery group 至少产生一个成功 branch。

按最终有效权重链统计：

| Step 区间 | 实际 RBS sample rate | RBS group accept rate | recovery success rate | actor entropy |
|---:|---:|---:|---:|---:|
| 1–50 | 18.50% | 45.0% | 23.50% | 0.1951 |
| 51–100 | 18.00% | 44.0% | 18.75% | 0.1911 |
| 101–150 | 16.25% | 40.0% | 21.25% | 0.1848 |
| 151–200 | 17.50% | 49.0% | 24.50% | 0.1818 |
| 201–250 | 12.50% | 45.0% | 27.00% | 0.1717 |
| 251–300 | 14.00% | 39.0% | 20.50% | 0.1617 |
| 301–350 | 11.75% | 42.0% | 22.50% | 0.1566 |
| **全程平均** | **15.50%** | **43.43%** | **22.57%** | **0.1775** |

观察：

1. 实际 RBS 比例全程平均为 15.5%，低于25%的目标上限，但明显高于此前从失败轨迹离线挖掘得到的约13.29%候选率。
2. 后期实际 RBS sample rate 从早期约18%下降到11.75%，说明随着策略与数据分布变化，可用候选或需要 retry 的 group 变少。
3. RBS group accept rate 始终约39%–49%，没有出现 replay 分支整体失效。
4. actor entropy 从0.1951逐渐下降到0.1566，说明策略持续变得更确定，探索空间逐渐收缩。

## 9. 为什么 step 350 比 step 300 下降

step 300 和350的直接比较：

| 指标 | Step 300 | Step 350 | 变化 |
|---|---:|---:|---:|
| SR | 48.2% | 47.4% | -0.8 pp / -4条 |
| OSR | 49.2% | 48.0% | -1.2 pp / -6条 |
| OSR-SR | 1.0 pp | 0.6 pp | 改善0.4 pp |
| 平均终点距离 | 5.486 m | 5.788 m | 变差0.302 m |
| 平均轨迹长度 | 58.860 | 51.552 | 缩短7.308 |
| actor entropy | 0.168 | 0.151 | 下降0.017 |

这不是主要由“到过目标附近但没有 STOP”造成的：

- OSR 也从49.2%下降到48.0%，说明少了6条轨迹曾进入3m成功范围；
- `OSR-SR` 反而从1.0pp缩小到0.6pp，条件停止能力没有恶化；
- 平均轨迹明显变短，同时平均终点距离变差；
- 更合理的解释是后50步策略变得更确定、更早终止或减少了困难样本上的继续探索，从而少覆盖了几个长尾任务。

此外，step 301–350 的训练 group 平均 reward 高于 step 251–300，但 unseen500 下降。这是 on-policy RL 中常见的训练分布收益继续提高、OOD 泛化进入平台或轻微过优化的现象，不等于代码错误。

## 10. 与已有结果的关系

### 10.1 本地固定 unseen500

| 实验 | 起点 | 训练 | Step | SR |
|---|---|---|---:|---:|
| 论文式配置本地复现 | SFT | 普通 GRPO | 50 | 37.0% |
| 论文式配置本地复现 | SFT | 普通 GRPO | 100 | 33.6% |
| 固定60/20普通 GRPO | SFT | 普通 GRPO | 50 | 37.0% |
| 固定60/20普通 GRPO | SFT | 普通 GRPO | 100 | 39.6% |
| 本次 Online RBS | SFT | Online RBS-GRPO | 50 | 35.4% |
| 本次 Online RBS | SFT | Online RBS-GRPO | 100 | 40.2% |
| 本次 Online RBS | SFT | Online RBS-GRPO | 300 | **48.2%** |
| 本次 Online RBS | SFT | Online RBS-GRPO | 350 | 47.4% |

解释限制：

- 本次 Online RBS step100 比固定预算普通 GRPO step100 高0.6pp，但单次500条结果与训练随机性不足以把0.6pp直接归因于 Online RBS。
- 本次相对“论文式本地复现”的提高同时包含固定预算、retry次数变化和Online RBS，不能全部计为RBS收益。
- 要严格隔离Online RBS，需要运行相同SFT、seed、数据顺序、60/20预算、一次retry和350 step，只把 `rbs.online.enable` 关闭的匹配 baseline。

### 10.2 之前的严格匹配离线 RBS25 实验

| 指标 | 39.6%共同起点 | 普通GRPO +50 | RBS25 +50 | RBS净增益 |
|---|---:|---:|---:|---:|
| SR | 39.6% | 40.6% | **43.2%** | **+2.6 pp** |
| OSR | 40.8% | 41.6% | **44.0%** | **+2.4 pp** |
| 平均终点距离 | 6.321 m | 6.554 m | **6.194 m** | **-0.360 m** |

该匹配实验的唯一主要变量是训练起点分布，因此它比“本次Online RBS对论文式配置”更适合用于证明RBS本身有效。

### 10.3 与论文数字

ActiveVLN论文在完整R2R Val-Unseen上报告：

- IL：SR 38.5%
- IL + RL：SR 50.1%

论文地址：<https://arxiv.org/abs/2509.12618>

本次48.2%来自固定抽样的unseen500，论文50.1%来自完整Val-Unseen。两者数据规模和可能的评测细节不完全相同，因此当前只能说：

```text
固定 unseen500 上，本次最优为48.2%；
数值上距离论文报告50.1%为1.9pp；
尚未完成同一评测集上的官方权重head-to-head。
```

## 11. 最优 checkpoint

最终只保留：

```text
/userdata/chenkq/rae_vln/logs/activevln_online_rbs_grpo350/
activevln_online_rbs_sft_seed2026_step350_unseen500_20260721_buffer_v1/
checkpoints/global_step_300
```

最优记录：

```text
primary_key: val/nav/sr
primary_value: 0.482
step: 300
tie_break_key: val/nav/distance_to_goal/mean
tie_break_value: 5.485545015502721
```

checkpoint 根目录约58 GB，包含继续训练所需的模型、优化器、RNG/LR scheduler状态和dataloader状态。step350因未超过最优SR而未保留。

## 12. 下一步建议

按优先级：

1. **同集合比较官方权重**  
   在完全相同的固定 unseen500 上评测论文发布的 `Qwen2.5-VL-3B_rl_r2r_4000` 和本次 step300，判断当前1.9pp数值差是否来自评测集合。

2. **完整 Val-Unseen 最终评测**  
   对官方权重和本次step300使用相同脚本评测完整R2R Val-Unseen，报告SR、OSR、NE/SPL和nDTW。

3. **补350-step严格Online baseline**  
   从同一个SFT出发，保持seed、数据顺序、60/20预算、一次retry、batch size、n、学习率和验证集不变，只关闭Online RBS。这是估计Online RBS因果收益所必需的对照。

4. **后续训练采用验证早停**  
   当前最优在step300而step350回落。后续可预先定义每50 step验证、patience=1或2、best-only，而不是看到结果后临时更改超参数。

5. **不要从step350继续**  
   step350没有保留且验证更差。若继续研究后期训练，应从step300最优权重启动一个新实验，并明确使用新的学习率计划或RBS调度，不要覆盖本次结果。

## 13. 最终判断

本次实验不是失败：

- 从SFT完整训练得到固定unseen500上的48.2%；
- SR从step50的35.4%持续提升到step300的48.2%；
- replay状态与上下文严格校验、prefix loss mask、成功分支门禁均生效；
- 未使用专家fallback或SFT/IL；
- best-only成功保存了平台期前的最优权重；
- 最后50步的0.8pp回落被正确识别且没有污染最终checkpoint。

但报告或论文中应保持严谨：

- 不把固定unseen500的48.2%直接宣称为超过或等同论文完整Val-Unseen的50.1%；
- 不把相对论文式本地复现的全部增益归因于RBS；
- 不忽略step150恢复时Online RBS内存buffer未持久化；
- 不把中断浪费的49个step排除在真实物理计算消耗之外；
- RBS本身的主要因果证据应优先引用严格匹配的`43.2% vs 40.6%`结果。
