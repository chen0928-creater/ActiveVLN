# Residual Capability-Flow GRPO V16-GC 运行与算法冻结说明

日期：2026-09-02  
项目：ActiveVLN / R2R  
正式协议：SFT 起点，训练 350 optimizer steps，每 50 step 使用固定 official613 做官方路径评测

## 1. 这次只保留一条统一主线

V16 不再叠加 Frontier、Completion、Bridge、Route-CVaR 和梯度投影等彼此独立的模块。采样和信用分配共享同一个能力流模型：

```text
R_e：rollout 已进入 capability edge e 的 risk set
T_e：rollout 完成该 edge 的局部转移
S：最终任务成功
```

两部分贡献分别为：

1. **Residual Capability Bandit (RCB)**：用能力流后验决定哪里值得收集训练证据；
2. **Group-Conditional Risk-set Credit (GCRC)**：只用当前同 episode 的固定 G=4 sibling 及其 task-GRPO advantage 决定 actor credit。

两者共享相同的 `R -> T` 结构，但具有严格的信息边界：历史后验只决定采什么，当前 G=4 才决定如何更新参数。

## 2. Group-Conditional Risk-set Credit

当前 group `g` 对 edge `e` 的 risk set 为 `R_g,e`，局部转移为 `T_i,e`。先从原始 task-GRPO advantage 得到：

```text
p_g,e    = mean(T_i,e | i in R_g,e)
beta_g,e = max(0,
               mean(A_task_i | R_g,e,T_i,e=1)
             - mean(A_task_i | R_g,e,T_i,e=0))
q_g,e    = |R_g,e| / 4
b_g,e    = q_g,e * 4 * p_g,e * (1-p_g,e)
```

局部 actor credit 为：

```text
A_flow(i,e) = 1[i in R_g,e] * b_g,e * beta_g,e * (T_i,e - p_g,e)
```

它是当前 sibling group 内把 task advantage 投影到局部 transition 分歧方向的正半轴。`q` 使只覆盖两个 sibling 的 1v1 不会与完整四 sibling 的 2v2 同权。若完成该 transition 的 sibling 没有更高 task advantage，则 `beta=0`，不会反向奖励“不完成 transition”。不再除小样本 transition 标准差，避免 G=4 下放大 1/4 稀有分支。

credit 只进入对应 action span，并保留 V15 已验证的因果衰减：

```text
A_flow(i,e,t) = 0.95^(t_end-t) * A_flow(i,e)
```

成功分支的 `t_end` 是实际 transition turn。失败分支不再延伸到整条轨迹末尾；它使用当前 G=4 成功分支 latency 的上中位数：

```text
L_g,e = upper_median(t_transition - t_risk_start | T=1)
t_end_failure = min(t_risk_start + L_g,e, t_trajectory_last)
```

因此历史数据既不决定 credit 大小，也不决定局部 failure horizon。

代码中的硬约束：

- 历史 `P(R)`、`P(T|R)`、`D`、可靠度只能用于 candidate acquisition 和诊断，绝不进入 actor credit；
- route actor credit 只读取当前同 episode G=4 的 task advantage、risk set 和 transition；
- 当前 group 完成 actor credit 后，才更新供未来采样使用的后验；
- 后验每 20 step 乘 `0.85`，适应非平稳策略；
- actor 始终固定 `G=4`；
- flow RMS 同时受绝对上限和相对 task RMS 上限保护；
- replay prefix 与 observation token 不进入策略 loss。

### Terminal 是解析特例

最后一条 edge 为：

```text
goal_entry -> correct_stop
```

这里 `T=S`，所以只在当前 entrant 内使用 `S-mean(S)`，不读历史 `D/rho`，也不除 entrant 成功率标准差：

- entrant 全成功：flow credit 为 0；
- entrant 全失败：flow credit 为 0；
- entrant 中成功、失败同时存在：产生直接的、中心化 completion contrast；
- non-entrant：terminal credit 为 0。

终点事件走独立通道，不要求策略轨迹逐点命中 GT polyline 的中间 milestone，因此不会把“不同但有效的路线”误判为没到目标区。

## 3. RCB 如何选择候选与恢复早期速度

对每个长度桶、edge 类型和相对路线进度层维护：

```text
residual_mass = P(R_e=1) * (1 - P(T_e=1 | R_e=1))
contrast_G4   = 1 - p_e^4 - (1-p_e)^4
priority      = residual_mass * contrast_G4 * optimistic(D_e) / mean_cost
```

旧 V16 的核心错误不是 RCB 没有产生 residual，而是后面的 gate 测错了干预量：它比较“定向抽取 Bx”与“Uniform 恰好抽到 Bx”。一旦条件在同一桶，两类 episode 来自同一桶队列，立即收益在期望上相同，因此 Frontier 天然很难通过 gate。实测 step21--100 只有 `34/640=5.3%` 定向组，而历史快速 V6 同期持续为 `25%`。

修复后，RCB 的 optimistic score 提出最多两个候选桶；uplift 衡量的是实际决策：

```text
一个候选桶训练槽的单位成本信号
    -
被它替换的整个 Uniform/reference 混合的单位成本信号
```

这里的单位成本信号固定使用 **Flow加入前的原始task-GRPO成功正优势能量**。Residual后验可以提出候选，但Flow辅助信用不能通过抬高自己的合成优势来给同一候选续租，从而切断“辅助目标为自己的采样分布投票”的自反馈环。

控制分为两层：

1. **UCB exploration lease**：候选缺少训练证据时，最多两个槽在 rollout 前预承诺为 fixed-G4 Trial，持续一个 controller evidence window；
2. **LCB deployment**：支持量充分后，只有 simulator-action LCB `>0` 且 sampled-token LCB `>=0` 才能长期占槽。

成熟但尚未通过 LCB 的候选只在 simulator/token UCB 仍为正时保留探索租约，最多占用总预算内的两个槽；UCB 也不为正时立即退回 Uniform。因此训练布局可自动成为 `6U+2`、`7U+1` 或 `8U`，而不是永久强制两个槽。

后续同桶 reference improvement 不再作为首次进入的先决条件，因为这造成“没有干预就永远收不到干预后证据”的闭环死锁。它作为续租/回退安全信号：只有 delayed simulator 或 token uplift 的整个置信上界都已落到零以下时才作明确伤害否决。缺失 delayed evidence 不等于正收益，但也不会阻止已有 immediate LCB 的首次部署。

正式持续部署同时满足：

- simulator-action uplift LCB > 0；
- sampled-token uplift LCB >= 0；
- 后续 reference 没有形成“整个 UCB 小于 0”的明确伤害证据；
- 支持量和 mixed-group 数达到既有最小要求。

没有正证据时自动回到 8 Uniform；最多部署 2 个干预槽。

## 4. 探索租约与训练严格隔离

第一轮正式实现采用**零额外交互的被动 screening**：候选后验只从已经发生的 Uniform/reference rollout 更新。它比额外 2→4 screening 更保守，也不会把 screening outcome 放进当前梯度。

训练 Trial 严格执行：

```text
rollout 前：只用截至上一 optimizer step 的证据决定 0--2 个 Trial
rollout 后：不允许根据前两条或最终 K 决定是否训练
actor：固定采满并保留 G=4
影响：当前 step 的结果最早只能改变下一 step 的候选
```

UCB lease 不是 outcome-selected resampling，也不是看到前两条 mixed 后才把组放入训练。租约内所有组都在生成前确定来源，之后无论 `K=0/1/2/3/4` 均保留并训练。这样恢复 V6 早期每步 2 个定向组的 acquisition 密度，同时不引入 variable-G 或成功筛选偏差。

V16 对 `moving_frontier_trial` 和 `moving_frontier_marginal` 禁止官方 outcome-triggered group replacement。代码和 learner 均 fail-closed 检查：若干预发生 dynamic resample，立即报错退出。Uniform 保持 ActiveVLN 原协议，避免暗改 baseline。

主动的 no-backward `2→4 Screening Probe` 属于后续效率扩展；在额外 rollout channel、成本核算和状态级候选库全部通过等价性测试前，不进入这次 350-step 主实验。

## 5. 明确关闭的旧路径

本次关闭：

- V9/V15 固定 structural credit；
- Completion-RBS 固定槽；
- legacy online RBS / AMR actor replacement；
- Route-CVaR / PAC actor loss；
- parameter-gradient projection；
- validation 指标在线反馈；
- variable-G actor；
- prefix KV 跨 update 复用；
- prefix fork；
- generated old-logprob 直接替换 learner old-logprob。

最后一项只保留为后续系统等价性研究。当前训练继续用 learner 重算 old logprob，不改变 PPO/GRPO 语义。

## 6. 正式训练配置

| 项目 | 值 |
|---|---|
| 起点 | `Qwen2.5-VL-3B_sft_r2r_envdrop_multiturn` |
| optimizer steps | 350，不 early-stop |
| train batch | 8 episode groups |
| actor group | 固定 4 branches |
| step 1--20 | 8 Uniform，纯 task-GRPO；Flow 只记录证据，actor lambda=0 |
| step 21+ | residual UCB lease / LCB deployment，自动 0--2 槽 |
| normal budget | `min(2*GT, 120)` actions，40 turns |
| official normal retries | Uniform 保持最多 2 次 |
| Trial / deployed intervention retries | 0，首个 G4 必须保留 |
| reward | ActiveVLN `weighted_success_ndtw`，`ndtw_reward_base=0` |
| validation | `r2r_val_unseen_stratified613_seed5552.parquet` |
| eval | temperature 0.2，top-p 0.8，16 chunks，seed 2026 |
| checkpoint/eval | 每 50 step |
| checkpoint retention | worker 评测前临时上限 3 个；controller 每次评测后裁为 best+resume，最终只留 best |
| GPU | Habitat 0,1；trainer/vLLM 2,3 |

没有修改学习率、PPO clip、模型参数化、训练数据或官方评测规则。

## 7. 必须保存的机制证据

`risk_set_flow_evidence.jsonl` 每 step 保存：

- 每条 edge 的 risk/transition 分支数；
- 当前组正/负 transition 的 task advantage 均值、raw/clipped `beta`、balance 与是否实际训练；
- risk coverage、正分支 latency、失败分支原始/局部截止 turn 和被截去的 turn 数；
- 历史 `D_e`、可靠度仅作为 sampling diagnostics，并逐 edge 标记 `history_used_for_actor_credit=false`；
- terminal entrant / success / failure 数；
- task 与 flow 的正负能量、点积、余弦；
- flow actor-token 覆盖率；
- Trial 是否 precommitted、dynamic-resample 次数；
- 每组 simulator actions；
- 每个能力层的 `P(R)`、`P(T|R)`、residual mass、G4 contrast、成本和 priority。

`length_frontier.jsonl` 继续保存：

- candidate / trial / deployed / reference 桶；
- 相对 displaced Uniform 的 immediate uplift 与同桶 delayed reference uplift；
- 0/1/2 干预槽决策；
- simulator 与 token 两类成本证据。

checkpoint 必须包含：

- actor/optimizer/scheduler/RNG/dataloader；
- `length_frontier.pt`；
- `risk_set_flow.pt`。

少任意算法状态都禁止以 V16 身份恢复。

## 8. 已完成的 CPU 验收

- Python 语法编译通过；
- 三个启动脚本 `bash -n` 通过；
- 41 个 Frontier/Flow CPU 单元测试全部通过；
- 冷启动 UCB lease 会产生恰好 2 个预承诺 fixed-G4 Trial 和 6 个 reference group；
- mature UCB-negative 候选会关闭全部定向槽并恢复 8 Uniform；
- positive LCB 使用 displaced Uniform mixture，而不是退化的 same-bin 零对比；
- 前 20 step Flow 会更新 residual 后验与机制日志，但 `effective_lambda=0`，不会修改 task advantage；
- current-G4 conditional beta、历史 posterior 对 actor tensor 的逐 token 不变性通过；
- negative beta 抑制、terminal entrant 精确中心化、固定 G4、状态恢复通过；
- outcome-selected Trial 会被拒绝；
- risk-set coverage 权重的 `1v1=0.5`、`2v2=1.0` 与 `1v2=2/3` 通过；
- failed route credit 会按当前成功 siblings 的局部 latency 截断，且不会泄漏到后续无关 action span；
- 独立 `goal_entry/correct_stop` 通道通过最小 server-env smoke；
- git whitespace 检查通过。

正式任务启动前必须完成 12-step GPU smoke，既验证真实 Habitat metadata、两 rank 同步、checkpoint 原子保存和显存峰值，也实际触发 10-step 之后的两个 precommitted UCB-lease Trial。Smoke 单独令 Flow warmup 为 0 以覆盖真实 actor 合成路径；正式 350-step 配置仍冻结为前 20 step task-only。

## 9. 启动命令

```bash
cd /userdata/chenkq/rae_vln/code/VLN/ActiveVLN
CUDA_VISIBLE_DEVICES=0,1,2,3 \
  bash scripts/run_activevln_residual_flow_v16_350_controller.sh
```

正式运行必须由 controller 托管：先 12-step smoke（覆盖 warmup 后的预承诺随机 Trial），再做 step0 official613，随后连续训练并每 50 step 评测。不要绕过 controller 直接运行底层 trainer。
