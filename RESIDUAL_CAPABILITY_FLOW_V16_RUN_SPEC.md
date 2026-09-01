# Residual Capability-Flow GRPO V16-GC 运行与算法冻结说明

日期：2026-09-01  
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
b_g,e    = 4 * p_g,e * (1-p_g,e)
```

局部 actor credit 为：

```text
A_flow(i,e) = 1[i in R_g,e] * b_g,e * beta_g,e * (T_i,e - p_g,e)
```

它是当前 sibling group 内把 task advantage 投影到局部 transition 分歧方向的正半轴。若完成该 transition 的 sibling 没有更高 task advantage，则 `beta=0`，不会反向奖励“不完成 transition”。不再除小样本 transition 标准差，避免 G=4 下放大 1/4 稀有分支。

credit 只进入对应 action span，并保留 V15 已验证的因果衰减：

```text
A_flow(i,e,t) = 0.95^(t_end-t) * A_flow(i,e)
```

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

## 3. RCB 如何选择候选

对每个长度桶、edge 类型和相对路线进度层维护：

```text
residual_mass = P(R_e=1) * (1 - P(T_e=1 | R_e=1))
contrast_G4   = 1 - p_e^4 - (1-p_e)^4
priority      = residual_mass * contrast_G4 * optimistic(D_e) / mean_cost
```

RCB 的 optimistic score 只负责提出最多两个候选桶，不能直接部署。正式替换 Uniform 仍需同桶、同时间窗口的保守 uplift 证据同时满足：

- simulator-action uplift LCB > 0；
- sampled-token uplift LCB >= 0；
- 后续 reference improvement 的 simulator/token LCB 均不为负；
- 支持量和 mixed-group 数达到既有最小要求。

没有正证据时自动回到 8 Uniform；最多部署 2 个干预槽。

## 4. Screening 与训练严格隔离

第一轮正式实现采用**零额外交互的被动 screening**：候选后验只从已经发生的 Uniform/reference rollout 更新。它比额外 2→4 screening 更保守，也不会把 screening outcome 放进当前梯度。

训练 Trial 则严格执行：

```text
rollout 前：checkpointed Bernoulli(0.5) 决定是否分配至多一个 Trial
rollout 后：不允许根据前两条或最终 K 决定是否训练
actor：固定采满并保留 G=4
影响：当前 step 的结果最早只能改变下一 step 的候选
```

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
- 历史 `D_e`、可靠度仅作为 sampling diagnostics，并逐 edge 标记 `history_used_for_actor_credit=false`；
- terminal entrant / success / failure 数；
- task 与 flow 的正负能量、点积、余弦；
- flow actor-token 覆盖率；
- Trial 是否 precommitted、dynamic-resample 次数；
- 每组 simulator actions；
- 每个能力层的 `P(R)`、`P(T|R)`、residual mass、G4 contrast、成本和 priority。

`length_frontier.jsonl` 继续保存：

- candidate / trial / deployed / reference 桶；
- 同桶 immediate 与 delayed uplift；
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
- current-G4 conditional beta、历史 posterior 对 actor tensor 的逐 token 不变性通过；
- negative beta 抑制、terminal entrant 精确中心化、固定 G4、状态恢复通过；
- outcome-selected Trial 会被拒绝；
- 独立 `goal_entry/correct_stop` 通道通过最小 server-env smoke；
- git whitespace 检查通过。

正式任务启动前必须完成 12-step GPU smoke，既验证真实 Habitat metadata、两 rank 同步、checkpoint 原子保存和显存峰值，也实际触发 10-step 之后的 precommitted randomized Trial。

## 9. 启动命令

```bash
cd /userdata/chenkq/rae_vln/code/VLN/ActiveVLN
CUDA_VISIBLE_DEVICES=0,1,2,3 \
  bash scripts/run_activevln_residual_flow_v16_350_controller.sh
```

正式运行必须由 controller 托管：先 6-step smoke，再 step0 official613，随后连续训练并每 50 step 评测。不要绕过 controller 直接运行底层 trainer。
