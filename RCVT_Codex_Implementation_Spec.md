# RCVT：Reliable Causal Value Transport
## ActiveVLN / Qwen2.5-VL-3B 实现规格（交给 Codex）

> 目标：保留 SAPO 值得保留的 single-rollout、共享 VLM backbone、动作前 V / 动作后 Q causal boundary，同时重新设计 critic 的表示、V/Q 关系、时序一致性和 critic 进入 policy 的方式。不要把本方案简化成“换个 V/Q 头 + PPO”。

---

## 0. 方法一句话

RCVT 学习三段因果价值：

\[
c_t \to h_t^- \to p_t^V
\xrightarrow{a_t}
p_t^Q
\xrightarrow{environment}
p_{t+1}^V
\]

其中：

- `c_t`：instruction + RGB/history + action/history context；
- `h_t^-`：当前动作生成前 hidden；
- `h_t^+`：当前动作完整生成后 hidden；
- `p_t^V`：动作前未来 outcome distribution；
- `p_t^Q`：动作后未来 outcome distribution；
- `p_{t+1}^V`：环境真正转移、看到下一观测后的 outcome distribution。

两个核心贡献：

1. **Causal Outcome Critic**：structured outcome V + action-residual Q + real-environment Bellman transport。
2. **Reliability-Controlled Critic Usage**：只用过去 batch 的 out-of-sample MC 预测能力决定 critic 能否进入 GAE、adaptive lambda 和 shared-backbone gradient。

PPO 只作为稳定 policy optimizer。

---

# 1. 必须保留的 SAPO 优点

### 1.1 Single rollout

每个 task：

\[
n=1
\]

不恢复 GRPO 的 group rollout `G=4/8`。

### 1.2 Actor/Critic 共用 Qwen2.5-VL

不新增第二个 3B critic。

```text
RGB + Instruction + History
              |
              v
        Qwen2.5-VL
          /       \
      policy      critic
      LM head     tiny head
```

### 1.3 保留 pre-action V / post-action Q causal boundary

若 action span 为 `[start_t, end_t)`：

\[
h_t^- = h[start_t-1]
\]

\[
h_t^+ = h[end_t-1]
\]

硬约束：

- `h_t^-` 不能看到当前 action token；
- `h_t^+` 必须看到当前 action 全部 token；
- Q 不允许看到 next observation；
- \(V_{t+1}\) 才能看到新 RGB。

---

# 2. 最终方法不再使用的 SAPO 设计

### 2.1 不再用 two vocabulary rows 相减做 V/Q

不再：

\[
V,Q \propto z_{w+}-z_{w-}
\]

RCVT critic 必须与 LM vocabulary rows 解耦。

为了 policy action-space 与 SAPO baseline 一致，可以继续禁止两个 unused token 被采样，但它们不承担 value semantics。

### 2.2 不再把未校准 Q 的 SARSA bootstrap 当唯一 Q 监督

不把：

\[
r_t+\gamma Q_{t+1}
\]

作为唯一 target。

### 2.3 不允许 critic 从 step0 全量改 backbone

critic head 从 step0 可以学习；critic→backbone gradient 必须受 readiness gate 控制。

---

# 3. RCVTOutcomeCritic 输入

每个 valid turn：

```text
vh = h_t^-   # [B,T,D]
qh = h_t^+   # [B,T,D]
```

`turn_mask[B,T]` 必须为 contiguous valid prefix。

---

# 4. Feature normalization

不依赖 offline feature scale，使用 stateless RMS normalization：

\[
rms(h)=h/\sqrt{mean(h^2)+10^{-6}}
\]

不要使用 batch statistics。

---

# 5. Shared critic projector

定义：

\[
u_t^V=SiLU(W_s\,rms(h_t^-))
\]

\[
u_t^Q=SiLU(W_s\,rms(h_t^+))
\]

同一个 `W_s`。

默认：

```yaml
critic_width: 32
```

目标：V/Q 共享“什么是 task value”的 critic representation，但不共享最终 scalar mapping。

---

# 6. Future Outcome Distribution

继续使用：

```text
FAIL + (remaining decision turns, terminal reward bin)
```

设：

- `horizon = H`
- `reward_bins = Br`
- `Rmax = 15`
- `gamma = .99`

atom 数：

\[
N=1+(H+1)B_r
\]

现有 H=40、Br=6 时为247。

---

# 7. reward_bins 必须训练集 preflight 后固定

正式 RCVT 前仅使用 train split rollout 检查：

1. intermediate reward 是否全部为0；
2. success terminal reward 是否恒定。

规则：

- 若所有 success terminal reward 基本恒为15：`reward_bins=2`
- 若 terminal reward 确实连续变化：`reward_bins=6`，保留线性 interpolation

训练过程中禁止自动切换。

preflight 结果写入 protocol。

---

# 8. RCVT v1 强制 terminal-only reward

必须断言：

\[
r_t=0,\quad t<T
\]

若检测到中间 nDTW/progress/collision shaping，直接报错。

simulator crash / infrastructure timeout 不得标成 FAIL；应丢弃并重采。

---

# 9. Outcome atom value

success atom `(k,r)`：

\[
z(k,r)=\gamma^k r
\]

FAIL：

\[
z_{fail}=0
\]

distribution 的 scalar mean：

\[
\mu(p)=\sum_i p_i z_i
\]

于是：

\[
V_t=\mu(p_t^V),\quad Q_t=\mu(p_t^Q)
\]

---

# 10. Outcome label

若 trajectory 有 `n` 个 valid turns。

成功：

\[
k_t=n-1-t
\]

label：

\[
y_t^{out}=Atom(k_t,r_T)
\]

reward 位于两个 bin 中间时线性 interpolation，不 rounding。

失败：

\[
y_t^{out}=FAIL
\]

注意：

- remaining turns 是 sampled policy 的 completion time；
- 不是 geodesic distance；
- 不是 shortest-path GT；
- benchmark max-step 若定义失败，则 FAIL 是当前 objective 下真实 return 0。

---

# 11. Position mask 防止 future-length leakage

合法 support 只能由：

- 当前 turn index；
- 预声明 horizon H；

决定。

不能根据这条轨迹实际 future length 做 mask。

当前 position t：

\[
k\le H-t
\]

合法。

---

# 12. State V head

使用 static pessimistic prior + learned residual logits。

默认：

```yaml
prior_success_mass: 0.01
```

当前位置合法 success atoms 数为 `Nvalid`：

\[
P_0(FAIL)=1-\epsilon
\]

\[
P_0(success\ atom)=\epsilon/N_{valid}
\]

其中 \(\epsilon=.01\)。

learned V residual：

\[
\Delta\ell_t^V=W_Vu_t^V+b_V
\]

最后一层 zero-init：

```text
W_V=0
b_V=0
```

raw：

\[
\ell_t^V=\ell_{prior}(t)+\Delta\ell_t^V
\]

mask illegal atoms 后：

\[
p_t^V=softmax(\ell_t^V)
\]

---

# 13. Action-Residual Q：核心结构

不要独立：

\[
Q=f_Q(h_t^+)
\]

定义：

\[
d_t=u_t^Q-u_t^V
\]

\[
a_t=SiLU(W_A[u_t^V;d_t])
\]

\[
\Delta\ell_t^A=W_\Delta a_t+b_\Delta
\]

最后一层必须 zero-init。

Q logits：

\[
\boxed{
\ell_t^Q=sg(\ell_t^V)+\Delta\ell_t^A
}
\]

然后：

\[
p_t^Q=softmax(mask(\ell_t^Q))
\]

训练开始自动满足：

\[
p_t^Q=p_t^V
\]

解释：

\[
Q=\text{state outcome belief}+\text{selected-action consequence residual}
\]

`sg(V logits)` 只阻止 Q loss 通过 base logits 修改 V output head；Q residual 仍可通过 \(u_V,u_Q\) 更新 shared critic projector。

---

# 14. Bellman Outcome Transport

对 next-state V：

\[
\mathcal T(p_{t+1}^V)
\]

将：

```text
(k,r) -> (k+1,r)
FAIL -> FAIL
```

必须满足：

\[
\boxed{
\mu(\mathcal T(p))=\gamma\mu(p)
}
\]

在 terminal-only reward、无 overflow 时必须数值成立。

如果最后 k bin 有概率而 shift 会 overflow，直接报错，禁止 silent clip。

---

# 15. Q-V-next 的关系

非 terminal transition：

\[
(c_t,a_t)\to c_{t+1}
\]

一般形式：

\[
Z_Q(c_t,a_t)\overset D\approx r_t+\gamma Z_V(c_{t+1})
\]

当前 terminal-only 非终止步 \(r_t=0\)：

\[
p_t^Q\approx\mathcal T(p_{t+1}^V)
\]

论文/注释称 sampled Bellman target，不宣称一般 stochastic environment 下是逐样本严格 identity。

---

# 16. Critic loss

RCVT 不以原 SAPO scalar clipped V/Q MSE 为主 loss。

## 16.1 Outcome CE：主监督

\[
L_{out}
=
CE(y^{out},p^V)+CE(y^{out},p^Q)
\]

必须 equal-episode weighting：

先每个 episode 对 turns 平均，再 episodes 平均。

## 16.2 Mean calibration

MC return：

\[
G_t=\sum_{j=t}^{T}\gamma^{j-t}r_j
\]

\[
L_{mean}
=
\frac{(V-G)^2+(Q-G)^2}{2R_{max}^2}
\]

equal-episode weighting。

## 16.3 Transport

teacher 必须来自**本 batch update 前** old next-V distribution：

\[
q_t^{teacher}
=
sg[\mathcal T(p_{t+1}^{V,old})]
\]

student：

\[
p_t^{Q,current}
\]

\[
L_{trans}=KL(q_t^{teacher}\Vert p_t^{Q,current})
\]

只算 valid nonterminal transitions。

不要用同一步刚更新的 current V 当 teacher。

## 16.4 总 loss

第一版固定：

\[
\boxed{
L_C=L_{out}+0.1L_{trans}+0.25L_{mean}
}
\]

配置：

```yaml
outcome_coef: 1.0
transport_coef: 0.1
mean_coef: 0.25
critic_lr: 1e-4
critic_grad_clip: 1.0
```

---

# 17. Global Critic Readiness

只看 V/Q consistency 不够。

例如：

```text
V=0, Q=0, G=12
```

两者可以一致但都错。

readiness 必须由 historical out-of-sample prediction skill 得到。

---

# 18. Readiness 必须 one-batch delayed

batch k 中：

- rollout；
- 用 update 前 critic 得到 old V/Q；
- 轨迹结束后得到 G；
- **当前 batch 的 gate 仍只能读取 S_{k-1}**；
- 本 batch old V/Q vs G 只能更新 S_k，供 batch k+1 使用。

禁止 post-fit error 自评。

---

# 19. ReadinessState

保存：

```python
num_batches
ema_critic_mse
ema_zero_mse
ema_mean_mse
running_return_mean
running_return_count
```

默认：

```yaml
readiness_ema: 0.95
readiness_min_batches: 10
readiness_full_skill: 0.20
readiness_eps: 1e-8
```

error 都采用 equal-episode weighting。

critic：

\[
E_C=.5[(V^{old}-G)^2+(Q^{old}-G)^2]
\]

zero：

\[
E_0=G^2
\]

mean baseline 使用 batch k 之前的 `running_return_mean`：

\[
E_M=(G-\bar G_{prev})^2
\]

baseline：

\[
E_B=\min(E_0,E_M)
\]

无 running mean 时只用 zero。

EMA 后：

\[
skill=1-EMA_C/(EMA_B+\epsilon)
\]

若 `num_batches < 10`：

\[
g_k=0
\]

否则：

\[
\boxed{
g_k=clip(skill/0.20,0,1)
}
\]

---

# 20. Transition agreement

使用 old critic distribution：

\[
d_t=
\frac{
JS(
p_t^{Q,old},
\mathcal T(p_{t+1}^{V,old})
)
}{\log 2}
\]

所以 \(d_t\in[0,1]\)。

\[
a_t=\exp(-d_t/\tau_{JS})
\]

默认：

```yaml
js_tau: 0.25
```

术语必须叫：

```text
transition agreement / transition surprise
```

不要叫纯 epistemic uncertainty。

---

# 21. Effective V：critic 未 ready 时不能污染 TD

\[
\boxed{
V_t^{eff}=g_kV_t^{old}
}
\]

当 `g=0`：

\[
V^{eff}=0
\]

随着 critic skill 提高才逐渐使用真实 V。

---

# 22. Reliability-Adaptive Lambda

安全 fallback 保持 fixed SAPO baseline：

```yaml
lambda_base: 0.95
lambda_low: 0.90
lambda_high: 0.98
```

critic ready 时：

\[
\lambda_t^{ready}
=
\lambda_{high}
-
a_t(\lambda_{high}-\lambda_{low})
\]

最终：

\[
\boxed{
\lambda_t=
(1-g_k)\lambda_{base}
+
g_k\lambda_t^{ready}
}
\]

因此：

- critic 未 ready：\(\lambda=.95\)
- 高 agreement：趋近 .90
- 低 agreement：趋近 .98

---

# 23. GAE

\[
\delta_t
=
r_t
+
\gamma(1-done_t)V_{t+1}^{eff}
-
V_t^{eff}
\]

\[
A_t=
\delta_t+
\gamma\lambda_t(1-done_t)A_{t+1}
\]

valid turns batch normalize，再 broadcast 到当前 turn 的 action tokens。

---

# 24. 不用 Q-V 直接做 policy advantage

第一版明确禁止：

\[
A=Q-V
\]

Q 的职责：

1. action-conditioned future outcome；
2. transport；
3. transition agreement；
4. adaptive temporal credit。

policy advantage 仍来自 V-based GAE。

---

# 25. Policy optimizer 不创新

保留现有 PPO clipped objective。

第一版不要同时修改：

- clip ratio
- KL
- entropy coefficient
- token action mask

把变量集中在 critic/credit。

---

# 26. Shared backbone gradient：readiness-gated

当前 independent-MC 是 detach；最终不能永久 detach。

定义：

\[
\boxed{
\tilde h
=
sg(h)+\rho_k(h-sg(h))
}
\]

forward 不变：

\[
\tilde h=h
\]

backward：

\[
\partial\tilde h/\partial h=\rho_k
\]

其中：

\[
\boxed{
\rho_k=\rho_{max}g_k
}
\]

默认：

```yaml
backbone_grad_rho_max: 0.05
```

critic head gradient 不乘 rho。

实现路径：

```text
policy:
  original h -> LM head -> PPO -> full policy gradient

critic:
  h_scaled = stopgrad(h) + rho*(h-stopgrad(h))
  -> critic -> critic loss
  -> rho-scaled gradient into Qwen
```

---

# 27. 第一版不做“只更新 upper layers”

选择性 upper-layer critic gradient 在 FSDP2 下会引入两次 backward / hooks / autograd.grad 复杂度。

v1 先用小 \(ho_{max}=.05\) 全-backbone gradient。

Full 有效后再做：

```text
detach
vs gated-all-backbone
vs gated-upper-layers
```

---

# 28. Optimizer

critic head 独立 Adam：

```yaml
lr: 1e-4
grad_clip: 1.0
```

actor 保持现有 optimizer/LR。

单 microbatch：

```text
actor_opt.zero_grad()
critic_opt.zero_grad()
forward policy + critic
loss = policy_loss + critic_loss
loss.backward()
actor_opt.step()
average replicated critic grads
clip critic grad
critic_opt.step()
```

若 critic replicated、非 FSDP，保持显式 all-reduce/world-size。

---

# 29. 每 batch 严格生命周期

```text
theta_k, phi_k, readiness S_{k-1}

1. rollout using theta_k, n=1
2. PRE-UPDATE frozen scoring:
   old_logp, old_pV, old_pQ, old_V, old_Q
3. build MC G + outcome labels
4. g_k = gate(S_{k-1})
5. old pQ vs shift(old pV_next) -> JS
6. V_eff + adaptive lambda -> advantage
7. PPO + current RCVT critic update
8. update S_k using PRE-UPDATE old V/Q vs G
9. next batch
```

S_k 绝不能反过来影响 batch k。

---

# 30. Old transport teacher

建议直接保存：

```python
old_pv
old_pq
```

FP32 内存很小。

critic update：

```python
teacher = shift(old_pv[:,1:]).detach()
student = current_pq[:,:-1]
```

---

# 31. Hidden capture 必须脱离 FP32 two-token head

建议新增：

```text
verl/workers/actor/causal_boundary_capture.py
```

职责：

- hook/wrap LM output head；
- 只抓 `hidden[start-1]`、`hidden[end-1]`；
- 不改变 LM head dtype；
- 不把 tied embedding/head 转 FP32；
- 不读 `w+ - w-`；
- 不创建 special nested FP32 FSDP group。

模式：

```python
capture_mode = none | detached | grad
```

old scoring：`detached/no_grad`

current update：`grad`

读取后立即 clear，禁止 graph 跨 microbatch。

---

# 32. Boundary hard checks

valid turn 必须：

```text
start >= 1
end > start
end <= nonpadding length
```

并且：

- `[start,end)` 完整覆盖 action mask
- spans 不重叠
- observation tokens 不在 policy mask
- V = start-1
- Q = end-1

---

# 33. Critic 不进 vLLM

vLLM 只生成 policy rollout。

critic 仅 actor/FSDP scoring/update 使用。

actor→vLLM 只同步 policy/backbone/LM-head。

---

# 34. 建议新增 config

```text
examples/vlnce/algorithm/rcvt.yaml
examples/vlnce/rcvt.yaml
```

建议：

```yaml
rcvt:
  enabled: true
  horizon: 40
  reward_bins: 2
  r_max: 15.0
  gamma: 0.99

  critic_width: 32
  prior_success_mass: 0.01

  outcome_coef: 1.0
  transport_coef: 0.1
  mean_coef: 0.25

  critic_lr: 1.0e-4
  critic_grad_clip: 1.0

  readiness_ema: 0.95
  readiness_min_batches: 10
  readiness_full_skill: 0.20
  readiness_eps: 1.0e-8

  lambda_base: 0.95
  lambda_low: 0.90
  lambda_high: 0.98
  js_tau: 0.25

  backbone_grad_rho_max: 0.05

  equal_episode_weighting: true
  use_previous_batch_readiness_only: true
  use_old_v_transport_teacher: true

actor_rollout_ref:
  rollout:
    n: 1
```

原 SAPO/RA-SAPO/selected-critic config 默认行为不能变。

---

# 35. 建议新增代码

### `verl/trainer/ppo/rcvt.py`

纯数学：

```text
RCVTReadinessState
update_readiness_from_old_predictions
compute_readiness_gate
compute_transition_js
compute_effective_value
compute_rcvt_lambda
compute_rcvt_gae
prepare_rcvt_batch
```

### `verl/workers/actor/rcvt_critic.py`

```text
OutcomeSupport
RCVTOutcomeCritic
prior logits
RMS normalize
V branch
action-residual Q
distribution mean
critic loss
replicated optimizer sync
save/load
```

### `verl/workers/actor/causal_boundary_capture.py`

generic hidden capture。

### `tools/run_rcvt_experiment.py`

参考现有 SAPO controller，新建，不破坏旧脚本。

---

# 36. Actor integration 原则

不要重写 baseline。

```python
if config.rcvt.enabled:
    # RCVT path
else:
    # current SAPO path unchanged
```

old scoring 至少返回：

```text
old_log_probs
rcvt_old_v
rcvt_old_q
rcvt_old_pv
rcvt_old_pq
```

current update 得到：

```text
current_pv
current_pq
current_v
current_q
```

不要把 RCVT 塞回 old two-token `gather_boundaries()`。

---

# 37. Batch preparation

RCVT 走独立：

```python
prepare_rcvt_batch()
```

输入：

```text
rewards
dones
turn_mask
old_v
old_q
old_pv
old_pq
readiness_state_before_batch
global_step
```

输出：

```text
mc_return
outcome_labels
transport_target
transition_js
readiness_gate_used
effective_v
lambda
delta
advantage
normalized_advantage
```

再 broadcast advantage 到 action tokens。

---

# 38. Checkpoint

训练 checkpoint 必须保存：

```text
actor
actor optimizer
rcvt critic
critic optimizer
readiness state
config fingerprint
git/source hashes
```

纯 eval HF export 只需要 actor。

resume 后 gate/critic prediction 必须与保存前一致。

---

# 39. FSDP / lifecycle invariant

代表性 actor parameter：

\[
W_k^{postopt}
=
W_k^{reload}
=
W_{k+1}^{forward}
\]

critic：

\[
\phi_k^{postopt}
=
\phi_k^{replica}
=
\phi_k^{reload}
\]

actor/vLLM：

\[
W_{actor}=W_{vLLM}
\]

至少使用 fixed probe logprob/weight version 验证。

---

# 40. 必须新增的 unit tests

建议：

```text
tests/trainer/test_rcvt_support.py
tests/trainer/test_rcvt_critic.py
tests/trainer/test_rcvt_readiness.py
tests/trainer/test_rcvt_credit.py
tests/trainer/test_rcvt_actor_integration.py
```

必须覆盖：

### T1 label mean == MC

成功 reward `[0,0,0,15]`：

```text
15*.99^3
15*.99^2
15*.99
15
```

失败全0。

### T2 transport mean invariant

\[
mean(shift(p))=\gamma mean(p)
\]

### T3 overflow hard fail

禁止 silent clip。

### T4 zero residual

初始化：

\[
p_Q=p_V
\]

### T5 Q stop-gradient

仅 Q loss backward：

- V final output layer不通过 base logits受梯度；
- residual head有梯度；
- shared projector可通过 residual path有梯度。

### T6 rho=0

只 critic loss：

- critic head grad >0；
- backbone critic grad =0。

### T7 rho>0

测试 `rho=0,.05,.10`，backbone critic grad 随 rho 近似线性。

### T8 one-batch delayed gate

batch1 再准也不能改变 batch1 gate；batch2 才能打开。

### T9 bad-consistent critic

`V=Q=0,G=10`：即使 JS=0，global gate 仍为0。

### T10 gate=0 fallback

```text
V_eff=0
lambda=.95
rho=0
```

### T11 gate=1 + perfect agreement

\[
lambda\approx.90
\]

### T12 gate=1 + maximal disagreement

\[
lambda\to.98
\]

### T13 boundary

V=start-1，Q=end-1，不含 next observation。

### T14 checkpoint roundtrip

critic、optimizer、readiness、next-step结果可复现。

### T15 2-rank replica

update 后 critic params 一致。

---

# 41. 10-step真实 smoke

正式100步前必须独立进程 smoke。

从 official350 开始。

检查：

### policy

```text
ratio finite
actor grad finite
actor param changes
vLLM sync correct
fixed probe logprob changes
```

### critic

```text
head grad >0
head param changes
loss finite
distribution sum=1
no NaN
no support overflow
readiness不提前打开
rho不提前打开
```

smoke 权重不能接正式训练。

正式 run 必须 fresh process + official350 重启。

---

# 42. 第一轮 formal100

统一：

```text
official350 actor weights
fresh actor optimizer
fresh RCVT critic
fresh critic optimizer
fresh readiness
seed2026
same train protocol
```

评测同一 fixed613。

导航指标：

```text
SR
SPL
OSR
distance_to_goal / NE
path_length
```

policy health：

```text
action entropy
action frequency
rotation loop
repeated action n-gram
ever-near-goal-final-failure
STOP rate
```

---

# 43. Critic 日志

每 step 至少记录：

```text
critic/outcome_nll_v
critic/outcome_nll_q
critic/mean_mse_v
critic/mean_mse_q
critic/transport_kl
critic/old_mc_mse
critic/zero_baseline_mse
critic/mean_baseline_mse
critic/skill
critic/readiness_gate
critic/js_mean
critic/js_p10/p50/p90
critic/v_mean/std
critic/q_mean/std
critic/success_prob_v/q
critic/q_minus_v_mean
critic/residual_logit_norm
critic/rho
critic/head_grad_norm
```

---

# 44. 按 action type 的 consequence 诊断

分别统计：

```text
FORWARD
LEFT
RIGHT
STOP
...
```

每类：

\[
E[Q-V]
\]

\[
E[KL(p_Q||p_V)]
\]

residual norm。

如果所有动作都 `Q≈V`，说明 action residual collapse，方法核心没有学到。

---

# 45. 不允许用 val613 搜超参

首轮固定：

```text
transport=.1
mean=.25
lambda=.90/.95/.98
tau=.25
rho=.05
width=32
```

若需调参，使用 train split 预先固定 critic diagnostic holdout。

613 只用于正式方法比较。

---

# 46. 消融矩阵

| ID | 方法 | 回答什么 |
|---|---|---|
| A | GRPO/V15 | strong baseline |
| B | SAPO-Fixed two-token | 原始 SAPO 迁移 |
| C | Independent scalar MC | 当前 control |
| D | Matched-width scalar MLP MC | 控制参数量 |
| E | Categorical independent V/Q | distribution 表示 |
| F | Residual Q + outcome | action-residual |
| G | Residual Q + transport | 核心 causal critic |
| H | G + readiness V/lambda | reliability credit |
| I | H + gated backbone sharing | Full RCVT |

要求：

- E vs D 控制 head capacity；
- G vs F 只差 transport；
- H vs G 只差 reliability credit；
- I vs H 只差 critic→backbone sharing。

---

# 47. 审稿逻辑漏洞必须堵住

### Distributional critic 不是新东西
不要 claim first distributional critic。

### Q=V+residual 也不是新东西
不要 claim residual decomposition 本身新。

真正核心是：

```text
autoregressive pre-action V
+ action-residual post-action Q
+ real-environment V-Q-V transport
+ reliability-controlled usage
```

### consistency ≠ correctness
由 previous-batch readiness 解决。

### distribution head 参数更多
用 matched-width scalar MLP control。

### remaining-turn 可能只学时钟
保留 position-only / clock-only baseline。

### Q residual 可能 collapse
记录 residual norm、Q-V、KL(pQ,pV)，按动作统计。

### critic gradient 可能伤 policy
`rho=.05*gate`，并做 detach vs gated-shared 消融。

### POMDP
论文统一写：

\[
V(c_t),\quad Q(c_t,a_t)
\]

不写 simulator true state。

### stochastic transition
JS 叫 transition agreement/surprise，不叫 epistemic uncertainty。

### current-batch leakage
readiness 严格 one-batch delayed。

---

# 48. 与现在 independent-MC 的关系

当前：

```text
independent V/Q
+ MC scalar supervision
+ lambda=.95
+ critic feature detach
```

必须跑完，它是 Control C。

可能结果：

1. C 提升：two-token/readout 很可能是旧 bottleneck；RCVT 还必须超过 C。
2. C critic MSE好但 policy不提升：说明“会预测 return”不等于“会产生好 credit”，正好支持 transport/reliability。
3. C critic自己也学不好：先不要跑 Full，先修 representation/target/data。

---

# 49. Codex 实现顺序

### Phase 1：纯数学/head
- `rcvt_critic.py`
- support/prior/residual Q
- CPU tests

### Phase 2：readiness/credit
- `rcvt.py`
- gate/JS/V_eff/lambda/GAE
- CPU tests

### Phase 3：generic hidden capture
- 去 two-token/FP32 依赖
- boundary test
- single-GPU forward smoke

### Phase 4：actor integration
- old scoring
- current critic loss
- separate critic optimizer
- rho gradient
- distributed sync

### Phase 5：checkpoint lifecycle
- actor/critic/readiness save/reload
- exact next-step reproduction

### Phase 6：10-step real smoke
通过后才 formal100。

---

# 50. Codex 禁止事项

1. 不修改/删除 official350。
2. 不修改/删除 best V15。
3. 不覆盖当前 independent-MC run。
4. 不覆盖旧4567权重。
5. 不改 GRPO baseline。
6. 不改变原 SAPO config 默认行为。
7. 不用 val613 调超参。
8. 不加 reward shaping。
9. 不加 GPT judge。
10. 不加 expert data。
11. 不加 group rollout。
12. 不加第二个 VLM critic。
13. NaN/overflow 不得吞掉继续。
14. 不跳过 smoke。
15. formal 不复用 smoke optimizer state。

---

# 51. Formal Run Acceptance Gate

只有全部满足才跑100：

```text
[ ] CPU unit tests pass
[ ] 2-rank critic test pass
[ ] label mean == MC
[ ] shift Bellman invariant
[ ] boundary无off-by-one
[ ] rho=0 critic不能改backbone
[ ] rho>0 critic能有限改backbone
[ ] current batch不能改变自己的gate
[ ] checkpoint reload exact
[ ] actor实际更新
[ ] critic实际更新
[ ] actor->vLLM sync verified
[ ] 10-step smoke no NaN
[ ] no atom overflow
[ ] no stale forward
```

---

# 52. 第一轮成功标准

不能只看 SR。

Critic：

- pre-update old critic skill >0；
- gate 合理从0逐步打开；
- transport JS 有下降趋势；
- action residual 非0且动作间有差异；
- feature critic 优于 clock-only baseline。

Policy：

- SR 不明显恶化；
- SPL 不发生路径效率崩坏；
- OSR→SR gap 不继续扩大；
- loop rate 不恶化；
- entropy 不突然 collapse。

若 critic 很好、policy 变差，优先检查：

```text
rho过大
lambda adaptation过强
V_eff gate定义
policy/critic gradient interference
```

不要先加新 module。

---

# 53. 论文只写两个贡献

## Contribution 1：Causal Outcome Critic

\[
\boxed{
V_t
\xrightarrow{action\ residual}
Q_t
\xrightarrow{Bellman\ outcome\ transport}
V_{t+1}
}
\]

## Contribution 2：Reliability-Controlled Critic Usage

历史 out-of-sample calibration gate：

\[
g_k
\]

统一控制：

1. V baseline 进入 policy credit；
2. adaptive \(\lambda_t\)；
3. critic gradient 回流 shared backbone。

一句话：

> The critic is allowed to influence the actor only to the extent that it has demonstrated predictive skill on previously unseen on-policy batches.

---

# 54. 最终训练伪代码

```python
actor = QwenVL(...)
critic = RCVTOutcomeCritic(...)
readiness = ReadinessState()
actor_opt = ...
critic_opt = Adam(critic.parameters(), lr=1e-4)

for batch in train:

    # A. single-rollout
    traj = rollout(actor, n=1)

    # B. pre-update frozen scoring
    with torch.no_grad():
        old_logp, vh_old, qh_old = score_and_capture(actor, traj)
        old_pv, old_pq = critic.distributions(vh_old, qh_old)
        old_v = critic.mean(old_pv)
        old_q = critic.mean(old_pq)

    labels = build_outcome_labels(traj)
    G = build_mc_return(traj)

    # C. current batch uses previous readiness only
    g = readiness.gate()

    # D. old transition agreement
    teacher_old = shift(old_pv[:, 1:])
    js = normalized_js(old_pq[:, :-1], teacher_old)
    agreement = exp(-js / tau_js)

    lambda_ready = (
        lambda_high
        - agreement * (lambda_high - lambda_low)
    )

    lambdas = (
        (1-g) * lambda_base
        + g * lambda_ready
    )

    # E. gated baseline
    v_eff = g * old_v

    delta = (
        reward
        + gamma * (1-done) * next(v_eff)
        - v_eff
    )

    adv = reverse_gae(delta, lambdas, done, mask)
    adv = normalize_valid_turns(adv)
    token_adv = broadcast_to_actions(adv)

    # F. current update
    rho = rho_max * g

    actor_opt.zero_grad()
    critic_opt.zero_grad()

    new_logp, vh, qh = forward_and_capture_with_grad(actor, traj)

    vh_c = stopgrad(vh) + rho * (vh-stopgrad(vh))
    qh_c = stopgrad(qh) + rho * (qh-stopgrad(qh))

    pv, pq = critic.distributions(vh_c, qh_c)

    policy_loss = ppo_loss(new_logp, old_logp, token_adv)

    L_out = outcome_ce(pv, pq, labels)

    v = critic.mean(pv)
    q = critic.mean(pq)
    L_mean = normalized_mc_mse(v, q, G)

    L_trans = transport_kl(
        teacher_old.detach(),
        pq[:, :-1]
    )

    critic_loss = L_out + .1*L_trans + .25*L_mean

    total_loss = policy_loss + critic_loss
    total_loss.backward()

    actor_opt.step()

    average_replicated_critic_grads()
    clip_critic_grad_norm(1.0)
    critic_opt.step()

    # G. update state only for NEXT batch, using PRE-UPDATE predictions
    readiness.update(
        old_v=old_v,
        old_q=old_q,
        mc=G,
        mask=turn_mask,
    )

    log_metrics(...)
```

---

# 55. Codex 完成后先汇报，不直接长跑

实现结束后先输出：

1. 修改文件清单；
2. 每个文件改动；
3. unit test 结果；
4. 2-rank test；
5. 10-step smoke 关键 metrics；
6. readiness one-batch delayed 证据；
7. rho=0 / rho>0 梯度验证；
8. actor→vLLM sync 证据；
9. checkpoint reload 证据；
10. 与本文档任何不一致处。

全部通过后才启动：

```text
official350
-> fresh formal +100
-> same fixed613
```
