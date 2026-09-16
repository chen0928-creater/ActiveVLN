# RCR 历史限幅：从 SFT 重跑 350 步

## 本次唯一算法变化

保留当前 G4、当前逐边残差拟合、`4p(1-p)`、原 sampler、RBS、reward、PPO 和评测。
不增加风险集覆盖率乘子 q，不增加辅助 loss、梯度投影或 CVaR。

每条边仍先在当前组的**剩余残差**上拟合 signed `beta_current`，再取：

```text
beta_used = min(max(beta_current, 0), max(history_lower, 0))
D = risk * 4p(1-p) * beta_used * (transition - p)
residual_next = residual - D
token_advantage = final_residual + token所属边的D
```

历史只限制当前正系数的幅度，不给当前组制造 transition 标签。
但它确实影响 actor credit，因此本版本是有状态算法，不再称“无历史信用”。
没有足够历史时，限幅为 0，信用回到当前 sampler 下的 task-GRPO；**并非切换为旧 V6 sampler**。
`A_task = residual + sum(D)` 及当前组经验残差方差不增加仍成立；这不是真实策略梯度无偏或 SR 不下降的保证。

## 历史统计与防泄漏

| 项目 | 本次设置 |
| --- | --- |
| 分层键 | milestone 类型 × B0–B4 × normal/RBS |
| RBS 长度桶 | 恢复源的 source_length_bin，不用被替换槽的桶 |
| 统计单位 | 一个 G4 对同一类型只贡献一个 signed beta 均值 |
| 负数与零 | 保留可识别 mixed 边的负系数和真实零系数 |
| 不纳入 | 同质 risk set、无独立 action span 的不可识别边、零 loss 诊断组 |
| 容量 | 每个分层键最近 32 个有效 group 观测 |
| 时效 | 仅保留年龄不超过 20 个 optimizer step 的观测 |
| 最低样本数 | 8 个 group；不足时限幅为 0 |
| 限幅统计 | 1000 次 group bootstrap 均值的 10% 分位数，截为非负 |
| 随机数 | 独立 NumPy Generator，seed 与训练 seed 相同，但不消费训练 RNG |
| 更新时序 | step 开始冻结历史；整批共享冻结值；actor 更新返回成功后提交观测 |

Bootstrap 下分位数是非平稳、相关组数据上的经验统计，不能写作严格 90% 置信保证。
不同来源的 normal 采样仍有选择偏差；本次不借此推断因果收益。
上游限幅变化会改变下游残差含义，短期窗口减轻但不消除该非平稳性。

## 保存和恢复

`residual_credit_stats.pt` 在原 checkpoint 流程内通过临时文件、fsync、原子替换保存。
新版本 schema 为 `activevln.residual_credit.v2`，`diagnostic_only=false`，包含：

- 完整信用配置；已提交 optimizer step；
- 每个分层键的 signed beta、group uid、产生步数；
- 独立 bootstrap RNG 状态。

未提交 actor 更新时禁止保存历史。新模式缺少历史状态或配置不一致时拒绝恢复。
关闭该功能时保留旧 v1 checkpoint 的严格兼容，不会因新增默认配置破坏旧实验恢复。
正式重跑从 SFT 开始，不迁移旧 RCR 的 optimizer 或历史。

## 运行配置不变

- 模型：Qwen2.5-VL-3B_sft_r2r_envdrop_multiturn。
- 训练：350 optimizer steps，seed2026，原 8×G4 与原有重采设置。
- GPU：0、1 为 Habitat；2、3 为训练，全部在用户授权的 0–3 内。
- 评测：原固定 stratified613 seed5552，官方评测路径，chunks16、生成 seed2026，其他采样设置沿用。
- 每 50 步评测和保存；沿用现有 best+latest 续训保留流程，最后仅留最优可恢复 checkpoint。
- 沿用 6 步保存→恢复至12步的短预检，通过后正式从 SFT step0 跑350。预检权重删除、证据保留。
- 历史稀疏时预检允许局部信用为0，但必须有可识别历史观测且真实 actor 更新正常；非零限幅数学路径另由 CPU 测试覆盖。

启动：

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/run_activevln_residual_credit_history_350_controller.sh
```

新目录标签 `20260907_rcr_historycap_v1`，不覆盖旧实验。
日志增加每条边的当前 signed beta、历史 group 数、均值、下分位数、年龄、限幅后 beta、是否 ready；记录限幅边数及每步提交的历史观测数。
这些数据用于判断“限幅是否过强、哪个桶长期冷启动”，不能仅凭局部信用减少宣称效果更好。

## 旧权重清理范围

用户于本轮要求删除被替换实验的权重。仅删除：

`/userdata/chenkq/rae_vln/logs/activevln_residual_credit/activevln_residual_credit_sft_seed2026_step350_official613_20260906_rcr_v1/checkpoints/global_step_50`

约 58 GB。保留旧 step0/50 评测、rollout 和信用日志；不触碰 SFT、官方 RL 权重或其他用户文件。
