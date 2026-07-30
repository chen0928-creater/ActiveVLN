# Online RBS-GRPO350：额外四项诊断

本报告继续使用同一份 CPU-only、去重后的有效训练链：原始 399 行 rollout 按 logical step 最后一次保留，得到 step 1–350；每个 step 严格重建为 8 个 group、每组 4 个分支。没有启动 GPU，也没有修改或停止任何进程。

## 1. step300/350 episode 成功转换与 paired bootstrap

当前产物不能对验证集做逐 episode paired bootstrap：训练 rollout 不是验证集，而且 step300 与 step350 的训练 `episode_id` 各有 8 个、交集为 **0**。训练日志只保存验证 aggregate 指标，没有保存 500 个 unseen episode 的成功向量。

| 数据 | step300 | step350 | 结论 |
|---|---:|---:|---|
| 训练 rollout unique episode_id | 8 | 8 | 不是同一批 episode |
| 两步 episode_id 交集 | — | — | 0，无法定义成功转换 |
| 验证 SR（unseen500 aggregate） | 48.2% | 47.4% | Δ = -0.8 pp |
| paired bootstrap | — | — | 不可用 |

要得到“成功→失败、失败→成功、保持成功/失败”和 paired bootstrap 95% CI，需要分别对 step300 与 step350 checkpoint 保存同一批 500 个 episode 的逐 episode `task_success`，再按 episode_id 配对重采样。当前不能从两个 aggregate SR 反推出这些转换。

## 2. 4/4 group 的 reward component 分解

每个 rollout 的 `reward_components` 均严格满足：

```text
total_reward = ndtw_reward + success_reward
```

在全部 373 个 4/4 group、1492 个成功分支中，`ndtw_reward` 合计 **0**，`success_reward` 合计 **14841.918**，component share 为 **0% / 100%**。因此本次 4/4 group 的 outcome reward 完全由 success reward 决定，没有额外的 nDTW 分量。

| window | 4/4 groups | ndtw mean / group | success mean / group | ndtw share | success share |
|---|---:|---:|---:|---:|---:|
| 1–50 | 28 | 0.000 | 39.662 | 0% | 100% |
| 51–100 | 26 | 0.000 | 35.792 | 0% | 100% |
| 101–150 | 44 | 0.000 | 39.659 | 0% | 100% |
| 151–200 | 51 | 0.000 | 38.478 | 0% | 100% |
| 201–250 | 70 | 0.000 | 40.326 | 0% | 100% |
| 251–300 | 73 | 0.000 | 39.748 | 0% | 100% |
| 301–350 | 81 | 0.000 | 41.593 | 0% | 100% |

## 3. 各 k/4 group 的 actor-loss / advantage / token 贡献

这里需要严格区分三个概念：

- **actor-loss token exposure**：该 k/4 group 的最终 `policy_loss_tokens` / 全部 `policy_loss_tokens`。这是 prefix 排除、zero-success mask 后的精确 token 暴露比例，但不是 PPO loss 数值比例。
- **|advantage| token mass**：按代码 `compute_grpo_outcome_advantage` 重建 `(reward - group_mean)/(unbiased_group_std + 1e-6)`，再乘最终 policy-loss token 数后的绝对值占比。这是 outcome-advantage 的精确重建统计。
- **真实 actor loss**：无法从当前 JSONL 恢复，因为没有 old/new per-token log-prob；不能把 token exposure 称为真实 loss contribution。

下表每个单元格为 **`token exposure % / |advantage|·token %`**。0/4 组在本配置中被 mask，两个数均为 0。

| window | 0/4 | 1/4 | 2/4 | 3/4 | 4/4 |
|---|---:|---:|---:|---:|---:|
| 1–50 | 0.00 / 0.00 | 47.77 / 46.54 | 25.21 / 27.13 | 20.57 / 20.12 | 6.45 / 6.22 |
| 51–100 | 0.00 / 0.00 | 47.34 / 45.33 | 31.01 / 32.88 | 15.51 / 15.56 | 6.14 / 6.24 |
| 101–150 | 0.00 / 0.00 | 41.69 / 39.71 | 28.53 / 30.22 | 18.95 / 19.09 | 10.83 / 10.98 |
| 151–200 | 0.00 / 0.00 | 36.30 / 34.55 | 31.97 / 33.80 | 20.18 / 20.29 | 11.54 / 11.35 |
| 201–250 | 0.00 / 0.00 | 28.39 / 26.81 | 32.68 / 34.72 | 23.26 / 23.42 | 15.67 / 15.05 |
| 251–300 | 0.00 / 0.00 | 35.65 / 33.57 | 30.95 / 33.02 | 16.70 / 16.82 | 16.70 / 16.59 |
| 301–350 | 0.00 / 0.00 | 30.70 / 28.73 | 23.47 / 25.19 | 26.85 / 27.61 | 18.98 / 18.48 |

全 350 step 合计：1/4 group 占 **37.96% token / 36.12% advantage mass**，2/4 占 **29.16% / 31.04%**，3/4 占 **20.36% / 20.51%**，4/4 占 **12.52% / 12.33%**。虽然 4/4 group 的数量和 SR 后期上升，但它们的 actor token 暴露仍只有约 12.5%，主要训练信号来自 mixed group。

## 4. mixed group 的成功—失败 reward inversion

定义严格 inversion 为：同一 mixed group 内，某个成功分支的 `total_reward` 严格低于某个失败分支。平局另计，不算 inversion。

| window | mixed groups | success–failure pairs | strict inverted pairs | inversion pair rate | inversion group rate |
|---|---:|---:|---:|---:|---:|
| 1–50 | 297 | 974 | 0 | 0% | 0% |
| 51–100 | 296 | 988 | 0 | 0% | 0% |
| 101–150 | 291 | 964 | 0 | 0% | 0% |
| 151–200 | 300 | 1002 | 0 | 0% | 0% |
| 201–250 | 286 | 969 | 0 | 0% | 0% |
| 251–300 | 258 | 873 | 0 | 0% | 0% |
| 301–350 | 266 | 874 | 0 | 0% | 0% |

全量 6644 个 success–failure pair 中，strict inversion **0**、平局 **0**。也就是说，当前 reward 设计对成功/失败的排序没有出现反转；之前的 SR 回落不是由“成功分支被失败分支 reward 反超”造成的。

## 复现脚本与结果

- 分析脚本：[analyze_online_rbs_extra_diagnostics.py](/userdata/chenkq/rae_vln/code/VLN/ActiveVLN/tools/rbs/analyze_online_rbs_extra_diagnostics.py)
- JSON 结果：[/userdata/chenkq/tmp/online_rbs_extra_diag_20260723.json](/userdata/chenkq/tmp/online_rbs_extra_diag_20260723.json)

脚本使用项目 Python、`CUDA_VISIBLE_DEVICES=''`、单线程环境变量、`nice -n 19` 与 `ionice -c3` 执行。
