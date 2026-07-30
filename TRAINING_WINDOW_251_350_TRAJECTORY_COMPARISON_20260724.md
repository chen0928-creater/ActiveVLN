# 训练窗口 251–300 vs 301–350：成功轨迹差异

这里统计的是你这次 GRPO 训练产生的 rollout，不是 unseen500 验证集。每个窗口 50 step × 32 分支 = 1600 条训练分支，`distance_to_goal` 是最终终点距离，`env_local_step` 是实际环境动作数。

两窗口的 episode_id 几乎不重叠：251–300 有 359 个，301–350 有 364 个，交集只有 1 个。因此这是非配对的训练分布趋势，不能当作同一 episode 的 paired 比较。

## 结果

| window | outcome | branches | success rate | 平均终点距离 | 中位终点距离 | 平均动作数 | 中位动作数 |
|---|---|---:|---:|---:|---:|---:|---:|
| 251–300 | all | 1600 | 47.69% | 4.820 m | 2.724 m | 41.75 | 41.5 |
| 251–300 | success | 763 | — | 1.082 m | 0.894 m | 36.49 | 36.0 |
| 251–300 | failure | 837 | — | 8.227 m | 7.363 m | 46.55 | 52.0 |
| 301–350 | all | 1600 | 53.75% | 4.307 m | 2.048 m | 40.62 | 40.0 |
| 301–350 | success | 860 | — | 1.002 m | 0.819 m | 35.79 | 35.0 |
| 301–350 | failure | 740 | — | 8.147 m | 7.141 m | 46.23 | 50.0 |

## 301–350 相对 251–300

- 成功分支数：763 → 860，成功率 **+6.06 pp**；
- 成功分支平均终点距离：1.082 → 1.002 m，约近 **0.080 m**；
- 成功分支平均动作数：36.49 → 35.79，约短 **0.69 步**；
- 失败分支平均终点距离：8.227 → 8.147 m，约近 **0.080 m**；
- 失败分支平均动作数：46.55 → 46.23，约短 **0.33 步**；
- 全部分支平均终点距离：4.820 → 4.307 m，约近 **0.513 m**；
- 全部分支平均动作数：41.75 → 40.62，约短 **1.13 步**。

因此，按你指定的训练窗口看，**301–350 的成功轨迹平均更接近终点，也略短一些**。但差异很小（成功轨迹约 0.08 m、0.69 步），而且窗口间几乎不是同一批 episode，不能据此宣称模型在固定 episode 上显著改善。

这与同一 unseen500 的 aggregate 结果并不矛盾：验证集 step350 的平均终点距离反而比 step300 远 0.302 m，而训练 rollout 和验证 rollout 的 episode、采样温度、是否 RBS 都不同，不能混为一个指标。

## 复现

- 分析脚本：[compare_training_window_trajectory_stats.py](/userdata/chenkq/rae_vln/code/VLN/ActiveVLN/tools/rbs/compare_training_window_trajectory_stats.py)
- JSON 结果：[/userdata/chenkq/tmp/training_window_251_350_trajectory_stats_20260724.json](/userdata/chenkq/tmp/training_window_251_350_trajectory_stats_20260724.json)
