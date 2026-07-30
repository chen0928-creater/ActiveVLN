# Step300 vs Step350：终点距离与轨迹长度

本次统计只读现有日志和 `rollout.jsonl`，使用单线程低优先级 CPU，没有启动 GPU 或影响其他进程。

## 先看同一 unseen500 验证批次

训练日志保存了每 50 step 的验证 aggregate 指标；step300 和 step350 使用同一验证配置/同一 500 条 unseen 评估批次，但没有保存逐 episode 结果。

| 指标 | step300 | step350 | step350 − step300 |
|---|---:|---:|---:|
| SR | 48.2% | 47.4% | -0.8 pp |
| 平均终点距离 | 5.486 m | 5.788 m | **+0.302 m** |
| 平均轨迹长度 | 58.860 actions | 51.552 actions | **-7.308 actions（-12.4%）** |

因此，对同一 500 条验证批次的总体结果可以说：**step350 的轨迹更短，但没有更靠近终点，反而平均远了约 0.30 m。**

## 成功/失败 episode 子集为什么不能从当前文件精确拆出

当前验证日志只有 `SR`、`distance_to_goal/mean`、`episode_len/mean` 等 aggregate，没有 500 个 episode 的 `task_success`、终点距离和轨迹长度明细；同时当前实验目录只保留了 `global_step_300` checkpoint。因此无法从现有产物得到：

- step300 与 step350 同一 episode 的成功→失败/失败→成功转换；
- 成功 episode 条件下的平均终点距离和平均轨迹长度；
- 成功子集的 paired bootstrap。

不能用 aggregate mean 或 SR 反推成功子集均值。

## 现有训练 rollout 的非配对代理

下面是 `rollout.jsonl` 中 step300/350 各自 32 条训练分支的统计。`distance_to_goal` 是最终终点距离，`env_local_step` 是实际环境动作数；每一步只有 8 个 source episode、每个 episode 有 4 条分支，且两步的 episode_id 不相同，所以这不是 500 episode paired comparison。

| step | outcome | branches | unique episode_id | 平均终点距离 | 中位终点距离 | 平均动作数 | 中位动作数 |
|---|---|---:|---:|---:|---:|---:|---:|
| 300 | success | 14 | 8 | 1.298 m | 1.289 m | 29.57 | 28.5 |
| 300 | failure | 18 | 8 | 10.777 m | 10.493 m | 45.89 | 50.5 |
| 350 | success | 17 | 8 | 0.816 m | 0.610 m | 37.82 | 37.0 |
| 350 | failure | 15 | 8 | 8.655 m | 7.444 m | 41.13 | 39.0 |

这个小样本代理显示：

- 成功分支：step350 终点平均近 **0.482 m**，但动作数平均多 **8.25** 步；
- 失败分支：step350 终点平均近 **2.12 m**，动作数平均少 **4.76** 步；
- 全部训练分支：终点平均近 **2.14 m**，动作数平均只多 **0.625** 步。

所以从训练分支看，成功轨迹是“更接近但更长”，不是“更接近且更短”。这不能与验证 aggregate 直接等同，因为训练 rollout 不是同一批 500 条 episode，且包含 RBS 分支。

## 复现

- 分析脚本：[compare_step300_350_trajectory_stats.py](/userdata/chenkq/rae_vln/code/VLN/ActiveVLN/tools/rbs/compare_step300_350_trajectory_stats.py)
- JSON 结果：[/userdata/chenkq/tmp/step300_350_trajectory_stats_20260724.json](/userdata/chenkq/tmp/step300_350_trajectory_stats_20260724.json)

如果要得到你截图中真正的成功/失败子集统计，下一次必须在 step300 和 step350 都对同一 500 条 unseen episode 保存逐 episode JSON，例如 `episode_id, task_success, final_distance, episode_len`；然后才能做成功子集均值、转换矩阵和 paired bootstrap。
