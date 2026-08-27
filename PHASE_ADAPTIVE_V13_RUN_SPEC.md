# Phase-Adaptive V13：V6 快速获取 + V9 后期结构信用

## 已有实验依据

这版不是继续修 V12 的投影参数，而是只组合两个已经在同一官方 613
协议上得到正结果的路径：

| 路径 | 起点→终点 | SR变化 | 已验证作用 |
|---|---:|---:|---|
| Moving-Anchor V6 | SFT step0 36.542% → step50 43.230% | +6.688 pp | 前期快速能力获取 |
| 普通 V6 continuation | step350 48.124% → step400 47.471% | -0.653 pp | 成熟后继续原目标会退化 |
| Structural-Milestone V9 | 同一step350 48.124% → step400 50.408% | +2.284 pp | 后期局部结构信用有效 |
| 投影式 V12 | SFT step0 37.684% → step50 39.641% | +1.958 pp | 未继承V6快速获取 |

V12 前73步有69步结构目标活跃、31步执行冲突投影。平均投影系数只有
0.0072，因此负结果不能只解释为投影公式错误；更直接的问题是结构目标从
step0就持续参与更新。V13 同时删除前期结构更新和全部结构梯度投影。

## 两个自动阶段

### 1. `acquire`：完全继承 V6

- Moving Main/Probe、Navigation AMR/RBS、动态重采、reward、PPO和Route-CVaR
  全部保持 V6 配置；
- milestone tracker只记录诊断；
- `effective structural lambda = 0`，结构token进入actor loss的数量必须为0；
- 不创建第二次结构 backward，不保存梯度snapshot，不计算/执行投影。

### 2. `structural_refine`：启用原始 V9 单次反传信用

- 在普通GRPO token advantage上直接加V9的有序里程碑segment advantage；
- 使用同一次actor backward；
- `lifecycle_enable=false`，保留得到50.408%的V9定义，不使用V11/V12稀疏
  K3/K4效率目标；
- Frontier仍只按task-success信号移动，结构目标不能改变自己的采样分布。

## 自动切换依据

只读取最近50步 Uniform/reference initial groups，不读取Frontier自身结果，也
不读取613验证集。对每个group：

```text
K=1/2 -> acquisition=-1
K=3/4 -> mature=+1
K=0   -> 0
```

在同一多项分布内估计：

```text
P(mature_share >= acquisition_share)
```

当“acquisition仍占优势”无法达到现有控制器的80%置信度，并连续满足现有
`promotion_windows=2`个窗口，自动进入 `structural_refine`。若该证据连续
`rollback_windows=3`个窗口消失，则回到 `acquire`；复用现有10步cooldown。
没有新增step阈值、验证集反馈或奖励系数。

将历史 V6 的 reference rows 离线回放，该规则直到 step310 都保持 acquire，
step320第一次满足、step330连续第二次满足并触发。它因此保留已经验证的前期
V6路径，并在接近V6后期能力组成时自动转入V9路径。

## 不变的安全约束

- replay后物理状态、RGB/模型上下文、历史动作严格一致；
- replay prefix actor loss永远为0；
- 每步8个initial groups、每组4条、相同LR/reward/budget/seed；
- 官方613、temperature 0.2、top-p 0.8、120 turns、16 chunks；
- 每50步评测，保留官方613最优和当前可恢复checkpoint；
- phase、Frontier队列/RNG、AMR buffer、Route-CVaR memory随checkpoint恢复。

## 关键证据日志

`structural_milestone_evidence.jsonl` 每步额外记录：

- phase、切换/回退决定与连续窗口计数；
- reference K0--K4、acquisition/mature share及其概率；
- 诊断结构token数与真正进入actor的结构token数；
- effective lambda必须在acquire为0；
- 不应生成 `structural_gradient_evidence.jsonl`。

启动：

```bash
bash scripts/run_activevln_phase_adaptive_v13_350_controller.sh
```
