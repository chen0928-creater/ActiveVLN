# Residual Credit Redistribution GRPO：本次实现与运行规格

更新日期：2026-09-06。以本文件和新实验的 source_snapshot 为准，不把旧 V6/V15/V16 的运行说明混用。

## 1. 已确认的实验起点

原方案要求的 step300 完整状态已删除，旧 best_checkpoint 为断链，不能冒充同状态续训。用户已确认改为：**从原始 SFT 开始，训练350步**。

本次不是“在 V15 350 最优权重上再训练”，也不是接上 V16。

目标是假设检验：保留任务学习与边际采样，把任务优势中可由局部转移解释的部分归还对应动作区间，减少正确中间动作被最终失败一起惩罚。不能预先保证 SR 单调上升、超过历史结果或达到论文录用标准。

## 2. 算法：只重分配，不相加

每个完整当前策略 G4，在原 reward / GRPO 已经得到标量 `A_task` 后，按物理 milestone 顺序处理各 edge：

```text
r = A_task
对每条 edge：
    只取已经进入该 edge risk set 的当前四条分支
    p = transitioned / at_risk
    beta_raw = mean(r | T=1) - mean(r | T=0)
    beta = max(beta_raw, 0)
    balance = 4*p*(1-p)
    D = risk * balance * beta * (T-p)
    r = r-D

A_task = r_final + sum(D)                 # 逐轨迹恒等式
A_token = r_final + D_of_owning_segment   # 不再 A_task + D
无局部归属的有效 actor token = r_final
非 actor token = 0
```

同质 risk set、负 beta、无可分离动作区间的 edge 不提取 D。负 beta 不是把失败轨迹优势全部置零；任务残差仍保留。没有 warmup 步数切换、额外 lambda、跨历史 credit posterior、额外 rollout、第二次 backward、critic 或 SFT。

`balance` 是当前小组的平衡缩减系数，不是统计置信界。经验残差方差下降及上述分解恒等式，不等于无偏 policy gradient、token 总优势守恒或 unseen SR 必然改善。先验“早期必定 task-only”不成立：只要当前组已有正关联的 mixed 转移，局部信用即可非零。

## 3. 这次修正的边界漏洞

| 风险 | 实现处理 |
|---|---|
| 用原始 A_task 反复拟合多个 milestone，重复解释同一结果 | 后一个 edge 只拟合前一步剩余 residual |
| 同一 chunk 完成多个 milestone，却把同一 token 重复计入 | 按决策 chunk 唯一归属；不可分离 edge 全组不拟合，记录原因；真正 overlap 直接报错 |
| 进入目标区的 chunk 也含入口前动作，被错误当作纯终点后缀 | terminal 从确认 entry 后的**下一次决策**开始；entry 与 STOP 同 chunk 无法分开时，不凭空生成 span |
| 路线漫游与 terminal 后缀双重归属 | 导航信用在首次 goal entry 处截止，terminal 是最后一个 edge |
| replay/观测/padding 得到策略信用 | 保留原 actor mask，检测 replay overlap；局部 span 内必须全部为有效 actor token |
| 历史 anchor 或不同起点混入当前 G4 | 检查 episode、plan、prefix 完成状态；RBS 必须同 candidate 且 branch index 0–3 的四条新 suffix |
| 原本零 loss 的诊断分支被复活 | actor support 不全时该组不做局部拟合，不改变原 mask |
| 各 rank/microbatch 分别拟合产生不同统计量 | 在 trainer 完整 batch、原 GRPO 之后且 learner 分片之前计算 |
| 残差目标与旧 additive/CVaR/投影路径同时启用 | 配置互斥检查；旧 actor 路径全部关闭 |
| 恢复后悄悄改变 credit 配置 | checkpoint 记录 schema/mode/shrinkage/step；恢复时逐项校验 |

物理事件只用于当前训练数据，不新增语言解析器、判题 LLM 或验证集反馈。这里的 segment 是**物理 milestone/action chunk**，不能在论文中直接称为已证明的语义 subgoal。

## 4. 采样和训练参数

| 项目 | 本次配置 |
|---|---|
| 模型起点 | Qwen2.5-VL-3B_sft_r2r_envdrop_multiturn |
| 训练集 | r2r_4000_train.parquet，seed=2026 |
| 训练步数 | 350 optimizer steps |
| 每步初始样本 | 8 episode groups × G4；不是只生成32条总成本，原 retry 成本仍记录 |
| Frontier | V15 moving_anchor_v6 + marginal gate；0/1/2槽逻辑不改 |
| V16 residual gate / optimistic lease | 关闭，避免同时换数据调度 |
| AMR/RBS | 保留 V15 四条新 suffix，最多替换一个 first-retry 组；strict replay validation 保留 |
| rollout预算 | 沿用 `min(2*GT,120)`、40 turns、max_sample_attempts=2，不改成固定60 |
| rollout温度 | 1.2，group size=4 |
| 学习率 | 1e-6，沿用原优化器及scheduler |
| PPO | 原 token-mean、mini-batch=8、每GPU micro-batch=1、clip low=0.2/high=0.28 |
| KL / entropy | 原 KL loss关闭、系数0，entropy系数0 |
| 新 actor 信用 | residual；shrinkage=true；原 task reward 不变 |
| 旧 structural/Bridge/flow additive | 全部关闭，仅物理事件记录开启 |
| PAC/Route-CVaR/梯度投影 | 全部关闭；V15 原来的 PAC 已是诊断模式，这次也不支付无用 anchor forward |
| GPU | 0、1为Habitat；2、3为训练。评测时0、1为Habitat，2、3为vLLM |
| 显存策略 | 已验证的SDPA、gradient checkpointing、activation offload，rollout vLLM比例0.40 |

没有为本方法偷偷换 LoRA、量化优化器、action scoring 或 detached learner prefix KV。新增 residual 运算是 CPU/no_grad 小张量计算，不引入额外模型图。仍需用真实GPU smoke验证显存，不能由CPU测试保证不OOM。

## 5. 官方评测与保存

- 固定 `r2r_val_unseen_stratified613_seed5552.parquet`，不是旧500，也不是本次直接评1839。
- 原官方 `eval_vlnce.py` 路径：temperature=0.2、top_p=0.8、max_turns=120、chunks=16、vLLM seed=2026。
- step0及50/100/150/200/250/300/350评测；逐episode原子结果、精确ID集合校验、最多3次失败重试，完成样本不重复补写。
- 每50步完整保存后再评测。训练中保留 best + 当前可恢复状态，落盘与评测期间可临时有第三份；结束后仅保留本实验最优完整状态。不会删旧实验最优、官方RL或SFT。
- best 仍包含模型、optimizer、scheduler/RNG extra state、dataloader、Frontier、AMR rank状态及 RCR provenance marker。RCR本身无跨步拟合状态。
- 旧脚本文件名中的 `official500` / `best_official500.json` 是兼容名称，本次实际ID数量必须为613。

注意：613开发集会用于选checkpoint，不是独立最终测试。最终论文仍需最优模型与baseline在同1839、同chunks/seed协议下比较，并报告多种子不确定性。不能直接用它替代旧full指标。

## 6. 检查与自动运行顺序

1. CPU单测：28项已通过，覆盖纯公式、mask、分组、历史隔离、RBS新分支约束、边界与随机分解。
2. 读取既有 V16 日志，对224个真实组检查事件/span格式：全部通过。该检查使用合成优势，**仅证明格式兼容，不是效果证据**。
3. 12步GPU预检：SFT→6，保存完整状态，真实恢复6→12。预检与正式训练目录独立，使用同训练超参数。
4. 检验8×G4、非零局部信用、分解/mask恒等、有限actor loss/梯度、checkpoint和恢复日志；不通过就停止，不自动消耗350步。
5. 通过后删除仅这次预检的 step6/12 大checkpoint，保留预检日志证据；从原始SFT全新开始正式350步。

预检没有放宽AMR条件来“凑成功”；若没有出现AMR组，只能称该路径未在此次GPU预检触发，不能假装所有随机分支都测过。既有严格replay检查会继续覆盖正式训练。

## 7. 证据日志

`checkpoints/residual_credit_evidence.jsonl` 每步记录：当前G4的K、长度桶、来源、风险集、transition、p、beta_raw/positive、balance、D_raw/D、每次残差变化、分解误差、token归属与能量、终点edge、不可分离edge、任务/最终advantage余弦和token符号变化。

额外记录“完成物理转移但最终失败”的token负优势能量（原task与最终credit），用于检查是否减少误惩罚。**这不是已证明正确的指令前缀，也不是梯度余弦或因果效果。**

保留原 rollout.jsonl、length_frontier.jsonl、训练分阶段耗时/动作/token/显存日志和逐episode官方评测。新的 simulator_actions 字段汇总 env_local_step + discarded_simulator_actions；论文总成本还需按原交互账本去重核对，不能把新日志简单求和当精确GPU费用。

不加入跨历史actor统计EMA。`residual_credit_stats.pt` 是 diagnostic_only 的版本/配置检查标记，不能控制梯度。

## 8. 文件及启动命令

新增：

- `verl/trainer/ppo/residual_credit.py`
- `tests/trainer/test_residual_credit.py`
- `tools/rbs/validate_residual_credit_smoke.py`
- `scripts/run_activevln_residual_credit_350_controller.sh`

接入：`ray_trainer.py`、官方训练yaml、现有训练入口与350控制脚本。没有更改 evaluator、actor PPO公式、模型或数据集。

```bash
cd /userdata/chenkq/rae_vln/code/VLN/ActiveVLN
CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/run_activevln_residual_credit_350_controller.sh
```

必须在tmux中运行。启动器会再次检查0123，若被占用则退出，不杀任何现有进程。正式根目录：

```text
/userdata/chenkq/rae_vln/logs/activevln_residual_credit/
  activevln_residual_credit_sft_seed2026_step350_official613_20260906_rcr_v1/
```

本文件写入时：CPU检查已通过；GPU预检/正式评测尚未完成。以 controller_state.txt、训练日志和评测 metrics.json 为运行事实来源。
