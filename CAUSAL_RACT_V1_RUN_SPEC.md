# Causal-RACT v1：实现与正式运行规格

## 训练目标

本轮从官方 ActiveVLN SFT 权重开始跑 350 optimizer steps。它只验证
Causal-RACT 本身，不与旧 RBS、Frontier、PAC、恢复采样或 SFT 辅助损失混合。

每个 episode group 固定为两个独立 root tree，每棵 tree 包含两个 sibling：

```text
group (B=4)
├── tree 0: child 0 + child 1
└── tree 1: child 0 + child 1
```

- 分支时刻在 rollout 前由 seed、global step、prompt index 和 tree id 决定；
- 分支时刻不读取实际奖励、成功与否或已走出的轨迹长度；
- 分支前 child 0 生成动作，child 1 在独立环境中物理执行完全相同的动作；
- replay 的 response token 只作为 child 1 上下文，actor mask 恒为 0；
- 分支前严格比对物理 state signature 和完整模型上下文 hash；
- 分支后两个 sibling 使用不同、可复现的 vLLM request seed 独立采样；
- 分支前终止时，child 0 保留为普通 root，child 1 判为无效且 return/loss 均为 0。

## Advantage 与更新

- 训练 reward 保持 ActiveVLN 的连续 `weighted_success_ndtw` 接口，本轮配置为
  `success_reward_base=15`、`ndtw_reward_base=0`；task success 只用于统计；
- prefix 使用 tree/root leave-one-out credit；
- suffix 使用同一 tree 内 sibling leave-one-out credit；
- prefix 与 counterfactual suffix actor mask 严格不重叠；
- prefix 和 suffix 共用上一个完整窗口冻结的 raw-return scale；
- 每个 optimizer step 仍只有一次标准 PPO backward。

本版不做 gradient projection。原因是 prefix/CF 梯度负余弦本身不能证明总更新会伤害
未来行为。先被动保存 prefix/CF 的 loss、KL、clip fraction、token、entropy、return、
advantage、动作序列和分支状态证据，后续只有在它们能预测真实回归时才引入约束。

## 正式配置

```text
起点：Qwen2.5-VL-3B ActiveVLN SFT
训练集：r2r_4000_train.parquet
训练：350 optimizer steps
group：8 prompts/step × 4 rollouts
训练采样：temperature=1.2
验证集：固定 seed=2026 的 val_unseen 500 条
验证：每 50 step，官方 n=1、do_sample=false、temperature=0.2
选择：val/nav/sr 最大，只保留一个最优完整 checkpoint
GPU：0,1 Habitat；2,3 trainer
seed：2026
```

完整 checkpoint 包含 actor/model、optimizer、extra state、data/RNG 状态和
`causal_ract.pt` 冻结尺度窗口，支持同一实验目录内精确续训。

## 证据与资源记录

`checkpoints/causal_ract_evidence.jsonl` 每步保存：

- branch stratum/target/propensity/reached/valid；
- tree/child/uid、物理 state key、policy-context hash、逐 turn seed；
- raw return、task success、prefix/CF advantage；
- prefix/CF old log-prob、entropy 和 actor token；
- decoded/context token、simulator actions、decode/env time、轨迹动作；
- prefix/CF PG loss、KL、clip fraction 和总 actor grad norm（训练日志）。

运行目录的 `reproducibility/` 还会保存代码快照、选定 diff、Git 状态、Python
依赖、数据和配置 hash。

## 1-step 烟测

正式启动前的完整烟测通过：32 行、8 个 episode、严格 2×2；5 棵 tree 到达分支，
11 个提前终止 shadow 正确无效；所有命中分支的物理 key 与上下文 hash 成对一致。
prefix/CF actor token 分别为 4215/1098，完整 PPO update 和 checkpoint 均成功。
