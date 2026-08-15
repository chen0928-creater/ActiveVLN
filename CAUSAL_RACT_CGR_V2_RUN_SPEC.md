# Causal-RACT-CGR v2：运行规格与安全约束

## 修复目标

v1 的前 50 步暴露了两个训练侧问题：只有两个独立 root，且按固定 40-turn
预算分层导致中、晚分支大量不可达。最终平均每组仅 2.69 条有效 rollout，约 47%
group 为全失败。v2 在不改变模型、优化器、训练集和 reward 的前提下修复信号密度。

## 每组结构

初采固定为：

```text
root 0: independent
root 1: independent
root 2: independent owner ─┬─ owner suffix
                           └─ same-state sibling suffix
```

- 共 3 个独立 root，第四条只复用 root 2 的分支前动作；
- sibling replay token 的 actor mask 始终为 0；
- 分支时严格比较物理 state signature 和完整多模态策略上下文 hash；
- 分支之后两条 suffix 使用不同的确定性 request seed；
- 分支深度只使用 rollout 前已知的 GT action length：先换算 GT turn，再取前 50%，
  并限制为最多前 6 turns，不能读取当前 reward、采样动作或未来终止结果；
- 若 owner 在分支前终止，shadow 无效，但仍保留 3 个独立有效 root。

## 官方全失败重采样

恢复 ActiveVLN 官方的 `enable_dynamic_sampling=true`、
`max_sample_attempts=2`。只有最终 task-success 为 0/4 的组才重采；每轮重采均为
4 个全新独立 root，不伪装成同状态分支。所有丢弃 token 和 simulator action 继续计入
成本日志。

## Hierarchical advantage

- ordinary root 的 tree return 为自身 return；
- 成功到达分支的 root 2 tree return 为两个 sibling return 的均值；
- prefix 在 3 个 tree return 间做 root LOO；
- CF suffix 只在严格同状态 sibling 间做 LOO；
- 官方重采样组在 4 个独立 root 间做标准 LOO；
- prefix 与 CF mask 必须无重叠且并集精确等于 actor policy mask。

## Counterfactual Gradient Repair

每个 PPO mini-batch：

1. 按原始联合 loss 得到 `g_total`；
2. 额外一遍显存有界的 CF backward 得到 `g_cf`；
3. 精确恢复 `g_prefix = g_total - g_cf`；
4. 计算跨 rank 的 dot、cosine 和 norm；
5. 前 5 steps 仅诊断；从 step 6 起，若 `g_prefix · g_cf < 0`，只投影 prefix：

```text
g_prefix_safe = g_prefix
              - min(0, dot) / (||g_cf||^2 + eps) * g_cf
g_update = g_prefix_safe + g_cf
```

修正范数不允许超过原 prefix 梯度范数。梯度裁剪仍在组合之后按原超参数执行。
`g_total` 仅保存本 rank 的 FSDP shard，并在两次 backward 之间暂存到 CPU；
统计与恢复时逐参数流回 GPU，因此不会在 H800 上常驻另一份模型大小的梯度。
每步写入 `causal_ract_gradient_evidence.jsonl`；每 5 steps 额外记录各模型层的
prefix/CF 梯度 cosine 与 norm。

## 正式配置

```text
起点：ActiveVLN Qwen2.5-VL-3B SFT
训练集：r2r_4000_train.parquet
训练：350 optimizer steps
batch：8 prompts × 4 final rollouts
训练采样：temperature=1.2
全失败重采样：最多2轮，与官方配置一致
验证：固定 seed=2026 val_unseen 500
验证采样：n=1, temperature=0.2, top_p=0.8, do_sample=true
验证/保存：每50步；只保留官方500 SR最优的完整状态
GPU：0,1 Habitat；2,3 trainer
```

## 启动顺序

```bash
CUDA_VISIBLE_DEVICES=0,1 SERVER_GPU_PLAN=16,16 \
  bash examples/vlnce/start_server_h800.sh

CUDA_VISIBLE_DEVICES=2,3 \
  bash scripts/run_activevln_causal_ract_grpo.sh
```

正式目录默认是：

```text
/userdata/chenkq/rae_vln/logs/causal_ract/
activevln_causal_ract_cgr_sft350_seed2026_official500_v2
```

旧 v1 目录只保留作负结果和机制诊断，不会被续训或覆盖。
