# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Metrics related to the PPO trainer.
"""

from collections import defaultdict, Counter
from functools import partial
from typing import Any, Callable, Dict, List

import numpy as np
import torch

from verl import DataProto
from verl.utils.import_utils import deprecated
from vlnce_server.utils.parse_utils import parse_action
from vlnce_server.constants import TURN_LEFT, TURN_RIGHT, MOVE_FORWARD, REASON_FORMAT_MISMATCH


@deprecated("verl.utils.metric.reduce_metrics")
def reduce_metrics(metrics: Dict[str, List[Any]]) -> Dict[str, Any]:
    """
    Reduces a dictionary of metric lists by computing the mean of each list.

    Args:
        metrics: A dictionary mapping metric names to lists of metric values.

    Returns:
        A dictionary with the same keys but with each list replaced by its mean value.

    Example:
        >>> metrics = {"loss": [1.0, 2.0, 3.0], "accuracy": [0.8, 0.9, 0.7]}
        >>> reduce_metrics(metrics)
        {"loss": 2.0, "accuracy": 0.8}
    """
    from verl.utils.metric import reduce_metrics

    return reduce_metrics(metrics)


def _compute_response_info(batch: DataProto) -> Dict[str, Any]:
    """
    Computes information about prompts and responses from a batch.

    This is an internal helper function that extracts masks and lengths for prompts and responses.

    Args:
        batch: A DataProto object containing batch data with responses and attention masks.

    Returns:
        A dictionary containing:
            - response_mask: Attention mask for the response tokens
            - prompt_length: Tensor of prompt lengths for each item in the batch
            - response_length: Tensor of response lengths for each item in the batch
    """
    response_length = batch.batch["responses"].shape[-1]

    prompt_mask = batch.batch["attention_mask"][:, :-response_length]
    response_mask = batch.batch["attention_mask"][:, -response_length:]

    prompt_length = prompt_mask.sum(-1).float()
    response_length = response_mask.sum(-1).float()  # (batch_size,)

    if 'action_mask' in batch.batch:
        action_mask = batch.batch['action_mask'][:, -batch.batch['responses'].shape[-1]:]
        obs_mask = response_mask * (1 - action_mask)
        obs_length = obs_mask.sum(-1).float()
    else:
        obs_length = torch.zeros_like(response_length)
    response_length -= obs_length

    return dict(
        response_mask=response_mask,
        prompt_length=prompt_length,
        response_length=response_length,
        obs_length=obs_length,
    )


def compute_data_metrics(batch: DataProto, use_critic: bool = True) -> Dict[str, Any]:
    """
    Computes various metrics from a batch of data for PPO training.

    This function calculates metrics related to scores, rewards, advantages, returns, values,
    and sequence lengths from a batch of data. It provides statistical information (mean, max, min)
    for each metric category.

    Args:
        batch: A DataProto object containing batch data with token-level scores, rewards, advantages, etc.
        use_critic: Whether to include critic-specific metrics. Defaults to True.

    Returns:
        A dictionary of metrics including:
            - critic/score/mean, max, min: Statistics about sequence scores
            - critic/rewards/mean, max, min: Statistics about sequence rewards
            - critic/advantages/mean, max, min: Statistics about advantages
            - critic/returns/mean, max, min: Statistics about returns
            - critic/values/mean, max, min: Statistics about critic values (if use_critic=True)
            - critic/vf_explained_var: Explained variance of the value function (if use_critic=True)
            - response_length/mean, max, min, clip_ratio: Statistics about response lengths
            - prompt_length/mean, max, min, clip_ratio: Statistics about prompt lengths
    """
    sequence_score = batch.batch["token_level_scores"].sum(-1)
    sequence_reward = batch.batch["token_level_rewards"].sum(-1)

    advantages = batch.batch["advantages"]
    returns = batch.batch["returns"]

    max_response_length = batch.batch["responses"].shape[-1]
    prompt_mask = batch.batch['attention_mask'][:, :-max_response_length].bool()
    action_or_attn_mask = batch.batch['action_mask'] if 'action_mask' in batch.batch else batch.batch['attention_mask']
    response_mask = action_or_attn_mask[:, -max_response_length:].bool()

    max_prompt_length = prompt_mask.size(-1)

    response_info = _compute_response_info(batch)
    prompt_length = response_info["prompt_length"]
    response_length = response_info["response_length"]
    obs_length = response_info["obs_length"]

    valid_adv = torch.masked_select(advantages, response_mask)
    valid_returns = torch.masked_select(returns, response_mask)

    if use_critic:
        values = batch.batch["values"]
        valid_values = torch.masked_select(values, response_mask)
        return_diff_var = torch.var(valid_returns - valid_values)
        return_var = torch.var(valid_returns)

    metrics = {
        # score
        "critic/score/mean": torch.mean(sequence_score).detach().item(),
        "critic/score/max": torch.max(sequence_score).detach().item(),
        "critic/score/min": torch.min(sequence_score).detach().item(),
        # reward
        "critic/rewards/mean": torch.mean(sequence_reward).detach().item(),
        "critic/rewards/max": torch.max(sequence_reward).detach().item(),
        "critic/rewards/min": torch.min(sequence_reward).detach().item(),

        "critic/rewards/std": torch.std(sequence_reward).detach().item(),
        
        # adv
        "critic/advantages/mean": torch.mean(valid_adv).detach().item(),
        "critic/advantages/max": torch.max(valid_adv).detach().item(),
        "critic/advantages/min": torch.min(valid_adv).detach().item(),
        # returns
        "critic/returns/mean": torch.mean(valid_returns).detach().item(),
        "critic/returns/max": torch.max(valid_returns).detach().item(),
        "critic/returns/min": torch.min(valid_returns).detach().item(),
        **(
            {
                # values
                "critic/values/mean": torch.mean(valid_values).detach().item(),
                "critic/values/max": torch.max(valid_values).detach().item(),
                "critic/values/min": torch.min(valid_values).detach().item(),
                # vf explained var
                "critic/vf_explained_var": (1.0 - return_diff_var / (return_var + 1e-5)).detach().item(),
            }
            if use_critic
            else {}
        ),

        # response length
        "response_length/mean": torch.mean(response_length).detach().item(),
        "response_length/max": torch.max(response_length).detach().item(),
        "response_length/min": torch.min(response_length).detach().item(),
        "response_length/clip_ratio": torch.mean(torch.ge(response_length + obs_length, max_response_length).float()).detach().item(),

        # obs length
        'obs_length/mean': torch.mean(obs_length).detach().item(),
        'obs_length/min': torch.min(obs_length).detach().item(),
        'obs_length/max': torch.max(obs_length).detach().item(),

        # prompt length
        "prompt_length/mean": torch.mean(prompt_length).detach().item(),
        "prompt_length/max": torch.max(prompt_length).detach().item(),
        "prompt_length/min": torch.min(prompt_length).detach().item(),
        "prompt_length/clip_ratio": torch.mean(torch.eq(prompt_length, max_prompt_length).float()).detach().item(),
    }
    return metrics


def compute_timing_metrics(batch: DataProto, timing_raw: Dict[str, float]) -> Dict[str, Any]:
    """
    Computes timing metrics for different processing stages in PPO training.

    This function calculates both raw timing metrics (in seconds) and per-token timing metrics
    (in milliseconds) for various processing stages like generation, reference computation,
    value computation, advantage computation, and model updates.

    Args:
        batch: A DataProto object containing batch data with responses and attention masks.
        timing_raw: A dictionary mapping stage names to their execution times in seconds.

    Returns:
        A dictionary containing:
            - timing_s/{name}: Raw timing in seconds for each stage
            - timing_per_token_ms/{name}: Per-token timing in milliseconds for each stage

    Note:
        Different stages use different token counts for normalization:
        - "gen" uses only response tokens
        - Other stages ("ref", "values", "adv", "update_critic", "update_actor") use all tokens
          (prompt + response)
    """
    response_info = _compute_response_info(batch)
    num_prompt_tokens = torch.sum(response_info["prompt_length"]).item()
    num_response_tokens = torch.sum(response_info["response_length"]).item()
    num_overall_tokens = num_prompt_tokens + num_response_tokens

    num_tokens_of_section = {
        "gen": num_response_tokens,
        **{name: num_overall_tokens for name in ["ref", "values", "adv", "update_critic", "update_actor"]},
    }

    return {
        **{f"timing_s/{name}": value for name, value in timing_raw.items()},
        **{
            f"timing_per_token_ms/{name}": timing_raw[name] * 1000 / num_tokens_of_section[name]
            for name in set(num_tokens_of_section.keys()) & set(timing_raw.keys())
        },
    }


def compute_throughout_metrics(batch: DataProto, timing_raw: Dict[str, float], n_gpus: int) -> Dict[str, Any]:
    """
    Computes throughput metrics for PPO training.

    This function calculates performance metrics related to token processing speed,
    including the total number of tokens processed, time per step, and throughput
    (tokens per second per GPU).

    Args:
        batch: A DataProto object containing batch data with meta information about token counts.
        timing_raw: A dictionary mapping stage names to their execution times in seconds.
                   Must contain a "step" key with the total step time.
        n_gpus: Number of GPUs used for training.

    Returns:
        A dictionary containing:
            - perf/total_num_tokens: Total number of tokens processed in the batch
            - perf/time_per_step: Time taken for the step in seconds
            - perf/throughput: Tokens processed per second per GPU

    Note:
        The throughput is calculated as total_tokens / (time * n_gpus) to normalize
        across different GPU counts.
    """
    total_num_tokens = sum(batch.meta_info["global_token_num"])
    time = timing_raw["step"]
    # estimated_flops, promised_flops = flops_function.estimate_flops(num_tokens, time)
    # f'Actual TFLOPs/s/GPU​': estimated_flops/(n_gpus),
    # f'Theoretical TFLOPs/s/GPU​': promised_flops,
    return {
        "perf/total_num_tokens": total_num_tokens,
        "perf/time_per_step": time,
        "perf/throughput": total_num_tokens / (time * n_gpus),
    }


def compute_agent_metrics(batch: DataProto, **kwargs):

    metrics =  dict()

    def update_stats(prefix, arr):
        arr = arr.detach().cpu().float()
        metrics.update({
            f"{prefix}_mean": arr.mean().item(),
            f"{prefix}_max": arr.max().item(),
            f"{prefix}_min": arr.min().item(),
        })

    # 1. episode length
    if "episode_len" in batch.batch.keys():
        episode_len = batch.batch.pop("episode_len")
        update_stats("agent_len/episode_len", episode_len)

    # 2. step budget (i.e., maximum number of steps allowd)
    step_budget = kwargs.get('step_budget', None)
    if step_budget is not None:
        update_stats("agent_len/step_budget", torch.tensor(step_budget))

    # 3. number of generated actions
    if 'tool_cnt' in batch.batch.keys():
        tool_cnt_tensor = batch.batch.pop('tool_cnt')
        update_stats("agent_len/num_gen_actions", tool_cnt_tensor)

    # 4. number of ground-truth actions in the prefix
    if 'num_history_actions' in kwargs:
        num_history_actions = kwargs['num_history_actions']
        update_stats("agent_len/num_gt_actions", torch.tensor(num_history_actions))
   

    # 5. group success rate & number of groups with zero success rate
    if 'task_success' in batch.batch.keys():
        task_success = batch.batch.pop('task_success').detach().cpu()
        ract_valid = batch.batch.get("ract_valid")
        if ract_valid is not None:
            ract_valid = ract_valid.detach().cpu().reshape(-1).bool()
        uids = batch.non_tensor_batch.get('uid')
        
        success_grouped_by_uid = defaultdict(list)
        for row, (uid, success) in enumerate(zip(uids, task_success)):
            if ract_valid is not None and not bool(ract_valid[row].item()):
                continue
            success_grouped_by_uid[uid].append(int(success))
        if any(not successes for successes in success_grouped_by_uid.values()):
            raise RuntimeError("an agent group has no valid rollout outcomes")
        sr_by_uid = {uid: np.mean(successes) for uid, successes in success_grouped_by_uid.items()}

        n_zero_sr_groups = sum(1 for sr in sr_by_uid.values() if sr == 0.0)

        metrics.update({
            "agent_roll/num_zero_sr_groups": n_zero_sr_groups,
        })
        update_stats("agent_roll/group_sr", torch.tensor(list(sr_by_uid.values())))

    recovery_tensors = {}
    for tensor_key in (
        "recovery_triggered",
        "recovery_accepted",
        "recovery_branch_success",
        "recovery_attempted_branches",
        "recovery_successful_branches",
        "recovery_regret_reduction_m",
        "recovery_extra_simulator_steps",
        "recovery_original_failed",
        "sgca_hard_score",
        "sgca_route_offset_risk",
        "sgca_preference_bonus",
        "sgca_counterfactual_delta",
        "sgca_preference_advantage",
        "sgca_original_penalty",
        "sgca_preference_margin_hit",
        "sgca_pair_retained",
        "sgca_suffix_credit_tokens",
        "sgca_suffix_credit_applied",
        "state_prediction_steps",
        "state_prediction_valid",
        "state_prediction_comparable",
        "state_progress_correct",
        "state_clause_correct",
        "state_route_offset_correct",
        "state_target_direction_correct",
        "state_stop_readiness_correct",
        "state_aux_reward",
        "free_state_steps",
        "free_state_valid",
        "free_state_comparable",
        "free_state_clause_correct",
        "free_state_progress_correct",
        "free_state_route_offset_correct",
        "free_state_target_direction_correct",
        "free_state_stop_readiness_correct",
        "free_action_steps",
        "free_action_valid",
        "free_action_expert_match",
        "state_consistency_wrong_stop_by_stop_readiness",
        "state_consistency_premature_stop_by_clause",
        "state_consistency_target_direction_action_mismatch",
        "state_consistency_clause_regression",
        "state_consistency_reward",
        "sgca_semantic_stagnation",
        "sgca_semantic_regression",
        "sgca_premature_stop_by_clause",
        "sgca_semantic_hard_score",
        "sgca_semantic_progress_gain_original",
        "sgca_semantic_progress_gain_recovery",
        "sgca_semantic_progress_delta",
        "label_dist_num_clauses_sum",
        "label_dist_num_clauses_count",
        "free_state_stop_yes_label",
        "free_state_stop_yes_pred",
        "free_state_stop_yes_tp",
        "state_action_il_steps",
        "state_action_il_tokens",
        "state_action_il_active",
        "replay_prefix_tokens",
        "rbs_is_sample",
        "rbs_group_accepted",
        "sampled_policy_tokens",
        "policy_loss_tokens",
        "total_sampled_policy_tokens",
        "dynamic_resample_rounds",
        "discarded_simulator_actions",
    ):
        if tensor_key in batch.batch:
            recovery_tensors[tensor_key] = (
                batch.batch.pop(tensor_key).detach().cpu().float().reshape(-1)
            )
    for tensor_key in list(batch.batch.keys()):
        if tensor_key.startswith(
            (
                "label_dist_progress_",
                "label_dist_route_offset_",
                "label_dist_target_direction_",
                "label_dist_stop_",
                "free_state_route_offset_label_",
                "free_state_route_offset_correct_",
                "free_state_target_direction_label_",
                "free_state_target_direction_pred_",
                "free_state_target_direction_tp_",
            )
        ):
            recovery_tensors[tensor_key] = (
                batch.batch.pop(tensor_key).detach().cpu().float().reshape(-1)
            )

    if recovery_tensors:
        triggered = recovery_tensors.get("recovery_triggered")
        accepted = recovery_tensors.get("recovery_accepted")
        attempted = recovery_tensors.get("recovery_attempted_branches")
        successful = recovery_tensors.get("recovery_successful_branches")
        regret = recovery_tensors.get("recovery_regret_reduction_m")
        extra_steps = recovery_tensors.get("recovery_extra_simulator_steps")
        original_failed = recovery_tensors.get("recovery_original_failed")
        sgca_hard_score = recovery_tensors.get("sgca_hard_score")
        sgca_route_offset_risk = recovery_tensors.get("sgca_route_offset_risk")
        sgca_preference_bonus = recovery_tensors.get("sgca_preference_bonus")
        sgca_counterfactual_delta = recovery_tensors.get("sgca_counterfactual_delta")
        sgca_preference_advantage = recovery_tensors.get("sgca_preference_advantage")
        sgca_original_penalty = recovery_tensors.get("sgca_original_penalty")
        sgca_preference_margin_hit = recovery_tensors.get("sgca_preference_margin_hit")
        sgca_pair_retained = recovery_tensors.get("sgca_pair_retained")
        sgca_suffix_credit_tokens = recovery_tensors.get("sgca_suffix_credit_tokens")
        sgca_suffix_credit_applied = recovery_tensors.get("sgca_suffix_credit_applied")
        state_prediction_steps = recovery_tensors.get("state_prediction_steps")
        state_prediction_valid = recovery_tensors.get("state_prediction_valid")
        state_prediction_comparable = recovery_tensors.get(
            "state_prediction_comparable"
        )
        state_progress_correct = recovery_tensors.get("state_progress_correct")
        state_clause_correct = recovery_tensors.get("state_clause_correct")
        state_route_offset_correct = recovery_tensors.get(
            "state_route_offset_correct"
        )
        state_target_direction_correct = recovery_tensors.get(
            "state_target_direction_correct"
        )
        state_stop_readiness_correct = recovery_tensors.get(
            "state_stop_readiness_correct"
        )
        state_aux_reward = recovery_tensors.get("state_aux_reward")
        free_state_steps = recovery_tensors.get("free_state_steps")
        free_state_valid = recovery_tensors.get("free_state_valid")
        free_state_comparable = recovery_tensors.get("free_state_comparable")
        free_state_clause_correct = recovery_tensors.get("free_state_clause_correct")
        free_state_progress_correct = recovery_tensors.get("free_state_progress_correct")
        free_state_route_offset_correct = recovery_tensors.get(
            "free_state_route_offset_correct"
        )
        free_state_target_direction_correct = recovery_tensors.get(
            "free_state_target_direction_correct"
        )
        free_state_stop_readiness_correct = recovery_tensors.get(
            "free_state_stop_readiness_correct"
        )
        free_action_steps = recovery_tensors.get("free_action_steps")
        free_action_valid = recovery_tensors.get("free_action_valid")
        free_action_expert_match = recovery_tensors.get("free_action_expert_match")
        state_consistency_wrong_stop = recovery_tensors.get(
            "state_consistency_wrong_stop_by_stop_readiness"
        )
        state_consistency_premature_stop = recovery_tensors.get(
            "state_consistency_premature_stop_by_clause"
        )
        state_consistency_direction_mismatch = recovery_tensors.get(
            "state_consistency_target_direction_action_mismatch"
        )
        state_consistency_clause_regression = recovery_tensors.get(
            "state_consistency_clause_regression"
        )
        state_consistency_reward = recovery_tensors.get("state_consistency_reward")
        sgca_semantic_stagnation = recovery_tensors.get("sgca_semantic_stagnation")
        sgca_semantic_regression = recovery_tensors.get("sgca_semantic_regression")
        sgca_premature_stop_by_clause = recovery_tensors.get(
            "sgca_premature_stop_by_clause"
        )
        sgca_semantic_hard_score = recovery_tensors.get("sgca_semantic_hard_score")
        sgca_semantic_progress_gain_original = recovery_tensors.get(
            "sgca_semantic_progress_gain_original"
        )
        sgca_semantic_progress_gain_recovery = recovery_tensors.get(
            "sgca_semantic_progress_gain_recovery"
        )
        sgca_semantic_progress_delta = recovery_tensors.get(
            "sgca_semantic_progress_delta"
        )
        label_num_clauses_sum = recovery_tensors.get("label_dist_num_clauses_sum")
        label_num_clauses_count = recovery_tensors.get("label_dist_num_clauses_count")
        free_state_stop_yes_label = recovery_tensors.get("free_state_stop_yes_label")
        free_state_stop_yes_pred = recovery_tensors.get("free_state_stop_yes_pred")
        free_state_stop_yes_tp = recovery_tensors.get("free_state_stop_yes_tp")
        state_action_il_steps = recovery_tensors.get("state_action_il_steps")
        state_action_il_tokens = recovery_tensors.get("state_action_il_tokens")
        state_action_il_active = recovery_tensors.get("state_action_il_active")
        replay_prefix_tokens = recovery_tensors.get("replay_prefix_tokens")
        rbs_is_sample = recovery_tensors.get("rbs_is_sample")
        rbs_group_accepted = recovery_tensors.get("rbs_group_accepted")
        sampled_policy_tokens = recovery_tensors.get("sampled_policy_tokens")
        policy_loss_tokens = recovery_tensors.get("policy_loss_tokens")
        total_sampled_policy_tokens = recovery_tensors.get(
            "total_sampled_policy_tokens"
        )
        dynamic_resample_rounds = recovery_tensors.get(
            "dynamic_resample_rounds"
        )
        discarded_simulator_actions = recovery_tensors.get(
            "discarded_simulator_actions"
        )

        if sampled_policy_tokens is not None:
            metrics["compute/sampled_policy_tokens"] = (
                sampled_policy_tokens.sum().item()
            )
            metrics["compute/sampled_policy_tokens_mean"] = (
                sampled_policy_tokens.mean().item()
            )
        if policy_loss_tokens is not None:
            metrics["compute/policy_loss_tokens"] = policy_loss_tokens.sum().item()
            metrics["compute/policy_loss_tokens_mean"] = (
                policy_loss_tokens.mean().item()
            )
        if total_sampled_policy_tokens is not None:
            metrics["compute/total_sampled_policy_tokens"] = (
                total_sampled_policy_tokens.sum().item()
            )
            metrics["compute/total_sampled_policy_tokens_mean"] = (
                total_sampled_policy_tokens.mean().item()
            )
        if dynamic_resample_rounds is not None:
            metrics["compute/dynamic_resample_rounds_mean"] = (
                dynamic_resample_rounds.mean().item()
            )
        if discarded_simulator_actions is not None:
            metrics["compute/discarded_simulator_actions"] = (
                discarded_simulator_actions.sum().item()
            )
        if replay_prefix_tokens is not None:
            metrics["compute/replay_prefix_tokens"] = (
                replay_prefix_tokens.sum().item()
            )
        if rbs_is_sample is not None:
            rbs_mask = rbs_is_sample > 0.5
            metrics["rbs/sample_rate"] = rbs_mask.float().mean().item()
            if rbs_mask.any():
                if rbs_group_accepted is not None:
                    rbs_accepted = rbs_group_accepted[rbs_mask] > 0.5
                    metrics["rbs/group_accept_rate"] = (
                        rbs_accepted.float().mean().item()
                    )
                if replay_prefix_tokens is not None:
                    metrics["rbs/replay_prefix_tokens_mean"] = (
                        replay_prefix_tokens[rbs_mask].mean().item()
                    )
                if sampled_policy_tokens is not None:
                    metrics["rbs/sampled_policy_tokens_mean"] = (
                        sampled_policy_tokens[rbs_mask].mean().item()
                    )
                if total_sampled_policy_tokens is not None:
                    metrics["rbs/total_sampled_policy_tokens_mean"] = (
                        total_sampled_policy_tokens[rbs_mask].mean().item()
                    )
                if policy_loss_tokens is not None:
                    metrics["rbs/policy_loss_tokens_mean"] = (
                        policy_loss_tokens[rbs_mask].mean().item()
                    )
                    metrics["rbs/discarded_policy_tokens"] = (
                        (
                            total_sampled_policy_tokens[rbs_mask].sum().item()
                            if total_sampled_policy_tokens is not None
                            else sampled_policy_tokens[rbs_mask].sum().item()
                        )
                        - policy_loss_tokens[rbs_mask].sum().item()
                        if sampled_policy_tokens is not None
                        else 0.0
                    )
            else:
                metrics["rbs/group_accept_rate"] = 0.0
                metrics["rbs/replay_prefix_tokens_mean"] = 0.0

        if triggered is not None:
            metrics["recovery/trigger_rate"] = triggered.mean().item()

        attempted_count = attempted.sum().item() if attempted is not None else 0.0
        accepted_count = accepted.sum().item() if accepted is not None else 0.0
        successful_count = successful.sum().item() if successful is not None else 0.0
        failed_count = (
            original_failed.sum().item() if original_failed is not None else 0.0
        )
        extra_step_count = extra_steps.sum().item() if extra_steps is not None else 0.0

        if attempted is not None:
            metrics["recovery/branches_per_rollout"] = attempted.mean().item()
        metrics["recovery/attempted_branches"] = attempted_count
        metrics["recovery/accepted_branches"] = accepted_count
        metrics["recovery/recovery_success_rate"] = (
            successful_count / attempted_count if attempted_count > 0 else 0.0
        )
        metrics["recovery/recoverable_failure_utilization"] = (
            accepted_count / failed_count if failed_count > 0 else 0.0
        )
        metrics["recovery/accept_rate_given_attempt"] = (
            accepted_count / attempted_count if attempted_count > 0 else 0.0
        )

        if regret is not None and attempted is not None:
            attempted_mask = attempted > 0
            attempted_regret = regret[attempted_mask]
            metrics["recovery/regret_reduction_m"] = (
                attempted_regret.mean().item()
                if attempted_regret.numel() > 0
                else 0.0
            )
            positive_regret = attempted_regret.clamp_min(0.0).sum().item()
            metrics["recovery/positive_regret_rate"] = (
                (attempted_regret > 0).float().mean().item()
                if attempted_regret.numel() > 0
                else 0.0
            )
            metrics["recovery/regret_m_per_1k_extra_steps"] = (
                1000.0 * positive_regret / extra_step_count
                if extra_step_count > 0
                else 0.0
            )

        metrics["recovery/extra_simulator_steps"] = extra_step_count
        metrics["recovery/successes_per_1k_extra_steps"] = (
            1000.0 * successful_count / extra_step_count
            if extra_step_count > 0
            else 0.0
        )
        if sgca_hard_score is not None:
            metrics["sgca/hard_score_mean"] = sgca_hard_score.mean().item()
            metrics["sgca/hard_score_attempted_mean"] = (
                sgca_hard_score[attempted > 0].mean().item()
                if attempted is not None and (attempted > 0).any()
                else 0.0
            )
        if sgca_route_offset_risk is not None:
            metrics["sgca/route_offset_risk_mean"] = (
                sgca_route_offset_risk.mean().item()
            )
        if sgca_preference_bonus is not None:
            metrics["sgca/preference_bonus_mean"] = (
                sgca_preference_bonus.mean().item()
            )
            metrics["sgca/preference_bonus_sum"] = (
                sgca_preference_bonus.sum().item()
            )
        if sgca_counterfactual_delta is not None:
            metrics["sgca/counterfactual_delta_mean"] = (
                sgca_counterfactual_delta.mean().item()
            )
            metrics["sgca/positive_counterfactual_delta_rate"] = (
                (sgca_counterfactual_delta > 0).float().mean().item()
            )
        if sgca_preference_advantage is not None:
            metrics["sgca/preference_advantage_mean"] = (
                sgca_preference_advantage.mean().item()
            )
            metrics["sgca/preference_advantage_sum"] = (
                sgca_preference_advantage.sum().item()
            )
        if sgca_original_penalty is not None:
            metrics["sgca/original_penalty_mean"] = (
                sgca_original_penalty.mean().item()
            )
            metrics["sgca/original_penalty_sum"] = (
                sgca_original_penalty.sum().item()
            )
        if sgca_preference_margin_hit is not None:
            metrics["sgca/preference_margin_hit_rate"] = (
                sgca_preference_margin_hit.mean().item()
            )
        if sgca_pair_retained is not None:
            metrics["sgca/pair_retained_rate"] = sgca_pair_retained.mean().item()
        if sgca_suffix_credit_tokens is not None:
            metrics["sgca/suffix_credit_tokens_mean"] = (
                sgca_suffix_credit_tokens.mean().item()
            )
            metrics["sgca/suffix_credit_tokens_sum"] = (
                sgca_suffix_credit_tokens.sum().item()
            )
        if sgca_suffix_credit_applied is not None:
            metrics["sgca/suffix_credit_applied_rate"] = (
                sgca_suffix_credit_applied.mean().item()
            )
        if sgca_semantic_stagnation is not None:
            metrics["sgca/semantic_stagnation_rate"] = (
                sgca_semantic_stagnation.mean().item()
            )
        if sgca_semantic_regression is not None:
            metrics["sgca/semantic_regression_rate"] = (
                sgca_semantic_regression.mean().item()
            )
        if sgca_premature_stop_by_clause is not None:
            metrics["sgca/premature_stop_by_clause_rate"] = (
                sgca_premature_stop_by_clause.mean().item()
            )
        if sgca_semantic_hard_score is not None:
            metrics["sgca/semantic_hard_score_mean"] = (
                sgca_semantic_hard_score.mean().item()
            )
        if sgca_semantic_progress_gain_original is not None:
            metrics["sgca/semantic_progress_gain_bad"] = (
                sgca_semantic_progress_gain_original.mean().item()
            )
        if sgca_semantic_progress_gain_recovery is not None:
            metrics["sgca/semantic_progress_gain_rec"] = (
                sgca_semantic_progress_gain_recovery.mean().item()
            )
        if sgca_semantic_progress_delta is not None:
            metrics["sgca/semantic_progress_gain_mean"] = (
                sgca_semantic_progress_delta.mean().item()
            )
            metrics["sgca/semantic_delta_rec_minus_bad"] = (
                sgca_semantic_progress_delta.mean().item()
            )
        if state_prediction_steps is not None:
            state_steps = state_prediction_steps.sum().item()
            comparable_steps = (
                state_prediction_comparable.sum().item()
                if state_prediction_comparable is not None
                else state_steps
            )
            denom = max(1.0, comparable_steps)
            metrics["state/prediction_steps"] = state_steps
            if state_prediction_valid is not None:
                metrics["state/valid_rate"] = (
                    state_prediction_valid.sum().item() / max(1.0, state_steps)
                    if state_steps > 0
                    else 0.0
                )
            if state_prediction_comparable is not None:
                metrics["state/comparable_rate"] = (
                    comparable_steps / max(1.0, state_steps)
                    if state_steps > 0
                    else 0.0
                )
            if state_progress_correct is not None:
                metrics["state/progress_acc"] = (
                    state_progress_correct.sum().item() / denom
                )
            if state_clause_correct is not None:
                metrics["state/clause_acc"] = (
                    state_clause_correct.sum().item() / denom
                )
            if state_route_offset_correct is not None:
                metrics["state/route_offset_acc"] = (
                    state_route_offset_correct.sum().item() / denom
                )
            if state_target_direction_correct is not None:
                metrics["state/target_direction_acc"] = (
                    state_target_direction_correct.sum().item() / denom
                )
            if state_stop_readiness_correct is not None:
                metrics["state/stop_readiness_acc"] = (
                    state_stop_readiness_correct.sum().item() / denom
                )
            if state_aux_reward is not None:
                metrics["state/aux_reward_mean"] = state_aux_reward.mean().item()
                metrics["state/aux_reward_sum"] = state_aux_reward.sum().item()
        if free_state_steps is not None:
            free_steps = free_state_steps.sum().item()
            free_comparable = (
                free_state_comparable.sum().item()
                if free_state_comparable is not None
                else free_steps
            )
            free_denom = max(1.0, free_comparable)
            metrics["free_state/prediction_steps"] = free_steps
            if free_state_valid is not None:
                metrics["free_state/valid_rate"] = (
                    free_state_valid.sum().item() / max(1.0, free_steps)
                    if free_steps > 0
                    else 0.0
                )
            if free_state_comparable is not None:
                metrics["free_state/comparable_rate"] = (
                    free_comparable / max(1.0, free_steps)
                    if free_steps > 0
                    else 0.0
                )
            if free_state_clause_correct is not None:
                metrics["free_state/clause_acc"] = (
                    free_state_clause_correct.sum().item() / free_denom
                )
            if free_state_progress_correct is not None:
                metrics["free_state/progress_acc"] = (
                    free_state_progress_correct.sum().item() / free_denom
                )
            if free_state_route_offset_correct is not None:
                metrics["free_state/route_offset_acc"] = (
                    free_state_route_offset_correct.sum().item() / free_denom
                )
            if free_state_target_direction_correct is not None:
                metrics["free_state/target_direction_acc"] = (
                    free_state_target_direction_correct.sum().item() / free_denom
                )
            if free_state_stop_readiness_correct is not None:
                metrics["free_state/stop_readiness_acc"] = (
                    free_state_stop_readiness_correct.sum().item() / free_denom
                )

            route_recalls = []
            for label in ("off_route", "on_route", "slightly_off"):
                label_count = recovery_tensors.get(
                    f"free_state_route_offset_label_{label}"
                )
                correct_count = recovery_tensors.get(
                    f"free_state_route_offset_correct_{label}"
                )
                if label_count is None or correct_count is None:
                    continue
                denom_label = label_count.sum().item()
                if denom_label > 0:
                    route_recalls.append(correct_count.sum().item() / denom_label)
            if route_recalls:
                metrics["free_state/route_offset_balanced_acc"] = float(
                    np.mean(route_recalls)
                )

            target_f1s = []
            for label in ("back", "front", "left", "right", "stop", "unknown"):
                label_count = recovery_tensors.get(
                    f"free_state_target_direction_label_{label}"
                )
                pred_count = recovery_tensors.get(
                    f"free_state_target_direction_pred_{label}"
                )
                tp_count = recovery_tensors.get(
                    f"free_state_target_direction_tp_{label}"
                )
                if label_count is None or pred_count is None or tp_count is None:
                    continue
                label_sum = label_count.sum().item()
                pred_sum = pred_count.sum().item()
                tp_sum = tp_count.sum().item()
                if label_sum + pred_sum > 0:
                    precision = tp_sum / pred_sum if pred_sum > 0 else 0.0
                    recall = tp_sum / label_sum if label_sum > 0 else 0.0
                    f1 = (
                        2.0 * precision * recall / (precision + recall)
                        if precision + recall > 0
                        else 0.0
                    )
                    target_f1s.append(f1)
            if target_f1s:
                metrics["free_state/target_direction_macro_f1"] = float(
                    np.mean(target_f1s)
                )

            if (
                free_state_stop_yes_label is not None
                and free_state_stop_yes_pred is not None
                and free_state_stop_yes_tp is not None
            ):
                label_sum = free_state_stop_yes_label.sum().item()
                pred_sum = free_state_stop_yes_pred.sum().item()
                tp_sum = free_state_stop_yes_tp.sum().item()
                precision = tp_sum / pred_sum if pred_sum > 0 else 0.0
                recall = tp_sum / label_sum if label_sum > 0 else 0.0
                f1 = (
                    2.0 * precision * recall / (precision + recall)
                    if precision + recall > 0
                    else 0.0
                )
                metrics["free_state/stop_yes_precision"] = precision
                metrics["free_state/stop_yes_recall"] = recall
                metrics["free_state/stop_yes_f1"] = f1

        if free_action_steps is not None:
            action_steps = free_action_steps.sum().item()
            metrics["free_action/steps"] = action_steps
            if free_action_valid is not None:
                metrics["free_action/valid_rate"] = (
                    free_action_valid.sum().item() / max(1.0, action_steps)
                    if action_steps > 0
                    else 0.0
                )
            if free_action_expert_match is not None:
                metrics["free_action/expert_match"] = (
                    free_action_expert_match.sum().item() / max(1.0, action_steps)
                    if action_steps > 0
                    else 0.0
                )
        consistency_denom = (
            state_prediction_steps.sum().item()
            if state_prediction_steps is not None
            else 0.0
        )
        consistency_denom = max(1.0, consistency_denom)
        if state_consistency_reward is not None:
            metrics["state_consistency/reward_mean"] = (
                state_consistency_reward.sum().item() / consistency_denom
            )
        if state_consistency_wrong_stop is not None:
            metrics["state_consistency/wrong_stop_by_stop_readiness"] = (
                state_consistency_wrong_stop.sum().item() / consistency_denom
            )
        if state_consistency_premature_stop is not None:
            metrics["state_consistency/premature_stop_by_clause"] = (
                state_consistency_premature_stop.sum().item() / consistency_denom
            )
        if state_consistency_direction_mismatch is not None:
            metrics["state_consistency/target_direction_action_mismatch"] = (
                state_consistency_direction_mismatch.sum().item() / consistency_denom
            )
        if state_consistency_clause_regression is not None:
            metrics["state_consistency/clause_regression_rate"] = (
                state_consistency_clause_regression.sum().item() / consistency_denom
            )
        label_progress_total = sum(
            recovery_tensors.get(f"label_dist_progress_{label}", torch.tensor([]))
            .sum()
            .item()
            for label in ("P0", "P1", "P2", "P3", "P4")
            if recovery_tensors.get(f"label_dist_progress_{label}") is not None
        )
        if label_progress_total > 0:
            for label in ("P0", "P1", "P2", "P3", "P4"):
                values = recovery_tensors.get(f"label_dist_progress_{label}")
                if values is not None:
                    metrics[f"label_dist/progress_{label}"] = (
                        values.sum().item() / label_progress_total
                    )
            for label in ("off_route", "on_route", "slightly_off"):
                values = recovery_tensors.get(f"label_dist_route_offset_{label}")
                if values is not None:
                    metrics[f"label_dist/route_offset_{label}"] = (
                        values.sum().item() / label_progress_total
                    )
            for label in ("back", "front", "left", "right", "stop", "unknown"):
                values = recovery_tensors.get(f"label_dist_target_direction_{label}")
                if values is not None:
                    metrics[f"label_dist/target_direction_{label}"] = (
                        values.sum().item() / label_progress_total
                    )
            for label in ("stop_no", "stop_yes"):
                values = recovery_tensors.get(f"label_dist_stop_{label}")
                if values is not None:
                    metrics[f"label_dist/{label}"] = (
                        values.sum().item() / label_progress_total
                    )
        if label_num_clauses_sum is not None and label_num_clauses_count is not None:
            denom = label_num_clauses_count.sum().item()
            metrics["label_dist/num_clauses_mean"] = (
                label_num_clauses_sum.sum().item() / denom if denom > 0 else 0.0
            )
        if state_action_il_steps is not None:
            il_steps = state_action_il_steps.sum().item()
            il_tokens = (
                state_action_il_tokens.sum().item()
                if state_action_il_tokens is not None
                else 0.0
            )
            metrics["state_action_il/steps"] = il_steps
            metrics["state_action_il/tokens"] = il_tokens
            metrics["state_action_il/tokens_per_step"] = (
                il_tokens / il_steps if il_steps > 0 else 0.0
            )
            if state_action_il_active is not None:
                metrics["state_action_il/active_rate"] = (
                    state_action_il_active.mean().item()
                )
        
    
    
   
    if "info_list" in kwargs:
        
        assert "data_source" in kwargs
        data_sources = kwargs.get("data_source")
        
        def compute_entropy(freq_dict):
            values = np.array(list(freq_dict.values()))
            probs = values / values.sum()
            return -np.sum(probs * np.log2(probs))
        
        def log_entropy(log_name, parsed_action_seq_list):
            
            tmp_metrics = defaultdict(list)
            
            for seq in parsed_action_seq_list:
                
                action_types = [action[0] for action in seq]
                type_counts = Counter(action_types)
                type_entropy = compute_entropy(type_counts)
                tmp_metrics[f"agent_entropy/{log_name}/action_type_entropy"].append(type_entropy)
            
                action_types_w_metrics = (TURN_LEFT, TURN_RIGHT, MOVE_FORWARD)
                metrics_by_type = defaultdict(list)
                
                for action_type, action_val in seq:
                    if action_type in action_types_w_metrics:
                        metrics_by_type[action_type].append(action_val)
                
                for action_type, values in metrics_by_type.items():
                    metrics_count = Counter(values)
                    entropy_metric = compute_entropy(metrics_count)
                    tmp_metrics[f"agent_entropy/{log_name}/[{action_type}]_metrics_entropy"].append(entropy_metric)
            
            for key, value in tmp_metrics.items():
                update_stats(key, torch.tensor(value))
            
        info_list = kwargs["info_list"]
        
        gen_actions_seq = []
        
        # 6. generated action entropy
        for info, data_source in zip(info_list, data_sources):
            parsed_seq = []
            for i, step_info in enumerate(info["gen_traj"]):
                for action_str in step_info["extracted_actions"]:
                    try:
                        # parsed_seq.append(parse_action(action_str, action_space=data_source))
                        parsed_seq.append(parse_action(action_str, action_space="r2r"))
                    except Exception as e:
                        assert i == len(info["gen_traj"]) - 1, f"Error should only happen at the last step"
                        parsed_seq.append(("error", None))
            gen_actions_seq.append(parsed_seq)
        
        log_entropy("gen", gen_actions_seq)
        
        # 6. gt action entropy
        if "history_actions" in kwargs:
            history_actions_seq_raw = kwargs["history_actions"]
            history_actions_seq = []
            for seq, data_source in zip(history_actions_seq_raw, data_sources):
                parsed_seq = []
                for action_str in seq:
                    # parsed_seq.append(parse_action(action_str, action_space=data_source))
                    parsed_seq.append(parse_action(action_str, action_space="r2r"))
                history_actions_seq.append(parsed_seq)
            log_entropy("gt", history_actions_seq)
            
            # 7. action entropy for the whole sequence (history + gen)
            combined_seq = [history + gen for history, gen in zip(history_actions_seq, gen_actions_seq)]
            log_entropy("all", combined_seq)
        
        # 8. number of groups that require fallback
        infos_by_uid = defaultdict(list)
        for uid, info in zip(uids, info_list):
            infos_by_uid[uid].append(info)
        
        n_groups_w_fallback = len([uid for uid, infos in infos_by_uid.items() if any(info.get("is_fallback", False) for info in infos)])
        metrics.update({
            "agent_roll/n_groups_w_fb": n_groups_w_fallback,
        })

        # 9. format mismatch ratio
        format_mismatch_count = len([info for info in info_list if info['end_reason'] == REASON_FORMAT_MISMATCH])
        format_mismatch_ratio = format_mismatch_count / len(info_list)
        metrics.update({
            "agent_roll/format_mismatch_ratio": format_mismatch_ratio,
        })

        # 10. episode termination reason
        end_reasons = [info['end_reason'] for info in info_list]
        end_reason_counts = Counter(end_reasons)
        metrics.update({
            f"agent_reason/[{reason}]": count / len(info_list) for reason, count in end_reason_counts.items()
        })

        # 11. reward components
        if "reward_components" in info_list[0]:
            reward_components = defaultdict(list)
            for info in info_list:
                for key, value in info["reward_components"].items():
                    reward_components[key].append(value)
            for key, values in reward_components.items():
                update_stats(f"agent_reward/{key}", torch.tensor(values))
        
    return metrics



def bootstrap_metric(
    data: list[Any],
    subset_size: int,
    reduce_fns: list[Callable[[np.ndarray], float]],
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> list[tuple[float, float]]:
    """
    Performs bootstrap resampling to estimate statistics of metrics.

    This function uses bootstrap resampling to estimate the mean and standard deviation
    of metrics computed by the provided reduction functions on random subsets of the data.

    Args:
        data: List of data points to bootstrap from.
        subset_size: Size of each bootstrap sample.
        reduce_fns: List of functions that compute a metric from a subset of data.
        n_bootstrap: Number of bootstrap iterations. Defaults to 1000.
        seed: Random seed for reproducibility. Defaults to 42.

    Returns:
        A list of tuples, where each tuple contains (mean, std) for a metric
        corresponding to each reduction function in reduce_fns.

    Example:
        >>> data = [1, 2, 3, 4, 5]
        >>> reduce_fns = [np.mean, np.max]
        >>> bootstrap_metric(data, 3, reduce_fns)
        [(3.0, 0.5), (4.5, 0.3)]  # Example values
    """
    np.random.seed(seed)

    bootstrap_metric_lsts = [[] for _ in range(len(reduce_fns))]
    for _ in range(n_bootstrap):
        bootstrap_idxs = np.random.choice(len(data), size=subset_size, replace=True)
        bootstrap_data = [data[i] for i in bootstrap_idxs]
        for i, reduce_fn in enumerate(reduce_fns):
            bootstrap_metric_lsts[i].append(reduce_fn(bootstrap_data))
    return [(np.mean(lst), np.std(lst)) for lst in bootstrap_metric_lsts]


def calc_maj_val(data: list[dict[str, Any]], vote_key: str, val_key: str) -> float:
    """
    Calculate a value based on majority voting.

    This function identifies the most common value for a specified vote key
    in the data, then returns the corresponding value for that majority vote.

    Args:
        data: List of dictionaries, where each dictionary contains both vote_key and val_key.
        vote_key: The key in each dictionary used for voting/counting.
        val_key: The key in each dictionary whose value will be returned for the majority vote.

    Returns:
        The value associated with the most common vote.

    Example:
        >>> data = [
        ...     {"pred": "A", "val": 0.9},
        ...     {"pred": "B", "val": 0.8},
        ...     {"pred": "A", "val": 0.7}
        ... ]
        >>> calc_maj_val(data, vote_key="pred", val_key="val")
        0.9  # Returns the first "val" for the majority vote "A"
    """
    vote2vals = defaultdict(list)
    for d in data:
        vote2vals[d[vote_key]].append(d[val_key])

    vote2cnt = {k: len(v) for k, v in vote2vals.items()}
    maj_vote = max(vote2cnt, key=vote2cnt.get)

    maj_val = vote2vals[maj_vote][0]

    return maj_val


def process_validation_metrics(
    data_sources: list[str], sample_inputs: list[str], infos_dict: dict[str, list[Any]], seed: int = 42
) -> dict[str, dict[str, dict[str, float]]]:
    """
    Process validation metrics into a structured format with statistical analysis.

    This function organizes validation metrics by data source and prompt, then computes
    various statistical measures including means, standard deviations, best/worst values,
    and majority voting results. It also performs bootstrap sampling to estimate statistics
    for different sample sizes.

    Args:
        data_sources: List of data source identifiers for each sample.
        sample_inputs: List of input prompts corresponding to each sample.
        infos_dict: Dictionary mapping variable names to lists of values for each sample.
        seed: Random seed for bootstrap sampling. Defaults to 42.

    Returns:
        A nested dictionary with the structure:
        {
            data_source: {
                variable_name: {
                    metric_name: value
                }
            }
        }

        Where metric_name includes:
        - "mean@N": Mean value across N samples
        - "std@N": Standard deviation across N samples
        - "best@N/mean": Mean of the best values in bootstrap samples of size N
        - "best@N/std": Standard deviation of the best values in bootstrap samples
        - "worst@N/mean": Mean of the worst values in bootstrap samples
        - "worst@N/std": Standard deviation of the worst values in bootstrap samples
        - "maj@N/mean": Mean of majority voting results in bootstrap samples (if "pred" exists)
        - "maj@N/std": Standard deviation of majority voting results (if "pred" exists)

    Example:
        >>> data_sources = ["source1", "source1", "source2"]
        >>> sample_inputs = ["prompt1", "prompt1", "prompt2"]
        >>> infos_dict = {"score": [0.8, 0.9, 0.7], "pred": ["A", "A", "B"]}
        >>> result = process_validation_metrics(data_sources, sample_inputs, infos_dict)
        >>> # result will contain statistics for each data source and variable
    """
    # Group metrics by data source, prompt and variable
    data_src2prompt2var2vals = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for sample_idx, data_source in enumerate(data_sources):
        prompt = sample_inputs[sample_idx]
        var2vals = data_src2prompt2var2vals[data_source][prompt]
        for var_name, var_vals in infos_dict.items():
            var2vals[var_name].append(var_vals[sample_idx])

    # Calculate metrics for each group
    data_src2prompt2var2metric = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    for data_source, prompt2var2vals in data_src2prompt2var2vals.items():
        for prompt, var2vals in prompt2var2vals.items():
            for var_name, var_vals in var2vals.items():
                if isinstance(var_vals[0], str):
                    continue

                metric = {}
                n_resps = len(var_vals)
                metric[f"mean@{n_resps}"] = np.mean(var_vals)

                if n_resps > 1:
                    metric[f"std@{n_resps}"] = np.std(var_vals)

                    ns = []
                    n = 2
                    while n < n_resps:
                        ns.append(n)
                        n *= 2
                    ns.append(n_resps)

                    for n in ns:
                        [(bon_mean, bon_std), (won_mean, won_std)] = bootstrap_metric(
                            data=var_vals, subset_size=n, reduce_fns=[np.max, np.min], seed=seed
                        )
                        metric[f"best@{n}/mean"], metric[f"best@{n}/std"] = bon_mean, bon_std
                        metric[f"worst@{n}/mean"], metric[f"worst@{n}/std"] = won_mean, won_std
                        if var2vals.get("pred", None) is not None:
                            vote_data = [{"val": val, "pred": pred} for val, pred in zip(var_vals, var2vals["pred"])]
                            [(maj_n_mean, maj_n_std)] = bootstrap_metric(
                                data=vote_data,
                                subset_size=n,
                                reduce_fns=[partial(calc_maj_val, vote_key="pred", val_key="val")],
                                seed=seed,
                            )
                            metric[f"maj@{n}/mean"], metric[f"maj@{n}/std"] = maj_n_mean, maj_n_std

                data_src2prompt2var2metric[data_source][prompt][var_name] = metric

    # Aggregate metrics across prompts
    data_src2var2metric2prompt_vals = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for data_source, prompt2var2metric in data_src2prompt2var2metric.items():
        for prompt, var2metric in prompt2var2metric.items():
            for var_name, metric in var2metric.items():
                for metric_name, metric_val in metric.items():
                    data_src2var2metric2prompt_vals[data_source][var_name][metric_name].append(metric_val)

    data_src2var2metric2val = defaultdict(lambda: defaultdict(lambda: defaultdict(float)))
    for data_source, var2metric2prompt_vals in data_src2var2metric2prompt_vals.items():
        for var_name, metric2prompt_vals in var2metric2prompt_vals.items():
            for metric_name, prompt_vals in metric2prompt_vals.items():
                data_src2var2metric2val[data_source][var_name][metric_name] = np.mean(prompt_vals)

    return data_src2var2metric2val
