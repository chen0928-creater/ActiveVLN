# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Copyright 2023-2024 SGLang Team
# Copyright 2025 ModelBest Inc. and/or its affiliates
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
FSDP PPO Trainer with Ray-based single controller.
This trainer supports model-agonistic model initialization with huggingface
"""

import json
import os
import shutil
import uuid
from collections import defaultdict
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from enum import Enum
from pprint import pprint
from typing import Optional, Type

import numpy as np
import ray
import torch
from omegaconf import OmegaConf, open_dict
from torch.utils.data import Dataset, Sampler
from torchdata.stateful_dataloader import StatefulDataLoader
from tqdm import tqdm

from verl import DataProto
from verl.protocol import pad_dataproto_to_divisor, unpad_dataproto
from verl.single_controller.base import Worker
from verl.single_controller.ray import RayClassWithInitArgs, RayResourcePool, RayWorkerGroup
from verl.single_controller.ray.base import create_colocated_worker_cls
from verl.trainer.ppo import core_algos
from verl.trainer.ppo.core_algos import AdvantageEstimator, agg_loss
from verl.trainer.ppo.metric_utils import (
    compute_data_metrics,
    compute_throughout_metrics,
    compute_timing_metrics,
    process_validation_metrics,
)
from verl.trainer.ppo.reward import compute_reward, compute_reward_async
from verl.utils.checkpoint.checkpoint_manager import find_latest_ckpt_path, should_save_ckpt_esi
from verl.utils.checkpoint.best_checkpoint import (
    build_best_state,
    metric_is_better,
)
from verl.utils.debug import marked_timer
from verl.utils.metric import (
    reduce_metrics,
)
from verl.utils.seqlen_balancing import get_seqlen_balanced_partitions, log_seqlen_unbalance
from verl.utils.torch_functional import masked_mean
from verl.utils.tracking import ValidationGenerationsLogger

from verl.trainer.ppo.metric_utils import compute_agent_metrics
import math
import random
import json

from vlnce_server.client import BatchEnvClient
from vlnce_server.env_config import VLNCEEnvConfig
from vlnce_server.replay import resolve_replay_turns
from verl.workers.agent.rbs_mask import assert_no_replay_prefix_loss
from verl.trainer.ppo.causal_ract import (
    FrozenRewardScale,
    causal_ract_evidence_rows,
    compute_causal_ract_advantage,
)
from verl.trainer.ppo.structural_milestone import (
    apply_structural_milestone_advantage,
)
from verl.trainer.ppo.risk_set_flow import RiskSetFlowController
from verl.trainer.ppo.residual_credit import apply_residual_credit_advantage
from verl.trainer.ppo.residual_credit_history import (
    ResidualCreditHistory, make_credit_checkpoint, restore_credit_checkpoint,
)
from tools.rbs.length_frontier import LengthFrontierController
from tools.rbs.pac_anchor import PACAnchorMemory
from tools.rbs.route_bottleneck import RouteBottleneckMemory

WorkerType = Type[Worker]


def _require_vlnce_split(extra_info: dict) -> str:
    split = str(extra_info.get("split", "")).strip()
    if not split:
        raise ValueError(
            "VLNCE samples must provide extra_info.split; episode IDs are "
            "not unique across dataset splits"
        )
    return split


def _one_dimensional_object_array(values):
    """Preserve each variable-length value as one object-array element.

    ``np.array([[], []], dtype=object)`` has shape ``(2, 0)`` and cannot later
    receive a mined replay prefix.  Filling a preallocated 1-D object array is
    the fail-safe representation for empty and non-empty nested lists alike.
    """

    output = np.empty(len(values), dtype=object)
    for index, value in enumerate(values):
        output[index] = value
    return output


def _attach_frontier_gradient_guard_masks(batch: DataProto) -> dict[str, float]:
    """Partition policy tokens into reference and directed-intervention sources.

    The reference component is the original-distribution path: uniform groups,
    plus the coverage/exploration group retained by the length controller.
    Directed interventions are either a length-frontier group or a delayed AMR
    recovery group.  Replay-prefix tokens have already been removed from
    ``response_mask`` and therefore cannot enter either component.

    The masks are attached only after sequence balancing so tensor rows and the
    corresponding ``info`` records remain aligned on every DP rank.
    """

    if "response_mask" not in batch.batch or "advantages" not in batch.batch:
        raise RuntimeError(
            "frontier gradient guard requires response_mask and advantages"
        )
    info_rows = batch.non_tensor_batch.get("info")
    if info_rows is None or len(info_rows) != len(batch.batch):
        raise RuntimeError(
            "frontier gradient guard requires one rollout info record per row"
        )

    response_mask = batch.batch["response_mask"]
    response_length = int(batch.batch["responses"].size(1))
    if response_mask.shape[-1] != response_length:
        raise RuntimeError(
            "frontier gradient guard response-mask length mismatch: "
            f"{response_mask.shape[-1]} != {response_length}"
        )
    if "replay_prefix_mask" in batch.batch:
        replay_prefix = batch.batch["replay_prefix_mask"][:, -response_length:]
        assert_no_replay_prefix_loss(
            response_mask,
            replay_prefix,
            context="frontier gradient guard",
        )

    intervention_rows = []
    frontier_rows = []
    amr_rows = []
    length_bins = []
    reference_group_ids = set()
    intervention_group_ids = set()
    constrained_sampler_seen = False
    for row_index, info in enumerate(info_rows):
        if not isinstance(info, dict):
            raise TypeError(
                "frontier gradient guard rollout info must be a dict: "
                f"row={row_index}, type={type(info)!r}"
            )
        role = str(info.get("initial_normal_frontier_role", "")).strip()
        valid_reference_role = bool(
            role in {"uniform", "exploration"}
            or role.startswith(
                (
                    "capability_reference_",
                    "coverage_reference",
                    "reference_fallback_",
                    "uplift_reference",
                )
            )
        )
        valid_intervention_role = bool(
            role == "frontier"
            or role.startswith(
                (
                    "local_frontier",
                    "progressive_frontier",
                    "pac_",
                    "constrained_acquisition_frontier",
                    "uplift_acquisition_frontier",
                )
            )
        )
        constrained_sampler_seen = constrained_sampler_seen or role.startswith(
            (
                "capability_reference_",
                "coverage_reference",
                "reference_fallback_",
                "constrained_acquisition_frontier",
                "uplift_reference",
                "uplift_acquisition_frontier",
            )
        )
        if not (valid_reference_role or valid_intervention_role):
            raise RuntimeError(
                "frontier gradient guard found an invalid/missing sampler role: "
                f"row={row_index}, role={role!r}"
            )
        recovery = info.get("recovery_sampling") or {}
        strategy = str(recovery.get("strategy", ""))
        is_amr = bool(
            str(info.get("sample_state_type", "normal")) == "recoverable_best"
            and strategy in {
                "adaptive_maturation_4new",
                "adaptive_completion_maturation_4new",
            }
        )
        length_bin = int(info.get("initial_normal_length_bin", -1))
        if not 0 <= length_bin < 5:
            raise RuntimeError(
                "frontier gradient guard requires a valid raw-length bin: "
                f"row={row_index}, bin={length_bin}"
            )
        length_bins.append(length_bin)
        is_frontier = valid_intervention_role
        is_intervention = is_frontier or is_amr
        intervention_rows.append(is_intervention)
        frontier_rows.append(is_frontier)
        amr_rows.append(is_amr)
        group_id = (
            int(info.get("initial_normal_episode_id", info.get("episode_id", -1))),
            role,
        )
        if is_intervention:
            intervention_group_ids.add(group_id)
        else:
            reference_group_ids.add(group_id)

    overlap_groups = reference_group_ids.intersection(intervention_group_ids)
    if overlap_groups:
        raise RuntimeError(
            "a GRPO group was split across reference/intervention sources: "
            f"{sorted(overlap_groups)}"
        )

    row_selector = torch.tensor(
        intervention_rows,
        device=response_mask.device,
        dtype=response_mask.dtype,
    ).unsqueeze(-1)
    intervention_mask = response_mask * row_selector
    reference_mask = response_mask - intervention_mask
    if torch.any(reference_mask < 0):
        raise RuntimeError("frontier gradient guard created a negative mask")
    if torch.any(reference_mask.bool() & intervention_mask.bool()):
        raise RuntimeError("frontier gradient guard masks overlap")
    if not torch.equal(
        (reference_mask.bool() | intervention_mask.bool()),
        response_mask.bool(),
    ):
        raise RuntimeError(
            "frontier gradient guard masks do not partition actor tokens"
        )

    batch.batch["frontier_guard_reference_mask"] = reference_mask
    batch.batch["frontier_guard_intervention_mask"] = intervention_mask
    # Decide guard control flow on the complete pre-dispatch batch.  This
    # meta_info value is replicated to every DP rank.  A rank-local decision is
    # unsafe because one shard may contain no intervention actor tokens, which
    # would make FSDP ranks execute different backward/collective schedules.
    global_has_intervention = bool(
        int(intervention_mask.count_nonzero().detach().item()) > 0
    )
    batch.meta_info["frontier_guard_global_has_intervention"] = (
        global_has_intervention
    )

    # Formal source weighting for the capability-balanced objective.  The
    # coefficient is normalized over the full pre-dispatch batch.  The actor
    # later restores its exact magnitude despite micro-batch size one.
    row_tokens = response_mask.to(torch.float64).sum(dim=-1)
    bin_tensor = torch.tensor(
        length_bins, device=response_mask.device, dtype=torch.int64
    )
    reference_row_selector = ~torch.tensor(
        intervention_rows, device=response_mask.device, dtype=torch.bool
    )
    intervention_row_selector = ~reference_row_selector
    reference_tokens_by_bin = []
    for length_bin in range(5):
        reference_tokens_by_bin.append(
            row_tokens[reference_row_selector & (bin_tensor == length_bin)].sum()
        )
    active_reference_bins = [
        length_bin
        for length_bin, token_count in enumerate(reference_tokens_by_bin)
        if float(token_count.item()) > 0.0
    ]
    intervention_token_total = row_tokens[intervention_row_selector].sum()
    intervention_group_count = len(intervention_group_ids)
    if constrained_sampler_seen and intervention_group_count > 2:
        raise RuntimeError(
            "constrained intervention budget exceeded: "
            f"groups={intervention_group_count}, maximum=2"
        )
    rho = max(0.0, intervention_group_count / 8.0)
    if float(intervention_token_total.item()) <= 0.0:
        rho = 0.0
    if not active_reference_bins:
        raise RuntimeError(
            "frontier gradient guard has no capability-reference actor tokens"
        )
    coefficients = torch.zeros_like(row_tokens)
    for row_index in range(len(row_tokens)):
        token_count = row_tokens[row_index]
        if float(token_count.item()) <= 0.0:
            continue
        if bool(intervention_row_selector[row_index].item()):
            coefficients[row_index] = (
                rho * token_count / intervention_token_total.clamp_min(1.0)
            )
        else:
            length_bin = int(bin_tensor[row_index].item())
            coefficients[row_index] = (
                (1.0 - rho)
                * token_count
                / reference_tokens_by_bin[length_bin].clamp_min(1.0)
                / len(active_reference_bins)
            )
    coefficient_sum = float(coefficients.sum().item())
    if not math.isclose(coefficient_sum, 1.0, rel_tol=1.0e-6, abs_tol=1.0e-6):
        raise RuntimeError(
            "capability/intervention loss coefficients do not sum to one: "
            f"sum={coefficient_sum}, rho={rho}"
        )
    batch.batch["frontier_guard_loss_coefficient"] = coefficients.to(
        torch.float32
    ).unsqueeze(-1)
    batch.batch["frontier_guard_length_bin"] = bin_tensor.unsqueeze(-1)

    advantages = batch.batch["advantages"].to(torch.float32)
    reference_tokens = float(reference_mask.sum().item())
    intervention_tokens = float(intervention_mask.sum().item())

    def energy(mask):
        tokens = float(mask.sum().item())
        if tokens <= 0.0:
            return 0.0
        return float((advantages.square() * mask).sum().item() / tokens)

    return {
        "frontier_guard/reference_rows": float(
            len(intervention_rows) - sum(intervention_rows)
        ),
        "frontier_guard/intervention_rows": float(sum(intervention_rows)),
        "frontier_guard/frontier_rows": float(sum(frontier_rows)),
        "frontier_guard/amr_rows": float(sum(amr_rows)),
        "frontier_guard/frontier_amr_overlap_rows": float(
            sum(a and b for a, b in zip(frontier_rows, amr_rows))
        ),
        "frontier_guard/reference_groups": float(len(reference_group_ids)),
        "frontier_guard/intervention_groups": float(
            len(intervention_group_ids)
        ),
        "frontier_guard/rho": float(rho),
        "frontier_guard/active_reference_bins": float(
            len(active_reference_bins)
        ),
        "frontier_guard/loss_coefficient_sum": coefficient_sum,
        "frontier_guard/reference_tokens": reference_tokens,
        "frontier_guard/intervention_tokens": intervention_tokens,
        "frontier_guard/reference_advantage_energy": energy(reference_mask),
        "frontier_guard/intervention_advantage_energy": energy(
            intervention_mask
        ),
        "frontier_guard/global_has_intervention": float(
            global_has_intervention
        ),
    }


def _length_frontier_group_observations(
    batch: DataProto,
    *,
    expected_episode_ids,
    rollout_n: int,
):
    """Build initial-group observations after real GRPO advantages exist.

    Episode-start K/bin metadata is frozen by the rollout worker before any
    retry. For an initial 0/4 group, the eventual retry/AMR tensors must not
    contaminate the outer frontier's advantage diagnostics, so its G values
    remain zero while its full sampling cost is still recorded.
    """

    rollout_n = int(rollout_n)
    info_rows = batch.non_tensor_batch.get("info")
    if info_rows is None:
        raise RuntimeError(
            "length frontier requires rollout info after advantage computation"
        )
    if len(info_rows) != len(expected_episode_ids) * rollout_n:
        raise RuntimeError(
            "length frontier rollout size changed after batch balancing: "
            f"{len(info_rows)} != {len(expected_episode_ids) * rollout_n}"
        )
    response_mask = batch.batch["response_mask"].float()
    advantages = batch.batch["advantages"].float()
    task_advantages = batch.batch.get(
        "task_trajectory_advantages", batch.batch["advantages"]
    ).float()
    # Structural credit is an optional legacy objective.  TensorDict.get()
    # raises when no default is supplied, so V16 (which deliberately disables
    # that objective) must explicitly request the absent-value fallback.
    structural_advantages = batch.batch.get(
        "structural_segment_advantages", None
    )
    if structural_advantages is not None:
        structural_advantages = structural_advantages.float()
    token_rewards = batch.batch["token_level_rewards"].float()
    if response_mask.shape != advantages.shape or task_advantages.shape != advantages.shape:
        raise RuntimeError(
            "length frontier advantage/actor-mask shape mismatch"
        )
    if (
        structural_advantages is not None
        and structural_advantages.shape != advantages.shape
    ):
        raise RuntimeError(
            "length frontier structural-advantage shape mismatch"
        )

    grouped = defaultdict(list)
    for row_index, info in enumerate(info_rows):
        grouped[int(info["initial_normal_episode_id"])].append(
            (row_index, info)
        )
    expected_episode_ids = [int(value) for value in expected_episode_ids]
    if set(grouped) != set(expected_episode_ids):
        raise RuntimeError(
            "length frontier episode identities changed after balancing: "
            f"observed={sorted(grouped)}, expected={sorted(expected_episode_ids)}"
        )

    observations = []
    for episode_id in expected_episode_ids:
        rows = grouped[episode_id]
        if len(rows) != rollout_n:
            raise RuntimeError(
                f"episode {episode_id} has {len(rows)} branches, "
                f"expected {rollout_n}"
            )
        indices = [row_index for row_index, _ in rows]
        infos = [info for _, info in rows]
        success_counts = {
            int(info["initial_normal_group_success_count"])
            for info in infos
        }
        length_bins = {
            int(info["initial_normal_length_bin"]) for info in infos
        }
        roles = {
            str(info["initial_normal_frontier_role"]) for info in infos
        }
        oracle_success_counts = {
            int(info.get("initial_normal_group_oracle_success_count", 0))
            for info in infos
        }
        if (
            len(success_counts) != 1
            or len(length_bins) != 1
            or len(roles) != 1
            or len(oracle_success_counts) != 1
        ):
            raise RuntimeError(
                "initial metadata differs across balanced branches for "
                f"episode={episode_id}"
            )
        success_count = success_counts.pop()
        length_bin = length_bins.pop()
        frontier_role = roles.pop()
        oracle_success_count = oracle_success_counts.pop()
        completion_failure_count = sum(
            int(bool(info.get("initial_normal_branch_oracle_success", False)))
            and not bool(info.get("initial_normal_branch_task_success", False))
            for info in infos
        )
        if completion_failure_count != oracle_success_count - success_count:
            raise RuntimeError(
                "frozen initial completion-gap metadata is inconsistent: "
                f"episode={episode_id}, oracle={oracle_success_count}, "
                f"success={success_count}, gap={completion_failure_count}"
            )

        group_mask = response_mask[indices]
        actor_tokens = float(group_mask.sum().item())
        if success_count > 0:
            if actor_tokens <= 0:
                raise RuntimeError(
                    "accepted initial group unexpectedly has no actor tokens: "
                    f"episode={episode_id}, K={success_count}"
                )
            if "dynamic_resample_rounds" in batch.batch:
                retry_rounds = int(
                    batch.batch["dynamic_resample_rounds"][indices]
                    .sum()
                    .item()
                )
                if retry_rounds != 0:
                    raise RuntimeError(
                        "nonzero initial group was unexpectedly replaced: "
                        f"episode={episode_id}, K={success_count}, "
                        f"retry_rounds={retry_rounds}"
                    )
            g_all = float(
                (
                    advantages[indices].square() * group_mask
                ).sum().item()
                / actor_tokens
            )
        else:
            # The tensors now belong to official retry or AMR branches.
            g_all = 0.0
            actor_tokens = 0.0
        g_acq = g_all if 0 < success_count < rollout_n else 0.0
        e_expand_numerator = 0.0
        task_expand_numerator = 0.0
        structural_expand_numerator = 0.0
        frontier_acquisition_numerator = 0.0
        e_expand = 0.0
        if 0 < success_count < rollout_n:
            branch_successes = [
                bool(info.get("task_success", False)) for info in infos
            ]
            if sum(branch_successes) != success_count:
                raise RuntimeError(
                    "retained initial success labels changed after balancing: "
                    f"episode={episode_id}, metadata_K={success_count}, "
                    f"tensor_K={sum(branch_successes)}"
                )
            success_mask = torch.tensor(
                branch_successes,
                dtype=group_mask.dtype,
                device=group_mask.device,
            ).unsqueeze(-1)
            e_expand_numerator = float(
                (
                    advantages[indices].clamp_min(0.0).square()
                    * group_mask
                    * success_mask
                )
                .sum()
                .item()
            )
            task_expand_numerator = float(
                (
                    task_advantages[indices].clamp_min(0.0).square()
                    * group_mask
                    * success_mask
                )
                .sum()
                .item()
            )
            if structural_advantages is not None:
                # Structural credit on both successful and failed branches is
                # useful acquisition evidence inside an accepted task-mixed
                # group.  It shares the exact actor-advantage scale, so no
                # hand-written task/structure weighting is introduced.
                structural_expand_numerator = float(
                    (
                        structural_advantages[indices]
                        .clamp_min(0.0)
                        .square()
                        * group_mask
                    )
                    .sum()
                    .item()
                )
            frontier_acquisition_numerator = (
                task_expand_numerator + structural_expand_numerator
            )
            e_expand = e_expand_numerator / actor_tokens
        reward_std = 0.0
        if success_count > 0:
            branch_rewards = token_rewards[indices].sum(dim=-1)
            reward_std = float(
                torch.std(branch_rewards, unbiased=True).item()
                if len(indices) > 1
                else 0.0
            )
        if not math.isfinite(reward_std):
            reward_std = 0.0

        sampled_tokens = actor_tokens
        if "total_sampled_policy_tokens" in batch.batch:
            sampled_tokens = float(
                batch.batch["total_sampled_policy_tokens"][indices]
                .sum()
                .item()
            )
        discarded_actions = 0.0
        if "discarded_simulator_actions" in batch.batch:
            discarded_actions = float(
                batch.batch["discarded_simulator_actions"][indices]
                .sum()
                .item()
            )
        final_actions = sum(
            int(info.get("env_local_step", 0))
            + len(info.get("replay_history_actions", []))
            for info in infos
        )
        closed_loop_branches = []
        if frontier_role == "moving_retention":
            closed_loop_branches = [
                {
                    "task_success": bool(
                        info.get("initial_normal_branch_task_success", False)
                    ),
                    "oracle_success": bool(
                        info.get("initial_normal_branch_oracle_success", False)
                    ),
                    "trace": list(
                        info.get("initial_normal_closed_loop_trace", []) or []
                    ),
                }
                for info in infos
            ]
        observations.append(
            {
                "episode_id": episode_id,
                "frontier_role": frontier_role,
                "length_bin": length_bin,
                "success_count": success_count,
                "g_all": g_all,
                "g_acq": g_acq,
                "e_expand": e_expand,
                "e_expand_numerator": e_expand_numerator,
                "task_expand_numerator": task_expand_numerator,
                "structural_expand_numerator": (
                    structural_expand_numerator
                ),
                "frontier_acquisition_numerator": (
                    frontier_acquisition_numerator
                ),
                "actor_tokens": actor_tokens,
                "sampled_tokens": sampled_tokens,
                "simulator_actions": discarded_actions + final_actions,
                "oracle_success_count": oracle_success_count,
                "completion_failure_count": completion_failure_count,
                "cost_aware_progress": (
                    e_expand_numerator
                    / max(1.0, discarded_actions + final_actions)
                ),
                "reward_std": max(0.0, reward_std),
                "closed_loop_branches": closed_loop_branches,
            }
        )
    return observations


class Role(Enum):
    """
    To create more roles dynamically, you can subclass Role and add new members
    """

    Actor = 0
    Rollout = 1
    ActorRollout = 2
    Critic = 3
    RefPolicy = 4
    RewardModel = 5
    ActorRolloutRef = 6


@dataclass
class ResourcePoolManager:
    """
    Define a resource pool specification. Resource pool will be initialized first.
    """

    resource_pool_spec: dict[str, list[int]]
    mapping: dict[Role, str]
    resource_pool_dict: dict[str, RayResourcePool] = field(default_factory=dict)

    def create_resource_pool(self):
        for resource_pool_name, process_on_nodes in self.resource_pool_spec.items():
            # max_colocate_count means the number of WorkerGroups (i.e. processes) in each RayResourcePool
            # For FSDP backend, we recommend using max_colocate_count=1 that merge all WorkerGroups into one.
            # For Megatron backend, we recommend using max_colocate_count>1
            # that can utilize different WorkerGroup for differnt models
            resource_pool = RayResourcePool(
                process_on_nodes=process_on_nodes, use_gpu=True, max_colocate_count=1, name_prefix=resource_pool_name
            )
            self.resource_pool_dict[resource_pool_name] = resource_pool

        self._check_resource_available()

    def get_resource_pool(self, role: Role) -> RayResourcePool:
        """Get the resource pool of the worker_cls"""
        return self.resource_pool_dict[self.mapping[role]]

    def get_n_gpus(self) -> int:
        """Get the number of gpus in this cluster."""
        return sum([n_gpus for process_on_nodes in self.resource_pool_spec.values() for n_gpus in process_on_nodes])

    def _check_resource_available(self):
        """Check if the resource pool can be satisfied in this ray cluster."""
        node_available_resources = ray.state.available_resources_per_node()
        node_available_gpus = {
            node: node_info.get("GPU", 0) if "GPU" in node_info else node_info.get("NPU", 0)
            for node, node_info in node_available_resources.items()
        }

        # check total required gpus can be satisfied
        total_available_gpus = sum(node_available_gpus.values())
        total_required_gpus = sum(
            [n_gpus for process_on_nodes in self.resource_pool_spec.values() for n_gpus in process_on_nodes]
        )
        if total_available_gpus < total_required_gpus:
            raise ValueError(
                f"Total available GPUs {total_available_gpus} is less than total desired GPUs {total_required_gpus}"
            )

        # check each resource pool can be satisfied, O(#resource_pools * #nodes)
        for resource_pool_name, process_on_nodes in self.resource_pool_spec.items():
            num_gpus, num_nodes = process_on_nodes[0], len(process_on_nodes)
            for node, available_gpus in node_available_gpus.items():
                if available_gpus >= num_gpus:
                    node_available_gpus[node] -= num_gpus
                    num_nodes -= 1
                    if num_nodes == 0:
                        break
            if num_nodes > 0:
                raise ValueError(
                    f"Resource pool {resource_pool_name}: {num_gpus}*{num_nodes}"
                    + "cannot be satisfied in this ray cluster"
                )


def apply_kl_penalty(data: DataProto, kl_ctrl: core_algos.AdaptiveKLController, kl_penalty="kl", multi_turn=False):
    """Apply KL penalty to the token-level rewards.

    This function computes the KL divergence between the reference policy and current policy,
    then applies a penalty to the token-level rewards based on this divergence.

    Args:
        data (DataProto): The data containing batched model outputs and inputs.
        kl_ctrl (core_algos.AdaptiveKLController): Controller for adaptive KL penalty.
        kl_penalty (str, optional): Type of KL penalty to apply. Defaults to "kl".
        multi_turn (bool, optional): Whether the data is from a multi-turn conversation. Defaults to False.

    Returns:
        tuple: A tuple containing:
            - The updated data with token-level rewards adjusted by KL penalty
            - A dictionary of metrics related to the KL penalty
    """
    responses = data.batch["responses"]
    response_length = responses.size(1)
    token_level_scores = data.batch["token_level_scores"]
    batch_size = data.batch.batch_size[0]

    if multi_turn:
        loss_mask = data.batch["loss_mask"]
        response_mask = loss_mask[:, -response_length:]
    else:
        action_or_attn_mask = data.batch['action_mask'] if 'action_mask' in data.batch.keys() else data.batch['attention_mask']
        response_mask = action_or_attn_mask[:, -response_length:]

    # compute kl between ref_policy and current policy
    # When apply_kl_penalty, algorithm.use_kl_in_reward=True, so the reference model has been enabled.
    kld = core_algos.kl_penalty(
        data.batch["old_log_probs"], data.batch["ref_log_prob"], kl_penalty=kl_penalty
    )  # (batch_size, response_length)
    kld = kld * response_mask
    beta = kl_ctrl.value

    token_level_rewards = token_level_scores - beta * kld

    current_kl = masked_mean(kld, mask=response_mask, axis=-1)  # average over sequence
    current_kl = torch.mean(current_kl, dim=0).item()

    # according to https://github.com/huggingface/trl/blob/951ca1841f29114b969b57b26c7d3e80a39f75a0/trl/trainer/ppo_trainer.py#L837
    kl_ctrl.update(current_kl=current_kl, n_steps=batch_size)
    data.batch["token_level_rewards"] = token_level_rewards

    metrics = {"actor/reward_kl_penalty": current_kl, "actor/reward_kl_penalty_coeff": beta}

    return data, metrics


def compute_response_mask(data: DataProto):
    """Compute the attention mask for the response part of the sequence.

    This function extracts the portion of the attention mask that corresponds to the model's response,
    which is used for masking computations that should only apply to response tokens.

    Args:
        data (DataProto): The data containing batched model outputs and inputs.

    Returns:
        torch.Tensor: The attention mask for the response tokens.
    """
    responses = data.batch["responses"]
    response_length = responses.size(1)
    action_or_attn_mask = data.batch['action_mask'] if 'action_mask' in data.batch.keys() else data.batch['attention_mask']
    return action_or_attn_mask[:, -response_length:]


def compute_advantage(
    data: DataProto,
    adv_estimator,
    gamma=1.0,
    lam=1.0,
    num_repeat=1,
    multi_turn=False,
    norm_adv_by_std_in_grpo=True,
    config=None,
):
    """Compute advantage estimates for policy optimization.

    This function computes advantage estimates using various estimators like GAE, GRPO, REINFORCE++, etc.
    The advantage estimates are used to guide policy optimization in RL algorithms.

    Args:
        data (DataProto): The data containing batched model outputs and inputs.
        adv_estimator: The advantage estimator to use (e.g., GAE, GRPO, REINFORCE++).
        gamma (float, optional): Discount factor for future rewards. Defaults to 1.0.
        lam (float, optional): Lambda parameter for GAE. Defaults to 1.0.
        num_repeat (int, optional): Number of times to repeat the computation. Defaults to 1.
        multi_turn (bool, optional): Whether the data is from a multi-turn conversation. Defaults to False.
        norm_adv_by_std_in_grpo (bool, optional): Whether to normalize advantages by standard deviation in
            GRPO. Defaults to True.
        config (dict, optional): Configuration dictionary for algorithm settings. Defaults to None.

    Returns:
        DataProto: The updated data with computed advantages and returns.
    """
    # Back-compatible with trainers that do not compute response mask in fit
    if "response_mask" not in data.batch.keys():
        data.batch["response_mask"] = compute_response_mask(data)
    # prepare response group
    if adv_estimator == AdvantageEstimator.GAE:
        # Compute advantages and returns using Generalized Advantage Estimation (GAE)
        advantages, returns = core_algos.compute_gae_advantage_return(
            token_level_rewards=data.batch["token_level_rewards"],
            values=data.batch["values"],
            response_mask=data.batch["response_mask"],
            gamma=gamma,
            lam=lam,
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
        if config.get("use_pf_ppo", False):
            data = core_algos.compute_pf_ppo_reweight_data(
                data,
                config.get("pf_ppo_reweight_method", "pow"),
                config.get("pf_ppo_weight_pow", 2.0),
            )
    elif adv_estimator == AdvantageEstimator.GRPO:
        # Initialize the mask for GRPO calculation
        grpo_calculation_mask = data.batch["response_mask"]
        if multi_turn:
            # If multi-turn, replace the mask with the relevant part of loss_mask
            # Get length from the initial response mask
            response_length = grpo_calculation_mask.size(1)
            # This mask is the one intended for GRPO
            grpo_calculation_mask = data.batch["loss_mask"][:, -response_length:]
        # Call compute_grpo_outcome_advantage with parameters matching its definition
        advantages, returns = core_algos.compute_grpo_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            response_mask=grpo_calculation_mask,
            index=data.non_tensor_batch["uid"],
            norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    else:
        # handle all other adv estimator type other than GAE and GRPO
        adv_estimator_fn = core_algos.get_adv_estimator_fn(adv_estimator)
        adv_kwargs = {
            "token_level_rewards": data.batch["token_level_rewards"],
            "response_mask": data.batch["response_mask"],
            "config": config,
        }
        if "uid" in data.non_tensor_batch:  # optional
            adv_kwargs["index"] = data.non_tensor_batch["uid"]
        if "reward_baselines" in data.batch:  # optional
            adv_kwargs["reward_baselines"] = data.batch["reward_baselines"]

        # calculate advantage estimator
        advantages, returns = adv_estimator_fn(**adv_kwargs)
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    return data


class RayPPOTrainer:
    # TODO: support each role have individual ray_worker_group_cls,
    # i.e., support different backend of different role
    def __init__(
        self,
        config,
        tokenizer,
        role_worker_mapping: dict[Role, WorkerType],
        resource_pool_manager: ResourcePoolManager,
        ray_worker_group_cls: RayWorkerGroup = RayWorkerGroup,
        processor=None,
        reward_fn=None,
        val_reward_fn=None,
        train_dataset: Optional[Dataset] = None,
        val_dataset: Optional[Dataset] = None,
        collate_fn=None,
        train_sampler: Optional[Sampler] = None,
        device_name="cuda",
    ):
        """
        Initialize distributed PPO trainer with Ray backend.
        Note that this trainer runs on the driver process on a single CPU/GPU node.

        Args:
            config: Configuration object containing training parameters.
            tokenizer: Tokenizer used for encoding and decoding text.
            role_worker_mapping (dict[Role, WorkerType]): Mapping from roles to worker classes.
            resource_pool_manager (ResourcePoolManager): Manager for Ray resource pools.
            ray_worker_group_cls (RayWorkerGroup, optional): Class for Ray worker groups. Defaults to RayWorkerGroup.
            processor: Optional data processor, used for multimodal data
            reward_fn: Function for computing rewards during training.
            val_reward_fn: Function for computing rewards during validation.
            train_dataset (Optional[Dataset], optional): Training dataset. Defaults to None.
            val_dataset (Optional[Dataset], optional): Validation dataset. Defaults to None.
            collate_fn: Function to collate data samples into batches.
            train_sampler (Optional[Sampler], optional): Sampler for the training dataset. Defaults to None.
            device_name (str, optional): Device name for training (e.g., "cuda", "cpu"). Defaults to "cuda".
        """

        # Store the tokenizer for text processing
        self.tokenizer = tokenizer
        self.processor = processor
        self.config = config
        self.reward_fn = reward_fn
        self.val_reward_fn = val_reward_fn

        self.hybrid_engine = config.actor_rollout_ref.hybrid_engine
        assert self.hybrid_engine, "Currently, only support hybrid engine"

        if self.hybrid_engine:
            assert Role.ActorRollout in role_worker_mapping, f"{role_worker_mapping.keys()=}"

        self.role_worker_mapping = role_worker_mapping
        self.resource_pool_manager = resource_pool_manager
        self.use_reference_policy = Role.RefPolicy in role_worker_mapping
        self.use_rm = Role.RewardModel in role_worker_mapping
        self.ray_worker_group_cls = ray_worker_group_cls
        self.device_name = device_name
        self.validation_generations_logger = ValidationGenerationsLogger()

        self.causal_ract_reward_scale = None
        causal_ract_cfg = self.config.algorithm.get("causal_ract", {})
        if bool(causal_ract_cfg.get("enable", False)):
            self.causal_ract_reward_scale = FrozenRewardScale(
                window_steps=int(causal_ract_cfg.get("scale_window_steps", 20)),
                min_scale=float(causal_ract_cfg.get("min_reward_scale", 1.0)),
                initial_scale=float(
                    causal_ract_cfg.get("initial_reward_scale", 7.5)
                ),
            )

        # if ref_in_actor is True, the reference policy will be actor without lora applied
        self.ref_in_actor = config.actor_rollout_ref.model.get("lora_rank", 0) > 0

        # define in-reward KL control
        # kl loss control currently not suppoorted
        if config.algorithm.use_kl_in_reward:
            self.kl_ctrl_in_reward = core_algos.get_kl_controller(config.algorithm.kl_ctrl)

        if self.config.algorithm.adv_estimator == AdvantageEstimator.GAE:
            self.use_critic = True
        elif self.config.algorithm.adv_estimator in [
            AdvantageEstimator.SAPO,
            AdvantageEstimator.GRPO,
            AdvantageEstimator.GRPO_PASSK,
            AdvantageEstimator.REINFORCE_PLUS_PLUS,
            AdvantageEstimator.REMAX,
            AdvantageEstimator.RLOO,
            AdvantageEstimator.OPO,
            AdvantageEstimator.REINFORCE_PLUS_PLUS_BASELINE,
        ]:
            self.use_critic = False
        else:
            raise NotImplementedError

        self._validate_config()
        self._create_dataloader(train_dataset, val_dataset, collate_fn, train_sampler)

    def _validate_config(self):
        config = self.config
        if config.algorithm.adv_estimator == AdvantageEstimator.SAPO:
            from verl.trainer.ppo.sapo_config import validate_sapo_config
            validate_sapo_config(config)
        causal_ract_cfg = config.algorithm.get("causal_ract", {})
        algorithm_ract = bool(causal_ract_cfg.get("enable", False))
        agent_ract = bool(
            config.actor_rollout_ref.rollout.agent.get(
                "causal_ract", {}
            ).get("enable", False)
        )
        if algorithm_ract != agent_ract:
            raise ValueError(
                "algorithm.causal_ract.enable and agent.causal_ract.enable "
                "must be changed together"
            )
        if algorithm_ract:
            agent_cfg = config.actor_rollout_ref.rollout.agent
            incompatible = {
                "data.length_frontier": bool(
                    config.data.get("length_frontier", {}).get("enable", False)
                ),
                "algorithm.pac_anchor": bool(
                    config.algorithm.get("pac_anchor", {}).get("enable", False)
                ),
                "actor.pac_anchor_loss": bool(
                    config.actor_rollout_ref.actor.get(
                        "pac_anchor_loss", {}
                    ).get("enable", False)
                ),
                "agent.recovery_sampling": bool(
                    agent_cfg.get("recovery_sampling", {}).get("enable", False)
                ),
                "agent.rbs": bool(
                    agent_cfg.get("rbs", {}).get("enable", False)
                ),
                "agent.state_action_imitation": bool(
                    agent_cfg.get("state_action_imitation", {}).get(
                        "enable", False
                    )
                ),
            }
            active = [name for name, enabled in incompatible.items() if enabled]
            if active:
                raise ValueError(
                    "Causal-RACT must run without other interventions: "
                    + ", ".join(active)
                )
            if int(config.actor_rollout_ref.rollout.n) != 4:
                raise ValueError("Causal-RACT v2 requires rollout.n=4")
            if config.algorithm.adv_estimator != AdvantageEstimator.GRPO:
                raise ValueError("Causal-RACT v2 requires the GRPO trainer path")
            if bool(config.algorithm.use_kl_in_reward):
                raise ValueError(
                    "Causal-RACT raw-return LOO forbids KL inside the reward"
                )
            if str(
                config.actor_rollout_ref.actor.policy_loss.get(
                    "loss_mode", "vanilla"
                )
            ) != "vanilla":
                raise ValueError(
                    "Causal-RACT v2 requires the vanilla clipped PPO loss"
                )
        # number of GPUs total
        n_gpus = config.trainer.n_gpus_per_node * config.trainer.nnodes
        if config.actor_rollout_ref.actor.strategy == "megatron":
            model_parallel_size = (
                config.actor_rollout_ref.actor.megatron.tensor_model_parallel_size
                * config.actor_rollout_ref.actor.megatron.pipeline_model_parallel_size
            )
            assert (
                n_gpus % (model_parallel_size * config.actor_rollout_ref.actor.megatron.context_parallel_size) == 0
            ), (
                f"n_gpus ({n_gpus}) must be divisible by model_parallel_size ({model_parallel_size}) times "
                f"context_parallel_size ({config.actor_rollout_ref.actor.megatron.context_parallel_size})"
            )
            megatron_dp = n_gpus // (
                model_parallel_size * config.actor_rollout_ref.actor.megatron.context_parallel_size
            )
            minimal_bsz = megatron_dp * config.actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu
        else:
            minimal_bsz = n_gpus

        # 1. Check total batch size for data correctness
        real_train_batch_size = config.data.train_batch_size * config.actor_rollout_ref.rollout.n
        assert real_train_batch_size % minimal_bsz == 0, (
            f"real_train_batch_size ({real_train_batch_size}) must be divisible by minimal possible batch size "
            f"({minimal_bsz})"
        )

        # A helper function to check "micro_batch_size" vs "micro_batch_size_per_gpu"
        # We throw an error if the user sets both. The new convention is "..._micro_batch_size_per_gpu".
        def check_mutually_exclusive(mbs, mbs_per_gpu, name: str):
            settings = {
                "actor_rollout_ref.actor": "micro_batch_size",
                "critic": "micro_batch_size",
                "reward_model": "micro_batch_size",
                "actor_rollout_ref.ref": "log_prob_micro_batch_size",
                "actor_rollout_ref.rollout": "log_prob_micro_batch_size",
            }

            if name in settings:
                param = settings[name]
                param_per_gpu = f"{param}_per_gpu"

                if mbs is None and mbs_per_gpu is None:
                    raise ValueError(
                        f"[{name}] Please set at least one of '{name}.{param}' or '{name}.{param_per_gpu}'."
                    )

                if mbs is not None and mbs_per_gpu is not None:
                    raise ValueError(
                        f"[{name}] You have set both '{name}.{param}' AND '{name}.{param_per_gpu}'. Please remove "
                        f"'{name}.{param}' because only '*_{param_per_gpu}' is supported (the former is deprecated)."
                    )

        if not config.actor_rollout_ref.actor.use_dynamic_bsz:
            # actor: ppo_micro_batch_size vs. ppo_micro_batch_size_per_gpu
            check_mutually_exclusive(
                config.actor_rollout_ref.actor.ppo_micro_batch_size,
                config.actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu,
                "actor_rollout_ref.actor",
            )

            if self.use_reference_policy:
                # reference: log_prob_micro_batch_size vs. log_prob_micro_batch_size_per_gpu
                check_mutually_exclusive(
                    config.actor_rollout_ref.ref.log_prob_micro_batch_size,
                    config.actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu,
                    "actor_rollout_ref.ref",
                )

            #  The rollout section also has log_prob_micro_batch_size vs. log_prob_micro_batch_size_per_gpu
            check_mutually_exclusive(
                config.actor_rollout_ref.rollout.log_prob_micro_batch_size,
                config.actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu,
                "actor_rollout_ref.rollout",
            )

        if self.use_critic and not config.critic.use_dynamic_bsz:
            # Check for critic micro-batch size conflicts
            check_mutually_exclusive(
                config.critic.ppo_micro_batch_size, config.critic.ppo_micro_batch_size_per_gpu, "critic"
            )

        # Check for reward model micro-batch size conflicts
        if config.reward_model.enable and not config.reward_model.use_dynamic_bsz:
            check_mutually_exclusive(
                config.reward_model.micro_batch_size, config.reward_model.micro_batch_size_per_gpu, "reward_model"
            )

        # Actor
        # check if train_batch_size is larger than ppo_mini_batch_size
        # if NOT dynamic_bsz, we must ensure:
        #    ppo_mini_batch_size is divisible by ppo_micro_batch_size
        #    ppo_micro_batch_size * sequence_parallel_size >= n_gpus
        if not config.actor_rollout_ref.actor.use_dynamic_bsz:
            assert config.data.train_batch_size >= config.actor_rollout_ref.actor.ppo_mini_batch_size
            sp_size = config.actor_rollout_ref.actor.get("ulysses_sequence_parallel_size", 1)
            if config.actor_rollout_ref.actor.ppo_micro_batch_size is not None:
                assert (
                    config.actor_rollout_ref.actor.ppo_mini_batch_size
                    % config.actor_rollout_ref.actor.ppo_micro_batch_size
                    == 0
                )
                assert config.actor_rollout_ref.actor.ppo_micro_batch_size * sp_size >= n_gpus

        assert config.actor_rollout_ref.actor.loss_agg_mode in [
            "token-mean",
            "seq-mean-token-sum",
            "seq-mean-token-mean",
            "seq-mean-token-sum-norm",
        ], f"Invalid loss_agg_mode: {config.actor_rollout_ref.actor.loss_agg_mode}"

        if config.algorithm.use_kl_in_reward and config.actor_rollout_ref.actor.use_kl_loss:
            print("NOTICE: You have both enabled in-reward kl and kl loss.")

        # critic
        if self.use_critic and not config.critic.use_dynamic_bsz:
            assert config.data.train_batch_size >= config.critic.ppo_mini_batch_size
            sp_size = config.critic.get("ulysses_sequence_parallel_size", 1)
            if config.critic.ppo_micro_batch_size is not None:
                assert config.critic.ppo_mini_batch_size % config.critic.ppo_micro_batch_size == 0
                assert config.critic.ppo_micro_batch_size * sp_size >= n_gpus

        # Check if use_remove_padding is enabled when using sequence parallelism for fsdp
        if config.actor_rollout_ref.actor.strategy == "fsdp" and (
            config.actor_rollout_ref.actor.get("ulysses_sequence_parallel_size", 1) > 1
            or config.actor_rollout_ref.ref.get("ulysses_sequence_parallel_size", 1) > 1
        ):
            assert config.actor_rollout_ref.model.use_remove_padding, (
                "When using sequence parallelism for actor/ref policy, you must enable `use_remove_padding`."
            )

        if self.use_critic and config.critic.strategy == "fsdp":
            if config.critic.get("ulysses_sequence_parallel_size", 1) > 1:
                assert config.critic.model.use_remove_padding, (
                    "When using sequence parallelism for critic, you must enable `use_remove_padding`."
                )

        if config.data.get("val_batch_size", None) is not None:
            print(
                "WARNING: val_batch_size is deprecated."
                + " Validation datasets are sent to inference engines as a whole batch,"
                + " which will schedule the memory themselves."
            )

        # check eval config
        if config.actor_rollout_ref.rollout.val_kwargs.do_sample:
            assert config.actor_rollout_ref.rollout.temperature > 0, (
                "validation gen temperature should be greater than 0 when enabling do_sample"
            )

        # check multi_turn with tool config
        if config.actor_rollout_ref.rollout.multi_turn.enable:
            assert (
                config.actor_rollout_ref.rollout.multi_turn.tool_config_path is not None
                or config.actor_rollout_ref.rollout.multi_turn.interaction_config_path is not None
            ), (
                "tool_config_path or interaction_config_path must be set when enabling multi_turn with tool, "
                "due to no role-playing support"
            )
            assert config.algorithm.adv_estimator in [AdvantageEstimator.GRPO], (
                "only GRPO is tested for multi-turn with tool"
            )

        print("[validate_config] All configuration checks passed successfully!")

    def _create_dataloader(self, train_dataset, val_dataset, collate_fn, train_sampler):
        """
        Creates the train and validation dataloaders.
        """
        # TODO: we have to make sure the batch size is divisible by the dp size
        from verl.trainer.main_ppo import create_rl_dataset, create_rl_sampler

        if train_dataset is None:
            train_dataset = create_rl_dataset(
                self.config.data.train_files, self.config.data, self.tokenizer, self.processor
            )
        if val_dataset is None:
            val_dataset = create_rl_dataset(
                self.config.data.val_files, self.config.data, self.tokenizer, self.processor
            )
        self.train_dataset, self.val_dataset = train_dataset, val_dataset

        if train_sampler is None:
            train_sampler = create_rl_sampler(self.config.data, self.train_dataset)
        if collate_fn is None:
            from verl.utils.dataset.rl_dataset import collate_fn as default_collate_fn

            collate_fn = default_collate_fn
        self._train_collate_fn = collate_fn

        self.train_dataloader = StatefulDataLoader(
            dataset=self.train_dataset,
            batch_size=self.config.data.get("gen_batch_size", self.config.data.train_batch_size),
            num_workers=self.config.data.get("dataloader_num_workers", 8),
            drop_last=True,
            collate_fn=collate_fn,
            sampler=train_sampler,
        )

        val_batch_size = self.config.data.val_batch_size  # Prefer config value if set
        if val_batch_size is None:
            val_batch_size = len(self.val_dataset)

        self.val_dataloader = StatefulDataLoader(
            dataset=self.val_dataset,
            batch_size=val_batch_size,
            num_workers=self.config.data.get("dataloader_num_workers", 8),
            shuffle=self.config.data.get("validation_shuffle", True),
            drop_last=False,
            collate_fn=collate_fn,
        )

        assert len(self.train_dataloader) >= 1, "Train dataloader is empty!"
        assert len(self.val_dataloader) >= 1, "Validation dataloader is empty!"

        print(
            f"Size of train dataloader: {len(self.train_dataloader)}, Size of val dataloader: "
            f"{len(self.val_dataloader)}"
        )

        total_training_steps = len(self.train_dataloader) * self.config.trainer.total_epochs

        if self.config.trainer.total_training_steps is not None:
            total_training_steps = self.config.trainer.total_training_steps

        self.total_training_steps = total_training_steps
        print(f"Total training steps: {self.total_training_steps}")

        self.length_frontier_controller = None
        length_frontier_cfg = self.config.data.get("length_frontier", {})
        if bool(length_frontier_cfg.get("enable", False)):
            expected_counts = length_frontier_cfg.get(
                "expected_bin_counts", [813, 822, 799, 809, 757]
            )
            self.length_frontier_controller = LengthFrontierController(
                dataset=self.train_dataset,
                raw_gt_path=str(length_frontier_cfg.raw_gt_path),
                train_episodes_path=str(
                    length_frontier_cfg.train_episodes_path
                ),
                seed=int(length_frontier_cfg.get("seed", self.config.data.seed)),
                batch_size=int(self.config.data.train_batch_size),
                warmup_steps=int(length_frontier_cfg.get("warmup_steps", 20)),
                controller_period=int(
                    length_frontier_cfg.get("controller_period", 20)
                ),
                posterior_decay=float(
                    length_frontier_cfg.get("posterior_decay", 0.85)
                ),
                min_frontier_slots=int(
                    length_frontier_cfg.get("min_frontier_slots", 2)
                ),
                max_frontier_slots=int(
                    length_frontier_cfg.get("max_frontier_slots", 5)
                ),
                exploration_slots=int(
                    length_frontier_cfg.get("exploration_slots", 1)
                ),
                max_per_length_bin=int(
                    length_frontier_cfg.get("max_per_length_bin", 3)
                ),
                max_per_scene=int(
                    length_frontier_cfg.get("max_per_scene", 2)
                ),
                health_r_low=float(
                    length_frontier_cfg.get("health_r_low", 0.47)
                ),
                health_r_high=float(
                    length_frontier_cfg.get("health_r_high", 0.53)
                ),
                health_d_max=float(
                    length_frontier_cfg.get("health_d_max", 0.10)
                ),
                b_tie_tolerance=float(
                    length_frontier_cfg.get("b_tie_tolerance", 0.01)
                ),
                kl_tie_tolerance=float(
                    length_frontier_cfg.get("kl_tie_tolerance", 1.0e-8)
                ),
                a_drop_trigger=float(
                    length_frontier_cfg.get("a_drop_trigger", 0.08)
                ),
                posterior_direction_trigger=float(
                    length_frontier_cfg.get(
                        "posterior_direction_trigger", 0.80
                    )
                ),
                direction_mc_samples=int(
                    length_frontier_cfg.get("direction_mc_samples", 512)
                ),
                sampling_mode=str(
                    length_frontier_cfg.get("sampling_mode", "global_v1")
                ),
                progressive_history_steps=int(
                    length_frontier_cfg.get(
                        "progressive_history_steps", 50
                    )
                ),
                progressive_min_groups=int(
                    length_frontier_cfg.get("progressive_min_groups", 20)
                ),
                progressive_min_mixed_groups=int(
                    length_frontier_cfg.get(
                        "progressive_min_mixed_groups", 5
                    )
                ),
                progressive_bootstrap_samples=int(
                    length_frontier_cfg.get(
                        "progressive_bootstrap_samples", 1000
                    )
                ),
                progressive_ci_lower=float(
                    length_frontier_cfg.get(
                        "progressive_ci_lower", 0.10
                    )
                ),
                progressive_ci_upper=float(
                    length_frontier_cfg.get(
                        "progressive_ci_upper", 0.90
                    )
                ),
                progressive_promotion_windows=int(
                    length_frontier_cfg.get(
                        "progressive_promotion_windows", 2
                    )
                ),
                progressive_rollback_windows=int(
                    length_frontier_cfg.get(
                        "progressive_rollback_windows", 3
                    )
                ),
                progressive_cooldown_steps=int(
                    length_frontier_cfg.get(
                        "progressive_cooldown_steps", 20
                    )
                ),
                progressive_hard_slot_r_high=float(
                    length_frontier_cfg.get(
                        "progressive_hard_slot_r_high", 0.50
                    )
                ),
                progressive_hard_slot_r_low=float(
                    length_frontier_cfg.get(
                        "progressive_hard_slot_r_low", 0.45
                    )
                ),
                progressive_hard_slot_tail_margin=float(
                    length_frontier_cfg.get(
                        "progressive_hard_slot_tail_margin", 0.03
                    )
                ),
                progressive_hard_slot_windows=int(
                    length_frontier_cfg.get(
                        "progressive_hard_slot_windows", 2
                    )
                ),
                progressive_probe_ratio=float(
                    length_frontier_cfg.get(
                        "progressive_probe_ratio", 0.80
                    )
                ),
                progressive_probe_probability=float(
                    length_frontier_cfg.get(
                        "progressive_probe_probability", 0.80
                    )
                ),
                progressive_probe_score_threshold=float(
                    length_frontier_cfg.get(
                        "progressive_probe_score_threshold", 0.75
                    )
                ),
                progressive_transition_lcb_ratio=float(
                    length_frontier_cfg.get(
                        "progressive_transition_lcb_ratio", 0.70
                    )
                ),
                progressive_rollback_ratio=float(
                    length_frontier_cfg.get(
                        "progressive_rollback_ratio", 0.70
                    )
                ),
                progressive_rollback_probability=float(
                    length_frontier_cfg.get(
                        "progressive_rollback_probability", 0.20
                    )
                ),
                constrained_min_groups=int(
                    length_frontier_cfg.get("constrained_min_groups", 8)
                ),
                constrained_min_mixed_groups=int(
                    length_frontier_cfg.get(
                        "constrained_min_mixed_groups", 2
                    )
                ),
                constrained_max_sim_cost_ratio=float(
                    length_frontier_cfg.get(
                        "constrained_max_sim_cost_ratio", 1.50
                    )
                ),
                constrained_max_token_cost_ratio=float(
                    length_frontier_cfg.get(
                        "constrained_max_token_cost_ratio", 1.50
                    )
                ),
                constrained_min_sim_lcb=float(
                    length_frontier_cfg.get(
                        "constrained_min_sim_lcb", 0.0
                    )
                ),
                constrained_min_token_lcb=float(
                    length_frontier_cfg.get(
                        "constrained_min_token_lcb", 0.0
                    )
                ),
                constrained_reserved_amr_slots=int(
                    length_frontier_cfg.get(
                        "constrained_reserved_amr_slots", 1
                    )
                ),
                uplift_min_relative_gain=float(
                    length_frontier_cfg.get(
                        "uplift_min_relative_gain", 0.05
                    )
                ),
                uplift_deploy_probability=float(
                    length_frontier_cfg.get(
                        "uplift_deploy_probability", 0.80
                    )
                ),
                moving_structural_signal=bool(
                    length_frontier_cfg.get(
                        "moving_structural_signal", False
                    )
                ),
                moving_challenger_gate=bool(
                    length_frontier_cfg.get(
                        "moving_challenger_gate", False
                    )
                ),
                moving_task_primary_signal=bool(
                    length_frontier_cfg.get(
                        "moving_task_primary_signal", False
                    )
                ),
                moving_marginal_gate=bool(
                    length_frontier_cfg.get("moving_marginal_gate", False)
                ),
                moving_residual_flow_gate=bool(
                    length_frontier_cfg.get(
                        "moving_residual_flow_gate", False
                    )
                ),
                moving_optimistic_lease=bool(
                    length_frontier_cfg.get(
                        "moving_optimistic_lease", False
                    )
                ),
                expected_bin_counts=(
                    None
                    if expected_counts is None
                    else [int(value) for value in expected_counts]
                ),
            )
            print(
                "[Length Frontier] enabled: mode="
                f"{self.length_frontier_controller.sampling_mode}, raw GT bins="
                f"{[len(v) for v in self.length_frontier_controller.indices_by_bin]}"
            )

        self.residual_credit_enabled = bool(self.config.algorithm.get("residual_credit", {}).get("enable", False))
        self.residual_credit_history = None
        history_cap_enabled = bool(self.config.algorithm.get("residual_credit", {}).get("history_cap", {}).get("enable", False))
        if history_cap_enabled and not self.residual_credit_enabled:
            raise RuntimeError("history cap requires residual credit to be enabled")
        if self.residual_credit_enabled:
            if self.causal_ract_reward_scale is not None:
                raise RuntimeError("RCR must start from original task GRPO, not Causal-RACT credit")
            if int(self.config.actor_rollout_ref.rollout.n) != 4 or str(self.config.algorithm.adv_estimator) != "grpo":
                raise RuntimeError("RCR requires outcome GRPO and complete G=4 actor groups")
            for name in ("structural_milestone", "risk_set_flow"):
                if bool(self.config.algorithm.get(name, {}).get("enable", False)):
                    raise RuntimeError(f"RCR cannot coexist with additive {name} actor credit")
            actor_cfg = self.config.actor_rollout_ref.actor
            for name in ("frontier_gradient_guard", "structural_gradient_guard", "pac_anchor_loss", "ract_gradient_repair"):
                if bool(actor_cfg.get(name, {}).get("enable", False)):
                    raise RuntimeError(f"RCR first trial forbids auxiliary actor path: {name}")
            agent_cfg = self.config.actor_rollout_ref.rollout.agent.get("structural_milestone", {})
            if not agent_cfg.get("enable", False) or not agent_cfg.get("independent_terminal_edges", False):
                raise RuntimeError("RCR needs physical milestone recording + independent terminal evidence")
            print("[Residual Credit] current-G4 residual redistribution, no additive loss/gradient guard")
            if history_cap_enabled:
                if (str(self.config.algorithm.residual_credit.mode) != "residual"
                        or not self.config.algorithm.residual_credit.shrinkage
                        or int(self.config.trainer.critic_warmup) > 0):
                    raise RuntimeError("history cap requires residual+balance and an actor update every step")
                self.residual_credit_history = ResidualCreditHistory(
                    OmegaConf.to_container(self.config.algorithm.residual_credit, resolve=True))
                print("[Residual Credit] lagged signed history cap enabled; commit only after actor update")

        self.risk_set_flow_controller = None
        risk_set_flow_cfg = self.config.algorithm.get("risk_set_flow", {})
        if bool(risk_set_flow_cfg.get("enable", False)):
            if int(self.config.actor_rollout_ref.rollout.n) != 4:
                raise RuntimeError("V16 risk-set flow requires fixed actor G=4")
            structural_agent_cfg = self.config.actor_rollout_ref.rollout.agent.get(
                "structural_milestone", {}
            )
            if not bool(structural_agent_cfg.get("enable", False)):
                raise RuntimeError(
                    "V16 risk-set flow requires rollout structural milestones"
                )
            if not bool(
                structural_agent_cfg.get("independent_terminal_edges", False)
            ):
                raise RuntimeError(
                    "V16 risk-set flow requires independent terminal edges"
                )
            if bool(
                self.config.algorithm.get("structural_milestone", {}).get(
                    "enable", False
                )
            ):
                raise RuntimeError(
                    "risk-set flow and legacy structural milestone credit are "
                    "mutually exclusive"
                )
            self.risk_set_flow_controller = RiskSetFlowController(
                decay=float(risk_set_flow_cfg.get("decay", 0.85)),
                decay_period=int(
                    risk_set_flow_cfg.get("decay_period", 20)
                ),
                prior_information=float(
                    risk_set_flow_cfg.get("prior_information", 1.0)
                ),
            )
            print(
                "[Risk-set Flow] enabled: lagged reference evidence, "
                "independent terminal edge, fixed actor G=4"
            )

        self.pac_anchor_memory = None
        pac_anchor_cfg = self.config.algorithm.get("pac_anchor", {})
        if bool(pac_anchor_cfg.get("enable", False)):
            if self.length_frontier_controller is None:
                raise RuntimeError(
                    "PAC-GRPO requires the checkpointable episode sampler"
                )
            if not bool(
                self.config.actor_rollout_ref.actor.get(
                    "pac_anchor_loss", {}
                ).get("enable", False)
            ):
                raise RuntimeError(
                    "algorithm.pac_anchor and actor PAC loss must be enabled together"
                )
            if bool(
                self.config.actor_rollout_ref.actor.get(
                    "use_dynamic_bsz", False
                )
            ):
                raise RuntimeError(
                    "PAC-v1 requires fixed actor micro-batches so every FSDP "
                    "rank enters the anchor forward at the same collective point"
                )
            if bool(
                self.config.actor_rollout_ref.actor.get("shuffle", False)
            ):
                raise RuntimeError(
                    "PAC-v1 requires deterministic PPO mini-batch order"
                )
            if int(
                self.config.actor_rollout_ref.actor.get(
                    "ulysses_sequence_parallel_size", 1
                )
            ) != 1:
                raise RuntimeError(
                    "PAC-v1 has only been validated with sequence parallel "
                    "size 1; anchor row placement must not be guessed for "
                    "sequence-parallel shards"
                )
            protection_mode = str(
                pac_anchor_cfg.get("protection_mode", "route_token_cvar")
            ).strip().lower()
            if protection_mode not in {
                "route_token_cvar",
                "route_bottleneck",
            }:
                raise RuntimeError(
                    "algorithm.pac_anchor.protection_mode must be "
                    "route_token_cvar or route_bottleneck"
                )
            memory_class = (
                RouteBottleneckMemory
                if protection_mode == "route_bottleneck"
                else PACAnchorMemory
            )
            memory_kwargs = dict(
                seed=int(pac_anchor_cfg.get("seed", self.config.data.seed)),
                capacity=int(pac_anchor_cfg.get("capacity", 16)),
                margin_nats=float(pac_anchor_cfg.get("margin_nats", 0.02)),
                dual_init=float(pac_anchor_cfg.get("dual_init", 0.05)),
                dual_lr=float(pac_anchor_cfg.get("dual_lr", 0.02)),
                dual_max=float(pac_anchor_cfg.get("dual_max", 0.50)),
                target_violation=float(
                    pac_anchor_cfg.get("target_violation", 0.005)
                ),
                warmup_steps=int(pac_anchor_cfg.get("warmup_steps", 2)),
                max_per_scene=int(pac_anchor_cfg.get("max_per_scene", 2)),
                max_context_tokens=int(
                    pac_anchor_cfg.get("max_context_tokens", 3200)
                ),
                prefer_length_bins=tuple(
                    int(value)
                    for value in pac_anchor_cfg.get(
                        "prefer_length_bins", [0, 1, 2, 3, 4]
                    )
                ),
                min_anchor_age_steps=int(
                    pac_anchor_cfg.get("min_anchor_age_steps", 5)
                ),
                max_bin_check_gap_steps=int(
                    pac_anchor_cfg.get("max_bin_check_gap_steps", 5)
                ),
                bin_drift_ema_decay=float(
                    pac_anchor_cfg.get("bin_drift_ema_decay", 0.80)
                ),
            )
            if protection_mode == "route_bottleneck":
                memory_kwargs.update(
                    critical_chunks_per_route=int(
                        pac_anchor_cfg.get("critical_chunks_per_route", 4)
                    ),
                    sentinel_period_steps=int(
                        pac_anchor_cfg.get("sentinel_period_steps", 10)
                    ),
                    retention_cooldown_steps=int(
                        pac_anchor_cfg.get("retention_cooldown_steps", 10)
                    ),
                    retention_risk_threshold=float(
                        pac_anchor_cfg.get("retention_risk_threshold", 0.0)
                    ),
                    causal_min_sibling_votes=int(
                        pac_anchor_cfg.get("causal_min_sibling_votes", 2)
                    ),
                    online_capacity=int(
                        pac_anchor_cfg.get("online_capacity", 24)
                    ),
                )
            self.pac_anchor_memory = memory_class(**memory_kwargs)
            print(
                "[PAC Anchor] enabled: mode="
                f"{protection_mode}, capacity="
                f"{self.pac_anchor_memory.capacity}, margin="
                f"{self.pac_anchor_memory.margin_nats}, dual_init="
                f"{self.pac_anchor_memory.dual_lambda}, max_context_tokens="
                f"{self.pac_anchor_memory.max_context_tokens}, min_age="
                f"{self.pac_anchor_memory.min_anchor_age_steps}, max_bin_gap="
                f"{self.pac_anchor_memory.max_bin_check_gap_steps}, min_per_bin="
                f"{self.pac_anchor_memory.min_per_bin}"
            )

        try:
            OmegaConf.set_struct(self.config, True)
            with open_dict(self.config):
                if OmegaConf.select(self.config, "actor_rollout_ref.actor.optim"):
                    self.config.actor_rollout_ref.actor.optim.total_training_steps = total_training_steps
                if OmegaConf.select(self.config, "critic.optim"):
                    self.config.critic.optim.total_training_steps = total_training_steps
        except Exception as e:
            print(f"Warning: Could not set total_training_steps in config. Structure missing? Error: {e}")

    def _dump_generations(self, inputs, outputs, scores, reward_extra_infos_dict, dump_path):
        """Dump rollout/validation samples as JSONL."""
        os.makedirs(dump_path, exist_ok=True)
        filename = os.path.join(dump_path, f"{self.global_steps}.jsonl")

        n = len(inputs)
        base_data = {
            "input": inputs,
            "output": outputs,
            "score": scores,
            "step": [self.global_steps] * n,
        }

        for k, v in reward_extra_infos_dict.items():
            if len(v) == n:
                base_data[k] = v

        lines = []
        for i in range(n):
            entry = {k: v[i] for k, v in base_data.items()}
            lines.append(json.dumps(entry, ensure_ascii=False))

        with open(filename, "w") as f:
            f.write("\n".join(lines) + "\n")

        print(f"Dumped generations to {filename}")

    def _maybe_log_val_generations(self, inputs, outputs, scores):
        """Log a table of validation samples to the configured logger (wandb or swanlab)"""

        generations_to_log = self.config.trainer.log_val_generations

        if generations_to_log == 0:
            return

        import numpy as np

        # Create tuples of (input, output, score) and sort by input text
        samples = list(zip(inputs, outputs, scores))
        samples.sort(key=lambda x: x[0])  # Sort by input text

        # Use fixed random seed for deterministic shuffling
        rng = np.random.RandomState(42)
        rng.shuffle(samples)

        # Take first N samples after shuffling
        samples = samples[:generations_to_log]

        # Log to each configured logger
        self.validation_generations_logger.log(self.config.trainer.logger, samples, self.global_steps)

    def _validate(self):
        data_source_lst = []
        reward_extra_infos_dict: dict[str, list] = defaultdict(list)

        # Lists to collect samples for the table
        sample_inputs = []
        sample_outputs = []
        sample_scores = []

        for test_data in self.val_dataloader:
            test_batch = DataProto.from_single_dict(test_data)

            # repeat test batch
            test_batch = test_batch.repeat(
                repeat_times=self.config.actor_rollout_ref.rollout.val_kwargs.n, interleave=True
            )

            # we only do validation on rule-based rm
            if self.config.reward_model.enable and test_batch[0].non_tensor_batch["reward_model"]["style"] == "model":
                return {}

            # Store original inputs
            input_ids = test_batch.batch["input_ids"]
            # TODO: Can we keep special tokens except for padding tokens?
            input_texts = [self.tokenizer.decode(ids, skip_special_tokens=True) for ids in input_ids]
            sample_inputs.extend(input_texts)

            batch_keys_to_pop = ["input_ids", "attention_mask", "position_ids"]
            non_tensor_batch_keys_to_pop = ["raw_prompt_ids"]
            if "multi_modal_data" in test_batch.non_tensor_batch:
                non_tensor_batch_keys_to_pop.append("multi_modal_data")
            if "raw_prompt" in test_batch.non_tensor_batch:
                non_tensor_batch_keys_to_pop.append("raw_prompt")
            if "tools_kwargs" in test_batch.non_tensor_batch:
                non_tensor_batch_keys_to_pop.append("tools_kwargs")
            if "interaction_kwargs" in test_batch.non_tensor_batch:
                non_tensor_batch_keys_to_pop.append("interaction_kwargs")
            test_gen_batch = test_batch.pop(
                batch_keys=batch_keys_to_pop,
                non_tensor_batch_keys=non_tensor_batch_keys_to_pop,
            )

            if 'raw_prompt' in test_batch.non_tensor_batch.keys():
                test_gen_batch.non_tensor_batch['raw_prompt'] = test_batch.non_tensor_batch.pop('raw_prompt')

            extra_infos = test_batch.non_tensor_batch.get("extra_info", {})
            test_gen_batch.non_tensor_batch['data_source'] = test_batch.non_tensor_batch.get('data_source') 

            step_budget_list = []
            turn_budget_list = []
            gt_actions_seqs = []
            episode_ids = []
            splits = []
            full_gt_action_seqs = []

            for extra_info in extra_infos:
                assert all(k in extra_info.keys() for k in ('episode_id', 'gt_actions', 'split'))
                episode_ids.append(extra_info['episode_id'])
                splits.append(_require_vlnce_split(extra_info))
                gt_act_seq = extra_info['gt_actions']
                
                step_budget_list.append(self.config.actor_rollout_ref.rollout.agent.max_step_budget)
                turn_budget_list.append(self.config.actor_rollout_ref.rollout.agent.max_turn_budget)
                gt_actions_seqs.append([])
                full_gt_action_seqs.append(gt_act_seq)
            
            test_gen_batch.non_tensor_batch['episode_id'] = np.array(
                episode_ids, dtype=int)
            test_gen_batch.non_tensor_batch['split'] = np.array(
                splits, dtype=object)
            test_gen_batch.non_tensor_batch['history_actions'] = (
                _one_dimensional_object_array(gt_actions_seqs)
            )
            test_gen_batch.non_tensor_batch['step_budget'] = np.array(
                step_budget_list, dtype=int)
            test_gen_batch.non_tensor_batch['turn_budget'] = np.array(
                turn_budget_list, dtype=int)
            test_gen_batch.non_tensor_batch['full_gt_action_seqs'] = (
                _one_dimensional_object_array(full_gt_action_seqs)
            )
            
            if self.config.actor_rollout_ref.rollout.agent.activate_agent:
                tool_name_key = self.config.actor_rollout_ref.rollout.agent.tool_name_key
                if tool_name_key and tool_name_key in test_batch.non_tensor_batch.keys():
                    test_gen_batch.non_tensor_batch[tool_name_key] = test_batch.non_tensor_batch.pop(tool_name_key)
                
                if "origin_multi_modal_data" in test_batch.non_tensor_batch:
                    test_gen_batch.non_tensor_batch["origin_multi_modal_data"] = test_batch.non_tensor_batch.pop("origin_multi_modal_data")
                if "multi_modal_inputs" in test_batch.non_tensor_batch:
                    test_gen_batch.non_tensor_batch["multi_modal_inputs"] = test_batch.non_tensor_batch.pop("multi_modal_inputs")

            test_gen_batch.meta_info = {
                "eos_token_id": self.tokenizer.eos_token_id,
                "pad_token_id": self.tokenizer.pad_token_id,
                "recompute_log_prob": False,
                "do_sample": self.config.actor_rollout_ref.rollout.val_kwargs.do_sample,
                "validate": True,
            }
            print(f"test_gen_batch meta info: {test_gen_batch.meta_info}")

            # pad to be divisible by dp_size
            size_divisor = (
                self.actor_rollout_wg.world_size
                if not self.async_rollout_mode
                else self.config.actor_rollout_ref.rollout.agent.num_workers
            )
            test_gen_batch_padded, pad_size = pad_dataproto_to_divisor(test_gen_batch, size_divisor)
            if not self.async_rollout_mode:
                test_output_gen_batch_padded = self.actor_rollout_wg.generate_sequences(test_gen_batch_padded)
            else:
                test_output_gen_batch_padded = self.async_rollout_manager.generate_sequences(test_gen_batch_padded)

            # unpad
            test_output_gen_batch = unpad_dataproto(test_output_gen_batch_padded, pad_size=pad_size)
            print("validation generation end")

            # Store generated outputs
            output_ids = test_output_gen_batch.batch["responses"]
            output_texts = [self.tokenizer.decode(ids, skip_special_tokens=True) for ids in output_ids]
            sample_outputs.extend(output_texts)

            test_batch = test_batch.union(test_output_gen_batch)

            # evaluate using reward_function
            result = self.val_reward_fn(test_batch, return_dict=True)
            reward_tensor = result["reward_tensor"]
            scores = reward_tensor.sum(-1).cpu().tolist()
            sample_scores.extend(scores)

            reward_extra_infos_dict["reward"].extend(scores)

            # Add navigation metrics
            info_list = test_output_gen_batch.non_tensor_batch.get("info")
            success = [
                info.get("task_success", info.get("success", False))
                for info in info_list
            ]
            reward_extra_infos_dict['success'].extend(success)
            oracle_success = [
                info.get("orcale_success", info.get("oracle_success", False))
                for info in info_list
            ]
            reward_extra_infos_dict['oracle_success'].extend(oracle_success)
            distance_to_goal = [info['distance_to_goal'] for info in info_list]
            reward_extra_infos_dict['distance_to_goal'].extend(distance_to_goal)
            episode_len = [
                info.get("env_local_step", info.get("env_step", 0))
                for info in info_list
            ]
            reward_extra_infos_dict['episode_len'].extend(episode_len)
            
            print(f"len reward_extra_infos_dict['reward']: {len(reward_extra_infos_dict['reward'])}")
            if "reward_extra_info" in result:
                for key, lst in result["reward_extra_info"].items():
                    reward_extra_infos_dict[key].extend(lst)
                    print(f"len reward_extra_infos_dict['{key}']: {len(reward_extra_infos_dict[key])}")

            data_source_lst.append(test_batch.non_tensor_batch.get("data_source", ["unknown"] * reward_tensor.shape[0]))

        self._maybe_log_val_generations(inputs=sample_inputs, outputs=sample_outputs, scores=sample_scores)

        # dump generations
        val_data_dir = self.config.trainer.get("validation_data_dir", None)
        if val_data_dir:
            self._dump_generations(
                inputs=sample_inputs,
                outputs=sample_outputs,
                scores=sample_scores,
                reward_extra_infos_dict=reward_extra_infos_dict,
                dump_path=val_data_dir,
            )

        for key_info, lst in reward_extra_infos_dict.items():
            assert len(lst) == 0 or len(lst) == len(sample_scores), f"{key_info}: {len(lst)=}, {len(sample_scores)=}"

        data_sources = np.concatenate(data_source_lst, axis=0)

        metric_dict = {}
        data_src2var2metric2val = process_validation_metrics(data_sources, sample_inputs, reward_extra_infos_dict)

        success = reward_extra_infos_dict.pop("success")
        oracle_success = reward_extra_infos_dict.pop("oracle_success")
        distance_to_goal = reward_extra_infos_dict.pop("distance_to_goal")
        episode_len = reward_extra_infos_dict.pop("episode_len")
        
        metric_dict.update({
            "val/nav/sr": np.mean(success).item(),
            # "val/nav/oracle_sr": np.mean(oracle_success).item(),
            "val/nav/distance_to_goal/mean": np.mean(distance_to_goal).item(),
            "val/nav/distance_to_goal/std": np.std(distance_to_goal).item(),
            "val/nav/episode_len/mean": np.mean(episode_len).item(),
            "val/nav/episode_len/std": np.std(episode_len).item(),
            "val/nav/episode_len/min": np.min(episode_len).item(),
            "val/nav/episode_len/max": np.max(episode_len).item(),
        })
        
        for data_source, var2metric2val in data_src2var2metric2val.items():
            core_var = "acc" if "acc" in var2metric2val else "reward"
            for var_name, metric2val in var2metric2val.items():
                n_max = max([int(name.split("@")[-1].split("/")[0]) for name in metric2val.keys()])
                for metric_name, metric_val in metric2val.items():
                    if (
                        (var_name == core_var)
                        and any(metric_name.startswith(pfx) for pfx in ["mean", "maj", "best"])
                        and (f"@{n_max}" in metric_name)
                    ):
                        metric_sec = "val-core"
                    else:
                        metric_sec = "val-aux"
                    pfx = f"{metric_sec}/{data_source}/{var_name}/{metric_name}"
                    metric_dict[pfx] = metric_val         
        return metric_dict

    def init_workers(self):
        """Initialize distributed training workers using Ray backend.

        Creates:
        1. Ray resource pools from configuration
        2. Worker groups for each role (actor, critic, etc.)
        """
        self.resource_pool_manager.create_resource_pool()

        self.resource_pool_to_cls = {pool: {} for pool in self.resource_pool_manager.resource_pool_dict.values()}

        # create actor and rollout
        if self.hybrid_engine:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.ActorRollout)
            actor_rollout_cls = RayClassWithInitArgs(
                cls=self.role_worker_mapping[Role.ActorRollout],
                config=self.config.actor_rollout_ref,
                role="actor_rollout",
            )
            self.resource_pool_to_cls[resource_pool]["actor_rollout"] = actor_rollout_cls
        else:
            raise NotImplementedError

        # create critic
        if self.use_critic:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.Critic)
            critic_cls = RayClassWithInitArgs(cls=self.role_worker_mapping[Role.Critic], config=self.config.critic)
            self.resource_pool_to_cls[resource_pool]["critic"] = critic_cls

        # create reference policy if needed
        if self.use_reference_policy:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.RefPolicy)
            ref_policy_cls = RayClassWithInitArgs(
                self.role_worker_mapping[Role.RefPolicy], config=self.config.actor_rollout_ref, role="ref"
            )
            self.resource_pool_to_cls[resource_pool]["ref"] = ref_policy_cls

        # create a reward model if reward_fn is None
        if self.use_rm:
            # we create a RM here
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.RewardModel)
            rm_cls = RayClassWithInitArgs(self.role_worker_mapping[Role.RewardModel], config=self.config.reward_model)
            self.resource_pool_to_cls[resource_pool]["rm"] = rm_cls

        # initialize WorkerGroup
        # NOTE: if you want to use a different resource pool for each role, which can support different parallel size,
        # you should not use `create_colocated_worker_cls`.
        # Instead, directly pass different resource pool to different worker groups.
        # See https://github.com/volcengine/verl/blob/master/examples/ray/tutorial.ipynb for more information.
        all_wg = {}
        wg_kwargs = {}  # Setting up kwargs for RayWorkerGroup
        if OmegaConf.select(self.config.trainer, "ray_wait_register_center_timeout") is not None:
            wg_kwargs["ray_wait_register_center_timeout"] = self.config.trainer.ray_wait_register_center_timeout
        if OmegaConf.select(self.config.trainer, "profile_steps") is not None:
            wg_kwargs["profile_steps"] = OmegaConf.select(self.config.trainer, "profile_steps")
            assert OmegaConf.select(self.config.trainer, "worker_nsight_options") is not None, (
                "worker_nsight_options must be set when profile_steps is set"
            )
            wg_kwargs["worker_nsight_options"] = OmegaConf.to_container(
                OmegaConf.select(self.config.trainer, "worker_nsight_options")
            )

        for resource_pool, class_dict in self.resource_pool_to_cls.items():
            worker_dict_cls = create_colocated_worker_cls(class_dict=class_dict)
            wg_dict = self.ray_worker_group_cls(
                resource_pool=resource_pool,
                ray_cls_with_init=worker_dict_cls,
                device_name=self.device_name,
                **wg_kwargs,
            )
            spawn_wg = wg_dict.spawn(prefix_set=class_dict.keys())
            all_wg.update(spawn_wg)

        if self.use_critic:
            self.critic_wg = all_wg["critic"]
            self.critic_wg.init_model()

        if self.use_reference_policy and not self.ref_in_actor:
            self.ref_policy_wg = all_wg["ref"]
            self.ref_policy_wg.init_model()

        if self.use_rm:
            self.rm_wg = all_wg["rm"]
            self.rm_wg.init_model()

        # we should create rollout at the end so that vllm can have a better estimation of kv cache memory
        self.actor_rollout_wg = all_wg["actor_rollout"]
        self.actor_rollout_wg.init_model()

        # create async rollout manager and request scheduler
        self.async_rollout_mode = False
        if self.config.actor_rollout_ref.rollout.mode == "async":
            from verl.experimental.agent_loop import AgentLoopManager

            self.async_rollout_mode = True
            self.async_rollout_manager = AgentLoopManager(
                config=self.config,
                worker_group=self.actor_rollout_wg,
            )

    def _save_checkpoint(self, real_dataloader_state_dict=None):
        if self.config.get('sapo', {}).get('critic_probe_only', False):
            print('Frozen critic diagnostic: features saved per batch; no policy checkpoint.')
            return
        from verl.utils.fs import local_mkdir_safe

        # path: given_path + `/global_step_{global_steps}` + `/actor`
        local_global_step_folder = os.path.join(
            self.config.trainer.default_local_dir, f"global_step_{self.global_steps}"
        )

        print(f"local_global_step_folder: {local_global_step_folder}")
        actor_local_path = os.path.join(local_global_step_folder, "actor")

        actor_remote_path = (
            None
            if self.config.trainer.default_hdfs_dir is None
            else os.path.join(self.config.trainer.default_hdfs_dir, f"global_step_{self.global_steps}", "actor")
        )

        remove_previous_ckpt_in_save = self.config.trainer.get("remove_previous_ckpt_in_save", False)
        if remove_previous_ckpt_in_save:
            print(
                "Warning: remove_previous_ckpt_in_save is deprecated,"
                + " set max_actor_ckpt_to_keep=1 and max_critic_ckpt_to_keep=1 instead"
            )
        max_actor_ckpt_to_keep = (
            self.config.trainer.get("max_actor_ckpt_to_keep", None) if not remove_previous_ckpt_in_save else 1
        )
        max_critic_ckpt_to_keep = (
            self.config.trainer.get("max_critic_ckpt_to_keep", None) if not remove_previous_ckpt_in_save else 1
        )

        self.actor_rollout_wg.save_checkpoint(
            actor_local_path, actor_remote_path, self.global_steps, max_ckpt_to_keep=max_actor_ckpt_to_keep
        )

        # FSDP's in-memory retention list is reset when a run resumes. Enforce
        # retention from the filesystem as well so interrupted/resumed runs do
        # not accumulate every historical actor checkpoint.
        if isinstance(max_actor_ckpt_to_keep, int) and max_actor_ckpt_to_keep > 0:
            saved_actor_dirs = []
            checkpoint_root = self.config.trainer.default_local_dir
            if os.path.isdir(checkpoint_root):
                for name in os.listdir(checkpoint_root):
                    if not name.startswith("global_step_"):
                        continue
                    try:
                        step = int(name.removeprefix("global_step_"))
                    except ValueError:
                        continue
                    actor_dir = os.path.join(checkpoint_root, name, "actor")
                    if os.path.isdir(actor_dir):
                        saved_actor_dirs.append((step, actor_dir))
            saved_actor_dirs.sort()
            for _, old_actor_dir in saved_actor_dirs[:-max_actor_ckpt_to_keep]:
                print(f"Removing expired actor checkpoint: {old_actor_dir}")
                shutil.rmtree(old_actor_dir)

        if self.use_critic:
            critic_local_path = os.path.join(local_global_step_folder, "critic")
            critic_remote_path = (
                None
                if self.config.trainer.default_hdfs_dir is None
                else os.path.join(self.config.trainer.default_hdfs_dir, f"global_step_{self.global_steps}", "critic")
            )
            self.critic_wg.save_checkpoint(
                critic_local_path, critic_remote_path, self.global_steps, max_ckpt_to_keep=max_critic_ckpt_to_keep
            )

        # save dataloader
        local_mkdir_safe(local_global_step_folder)
        dataloader_local_path = os.path.join(local_global_step_folder, "data.pt")
        if real_dataloader_state_dict is not None:
            dataloader_state_dict = real_dataloader_state_dict
        else:
            dataloader_state_dict = self.train_dataloader.state_dict()
        torch.save(dataloader_state_dict, dataloader_local_path)
        if self.config.algorithm.adv_estimator == AdvantageEstimator.SAPO:
            sapo_state = {'global_step': self.global_steps,
                          'sapo': OmegaConf.to_container(self.config.sapo, resolve=True),
                          'ra_sapo': OmegaConf.to_container(self.config.ra_sapo, resolve=True),
                          'interactions': getattr(self, 'sapo_interactions', {}),
                          'critic_readiness': getattr(self, 'sapo_critic_readiness', None)}
            with open(os.path.join(local_global_step_folder, 'sapo_state.json'), 'w') as handle:
                json.dump(sapo_state, handle, indent=2)

        if self.length_frontier_controller is not None:
            frontier_path = os.path.join(
                local_global_step_folder, "length_frontier.pt"
            )
            temporary_frontier_path = f"{frontier_path}.tmp"
            torch.save(
                self.length_frontier_controller.state_dict(),
                temporary_frontier_path,
            )
            with open(temporary_frontier_path, "rb") as handle:
                os.fsync(handle.fileno())
            os.replace(temporary_frontier_path, frontier_path)

        if self.residual_credit_enabled:
            credit_path = os.path.join(local_global_step_folder, "residual_credit_stats.pt")
            torch.save(make_credit_checkpoint(
                OmegaConf.to_container(self.config.algorithm.residual_credit, resolve=True),
                int(self.global_steps), self.residual_credit_history), credit_path + ".tmp")
            with open(credit_path + ".tmp", "rb") as handle:
                os.fsync(handle.fileno())
            os.replace(credit_path + ".tmp", credit_path)

        if self.risk_set_flow_controller is not None:
            flow_path = os.path.join(
                local_global_step_folder, "risk_set_flow.pt"
            )
            temporary_flow_path = f"{flow_path}.tmp"
            torch.save(
                self.risk_set_flow_controller.state_dict(),
                temporary_flow_path,
            )
            with open(temporary_flow_path, "rb") as handle:
                os.fsync(handle.fileno())
            os.replace(temporary_flow_path, flow_path)

        if self.pac_anchor_memory is not None:
            pac_anchor_path = os.path.join(
                local_global_step_folder, "pac_anchor.pt"
            )
            temporary_pac_anchor_path = f"{pac_anchor_path}.tmp"
            torch.save(
                self.pac_anchor_memory.state_dict(),
                temporary_pac_anchor_path,
            )
            with open(temporary_pac_anchor_path, "rb") as handle:
                os.fsync(handle.fileno())
            os.replace(temporary_pac_anchor_path, pac_anchor_path)

        if self.causal_ract_reward_scale is not None:
            ract_state_path = os.path.join(
                local_global_step_folder, "causal_ract.pt"
            )
            temporary_ract_state_path = f"{ract_state_path}.tmp"
            torch.save(
                self.causal_ract_reward_scale.state_dict(),
                temporary_ract_state_path,
            )
            with open(temporary_ract_state_path, "rb") as handle:
                os.fsync(handle.fileno())
            os.replace(temporary_ract_state_path, ract_state_path)

        # A long-lived learner must snapshot replay maturation state at every
        # selected checkpoint. Staged runs used to do this only after the
        # learner exited, which makes intermediate checkpoints incomplete.
        method_state_source = os.environ.get("ACTIVEVLN_METHOD_STATE_DIR", "")
        if method_state_source:
            method_state_target = os.path.join(local_global_step_folder, "method_state")
            os.makedirs(method_state_target, exist_ok=True)
            method_state_names = ["amr_rank0.pt", "amr_rank1.pt"]
            if os.environ.get("ACTIVEVLN_COMPLETION_METHOD_STATE_ENABLED", "0") == "1":
                method_state_names += [
                    "completion_amr_rank0.pt",
                    "completion_amr_rank1.pt",
                ]
            for name in method_state_names:
                source = os.path.join(method_state_source, name)
                state = torch.load(source, map_location="cpu", weights_only=False)
                if int(state.get("persisted_optimizer_step", -1)) != int(self.global_steps):
                    raise RuntimeError(
                        f"method state/checkpoint step mismatch for {name}: "
                        f"{state.get('persisted_optimizer_step')} != {self.global_steps}"
                    )
                target = os.path.join(method_state_target, name)
                temporary = f"{target}.tmp"
                shutil.copy2(source, temporary)
                os.replace(temporary, target)

        # latest checkpointed iteration tracker (for atomic usage)
        local_latest_checkpointed_iteration = os.path.join(
            self.config.trainer.default_local_dir, "latest_checkpointed_iteration.txt"
        )
        with open(local_latest_checkpointed_iteration, "w") as f:
            f.write(str(self.global_steps))

        if self.config.trainer.get("save_best_only", False):
            checkpoint_root = self.config.trainer.default_local_dir
            current_name = f"global_step_{self.global_steps}"
            for name in sorted(os.listdir(checkpoint_root)):
                if not name.startswith("global_step_") or name == current_name:
                    continue
                old_checkpoint_dir = os.path.join(checkpoint_root, name)
                if os.path.isdir(old_checkpoint_dir):
                    print(
                        "Removing previous non-best checkpoint to enforce "
                        f"best-only retention: {old_checkpoint_dir}"
                    )
                    shutil.rmtree(old_checkpoint_dir)

    def _best_checkpoint_state_path(self):
        return os.path.join(
            self.config.trainer.default_local_dir,
            "best_checkpoint.json",
        )

    def _load_best_checkpoint_state(self):
        state_path = self._best_checkpoint_state_path()
        if not os.path.isfile(state_path):
            return None
        with open(state_path) as f:
            state = json.load(f)
        if (
            self.config.trainer.get("save_best_only", False)
            and self.global_steps
            and int(state.get("step", -1)) != int(self.global_steps)
        ):
            print(
                "Best-checkpoint metadata does not match the loaded checkpoint "
                f"step ({state.get('step')} != {self.global_steps}); resetting "
                "the comparison state so the next validation can repair it."
            )
            return None
        print(f"Loaded best-checkpoint state: {state}")
        return state

    def _record_best_checkpoint_state(self, state):
        checkpoint_root = self.config.trainer.default_local_dir
        os.makedirs(checkpoint_root, exist_ok=True)
        state_path = self._best_checkpoint_state_path()
        temporary_path = f"{state_path}.tmp"
        with open(temporary_path, "w") as f:
            json.dump(state, f, indent=2, sort_keys=True)
            f.write("\n")
        os.replace(temporary_path, state_path)
        self.best_checkpoint_state = state
        print(f"Recorded best checkpoint: {state}")

    def _load_checkpoint(self):
        if self.config.trainer.resume_mode == "disable":
            return 0

        # load from hdfs
        if self.config.trainer.default_hdfs_dir is not None:
            raise NotImplementedError("load from hdfs is not implemented yet")
        else:
            checkpoint_folder = self.config.trainer.default_local_dir  # TODO: check path
            if not os.path.isabs(checkpoint_folder):
                working_dir = os.getcwd()
                checkpoint_folder = os.path.join(working_dir, checkpoint_folder)
            global_step_folder = find_latest_ckpt_path(checkpoint_folder)  # None if no latest

        # find global_step_folder
        if self.config.trainer.resume_mode == "auto":
            if global_step_folder is None:
                print("Training from scratch")
                return 0
        else:
            if self.config.trainer.resume_mode == "resume_path":
                assert isinstance(self.config.trainer.resume_from_path, str), "resume ckpt must be str type"
                assert "global_step_" in self.config.trainer.resume_from_path, (
                    "resume ckpt must specify the global_steps"
                )
                global_step_folder = self.config.trainer.resume_from_path
                if not os.path.isabs(global_step_folder):
                    working_dir = os.getcwd()
                    global_step_folder = os.path.join(working_dir, global_step_folder)
        print(f"Load from checkpoint folder: {global_step_folder}")
        # set global step
        self.global_steps = int(global_step_folder.split("global_step_")[-1])

        print(f"Setting global step to {self.global_steps}")
        print(f"Resuming from {global_step_folder}")

        if self.config.algorithm.adv_estimator == AdvantageEstimator.SAPO:
            with open(os.path.join(global_step_folder, 'sapo_state.json')) as handle:
                sapo_state = json.load(handle)
            for key in ('sapo', 'ra_sapo'):
                if sapo_state[key] != OmegaConf.to_container(self.config[key], resolve=True):
                    raise ValueError(f'SAPO resume configuration changed: {key}')
            if sapo_state['global_step'] != self.global_steps:
                raise ValueError('SAPO checkpoint step mismatch')
            self.sapo_interactions = sapo_state['interactions']
            self.sapo_critic_readiness = sapo_state.get('critic_readiness')

        if self.residual_credit_enabled:
            credit_path = os.path.join(global_step_folder, "residual_credit_stats.pt")
            credit_state = torch.load(credit_path, map_location="cpu", weights_only=False)
            expected_credit_config = OmegaConf.to_container(self.config.algorithm.residual_credit, resolve=True)
            restore_credit_checkpoint(credit_state, expected_credit_config, self.global_steps,
                                      self.residual_credit_history)
            credit_resume_kind = "history-cap" if self.residual_credit_history is not None else "stateless"
            print(f"[Residual Credit] validated {credit_resume_kind} resume at step {self.global_steps}")

        actor_path = os.path.join(global_step_folder, "actor")
        critic_path = os.path.join(global_step_folder, "critic")
        # load actor
        self.actor_rollout_wg.load_checkpoint(
            actor_path, del_local_after_load=self.config.trainer.del_local_ckpt_after_load
        )
        # load critic
        if self.use_critic:
            self.critic_wg.load_checkpoint(
                critic_path, del_local_after_load=self.config.trainer.del_local_ckpt_after_load
            )

        # load dataloader,
        # TODO: from remote not implemented yet
        dataloader_local_path = os.path.join(global_step_folder, "data.pt")
        if os.path.exists(dataloader_local_path):
            dataloader_state_dict = torch.load(dataloader_local_path, weights_only=False)
            self.train_dataloader.load_state_dict(dataloader_state_dict)
        else:
            print(f"Warning: No dataloader state found at {dataloader_local_path}, will start from scratch")
        if self.length_frontier_controller is not None:
            frontier_path = os.path.join(
                global_step_folder, "length_frontier.pt"
            )
            if not os.path.isfile(frontier_path):
                raise RuntimeError(
                    "length-frontier resume checkpoint lacks algorithm state: "
                    f"{frontier_path}"
                )
            self.length_frontier_controller.load_state_dict(
                torch.load(frontier_path, weights_only=False)
            )
            print(
                "[Length Frontier] restored algorithm state from "
                f"{frontier_path}"
            )
        if self.risk_set_flow_controller is not None:
            flow_path = os.path.join(
                global_step_folder, "risk_set_flow.pt"
            )
            if os.path.isfile(flow_path):
                self.risk_set_flow_controller.load_state_dict(
                    torch.load(flow_path, weights_only=False)
                )
                print(
                    "[Risk-set Flow] restored algorithm state from "
                    f"{flow_path}"
                )
            elif not bool(
                self.config.algorithm.get("risk_set_flow", {}).get(
                    "allow_bootstrap_on_missing_state", False
                )
            ):
                raise RuntimeError(
                    "risk-set-flow resume checkpoint lacks algorithm state: "
                    f"{flow_path}"
                )
            else:
                print(
                    "[Risk-set Flow] bootstrapping the first V16 fork from "
                    f"a pre-V16 checkpoint: {global_step_folder}"
                )
        if self.pac_anchor_memory is not None:
            pac_anchor_path = os.path.join(
                global_step_folder, "pac_anchor.pt"
            )
            if not os.path.isfile(pac_anchor_path):
                raise RuntimeError(
                    "PAC resume checkpoint lacks anchor memory: "
                    f"{pac_anchor_path}"
                )
            self.pac_anchor_memory.load_state_dict(
                torch.load(pac_anchor_path, weights_only=False)
            )
            print(
                "[PAC Anchor] restored algorithm state from "
                f"{pac_anchor_path}"
            )
        if self.causal_ract_reward_scale is not None:
            ract_state_path = os.path.join(
                global_step_folder, "causal_ract.pt"
            )
            if os.path.isfile(ract_state_path):
                self.causal_ract_reward_scale.load_state_dict(
                    torch.load(ract_state_path, weights_only=False)
                )
                print(
                    "[Causal-RACT] restored frozen reward-scale state from "
                    f"{ract_state_path}"
                )
            elif not bool(
                self.config.algorithm.get("causal_ract", {}).get(
                    "allow_bootstrap_on_missing_state", False
                )
            ):
                raise RuntimeError(
                    "Causal-RACT resume checkpoint lacks algorithm state: "
                    f"{ract_state_path}. Set allow_bootstrap_on_missing_state "
                    "only for the first fork from a non-RACT checkpoint."
                )
            else:
                print(
                    "[Causal-RACT] bootstrapping reward scale for first fork "
                    f"from non-RACT checkpoint {global_step_folder}"
                )

    def _balance_batch(self, batch: DataProto, metrics, logging_prefix="global_seqlen"):
        """Reorder the data on single controller such that each dp rank gets similar total tokens"""
        attention_mask = batch.batch["attention_mask"]
        batch_size = attention_mask.shape[0]
        global_seqlen_lst = batch.batch["attention_mask"].view(batch_size, -1).sum(-1).tolist()  # (train_batch_size,)
        world_size = self.actor_rollout_wg.world_size
        global_partition_lst = get_seqlen_balanced_partitions(
            global_seqlen_lst, k_partitions=world_size, equal_size=True
        )
        # reorder based on index. The data will be automatically equally partitioned by dispatch function
        global_idx = torch.tensor([j for partition in global_partition_lst for j in partition])
        batch.reorder(global_idx)
        global_balance_stats = log_seqlen_unbalance(
            seqlen_list=global_seqlen_lst, partitions=global_partition_lst, prefix=logging_prefix
        )
        metrics.update(global_balance_stats)

    def fit(self):
        """
        The training loop of PPO.
        The driver process only need to call the compute functions of the worker group through RPC
        to construct the PPO dataflow.
        The light-weight advantage computation is done on the driver process.
        """
        from omegaconf import OmegaConf

        from verl.utils.tracking import Tracking

        logger = Tracking(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
            default_backend=self.config.trainer.logger,
            trainer_config=self.config,
            config=OmegaConf.to_container(self.config, resolve=True),
        )

        self.global_steps = 0

        # load checkpoint before doing anything
        self._load_checkpoint()
        self.best_checkpoint_state = self._load_best_checkpoint_state()
        run_until_step = int(
            self.config.trainer.get(
                "run_until_step", self.total_training_steps
            )
        )
        if not 0 < run_until_step <= self.total_training_steps:
            raise ValueError(
                "trainer.run_until_step must be in "
                f"[1, {self.total_training_steps}], got {run_until_step}"
            )
        if self.global_steps >= self.total_training_steps:
            print(
                "Checkpoint already reached the requested training steps: "
                f"{self.global_steps}/{self.total_training_steps}"
            )
            return
        if self.global_steps >= run_until_step:
            print(
                "Checkpoint already reached this staged run boundary: "
                f"{self.global_steps}/{run_until_step} "
                f"(full schedule={self.total_training_steps})"
            )
            return

        # Calibrate the first frozen sentinel against the exact resumed
        # policy before any continuation update.  Without this pre-queue the
        # first retention rollout would occur at step+2 and its "baseline"
        # would already include one potentially forgetting optimizer step.
        if (
            isinstance(self.pac_anchor_memory, RouteBottleneckMemory)
            and self.length_frontier_controller is not None
            and self.length_frontier_controller.pending_retention_request
            is None
        ):
            bootstrap_retention = self.pac_anchor_memory.next_retention_request(
                step=self.global_steps
            )
            if bootstrap_retention is not None:
                self.length_frontier_controller.set_retention_request(
                    bootstrap_retention
                )
                print(
                    "[Route Bottleneck] pre-update sentinel queued="
                    + json.dumps(bootstrap_retention, sort_keys=True)
                )

        # perform validation before training
        # currently, we only support validation using the reward_function.
        if self.val_reward_fn is not None and self.config.trainer.get("val_before_train", True):
            val_metrics = self._validate()
            assert val_metrics, f"{val_metrics=}"
            pprint(f"Initial validation metrics: {val_metrics}")
            logger.log(data=val_metrics, step=self.global_steps)
            if self.config.trainer.get("val_only", False):
                return

        # add tqdm
        progress_bar = tqdm(total=self.total_training_steps, initial=self.global_steps, desc="Training Progress")

        # we start from step 1
        self.global_steps += 1
        last_val_metrics = None
        
        env_client = BatchEnvClient(
            base_url=self.config.actor_rollout_ref.rollout.agent.base_url,
            timeout=self.config.actor_rollout_ref.rollout.agent.timeout
        )

        self.max_steps_duration = 0
        
        for epoch in range(self.config.trainer.total_epochs):
            iter_dataloader = iter(self.train_dataloader)
            
            try:
                batch_dict = next(iter_dataloader)
            except StopIteration:
                batch_dict = None
                
            real_dataloader_state_dict = self.train_dataloader.state_dict()

            
            while batch_dict is not None:
                try:
                    next_batch_dict = next(iter_dataloader)
                except StopIteration:
                    next_batch_dict = None
                    
                do_profile = (
                    self.global_steps in self.config.trainer.profile_steps
                    if self.config.trainer.profile_steps is not None
                    else False
                )
                if do_profile:
                    self.actor_rollout_wg.start_profile()
                    if self.use_reference_policy:
                        self.ref_policy_wg.start_profile()
                    if self.use_critic:
                        self.critic_wg.start_profile()
                    if self.use_rm:
                        self.rm_wg.start_profile()

                metrics = {}
                timing_raw = {}
                if self.length_frontier_controller is not None:
                    frontier_indices, frontier_sample = (
                        self.length_frontier_controller.sample_batch(
                            step=self.global_steps
                        )
                    )
                    batch_dict = self._train_collate_fn(
                        [
                            self.train_dataset[index]
                            for index in frontier_indices
                        ]
                    )
                    self.length_frontier_controller.annotate_extra_infos(
                        batch_dict["extra_info"]
                    )
                    print(
                        "[Length Frontier] sample="
                        + json.dumps(frontier_sample, sort_keys=True)
                    )
                batch: DataProto = DataProto.from_single_dict(batch_dict)

                # pop those keys for generation
                batch_keys_to_pop = ["input_ids", "attention_mask", "position_ids"]
                non_tensor_batch_keys_to_pop = ["raw_prompt_ids"]
                if "multi_modal_data" in batch.non_tensor_batch:
                    non_tensor_batch_keys_to_pop.append("multi_modal_data")
                if "raw_prompt" in batch.non_tensor_batch:
                    non_tensor_batch_keys_to_pop.append("raw_prompt")
                if "tools_kwargs" in batch.non_tensor_batch:
                    non_tensor_batch_keys_to_pop.append("tools_kwargs")
                if "interaction_kwargs" in batch.non_tensor_batch:
                    non_tensor_batch_keys_to_pop.append("interaction_kwargs")
                gen_batch = batch.pop(
                    batch_keys=batch_keys_to_pop,
                    non_tensor_batch_keys=non_tensor_batch_keys_to_pop,
                )

                if 'raw_prompt' in batch.non_tensor_batch.keys():
                    gen_batch.non_tensor_batch['raw_prompt'] = batch.non_tensor_batch.pop('raw_prompt')

                extra_infos = batch.non_tensor_batch.get("extra_info", {})
                gen_batch.non_tensor_batch['data_source'] = batch.non_tensor_batch.get('data_source') 
                
                step_budget_list = []
                turn_budget_list = []
                gt_actions_seqs = []
                history_action_groups_list = []
                history_responses_list = []
                expected_replay_trace_list = []
                rbs_state_type_list = []
                episode_ids = []
                splits = []
                raw_gt_length_list = []
                length_bin_list = []
                scene_id_list = []
                frontier_role_list = []
                full_gt_action_seqs = []
                rbs_cfg = self.config.actor_rollout_ref.rollout.agent.get(
                    "rbs", {}
                )
                rbs_pair_enabled = bool(rbs_cfg.get("enable", False))
                online_rbs_cfg = rbs_cfg.get("online", {})
                counterfactual_rbs_enabled = bool(
                    rbs_pair_enabled
                    and online_rbs_cfg.get("enable", False)
                    and online_rbs_cfg.get("counterfactual", {}).get(
                        "enable", False
                    )
                )
                
                for extra_info in extra_infos:
                    assert all(k in extra_info.keys() for k in ('episode_id', 'gt_actions', 'split'))
                    episode_ids.append(extra_info['episode_id'])
                    splits.append(_require_vlnce_split(extra_info))
                    raw_gt_length_list.append(
                        int(extra_info.get("raw_gt_length", -1))
                    )
                    length_bin_list.append(
                        int(extra_info.get("length_bin", -1))
                    )
                    scene_id_list.append(
                        str(extra_info.get("scene_id", ""))
                    )
                    frontier_role_list.append(
                        str(extra_info.get("frontier_role", "uniform"))
                    )
                    gt_act_seq = [str(action) for action in extra_info['gt_actions']]
                    
                    num_actions = len(gt_act_seq)

                    if rbs_pair_enabled and not counterfactual_rbs_enabled:
                        state_type = str(
                            extra_info.get("rbs_state_type", "normal")
                        ).lower()
                        if state_type not in {"normal", "recoverable_best"}:
                            raise ValueError(
                                f"unknown rbs_state_type={state_type!r}"
                            )
                        step_budget = int(rbs_cfg.get("fixed_step_budget", 60))
                        turn_budget = int(rbs_cfg.get("fixed_turn_budget", 20))
                        if not 0 < step_budget <= int(
                            self.config.actor_rollout_ref.rollout.agent.max_step_budget
                        ):
                            raise ValueError(
                                "rbs.fixed_step_budget must be in "
                                "[1, agent.max_step_budget]"
                            )
                        if not 0 < turn_budget <= int(
                            self.config.actor_rollout_ref.rollout.agent.max_turn_budget
                        ):
                            raise ValueError(
                                "rbs.fixed_turn_budget must be in "
                                "[1, agent.max_turn_budget]"
                            )

                        if state_type == "recoverable_best":
                            history_actions = [
                                str(action)
                                for action in extra_info.get(
                                    "rbs_history_actions", []
                                )
                            ]
                            history_action_groups = json.loads(
                                str(
                                    extra_info.get(
                                        "rbs_history_action_groups_json", "[]"
                                    )
                                )
                            )
                            history_responses = [
                                str(response)
                                for response in extra_info.get(
                                    "rbs_history_responses", []
                                )
                            ]
                            expected_replay_trace = json.loads(
                                str(
                                    extra_info.get(
                                        "rbs_expected_replay_trace_json", "[]"
                                    )
                                )
                            )
                            if not history_actions:
                                raise ValueError(
                                    "recoverable_best rows require a non-empty "
                                    "policy history"
                                )
                            if any(
                                str(action).strip().lower() == "stop"
                                for action in history_actions
                            ):
                                raise ValueError(
                                    "RBS replay prefixes must not contain stop"
                                )
                            resolved_groups, resolved_responses = resolve_replay_turns(
                                history_actions=history_actions,
                                history_action_groups=history_action_groups,
                                history_responses=history_responses,
                                max_actions_per_step=self.config.actor_rollout_ref.rollout.agent.max_actions_per_step,
                                action_sep=self.config.actor_rollout_ref.rollout.agent.action_sep,
                            )
                            if len(expected_replay_trace) != len(resolved_groups) + 1:
                                raise ValueError(
                                    "RBS expected replay trace must contain the initial "
                                    "state and one state per policy turn"
                                )
                            history_action_groups = resolved_groups
                            history_responses = resolved_responses
                        else:
                            history_actions = []
                            history_action_groups = []
                            history_responses = []
                            expected_replay_trace = []

                        gt_actions_seqs.append(history_actions)
                        history_action_groups_list.append(history_action_groups)
                        history_responses_list.append(history_responses)
                        expected_replay_trace_list.append(expected_replay_trace)
                        rbs_state_type_list.append(state_type)
                        step_budget_list.append(step_budget)
                        turn_budget_list.append(turn_budget)
                        full_gt_action_seqs.append(gt_act_seq)
                        print(
                            f"step {self.global_steps}/{self.total_training_steps}, "
                            f"rbs_state_type={state_type}, "
                            f"history_actions={len(history_actions)}, "
                            f"step_budget={step_budget}, turn_budget={turn_budget}"
                        )
                        continue
                    
                    def log_schedule(step, total_steps, alpha = 1.0):
                        step = max(step, 1)
                        assert total_steps >= step
                        numerator = math.log(step)
                        denominator = math.log(total_steps + 1)
                        return (numerator / denominator) ** alpha
                    
                    def compute_episode_step_drop_and_limit(
                        n_actions, 
                        step, 
                        total_steps, 
                        tol=2.0, 
                        alpha=1.0, 
                        n_min=3, 
                        n_max=200, 
                        prob_from_scrath=0.0,
                        warmup_ratio=1.0,
                        random_drop=False,
                    ):
                        assert n_min < n_max
                        warmup_steps = int(total_steps * warmup_ratio)
                        if step > warmup_steps or random.random() < prob_from_scrath:
                            n_drop = n_actions
                            n_limit = int(min(n_drop * tol, n_max))
                            print(f"[DEBUG] prob_from_scrath={prob_from_scrath}, n_drop={n_drop}, n_limit={n_limit}")
                        else:
                            if random_drop:
                                # Randomly drop actions
                                ratio = random.random()
                            else:
                                # warmup strategy
                                ratio = log_schedule(step, warmup_steps, alpha)
                                
                            n_min = min(n_min, n_actions)
                            n_drop = int(n_min + (n_actions - n_min) * ratio)
                            n_limit = int(min(n_drop * tol, n_max))
                        return n_drop, n_limit
                                        
                    num_dropped_actions, step_budget = compute_episode_step_drop_and_limit(
                        num_actions, 
                        self.global_steps, 
                        self.total_training_steps, 
                        tol=self.config.actor_rollout_ref.rollout.agent.gen_length_tolerance, 
                        alpha=self.config.actor_rollout_ref.rollout.agent.smooth_alpha, 
                        n_min=self.config.actor_rollout_ref.rollout.agent.min_gen_actions, 
                        n_max=self.config.actor_rollout_ref.rollout.agent.max_step_budget,
                        prob_from_scrath=self.config.actor_rollout_ref.rollout.agent.prob_from_scrath,
                        warmup_ratio=self.config.actor_rollout_ref.rollout.agent.warmup_ratio,
                        random_drop=self.config.actor_rollout_ref.rollout.agent.random_drop,
                    )
                    
                    step_budget_list.append(step_budget)
                    num_gt_actions = num_actions - num_dropped_actions
                    assert num_gt_actions >= 0 and num_gt_actions < num_actions
                    assert num_gt_actions + num_dropped_actions == num_actions

                    gt_actions_seqs.append(gt_act_seq[:num_gt_actions])
                    history_action_groups_list.append([])
                    history_responses_list.append([])
                    expected_replay_trace_list.append([])
                    rbs_state_type_list.append("normal")
                    full_gt_action_seqs.append(gt_act_seq)
                    turn_budget = self.config.actor_rollout_ref.rollout.agent.max_turn_budget - math.ceil(len(gt_act_seq[:num_gt_actions]) / self.config.actor_rollout_ref.rollout.agent.max_actions_per_step)
                    assert turn_budget > 0
                    turn_budget_list.append(turn_budget) 
                    print(f"step {self.global_steps}/{self.total_training_steps}, {num_actions=}, {num_gt_actions=}, {num_dropped_actions=}, {step_budget=}, {turn_budget=}")

                gen_batch.non_tensor_batch['episode_id'] = np.array(
                    episode_ids, dtype=int)
                gen_batch.non_tensor_batch['split'] = np.array(
                    splits, dtype=object)
                gen_batch.non_tensor_batch['raw_gt_length'] = np.array(
                    raw_gt_length_list, dtype=int)
                gen_batch.non_tensor_batch['length_bin'] = np.array(
                    length_bin_list, dtype=int)
                gen_batch.non_tensor_batch['scene_id'] = np.array(
                    scene_id_list, dtype=object)
                gen_batch.non_tensor_batch['frontier_role'] = np.array(
                    frontier_role_list, dtype=object)
                gen_batch.non_tensor_batch['history_actions'] = (
                    _one_dimensional_object_array(gt_actions_seqs)
                )
                gen_batch.non_tensor_batch['history_action_groups'] = (
                    _one_dimensional_object_array(history_action_groups_list)
                )
                gen_batch.non_tensor_batch['history_responses'] = (
                    _one_dimensional_object_array(history_responses_list)
                )
                gen_batch.non_tensor_batch['expected_replay_trace'] = (
                    _one_dimensional_object_array(expected_replay_trace_list)
                )
                gen_batch.non_tensor_batch['rbs_state_type'] = np.array(
                    rbs_state_type_list, dtype=object)
                gen_batch.non_tensor_batch['step_budget'] = np.array(
                    step_budget_list, dtype=int)
                gen_batch.non_tensor_batch['turn_budget'] = np.array(
                    turn_budget_list, dtype=int)
                gen_batch.non_tensor_batch['full_gt_action_seqs'] = (
                    _one_dimensional_object_array(full_gt_action_seqs)
                )
                # Propagate the optimizer step into the rollout worker so an
                # online RBS candidate records the step where it was mined.
                gen_batch.meta_info["global_step"] = int(self.global_steps)

                if self.config.actor_rollout_ref.rollout.agent.activate_agent:
                    tool_name_key = self.config.actor_rollout_ref.rollout.agent.tool_name_key
                    if tool_name_key and tool_name_key in batch.non_tensor_batch.keys():
                        gen_batch.non_tensor_batch[tool_name_key] = batch.non_tensor_batch.pop(tool_name_key)

                    if "origin_multi_modal_data" in batch.non_tensor_batch:
                        gen_batch.non_tensor_batch["origin_multi_modal_data"] = batch.non_tensor_batch.pop("origin_multi_modal_data")
                    if "multi_modal_inputs" in batch.non_tensor_batch:
                        gen_batch.non_tensor_batch["multi_modal_inputs"] = batch.non_tensor_batch.pop("multi_modal_inputs")

                is_last_step = self.global_steps >= self.total_training_steps
                is_stage_last_step = self.global_steps >= run_until_step
                should_exit_after_step = is_last_step or is_stage_last_step

                with marked_timer("step", timing_raw):
                    # generate a batch
                    with marked_timer("gen", timing_raw, color="red"):
                        if not self.async_rollout_mode:
                            gen_batch_output = self.actor_rollout_wg.generate_sequences(gen_batch)
                        else:
                            gen_batch_output = self.async_rollout_manager.generate_sequences(gen_batch)
                        timing_raw.update(gen_batch_output.meta_info["timing"])
                        gen_batch_output.meta_info.pop("timing", None)
                        if self.length_frontier_controller is not None:
                            rollout_infos = gen_batch_output.non_tensor_batch.get(
                                "info"
                            )
                            if rollout_infos is None:
                                raise RuntimeError(
                                    "length frontier requires rollout info metadata"
                                )
                            rollout_n = int(
                                self.config.actor_rollout_ref.rollout.n
                            )
                            if len(rollout_infos) != (
                                self.config.data.train_batch_size * rollout_n
                            ):
                                raise RuntimeError(
                                    "unexpected rollout info size for length "
                                    f"frontier: {len(rollout_infos)}"
                                )

                    if self.config.algorithm.adv_estimator == AdvantageEstimator.REMAX:
                        with marked_timer("gen_max", timing_raw, color="purple"):
                            gen_baseline_batch = deepcopy(gen_batch)
                            gen_baseline_batch.meta_info["do_sample"] = False
                            gen_baseline_output = self.actor_rollout_wg.generate_sequences(gen_baseline_batch)

                            batch = batch.union(gen_baseline_output)
                            reward_baseline_tensor = self.reward_fn(batch)
                            reward_baseline_tensor = reward_baseline_tensor.sum(dim=-1)

                            batch.pop(batch_keys=list(gen_baseline_output.batch.keys()))

                            batch.batch["reward_baselines"] = reward_baseline_tensor

                            del gen_baseline_batch, gen_baseline_output


                    # warmup environments
                    cfgs = []
                    if (
                        next_batch_dict is not None
                        and self.config.actor_rollout_ref.rollout.agent.get("enable_warmup", False)
                    ):
                        data_source_next_batch = next_batch_dict['data_source']
                        episode_id_next_batch = [extra_info['episode_id'] for extra_info in next_batch_dict['extra_info']]
                        split_next_batch = [
                            _require_vlnce_split(extra_info)
                            for extra_info in next_batch_dict['extra_info']
                        ]
                        for data_source, episode_id, split in zip(
                            data_source_next_batch,
                            episode_id_next_batch,
                            split_next_batch,
                        ):
                            cfgs.extend([asdict(VLNCEEnvConfig(
                                # Only the following three arguments matter in the warmup.
                                episode_id=episode_id, 
                                data_source=data_source,
                                split=split,
                                
                                # The remaining arguments are kept the same as the training batch for convenience.
                                history_actions=[], 
                                step_budget=999,
                                turn_budget=999,
                                format_reward=0,
                                save_as_video=self.config.actor_rollout_ref.rollout.agent.save_as_video,
                                max_actions_per_step=self.config.actor_rollout_ref.rollout.agent.max_actions_per_step,
                                action_sep=self.config.actor_rollout_ref.rollout.agent.action_sep,
                                prompt_format=self.config.actor_rollout_ref.rollout.agent.prompt_format,
                            ))] * self.config.actor_rollout_ref.rollout.n)
                        env_client.warmup_batch(cfgs)

                    batch.non_tensor_batch["uid"] = np.array(
                        [str(uuid.uuid4()) for _ in range(len(batch.batch))], dtype=object
                    )
                    # repeat to align with repeated responses in rollout
                    batch = batch.repeat(repeat_times=self.config.actor_rollout_ref.rollout.n, interleave=True)
                    batch = batch.union(gen_batch_output)

                    batch.batch["response_mask"] = compute_response_mask(batch)
                    if "replay_prefix_mask" in batch.batch:
                        replay_prefix_response_mask = batch.batch[
                            "replay_prefix_mask"
                        ][:, -batch.batch["responses"].size(1):]
                        assert_no_replay_prefix_loss(
                            batch.batch["response_mask"],
                            replay_prefix_response_mask,
                            context="GRPO response mask",
                        )
                    # Balance the number of valid tokens across DP ranks.
                    # NOTE: This usually changes the order of data in the `batch`,
                    # which won't affect the advantage calculation (since it's based on uid),
                    # but might affect the loss calculation (due to the change of mini-batching).
                    # TODO: Decouple the DP balancing and mini-batching.
                    if self.config.trainer.balance_batch:
                        self._balance_batch(batch, metrics=metrics)

                    # compute global_valid tokens
                    batch.meta_info["global_token_num"] = torch.sum(batch.batch["attention_mask"], dim=-1).tolist()

                    with marked_timer("reward", timing_raw, color="yellow"):
                        # compute reward model score
                        if self.use_rm:
                            reward_tensor = self.rm_wg.compute_rm_score(batch)
                            batch = batch.union(reward_tensor)

                        if self.config.reward_model.launch_reward_fn_async:
                            future_reward = compute_reward_async.remote(batch, self.config, self.tokenizer)
                        else:
                            reward_tensor, reward_extra_infos_dict = compute_reward(batch, self.reward_fn)

                    # recompute old_log_probs
                    with marked_timer("old_log_prob", timing_raw, color="blue"):
                        old_log_prob = self.actor_rollout_wg.compute_log_prob(batch)
                        entropys = old_log_prob.batch["entropys"]
                        response_masks = batch.batch["response_mask"]
                        loss_agg_mode = self.config.actor_rollout_ref.actor.loss_agg_mode
                        entropy_agg = agg_loss(loss_mat=entropys, loss_mask=response_masks, loss_agg_mode=loss_agg_mode)
                        old_log_prob_metrics = {"actor/entropy": entropy_agg.detach().item()}
                        metrics.update(old_log_prob_metrics)
                        if self.causal_ract_reward_scale is not None:
                            ract_response_mask = batch.batch[
                                "response_mask"
                            ].to(entropys.dtype)
                            ract_token_count = ract_response_mask.sum(
                                dim=-1
                            ).clamp_min(1.0)
                            batch.batch["ract_entropy_mean"] = (
                                (entropys * ract_response_mask).sum(dim=-1)
                                / ract_token_count
                            ).unsqueeze(-1)
                        old_log_prob.batch.pop("entropys")
                        batch = batch.union(old_log_prob)

                        if "rollout_log_probs" in batch.batch.keys():
                            # TODO: we may want to add diff of probs too.
                            rollout_old_log_probs = batch.batch["rollout_log_probs"]
                            actor_old_log_probs = batch.batch["old_log_probs"]

                            action_or_attn_mask = batch.batch['action_mask'] if 'action_mask' in data.batch.keys() else data.batch['attention_mask']
                            responses = batch.batch["responses"]
                            response_length = responses.size(1)
                            response_mask = action_or_attn_mask[:, -response_length:]

                            rollout_probs = torch.exp(rollout_old_log_probs)
                            actor_probs = torch.exp(actor_old_log_probs)
                            rollout_probs_diff = torch.abs(rollout_probs - actor_probs)
                            rollout_probs_diff = torch.masked_select(rollout_probs_diff, response_mask.bool())
                            rollout_probs_diff_max = torch.max(rollout_probs_diff)
                            rollout_probs_diff_mean = torch.mean(rollout_probs_diff)
                            rollout_probs_diff_std = torch.std(rollout_probs_diff)
                            metrics.update(
                                {
                                    "training/rollout_probs_diff_max": rollout_probs_diff_max.detach().item(),
                                    "training/rollout_probs_diff_mean": rollout_probs_diff_mean.detach().item(),
                                    "training/rollout_probs_diff_std": rollout_probs_diff_std.detach().item(),
                                }
                            )

                    if self.use_reference_policy:
                        # compute reference log_prob
                        with marked_timer("ref", timing_raw, color="olive"):
                            if not self.ref_in_actor:
                                ref_log_prob = self.ref_policy_wg.compute_ref_log_prob(batch)
                            else:
                                ref_log_prob = self.actor_rollout_wg.compute_ref_log_prob(batch)
                            batch = batch.union(ref_log_prob)

                    # compute values
                    if self.use_critic:
                        with marked_timer("values", timing_raw, color="cyan"):
                            values = self.critic_wg.compute_values(batch)
                            batch = batch.union(values)

                    with marked_timer("adv", timing_raw, color="brown"):
                        # we combine with rule-based rm
                        reward_extra_infos_dict: dict[str, list]
                        if self.config.reward_model.launch_reward_fn_async:
                            reward_tensor, reward_extra_infos_dict = ray.get(future_reward)
                        batch.batch["token_level_scores"] = reward_tensor

                        if reward_extra_infos_dict:
                            batch.non_tensor_batch.update({k: np.array(v) for k, v in reward_extra_infos_dict.items()})

                        # compute rewards. apply_kl_penalty if available
                        if self.config.algorithm.use_kl_in_reward:
                            batch, kl_metrics = apply_kl_penalty(
                                batch, kl_ctrl=self.kl_ctrl_in_reward, kl_penalty=self.config.algorithm.kl_penalty
                            )
                            metrics.update(kl_metrics)
                        else:
                            batch.batch["token_level_rewards"] = batch.batch["token_level_scores"]

                        # compute advantages, executed on the driver process

                        norm_adv_by_std_in_grpo = self.config.algorithm.get(
                            "norm_adv_by_std_in_grpo", True
                        )  # GRPO adv normalization factor

                        if self.causal_ract_reward_scale is not None:
                            frozen_scale = self.causal_ract_reward_scale.scale
                            batch, ract_metrics, ract_returns = (
                                compute_causal_ract_advantage(
                                    batch,
                                    reward_scale=frozen_scale,
                                )
                            )
                            metrics.update(ract_metrics)
                            scale_window_completed = (
                                self.causal_ract_reward_scale.observe(
                                    ract_returns,
                                    step=self.global_steps,
                                )
                            )
                            metrics.update(
                                {
                                    "ract/next_reward_scale": (
                                        self.causal_ract_reward_scale.scale
                                    ),
                                    "ract/scale_window_completed": float(
                                        scale_window_completed
                                    ),
                                    "ract/simulator_actions": float(
                                        batch.batch[
                                            "ract_simulator_actions"
                                        ].sum().item()
                                    ),
                                    "ract/decoded_tokens": float(
                                        batch.batch[
                                            "ract_decoded_tokens"
                                        ].sum().item()
                                    ),
                                    "ract/context_tokens": float(
                                        batch.batch[
                                            "ract_context_tokens"
                                        ].sum().item()
                                    ),
                                    "ract/decode_seconds": float(
                                        batch.batch[
                                            "ract_decode_seconds"
                                        ].sum().item()
                                    ),
                                    "ract/env_seconds": float(
                                        batch.batch[
                                            "ract_env_seconds"
                                        ].sum().item()
                                    ),
                                    "ract/peak_memory_bytes": float(
                                        batch.batch[
                                            "ract_peak_memory_bytes"
                                        ].max().item()
                                    ),
                                }
                            )
                            evidence_log = os.path.join(
                                self.config.trainer.default_local_dir,
                                "causal_ract_evidence.jsonl",
                            )
                            os.makedirs(
                                self.config.trainer.default_local_dir,
                                exist_ok=True,
                            )
                            evidence_payload = {
                                "step": int(self.global_steps),
                                "frozen_reward_scale": float(frozen_scale),
                                "next_reward_scale": float(
                                    self.causal_ract_reward_scale.scale
                                ),
                                "metrics": {
                                    key: float(value)
                                    for key, value in ract_metrics.items()
                                },
                                "rows": causal_ract_evidence_rows(
                                    batch, step=self.global_steps
                                ),
                            }
                            with open(evidence_log, "a") as handle:
                                handle.write(
                                    json.dumps(
                                        evidence_payload,
                                        sort_keys=True,
                                        allow_nan=False,
                                    )
                                    + "\n"
                                )
                                handle.flush()
                                os.fsync(handle.fileno())
                        elif self.config.algorithm.adv_estimator == AdvantageEstimator.SAPO:
                            from verl.trainer.ppo.sapo import prepare_sapo_batch
                            sapo_cfg = OmegaConf.to_container(self.config.sapo, resolve=True)
                            if sapo_cfg.get('critic_readiness_enabled', False):
                                from verl.trainer.ppo.sapo import critic_readiness_gate, update_critic_readiness
                                previous = getattr(self, 'sapo_critic_readiness', None)
                                sapo_cfg['_critic_readiness_gate'] = critic_readiness_gate(previous, sapo_cfg['critic_required_skill'])
                            if sapo_cfg.get('rcvt', {}).get('enabled', False):
                                from verl.trainer.ppo.rcvt import prepare_rcvt_batch
                                sapo_metrics,sapo_evidence,self.rcvt_pending_state = prepare_rcvt_batch(
                                    batch,sapo_cfg,self.global_steps,getattr(self,'sapo_critic_readiness',None))
                            else:
                                sapo_metrics, sapo_evidence = prepare_sapo_batch(batch, sapo_cfg, self.global_steps)
                            if sapo_cfg.get('critic_readiness_enabled', False):
                                self.sapo_critic_readiness = update_critic_readiness(previous, sapo_evidence, sapo_cfg['critic_readiness_decay'])
                                sapo_metrics['sapo/critic_readiness_gate_next'] = critic_readiness_gate(self.sapo_critic_readiness, sapo_cfg['critic_required_skill'])
                            metrics.update(sapo_metrics)
                            self.sapo_interactions = getattr(self, 'sapo_interactions', {'env_episodes': 0, 'env_turns': 0, 'env_actions': 0})
                            self.sapo_interactions['env_episodes'] += len(batch)
                            self.sapo_interactions['env_turns'] += int(batch.batch['sapo_turn_mask'].sum())
                            self.sapo_interactions['env_actions'] += int(batch.batch['sapo_env_actions'].sum())
                            metrics.update({f'interactions/{k}': v for k, v in self.sapo_interactions.items()})
                            if self.global_steps % int(self.config.sapo.log_interval) == 0:
                                evidence_path = os.path.join(self.config.trainer.default_local_dir, 'sapo_diagnostics.jsonl')
                                os.makedirs(self.config.trainer.default_local_dir, exist_ok=True)
                                with open(evidence_path, 'a') as handle:
                                    handle.write(json.dumps({'step': self.global_steps, 'metrics': sapo_metrics,
                                                            'interactions': self.sapo_interactions,
                                                            'turns': sapo_evidence}, allow_nan=False) + '\n')
                        else:
                            batch = compute_advantage(
                                batch,
                                adv_estimator=self.config.algorithm.adv_estimator,
                                gamma=self.config.algorithm.gamma,
                                lam=self.config.algorithm.lam,
                                num_repeat=self.config.actor_rollout_ref.rollout.n,
                                norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
                                multi_turn=self.config.actor_rollout_ref.rollout.multi_turn.enable,
                                config=self.config.algorithm,
                            )
                        if self.residual_credit_enabled:
                            batch, credit_metrics, credit_evidence = apply_residual_credit_advantage(
                                batch, self.config.algorithm.residual_credit, step=self.global_steps,
                                history=self.residual_credit_history
                            )
                            metrics.update(credit_metrics)
                            os.makedirs(self.config.trainer.default_local_dir, exist_ok=True)
                            with open(os.path.join(self.config.trainer.default_local_dir,
                                                   "residual_credit_evidence.jsonl"), "a") as handle:
                                handle.write(json.dumps(credit_evidence, sort_keys=True, allow_nan=False) + "\n")
                                handle.flush()
                                os.fsync(handle.fileno())
                        risk_set_flow_cfg = self.config.algorithm.get(
                            "risk_set_flow", {}
                        )
                        if self.risk_set_flow_controller is not None:
                            (
                                batch,
                                flow_metrics,
                                flow_evidence,
                                residual_report,
                            ) = self.risk_set_flow_controller.apply(
                                batch,
                                risk_set_flow_cfg,
                                step=self.global_steps,
                            )
                            metrics.update(flow_metrics)
                            if self.length_frontier_controller is not None:
                                self.length_frontier_controller.set_residual_flow_signal(
                                    residual_report
                                )
                            flow_log = os.path.join(
                                self.config.trainer.default_local_dir,
                                "risk_set_flow_evidence.jsonl",
                            )
                            os.makedirs(
                                self.config.trainer.default_local_dir,
                                exist_ok=True,
                            )
                            with open(flow_log, "a") as handle:
                                handle.write(
                                    json.dumps(
                                        {
                                            "step": int(self.global_steps),
                                            "metrics": flow_metrics,
                                            "groups": flow_evidence,
                                            "residual": residual_report,
                                        },
                                        sort_keys=True,
                                        allow_nan=False,
                                    )
                                    + "\n"
                                )
                                handle.flush()
                                os.fsync(handle.fileno())

                        structural_cfg = self.config.algorithm.get(
                            "structural_milestone", {}
                        )
                        if bool(structural_cfg.get("enable", False)):
                            if self.causal_ract_reward_scale is not None:
                                raise RuntimeError(
                                    "structural milestone advantage and Causal-RACT "
                                    "cannot reinterpret the same token advantages"
                                )
                            structural_phase_report = None
                            structural_phase_active = None
                            structural_phase_scale = None
                            if bool(
                                structural_cfg.get(
                                    "adaptive_phase_enable", False
                                )
                            ):
                                if self.length_frontier_controller is None:
                                    raise RuntimeError(
                                        "adaptive structural phase requires the "
                                        "checkpointable moving Frontier controller"
                                    )
                                if bool(
                                    structural_cfg.get(
                                        "lifecycle_enable", False
                                    )
                                ):
                                    raise RuntimeError(
                                        "adaptive V6-to-V9 phase and the retired "
                                        "K-lifecycle objective are mutually exclusive"
                                    )
                                if bool(
                                    self.config.actor_rollout_ref.actor.get(
                                        "structural_gradient_guard", {}
                                    ).get("enable", False)
                                ):
                                    raise RuntimeError(
                                        "adaptive structural phase forbids the "
                                        "two-pass structural gradient/projection path"
                                    )
                                adaptive_phase_mode = str(
                                    structural_cfg.get(
                                        "adaptive_phase_mode",
                                        "maturity_balance",
                                    )
                                ).lower()
                                if adaptive_phase_mode == "maturity_balance":
                                    structural_phase_report = (
                                        self.length_frontier_controller
                                        .update_adaptive_structural_phase(
                                            step=self.global_steps
                                        )
                                    )
                                elif adaptive_phase_mode == "task_energy_deficit":
                                    structural_phase_report = (
                                        self.length_frontier_controller
                                        .update_adaptive_structural_energy(
                                            step=self.global_steps
                                        )
                                    )
                                else:
                                    raise RuntimeError(
                                        "unsupported adaptive structural phase "
                                        f"mode: {adaptive_phase_mode!r}"
                                    )
                                structural_phase_active = bool(
                                    structural_phase_report["active"]
                                )
                                structural_phase_scale = float(
                                    structural_phase_report.get(
                                        "structural_scale",
                                        1.0
                                        if structural_phase_active
                                        else 0.0,
                                    )
                                )
                            (
                                batch,
                                structural_metrics,
                                structural_evidence,
                            ) = apply_structural_milestone_advantage(
                                batch,
                                structural_cfg,
                                phase_active=structural_phase_active,
                                phase_scale=structural_phase_scale,
                                phase_report=structural_phase_report,
                            )
                            metrics.update(structural_metrics)
                            structural_log = os.path.join(
                                self.config.trainer.default_local_dir,
                                "structural_milestone_evidence.jsonl",
                            )
                            os.makedirs(
                                self.config.trainer.default_local_dir,
                                exist_ok=True,
                            )
                            with open(structural_log, "a") as handle:
                                handle.write(
                                    json.dumps(
                                        {
                                            "step": int(self.global_steps),
                                            "metrics": structural_metrics,
                                            "groups": structural_evidence,
                                            "adaptive_phase": (
                                                structural_phase_report
                                            ),
                                        },
                                        sort_keys=True,
                                        allow_nan=False,
                                    )
                                    + "\n"
                                )
                                handle.flush()
                                os.fsync(handle.fileno())
                        frontier_observations = []
                        if self.length_frontier_controller is not None:
                            frontier_observations = (
                                _length_frontier_group_observations(
                                    batch,
                                    expected_episode_ids=frontier_sample[
                                        "episode_ids"
                                    ],
                                    rollout_n=int(
                                        self.config.actor_rollout_ref.rollout.n
                                    ),
                                )
                            )
                            frontier_report = (
                                self.length_frontier_controller.observe_initial_groups(
                                    step=self.global_steps,
                                    groups=frontier_observations,
                                )
                            )
                            retention_outcomes = []
                            if isinstance(
                                self.pac_anchor_memory,
                                RouteBottleneckMemory,
                            ):
                                retention_outcomes = (
                                    self.pac_anchor_memory.observe_retention_groups(
                                        step=self.global_steps,
                                        groups=frontier_observations,
                                    )
                                )
                                if retention_outcomes:
                                    metrics.update(
                                        {
                                            "route_bottleneck/retention_groups": float(
                                                len(retention_outcomes)
                                            ),
                                            "route_bottleneck/retention_success_rate": (
                                                sum(
                                                    float(row["success_count"])
                                                    for row in retention_outcomes
                                                )
                                                / (4.0 * len(retention_outcomes))
                                            ),
                                            "route_bottleneck/retention_oracle_rate": (
                                                sum(
                                                    float(row["oracle_success_count"])
                                                    for row in retention_outcomes
                                                )
                                                / (4.0 * len(retention_outcomes))
                                            ),
                                        }
                                    )
                                consolidation_signal = (
                                    self.pac_anchor_memory.consolidation_signal()
                                )
                                self.length_frontier_controller.set_consolidation_signal(
                                    consolidation_signal
                                )
                                metrics.update(
                                    {
                                        "route_bottleneck/learned_regression_probability": float(
                                            consolidation_signal[
                                                "learned_regression_probability"
                                            ]
                                        ),
                                        "route_bottleneck/comparable_checks": float(
                                            consolidation_signal[
                                                "comparable_checks"
                                            ]
                                        ),
                                    }
                                )
                            metrics.update(
                                {
                                    "length_frontier/window_B": frontier_report[
                                        "aggregate"
                                    ]["B"],
                                    "length_frontier/window_R": frontier_report[
                                        "aggregate"
                                    ]["R"],
                                    "length_frontier/window_D": frontier_report[
                                        "aggregate"
                                    ]["D"],
                                    "length_frontier/window_A": frontier_report[
                                        "aggregate"
                                    ]["A"],
                                    "length_frontier/frontier_slots": (
                                        frontier_report["frontier_slots"]
                                    ),
                                    "length_frontier/e_expand_step_mean": (
                                        sum(
                                            float(row["e_expand"])
                                            for row in frontier_observations
                                        )
                                        / len(frontier_observations)
                                    ),
                                    "length_frontier/e_expand_per_sampled_token": (
                                        sum(
                                            float(
                                                row[
                                                    "e_expand_numerator"
                                                ]
                                            )
                                            for row in frontier_observations
                                        )
                                        / max(
                                            1.0,
                                            sum(
                                                float(
                                                    row["sampled_tokens"]
                                                )
                                                for row in frontier_observations
                                            ),
                                        )
                                    ),
                                    "length_frontier/task_expand_per_sampled_token": (
                                        sum(
                                            float(
                                                row[
                                                    "task_expand_numerator"
                                                ]
                                            )
                                            for row in frontier_observations
                                        )
                                        / max(
                                            1.0,
                                            sum(
                                                float(row["sampled_tokens"])
                                                for row in frontier_observations
                                            ),
                                        )
                                    ),
                                    "length_frontier/structural_expand_per_sampled_token": (
                                        sum(
                                            float(
                                                row[
                                                    "structural_expand_numerator"
                                                ]
                                            )
                                            for row in frontier_observations
                                        )
                                        / max(
                                            1.0,
                                            sum(
                                                float(row["sampled_tokens"])
                                                for row in frontier_observations
                                            ),
                                        )
                                    ),
                                    "length_frontier/acquisition_per_sampled_token": (
                                        sum(
                                            float(
                                                row[
                                                    "frontier_acquisition_numerator"
                                                ]
                                            )
                                            for row in frontier_observations
                                        )
                                        / max(
                                            1.0,
                                            sum(
                                                float(row["sampled_tokens"])
                                                for row in frontier_observations
                                            ),
                                        )
                                    ),
                                }
                            )
                            progressive_report = frontier_report.get(
                                "progressive"
                            )
                            if progressive_report:
                                progressive_bins = progressive_report["bins"]
                                progressive_count = sum(
                                    int(row["recent_group_count"])
                                    for row in progressive_bins
                                )
                                progressive_mean = (
                                    sum(
                                        float(row["mean_progress_score"])
                                        * int(row["recent_group_count"])
                                        for row in progressive_bins
                                    )
                                    / max(1, progressive_count)
                                )
                                metrics.update(
                                    {
                                        "length_frontier/frontier_level": int(
                                            progressive_report[
                                                "frontier_level"
                                            ]
                                        ),
                                        "length_frontier/probe_bin": int(
                                            progressive_report["probe_bin"]
                                        ),
                                        "length_frontier/progress_score": (
                                            progressive_mean
                                        ),
                                    }
                                )
                                if "probe_score" in progressive_report:
                                    role_efficiency = progressive_report[
                                        "role_efficiency"
                                    ]
                                    metrics.update(
                                        {
                                            "length_frontier/e_expand_mean": (
                                                sum(
                                                    float(
                                                        row[
                                                            "mean_e_expand"
                                                        ]
                                                    )
                                                    * int(
                                                        row[
                                                            "recent_group_count"
                                                        ]
                                                    )
                                                    for row in progressive_bins
                                                )
                                                / max(1, progressive_count)
                                            ),
                                            "length_frontier/probe_score": float(
                                                progressive_report[
                                                    "probe_score"
                                                ]
                                            ),
                                            "length_frontier/probe_readiness": float(
                                                progressive_report[
                                                    "probe_readiness_probability"
                                                ]
                                            ),
                                            "length_frontier/frontier_uniform_efficiency_ratio": float(
                                                role_efficiency[
                                                    "frontier_to_uniform_ratio"
                                                ]
                                            ),
                                        }
                                    )
                            constrained_report = frontier_report.get(
                                "constrained"
                            )
                            if constrained_report:
                                selected_bins = set(
                                    int(value)
                                    for value in constrained_report.get(
                                        "intervention_bins", []
                                    )
                                )
                                metrics.update(
                                    {
                                        "length_frontier/constrained_intervention_slots": float(
                                            constrained_report[
                                                "intervention_slots"
                                            ]
                                        ),
                                        "length_frontier/constrained_any_intervention": float(
                                            bool(selected_bins)
                                        ),
                                    }
                                )
                                for row in constrained_report["bins"]:
                                    length_bin = int(row["length_bin"])
                                    prefix = (
                                        f"length_frontier/B{length_bin}"
                                    )
                                    metrics.update(
                                        {
                                            f"{prefix}_groups": float(
                                                row["recent_group_count"]
                                            ),
                                            f"{prefix}_mixed": float(
                                                row["mixed_group_count"]
                                            ),
                                            f"{prefix}_sim_lcb": float(
                                                row["sim_efficiency_lcb"]
                                            ),
                                            f"{prefix}_token_lcb": float(
                                                row["token_efficiency_lcb"]
                                            ),
                                            f"{prefix}_sim_cost": float(
                                                row[
                                                    "mean_simulator_actions"
                                                ]
                                            ),
                                            f"{prefix}_token_cost": float(
                                                row["mean_sampled_tokens"]
                                            ),
                                            f"{prefix}_selected": float(
                                                length_bin in selected_bins
                                            ),
                                        }
                                    )
                            uplift_report = frontier_report.get("uplift")
                            if uplift_report:
                                selected_bins = set(
                                    int(value)
                                    for value in uplift_report.get(
                                        "intervention_bins", []
                                    )
                                )
                                metrics.update(
                                    {
                                        "length_frontier/uplift_intervention_slots": float(
                                            uplift_report["intervention_slots"]
                                        ),
                                        "length_frontier/uplift_any_intervention": float(
                                            bool(selected_bins)
                                        ),
                                    }
                                )
                                for row in uplift_report["bins"]:
                                    length_bin = int(row["length_bin"])
                                    prefix = f"length_frontier/uplift_B{length_bin}"
                                    metrics.update(
                                        {
                                            f"{prefix}_reference_groups": float(
                                                row["reference_group_count"]
                                            ),
                                            f"{prefix}_mixed": float(
                                                row["mixed_group_count"]
                                            ),
                                            f"{prefix}_sim_lcb": float(
                                                row["sim_uplift_lcb"]
                                            ),
                                            f"{prefix}_token_lcb": float(
                                                row["token_uplift_lcb"]
                                            ),
                                            f"{prefix}_sim_gain_probability": float(
                                                row["sim_gain_probability"]
                                            ),
                                            f"{prefix}_token_gain_probability": float(
                                                row["token_gain_probability"]
                                            ),
                                            f"{prefix}_selected": float(
                                                length_bin in selected_bins
                                            ),
                                        }
                                    )
                            moving_report = frontier_report.get(
                                "moving_anchor"
                            )
                            if moving_report:
                                metrics.update(
                                    {
                                        "length_frontier/moving_main_bin": float(
                                            moving_report["frontier_level"]
                                        ),
                                        "length_frontier/moving_probe_bin": float(
                                            moving_report["probe_bin"]
                                        ),
                                        "length_frontier/moving_probe_enabled": float(
                                            moving_report["probe_enabled"]
                                        ),
                                        "length_frontier/moving_challenger_probability": float(
                                            moving_report.get(
                                                "challenger_probability", 0.0
                                            )
                                        ),
                                        "length_frontier/moving_challenger_ratio": float(
                                            moving_report.get(
                                                "challenger_efficiency_ratio",
                                                0.0,
                                            )
                                        ),
                                        "length_frontier/moving_probe_realized_probability": float(
                                            moving_report.get(
                                                "probe_realized_probability",
                                                0.0,
                                            )
                                        ),
                                        "length_frontier/moving_probe_realized_ratio": float(
                                            moving_report.get(
                                                "probe_realized_efficiency_ratio",
                                                0.0,
                                            )
                                        ),
                                        "length_frontier/moving_probe_realized_safe": float(
                                            moving_report.get(
                                                "probe_realized_safe", True
                                            )
                                        ),
                                    }
                                )
                                for row in moving_report["bins"]:
                                    length_bin = int(row["length_bin"])
                                    prefix = (
                                        f"length_frontier/moving_B{length_bin}"
                                    )
                                    metrics.update(
                                        {
                                            f"{prefix}_reference_groups": float(
                                                row["reference_group_count"]
                                            ),
                                            f"{prefix}_main_groups": float(
                                                row["main_group_count"]
                                            ),
                                            f"{prefix}_probe_groups": float(
                                                row["probe_group_count"]
                                            ),
                                            f"{prefix}_reference_efficiency": float(
                                                row["joint_efficiency_mean"]
                                            ),
                                            f"{prefix}_main_efficiency": float(
                                                row[
                                                    "main_joint_efficiency_mean"
                                                ]
                                            ),
                                            f"{prefix}_probe_efficiency": float(
                                                row[
                                                    "probe_joint_efficiency_mean"
                                                ]
                                            ),
                                        }
                                    )
                            frontier_log = os.path.join(
                                self.config.trainer.default_local_dir,
                                "length_frontier.jsonl",
                            )
                            os.makedirs(
                                self.config.trainer.default_local_dir,
                                exist_ok=True,
                            )
                            with open(frontier_log, "a") as handle:
                                handle.write(
                                    json.dumps(
                                        {
                                            "step": self.global_steps,
                                            "sample": frontier_sample,
                                            "outcome": frontier_report,
                                        },
                                        sort_keys=True,
                                    )
                                    + "\n"
                                )
                                handle.flush()
                                os.fsync(handle.fileno())

                        pac_added_anchors = []
                        pac_attachment = None
                        if self.pac_anchor_memory is not None:
                            pac_added_anchors = (
                                self.pac_anchor_memory.observe_successes(
                                    batch, step=self.global_steps
                                )
                            )
                            pac_attachment = self.pac_anchor_memory.attach(
                                batch,
                                step=self.global_steps,
                                dp_world_size=self.actor_rollout_wg.world_size,
                                local_mini_batch_size=int(
                                    self.config.actor_rollout_ref.actor.ppo_mini_batch_size
                                )
                                * int(self.config.actor_rollout_ref.rollout.n)
                                // int(self.actor_rollout_wg.world_size),
                            )
                            metrics.update(
                                {
                                    "pac_anchor/memory_size": float(
                                        pac_attachment["memory_size"]
                                    ),
                                    "pac_anchor/new_anchors": float(
                                        len(pac_added_anchors)
                                    ),
                                    "pac_anchor/mature_anchors": float(
                                        pac_attachment[
                                            "mature_anchor_count"
                                        ]
                                    ),
                                    "pac_anchor/selected_bin": float(
                                        pac_attachment["selected_bin"]
                                    ),
                                    "pac_anchor/selected_age_steps": float(
                                        pac_attachment[
                                            "selected_age_steps"
                                        ]
                                    ),
                                    "pac_anchor/effective_lambda": float(
                                        pac_attachment["effective_lambda"]
                                    ),
                                    "pac_anchor/forward_tokens": float(
                                        pac_attachment[
                                            "total_anchor_forward_tokens"
                                        ]
                                    ),
                                    "pac_anchor/rejected_over_budget": float(
                                        pac_attachment[
                                            "rejected_over_budget"
                                        ]
                                    ),
                                    "pac_anchor/total_rejected_over_budget": float(
                                        pac_attachment[
                                            "total_rejected_over_budget"
                                        ]
                                    ),
                                }
                            )

                    # update critic
                    if self.use_critic:
                        with marked_timer("update_critic", timing_raw, color="pink"):
                            critic_output = self.critic_wg.update_critic(batch)
                        critic_output_metrics = reduce_metrics(critic_output.meta_info["metrics"])
                        metrics.update(critic_output_metrics)

                    # implement critic warmup
                    if self.config.trainer.critic_warmup <= self.global_steps:
                        frontier_guard_cfg = self.config.actor_rollout_ref.actor.get(
                            "frontier_gradient_guard", {}
                        )
                        frontier_guard_enabled = bool(
                            frontier_guard_cfg.get("enable", False)
                        )
                        structural_gradient_cfg = (
                            self.config.actor_rollout_ref.actor.get(
                                "structural_gradient_guard", {}
                            )
                        )
                        structural_gradient_enabled = bool(
                            structural_gradient_cfg.get("enable", False)
                        )
                        if frontier_guard_enabled:
                            if self.length_frontier_controller is None:
                                raise RuntimeError(
                                    "frontier gradient guard requires the length "
                                    "frontier controller"
                                )
                            metrics.update(
                                _attach_frontier_gradient_guard_masks(batch)
                            )
                        if structural_gradient_enabled:
                            required_structural = {
                                "task_trajectory_advantages",
                                "structural_segment_advantages",
                            }
                            missing = sorted(
                                required_structural.difference(batch.batch.keys())
                            )
                            if missing:
                                raise RuntimeError(
                                    "structural gradient guard requires lifecycle "
                                    f"advantages before actor dispatch: {missing}"
                                )
                            # This decision is computed once on the full global
                            # batch.  Every actor rank therefore executes the
                            # same extra forward/backward and collectives even
                            # if one local shard has no credited segment.
                            structural_gradient_active = bool(
                                torch.count_nonzero(
                                    batch.batch[
                                        "structural_segment_advantages"
                                    ]
                                ).item()
                            )
                            task_evidence_reliability = float(
                                metrics.get(
                                    "structural_milestone/task_evidence_reliability",
                                    -1.0,
                                )
                            )
                            if not 0.0 <= task_evidence_reliability <= 1.0:
                                raise RuntimeError(
                                    "structural task-evidence reliability must "
                                    "be present and lie in [0, 1]"
                                )
                            batch.meta_info[
                                "structural_gradient_global_active"
                            ] = structural_gradient_active
                            batch.meta_info[
                                "structural_task_evidence_reliability"
                            ] = task_evidence_reliability
                            metrics[
                                "structural_milestone/gradient_global_active"
                            ] = float(structural_gradient_active)
                        # update actor
                        with marked_timer("update_actor", timing_raw, color="red"):
                            batch.meta_info["multi_turn"] = self.config.actor_rollout_ref.rollout.multi_turn.enable
                            batch.meta_info["global_step"] = int(self.global_steps)
                            actor_output = self.actor_rollout_wg.update_actor(batch)
                            if self.config.get('sapo', {}).get('rcvt', {}).get('enabled', False):
                                self.sapo_critic_readiness=self.rcvt_pending_state
                        actor_output_metrics = reduce_metrics(actor_output.meta_info["metrics"])
                        if self.residual_credit_history is not None:
                            if not np.isfinite(actor_output_metrics.get("actor/grad_norm", float("nan"))):
                                raise RuntimeError("refuse history commit after a nonfinite/skipped actor update")
                            metrics.update(self.residual_credit_history.commit(self.global_steps))
                        metrics.update(actor_output_metrics)
                        if frontier_guard_enabled:
                            guard_metrics = {
                                key: float(value)
                                for key, value in metrics.items()
                                if key.startswith("actor/frontier_guard_")
                                or key.startswith("frontier_guard/")
                                or key.startswith("length_frontier/")
                            }
                            evidence_log = os.path.join(
                                self.config.trainer.default_local_dir,
                                "frontier_gradient_evidence.jsonl",
                            )
                            os.makedirs(
                                self.config.trainer.default_local_dir,
                                exist_ok=True,
                            )
                            with open(evidence_log, "a") as handle:
                                handle.write(
                                    json.dumps(
                                        {
                                            "step": int(self.global_steps),
                                            "metrics": guard_metrics,
                                            "initial_groups": frontier_observations,
                                        },
                                        sort_keys=True,
                                        allow_nan=False,
                                    )
                                    + "\n"
                                )
                                handle.flush()
                                os.fsync(handle.fileno())
                        if structural_gradient_enabled:
                            structural_gradient_metrics = {
                                key: float(value)
                                for key, value in metrics.items()
                                if key.startswith("actor/structural_grad")
                                or key.startswith("structural_milestone/")
                            }
                            evidence_log = os.path.join(
                                self.config.trainer.default_local_dir,
                                "structural_gradient_evidence.jsonl",
                            )
                            os.makedirs(
                                self.config.trainer.default_local_dir,
                                exist_ok=True,
                            )
                            with open(evidence_log, "a") as handle:
                                handle.write(
                                    json.dumps(
                                        {
                                            "step": int(self.global_steps),
                                            "metrics": structural_gradient_metrics,
                                        },
                                        sort_keys=True,
                                        allow_nan=False,
                                    )
                                    + "\n"
                                )
                                handle.flush()
                                os.fsync(handle.fileno())
                        if self.causal_ract_reward_scale is not None:
                            gradient_metrics = {
                                key: float(value)
                                for key, value in metrics.items()
                                if key.startswith("actor/ract_grad_")
                                or key in {
                                    "ract/branch_reached_rate",
                                    "ract/sibling_mixed_rate",
                                    "ract/valid_returns",
                                    "ract/valid_outcomes_per_group",
                                    "ract/prefix_actor_tokens",
                                    "ract/cf_actor_tokens",
                                    "ract/valid_task_success_rate",
                                }
                            }
                            if gradient_metrics:
                                gradient_log = os.path.join(
                                    self.config.trainer.default_local_dir,
                                    "causal_ract_gradient_evidence.jsonl",
                                )
                                os.makedirs(
                                    self.config.trainer.default_local_dir,
                                    exist_ok=True,
                                )
                                with open(gradient_log, "a") as handle:
                                    handle.write(
                                        json.dumps(
                                            {
                                                "step": int(self.global_steps),
                                                "metrics": gradient_metrics,
                                            },
                                            sort_keys=True,
                                        )
                                        + "\n"
                                    )
                                    handle.flush()
                                    os.fsync(handle.fileno())
                        if self.pac_anchor_memory is not None:
                            pac_report = (
                                self.pac_anchor_memory.observe_actor_metrics(
                                    step=self.global_steps,
                                    actor_metrics=actor_output_metrics,
                                )
                            )
                            metrics.update(
                                {
                                    "pac_anchor/drift": pac_report["drift"],
                                    "pac_anchor/violation": pac_report[
                                        "violation"
                                    ],
                                    "pac_anchor/drift_p80": pac_report[
                                        "drift_p80"
                                    ],
                                    "pac_anchor/drift_max": pac_report[
                                        "drift_max"
                                    ],
                                    "pac_anchor/dual_lambda": pac_report[
                                        "dual_lambda_after"
                                    ],
                                    "pac_anchor/constraint_forwards": float(
                                        pac_report[
                                            "total_constraint_forwards"
                                        ]
                                    ),
                                    "pac_anchor/nonzero_updates": float(
                                        pac_report[
                                            "total_constraint_updates"
                                        ]
                                    ),
                                    "pac_anchor/nonzero_violations": float(
                                        pac_report[
                                            "total_nonzero_violations"
                                        ]
                                    ),
                                }
                            )
                            retention_request = None
                            if isinstance(
                                self.pac_anchor_memory,
                                RouteBottleneckMemory,
                            ):
                                retention_request = (
                                    self.pac_anchor_memory.next_retention_request(
                                        step=self.global_steps
                                    )
                                )
                                if retention_request is not None:
                                    if self.length_frontier_controller is None:
                                        raise RuntimeError(
                                            "route-bottleneck retention requires "
                                            "the checkpointable episode sampler"
                                        )
                                    self.length_frontier_controller.set_retention_request(
                                        retention_request
                                    )
                                    metrics.update(
                                        {
                                            "route_bottleneck/requested": 1.0,
                                            "route_bottleneck/request_risk": float(
                                                retention_request["risk"]
                                            ),
                                        }
                                    )
                            pac_log = os.path.join(
                                self.config.trainer.default_local_dir,
                                (
                                    "route_bottleneck_mechanism.jsonl"
                                    if isinstance(
                                        self.pac_anchor_memory,
                                        RouteBottleneckMemory,
                                    )
                                    else "pac_mechanism.jsonl"
                                ),
                            )
                            with open(pac_log, "a") as handle:
                                handle.write(
                                    json.dumps(
                                        {
                                            "step": self.global_steps,
                                            "attachment": pac_attachment,
                                            "new_anchors": pac_added_anchors,
                                            "anchor_report": pac_report,
                                            "anchor_inventory": (
                                                self.pac_anchor_memory.evidence_rows()
                                            ),
                                            "initial_groups": frontier_observations,
                                            "retention_outcomes": (
                                                retention_outcomes
                                                if "retention_outcomes" in locals()
                                                else []
                                            ),
                                            "next_retention_request": retention_request,
                                            "consolidation_signal": (
                                                self.pac_anchor_memory.consolidation_signal()
                                                if isinstance(
                                                    self.pac_anchor_memory,
                                                    RouteBottleneckMemory,
                                                )
                                                else None
                                            ),
                                        },
                                        sort_keys=True,
                                    )
                                    + "\n"
                                )
                                handle.flush()
                                os.fsync(handle.fileno())

                    # Log rollout generations if enabled
                    rollout_data_dir = self.config.trainer.get("rollout_data_dir", None)
                    if rollout_data_dir:
                        with marked_timer("dump_rollout_generations", timing_raw, color="green"):
                            print(batch.batch.keys())
                            inputs = self.tokenizer.batch_decode(batch.batch["prompts"], skip_special_tokens=True)
                            outputs = self.tokenizer.batch_decode(batch.batch["responses"], skip_special_tokens=True)
                            scores = batch.batch["token_level_scores"].sum(-1).cpu().tolist()
                            self._dump_generations(
                                inputs=inputs,
                                outputs=outputs,
                                scores=scores,
                                reward_extra_infos_dict=reward_extra_infos_dict,
                                dump_path=rollout_data_dir,
                            )

                    current_val_metrics = None

                    # validate
                    if (
                        self.val_reward_fn is not None
                        and self.config.trainer.test_freq > 0
                        and (is_last_step or self.global_steps % self.config.trainer.test_freq == 0)
                    ):
                        print(
                            "[Validation] starting after completed training step "
                            f"{self.global_steps}/{self.total_training_steps}; "
                            "the training progress bar is updated only after validation "
                            "finishes, so it may temporarily still display the previous step."
                        )
                        with marked_timer("testing", timing_raw, color="green"):
                            val_metrics: dict = self._validate()
                            current_val_metrics = val_metrics
                            if is_last_step:
                                last_val_metrics = val_metrics
                        print(
                            "[Validation] finished for training step "
                            f"{self.global_steps}/{self.total_training_steps}."
                        )
                        metrics.update(val_metrics)

                    esi_close_to_expiration = should_save_ckpt_esi(
                        max_steps_duration=self.max_steps_duration,
                        redundant_time=self.config.trainer.esi_redundant_time,
                    )
                    if self.config.trainer.get("save_best_only", False):
                        if current_val_metrics is not None:
                            primary_key = self.config.trainer.get(
                                "best_metric_key",
                                "val/nav/sr",
                            )
                            primary_mode = self.config.trainer.get(
                                "best_metric_mode",
                                "max",
                            )
                            tie_break_key = self.config.trainer.get(
                                "best_metric_tie_break_key",
                                "val/nav/distance_to_goal/mean",
                            )
                            tie_break_mode = self.config.trainer.get(
                                "best_metric_tie_break_mode",
                                "min",
                            )
                            improved = metric_is_better(
                                metrics=current_val_metrics,
                                best_state=self.best_checkpoint_state,
                                primary_key=primary_key,
                                primary_mode=primary_mode,
                                tie_break_key=tie_break_key,
                                tie_break_mode=tie_break_mode,
                            )
                            if improved:
                                with marked_timer(
                                    "save_checkpoint",
                                    timing_raw,
                                    color="green",
                                ):
                                    self._save_checkpoint(
                                        real_dataloader_state_dict=real_dataloader_state_dict
                                    )
                                    self._record_best_checkpoint_state(
                                        build_best_state(
                                            step=self.global_steps,
                                            metrics=current_val_metrics,
                                            primary_key=primary_key,
                                            primary_mode=primary_mode,
                                            tie_break_key=tie_break_key,
                                            tie_break_mode=tie_break_mode,
                                        )
                                    )
                            else:
                                print(
                                    "Validation did not improve the best checkpoint; "
                                    f"skipping save at step {self.global_steps}."
                                )
                    else:
                        configured_save_steps = self.config.trainer.get("save_steps", None)
                        if configured_save_steps is None:
                            save_on_schedule = (
                                self.config.trainer.save_freq > 0
                                and self.global_steps % self.config.trainer.save_freq == 0
                            )
                            save_for_esi = esi_close_to_expiration
                        else:
                            save_on_schedule = self.global_steps in {
                                int(step) for step in configured_save_steps
                            }
                            # An explicit sparse schedule is a storage contract.
                            # Do not create an unrequested checkpoint merely
                            # because the host reports an ESI deadline.
                            save_for_esi = False

                        if not (
                            should_exit_after_step
                            or save_on_schedule
                            or save_for_esi
                        ):
                            save_on_schedule = False
                        else:
                            if esi_close_to_expiration and save_for_esi:
                                print("Force saving checkpoint: ESI instance expiration approaching.")
                            with marked_timer("save_checkpoint", timing_raw, color="green"):
                                # we customize the save_checkpoint to save the dataloader state dict
                                # so that we can save the state before the next batch is fetched
                                self._save_checkpoint(real_dataloader_state_dict=real_dataloader_state_dict)

                steps_duration = timing_raw["step"]
                self.max_steps_duration = max(self.max_steps_duration, steps_duration)
                # training metrics
                metrics.update(
                    {
                        "training/global_step": self.global_steps,
                        "training/epoch": epoch,
                    }
                )
                # collect metrics
                metrics.update(compute_data_metrics(batch=batch, use_critic=self.use_critic))
                metrics.update(compute_timing_metrics(batch=batch, timing_raw=timing_raw))
                # TODO: implement actual tflpo and theoretical tflpo
                n_gpus = self.resource_pool_manager.get_n_gpus()
                metrics.update(compute_throughout_metrics(batch=batch, timing_raw=timing_raw, n_gpus=n_gpus))

                if self.config.actor_rollout_ref.rollout.agent.activate_agent:
                    metrics.update(compute_agent_metrics(
                        batch=batch, 
                        step_budget=step_budget_list,
                        num_history_actions=[len(seq) for seq in gt_actions_seqs],
                        info_list=batch.non_tensor_batch.get("info"),
                        history_actions=gt_actions_seqs,
                        data_source=batch.non_tensor_batch.get("data_source"),
                    ))
                    
                    
                    # log debug info received from the environment
                    if "info" in batch.non_tensor_batch.keys():

                        info_list = batch.non_tensor_batch.pop('info')
                        
                        # save rollout infos to a file
                        os.makedirs(self.config.trainer.default_local_dir, exist_ok=True)
                        rollout_log_file = os.path.join(self.config.trainer.default_local_dir, "rollout.jsonl") 
                        with open(rollout_log_file, "a") as f:
                            f.write(json.dumps(dict(step=self.global_steps, info=[info for info in info_list])) + "\n")
                        
                        if "swanlab" in self.config.trainer.logger:
                            import swanlab

                            text_list = []
                            for info in info_list:
                                is_fallback = info.get("is_fallback", False)
                                is_dynamic_sampling = info.get("is_dynamic_sampling", False)
                                caption = (
                                    f"{info['data_source']}_{info['episode_id']} "
                                    f"[{'OK' if info['task_success'] else 'FAIL'}]"
                                )
                                if is_fallback:
                                    caption += " [FB]"
                                if is_dynamic_sampling:
                                    caption += " [DS]"

                                text = swanlab.Text(json.dumps(info), caption=caption)
                                text_list.append(text)
                            text_list = sorted(text_list, key=lambda x: x.caption)
                            logger.log(data=dict(examples=text_list), step=self.global_steps, backend="swanlab")
                            
                # TODO: make a canonical logger that supports various backend
                if self.config.algorithm.adv_estimator == AdvantageEstimator.SAPO:
                    update_path = os.path.join(self.config.trainer.default_local_dir, 'sapo_updates.jsonl')
                    with open(update_path, 'a') as handle:
                        handle.write(json.dumps({'step': int(self.global_steps), 'metrics': {
                            key: float(value) for key, value in metrics.items()
                            if key.startswith(('sapo/', 'rcvt/', 'selected_critic/', 'actor/', 'interactions/', 'timing_s/'))
                        }}, allow_nan=False) + '\n')
                logger.log(data=metrics, step=self.global_steps, batch=batch, tokenizer=self.tokenizer)

                progress_bar.update(1)
                self.global_steps += 1

                if do_profile:
                    self.actor_rollout_wg.stop_profile()
                    if self.use_reference_policy:
                        self.ref_policy_wg.stop_profile()
                    if self.use_critic:
                        self.critic_wg.stop_profile()
                    if self.use_rm:
                        self.rm_wg.stop_profile()

                if should_exit_after_step:
                    if is_last_step:
                        pprint(f"Final validation metrics: {last_val_metrics}")
                    else:
                        print(
                            "Reached staged run boundary "
                            f"{run_until_step}/{self.total_training_steps}; "
                            "optimizer schedule remains configured for the full "
                            "training horizon."
                        )
                    progress_bar.close()
                    return

                batch_dict = next_batch_dict
                real_dataloader_state_dict = self.train_dataloader.state_dict()
