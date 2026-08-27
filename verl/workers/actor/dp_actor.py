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
Single Process Actor
"""

import itertools
import logging
import math
import os
import re
from typing import Tuple

import torch
from torch import nn
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

import verl.utils.torch_functional as verl_F
from verl import DataProto
from verl.trainer.ppo.core_algos import agg_loss, compute_policy_loss, get_policy_loss_fn, kl_penalty
from verl.utils.debug import GPUMemoryLogger
from verl.utils.device import get_device_id, get_device_name, is_cuda_available, is_npu_available
from verl.utils.fsdp_utils import FSDPModule, fsdp2_clip_grad_norm_
from verl.utils.py_functional import append_to_dict
from verl.utils.seqlen_balancing import get_reverse_idx, rearrange_micro_batches
from verl.utils.torch_functional import logprobs_from_logits
from verl.utils.ulysses import gather_outpus_and_unpad, ulysses_pad, ulysses_pad_and_slice_inputs
from verl.workers.actor import BasePPOActor
from verl.workers.agent.rbs_mask import assert_no_replay_prefix_loss

if is_cuda_available:
    try:
        from flash_attn.bert_padding import index_first_axis, pad_input, rearrange, unpad_input
    except ImportError:
        index_first_axis = pad_input = rearrange = unpad_input = None
elif is_npu_available:
    from transformers.integrations.npu_flash_attention import index_first_axis, pad_input, rearrange, unpad_input


__all__ = ["DataParallelPPOActor"]

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


def _closed_loop_effective_margin(
    *, margin: torch.Tensor, risk: torch.Tensor, max_gain_nats: float
) -> torch.Tensor:
    """Interpolate from tolerated drift to a bounded positive safe gain."""

    if float(max_gain_nats) < 0.0:
        raise ValueError("closed-loop max_gain_nats must be non-negative")
    bounded_risk = risk.clamp(0.0, 1.0)
    return (
        (1.0 - bounded_risk) * margin
        - bounded_risk * float(max_gain_nats)
    )


def _resolve_frontier_guard_global_activation(
    *, enabled_by_step: bool, meta_info: dict
) -> bool:
    """Return one rank-synchronous Frontier-guard control-flow decision."""

    if not enabled_by_step:
        return False
    key = "frontier_guard_global_has_intervention"
    if key not in meta_info:
        raise RuntimeError(
            "frontier gradient guard requires the pre-dispatch global "
            "intervention flag"
        )
    value = meta_info[key]
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            raise RuntimeError(
                "frontier global intervention flag must be scalar"
            )
        value = value.detach().item()
    return bool(value)


def _resolve_structural_gradient_global_activation(*, meta_info: dict) -> bool:
    """Return one rank-synchronous lifecycle-structural control decision."""

    key = "structural_gradient_global_active"
    if key not in meta_info:
        raise RuntimeError(
            "structural gradient guard requires the pre-dispatch global "
            "nonzero-structural flag"
        )
    value = meta_info[key]
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            raise RuntimeError("structural global activation flag must be scalar")
        value = bool(value.item())
    return bool(value)


def _global_tensor_has_nonzero(value: torch.Tensor) -> bool:
    """Return a rank-synchronous nonzero decision for sparse actor work.

    FSDP ranks must execute the same forward/backward schedule.  A local
    ``count_nonzero`` is therefore insufficient: one rank may have structural
    credit in a micro-batch while another does not.  The MAX reduction makes
    every rank retain that micro-batch whenever any rank needs it, while
    allowing an exactly-zero micro-batch on every rank to skip an otherwise
    expensive model pass without changing the resulting gradient.
    """

    local_active = bool(torch.count_nonzero(value.detach()).item())
    if not (
        torch.distributed.is_available()
        and torch.distributed.is_initialized()
    ):
        return local_active
    active = torch.tensor(
        int(local_active),
        device=get_device_id(),
        dtype=torch.int32,
    )
    torch.distributed.all_reduce(
        active, op=torch.distributed.ReduceOp.MAX
    )
    return bool(active.item())


def _global_flag_any(value: bool) -> bool:
    """Synchronize a boolean OR without allowing rank-local guard choices."""

    if not (
        torch.distributed.is_available()
        and torch.distributed.is_initialized()
    ):
        return bool(value)
    active = torch.tensor(
        int(bool(value)),
        device=get_device_id(),
        dtype=torch.int32,
    )
    torch.distributed.all_reduce(
        active, op=torch.distributed.ReduceOp.MAX
    )
    return bool(active.item())


def _frontier_guard_tensor_keys(
    *, enabled: bool, objective_mode: str
) -> list[str]:
    """Return only the actor fields required by the active guard mode.

    ``DataProto.select(..., strict=False)`` is used for the first mini-batch
    split, but the multimodal micro-batch split is intentionally strict.  Do
    not carry disabled or mode-specific fields into that second selection.
    """

    if not enabled:
        return []
    keys = [
        "frontier_guard_reference_mask",
        "frontier_guard_intervention_mask",
    ]
    if str(objective_mode).lower() == "capability_balanced":
        keys.extend(
            [
                "frontier_guard_loss_coefficient",
                "frontier_guard_length_bin",
            ]
        )
    return keys


class DataParallelPPOActor(BasePPOActor):
    def __init__(self, config, actor_module: nn.Module, actor_optimizer: torch.optim.Optimizer = None):
        """When optimizer is None, it is Reference Policy"""
        super().__init__(config)
        self.actor_module = actor_module
        self.actor_optimizer = actor_optimizer

        self.use_remove_padding = self.config.get("use_remove_padding", False)
        if self.use_remove_padding and unpad_input is None:
            raise ImportError(
                "FlashAttention is required when actor.use_remove_padding=true. "
                "Install flash-attn or disable remove-padding."
            )
        if torch.distributed.get_rank() == 0:
            print(f"Actor use_remove_padding={self.use_remove_padding}")
        self.use_fused_kernels = self.config.get("use_fused_kernels", False)
        if torch.distributed.get_rank() == 0:
            print(f"Actor use_fused_kernels={self.use_fused_kernels}")

        self.ulysses_sequence_parallel_size = self.config.ulysses_sequence_parallel_size
        self.use_ulysses_sp = self.ulysses_sequence_parallel_size > 1

        if self.config.entropy_from_logits_with_chunking:
            entropy_from_logits = verl_F.entropy_from_logits_with_chunking
        else:
            entropy_from_logits = verl_F.entropy_from_logits

        self.compute_entropy_from_logits = (
            torch.compile(entropy_from_logits, dynamic=True)
            if self.config.get("use_torch_compile", True)  #  use torch compile by default
            else entropy_from_logits
        )
        self.device_name = get_device_name()

    def _forward_micro_batch(
        self, micro_batch, temperature, calculate_entropy=False
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            entropy: # (bs, response_len)
            log_probs: # (bs, response_len)
        """
        response_length = micro_batch["responses"].size(-1)
        multi_modal_inputs = {}
        if "multi_modal_inputs" in micro_batch.keys():
            if "image_bound" in micro_batch["multi_modal_inputs"][0]:  # minicpm-o logic
                for key in micro_batch["multi_modal_inputs"][0].keys():
                    multi_modal_inputs[key] = [inputs[key] for inputs in micro_batch["multi_modal_inputs"]]
            else:
                for key in micro_batch["multi_modal_inputs"][0].keys():
                    multi_modal_inputs[key] = torch.cat(
                        [inputs[key] for inputs in micro_batch["multi_modal_inputs"]], dim=0
                    )

        with torch.autocast(device_type=self.device_name, dtype=torch.bfloat16):
            input_ids = micro_batch["input_ids"]
            batch_size, seqlen = input_ids.shape
            attention_mask = micro_batch["attention_mask"]
            position_ids = micro_batch["position_ids"]
            entropy = None
            if position_ids.dim() == 3:  # qwen2vl mrope
                position_ids = position_ids.transpose(0, 1)  # (bsz, 3, seqlen) -> (3, bsz, seqlen)

            if self.use_remove_padding:
                input_ids_rmpad, indices, cu_seqlens, *_ = unpad_input(
                    input_ids.unsqueeze(-1), attention_mask
                )  # input_ids_rmpad (total_nnz, ...)
                input_ids_rmpad = input_ids_rmpad.transpose(0, 1)  # (1, total_nnz)

                # unpad the position_ids to align the rotary
                if position_ids.dim() == 3:
                    position_ids_rmpad = (
                        index_first_axis(rearrange(position_ids, "c b s ... -> (b s) c ..."), indices)
                        .transpose(0, 1)
                        .unsqueeze(1)
                    )  # (3, bsz, seqlen) -> (3, 1, bsz * seqlen)
                else:
                    position_ids_rmpad = index_first_axis(
                        rearrange(position_ids.unsqueeze(-1), "b s ... -> (b s) ..."), indices
                    ).transpose(0, 1)

                if "image_bound" in multi_modal_inputs:
                    from verl.utils.dataset.vision_utils import process_multi_modal_inputs_for_minicpmo

                    multi_modal_inputs = process_multi_modal_inputs_for_minicpmo(
                        input_ids, attention_mask, position_ids, cu_seqlens, multi_modal_inputs
                    )

                # for compute the log_prob
                input_ids_rmpad_rolled = torch.roll(input_ids_rmpad, shifts=-1, dims=1)  # (1, total_nnz)

                # pad and slice the inputs if sp > 1
                if self.use_ulysses_sp:
                    is_vlm_model = "multi_modal_inputs" in micro_batch.keys()
                    if is_vlm_model:
                        # vlm model's inputs will be sliced after embedding
                        input_ids_rmpad, position_ids_rmpad, pad_size = ulysses_pad(
                            input_ids_rmpad,
                            position_ids_rmpad=position_ids_rmpad,
                            sp_size=self.ulysses_sequence_parallel_size,
                        )
                    else:
                        input_ids_rmpad, position_ids_rmpad, pad_size = ulysses_pad_and_slice_inputs(
                            input_ids_rmpad,
                            position_ids_rmpad=position_ids_rmpad,
                            sp_size=self.ulysses_sequence_parallel_size,
                        )
                    input_ids_rmpad_rolled, _, _ = ulysses_pad_and_slice_inputs(
                        input_ids_rmpad_rolled,
                        position_ids_rmpad=None,
                        sp_size=self.ulysses_sequence_parallel_size,
                    )

                input_ids_rmpad_rolled = input_ids_rmpad_rolled.squeeze(0)  # ((total_nnz / sp) + pad)

                # only pass input_ids and position_ids to enable flash_attn_varlen
                extra_args = {}
                if self.use_fused_kernels:
                    extra_args["temperature"] = temperature
                    extra_args["return_dict"] = True

                output = self.actor_module(
                    input_ids=input_ids_rmpad,
                    attention_mask=None,
                    position_ids=position_ids_rmpad,
                    **multi_modal_inputs,
                    use_cache=False,
                    **extra_args,
                )  # prevent model thinks we are generating

                if self.use_fused_kernels:
                    log_probs = output.log_probs.squeeze(0)  # (total_nnz,)
                    entropy_rmpad = output.entropy.squeeze(0)  # (total_nnz,)

                else:
                    logits_rmpad = output.logits.squeeze(0)  # (total_nnz, vocab_size)
                    logits_rmpad.div_(temperature)

                    # if use_sp: ((total_nnz / sp) + pad) ; if not use_sp: (batch, seqlen)
                    inplace_backward = True
                    if calculate_entropy:
                        inplace_backward = False
                    log_probs = logprobs_from_logits(
                        logits=logits_rmpad,
                        labels=input_ids_rmpad_rolled,
                        inplace_backward=inplace_backward,
                    )

                    # compute entropy
                    if calculate_entropy:
                        if not self.config.entropy_checkpointing:
                            entropy_rmpad = self.compute_entropy_from_logits(logits_rmpad)  # ((total_nnz / sp) + pad)
                        else:
                            entropy_rmpad = torch.utils.checkpoint.checkpoint(
                                self.compute_entropy_from_logits, logits_rmpad
                            )

                # gather log_prob if sp > 1
                if self.use_ulysses_sp:
                    # gather and unpad for the ulysses sp
                    log_probs = gather_outpus_and_unpad(
                        log_probs,
                        gather_dim=0,
                        unpad_dim=0,
                        padding_size=pad_size,
                    )
                    if calculate_entropy:
                        entropy_rmpad = gather_outpus_and_unpad(
                            entropy_rmpad,
                            gather_dim=0,
                            unpad_dim=0,
                            padding_size=pad_size,
                        )
                # pad back to (bsz, seqlen)
                if calculate_entropy:
                    full_entropy = pad_input(
                        hidden_states=entropy_rmpad.unsqueeze(-1),
                        indices=indices,
                        batch=batch_size,
                        seqlen=seqlen,
                    )
                full_log_probs = pad_input(
                    hidden_states=log_probs.unsqueeze(-1),
                    indices=indices,
                    batch=batch_size,
                    seqlen=seqlen,
                )

                # only return response part:
                if calculate_entropy:
                    entropy = full_entropy.squeeze(-1)[:, -response_length - 1 : -1]  # (bsz, response_length)
                log_probs = full_log_probs.squeeze(-1)[:, -response_length - 1 : -1]  # (bsz, response_length)

            else:  # not using rmpad and no ulysses sp
                extra_args = {}
                if self.use_fused_kernels:
                    extra_args["temperature"] = temperature
                    extra_args["return_dict"] = True

                output = self.actor_module(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    **multi_modal_inputs,
                    use_cache=False,
                    **extra_args,
                )  # prevent model thinks we are generating

                if self.use_fused_kernels:
                    log_probs = output.log_probs[:, -response_length - 1 : -1]
                    entropy = output.entropy[:, -response_length - 1 : -1]  # (bsz, response_length)

                else:
                    logits = output.logits

                    logits.div_(temperature)
                    logits = logits[:, -response_length - 1 : -1, :]  # (bsz, response_length, vocab_size)
                    log_probs = logprobs_from_logits(logits, micro_batch["responses"])
                    if calculate_entropy:
                        entropy = verl_F.entropy_from_logits(logits)  # (bsz, response_length)

            return entropy, log_probs

    def _optimizer_step(self):
        assert self.config.grad_clip is not None

        if isinstance(self.actor_module, FSDP):
            grad_norm = self.actor_module.clip_grad_norm_(max_norm=self.config.grad_clip)
        elif isinstance(self.actor_module, FSDPModule):
            grad_norm = fsdp2_clip_grad_norm_(self.actor_module.parameters(), max_norm=self.config.grad_clip)
        else:
            grad_norm = torch.nn.utils.clip_grad_norm_(self.actor_module.parameters(), max_norm=self.config.grad_clip)

        # if grad_norm is not finite, skip the update
        if not torch.isfinite(grad_norm):
            print(f"WARN: rank {torch.distributed.get_rank()} grad_norm is not finite: {grad_norm}")
            self.actor_optimizer.zero_grad()
        else:
            self.actor_optimizer.step()
        return grad_norm

    @staticmethod
    def _local_grad_tensor(gradient: torch.Tensor) -> torch.Tensor:
        """Return the local shard without materializing a full FSDP tensor."""

        to_local = getattr(gradient, "to_local", None)
        return to_local() if callable(to_local) else gradient

    @staticmethod
    def _ract_gradient_bucket(parameter_name: str) -> str:
        match = re.search(r"(?:^|\.)layers\.(\d+)(?:\.|$)", parameter_name)
        if match:
            return f"layer_{int(match.group(1)):02d}"
        lowered = parameter_name.lower()
        if "visual" in lowered or "vision" in lowered:
            return "vision"
        if "embed" in lowered or "lm_head" in lowered:
            return "embedding_head"
        return "other"

    def _snapshot_local_gradients(
        self, *, snapshot_device: str = "cpu"
    ) -> dict[str, torch.Tensor]:
        """Clone local FSDP gradient shards without gathering full weights.

        CPU snapshots keep the second exact backward from retaining an extra
        model-sized gradient shard on GPU.  Each shard is streamed back only
        while its conflict statistics and repaired gradient are computed.
        """

        snapshot_device = str(snapshot_device).lower()
        if snapshot_device not in {"cpu", "cuda"}:
            raise ValueError(
                "gradient snapshot_device must be cpu or cuda"
            )

        snapshot = {}
        for name, parameter in self.actor_module.named_parameters():
            if parameter.grad is None:
                continue
            local_gradient = self._local_grad_tensor(parameter.grad).detach()
            if snapshot_device == "cpu":
                snapshot[name] = local_gradient.to(
                    device="cpu", copy=True, non_blocking=False
                )
            else:
                snapshot[name] = local_gradient.clone()
        return snapshot

    def _backward_route_bottleneck_component(
        self,
        *,
        micro_batches,
        temperature: float,
        cvar_fraction: float,
        closed_loop_max_gain_nats: float,
    ) -> dict[str, float]:
        """Backpropagate critical-route drift after the GRPO graph is freed.

        The loss unit is an environment action chunk, not an individual BPE
        token.  We average token log-probability drift within each selected
        chunk and apply CVaR only across those causal bottlenecks.  This avoids
        both long-response token-count bias and cancellation by stable turns.
        """

        if not 0.0 < float(cvar_fraction) <= 1.0:
            raise ValueError("route bottleneck cvar_fraction must be in (0, 1]")
        if float(closed_loop_max_gain_nats) < 0.0:
            raise ValueError(
                "route bottleneck closed_loop_max_gain_nats must be non-negative"
            )
        active_forwards = 0
        selected_chunks = 0
        selected_tokens = 0
        tail_chunks = 0
        ref_sum = 0.0
        current_sum = 0.0
        drift_sum = 0.0
        violation_sum = 0.0
        lambda_sum = 0.0
        loss_sum = 0.0
        closed_loop_risk_sum = 0.0
        effective_margin_sum = 0.0
        anchor_id = -1

        for item in micro_batches:
            if isinstance(item, DataProto):
                micro = {
                    **item.batch.to(get_device_id()),
                    **item.non_tensor_batch,
                }
            elif isinstance(item, dict):
                micro = dict(item)
                for key, value in micro.items():
                    if isinstance(value, torch.Tensor):
                        micro[key] = value.to(get_device_id())
                    elif key in {
                        "multi_modal_inputs",
                        "pac_anchor_multi_modal_inputs",
                    } and value is not None:
                        converted = []
                        for item_dict in value:
                            if item_dict is None:
                                converted.append(None)
                            else:
                                converted.append(
                                    {
                                        inner_key: (
                                            inner_value.to(get_device_id())
                                            if isinstance(inner_value, torch.Tensor)
                                            else inner_value
                                        )
                                        for inner_key, inner_value in item_dict.items()
                                    }
                                )
                        micro[key] = converted
            else:
                raise TypeError(
                    "unsupported route-bottleneck micro-batch type: "
                    f"{type(item)!r}"
                )

            present = micro["pac_anchor_present"].reshape(-1).to(torch.bool)
            present_count = int(present.sum().item())
            if present_count == 0:
                continue
            if present_count != 1:
                raise RuntimeError(
                    "route-bottleneck micro-batch requires exactly one active "
                    f"anchor, observed={present_count}"
                )
            active_row = int(
                torch.nonzero(present, as_tuple=False)[0].item()
            )
            anchor_mm = micro["pac_anchor_multi_modal_inputs"][active_row]
            if anchor_mm is None:
                raise RuntimeError(
                    "active route-bottleneck anchor has no multimodal context"
                )
            anchor_micro_batch = {
                "input_ids": micro["pac_anchor_input_ids"][
                    active_row : active_row + 1
                ],
                "attention_mask": micro["pac_anchor_attention_mask"][
                    active_row : active_row + 1
                ],
                "position_ids": micro["pac_anchor_position_ids"][
                    active_row : active_row + 1
                ],
                "responses": micro["pac_anchor_responses"][
                    active_row : active_row + 1
                ],
                "multi_modal_inputs": [anchor_mm],
            }
            _, current_log_prob = self._forward_micro_batch(
                micro_batch=anchor_micro_batch,
                temperature=temperature,
                calculate_entropy=False,
            )
            ref_log_prob = micro["pac_anchor_ref_log_probs"][
                active_row : active_row + 1
            ].to(current_log_prob.dtype)
            chunk_ids = micro["pac_anchor_chunk_ids"][active_row].to(
                device=current_log_prob.device, dtype=torch.int64
            )
            unique_chunks = torch.unique(chunk_ids[chunk_ids >= 0], sorted=True)
            if int(unique_chunks.numel()) <= 0:
                raise RuntimeError(
                    "active route-bottleneck anchor has no selected action chunk"
                )
            chunk_drifts = []
            chunk_refs = []
            chunk_currents = []
            for chunk_id in unique_chunks:
                chunk_mask = (chunk_ids == chunk_id).unsqueeze(0)
                chunk_tokens = chunk_mask.sum()
                if int(chunk_tokens.item()) <= 0:
                    continue
                chunk_ref = ref_log_prob[chunk_mask].mean()
                chunk_current = current_log_prob[chunk_mask].mean()
                chunk_refs.append(chunk_ref)
                chunk_currents.append(chunk_current)
                chunk_drifts.append(chunk_ref - chunk_current)
                selected_tokens += int(chunk_tokens.item())
            if not chunk_drifts:
                raise RuntimeError(
                    "route-bottleneck chunk map produced no protected tokens"
                )
            chunk_drift_tensor = torch.stack(chunk_drifts)
            current_tail_chunks = max(
                1,
                int(math.ceil(float(cvar_fraction) * len(chunk_drifts))),
            )
            route_drift = torch.topk(
                chunk_drift_tensor,
                k=current_tail_chunks,
                largest=True,
            ).values.mean()
            margin = micro["pac_anchor_margin"][active_row].reshape(-1)[0].to(
                current_log_prob.dtype
            )
            dual_lambda = micro["pac_anchor_lambda"][active_row].reshape(-1)[0].to(
                current_log_prob.dtype
            )
            closed_loop_risk = micro["pac_anchor_closed_loop_risk"][
                active_row
            ].reshape(-1)[0].to(current_log_prob.dtype).clamp(0.0, 1.0)
            # Teacher forcing can look healthy even after sampled execution
            # becomes unreliable. Interpolate from the ordinary tolerated
            # drift at risk=0 to a bounded positive safe-action gain at
            # risk=1. The exact projection below remains the safety boundary.
            effective_margin = _closed_loop_effective_margin(
                margin=margin,
                risk=closed_loop_risk,
                max_gain_nats=closed_loop_max_gain_nats,
            )
            violation = torch.relu(route_drift - effective_margin)
            # Backward the unweighted constraint.  Its exact gradient is
            # compared with the already-snapshotted GRPO gradient before the
            # dual term is added, so conflict detection is not distorted by
            # the current lambda value.
            violation.backward()

            active_forwards += 1
            selected_chunks += len(chunk_drifts)
            tail_chunks += current_tail_chunks
            ref_sum += float(torch.stack(chunk_refs).mean().detach().item())
            current_sum += float(
                torch.stack(chunk_currents).mean().detach().item()
            )
            drift_sum += float(route_drift.detach().item())
            violation_sum += float(violation.detach().item())
            lambda_sum += float(dual_lambda.detach().item())
            loss_sum += float((dual_lambda * violation).detach().item())
            closed_loop_risk_sum += float(closed_loop_risk.detach().item())
            effective_margin_sum += float(effective_margin.detach().item())
            anchor_id = int(
                micro["pac_anchor_id"][active_row].reshape(-1)[0].item()
            )

        if active_forwards <= 0:
            raise RuntimeError(
                "route-bottleneck gradient path was enabled without an active anchor"
            )
        if active_forwards != 1:
            raise RuntimeError(
                "each PPO mini-batch must evaluate exactly one rank-synchronous "
                f"route anchor, observed={active_forwards}"
            )
        scale = 1.0 / float(active_forwards)
        return {
            "actor/pac_anchor_id": float(anchor_id),
            "actor/pac_anchor_tokens": float(selected_tokens),
            "actor/pac_anchor_tail_tokens": float(tail_chunks),
            "actor/pac_anchor_ref_logp": ref_sum * scale,
            "actor/pac_anchor_current_logp": current_sum * scale,
            "actor/pac_anchor_drift": drift_sum * scale,
            "actor/pac_anchor_violation": violation_sum * scale,
            "actor/pac_anchor_lambda": lambda_sum * scale,
            "actor/pac_anchor_loss": loss_sum * scale,
            "actor/pac_route_closed_loop_risk": closed_loop_risk_sum * scale,
            "actor/pac_route_effective_margin": effective_margin_sum * scale,
            "actor/pac_route_closed_loop_max_gain_nats": float(
                closed_loop_max_gain_nats
            ),
            "actor/pac_route_active_forwards": float(active_forwards),
            "actor/pac_route_critical_chunks": float(selected_chunks),
            "actor/pac_route_cvar_chunks": float(tail_chunks),
        }

    def _restore_or_project_route_gradients(
        self,
        *,
        main_gradients: dict[str, torch.Tensor],
        dual_lambda: float,
        mode: str,
        global_step: int,
        apply_after_step: int,
        epsilon: float,
        min_retention_norm: float,
        max_correction_ratio: float,
        max_dual_update_ratio: float,
        log_per_block: bool,
    ) -> dict[str, float]:
        """Apply a first-order no-regression constraint to the GRPO step.

        For a conflicting update, ``g_main + alpha*g_ret`` is the minimum
        correction whose dot product with the retention gradient is zero.
        The adaptive dual term is then added.  If that exact correction would
        exceed the configured trust ratio, the acquisition gradient is
        dropped for this optimizer step and only the safe retention direction
        remains; an unsafe clipped projection is never applied silently.
        """

        if mode not in {"diagnostic", "project"}:
            raise ValueError("route gradient mode must be diagnostic or project")
        if float(max_dual_update_ratio) < 0.0:
            raise ValueError("route max_dual_update_ratio must be non-negative")
        device = None
        stream_elements = 1_048_576
        bucket_stats: dict[str, torch.Tensor] = {}
        retention_gradients: dict[str, torch.Tensor] = {}
        for name, parameter in self.actor_module.named_parameters():
            main = main_gradients.get(name)
            if main is None:
                continue
            if parameter.grad is None:
                raise RuntimeError(
                    f"route retention backward produced no gradient for {name!r}"
                )
            retention = self._local_grad_tensor(parameter.grad)
            if tuple(retention.shape) != tuple(main.shape):
                raise RuntimeError(
                    f"route gradient shard shape changed for {name!r}"
                )
            retention_gradients[name] = retention
            if device is None:
                device = retention.device
            # Do not materialize model-sized FP32 copies of both gradients on
            # GPU.  Stream host snapshot shards back in bounded chunks and
            # immediately reduce each chunk to three scalars.
            values = torch.zeros(3, device=device, dtype=torch.float64)
            main_flat = main.detach().reshape(-1)
            retention_flat = retention.detach().reshape(-1)
            for start in range(0, int(main_flat.numel()), stream_elements):
                end = min(start + stream_elements, int(main_flat.numel()))
                main_chunk = main_flat[start:end].to(
                    device=retention.device,
                    dtype=torch.float32,
                    non_blocking=False,
                )
                retention_chunk = retention_flat[start:end].to(
                    dtype=torch.float32
                )
                values.add_(
                    torch.stack(
                        (
                            torch.sum(main_chunk * retention_chunk),
                            torch.sum(main_chunk.square()),
                            torch.sum(retention_chunk.square()),
                        )
                    ).to(dtype=torch.float64)
                )
                del main_chunk, retention_chunk
            bucket = self._ract_gradient_bucket(name)
            if bucket not in bucket_stats:
                bucket_stats[bucket] = torch.zeros(
                    3, device=device, dtype=torch.float64
                )
            bucket_stats[bucket].add_(values)

        if not bucket_stats:
            raise RuntimeError("route gradient repair found no trainable gradients")
        bucket_names = sorted(bucket_stats)
        packed = torch.stack([bucket_stats[name] for name in bucket_names])
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.all_reduce(packed, op=torch.distributed.ReduceOp.SUM)
        dot, main_sq, retention_sq = [
            float(value.item()) for value in packed.sum(dim=0)
        ]
        main_norm = math.sqrt(max(main_sq, 0.0))
        retention_norm = math.sqrt(max(retention_sq, 0.0))
        cosine = (
            dot / max(main_norm * retention_norm, float(epsilon))
            if main_norm > 0.0 and retention_norm > 0.0
            else 0.0
        )
        raw_alpha = max(0.0, -dot / max(retention_sq, float(epsilon)))
        correction_ratio = (
            raw_alpha * retention_norm / max(main_norm, float(epsilon))
            if main_norm > 0.0
            else 0.0
        )
        finite = all(
            math.isfinite(value)
            for value in (
                dot,
                main_sq,
                retention_sq,
                cosine,
                raw_alpha,
                correction_ratio,
                dual_lambda,
            )
        )
        control_active = bool(
            mode == "project"
            and int(global_step) >= int(apply_after_step)
            and retention_norm >= float(min_retention_norm)
            and finite
        )
        conflict = bool(dot < 0.0)
        should_project = bool(
            control_active
            and conflict
            and correction_ratio <= float(max_correction_ratio)
        )
        should_fallback = bool(
            control_active
            and conflict
            and correction_ratio > float(max_correction_ratio)
        )
        effective_dual_coefficient = float(dual_lambda)
        if main_norm > 0.0 and retention_norm > 0.0:
            effective_dual_coefficient = min(
                effective_dual_coefficient,
                float(max_dual_update_ratio)
                * main_norm
                / max(retention_norm, float(epsilon)),
            )
        dual_update_ratio = (
            effective_dual_coefficient
            * retention_norm
            / max(main_norm, float(epsilon))
            if main_norm > 0.0
            else 0.0
        )
        if not control_active:
            retention_coefficient = 0.0
        elif should_project:
            retention_coefficient = raw_alpha + effective_dual_coefficient
        elif should_fallback:
            retention_coefficient = effective_dual_coefficient
        else:
            retention_coefficient = effective_dual_coefficient

        for name, parameter in self.actor_module.named_parameters():
            main = main_gradients.get(name)
            if main is None:
                continue
            retention = retention_gradients[name]
            if should_fallback:
                retention.mul_(retention_coefficient)
            else:
                retention_flat = retention.reshape(-1)
                main_flat = main.reshape(-1)
                if control_active:
                    retention_flat.mul_(retention_coefficient)
                for start in range(
                    0, int(main_flat.numel()), stream_elements
                ):
                    end = min(
                        start + stream_elements, int(main_flat.numel())
                    )
                    main_chunk = main_flat[start:end].to(
                        device=retention.device,
                        dtype=retention.dtype,
                        non_blocking=False,
                    )
                    if control_active:
                        retention_flat[start:end].add_(main_chunk)
                    else:
                        retention_flat[start:end].copy_(main_chunk)
                    del main_chunk

        if should_fallback:
            post_dot = effective_dual_coefficient * retention_sq
            final_sq = effective_dual_coefficient**2 * retention_sq
        else:
            post_dot = dot + retention_coefficient * retention_sq
            final_sq = (
                main_sq
                + 2.0 * retention_coefficient * dot
                + retention_coefficient * retention_coefficient * retention_sq
            )
        metrics = {
            "actor/pac_route_grad_main_norm": main_norm,
            "actor/pac_route_grad_retention_norm": retention_norm,
            "actor/pac_route_grad_dot": dot,
            "actor/pac_route_grad_cosine": cosine,
            "actor/pac_route_grad_conflict": float(conflict),
            "actor/pac_route_grad_raw_alpha": raw_alpha,
            "actor/pac_route_grad_correction_ratio": correction_ratio,
            "actor/pac_route_grad_projection_applied": float(should_project),
            "actor/pac_route_grad_reference_fallback": float(should_fallback),
            "actor/pac_route_grad_dual_lambda_raw": float(dual_lambda),
            "actor/pac_route_grad_dual_coefficient": effective_dual_coefficient,
            "actor/pac_route_grad_dual_update_ratio": dual_update_ratio,
            "actor/pac_route_grad_retention_coefficient": retention_coefficient,
            "actor/pac_route_grad_post_margin": post_dot,
            "actor/pac_route_grad_final_norm": math.sqrt(max(final_sq, 0.0)),
            "actor/pac_route_grad_finite": float(finite),
            "actor/pac_route_grad_control_active": float(control_active),
        }
        if log_per_block:
            for bucket_index, bucket in enumerate(bucket_names):
                bucket_dot, bucket_main_sq, bucket_retention_sq = [
                    float(value.item()) for value in packed[bucket_index]
                ]
                bucket_denom = math.sqrt(
                    max(bucket_main_sq * bucket_retention_sq, 0.0)
                )
                metrics[f"actor/pac_route_grad_{bucket}_cosine"] = (
                    bucket_dot / max(bucket_denom, float(epsilon))
                    if bucket_denom > 0.0
                    else 0.0
                )
                metrics[f"actor/pac_route_grad_{bucket}_main_norm"] = math.sqrt(
                    max(bucket_main_sq, 0.0)
                )
                metrics[
                    f"actor/pac_route_grad_{bucket}_retention_norm"
                ] = math.sqrt(max(bucket_retention_sq, 0.0))
        return metrics

    def _backward_ract_cf_component(
        self,
        *,
        micro_batches,
        temperature: float,
        multi_turn: bool,
    ) -> dict[str, float]:
        """Accumulate the exact CF contribution to the ordinary PPO gradient.

        The ordinary update averages per-micro-batch token means.  Therefore a
        component token mean is multiplied by ``n_component / n_all`` before
        gradient accumulation; prefix + CF then reconstructs the unchanged
        policy loss exactly.
        """

        clip_ratio = self.config.clip_ratio
        clip_ratio_low = (
            self.config.clip_ratio_low
            if self.config.clip_ratio_low is not None
            else clip_ratio
        )
        clip_ratio_high = (
            self.config.clip_ratio_high
            if self.config.clip_ratio_high is not None
            else clip_ratio
        )
        clip_ratio_c = self.config.get("clip_ratio_c", 3.0)
        cf_loss_sum = 0.0
        cf_tokens = 0.0
        total_tokens = 0.0

        for item in micro_batches:
            if isinstance(item, DataProto):
                micro = {**item.batch.to(get_device_id()), **item.non_tensor_batch}
            elif isinstance(item, dict):
                micro = dict(item)
                for key, value in micro.items():
                    if isinstance(value, torch.Tensor):
                        micro[key] = value.to(get_device_id())
                    elif key == "multi_modal_inputs" and value is not None:
                        micro[key] = [
                            {
                                inner_key: (
                                    inner_value.to(get_device_id())
                                    if isinstance(inner_value, torch.Tensor)
                                    else inner_value
                                )
                                for inner_key, inner_value in item_dict.items()
                            }
                            for item_dict in value
                        ]
            else:
                raise TypeError(f"unsupported RACT micro-batch type: {type(item)!r}")

            responses = micro["responses"]
            response_length = responses.size(1)
            action_or_attn_mask = (
                micro["action_mask"]
                if "action_mask" in micro
                else micro["attention_mask"]
            )
            response_mask = (
                micro["loss_mask"][:, -response_length:]
                if multi_turn
                else action_or_attn_mask[:, -response_length:]
            ).to(torch.float32)
            prefix_mask = micro["ract_prefix_mask"][:, -response_length:].to(
                response_mask.dtype
            )
            cf_mask = micro["ract_cf_mask"][:, -response_length:].to(
                response_mask.dtype
            )
            if torch.any(prefix_mask.bool() & cf_mask.bool()):
                raise RuntimeError("RACT gradient masks overlap")
            if not torch.equal(
                (prefix_mask.bool() | cf_mask.bool()), response_mask.bool()
            ):
                raise RuntimeError(
                    "RACT prefix/CF masks do not exactly partition policy tokens"
                )

            _, log_prob = self._forward_micro_batch(
                micro_batch=micro,
                temperature=temperature,
                calculate_entropy=False,
            )
            n_all = response_mask.sum()
            n_cf = cf_mask.sum()
            if int(n_cf.detach().item()) > 0:
                cf_loss, _, _, _ = compute_policy_loss(
                    old_log_prob=micro["old_log_probs"],
                    log_prob=log_prob,
                    advantages=micro["advantages"],
                    response_mask=cf_mask,
                    cliprange=clip_ratio,
                    cliprange_low=clip_ratio_low,
                    cliprange_high=clip_ratio_high,
                    clip_ratio_c=clip_ratio_c,
                    loss_agg_mode="token-mean",
                )
                cf_contribution = cf_loss * n_cf / n_all.clamp_min(1.0)
                cf_loss_sum += float(cf_contribution.detach().item())
            else:
                # Keep the FSDP backward/collective schedule identical across
                # ranks even when one rank has no counterfactual tokens.
                cf_contribution = log_prob.sum() * 0.0
            (cf_contribution / self.gradient_accumulation).backward()
            cf_tokens += float(n_cf.detach().item())
            total_tokens += float(n_all.detach().item())

        return {
            "actor/ract_grad_cf_contribution": cf_loss_sum,
            "actor/ract_grad_cf_tokens": cf_tokens,
            "actor/ract_grad_total_tokens": total_tokens,
        }

    def _restore_or_project_ract_gradients(
        self,
        *,
        total_gradients: dict[str, torch.Tensor],
        mode: str,
        global_step: int,
        apply_after_step: int,
        epsilon: float,
        min_cf_norm: float,
        max_correction_ratio: float,
        log_per_block: bool,
    ) -> dict[str, float]:
        """Measure prefix/CF conflict and optionally repair the prefix part."""

        first_total = next(iter(total_gradients.values()), None)
        if first_total is None:
            raise RuntimeError("RACT gradient repair received an empty snapshot")
        device = None
        bucket_stats: dict[str, torch.Tensor] = {}
        current_cf: dict[str, torch.Tensor] = {}
        for name, parameter in self.actor_module.named_parameters():
            total = total_gradients.get(name)
            if total is None:
                continue
            if parameter.grad is None:
                raise RuntimeError(
                    f"CF backward did not produce a gradient for {name!r}"
                )
            cf = self._local_grad_tensor(parameter.grad)
            if device is None:
                device = cf.device
            if tuple(cf.shape) != tuple(total.shape):
                raise RuntimeError(f"RACT gradient shard shape changed for {name!r}")
            current_cf[name] = cf
            total_f = total.detach().to(
                device=cf.device, dtype=torch.float32, non_blocking=False
            )
            cf_f = cf.detach().to(torch.float32)
            prefix_f = total_f - cf_f
            values = torch.stack(
                (
                    torch.sum(prefix_f * cf_f),
                    torch.sum(prefix_f.square()),
                    torch.sum(cf_f.square()),
                    torch.sum(total_f.square()),
                )
            ).to(device=device, dtype=torch.float64)
            bucket = self._ract_gradient_bucket(name)
            if bucket not in bucket_stats:
                bucket_stats[bucket] = torch.zeros(
                    4, device=device, dtype=torch.float64
                )
            bucket_stats[bucket].add_(values)

        if not bucket_stats:
            raise RuntimeError("RACT gradient repair found no trainable gradients")
        bucket_names = sorted(bucket_stats)
        packed = torch.stack([bucket_stats[name] for name in bucket_names])
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.all_reduce(packed, op=torch.distributed.ReduceOp.SUM)
        global_stats = packed.sum(dim=0)
        dot, prefix_sq, cf_sq, total_sq = [
            float(value.item()) for value in global_stats
        ]
        prefix_norm = math.sqrt(max(prefix_sq, 0.0))
        cf_norm = math.sqrt(max(cf_sq, 0.0))
        total_norm = math.sqrt(max(total_sq, 0.0))
        denom = max(prefix_norm * cf_norm, float(epsilon))
        cosine = dot / denom if prefix_norm > 0.0 and cf_norm > 0.0 else 0.0
        raw_alpha = max(0.0, -dot / max(cf_sq, float(epsilon)))
        max_alpha = (
            float(max_correction_ratio) * prefix_norm / max(cf_norm, float(epsilon))
            if cf_norm > 0.0
            else 0.0
        )
        alpha = min(raw_alpha, max_alpha)
        finite = all(
            math.isfinite(value)
            for value in (dot, prefix_sq, cf_sq, total_sq, cosine, alpha)
        )
        should_project = bool(
            mode == "project"
            and int(global_step) >= int(apply_after_step)
            and dot < 0.0
            and cf_norm >= float(min_cf_norm)
            and finite
            and alpha > 0.0
        )

        for name, parameter in self.actor_module.named_parameters():
            total = total_gradients.get(name)
            if total is None:
                continue
            cf = current_cf[name]
            total_local = total.to(
                device=cf.device, dtype=cf.dtype, non_blocking=False
            )
            if should_project:
                # g_final = g_total + alpha * g_cf, equivalent to projecting
                # only the conflicting component of g_prefix off g_cf.
                cf.mul_(alpha).add_(total_local)
            else:
                cf.copy_(total_local)

        projected_dot = dot + (alpha * cf_sq if should_project else 0.0)
        projected_sq = (
            total_sq + 2.0 * alpha * (dot + cf_sq) + alpha * alpha * cf_sq
            if should_project
            else total_sq
        )
        metrics = {
            "actor/ract_grad_prefix_norm": prefix_norm,
            "actor/ract_grad_cf_norm": cf_norm,
            "actor/ract_grad_total_norm": total_norm,
            "actor/ract_grad_dot": dot,
            "actor/ract_grad_cosine": cosine,
            "actor/ract_grad_conflict": float(dot < 0.0),
            "actor/ract_grad_raw_projection_alpha": raw_alpha,
            "actor/ract_grad_projection_alpha": alpha if should_project else 0.0,
            "actor/ract_grad_projection_applied": float(should_project),
            "actor/ract_grad_projected_prefix_cf_dot": projected_dot,
            "actor/ract_grad_projected_total_norm": math.sqrt(max(projected_sq, 0.0)),
            "actor/ract_grad_finite": float(finite),
        }
        if log_per_block:
            for bucket_index, bucket in enumerate(bucket_names):
                bucket_dot, bucket_pre_sq, bucket_cf_sq, _ = [
                    float(value.item()) for value in packed[bucket_index]
                ]
                bucket_denom = math.sqrt(max(bucket_pre_sq * bucket_cf_sq, 0.0))
                metrics[f"actor/ract_grad_{bucket}_cosine"] = (
                    bucket_dot / max(bucket_denom, float(epsilon))
                    if bucket_denom > 0.0
                    else 0.0
                )
                metrics[f"actor/ract_grad_{bucket}_prefix_norm"] = math.sqrt(
                    max(bucket_pre_sq, 0.0)
                )
                metrics[f"actor/ract_grad_{bucket}_cf_norm"] = math.sqrt(
                    max(bucket_cf_sq, 0.0)
                )
        return metrics

    def _backward_structural_component(
        self,
        *,
        micro_batches,
        temperature: float,
        multi_turn: bool,
    ) -> dict[str, float]:
        """Backward the exact lifecycle-structural PPO objective.

        The ordinary actor pass uses only the official task advantages (plus
        an optional historical Route-CVaR constraint).  This second sequential
        pass uses only ``structural_segment_advantages``.  Keeping the two
        objectives separate makes their parameter-gradient relationship exact
        even under PPO clipping.
        """

        clip_ratio = self.config.clip_ratio
        clip_ratio_low = (
            self.config.clip_ratio_low
            if self.config.clip_ratio_low is not None
            else clip_ratio
        )
        clip_ratio_high = (
            self.config.clip_ratio_high
            if self.config.clip_ratio_high is not None
            else clip_ratio
        )
        clip_ratio_c = self.config.get("clip_ratio_c", 3.0)
        structural_loss_sum = 0.0
        structural_tokens = 0.0
        active_micro_batches = 0
        skipped_micro_batches = 0

        for item in micro_batches:
            if isinstance(item, DataProto):
                structural_source = item.batch[
                    "structural_segment_advantages"
                ]
            elif isinstance(item, dict):
                structural_source = item[
                    "structural_segment_advantages"
                ]
            else:
                raise TypeError(
                    "unsupported structural-gradient micro-batch type: "
                    f"{type(item)!r}"
                )

            # A zero-advantage structural micro-batch contributes exactly a
            # zero gradient.  Skip its model pass only after a global MAX so
            # every FSDP rank follows the identical collective schedule.
            if not _global_tensor_has_nonzero(structural_source):
                skipped_micro_batches += 1
                continue
            active_micro_batches += 1

            if isinstance(item, DataProto):
                micro = {
                    **item.batch.to(get_device_id()),
                    **item.non_tensor_batch,
                }
            elif isinstance(item, dict):
                micro = dict(item)
                for key, value in micro.items():
                    if isinstance(value, torch.Tensor):
                        micro[key] = value.to(get_device_id())
                    elif key == "multi_modal_inputs" and value is not None:
                        micro[key] = [
                            {
                                inner_key: (
                                    inner_value.to(get_device_id())
                                    if isinstance(inner_value, torch.Tensor)
                                    else inner_value
                                )
                                for inner_key, inner_value in item_dict.items()
                            }
                            for item_dict in value
                        ]

            responses = micro["responses"]
            response_length = responses.size(1)
            action_or_attn_mask = (
                micro["action_mask"]
                if "action_mask" in micro
                else micro["attention_mask"]
            )
            response_mask = (
                micro["loss_mask"][:, -response_length:]
                if multi_turn
                else action_or_attn_mask[:, -response_length:]
            ).to(torch.float32)
            structural_advantages = micro[
                "structural_segment_advantages"
            ]
            if structural_advantages.shape != response_mask.shape:
                raise RuntimeError(
                    "structural advantage/actor mask shape mismatch in actor"
                )
            if "replay_prefix_mask" in micro:
                assert_no_replay_prefix_loss(
                    response_mask,
                    micro["replay_prefix_mask"][:, -response_length:],
                    context="structural gradient policy loss",
                )

            _, log_prob = self._forward_micro_batch(
                micro_batch=micro,
                temperature=temperature,
                calculate_entropy=False,
            )
            structural_loss, _, _, _ = compute_policy_loss(
                old_log_prob=micro["old_log_probs"],
                log_prob=log_prob,
                advantages=structural_advantages,
                response_mask=response_mask,
                cliprange=clip_ratio,
                cliprange_low=clip_ratio_low,
                cliprange_high=clip_ratio_high,
                clip_ratio_c=clip_ratio_c,
                loss_agg_mode="token-mean",
            )
            (structural_loss / self.gradient_accumulation).backward()
            structural_loss_sum += float(structural_loss.detach().item())
            structural_tokens += float(
                (
                    response_mask.bool()
                    & structural_advantages.ne(0)
                ).sum().detach().item()
            )

        return {
            "actor/structural_gradient_loss": (
                structural_loss_sum / max(1, len(micro_batches))
            ),
            "actor/structural_gradient_tokens": structural_tokens,
            "actor/structural_gradient_active_micro_batches": float(
                active_micro_batches
            ),
            "actor/structural_gradient_skipped_micro_batches": float(
                skipped_micro_batches
            ),
        }

    def _restore_or_project_structural_gradients(
        self,
        *,
        primary_gradients: dict[str, torch.Tensor],
        mode: str,
        epsilon: float,
        min_primary_norm: float,
        min_structural_norm: float,
        max_structural_norm_ratio: float,
        log_per_block: bool,
        task_evidence_reliability: float = 1.0,
        retention_constraint_active: bool = False,
        independent_structural_norm_limit: float = 1.0,
    ) -> dict[str, float]:
        """Compose task/retention and lifecycle-structural gradients.

        ``parameter.grad`` contains the lifecycle-structural gradient while
        ``primary_gradients`` is the exact official task gradient plus any
        active Route-CVaR loss. Historical ``project`` mode retains the strict
        primary-relative norm cap. ``evidence_adaptive`` instead bounds the
        auxiliary component by the optimizer's existing global trust radius
        and removes only the task-evidence-reliable fraction of an opposing
        component. A genuinely active retention violation restores the strict
        half-space constraint. The primary/retention vector is never altered.
        """

        if mode not in {"diagnostic", "project", "evidence_adaptive"}:
            raise ValueError(
                "structural gradient mode must be diagnostic, project, or "
                "evidence_adaptive"
            )
        if float(max_structural_norm_ratio) <= 0.0:
            raise ValueError(
                "structural max_structural_norm_ratio must be positive"
            )
        if not 0.0 <= float(task_evidence_reliability) <= 1.0:
            raise ValueError(
                "structural task_evidence_reliability must lie in [0, 1]"
            )
        if float(independent_structural_norm_limit) <= 0.0:
            raise ValueError(
                "structural independent norm limit must be positive"
            )
        device = None
        stream_elements = 1_048_576
        bucket_stats: dict[str, torch.Tensor] = {}
        structural_gradients: dict[str, torch.Tensor] = {}
        for name, parameter in self.actor_module.named_parameters():
            primary = primary_gradients.get(name)
            if primary is None:
                # A parameter without a trusted primary gradient is outside
                # the safety reference. Never allow an auxiliary-only update
                # to bypass the projection simply because it is absent from
                # the CPU snapshot.
                if parameter.grad is not None:
                    self._local_grad_tensor(parameter.grad).zero_()
                continue
            if parameter.grad is None:
                raise RuntimeError(
                    "structural backward produced no gradient for "
                    f"{name!r}"
                )
            structural = self._local_grad_tensor(parameter.grad)
            structural_gradients[name] = structural
            if device is None:
                device = structural.device
            values = torch.zeros(3, device=device, dtype=torch.float64)
            primary_flat = primary.detach().reshape(-1)
            structural_flat = structural.detach().reshape(-1)
            for start in range(0, int(primary_flat.numel()), stream_elements):
                end = min(start + stream_elements, int(primary_flat.numel()))
                primary_chunk = primary_flat[start:end].to(
                    device=structural.device,
                    dtype=torch.float32,
                    non_blocking=False,
                )
                structural_chunk = structural_flat[start:end].to(
                    dtype=torch.float32
                )
                values.add_(
                    torch.stack(
                        (
                            torch.sum(primary_chunk * structural_chunk),
                            torch.sum(primary_chunk.square()),
                            torch.sum(structural_chunk.square()),
                        )
                    ).to(dtype=torch.float64)
                )
                del primary_chunk, structural_chunk
            bucket = self._ract_gradient_bucket(name)
            if bucket not in bucket_stats:
                bucket_stats[bucket] = torch.zeros(
                    3, device=device, dtype=torch.float64
                )
            bucket_stats[bucket].add_(values)

        if not bucket_stats:
            raise RuntimeError(
                "structural gradient projection found no trainable gradients"
            )
        bucket_names = sorted(bucket_stats)
        packed = torch.stack([bucket_stats[name] for name in bucket_names])
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.all_reduce(
                packed, op=torch.distributed.ReduceOp.SUM
            )
        dot, primary_sq, structural_sq = [
            float(value.item()) for value in packed.sum(dim=0)
        ]
        primary_norm = math.sqrt(max(primary_sq, 0.0))
        structural_norm = math.sqrt(max(structural_sq, 0.0))
        cosine = (
            dot / max(primary_norm * structural_norm, float(epsilon))
            if primary_norm > 0.0 and structural_norm > 0.0
            else 0.0
        )
        if mode == "evidence_adaptive":
            # Do not make useful late structural credit vanish merely because
            # the success-only task gradient is locally zero. The actor's
            # existing global grad clip is an independent trust radius and is
            # applied once more to the final combined update before step().
            norm_scale = min(
                1.0,
                float(independent_structural_norm_limit)
                / max(structural_norm, float(epsilon)),
            )
        else:
            norm_scale = min(
                1.0,
                float(max_structural_norm_ratio)
                * primary_norm
                / max(structural_norm, float(epsilon)),
            )
        scaled_dot = dot * norm_scale
        full_projection_alpha = max(
            0.0,
            -scaled_dot / max(primary_sq, float(epsilon)),
        )
        projection_reliability = (
            1.0
            if bool(retention_constraint_active)
            else float(task_evidence_reliability)
        )
        projection_alpha = (
            full_projection_alpha * projection_reliability
            if mode == "evidence_adaptive"
            else full_projection_alpha
        )
        finite = all(
            math.isfinite(value)
            for value in (
                dot,
                primary_sq,
                structural_sq,
                cosine,
                norm_scale,
                full_projection_alpha,
                projection_alpha,
            )
        )
        primary_usable = bool(
            finite
            and primary_norm >= float(min_primary_norm)
        )
        structural_usable = bool(
            finite and structural_norm >= float(min_structural_norm)
        )
        usable = bool(primary_usable and structural_usable)
        should_project = bool(
            usable
            and mode in {"project", "evidence_adaptive"}
            and scaled_dot < 0.0
            and projection_alpha > 0.0
        )

        for name, parameter in self.actor_module.named_parameters():
            primary = primary_gradients.get(name)
            if primary is None:
                continue
            structural = structural_gradients[name]
            primary_local = primary.to(
                device=structural.device,
                dtype=structural.dtype,
                non_blocking=False,
            )
            if (
                not finite
                or not structural_usable
                or (
                    mode != "evidence_adaptive"
                    and not primary_usable
                )
                or (
                    mode == "evidence_adaptive"
                    and retention_constraint_active
                    and not primary_usable
                )
            ):
                structural.copy_(primary_local)
            else:
                structural.mul_(norm_scale)
                if should_project and primary_usable:
                    structural.add_(primary_local, alpha=projection_alpha)
                structural.add_(primary_local)

        post_structural_primary_dot = (
            scaled_dot
            + (
                projection_alpha * primary_sq
                if should_project and primary_usable
                else 0.0
            )
        )
        final_primary_dot = primary_sq + post_structural_primary_dot
        metrics = {
            "actor/structural_grad_primary_norm": primary_norm,
            "actor/structural_grad_structural_norm": structural_norm,
            "actor/structural_grad_dot": dot,
            "actor/structural_grad_cosine": cosine,
            "actor/structural_grad_conflict": float(dot < 0.0),
            "actor/structural_grad_norm_scale": norm_scale,
            "actor/structural_grad_independent_norm_limit": float(
                independent_structural_norm_limit
            ),
            "actor/structural_grad_task_evidence_reliability": float(
                task_evidence_reliability
            ),
            "actor/structural_grad_retention_constraint_active": float(
                retention_constraint_active
            ),
            "actor/structural_grad_projection_reliability": float(
                projection_reliability
            ),
            "actor/structural_grad_full_projection_alpha": float(
                full_projection_alpha
            ),
            "actor/structural_grad_projection_alpha": (
                projection_alpha if should_project else 0.0
            ),
            "actor/structural_grad_projection_applied": float(
                should_project
            ),
            "actor/structural_grad_usable": float(usable),
            "actor/structural_grad_primary_usable": float(primary_usable),
            "actor/structural_grad_structural_usable": float(
                structural_usable
            ),
            "actor/structural_grad_post_structural_primary_dot": (
                post_structural_primary_dot
            ),
            "actor/structural_grad_final_primary_dot": final_primary_dot,
            "actor/structural_grad_finite": float(finite),
        }
        if log_per_block:
            for bucket_index, bucket in enumerate(bucket_names):
                bucket_dot, bucket_primary_sq, bucket_structural_sq = [
                    float(value.item()) for value in packed[bucket_index]
                ]
                denom = math.sqrt(
                    max(bucket_primary_sq * bucket_structural_sq, 0.0)
                )
                metrics[f"actor/structural_grad_{bucket}_cosine"] = (
                    bucket_dot / max(denom, float(epsilon))
                    if denom > 0.0
                    else 0.0
                )
        return metrics

    def _backward_frontier_intervention_component(
        self,
        *,
        micro_batches,
        temperature: float,
        multi_turn: bool,
    ) -> dict[str, float]:
        """Accumulate the exact directed-intervention PPO contribution.

        The weighting reconstructs the ordinary token-mean update exactly:
        reference + intervention equals the unchanged policy gradient before
        any optional source-aware projection.
        """

        clip_ratio = self.config.clip_ratio
        clip_ratio_low = (
            self.config.clip_ratio_low
            if self.config.clip_ratio_low is not None
            else clip_ratio
        )
        clip_ratio_high = (
            self.config.clip_ratio_high
            if self.config.clip_ratio_high is not None
            else clip_ratio
        )
        clip_ratio_c = self.config.get("clip_ratio_c", 3.0)
        intervention_loss_sum = 0.0
        intervention_tokens = 0.0
        reference_tokens = 0.0

        for item in micro_batches:
            if isinstance(item, DataProto):
                micro = {
                    **item.batch.to(get_device_id()),
                    **item.non_tensor_batch,
                }
            elif isinstance(item, dict):
                micro = dict(item)
                for key, value in micro.items():
                    if isinstance(value, torch.Tensor):
                        micro[key] = value.to(get_device_id())
                    elif key == "multi_modal_inputs" and value is not None:
                        micro[key] = [
                            {
                                inner_key: (
                                    inner_value.to(get_device_id())
                                    if isinstance(inner_value, torch.Tensor)
                                    else inner_value
                                )
                                for inner_key, inner_value in item_dict.items()
                            }
                            for item_dict in value
                        ]
            else:
                raise TypeError(
                    "unsupported frontier-guard micro-batch type: "
                    f"{type(item)!r}"
                )

            responses = micro["responses"]
            response_length = responses.size(1)
            action_or_attn_mask = (
                micro["action_mask"]
                if "action_mask" in micro
                else micro["attention_mask"]
            )
            response_mask = (
                micro["loss_mask"][:, -response_length:]
                if multi_turn
                else action_or_attn_mask[:, -response_length:]
            ).to(torch.float32)
            reference_mask = micro["frontier_guard_reference_mask"][
                :, -response_length:
            ].to(response_mask.dtype)
            intervention_mask = micro[
                "frontier_guard_intervention_mask"
            ][:, -response_length:].to(response_mask.dtype)
            if torch.any(reference_mask.bool() & intervention_mask.bool()):
                raise RuntimeError("frontier gradient masks overlap in actor")
            if not torch.equal(
                (reference_mask.bool() | intervention_mask.bool()),
                response_mask.bool(),
            ):
                raise RuntimeError(
                    "frontier gradient masks do not partition actor tokens"
                )

            _, log_prob = self._forward_micro_batch(
                micro_batch=micro,
                temperature=temperature,
                calculate_entropy=False,
            )
            n_all = response_mask.sum()
            n_intervention = intervention_mask.sum()
            if int(n_intervention.detach().item()) > 0:
                intervention_loss, _, _, _ = compute_policy_loss(
                    old_log_prob=micro["old_log_probs"],
                    log_prob=log_prob,
                    advantages=micro["advantages"],
                    response_mask=intervention_mask,
                    cliprange=clip_ratio,
                    cliprange_low=clip_ratio_low,
                    cliprange_high=clip_ratio_high,
                    clip_ratio_c=clip_ratio_c,
                    loss_agg_mode="token-mean",
                )
                objective_mode = str(
                    self.config.get("frontier_gradient_guard", {}).get(
                        "objective_mode", "official"
                    )
                ).lower()
                if objective_mode == "capability_balanced":
                    coefficients = micro[
                        "frontier_guard_loss_coefficient"
                    ].reshape(-1)
                    if len(coefficients) != 1:
                        raise RuntimeError(
                            "capability-balanced intervention backward "
                            "requires one row per micro-batch"
                        )
                    dp_world_size = (
                        torch.distributed.get_world_size()
                        if torch.distributed.is_available()
                        and torch.distributed.is_initialized()
                        else 1
                    )
                    contribution = (
                        intervention_loss
                        * coefficients[0].to(intervention_loss.dtype)
                        * float(dp_world_size)
                        * float(self.gradient_accumulation)
                    )
                else:
                    contribution = (
                        intervention_loss
                        * n_intervention
                        / n_all.clamp_min(1.0)
                    )
                intervention_loss_sum += float(contribution.detach().item())
            else:
                # Preserve the FSDP backward/collective schedule when a local
                # rank contains no directed-intervention row.
                contribution = log_prob.sum() * 0.0
            (contribution / self.gradient_accumulation).backward()
            intervention_tokens += float(n_intervention.detach().item())
            reference_tokens += float(reference_mask.sum().detach().item())

        return {
            "actor/frontier_guard_intervention_contribution": (
                intervention_loss_sum
            ),
            "actor/frontier_guard_intervention_tokens": intervention_tokens,
            "actor/frontier_guard_reference_tokens": reference_tokens,
        }

    def _restore_or_project_frontier_gradients(
        self,
        *,
        total_gradients: dict[str, torch.Tensor],
        mode: str,
        global_step: int,
        apply_after_step: int,
        epsilon: float,
        min_reference_norm: float,
        min_intervention_norm: float,
        max_correction_ratio: float,
        log_per_block: bool,
    ) -> dict[str, float]:
        """Apply a trust-gated correction only for actual capability harm.

        A negative ``<g_cap, g_intervention>`` is merely source disagreement.
        Intervention is harmful only when the *proposed total update* also has
        ``<g_cap, g_total> < 0``.  Small corrections are projected to the
        boundary; a correction larger than the trust ratio falls back to the
        capability-reference gradient rather than applying a clipped, still
        unsafe intervention.
        """

        first_total = next(iter(total_gradients.values()), None)
        if first_total is None:
            raise RuntimeError(
                "frontier gradient guard received an empty gradient snapshot"
            )
        device = None
        bucket_stats: dict[str, torch.Tensor] = {}
        current_intervention: dict[str, torch.Tensor] = {}
        for name, parameter in self.actor_module.named_parameters():
            total = total_gradients.get(name)
            if total is None:
                continue
            if parameter.grad is None:
                raise RuntimeError(
                    "frontier intervention backward did not produce a gradient "
                    f"for {name!r}"
                )
            intervention = self._local_grad_tensor(parameter.grad)
            if device is None:
                device = intervention.device
            if tuple(intervention.shape) != tuple(total.shape):
                raise RuntimeError(
                    "frontier gradient shard shape changed for "
                    f"{name!r}"
                )
            current_intervention[name] = intervention
            total_f = total.detach().to(
                device=intervention.device,
                dtype=torch.float32,
                non_blocking=False,
            )
            intervention_f = intervention.detach().to(torch.float32)
            reference_f = total_f - intervention_f
            values = torch.stack(
                (
                    torch.sum(reference_f * intervention_f),
                    torch.sum(reference_f.square()),
                    torch.sum(intervention_f.square()),
                    torch.sum(total_f.square()),
                )
            ).to(device=device, dtype=torch.float64)
            bucket = self._ract_gradient_bucket(name)
            if bucket not in bucket_stats:
                bucket_stats[bucket] = torch.zeros(
                    4, device=device, dtype=torch.float64
                )
            bucket_stats[bucket].add_(values)

        if not bucket_stats:
            raise RuntimeError(
                "frontier gradient guard found no trainable gradients"
            )
        bucket_names = sorted(bucket_stats)
        packed = torch.stack([bucket_stats[name] for name in bucket_names])
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.all_reduce(
                packed, op=torch.distributed.ReduceOp.SUM
            )
        dot, reference_sq, intervention_sq, total_sq = [
            float(value.item()) for value in packed.sum(dim=0)
        ]
        reference_norm = math.sqrt(max(reference_sq, 0.0))
        intervention_norm = math.sqrt(max(intervention_sq, 0.0))
        total_norm = math.sqrt(max(total_sq, 0.0))
        cosine = (
            dot
            / max(reference_norm * intervention_norm, float(epsilon))
            if reference_norm > 0.0 and intervention_norm > 0.0
            else 0.0
        )
        total_reference_dot = reference_sq + dot
        raw_beta = max(
            0.0,
            -total_reference_dot / max(reference_sq, float(epsilon)),
        )
        correction_ratio = (
            raw_beta * reference_norm
            / max(intervention_norm, float(epsilon))
            if intervention_norm > 0.0
            else 0.0
        )
        finite = all(
            math.isfinite(value)
            for value in (
                dot,
                reference_sq,
                intervention_sq,
                total_sq,
                cosine,
                raw_beta,
                correction_ratio,
            )
        )
        actual_harm = bool(total_reference_dot < 0.0)
        should_project = bool(
            mode == "project"
            and int(global_step) >= int(apply_after_step)
            and actual_harm
            and reference_norm >= float(min_reference_norm)
            and intervention_norm >= float(min_intervention_norm)
            and finite
            and raw_beta > 0.0
            and correction_ratio <= float(max_correction_ratio)
        )
        should_fallback = bool(
            mode == "project"
            and int(global_step) >= int(apply_after_step)
            and actual_harm
            and reference_norm >= float(min_reference_norm)
            and intervention_norm >= float(min_intervention_norm)
            and finite
            and raw_beta > 0.0
            and correction_ratio > float(max_correction_ratio)
        )

        for name, parameter in self.actor_module.named_parameters():
            total = total_gradients.get(name)
            if total is None:
                continue
            intervention = current_intervention[name]
            total_local = total.to(
                device=intervention.device,
                dtype=intervention.dtype,
                non_blocking=False,
            )
            if should_project:
                # g_final = g_total + beta * (g_total - g_intervention)
                #         = g_reference + projected(g_intervention).
                intervention.mul_(-raw_beta).add_(
                    total_local, alpha=(1.0 + raw_beta)
                )
            elif should_fallback:
                intervention.mul_(-1.0).add_(total_local)
            else:
                intervention.copy_(total_local)

        projected_intervention_dot = (
            dot + raw_beta * reference_sq if should_project else dot
        )
        projected_sq = (
            total_sq
            + 2.0 * raw_beta * total_reference_dot
            + raw_beta * raw_beta * reference_sq
            if should_project
            else (reference_sq if should_fallback else total_sq)
        )
        post_capability_margin = (
            total_reference_dot + raw_beta * reference_sq
            if should_project
            else (reference_sq if should_fallback else total_reference_dot)
        )
        metrics = {
            "actor/frontier_guard_grad_reference_norm": reference_norm,
            "actor/frontier_guard_grad_intervention_norm": intervention_norm,
            "actor/frontier_guard_grad_total_norm": total_norm,
            "actor/frontier_guard_grad_dot": dot,
            "actor/frontier_guard_grad_cosine": cosine,
            "actor/frontier_guard_grad_conflict": float(dot < 0.0),
            "actor/frontier_guard_grad_capability_margin": total_reference_dot,
            "actor/frontier_guard_grad_actual_harm": float(actual_harm),
            "actor/frontier_guard_grad_raw_beta": raw_beta,
            "actor/frontier_guard_grad_beta": (
                raw_beta if should_project else 0.0
            ),
            "actor/frontier_guard_grad_correction_ratio": correction_ratio,
            "actor/frontier_guard_grad_trust_ratio": float(
                max_correction_ratio
            ),
            "actor/frontier_guard_grad_projection_applied": float(
                should_project
            ),
            "actor/frontier_guard_grad_reference_fallback": float(
                should_fallback
            ),
            "actor/frontier_guard_grad_post_capability_margin": (
                post_capability_margin
            ),
            "actor/frontier_guard_grad_projected_intervention_reference_dot": (
                projected_intervention_dot
            ),
            "actor/frontier_guard_grad_projected_total_norm": math.sqrt(
                max(projected_sq, 0.0)
            ),
            "actor/frontier_guard_grad_finite": float(finite),
        }
        if log_per_block:
            for bucket_index, bucket in enumerate(bucket_names):
                bucket_dot, bucket_ref_sq, bucket_int_sq, _ = [
                    float(value.item()) for value in packed[bucket_index]
                ]
                bucket_denom = math.sqrt(
                    max(bucket_ref_sq * bucket_int_sq, 0.0)
                )
                metrics[
                    f"actor/frontier_guard_grad_{bucket}_cosine"
                ] = (
                    bucket_dot / max(bucket_denom, float(epsilon))
                    if bucket_denom > 0.0
                    else 0.0
                )
                metrics[
                    f"actor/frontier_guard_grad_{bucket}_reference_norm"
                ] = math.sqrt(max(bucket_ref_sq, 0.0))
                metrics[
                    f"actor/frontier_guard_grad_{bucket}_intervention_norm"
                ] = math.sqrt(max(bucket_int_sq, 0.0))
        return metrics

    @GPUMemoryLogger(role="dp actor", logger=logger)
    def compute_log_prob(self, data: DataProto, calculate_entropy=False) -> torch.Tensor:
        """Compute the log probability of the responses given input_ids, attention_mask and position_ids

        Args:
            data (DataProto): a DataProto containing keys

                ``input_ids``: tensor of shape [batch_size, sequence_length]. torch.int64. Note that input_ids is the
                concatenation of prompt and response. Note that ``sequence_length = prompt_length + response_length``.

                ``attention_mask``: tensor of shape [batch_size, sequence_length]. torch.int64.

                ``position_ids``: tensor of shape [batch_size, sequence_length]. torch.int64.

                ``responses``:  tensor of shape [batch_size, response_length]. torch.int64.

        Returns:
            torch.Tensor: the log_prob tensor
        """
        # set to eval
        self.actor_module.eval()

        micro_batch_size = data.meta_info["micro_batch_size"]
        temperature = data.meta_info["temperature"]  # temperature must be in the data.meta_info to avoid silent error
        use_dynamic_bsz = data.meta_info["use_dynamic_bsz"]

        def _get_micro_batches(data: DataProto) -> Tuple[list, list | None]:
            select_keys = ["responses", "input_ids", "attention_mask", "position_ids"]
            batch = data.select(batch_keys=select_keys).batch
            has_multi_modal_inputs = "multi_modal_inputs" in data.non_tensor_batch

            if has_multi_modal_inputs:
                all_multi_modal_inputs_list = data.non_tensor_batch["multi_modal_inputs"]
                if use_dynamic_bsz:
                    max_token_len = data.meta_info["max_token_len"] * self.ulysses_sequence_parallel_size
                    rearranged_text_micro_batches, textual_indices = rearrange_micro_batches(
                        batch=batch, max_token_len=max_token_len
                    )

                    final_micro_batches_list = []
                    for i, text_mb_td in enumerate(rearranged_text_micro_batches):
                        current_original_indices = textual_indices[i]
                        current_mm_inputs_list = [all_multi_modal_inputs_list[idx] for idx in current_original_indices]

                        mb_dict = {k: v for k, v in text_mb_td.items()}
                        mb_dict["multi_modal_inputs"] = current_mm_inputs_list
                        final_micro_batches_list.append(mb_dict)
                    return final_micro_batches_list, textual_indices
                else:
                    num_micro_batches = batch.batch_size[0] // micro_batch_size
                    micro_batches_dp = data.chunk(num_micro_batches)
                    return micro_batches_dp, None
            elif use_dynamic_bsz:
                max_token_len = data.meta_info["max_token_len"] * self.ulysses_sequence_parallel_size
                micro_batches, indices = rearrange_micro_batches(batch=batch, max_token_len=max_token_len)
                return micro_batches, indices
            else:
                micro_batches = batch.split(micro_batch_size)
                return micro_batches, None

        micro_batches, indices = _get_micro_batches(data)

        log_probs_lst = []
        entropy_lst = []
        for micro_batch in micro_batches:
            if isinstance(micro_batch, DataProto):
                micro_batch = {**micro_batch.batch, **micro_batch.non_tensor_batch}
            with torch.no_grad():
                entropy, log_probs = self._forward_micro_batch(
                    micro_batch, temperature=temperature, calculate_entropy=calculate_entropy
                )
            log_probs_lst.append(log_probs)
            if calculate_entropy:
                entropy_lst.append(entropy)

        log_probs = torch.concat(log_probs_lst, dim=0)
        entropys = None
        if calculate_entropy:
            entropys = torch.concat(entropy_lst, dim=0)
        if use_dynamic_bsz:
            indices = list(itertools.chain.from_iterable(indices))
            assert len(indices) == log_probs.size(0), f"{len(indices)} vs. {log_probs.size()}"
            revert_indices = torch.tensor(get_reverse_idx(indices), dtype=torch.long)
            log_probs = log_probs[revert_indices]
            if calculate_entropy:
                entropys = entropys[revert_indices]

        return log_probs, entropys

    @GPUMemoryLogger(role="dp actor", logger=logger)
    def update_policy(self, data: DataProto):
        # make sure we are in training mode
        self.actor_module.train()

        temperature = data.meta_info["temperature"]  # temperature must be in the data.meta_info to avoid silent error
        multi_turn = data.meta_info.get("multi_turn", False)
        global_step = int(data.meta_info.get("global_step", -1))
        ract_gradient_cfg = self.config.get("ract_gradient_repair", {})
        ract_gradient_enabled = bool(ract_gradient_cfg.get("enable", False))
        ract_gradient_mode = str(
            ract_gradient_cfg.get("mode", "diagnostic")
        ).lower()
        frontier_guard_cfg = self.config.get("frontier_gradient_guard", {})
        frontier_guard_enabled = bool(frontier_guard_cfg.get("enable", False))
        frontier_guard_mode = str(
            frontier_guard_cfg.get("mode", "diagnostic")
        ).lower()
        frontier_objective_mode = str(
            frontier_guard_cfg.get("objective_mode", "official")
        ).lower()
        frontier_guard_start_step = int(
            frontier_guard_cfg.get("start_step", 21)
        )
        frontier_guard_active = bool(
            frontier_guard_enabled and global_step >= frontier_guard_start_step
        )
        structural_gradient_cfg = self.config.get(
            "structural_gradient_guard", {}
        )
        structural_gradient_enabled = bool(
            structural_gradient_cfg.get("enable", False)
        )
        structural_gradient_mode = str(
            structural_gradient_cfg.get("mode", "project")
        ).lower()
        structural_task_evidence_reliability = 1.0
        if (
            structural_gradient_enabled
            and structural_gradient_mode == "evidence_adaptive"
        ):
            key = "structural_task_evidence_reliability"
            if key not in data.meta_info:
                raise RuntimeError(
                    "evidence-adaptive structural gradients require the "
                    "pre-dispatch global task-evidence reliability"
                )
            structural_task_evidence_reliability = float(
                data.meta_info[key]
            )
            if not 0.0 <= structural_task_evidence_reliability <= 1.0:
                raise RuntimeError(
                    "structural task-evidence reliability must lie in [0, 1]"
                )
        if sum(
            int(flag)
            for flag in (
                ract_gradient_enabled,
                frontier_guard_enabled,
                structural_gradient_enabled,
            )
        ) > 1:
            raise ValueError(
                "RACT, Frontier, and structural gradient guards are mutually "
                "exclusive"
            )
        if ract_gradient_enabled:
            if ract_gradient_mode not in {"diagnostic", "project"}:
                raise ValueError(
                    "ract_gradient_repair.mode must be diagnostic or project"
                )
            if "ract_prefix_mask" not in data.batch or "ract_cf_mask" not in data.batch:
                raise RuntimeError("RACT gradient repair requires prefix/CF masks")
            if str(self.config.loss_agg_mode) != "token-mean":
                raise ValueError("RACT gradient repair requires token-mean loss")
            if str(self.config.policy_loss.get("loss_mode", "vanilla")) != "vanilla":
                raise ValueError("RACT gradient repair requires vanilla PPO clipping")
            if float(self.config.entropy_coeff) != 0.0 or bool(self.config.use_kl_loss):
                raise ValueError("RACT gradient repair isolates policy gradients only")
            if bool(self.config.use_dynamic_bsz):
                raise ValueError("RACT gradient repair requires fixed micro-batches")
            if int(self.config.ppo_epochs) != 1:
                raise ValueError("RACT gradient repair v1 requires ppo_epochs=1")
            if bool(self.config.get("pac_anchor_loss", {}).get("enable", False)):
                raise ValueError("RACT gradient repair is incompatible with PAC")
            if bool(
                self.config.get("state_action_il_loss", {}).get("enable", False)
            ):
                raise ValueError("RACT gradient repair is incompatible with IL")
        if frontier_guard_enabled:
            if frontier_guard_mode not in {"diagnostic", "project"}:
                raise ValueError(
                    "frontier_gradient_guard.mode must be diagnostic or project"
                )
            required_masks = {
                "frontier_guard_reference_mask",
                "frontier_guard_intervention_mask",
            }
            if frontier_objective_mode == "capability_balanced":
                required_masks.update(
                    {
                        "frontier_guard_loss_coefficient",
                        "frontier_guard_length_bin",
                    }
                )
            elif frontier_objective_mode != "official":
                raise ValueError(
                    "frontier_gradient_guard.objective_mode must be official "
                    "or capability_balanced"
                )
            missing = sorted(required_masks.difference(data.batch.keys()))
            if missing:
                raise RuntimeError(
                    "frontier gradient guard requires source masks: "
                    f"{missing}"
                )
            if str(self.config.loss_agg_mode) != "token-mean":
                raise ValueError(
                    "frontier gradient guard requires token-mean loss"
                )
            if str(self.config.policy_loss.get("loss_mode", "vanilla")) != "vanilla":
                raise ValueError(
                    "frontier gradient guard requires vanilla PPO clipping"
                )
            if float(self.config.entropy_coeff) != 0.0 or bool(
                self.config.use_kl_loss
            ):
                raise ValueError(
                    "frontier gradient guard isolates policy gradients only"
                )
            if bool(self.config.use_dynamic_bsz):
                raise ValueError(
                    "frontier gradient guard requires fixed micro-batches"
                )
            if int(self.config.ppo_epochs) != 1:
                raise ValueError(
                    "frontier gradient guard requires ppo_epochs=1"
                )
            if (
                frontier_objective_mode == "capability_balanced"
                and int(self.config.ppo_micro_batch_size_per_gpu) != 1
            ):
                raise ValueError(
                    "capability-balanced loss requires actor micro-batch size 1"
                )
            if bool(self.config.get("pac_anchor_loss", {}).get("enable", False)):
                raise ValueError(
                    "frontier gradient guard is incompatible with PAC"
                )
            if bool(
                self.config.get("state_action_il_loss", {}).get("enable", False)
            ):
                raise ValueError(
                    "frontier gradient guard is incompatible with IL"
                )
            frontier_guard_active = (
                _resolve_frontier_guard_global_activation(
                    enabled_by_step=frontier_guard_active,
                    meta_info=data.meta_info,
                )
            )
        structural_gradient_active = False
        if structural_gradient_enabled:
            if structural_gradient_mode not in {
                "diagnostic",
                "project",
                "evidence_adaptive",
            }:
                raise ValueError(
                    "structural_gradient_guard.mode must be diagnostic, "
                    "project, or evidence_adaptive"
                )
            required_structural = {
                "task_trajectory_advantages",
                "structural_segment_advantages",
                "structural_task_information_weight",
            }
            missing = sorted(required_structural.difference(data.batch.keys()))
            if missing:
                raise RuntimeError(
                    "structural gradient guard requires separated advantages: "
                    f"{missing}"
                )
            if str(self.config.loss_agg_mode) != "token-mean":
                raise ValueError(
                    "structural gradient guard requires token-mean loss"
                )
            if str(self.config.policy_loss.get("loss_mode", "vanilla")) != "vanilla":
                raise ValueError(
                    "structural gradient guard requires vanilla PPO clipping"
                )
            if float(self.config.entropy_coeff) != 0.0 or bool(
                self.config.use_kl_loss
            ):
                raise ValueError(
                    "structural gradient guard isolates policy gradients only"
                )
            if bool(self.config.use_dynamic_bsz):
                raise ValueError(
                    "structural gradient guard requires fixed micro-batches"
                )
            if int(self.config.ppo_epochs) != 1:
                raise ValueError(
                    "structural gradient guard requires ppo_epochs=1"
                )
            if bool(
                self.config.get("state_action_il_loss", {}).get(
                    "enable", False
                )
            ):
                raise ValueError(
                    "structural gradient guard is incompatible with IL"
                )
            structural_gradient_active = (
                _resolve_structural_gradient_global_activation(
                    meta_info=data.meta_info
                )
            )

        select_keys = [
            "responses",
            "input_ids",
            "attention_mask",
            "position_ids",
            "old_log_probs",
            "advantages",
            "action_mask",
            "replay_prefix_mask",
            "state_action_il_loss_mask",
            "ract_prefix_mask",
            "ract_cf_mask",
        ]
        if structural_gradient_enabled:
            select_keys.extend(
                [
                    "task_trajectory_advantages",
                    "structural_segment_advantages",
                    "structural_task_information_weight",
                ]
            )
        select_keys.extend(
            _frontier_guard_tensor_keys(
                enabled=frontier_guard_enabled,
                objective_mode=frontier_objective_mode,
            )
        )
        pac_anchor_cfg = self.config.get("pac_anchor_loss", {})
        pac_anchor_enabled = bool(pac_anchor_cfg.get("enable", False))
        pac_protection_mode = str(
            pac_anchor_cfg.get("protection_mode", "route_token_cvar")
        ).strip().lower()
        if pac_protection_mode not in {
            "route_token_cvar",
            "route_bottleneck",
        }:
            raise ValueError(
                "pac_anchor_loss.protection_mode must be route_token_cvar "
                "or route_bottleneck"
            )
        route_bottleneck_enabled = bool(
            pac_anchor_enabled and pac_protection_mode == "route_bottleneck"
        )
        if route_bottleneck_enabled:
            route_mode = str(
                pac_anchor_cfg.get("gradient_mode", "diagnostic")
            ).lower()
            if route_mode not in {"diagnostic", "project"}:
                raise ValueError(
                    "route-bottleneck gradient_mode must be diagnostic or project"
                )
            if str(self.config.loss_agg_mode) != "token-mean":
                raise ValueError(
                    "route-bottleneck gradient repair requires token-mean loss"
                )
            if bool(self.config.use_dynamic_bsz):
                raise ValueError(
                    "route-bottleneck gradient repair requires fixed micro-batches"
                )
            if int(self.config.ppo_epochs) != 1:
                raise ValueError(
                    "route-bottleneck gradient repair requires ppo_epochs=1"
                )
            if structural_gradient_enabled:
                raise ValueError(
                    "structural gradient guard currently requires the V6 "
                    "route_token_cvar path, not route_bottleneck"
                )
        else:
            route_mode = "diagnostic"
        pac_anchor_tensor_keys = [
            "pac_anchor_input_ids",
            "pac_anchor_attention_mask",
            "pac_anchor_position_ids",
            "pac_anchor_responses",
            "pac_anchor_loss_mask",
            "pac_anchor_ref_log_probs",
            "pac_anchor_present",
            "pac_anchor_lambda",
            "pac_anchor_margin",
            "pac_anchor_id",
        ]
        if route_bottleneck_enabled:
            pac_anchor_tensor_keys.extend(
                [
                    "pac_anchor_chunk_ids",
                    "pac_anchor_closed_loop_risk",
                ]
            )
        present_count = 0
        if pac_anchor_enabled:
            missing = [key for key in pac_anchor_tensor_keys if key not in data.batch]
            if missing:
                raise RuntimeError(f"PAC actor batch is missing keys: {missing}")
            present_count = int(data.batch["pac_anchor_present"].sum().item())
            local_batch_size = int(data.batch.batch_size[0])
            mini_batch_size = int(self.config.ppo_mini_batch_size)
            if local_batch_size % mini_batch_size != 0:
                raise RuntimeError(
                    "PAC actor shard is not divisible by PPO mini-batch size: "
                    f"local={local_batch_size}, mini={mini_batch_size}"
                )
            expected_present = local_batch_size // mini_batch_size
            if present_count not in {0, expected_present}:
                raise RuntimeError(
                    "each PPO mini-batch must contain exactly one rank-synchronous "
                    "PAC anchor (or all must be inactive): "
                    f"observed={present_count}, expected={expected_present}"
                )
            if present_count and "pac_anchor_multi_modal_inputs" not in data.non_tensor_batch:
                raise RuntimeError("PAC actor batch lacks anchor multimodal inputs")
            select_keys.extend(pac_anchor_tensor_keys)
        if multi_turn:
            select_keys.append("loss_mask")

        if self.config.use_kl_loss:
            select_keys.append("ref_log_prob")
        batch = data.select(batch_keys=select_keys, strict=False).batch
        has_multi_modal_inputs = "multi_modal_inputs" in data.non_tensor_batch.keys()

        # Split to make minibatch iterator for updating the actor
        # See PPO paper for details. https://arxiv.org/abs/1707.06347
        if has_multi_modal_inputs:
            num_mini_batches = data.batch.batch_size[0] // self.config.ppo_mini_batch_size
            non_tensor_select_keys = ["multi_modal_inputs"]
            if pac_anchor_enabled:
                non_tensor_select_keys.append(
                    "pac_anchor_multi_modal_inputs"
                )
            dataloader = data.select(select_keys, non_tensor_select_keys, strict=False).chunk(num_mini_batches)
        else:
            dataloader = batch.split(self.config.ppo_mini_batch_size)

        metrics = {}
        for epoch in range(self.config.ppo_epochs):
            for batch_idx, data in enumerate(dataloader):
                # This is reset for every optimizer mini-batch. It becomes a
                # rank-global strict veto only when the historical Route-CVaR
                # constraint has an actual positive violation and gradient.
                pac_retention_violation_local = False
                if structural_gradient_enabled:
                    mini_structural_source = (
                        data.batch["structural_segment_advantages"]
                        if isinstance(data, DataProto)
                        else data["structural_segment_advantages"]
                    )
                    # The trainer-level flag covers the whole logical step,
                    # while this actor may perform multiple optimizer
                    # mini-batches. Never enter a structural backward for an
                    # empty half-batch merely because another half was active.
                    mini_batch_structural_active = bool(
                        structural_gradient_active
                        and _global_tensor_has_nonzero(
                            mini_structural_source
                        )
                    )
                else:
                    mini_batch_structural_active = False
                if structural_gradient_mode == "evidence_adaptive":
                    task_information_source = (
                        data.batch["structural_task_information_weight"]
                        if isinstance(data, DataProto)
                        else data["structural_task_information_weight"]
                    )
                    local_task_information = torch.sum(
                        task_information_source.detach().to(
                            device=get_device_id(), dtype=torch.float64
                        )
                    )
                    if (
                        torch.distributed.is_available()
                        and torch.distributed.is_initialized()
                    ):
                        torch.distributed.all_reduce(
                            local_task_information,
                            op=torch.distributed.ReduceOp.SUM,
                        )
                    mini_batch_task_information = float(
                        local_task_information.item()
                    )
                    if (
                        not math.isfinite(mini_batch_task_information)
                        or mini_batch_task_information < 0.0
                    ):
                        raise RuntimeError(
                            "optimizer mini-batch task information must be "
                            "finite and non-negative"
                        )
                    mini_batch_task_reliability = (
                        mini_batch_task_information
                        / (mini_batch_task_information + 1.0)
                    )
                else:
                    mini_batch_task_information = 0.0
                    mini_batch_task_reliability = (
                        structural_task_evidence_reliability
                    )
                # split batch into micro_batches
                mini_batch = data
                if has_multi_modal_inputs:
                    micro_batches = []
                    if self.config.use_dynamic_bsz:
                        all_multi_modal_inputs_list = data.non_tensor_batch["multi_modal_inputs"]
                        batch_tensordict_for_rearrange = data.batch

                        max_token_len = self.config.ppo_max_token_len_per_gpu * self.ulysses_sequence_parallel_size
                        rearranged_text_micro_batches_tds, textual_indices = rearrange_micro_batches(
                            batch=batch_tensordict_for_rearrange, max_token_len=max_token_len
                        )

                        for current_original_indices, text_mb_td in zip(
                            textual_indices, rearranged_text_micro_batches_tds
                        ):
                            current_mm_inputs_list = [
                                all_multi_modal_inputs_list[idx] for idx in current_original_indices
                            ]
                            mb_dict = {k: v for k, v in text_mb_td.items()}
                            mb_dict["multi_modal_inputs"] = current_mm_inputs_list
                            micro_batches.append(mb_dict)
                    else:
                        self.gradient_accumulation = (
                            self.config.ppo_mini_batch_size // self.config.ppo_micro_batch_size_per_gpu
                        )
                        num_micro_batches = mini_batch.batch.batch_size[0] // self.config.ppo_micro_batch_size_per_gpu
                        micro_batches = data.select(select_keys, non_tensor_select_keys).chunk(num_micro_batches)
                elif self.config.use_dynamic_bsz:
                    max_token_len = self.config.ppo_max_token_len_per_gpu * self.ulysses_sequence_parallel_size
                    micro_batches, _ = rearrange_micro_batches(batch=mini_batch, max_token_len=max_token_len)
                else:
                    self.gradient_accumulation = (
                        self.config.ppo_mini_batch_size // self.config.ppo_micro_batch_size_per_gpu
                    )
                    # split batch into micro_batches
                    micro_batches = mini_batch.split(self.config.ppo_micro_batch_size_per_gpu)

                self.actor_optimizer.zero_grad()

                for data in micro_batches:
                    micro_batch_metrics = {}

                    # Support all hardwares
                    if isinstance(data, DataProto):
                        data = {**data.batch.to(get_device_id()), **data.non_tensor_batch}
                    elif isinstance(data, dict):
                        for k, v in data.items():
                            if isinstance(v, torch.Tensor):
                                data[k] = v.to(get_device_id())
                            elif k == "multi_modal_inputs" and v is not None:
                                data[k] = [
                                    {kk: vv.to(get_device_id()) for kk, vv in item_dict.items()} for item_dict in v
                                ]
                            else:
                                data[k] = v
                    else:
                        data = data.to(get_device_id())  # actor device is cpu when using offload
                    responses = data["responses"]
                    response_length = responses.size(1)

                    if pac_anchor_enabled:
                        micro_present = int(
                            data["pac_anchor_present"].sum().item()
                        )
                        if micro_present not in {0, 1}:
                            raise RuntimeError(
                                "a PAC actor micro-batch may contain at most one "
                                f"active anchor, observed={micro_present}"
                            )

                    action_or_attn_mask = data['action_mask'] if 'action_mask' in data.keys() else data['attention_mask']
                    if multi_turn:
                        response_mask = data["loss_mask"][:, -response_length:]
                    else:
                        response_mask = action_or_attn_mask[:, -response_length:]
                    if "replay_prefix_mask" in data:
                        replay_prefix_response_mask = data[
                            "replay_prefix_mask"
                        ][:, -response_length:]
                        assert_no_replay_prefix_loss(
                            response_mask,
                            replay_prefix_response_mask,
                            context="actor policy loss",
                        )

                    old_log_prob = data["old_log_probs"]
                    # Lifecycle structural credit is optimized in a second,
                    # exact PPO pass below.  The primary pass must therefore
                    # contain only the official task advantage (plus the
                    # optional Route-CVaR constraint), never the already
                    # combined convenience tensor.
                    advantages = (
                        data["task_trajectory_advantages"]
                        if structural_gradient_enabled
                        else data["advantages"]
                    )

                    clip_ratio = self.config.clip_ratio
                    clip_ratio_low = (
                        self.config.clip_ratio_low if self.config.clip_ratio_low is not None else clip_ratio
                    )
                    clip_ratio_high = (
                        self.config.clip_ratio_high if self.config.clip_ratio_high is not None else clip_ratio
                    )
                    clip_ratio_c = self.config.get("clip_ratio_c", 3.0)
                    entropy_coeff = self.config.entropy_coeff
                    loss_agg_mode = self.config.loss_agg_mode

                    # all return: (bsz, response_length)
                    calculate_entropy = False
                    if entropy_coeff != 0:
                        calculate_entropy = True
                    entropy, log_prob = self._forward_micro_batch(
                        micro_batch=data, temperature=temperature, calculate_entropy=calculate_entropy
                    )

                    loss_mode = self.config.policy_loss.get("loss_mode", "vanilla")

                    if self.config.policy_loss.loss_mode == "vanilla":
                        pg_loss, pg_clipfrac, ppo_kl, pg_clipfrac_lower = compute_policy_loss(
                            old_log_prob=old_log_prob,
                            log_prob=log_prob,
                            advantages=advantages,
                            response_mask=response_mask,
                            cliprange=clip_ratio,
                            cliprange_low=clip_ratio_low,
                            cliprange_high=clip_ratio_high,
                            clip_ratio_c=clip_ratio_c,
                            loss_agg_mode=loss_agg_mode,
                        )
                    else:
                        policy_loss_fn = get_policy_loss_fn(loss_mode)
                        pg_loss, pg_clipfrac, ppo_kl, pg_clipfrac_lower = policy_loss_fn(
                            old_log_prob, log_prob, advantages, response_mask, loss_agg_mode, self.config
                        )

                    # Passive Causal-RACT diagnostics share the already-built
                    # PPO graph and do not add a backward or alter the update.
                    # They preserve the evidence needed to decide whether a
                    # later, separately ablated gradient constraint is useful.
                    if (
                        "ract_prefix_mask" in data
                        and "ract_cf_mask" in data
                    ):
                        for component, component_mask in (
                            ("prefix", data["ract_prefix_mask"]),
                            ("cf", data["ract_cf_mask"]),
                        ):
                            component_mask = component_mask[
                                :, -response_length:
                            ].to(response_mask.dtype)
                            token_count = component_mask.sum()
                            micro_batch_metrics[
                                f"actor/ract_{component}_tokens"
                            ] = token_count.detach().item()
                            if int(token_count.detach().item()) > 0:
                                (
                                    component_loss,
                                    component_clipfrac,
                                    component_kl,
                                    _,
                                ) = compute_policy_loss(
                                    old_log_prob=old_log_prob,
                                    log_prob=log_prob,
                                    advantages=advantages,
                                    response_mask=component_mask,
                                    cliprange=clip_ratio,
                                    cliprange_low=clip_ratio_low,
                                    cliprange_high=clip_ratio_high,
                                    clip_ratio_c=clip_ratio_c,
                                    loss_agg_mode=loss_agg_mode,
                                )
                                micro_batch_metrics.update(
                                    {
                                        f"actor/ract_{component}_pg_loss": component_loss.detach().item(),
                                        f"actor/ract_{component}_clipfrac": component_clipfrac.detach().item(),
                                        f"actor/ract_{component}_ppo_kl": component_kl.detach().item(),
                                    }
                                )

                    if entropy_coeff != 0:
                        entropy_loss = agg_loss(loss_mat=entropy, loss_mask=response_mask, loss_agg_mode=loss_agg_mode)

                        # compute policy loss
                        policy_loss = pg_loss - entropy_loss * entropy_coeff
                    else:
                        policy_loss = pg_loss

                    if (
                        frontier_guard_enabled
                        and frontier_objective_mode
                        == "capability_balanced"
                    ):
                        coefficient_values = data[
                            "frontier_guard_loss_coefficient"
                        ].reshape(-1)
                        if len(coefficient_values) != 1:
                            raise RuntimeError(
                                "capability-balanced objective requires one "
                                "rollout row per micro-batch"
                            )
                        loss_coefficient = coefficient_values[0].to(
                            policy_loss.dtype
                        )
                        dp_world_size = (
                            torch.distributed.get_world_size()
                            if torch.distributed.is_available()
                            and torch.distributed.is_initialized()
                            else 1
                        )
                        # The ordinary path averages eight local micro losses
                        # and FSDP then averages DP ranks.  Coefficients were
                        # normalized over the pre-dispatch global batch, so
                        # undo both local averaging and DP averaging here.
                        policy_loss = (
                            policy_loss
                            * loss_coefficient
                            * float(dp_world_size)
                            * float(self.gradient_accumulation)
                        )
                        micro_batch_metrics.update(
                            {
                                "actor/frontier_guard_loss_coefficient": (
                                    loss_coefficient.detach().item()
                                ),
                                "actor/frontier_guard_capability_bin": float(
                                    data["frontier_guard_length_bin"]
                                    .reshape(-1)[0]
                                    .item()
                                ),
                                "actor/frontier_guard_weighted_pg_loss": (
                                    policy_loss.detach().item()
                                ),
                            }
                        )

                    state_action_il_cfg = self.config.get("state_action_il_loss", {})
                    state_action_il_enabled = bool(
                        state_action_il_cfg.get("enable", False)
                    ) and "state_action_il_loss_mask" in data
                    if state_action_il_enabled:
                        il_weight = float(state_action_il_cfg.get("weight", 1.0))
                        il_mask = data["state_action_il_loss_mask"][
                            :, -response_length:
                        ].to(log_prob.dtype)
                        il_loss = agg_loss(
                            loss_mat=-log_prob,
                            loss_mask=il_mask,
                            loss_agg_mode=state_action_il_cfg.get(
                                "loss_agg_mode",
                                loss_agg_mode,
                            ),
                        )
                        if bool(state_action_il_cfg.get("disable_policy_loss", True)):
                            policy_loss = il_loss * il_weight
                        else:
                            policy_loss = policy_loss + il_loss * il_weight
                        micro_batch_metrics["actor/state_action_il_loss"] = (
                            il_loss.detach().item()
                        )
                        micro_batch_metrics["actor/state_action_il_tokens"] = (
                            il_mask.sum().detach().item()
                        )

                    if self.config.use_kl_loss:
                        ref_log_prob = data["ref_log_prob"]
                        # compute kl loss
                        kld = kl_penalty(
                            logprob=log_prob, ref_logprob=ref_log_prob, kl_penalty=self.config.kl_loss_type
                        )
                        kl_loss = agg_loss(loss_mat=kld, loss_mask=response_mask, loss_agg_mode=loss_agg_mode)

                        policy_loss = policy_loss + kl_loss * self.config.kl_loss_coef
                        micro_batch_metrics["actor/kl_loss"] = kl_loss.detach().item()
                        micro_batch_metrics["actor/kl_coef"] = self.config.kl_loss_coef

                    if self.config.use_dynamic_bsz:
                        # relative to the dynamic bsz
                        loss = policy_loss * (len(data) / self.config.ppo_mini_batch_size)
                    else:
                        loss = policy_loss / self.gradient_accumulation
                    loss.backward()

                    if (
                        pac_anchor_enabled
                        and not route_bottleneck_enabled
                        and micro_present == 1
                    ):
                        active_anchor_row = int(
                            torch.nonzero(
                                data["pac_anchor_present"].reshape(-1),
                                as_tuple=False,
                            )[0].item()
                        )
                        # Run the constraint forward only after the ordinary
                        # GRPO backward has released its activation graph.
                        # Both DP ranks receive the same anchor in the same
                        # local micro-batch position, so FSDP collectives stay
                        # symmetric and peak activation memory remains bounded.
                        anchor_mm = data["pac_anchor_multi_modal_inputs"][
                            active_anchor_row
                        ]
                        if anchor_mm is None:
                            raise RuntimeError(
                                "active PAC anchor has no multimodal context"
                            )
                        anchor_mm = {
                            key: (
                                value.to(get_device_id())
                                if isinstance(value, torch.Tensor)
                                else value
                            )
                            for key, value in anchor_mm.items()
                        }
                        anchor_micro_batch = {
                            "input_ids": data["pac_anchor_input_ids"][
                                active_anchor_row : active_anchor_row + 1
                            ],
                            "attention_mask": data[
                                "pac_anchor_attention_mask"
                            ][active_anchor_row : active_anchor_row + 1],
                            "position_ids": data["pac_anchor_position_ids"][
                                active_anchor_row : active_anchor_row + 1
                            ],
                            "responses": data["pac_anchor_responses"][
                                active_anchor_row : active_anchor_row + 1
                            ],
                            "multi_modal_inputs": [anchor_mm],
                        }
                        _, anchor_log_prob = self._forward_micro_batch(
                            micro_batch=anchor_micro_batch,
                            temperature=temperature,
                            calculate_entropy=False,
                        )
                        anchor_mask = data["pac_anchor_loss_mask"][
                            active_anchor_row : active_anchor_row + 1
                        ].to(anchor_log_prob.dtype)
                        anchor_tokens = anchor_mask.sum()
                        if int(anchor_tokens.detach().item()) <= 0:
                            raise RuntimeError(
                                "active PAC anchor has an empty action mask"
                            )
                        ref_log_prob = data[
                            "pac_anchor_ref_log_probs"
                        ][active_anchor_row : active_anchor_row + 1].to(
                            anchor_log_prob.dtype
                        )
                        ref_mean = (ref_log_prob * anchor_mask).sum() / anchor_tokens
                        current_mean = (
                            anchor_log_prob * anchor_mask
                        ).sum() / anchor_tokens
                        margin = data["pac_anchor_margin"][
                            active_anchor_row
                        ].reshape(-1)[0].to(anchor_log_prob.dtype)
                        dual_lambda = data[
                            "pac_anchor_lambda"
                        ][active_anchor_row].reshape(-1)[0].to(
                            anchor_log_prob.dtype
                        )
                        tail_fraction = float(
                            pac_anchor_cfg.get("tail_fraction", 0.20)
                        )
                        if not 0.0 < tail_fraction <= 1.0:
                            raise RuntimeError(
                                "PAC anchor tail_fraction must be in (0, 1]"
                            )
                        token_drift = (ref_log_prob - anchor_log_prob)[
                            anchor_mask.to(torch.bool)
                        ]
                        tail_tokens = max(
                            1,
                            int(
                                math.ceil(
                                    tail_fraction
                                    * int(token_drift.numel())
                                )
                            ),
                        )
                        drift = torch.topk(
                            token_drift, k=tail_tokens, largest=True
                        ).values.mean()
                        violation = torch.relu(drift - margin)
                        anchor_loss = dual_lambda * violation
                        pac_retention_violation_local = bool(
                            pac_retention_violation_local
                            or float(violation.detach().item()) > 0.0
                        )
                        # The anchor term is a separate constraint mean, not
                        # one ordinary rollout example.  It is evaluated once
                        # per PPO mini-batch and must therefore retain its full
                        # Lagrange multiplier. Dividing by rollout gradient
                        # accumulation here would silently weaken PAC by 8x.
                        anchor_loss.backward()
                        micro_batch_metrics.update(
                            {
                                "actor/pac_anchor_id": float(
                                    data["pac_anchor_id"][active_anchor_row]
                                    .reshape(-1)[0]
                                    .item()
                                ),
                                "actor/pac_anchor_tokens": float(
                                    anchor_tokens.detach().item()
                                ),
                                "actor/pac_anchor_tail_tokens": float(
                                    tail_tokens
                                ),
                                "actor/pac_anchor_ref_logp": ref_mean.detach().item(),
                                "actor/pac_anchor_current_logp": current_mean.detach().item(),
                                "actor/pac_anchor_drift": drift.detach().item(),
                                "actor/pac_anchor_violation": violation.detach().item(),
                                "actor/pac_anchor_lambda": dual_lambda.detach().item(),
                                "actor/pac_anchor_loss": anchor_loss.detach().item(),
                            }
                        )

                    micro_batch_metrics.update(
                        {
                            "actor/pg_loss": pg_loss.detach().item(),
                            "actor/pg_clipfrac": pg_clipfrac.detach().item(),
                            "actor/ppo_kl": ppo_kl.detach().item(),
                            "actor/pg_clipfrac_lower": pg_clipfrac_lower.detach().item(),
                        }
                    )
                    append_to_dict(metrics, micro_batch_metrics)

                if frontier_guard_enabled:
                    append_to_dict(
                        metrics,
                        {
                            "actor/frontier_guard_active": float(
                                frontier_guard_active
                            )
                        },
                    )

                if structural_gradient_enabled:
                    append_to_dict(
                        metrics,
                        {
                            "actor/structural_gradient_active": float(
                                mini_batch_structural_active
                            )
                        },
                    )
                    if mini_batch_structural_active:
                        retention_constraint_active = (
                            _global_flag_any(pac_retention_violation_local)
                            if structural_gradient_mode
                            == "evidence_adaptive"
                            else False
                        )
                        snapshot_device = str(
                            structural_gradient_cfg.get(
                                "snapshot_device", "cpu"
                            )
                        ).lower()
                        primary_gradients = self._snapshot_local_gradients(
                            snapshot_device=snapshot_device
                        )
                        self.actor_optimizer.zero_grad()
                        structural_metrics = (
                            self._backward_structural_component(
                                micro_batches=micro_batches,
                                temperature=temperature,
                                multi_turn=multi_turn,
                            )
                        )
                        block_every = max(
                            1,
                            int(
                                structural_gradient_cfg.get(
                                    "per_block_every", 5
                                )
                            ),
                        )
                        repair_metrics = (
                            self._restore_or_project_structural_gradients(
                                primary_gradients=primary_gradients,
                                mode=structural_gradient_mode,
                                epsilon=float(
                                    structural_gradient_cfg.get(
                                        "epsilon", 1.0e-12
                                    )
                                ),
                                min_primary_norm=float(
                                    structural_gradient_cfg.get(
                                        "min_primary_grad_norm", 1.0e-8
                                    )
                                ),
                                min_structural_norm=float(
                                    structural_gradient_cfg.get(
                                        "min_structural_grad_norm", 1.0e-8
                                    )
                                ),
                                max_structural_norm_ratio=float(
                                    structural_gradient_cfg.get(
                                        "max_structural_norm_ratio", 1.0
                                    )
                                ),
                                task_evidence_reliability=(
                                    mini_batch_task_reliability
                                ),
                                retention_constraint_active=(
                                    retention_constraint_active
                                ),
                                independent_structural_norm_limit=float(
                                    self.config.grad_clip
                                ),
                                log_per_block=(
                                    global_step >= 0
                                    and global_step % block_every == 0
                                ),
                            )
                        )
                        append_to_dict(metrics, structural_metrics)
                        append_to_dict(metrics, repair_metrics)
                        append_to_dict(
                            metrics,
                            {
                                "actor/structural_grad_task_information": (
                                    mini_batch_task_information
                                ),
                                "actor/structural_grad_global_batch_reliability": (
                                    structural_task_evidence_reliability
                                ),
                            },
                        )
                        append_to_dict(
                            metrics,
                            {
                                "actor/structural_grad_snapshot_cpu": float(
                                    snapshot_device == "cpu"
                                )
                            },
                        )
                        del primary_gradients

                if route_bottleneck_enabled and present_count > 0:
                    snapshot_device = str(
                        pac_anchor_cfg.get("snapshot_device", "cpu")
                    ).lower()
                    main_gradients = self._snapshot_local_gradients(
                        snapshot_device=snapshot_device
                    )
                    self.actor_optimizer.zero_grad()
                    route_metrics = self._backward_route_bottleneck_component(
                        micro_batches=micro_batches,
                        temperature=temperature,
                        cvar_fraction=float(
                            pac_anchor_cfg.get("critical_cvar_fraction", 0.50)
                        ),
                        closed_loop_max_gain_nats=float(
                            pac_anchor_cfg.get(
                                "closed_loop_max_gain_nats", 0.0
                            )
                        ),
                    )
                    block_every = max(
                        1,
                        int(pac_anchor_cfg.get("per_block_every", 5)),
                    )
                    route_repair_metrics = (
                        self._restore_or_project_route_gradients(
                            main_gradients=main_gradients,
                            dual_lambda=float(
                                route_metrics["actor/pac_anchor_lambda"]
                            ),
                            mode=route_mode,
                            global_step=global_step,
                            apply_after_step=int(
                                pac_anchor_cfg.get("apply_after_step", 0)
                            ),
                            epsilon=float(
                                pac_anchor_cfg.get("epsilon", 1.0e-12)
                            ),
                            min_retention_norm=float(
                                pac_anchor_cfg.get(
                                    "min_retention_grad_norm", 1.0e-8
                                )
                            ),
                            max_correction_ratio=float(
                                pac_anchor_cfg.get(
                                    "max_correction_ratio", 1.0
                                )
                            ),
                            max_dual_update_ratio=float(
                                pac_anchor_cfg.get(
                                    "max_dual_update_ratio", 1.0
                                )
                            ),
                            log_per_block=(
                                global_step >= 0
                                and global_step % block_every == 0
                            ),
                        )
                    )
                    append_to_dict(metrics, route_metrics)
                    append_to_dict(metrics, route_repair_metrics)
                    append_to_dict(
                        metrics,
                        {
                            "actor/pac_route_grad_snapshot_cpu": float(
                                snapshot_device == "cpu"
                            )
                        },
                    )
                    del main_gradients

                if ract_gradient_enabled:
                    snapshot_device = str(
                        ract_gradient_cfg.get("snapshot_device", "cpu")
                    ).lower()
                    total_gradients = self._snapshot_local_gradients(
                        snapshot_device=snapshot_device
                    )
                    self.actor_optimizer.zero_grad()
                    cf_metrics = self._backward_ract_cf_component(
                        micro_batches=micro_batches,
                        temperature=temperature,
                        multi_turn=multi_turn,
                    )
                    block_every = max(
                        1,
                        int(ract_gradient_cfg.get("per_block_every", 5)),
                    )
                    repair_metrics = self._restore_or_project_ract_gradients(
                        total_gradients=total_gradients,
                        mode=ract_gradient_mode,
                        global_step=global_step,
                        apply_after_step=int(
                            ract_gradient_cfg.get("apply_after_step", 5)
                        ),
                        epsilon=float(ract_gradient_cfg.get("epsilon", 1.0e-12)),
                        min_cf_norm=float(
                            ract_gradient_cfg.get("min_cf_grad_norm", 1.0e-8)
                        ),
                        max_correction_ratio=float(
                            ract_gradient_cfg.get("max_correction_ratio", 1.0)
                        ),
                        log_per_block=(
                            global_step >= 0 and global_step % block_every == 0
                        ),
                    )
                    append_to_dict(metrics, cf_metrics)
                    append_to_dict(metrics, repair_metrics)
                    append_to_dict(
                        metrics,
                        {
                            "actor/ract_grad_snapshot_cpu": float(
                                snapshot_device == "cpu"
                            )
                        },
                    )
                    del total_gradients

                if frontier_guard_active:
                    snapshot_device = str(
                        frontier_guard_cfg.get("snapshot_device", "cpu")
                    ).lower()
                    total_gradients = self._snapshot_local_gradients(
                        snapshot_device=snapshot_device
                    )
                    self.actor_optimizer.zero_grad()
                    intervention_metrics = (
                        self._backward_frontier_intervention_component(
                            micro_batches=micro_batches,
                            temperature=temperature,
                            multi_turn=multi_turn,
                        )
                    )
                    block_every = max(
                        1,
                        int(
                            frontier_guard_cfg.get("per_block_every", 5)
                        ),
                    )
                    repair_metrics = (
                        self._restore_or_project_frontier_gradients(
                            total_gradients=total_gradients,
                            mode=frontier_guard_mode,
                            global_step=global_step,
                            apply_after_step=int(
                                frontier_guard_cfg.get(
                                    "apply_after_step",
                                    frontier_guard_start_step,
                                )
                            ),
                            epsilon=float(
                                frontier_guard_cfg.get("epsilon", 1.0e-12)
                            ),
                            min_reference_norm=float(
                                frontier_guard_cfg.get(
                                    "min_reference_grad_norm", 1.0e-8
                                )
                            ),
                            min_intervention_norm=float(
                                frontier_guard_cfg.get(
                                    "min_intervention_grad_norm", 1.0e-8
                                )
                            ),
                            max_correction_ratio=float(
                                frontier_guard_cfg.get(
                                    "max_correction_ratio", 1.0
                                )
                            ),
                            log_per_block=(
                                global_step >= 0
                                and global_step % block_every == 0
                            ),
                        )
                    )
                    append_to_dict(metrics, intervention_metrics)
                    append_to_dict(metrics, repair_metrics)
                    append_to_dict(
                        metrics,
                        {
                            "actor/frontier_guard_grad_snapshot_cpu": float(
                                snapshot_device == "cpu"
                            )
                        },
                    )
                    del total_gradients

                grad_norm = self._optimizer_step()
                mini_batch_metrics = {"actor/grad_norm": grad_norm.detach().item()}
                append_to_dict(metrics, mini_batch_metrics)
        self.actor_optimizer.zero_grad()
        return metrics
