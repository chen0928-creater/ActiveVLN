from collections import defaultdict
import hashlib
import json
import math
import os
import re
import io
import time
import uuid
import torch
import numpy as np
from copy import deepcopy
from verl import DataProto
from verl.models.transformers.qwen2_vl import get_rope_index
from verl.utils.model import compute_position_id_with_mask
from verl.utils import hf_tokenizer, hf_processor
from verl.utils.dataset.vision_utils import process_image
from verl.utils.torch_functional import pad_2d_list_to_length
from vlnce_server.client import BatchEnvClient
from vlnce_server.env_config import VLNCEEnvConfig
from vlnce_server.replay import (
    assert_physical_signatures_match,
    validate_replay_model_context,
)
from vlnce_server.utils.parse_utils import extract_action_content, parse_action
from tools.rbs.common import (
    AdaptiveMaturationReplayBuffer,
    OnlineRBSReplayBuffer,
    select_counterfactual_rbs_group_candidates,
    select_goal_completion_group_candidates,
    select_online_rbs_group_candidates,
)
from dataclasses import asdict
from types import SimpleNamespace
from verl.workers.agent.recovery_sampling import (
    compute_local_recovery_bonus,
    compute_counterfactual_suffix_score,
    compute_counterfactual_preference_signal,
    compute_regret_reduction_bonus,
    compute_sgca_priority,
    compute_suffix_credit_weights,
    evaluate_state_action_consistency,
    evaluate_state_guided_hard_state,
    evaluate_recoverable_drift,
    format_state_action_target,
    parse_predicted_navigation_state,
    score_predicted_navigation_state,
    select_recovery_candidates,
    VALID_PROGRESS_BUCKETS,
    VALID_ROUTE_OFFSETS,
    VALID_TARGET_DIRECTIONS,
    VALID_STOP_READINESS,
)
from verl.workers.agent.rbs_mask import assert_no_replay_prefix_loss
from verl.trainer.ppo.causal_ract import make_branch_plan, make_rollout_seed


def _closed_loop_decision_trace(info, episode_id):
    """Compact the initial rollout into exact decision-attribution rows.

    Retry/AMR can replace a 0/4 group's tensors later in this function. The
    sentinel must reason about the original four closed-loop branches, so the
    summary is frozen before any replacement and carries only hashes/actions,
    not images or full observations.
    """

    trajectory = list(info.get("gen_traj") or [])
    rows = []
    for turn_index, turn in enumerate(trajectory):
        if not isinstance(turn, dict):
            continue
        if turn_index == 0:
            replay_trace = list(info.get("replay_trace") or [])
            if replay_trace:
                signature = replay_trace[-1]
                required = (
                    "state_key",
                    "rgb_sha256",
                    "model_observation_sha256",
                )
                canonical = (
                    json.dumps(
                        signature, sort_keys=True, separators=(",", ":")
                    )
                    if isinstance(signature, dict)
                    and all(signature.get(name) for name in required)
                    else None
                )
            else:
                canonical = f"deterministic_normal_root:{int(episode_id)}"
        else:
            previous = trajectory[turn_index - 1]
            signature = (
                previous.get("physical_state_signature")
                if isinstance(previous, dict)
                else None
            )
            required = ("state_key", "rgb_sha256", "model_observation_sha256")
            if not isinstance(signature, dict) or any(
                not signature.get(name) for name in required
            ):
                canonical = None
            else:
                canonical = json.dumps(
                    signature, sort_keys=True, separators=(",", ":")
                )
        rows.append(
            {
                "turn_index": int(turn_index),
                "signature_sha256": (
                    None
                    if canonical is None
                    else hashlib.sha256(canonical.encode("utf-8")).hexdigest()
                ),
                "action_chunk": " ".join(
                    str(turn.get("response", "")).strip().lower().split()
                ),
            }
        )
    return rows


def _ract_model_context_sha256(
    vllm_input, running_state, model_mm_input=None
) -> str:
    """Hash the exact token/image context used for a branch-state check."""

    digest = hashlib.sha256()
    state = running_state.detach().to("cpu").contiguous().numpy()
    digest.update(str(state.dtype).encode("utf-8"))
    digest.update(str(tuple(state.shape)).encode("utf-8"))
    digest.update(state.tobytes())
    prompt_ids = np.asarray(vllm_input.get("prompt_token_ids", []), dtype=np.int64)
    digest.update(prompt_ids.tobytes())
    images = vllm_input.get("multi_modal_data", {}).get("image", [])
    digest.update(str(len(images)).encode("utf-8"))
    for image in images:
        array = np.ascontiguousarray(np.asarray(image))
        digest.update(str(array.dtype).encode("utf-8"))
        digest.update(str(tuple(array.shape)).encode("utf-8"))
        digest.update(array.tobytes())
    for key, value in sorted(dict(model_mm_input or {}).items()):
        digest.update(str(key).encode("utf-8"))
        if isinstance(value, torch.Tensor):
            array = value.detach().to("cpu").contiguous().numpy()
        else:
            array = np.ascontiguousarray(np.asarray(value))
        digest.update(str(array.dtype).encode("utf-8"))
        digest.update(str(tuple(array.shape)).encode("utf-8"))
        digest.update(array.tobytes())
    return digest.hexdigest()


_ONLINE_RBS_BUFFERS = {}
_AMR_BUFFERS = {}


def _response_policy_action_spans(action_mask, prompt_length: int) -> list[dict]:
    """Return exact contiguous actor-token spans relative to the response.

    Multi-turn observations and every replay-prefix token have mask zero, so
    contiguous non-zero runs are the policy's generated decision chunks.  The
    resulting coordinates align directly with ``advantages`` and
    ``loss_mask[:, -response_length:]``.
    """

    response_mask = action_mask[int(prompt_length):].detach().to("cpu").bool()
    spans = []
    start = None
    for offset, is_actor in enumerate(response_mask.tolist() + [False]):
        if is_actor and start is None:
            start = offset
        elif not is_actor and start is not None:
            spans.append(
                {
                    "turn_index": int(len(spans)),
                    "start": int(start),
                    "end": int(offset),
                    "tokens": int(offset - start),
                }
            )
            start = None
    return spans


def _online_rbs_rank_and_world() -> tuple[int, int]:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_rank(), torch.distributed.get_world_size()
    return int(os.environ.get("RANK", 0)), max(1, int(os.environ.get("WORLD_SIZE", 1)))


def _get_online_rbs_buffer(config, online_rbs_cfg) -> OnlineRBSReplayBuffer:
    rank, world_size = _online_rbs_rank_and_world()
    key = (
        str(config.agent.get("experiment_name", "activevln")),
        rank,
    )
    capacity = int(online_rbs_cfg.get("buffer_capacity", 256))
    ttl_steps = int(online_rbs_cfg.get("buffer_ttl_steps", 50))
    buffer = _ONLINE_RBS_BUFFERS.get(key)
    if buffer is None:
        # Stagger fractional quotas across ranks.  For example, a local batch
        # of two with target_fraction=0.25 schedules two of four ranks each
        # step instead of oscillating globally between zero and four.
        initial_credit = (rank + 0.5) / world_size
        buffer = OnlineRBSReplayBuffer(
            capacity=capacity,
            ttl_steps=ttl_steps,
            initial_quota_credit=initial_credit,
        )
        _ONLINE_RBS_BUFFERS[key] = buffer
    elif buffer.capacity != capacity or buffer.ttl_steps != ttl_steps:
        raise RuntimeError(
            "online RBS buffer configuration changed inside one worker: "
            f"capacity={buffer.capacity}->{capacity}, "
            f"ttl={buffer.ttl_steps}->{ttl_steps}"
        )
    return buffer


def _amr_state_path(
    config, maturation_cfg, *, queue_type: str = "navigation"
) -> str:
    queue_type = str(queue_type).strip().lower()
    if queue_type not in {"navigation", "completion"}:
        raise ValueError(f"unknown maturation queue type: {queue_type!r}")
    state_dir = os.path.realpath(str(maturation_cfg.get("state_dir", "")))
    if not state_dir.startswith("/userdata/chenkq/"):
        raise ValueError(
            "AMR state_dir must be an absolute chenkq-owned path under "
            f"/userdata/chenkq, got {state_dir!r}"
        )
    rank, _ = _online_rbs_rank_and_world()
    filename = (
        f"amr_rank{rank}.pt"
        if queue_type == "navigation"
        else f"completion_amr_rank{rank}.pt"
    )
    return os.path.join(state_dir, filename)


def _get_amr_buffer(
    config, maturation_cfg, *, queue_type: str = "navigation"
) -> AdaptiveMaturationReplayBuffer:
    rank, _ = _online_rbs_rank_and_world()
    queue_type = str(queue_type).strip().lower()
    key = (
        str(config.agent.get("experiment_name", "activevln")),
        rank,
        queue_type,
    )
    buffer = _AMR_BUFFERS.get(key)
    if buffer is None:
        buffer = AdaptiveMaturationReplayBuffer(
            capacity=int(maturation_cfg.get("buffer_capacity", 256)),
            seed=int(maturation_cfg.get("seed", 2026)) + rank,
            fresh_age_min=int(maturation_cfg.get("fresh_age_min", 2)),
            fresh_age_max=int(maturation_cfg.get("fresh_age_max", 20)),
            min_retry_cooldown=int(
                maturation_cfg.get("min_retry_cooldown", 3)
            ),
            recycled_absolute_ttl=int(
                maturation_cfg.get("recycled_absolute_ttl", 24)
            ),
            max_attempts=int(maturation_cfg.get("max_attempts", 2)),
            recycled_fraction_max=float(
                maturation_cfg.get("recycled_slot_fraction_max", 0.25)
            ),
            posterior_decay=float(
                maturation_cfg.get("posterior_decay", 0.85)
            ),
            posterior_decay_period=int(
                maturation_cfg.get("posterior_decay_period", 20)
            ),
        )
        state_path = _amr_state_path(
            config, maturation_cfg, queue_type=queue_type
        )
        if os.path.isfile(state_path):
            state = torch.load(state_path, map_location="cpu", weights_only=False)
            buffer.load_state_dict(state)
            print(f" [AMR] restored rank-local state: {state_path}")
        _AMR_BUFFERS[key] = buffer
    return buffer


def _persist_amr_buffer(
    config,
    maturation_cfg,
    buffer,
    *,
    current_step: int,
    queue_type: str = "navigation",
) -> str:
    state_path = _amr_state_path(
        config, maturation_cfg, queue_type=queue_type
    )
    state_dir = os.path.dirname(state_path)
    os.makedirs(state_dir, exist_ok=True)
    temporary_path = (
        f"{state_path}.tmp.{os.getpid()}.{uuid.uuid4().hex}"
    )
    state = buffer.state_dict()
    state["persisted_optimizer_step"] = int(current_step)
    torch.save(state, temporary_path)
    with open(temporary_path, "rb") as handle:
        os.fsync(handle.fileno())
    os.replace(temporary_path, state_path)
    directory_fd = os.open(state_dir, os.O_RDONLY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)
    return state_path


def _snapshot_online_rbs_source(
    prompts,
    vllm_inputs,
    multi_modal_inputs,
    *,
    source_group_idx: int,
    candidate,
):
    prompt_item = prompts[int(source_group_idx)]
    return {
        "candidate": deepcopy(candidate),
        "prompt_batch": {
            key: value.detach().cpu().clone()
            for key, value in prompt_item.batch.items()
        },
        "prompt_non_tensor": deepcopy(prompt_item.non_tensor_batch),
        "vllm_input": deepcopy(vllm_inputs[int(source_group_idx)]),
        "multi_modal_input": deepcopy(multi_modal_inputs[int(source_group_idx)]),
    }


def _install_online_rbs_source(
    ds_prompts,
    ds_vllm_inputs,
    ds_multi_modal_inputs,
    *,
    target_group_idx: int,
    bundle,
) -> None:
    target_group_idx = int(target_group_idx)
    source_batch = bundle["prompt_batch"]
    source_non_tensor = bundle["prompt_non_tensor"]
    missing_batch = set(ds_prompts.batch.keys()) - set(source_batch)
    missing_non_tensor = set(ds_prompts.non_tensor_batch) - set(source_non_tensor)
    if missing_batch or missing_non_tensor:
        raise RuntimeError(
            "online RBS source prompt schema mismatch: "
            f"missing_batch={sorted(missing_batch)}, "
            f"missing_non_tensor={sorted(missing_non_tensor)}"
        )
    for key, target in ds_prompts.batch.items():
        source = source_batch[key].to(device=target.device, dtype=target.dtype)
        if tuple(source.shape) != tuple(target[target_group_idx].shape):
            raise RuntimeError(
                f"online RBS prompt tensor shape mismatch for {key}: "
                f"{tuple(source.shape)} != {tuple(target[target_group_idx].shape)}"
            )
        target[target_group_idx].copy_(source)
    for key, target in ds_prompts.non_tensor_batch.items():
        target[target_group_idx] = deepcopy(source_non_tensor[key])
    ds_vllm_inputs[target_group_idx] = deepcopy(bundle["vllm_input"])
    ds_multi_modal_inputs[target_group_idx] = deepcopy(
        bundle["multi_modal_input"]
    )
 
def _strip_system_block(text: str) -> str:
    """
    删除 text 中第一个 <|im_start|>system ... <|im_end|> 区块（含标签），
    并返回删除后的字符串。
    如果找不到匹配的开始或结束标签，则返回原文。
    """
    # 非贪婪匹配，匹配跨行
    pattern = r"<\|im_start\|>system.*?<\|im_end\|>"
    # 替换为空
    result = re.sub(pattern, "", text, flags=re.S)
    return result


def _parse_free_actions(
    text: str,
    *,
    action_sep: str,
    max_actions: int,
    action_space: str = "r2r",
) -> tuple[list[str], bool]:
    action_content = extract_action_content(str(text or ""))
    actions = [
        action.strip()
        for action in action_content.split(action_sep)
        if action.strip()
    ][: int(max_actions)]
    if not actions:
        return [], False
    valid = True
    for action in actions:
        try:
            parse_action(action, action_space=action_space)
        except ValueError:
            valid = False
            break
    return actions, bool(valid)


def _actions_exact_match(actions: list[str], expected_actions: list[str]) -> float:
    if not actions or len(actions) != len(expected_actions):
        return 0.0
    lhs = [str(action).strip().lower() for action in actions]
    rhs = [str(action).strip().lower() for action in expected_actions]
    return float(lhs == rhs)


def _concat_vllm_input(prompt_token_ids, response_token_ids, tokenizer=None):
    # NOTE: temporarily fix qwen-base oov issue
    if tokenizer is not None:
        max_token_id = max(tokenizer.get_vocab().values())
        tokenizer_size = len(tokenizer)
        max_token_id = max(max_token_id, tokenizer_size)
        valid_token_mask = torch.le(response_token_ids, max_token_id)
        response_token_ids = torch.masked_select(response_token_ids, valid_token_mask)

    if isinstance(prompt_token_ids, torch.Tensor):
        output_tensor = torch.cat([
            prompt_token_ids,
            response_token_ids.to(prompt_token_ids.device),
        ], dim=-1)
        return output_tensor.cpu().numpy().flatten().tolist()
    else:
        output_array = np.concatenate([
            prompt_token_ids,
            response_token_ids.cpu().numpy(),
        ], axis=-1)
        return output_array.flatten().tolist()


def _merge_multi_modal_inputs(mm_input, other):
    if not mm_input and not other:
        return {}
    elif len(mm_input) == 0 and len(other) > 0:
        return other
    elif len(mm_input) > 0 and len(other) == 0:
        return mm_input

    output_dict = {}
    for key in mm_input.keys():
        if key not in other.keys():
            output_dict[key] = mm_input[key]
            continue

        mm_value = mm_input[key]
        other_value = other.pop(key)
        if isinstance(mm_value, np.ndarray) and isinstance(other_value, np.ndarray):
            merged_value = np.concatenate([mm_value, other_value], axis=0)
        elif isinstance(mm_value, torch.Tensor) and isinstance(other_value, torch.Tensor):
            merged_value = torch.cat([mm_value, other_value], dim=0)
        else:
            raise ValueError(f"Invalid {type(mm_value)=}, {type(other_value)=}")

        output_dict[key] = merged_value
    return dict(**output_dict, **other)


def _preprocess_multi_modal_inputs(prompt_str, processor, **kwargs):
    if processor is None or "multi_modal_data" not in kwargs:
        return prompt_str, prompt_str, {}

    vllm_input_prompt = prompt_str.replace('<image>', '<|vision_start|><|image_pad|><|vision_end|>')
    input_mm_data = kwargs.get("multi_modal_data", {"image": []})
    max_pixels = kwargs.get("max_pixels", 76800)
    min_pixels = kwargs.get("min_pixels", 1024)
    
    image_info_list = []
    for img in input_mm_data["image"]:
        buf = io.BytesIO()
        img.save(buf, format='PNG')
        png_bytes = buf.getvalue()
        buf.close()
        img_info = {"bytes": png_bytes, "max_pixels": max_pixels, "min_pixels": min_pixels}
        image_info_list.append(img_info)

    input_mm_data["image"] = [process_image(img) for img in image_info_list]
    model_inputs = processor(text=[vllm_input_prompt], images=input_mm_data["image"], return_tensors="pt")
    input_ids = model_inputs.pop("input_ids")[0]
    attention_mask = model_inputs.pop("attention_mask")[0]

    if "second_per_grid_ts" in model_inputs:
        model_inputs.pop("second_per_grid_ts")

    mm_inputs = dict(model_inputs)
    return vllm_input_prompt, input_ids, mm_inputs


def _capture_recovery_snapshot(
    *,
    state_id,
    distance_to_goal,
    env_local_step,
    env_local_turn,
    navigation_state=None,
    vllm_input,
    running_state,
    running_action_mask,
    running_attn_mask,
    reward_tensor,
    mm_input,
    tool_call_cnt,
    episode_len,
):
    if not state_id:
        raise ValueError("Recovery snapshot requires a valid environment state ID")
    return {
        "state_id": state_id,
        "distance_to_goal": float(distance_to_goal),
        "env_local_step": int(env_local_step),
        "env_local_turn": int(env_local_turn),
        "navigation_state": deepcopy(navigation_state or {}),
        "vllm_input": deepcopy(vllm_input),
        "running_state": running_state.clone(),
        "running_action_mask": running_action_mask.clone(),
        "running_attn_mask": running_attn_mask.clone(),
        "reward_tensor": reward_tensor.clone(),
        "mm_input": deepcopy(mm_input),
        "tool_call_cnt": int(tool_call_cnt),
        "episode_len": int(episode_len),
    }


def _select_sgca_pair_insertion_target(
    *,
    source_idx,
    rollout_n,
    task_success_list,
    reward_tensor_list,
    protected_indices,
    reserved_indices,
):
    """Keep the original bad suffix and insert the recovery into a sibling slot.

    This makes the same-hard-state counterfactual comparison visible to GRPO
    when the group has a non-successful spare rollout. If no safe sibling exists,
    callers should fall back to replacing the source rollout.
    """

    source_idx = int(source_idx)
    rollout_n = int(rollout_n)
    if rollout_n <= 1:
        return source_idx
    group_start = (source_idx // rollout_n) * rollout_n
    group_end = min(len(task_success_list), group_start + rollout_n)
    candidates = []
    protected_indices = set(protected_indices)
    reserved_indices = set(reserved_indices)
    for candidate_idx in range(group_start, group_end):
        if candidate_idx == source_idx:
            continue
        if candidate_idx in protected_indices or candidate_idx in reserved_indices:
            continue
        if bool(task_success_list[candidate_idx]):
            continue
        score = float(reward_tensor_list[candidate_idx].sum().item())
        candidates.append((score, candidate_idx))
    if not candidates:
        return source_idx
    return min(candidates, key=lambda item: (item[0], item[1]))[1]


def _apply_suffix_level_signal(
    *,
    reward_tensor,
    action_mask,
    start_index,
    total_signal,
    decay=0.9,
    normalize=True,
    max_tokens=256,
):
    """Distribute bounded local credit over sampled suffix action tokens."""

    total_signal = float(total_signal)
    if total_signal == 0.0:
        return 0
    start_index = max(0, int(start_index))
    if start_index >= int(action_mask.shape[-1]):
        return 0
    suffix_mask = action_mask[start_index:] > 0
    relative_positions = torch.where(suffix_mask)[0]
    if relative_positions.numel() == 0:
        return 0
    if int(max_tokens) > 0 and relative_positions.numel() > int(max_tokens):
        relative_positions = relative_positions[: int(max_tokens)]
    positions = relative_positions + start_index
    weights = compute_suffix_credit_weights(
        int(positions.numel()),
        decay=float(decay),
        normalize=bool(normalize),
    )
    for position, weight in zip(positions.tolist(), weights):
        reward_tensor[int(position)] += total_signal * float(weight)
    return int(positions.numel())


def agent_rollout_loop(config, vllm_engine, vllm_inputs, prompts, multi_modal_inputs, sampling_params):
    from vllm.distributed import parallel_state as vllm_ps

    agent_sampling_params = sampling_params.clone()
    agent_sampling_params.detokenize = True
    agent_sampling_params.skip_special_tokens = False
    agent_sampling_params.spaces_between_special_tokens = False
    agent_sampling_params.n = 1
    agent_sampling_params.include_stop_str_in_output = True
    sapo_cfg = config.agent.get('sapo', {})
    sapo_enabled = bool(sapo_cfg.get('enabled', False))
    sapo_records = [[] for _ in range(len(vllm_inputs) * int(sampling_params.n))]
    if sapo_enabled:
        from verl.trainer.ppo.sapo import ReservedValueLogitsProcessor, assert_no_value_tokens
        from verl.trainer.ppo.sapo_rollout import pack_turns, termination_type
        if int(sampling_params.n) != 1 or config.agent.enable_dynamic_sampling or config.agent.enable_fallback:
            raise ValueError('SAPO requires n=1, no dynamic resampling and no expert fallback')
        reserved_ids = [int(sapo_cfg.value_positive_token_id), int(sapo_cfg.value_negative_token_id)]
        agent_sampling_params.logits_processors = list(agent_sampling_params.logits_processors or []) + [ReservedValueLogitsProcessor(reserved_ids)]
    max_generated_tokens = min(config.agent.single_response_max_tokens, config.response_length)
    agent_sampling_params.max_tokens = max_generated_tokens

    # support custom stop specified in dataset, like </search>, ```, etc.
    custom_stop = list(config.agent.custom_stop)
    if custom_stop:
        prev_stop = sampling_params.stop if sampling_params.stop else []
        agent_sampling_params.stop = prev_stop + custom_stop
        print(f' [DEBUG stop] {type(prev_stop)=}, {type(custom_stop)=}, {type(agent_sampling_params.stop)=}')

    # Refer to: https://github.com/vllm-project/vllm/issues/1728
    # and https://github.com/vllm-project/vllm/issues/15976
    # def process_bad_tokens(token_ids, logits, exclude_token_ids=[]):
    #     for token_id in exclude_token_ids:
    #         logits[token_id] = -9999.999
    #     return logits

    # # NOTE: tmp for visual agent!
    # exclude_func = partial(process_bad_tokens, exclude_token_ids=[
    #     151643,    # <|endoftext|>
    #     151644,    # <|im_start|>
    # ])
    # agent_sampling_params.logits_processors = [exclude_func]
    # agent_sampling_params.bad_words = ["<|endoftext|>", "<|im_start|>"]

    tokenizer = hf_tokenizer(config.agent.vl_model_path)
    processor = hf_processor(config.agent.vl_model_path)
    is_validate = prompts.meta_info.get("validate", False)
    ract_cfg = config.agent.get("causal_ract", {})
    ract_enabled = bool(ract_cfg.get("enable", False)) and not is_validate
    recovery_cfg = config.agent.get("recovery_sampling", {})
    rbs_cfg = config.agent.get("rbs", {})
    rbs_pair_enabled = bool(rbs_cfg.get("enable", False)) and not is_validate
    online_rbs_cfg = rbs_cfg.get("online", {})
    online_rbs_enabled = rbs_pair_enabled and bool(
        online_rbs_cfg.get("enable", False)
    )
    counterfactual_rbs_cfg = online_rbs_cfg.get("counterfactual", {})
    counterfactual_rbs_enabled = online_rbs_enabled and bool(
        counterfactual_rbs_cfg.get("enable", False)
    )
    maturation_cfg = counterfactual_rbs_cfg.get("maturation", {})
    maturation_enabled = counterfactual_rbs_enabled and bool(
        maturation_cfg.get("enable", False)
    )
    completion_cfg = maturation_cfg.get("completion", {})
    completion_enabled = maturation_enabled and bool(
        completion_cfg.get("enable", False)
    )
    prompt_rbs_state_types = [
        str(prompts[i].non_tensor_batch.get("rbs_state_type", "normal")).lower()
        for i in range(len(prompts))
    ]
    if rbs_pair_enabled:
        unknown_types = set(prompt_rbs_state_types) - {
            "normal",
            "recoverable_best",
        }
        if unknown_types:
            raise ValueError(f"unknown RBS state types: {sorted(unknown_types)}")
        if bool(config.agent.get("unmask_gt_actions", False)):
            raise ValueError("RBS requires unmask_gt_actions=false")
        if bool(config.agent.get("enable_fallback", False)):
            raise ValueError("RBS forbids expert fallback in the GRPO rollout")
        if bool(rbs_cfg.get("require_success_group", True)) and not bool(
            config.agent.get("enable_dynamic_sampling", False)
        ):
            raise ValueError(
                "RBS require_success_group=true requires dynamic sampling"
            )
    recovery_enabled = bool(recovery_cfg.get("enable", False)) and not is_validate
    if ract_enabled:
        incompatible = {
            "recovery_sampling": bool(recovery_cfg.get("enable", False)),
            "rbs": bool(rbs_cfg.get("enable", False)),
            "fallback": bool(config.agent.get("enable_fallback", False)),
            "gt_action_loss": bool(config.agent.get("unmask_gt_actions", False)),
        }
        enabled_incompatible = [
            name for name, enabled in incompatible.items() if enabled
        ]
        if enabled_incompatible:
            raise ValueError(
                "Causal-RACT must be isolated from existing interventions: "
                + ", ".join(enabled_incompatible)
            )
        if int(sampling_params.n) != 4:
            raise ValueError("Causal-RACT requires rollout.n=4")
        if int(ract_cfg.get("num_independent_roots", 3)) != 3 or int(
            ract_cfg.get("num_same_state_siblings", 1)
        ) != 1:
            raise ValueError("Causal-RACT v2 fixes 3 roots + 1 sibling")
        if int(config.agent.max_turn_budget) < 3:
            raise ValueError("Causal-RACT requires max_turn_budget >= 3")
        branch_fraction = float(ract_cfg.get("reachable_fraction", 0.5))
        if not 0.0 < branch_fraction <= 1.0:
            raise ValueError("causal_ract.reachable_fraction must be in (0, 1]")
        if int(ract_cfg.get("max_prebranch_turns", 6)) <= 0:
            raise ValueError("causal_ract.max_prebranch_turns must be positive")
    if online_rbs_enabled:
        if recovery_enabled:
            raise ValueError(
                "online RBS and legacy recovery_sampling cannot be enabled together"
            )
        if not bool(config.agent.get("enable_dynamic_sampling", False)):
            raise ValueError("online RBS requires enable_dynamic_sampling=true")
        expected_attempts = 2 if counterfactual_rbs_enabled else 1
        if int(config.agent.get("max_sample_attempts", 0)) != expected_attempts:
            raise ValueError(
                "counterfactual online RBS requires the official two retry "
                "rounds"
                if counterfactual_rbs_enabled
                else "buffered online RBS requires exactly one retry"
            )
        if any(state_type != "normal" for state_type in prompt_rbs_state_types):
            raise ValueError(
                "online RBS must start from normal episode-start prompts; "
                "recovery states are mined from policy rollouts and installed "
                "atomically from the online buffer"
            )
        if counterfactual_rbs_enabled:
            if int(sampling_params.n) != 4:
                raise ValueError(
                    "counterfactual online RBS requires rollout.n=4"
                )
            if bool(rbs_cfg.get("mask_zero_success_groups", False)):
                raise ValueError(
                    "counterfactual online RBS must keep official final 0/4 "
                    "groups in the policy loss"
                )
            if maturation_enabled:
                if not bool(rbs_cfg.get("collect_trace", False)):
                    raise ValueError("AMR requires rbs.collect_trace=true")
                if not bool(rbs_cfg.get("strict_replay_validation", False)):
                    raise ValueError(
                        "AMR requires strict physical/model replay validation"
                    )
                if int(
                    maturation_cfg.get("max_amr_groups_per_step", 1)
                ) != 1:
                    raise ValueError(
                        "first-version AMR permits exactly one group per step"
                    )
                if int(maturation_cfg.get("max_attempts", 2)) != 2:
                    raise ValueError("AMR max_attempts must remain 2")
                if completion_enabled:
                    if int(completion_cfg.get("max_attempts", 2)) != 2:
                        raise ValueError(
                            "goal-completion AMR max_attempts must remain 2"
                        )
                    if float(
                        completion_cfg.get("goal_distance", 3.0)
                    ) != 3.0:
                        raise ValueError(
                            "goal-completion v1 fixes the official success "
                            "radius at 3.0m"
                        )
                    if int(
                        completion_cfg.get("min_remaining_actions", 4)
                    ) < 4:
                        raise ValueError(
                            "goal-completion candidates require at least four "
                            "remaining actions"
                        )
                    if int(
                        completion_cfg.get("min_remaining_turns", 2)
                    ) < 2:
                        raise ValueError(
                            "goal-completion candidates require at least two "
                            "remaining turns"
                        )
        else:
            target_fraction = float(
                online_rbs_cfg.get("target_fraction", 0.25)
            )
            if not 0.0 <= target_fraction <= 1.0:
                raise ValueError("online RBS target_fraction must be in [0, 1]")
    recovery_strategy = str(recovery_cfg.get("strategy", "legacy")).lower()
    sgca_enabled = recovery_enabled and recovery_strategy in {
        "sgca",
        "sgca_grpo",
        "state_guided",
    }
    sgca_cfg = config.agent.get("sgca", {})
    use_clause_state = bool(sgca_cfg.get("use_clause_state", False))
    sgca_state_prompt_cfg = sgca_cfg.get("state_prompt", {})
    predicted_state_prompt_enabled = bool(
        sgca_state_prompt_cfg.get("enable", False)
        and str(sgca_state_prompt_cfg.get("source", "none")).lower() == "predicted"
    )
    state_aux_cfg = sgca_cfg.get("state_auxiliary", {})
    state_aux_enabled = bool(state_aux_cfg.get("enable", False))
    state_aux_scale = float(state_aux_cfg.get("scale", 0.2))
    state_aux_invalid_penalty = float(state_aux_cfg.get("invalid_penalty", 0.05))
    state_consistency_cfg = sgca_cfg.get("state_consistency", {})
    state_consistency_enabled = bool(state_consistency_cfg.get("enable", False))
    state_consistency_scale = float(state_consistency_cfg.get("scale", 0.05))
    state_consistency_clause_mono_scale = float(
        state_consistency_cfg.get("clause_mono_scale", 0.05)
    )
    state_action_il_cfg = config.agent.get("state_action_imitation", {})
    state_action_il_enabled = bool(
        state_action_il_cfg.get("enable", False)
    ) and not is_validate
    state_action_il_token_reward = float(
        state_action_il_cfg.get("token_reward", 0.0)
    )
    state_action_il_include_env_reward = bool(
        state_action_il_cfg.get("include_env_reward", False)
    )
    state_action_free_eval_cfg = state_action_il_cfg.get("free_run_eval", {})
    state_action_free_eval_enabled = bool(
        state_action_free_eval_cfg.get("enable", False)
    )
    state_action_free_eval_interval = max(
        1, int(state_action_free_eval_cfg.get("interval", 8))
    )
    state_action_free_eval_max_items = max(
        0, int(state_action_free_eval_cfg.get("max_items_per_turn", 2))
    )
    if ract_enabled and (
        state_action_il_enabled
        or predicted_state_prompt_enabled
        or state_aux_enabled
        or state_consistency_enabled
    ):
        raise ValueError(
            "Causal-RACT v2 forbids state-action IL and auxiliary/state-prompt "
            "rewards so its continuous return remains the official ActiveVLN reward"
        )
    if state_action_il_enabled:
        # Phase-1 is supervised warmup.  Recovery/CCA stays a Phase-2 mechanism
        # so the source of learning signal is clean and easy to ablate.
        recovery_enabled = False
        sgca_enabled = False
    if multi_modal_inputs is not None:
        multi_modal_inputs = multi_modal_inputs.tolist()
    else:
        multi_modal_inputs = [{}] * len(vllm_inputs)

    batch_size = len(vllm_inputs)
    progress_labels = sorted(VALID_PROGRESS_BUCKETS)
    route_labels = sorted(VALID_ROUTE_OFFSETS)
    target_labels = sorted(VALID_TARGET_DIRECTIONS)
    stop_labels = sorted(VALID_STOP_READINESS)
    vllm_input_list = []
    running_states = []
    running_action_masks = []
    running_attn_masks = []
    reward_tensor_list = []
    active_mask = []
    mm_input_list = []
    tool_call_cnt_list = []
    task_success_list = []
    info_list = []
    episode_len = [] # equals to the number of gt actions plus the number of generated actions
    recovery_records = []
    recovery_triggered_list = []
    recovery_accepted_list = []
    recovery_branch_success_list = []
    recovery_attempted_branches_list = []
    recovery_successful_branches_list = []
    recovery_regret_reduction_list = []
    recovery_extra_steps_list = []
    recovery_original_failed_list = []
    sgca_hard_score_list = []
    sgca_route_offset_risk_list = []
    sgca_preference_bonus_list = []
    sgca_counterfactual_delta_list = []
    sgca_preference_advantage_list = []
    sgca_original_penalty_list = []
    sgca_preference_margin_hit_list = []
    sgca_pair_retained_list = []
    sgca_suffix_credit_tokens_list = []
    sgca_suffix_credit_applied_list = []
    state_prediction_steps_list = []
    state_prediction_valid_list = []
    state_prediction_comparable_list = []
    state_progress_correct_list = []
    state_clause_correct_list = []
    state_route_offset_correct_list = []
    state_target_direction_correct_list = []
    state_stop_readiness_correct_list = []
    state_aux_reward_list = []
    free_state_steps_list = []
    free_state_valid_list = []
    free_state_comparable_list = []
    free_state_clause_correct_list = []
    free_state_progress_correct_list = []
    free_state_route_offset_correct_list = []
    free_state_target_direction_correct_list = []
    free_state_stop_readiness_correct_list = []
    free_action_steps_list = []
    free_action_valid_list = []
    free_action_expert_match_list = []
    label_progress_counts = {label: [] for label in progress_labels}
    label_route_counts = {label: [] for label in route_labels}
    label_target_counts = {label: [] for label in target_labels}
    label_stop_counts = {label: [] for label in stop_labels}
    label_num_clauses_sum_list = []
    label_num_clauses_count_list = []
    route_label_counts = {label: [] for label in route_labels}
    route_correct_counts = {label: [] for label in route_labels}
    target_label_counts = {label: [] for label in target_labels}
    target_pred_counts = {label: [] for label in target_labels}
    target_tp_counts = {label: [] for label in target_labels}
    stop_yes_label_list = []
    stop_yes_pred_list = []
    stop_yes_tp_list = []
    state_consistency_wrong_stop_list = []
    state_consistency_premature_stop_list = []
    state_consistency_direction_mismatch_list = []
    state_consistency_clause_regression_list = []
    state_consistency_reward_list = []
    sgca_semantic_stagnation_list = []
    sgca_semantic_regression_list = []
    sgca_premature_stop_by_clause_list = []
    sgca_semantic_hard_score_list = []
    sgca_semantic_progress_gain_original_list = []
    sgca_semantic_progress_gain_recovery_list = []
    sgca_semantic_progress_delta_list = []
    current_navigation_state_list = []
    last_predicted_clause_idx_list = []
    reference_action_list = []
    state_action_il_loss_mask_list = []
    state_action_il_steps_list = []
    state_action_il_tokens_list = []
    state_action_il_active_list = []
    replay_prefix_token_count_list = []
    rbs_is_sample_list = []
    rbs_group_accepted_list = []
    dynamic_resample_rounds_list = []
    discarded_sampling_policy_tokens_list = []
    discarded_simulator_actions_list = []
    policy_turn_boundary_ends_list = []
    ract_tree_id_list = []
    ract_child_id_list = []
    ract_branch_stratum_list = []
    ract_branch_target_turn_list = []
    ract_branch_propensity_list = []
    ract_branch_reached_list = []
    ract_branch_token_start_list = []
    ract_decode_seed_list = []
    ract_decode_seed_trace_list = []
    ract_physical_state_key_list = []
    ract_policy_context_hash_list = []
    ract_decoded_tokens_list = []
    ract_context_tokens_list = []
    ract_simulator_actions_list = []
    ract_decode_seconds_list = []
    ract_env_seconds_list = []

    env = ParallelVlnceEnv(config.agent, tokenizer, processor)
    observations, rewards, dones, infos = env.reset(prompts, vllm_inputs, n=sampling_params.n)

    # interleaving inputs if sampling_params.n > 1
    ract_global_step = int(prompts.meta_info.get("global_step", -1))
    ract_base_seed = int(ract_cfg.get("seed", 2026))
    for i in range(batch_size):
        for local_rollout_idx in range(sampling_params.n):
            vllm_input_list.append(deepcopy(vllm_inputs[i]))
            prompt_ids = prompts.batch['input_ids'][i, :].clone()
            running_states.append(prompt_ids)
            prompt_mask = prompts.batch['attention_mask'][i, :].clone()
            running_action_masks.append(prompt_mask)
            running_attn_masks.append(prompt_mask)
            reward_tensor = torch.zeros_like(prompt_ids, dtype=torch.float)
            reward_tensor_list.append(reward_tensor)
            active_mask.append(True)
            mm_input_list.append(deepcopy(multi_modal_inputs[i]))
            tool_call_cnt_list.append(0)
            task_success_list.append(False)
            info_list.append({})
            episode_len.append(len(prompts[i].non_tensor_batch.get('history_actions')))
            recovery_records.append(None)
            recovery_triggered_list.append(False)
            recovery_accepted_list.append(False)
            recovery_branch_success_list.append(False)
            recovery_attempted_branches_list.append(0)
            recovery_successful_branches_list.append(0)
            recovery_regret_reduction_list.append(0.0)
            recovery_extra_steps_list.append(0)
            recovery_original_failed_list.append(False)
            sgca_hard_score_list.append(0.0)
            sgca_route_offset_risk_list.append(0.0)
            sgca_preference_bonus_list.append(0.0)
            sgca_counterfactual_delta_list.append(0.0)
            sgca_preference_advantage_list.append(0.0)
            sgca_original_penalty_list.append(0.0)
            sgca_preference_margin_hit_list.append(0.0)
            sgca_pair_retained_list.append(0.0)
            sgca_suffix_credit_tokens_list.append(0)
            sgca_suffix_credit_applied_list.append(0.0)
            state_prediction_steps_list.append(0)
            state_prediction_valid_list.append(0)
            state_prediction_comparable_list.append(0)
            state_progress_correct_list.append(0.0)
            state_clause_correct_list.append(0.0)
            state_route_offset_correct_list.append(0.0)
            state_target_direction_correct_list.append(0.0)
            state_stop_readiness_correct_list.append(0.0)
            state_aux_reward_list.append(0.0)
            free_state_steps_list.append(0)
            free_state_valid_list.append(0)
            free_state_comparable_list.append(0)
            free_state_clause_correct_list.append(0.0)
            free_state_progress_correct_list.append(0.0)
            free_state_route_offset_correct_list.append(0.0)
            free_state_target_direction_correct_list.append(0.0)
            free_state_stop_readiness_correct_list.append(0.0)
            free_action_steps_list.append(0)
            free_action_valid_list.append(0)
            free_action_expert_match_list.append(0.0)
            for label in progress_labels:
                label_progress_counts[label].append(0)
            for label in route_labels:
                label_route_counts[label].append(0)
                route_label_counts[label].append(0)
                route_correct_counts[label].append(0)
            for label in target_labels:
                label_target_counts[label].append(0)
                target_label_counts[label].append(0)
                target_pred_counts[label].append(0)
                target_tp_counts[label].append(0)
            for label in stop_labels:
                label_stop_counts[label].append(0)
            label_num_clauses_sum_list.append(0.0)
            label_num_clauses_count_list.append(0.0)
            stop_yes_label_list.append(0)
            stop_yes_pred_list.append(0)
            stop_yes_tp_list.append(0)
            state_consistency_wrong_stop_list.append(0.0)
            state_consistency_premature_stop_list.append(0.0)
            state_consistency_direction_mismatch_list.append(0.0)
            state_consistency_clause_regression_list.append(0.0)
            state_consistency_reward_list.append(0.0)
            sgca_semantic_stagnation_list.append(0.0)
            sgca_semantic_regression_list.append(0.0)
            sgca_premature_stop_by_clause_list.append(0.0)
            sgca_semantic_hard_score_list.append(0.0)
            sgca_semantic_progress_gain_original_list.append(0.0)
            sgca_semantic_progress_gain_recovery_list.append(0.0)
            sgca_semantic_progress_delta_list.append(0.0)
            current_navigation_state_list.append({})
            last_predicted_clause_idx_list.append(None)
            full_gt_actions = prompts[i].non_tensor_batch.get("full_gt_action_seqs")
            if isinstance(full_gt_actions, np.ndarray):
                full_gt_actions = full_gt_actions.tolist()
            reference_action_list.append(
                [str(action) for action in (full_gt_actions or [])]
            )
            state_action_il_loss_mask_list.append(
                torch.zeros_like(prompt_ids, dtype=torch.int64)
            )
            state_action_il_steps_list.append(0)
            state_action_il_tokens_list.append(0)
            state_action_il_active_list.append(0.0)
            replay_prefix_token_count_list.append(0)
            is_rbs_sample = prompt_rbs_state_types[i] == "recoverable_best"
            rbs_is_sample_list.append(is_rbs_sample)
            rbs_group_accepted_list.append(not is_rbs_sample)
            dynamic_resample_rounds_list.append(0)
            discarded_sampling_policy_tokens_list.append(0)
            discarded_simulator_actions_list.append(0)
            policy_turn_boundary_ends_list.append([])
            # Three independent roots preserve most of official GRPO's root
            # diversity.  The fourth environment shadows root 2 until a
            # precommitted state and then becomes its IID sibling.
            tree_id = min(int(local_rollout_idx), 2)
            child_id = 1 if int(local_rollout_idx) == 3 else 0
            ract_tree_id_list.append(tree_id if ract_enabled else -1)
            ract_child_id_list.append(child_id if ract_enabled else -1)
            if ract_enabled and tree_id == 2:
                gt_action_count = len(reference_action_list[-1])
                gt_turns = max(
                    1,
                    int(
                        math.ceil(
                            gt_action_count
                            / max(1, int(config.agent.max_actions_per_step))
                        )
                    ),
                )
                reachable_turns = max(
                    1,
                    int(
                        math.ceil(
                            gt_turns
                            * float(ract_cfg.get("reachable_fraction", 0.5))
                        )
                    ),
                )
                reachable_turns = min(
                    reachable_turns,
                    int(ract_cfg.get("max_prebranch_turns", 6)),
                )
                plan = make_branch_plan(
                    base_seed=ract_base_seed,
                    global_step=ract_global_step,
                    prompt_index=i,
                    tree_id=tree_id,
                    max_turns=int(config.agent.max_turn_budget),
                    reachable_turns=reachable_turns,
                )
                ract_branch_stratum_list.append(plan.stratum)
                ract_branch_target_turn_list.append(plan.target_turn)
                ract_branch_propensity_list.append(plan.propensity)
            else:
                ract_branch_stratum_list.append(-1)
                ract_branch_target_turn_list.append(-1)
                ract_branch_propensity_list.append(0.0)
            ract_branch_reached_list.append(False)
            ract_branch_token_start_list.append(-1)
            ract_decode_seed_list.append(-1)
            ract_decode_seed_trace_list.append([])
            ract_physical_state_key_list.append("")
            ract_policy_context_hash_list.append("")
            ract_decoded_tokens_list.append(0)
            ract_context_tokens_list.append(0)
            ract_simulator_actions_list.append(0)
            ract_decode_seconds_list.append(0.0)
            ract_env_seconds_list.append(0.0)

    def _record_label_distribution(idx, oracle_state):
        oracle_state = dict(oracle_state or {})
        progress = str(oracle_state.get("progress_bucket", "")).upper()
        route = str(oracle_state.get("route_offset", "")).lower()
        target = str(oracle_state.get("target_direction", "")).lower()
        stop = str(oracle_state.get("stop_readiness", "")).lower()
        if progress in label_progress_counts:
            label_progress_counts[progress][idx] += 1
        if route in label_route_counts:
            label_route_counts[route][idx] += 1
        if target in label_target_counts:
            label_target_counts[target][idx] += 1
        if stop in label_stop_counts:
            label_stop_counts[stop][idx] += 1
        num_clauses = oracle_state.get("num_clauses")
        try:
            num_clauses = int(num_clauses)
        except (TypeError, ValueError):
            num_clauses = 0
        if num_clauses > 0:
            label_num_clauses_sum_list[idx] += float(num_clauses)
            label_num_clauses_count_list[idx] += 1.0

    def _record_free_prediction(
        idx,
        text,
        oracle_state,
        *,
        expected_actions=None,
        parsed_actions=None,
        actions_valid=None,
    ):
        predicted_state = parse_predicted_navigation_state(text)
        score = score_predicted_navigation_state(
            predicted_state=predicted_state,
            oracle_state=oracle_state,
            reward_scale=0.0,
            invalid_penalty=0.0,
        )
        free_state_steps_list[idx] += 1
        free_state_valid_list[idx] += int(score.valid)
        free_state_comparable_list[idx] += int(score.comparable)
        free_state_clause_correct_list[idx] += score.clause_correct
        free_state_progress_correct_list[idx] += score.progress_correct
        free_state_route_offset_correct_list[idx] += score.route_offset_correct
        free_state_target_direction_correct_list[idx] += score.target_direction_correct
        free_state_stop_readiness_correct_list[idx] += score.stop_readiness_correct
        _record_label_distribution(idx, oracle_state)

        oracle_state = dict(oracle_state or {})
        route = str(oracle_state.get("route_offset", "")).lower()
        if route in route_label_counts:
            route_label_counts[route][idx] += 1
            route_correct_counts[route][idx] += int(
                str(predicted_state.get("route_offset", "")).lower() == route
            )
        target = str(oracle_state.get("target_direction", "")).lower()
        pred_target = str(predicted_state.get("target_direction", "")).lower()
        if target in target_label_counts:
            target_label_counts[target][idx] += 1
        if pred_target in target_pred_counts:
            target_pred_counts[pred_target][idx] += 1
        if target in target_tp_counts and pred_target == target:
            target_tp_counts[target][idx] += 1
        stop_label_yes = str(oracle_state.get("stop_readiness", "")).lower() == "stop_yes"
        stop_pred_yes = str(predicted_state.get("stop_readiness", "")).lower() == "stop_yes"
        stop_yes_label_list[idx] += int(stop_label_yes)
        stop_yes_pred_list[idx] += int(stop_pred_yes)
        stop_yes_tp_list[idx] += int(stop_label_yes and stop_pred_yes)

        if parsed_actions is None or actions_valid is None:
            parsed_actions, actions_valid = _parse_free_actions(
                text,
                action_sep=str(config.agent.action_sep),
                max_actions=int(config.agent.max_actions_per_step),
                action_space="r2r",
            )
        if expected_actions is not None:
            expected_actions = [str(action) for action in expected_actions]
            free_action_steps_list[idx] += 1
            free_action_valid_list[idx] += int(bool(actions_valid))
            free_action_expert_match_list[idx] += _actions_exact_match(
                list(parsed_actions or []),
                expected_actions,
            )
        return predicted_state

    def _reset_rollout_diagnostics(idx):
        state_prediction_steps_list[idx] = 0
        state_prediction_valid_list[idx] = 0
        state_prediction_comparable_list[idx] = 0
        state_progress_correct_list[idx] = 0.0
        state_clause_correct_list[idx] = 0.0
        state_route_offset_correct_list[idx] = 0.0
        state_target_direction_correct_list[idx] = 0.0
        state_stop_readiness_correct_list[idx] = 0.0
        state_aux_reward_list[idx] = 0.0
        free_state_steps_list[idx] = 0
        free_state_valid_list[idx] = 0
        free_state_comparable_list[idx] = 0
        free_state_clause_correct_list[idx] = 0.0
        free_state_progress_correct_list[idx] = 0.0
        free_state_route_offset_correct_list[idx] = 0.0
        free_state_target_direction_correct_list[idx] = 0.0
        free_state_stop_readiness_correct_list[idx] = 0.0
        free_action_steps_list[idx] = 0
        free_action_valid_list[idx] = 0
        free_action_expert_match_list[idx] = 0.0
        for counts in (
            label_progress_counts,
            label_route_counts,
            label_target_counts,
            label_stop_counts,
            route_label_counts,
            route_correct_counts,
            target_label_counts,
            target_pred_counts,
            target_tp_counts,
        ):
            for values in counts.values():
                values[idx] = 0
        label_num_clauses_sum_list[idx] = 0.0
        label_num_clauses_count_list[idx] = 0.0
        stop_yes_label_list[idx] = 0
        stop_yes_pred_list[idx] = 0
        stop_yes_tp_list[idx] = 0
        state_consistency_wrong_stop_list[idx] = 0.0
        state_consistency_premature_stop_list[idx] = 0.0
        state_consistency_direction_mismatch_list[idx] = 0.0
        state_consistency_clause_regression_list[idx] = 0.0
        state_consistency_reward_list[idx] = 0.0
        sgca_semantic_stagnation_list[idx] = 0.0
        sgca_semantic_regression_list[idx] = 0.0
        sgca_premature_stop_by_clause_list[idx] = 0.0
        sgca_semantic_hard_score_list[idx] = 0.0
        sgca_semantic_progress_gain_original_list[idx] = 0.0
        sgca_semantic_progress_gain_recovery_list[idx] = 0.0
        sgca_semantic_progress_delta_list[idx] = 0.0
        last_predicted_clause_idx_list[idx] = None

    pg = vllm_ps.get_tp_group()
    max_total_length = config.prompt_length + config.response_length

    # handle gt actions
    for idx, obs in enumerate(observations):
        assert 'prompt_token_ids_vllm' in obs.keys() and 'prompt_token_ids_model' in obs.keys()
        obs_token_ids_vllm = obs['prompt_token_ids_vllm']
        obs_token_ids_model = obs['prompt_token_ids_model'].to(running_states[idx].device)

        if len(vllm_input_list[idx]['prompt_token_ids']) + len(obs_token_ids_vllm) >= max_total_length:
            assert False
        if running_states[idx].shape[-1] + len(obs_token_ids_model) >= max_total_length:
            assert False

        vllm_input_list[idx]['prompt_token_ids'] = _concat_vllm_input(
            vllm_input_list[idx]['prompt_token_ids'], 
            obs_token_ids_vllm,
            tokenizer=tokenizer,
        )

        prefix_start = running_states[idx].shape[-1]
        running_states[idx] = torch.cat([running_states[idx], obs_token_ids_model])
        obs_reward = torch.zeros(len(obs_token_ids_model), dtype=torch.float, device=reward_tensor_list[idx].device)
        reward_tensor_list[idx] = torch.cat([reward_tensor_list[idx], obs_reward], dim=-1)
        state_action_il_loss_mask_list[idx] = torch.cat(
            [
                state_action_il_loss_mask_list[idx],
                torch.zeros(
                    len(obs_token_ids_model),
                    dtype=torch.int64,
                    device=state_action_il_loss_mask_list[idx].device,
                ),
            ]
        )
        if not config.agent.get('unmask_gt_actions', False):
            obs_mask = torch.zeros(len(obs_token_ids_model), dtype=torch.int64, device=running_action_masks[idx].device)
            running_action_masks[idx] = torch.cat([running_action_masks[idx], obs_mask])
        else:
            running_action_masks[idx] = torch.cat([running_action_masks[idx], obs["response_mask"].to(running_action_masks[idx].device)])
        attn_mask = torch.ones(len(obs_token_ids_model), dtype=torch.int64, device=running_attn_masks[idx].device)
        running_attn_masks[idx] = torch.cat([running_attn_masks[idx], attn_mask])
        prefix_end = running_states[idx].shape[-1]
        if rbs_pair_enabled:
            replay_prefix_token_count_list[idx] = int(prefix_end - prefix_start)
            if torch.any(running_action_masks[idx][prefix_start:prefix_end] != 0):
                raise RuntimeError(
                    "Replay prefix tokens must be masked before rollout generation"
                )

        mm_data = obs.get('multi_modal_data', {})
        if 'image' in mm_data.keys():
            if 'multi_modal_data' not in vllm_input_list[idx].keys():
                vllm_input_list[idx]['multi_modal_data'] = {"image": []}
            if 'image' not in vllm_input_list[idx]['multi_modal_data'].keys():
                vllm_input_list[idx]['multi_modal_data']['image'] = []
            vllm_input_list[idx]['multi_modal_data']['image'] += mm_data['image']

        mm_input = obs.get('multi_modal_inputs', {})
        if mm_input:
            mm_input_list[idx] = _merge_multi_modal_inputs(mm_input_list[idx], mm_input)

        if running_states[idx].shape[-1] >= max_total_length or len(vllm_input_list[idx]['prompt_token_ids']) >= max_total_length:
            assert False

        if recovery_enabled:
            reset_info = infos[idx]
            initial_navigation_state = reset_info.get("navigation_state", {})
            current_navigation_state_list[idx] = initial_navigation_state
            snapshot = _capture_recovery_snapshot(
                state_id=reset_info["state_id"],
                distance_to_goal=reset_info["distance_to_goal"],
                env_local_step=reset_info["env_local_step"],
                env_local_turn=reset_info["env_local_turn"],
                navigation_state=initial_navigation_state,
                vllm_input=vllm_input_list[idx],
                running_state=running_states[idx],
                running_action_mask=running_action_masks[idx],
                running_attn_mask=running_attn_masks[idx],
                reward_tensor=reward_tensor_list[idx],
                mm_input=mm_input_list[idx],
                tool_call_cnt=tool_call_cnt_list[idx],
                episode_len=episode_len[idx],
            )
            recovery_records[idx] = {
                "start_distance": float(reset_info["distance_to_goal"]),
                "best_distance": float(reset_info["distance_to_goal"]),
                "best_step": int(reset_info["env_local_step"]),
                "best_snapshot": snapshot,
                "latest_snapshot": snapshot,
                "hard_snapshot": None,
                "hard_decision": None,
                "last_distance": float(reset_info["distance_to_goal"]),
                "last_progress": float(
                    initial_navigation_state.get("progress_ratio", 0.0)
                ),
                "last_navigation_state": initial_navigation_state,
                "final_info": None,
            }
        elif infos[idx].get("navigation_state"):
            current_navigation_state_list[idx] = infos[idx]["navigation_state"]

    if state_action_il_enabled:
        max_actions_per_step = int(config.agent.max_actions_per_step)
        action_sep = str(config.agent.action_sep)
        expert_action_list = []
        expert_cursor_list = []
        n_rollouts = int(sampling_params.n)

        for idx in range(batch_size * n_rollouts):
            source_prompt_idx = idx // n_rollouts
            prompt_item = prompts[source_prompt_idx]
            full_gt_actions = prompt_item.non_tensor_batch.get("full_gt_action_seqs")
            history_actions = prompt_item.non_tensor_batch.get("history_actions")
            if full_gt_actions is None or history_actions is None:
                raise RuntimeError(
                    "state_action_imitation requires full_gt_action_seqs and history_actions"
                )
            if isinstance(full_gt_actions, np.ndarray):
                full_gt_actions = full_gt_actions.tolist()
            if isinstance(history_actions, np.ndarray):
                history_actions = history_actions.tolist()
            full_gt_actions = [str(action) for action in full_gt_actions]
            history_actions = [str(action) for action in history_actions]
            remaining_actions = full_gt_actions[len(history_actions):]
            if not remaining_actions or remaining_actions[-1] != "stop":
                remaining_actions = list(remaining_actions) + ["stop"]
            expert_action_list.append(remaining_actions)
            expert_cursor_list.append(0)
            state_action_il_active_list[idx] = 1.0

        for il_turn in range(config.agent.max_turn_budget + 1):
            print(
                " [Trajectory Rollout (State-Action IL)] "
                f"turn={il_turn}, bz={batch_size}, n={sampling_params.n}, "
                f"num_active={sum(active_mask)}"
            )
            if sum(active_mask) == 0:
                break

            active_indices = [
                idx for idx, is_active in enumerate(active_mask) if is_active
            ]
            if (
                state_action_free_eval_enabled
                and state_action_free_eval_max_items > 0
                and il_turn % state_action_free_eval_interval == 0
            ):
                eval_indices = active_indices[:state_action_free_eval_max_items]
                eval_inputs = [vllm_input_list[idx] for idx in eval_indices]
                eval_outputs = vllm_engine.generate(
                    prompts=eval_inputs,
                    sampling_params=agent_sampling_params,
                    use_tqdm=False,
                )
                for idx, free_act in zip(eval_indices, eval_outputs):
                    cursor = int(expert_cursor_list[idx])
                    expected_actions = expert_action_list[idx][
                        cursor: cursor + max_actions_per_step
                    ]
                    if not expected_actions:
                        expected_actions = ["stop"]
                    _record_free_prediction(
                        idx,
                        free_act.outputs[0].text,
                        current_navigation_state_list[idx],
                        expected_actions=expected_actions,
                    )
            target_texts = []
            il_actions = []
            for idx in active_indices:
                actions = expert_action_list[idx]
                cursor = int(expert_cursor_list[idx])
                if cursor >= len(actions):
                    actions = list(actions) + ["stop"]
                    expert_action_list[idx] = actions
                step_actions = actions[cursor: cursor + max_actions_per_step]
                if not step_actions:
                    step_actions = ["stop"]
                target_text = format_state_action_target(
                    oracle_state=current_navigation_state_list[idx],
                    actions=step_actions,
                    action_sep=action_sep,
                    eos_token="<|im_end|>",
                    use_clause_state=use_clause_state,
                )
                token_ids = tokenizer.encode(target_text, add_special_tokens=False)
                if len(token_ids) == 0:
                    raise RuntimeError("State-action IL target produced empty token ids")
                target_texts.append(target_text)
                il_actions.append(
                    SimpleNamespace(
                        outputs=[
                            SimpleNamespace(
                                token_ids=token_ids,
                                text=target_text,
                                finish_reason="teacher_forced",
                            )
                        ]
                    )
                )

                parsed_target_state = parse_predicted_navigation_state(target_text)
                target_score = score_predicted_navigation_state(
                    predicted_state=parsed_target_state,
                    oracle_state=current_navigation_state_list[idx],
                    reward_scale=0.0,
                    invalid_penalty=0.0,
                )
                state_prediction_steps_list[idx] += 1
                state_prediction_valid_list[idx] += int(target_score.valid)
                state_prediction_comparable_list[idx] += int(target_score.comparable)
                state_progress_correct_list[idx] += target_score.progress_correct
                state_clause_correct_list[idx] += target_score.clause_correct
                state_route_offset_correct_list[idx] += target_score.route_offset_correct
                state_target_direction_correct_list[
                    idx
                ] += target_score.target_direction_correct
                state_stop_readiness_correct_list[
                    idx
                ] += target_score.stop_readiness_correct
                _record_label_distribution(idx, current_navigation_state_list[idx])

            if pg.is_first_rank:
                obs_results = env.step(active_indices, il_actions)
            else:
                obs_results = None
            obs_results = pg.broadcast_object(obs_results)
            observations, rewards, dones, infos = obs_results

            for idx, obs, act, rew, done, info in zip(
                active_indices,
                observations,
                il_actions,
                rewards,
                dones,
                infos,
            ):
                response_token_ids = torch.tensor(
                    act.outputs[0].token_ids,
                    dtype=torch.int64,
                    device=running_states[idx].device,
                )
                running_states[idx] = torch.cat([running_states[idx], response_token_ids])
                vllm_input_list[idx]["prompt_token_ids"] = _concat_vllm_input(
                    vllm_input_list[idx]["prompt_token_ids"],
                    response_token_ids,
                    tokenizer=tokenizer,
                )

                action_reward = torch.zeros_like(
                    response_token_ids,
                    dtype=torch.float,
                    device=reward_tensor_list[idx].device,
                )
                if state_action_il_token_reward != 0.0:
                    action_reward += state_action_il_token_reward
                if state_action_il_include_env_reward:
                    action_reward[-1] += rew
                reward_tensor_list[idx] = torch.cat([reward_tensor_list[idx], action_reward])

                action_mask = torch.ones_like(
                    response_token_ids,
                    dtype=torch.int64,
                    device=running_action_masks[idx].device,
                )
                running_action_masks[idx] = torch.cat(
                    [running_action_masks[idx], action_mask]
                )
                running_attn_masks[idx] = torch.cat(
                    [running_attn_masks[idx], action_mask]
                )
                state_action_il_loss_mask_list[idx] = torch.cat(
                    [
                        state_action_il_loss_mask_list[idx],
                        torch.ones_like(
                            response_token_ids,
                            dtype=torch.int64,
                            device=state_action_il_loss_mask_list[idx].device,
                        ),
                    ]
                )
                state_action_il_steps_list[idx] += 1
                state_action_il_tokens_list[idx] += int(response_token_ids.numel())

                expert_cursor_list[idx] = min(
                    int(expert_cursor_list[idx]) + max_actions_per_step,
                    len(expert_action_list[idx]),
                )

                if running_states[idx].shape[-1] >= max_total_length:
                    raise RuntimeError(
                        "State-action IL sequence exceeded max_total_length after target"
                    )

                if info["task_success"]:
                    task_success_list[idx] = True
                    if not done:
                        raise RuntimeError("Successful expert IL step must terminate")

                if done:
                    active_mask[idx] = False
                    info_list[idx] = {
                        **info,
                        "state_action_imitation": True,
                        "state_action_il_steps": state_action_il_steps_list[idx],
                        "state_action_il_tokens": state_action_il_tokens_list[idx],
                    }
                    continue

                tool_call_cnt_list[idx] += len(info["actions"])
                episode_len[idx] += len(info["actions"])

                if "prompt_token_ids_vllm" in obs and "prompt_token_ids_model" in obs:
                    obs_token_ids_vllm = obs["prompt_token_ids_vllm"]
                    obs_token_ids_model = obs["prompt_token_ids_model"].to(
                        running_states[idx].device
                    )
                    if (
                        len(vllm_input_list[idx]["prompt_token_ids"])
                        + len(obs_token_ids_vllm)
                        >= max_total_length
                        or running_states[idx].shape[-1] + len(obs_token_ids_model)
                        >= max_total_length
                    ):
                        raise RuntimeError(
                            "State-action IL sequence exceeded max_total_length after observation"
                        )

                    vllm_input_list[idx]["prompt_token_ids"] = _concat_vllm_input(
                        vllm_input_list[idx]["prompt_token_ids"],
                        obs_token_ids_vllm,
                        tokenizer=tokenizer,
                    )
                    running_states[idx] = torch.cat([running_states[idx], obs_token_ids_model])
                    obs_reward = torch.zeros(
                        len(obs_token_ids_model),
                        dtype=torch.float,
                        device=reward_tensor_list[idx].device,
                    )
                    reward_tensor_list[idx] = torch.cat(
                        [reward_tensor_list[idx], obs_reward],
                        dim=-1,
                    )
                    obs_mask = torch.zeros(
                        len(obs_token_ids_model),
                        dtype=torch.int64,
                        device=running_action_masks[idx].device,
                    )
                    running_action_masks[idx] = torch.cat(
                        [running_action_masks[idx], obs_mask]
                    )
                    running_attn_masks[idx] = torch.cat(
                        [running_attn_masks[idx], torch.ones_like(obs_mask)]
                    )
                    state_action_il_loss_mask_list[idx] = torch.cat(
                        [
                            state_action_il_loss_mask_list[idx],
                            torch.zeros_like(
                                obs_mask,
                                dtype=torch.int64,
                                device=state_action_il_loss_mask_list[idx].device,
                            ),
                        ]
                    )

                    mm_data = obs.get("multi_modal_data", {})
                    if "image" in mm_data:
                        if "multi_modal_data" not in vllm_input_list[idx]:
                            vllm_input_list[idx]["multi_modal_data"] = {"image": []}
                        vllm_input_list[idx]["multi_modal_data"].setdefault("image", [])
                        vllm_input_list[idx]["multi_modal_data"]["image"] += mm_data[
                            "image"
                        ]

                    mm_input = obs.get("multi_modal_inputs", {})
                    if mm_input:
                        mm_input_list[idx] = _merge_multi_modal_inputs(
                            mm_input_list[idx],
                            mm_input,
                        )

                if info.get("navigation_state"):
                    current_navigation_state_list[idx] = info["navigation_state"]

        if any(active_mask):
            unfinished = [idx for idx, is_active in enumerate(active_mask) if is_active]
            raise RuntimeError(
                f"State-action IL did not finish within max_turn_budget; unfinished={unfinished[:8]}"
            )

    ract_current_physical_signatures = []
    for info in infos:
        trace = info.get("replay_trace", [])
        ract_current_physical_signatures.append(
            deepcopy(trace[-1]) if trace else {}
        )
    if ract_enabled:
        for prompt_index in range(batch_size):
            group_start = prompt_index * 4
            for owner, shadow in ((group_start + 2, group_start + 3),):
                assert_physical_signatures_match(
                    ract_current_physical_signatures[owner],
                    ract_current_physical_signatures[shadow],
                    label="Causal-RACT initial sibling state",
                )
                owner_hash = _ract_model_context_sha256(
                    vllm_input_list[owner],
                    running_states[owner],
                    mm_input_list[owner],
                )
                shadow_hash = _ract_model_context_sha256(
                    vllm_input_list[shadow],
                    running_states[shadow],
                    mm_input_list[shadow],
                )
                if owner_hash != shadow_hash:
                    raise RuntimeError(
                        "Causal-RACT siblings have different initial policy contexts"
                    )

    for step in range(config.agent.max_turn_budget + 1):
        print(f' [Trajectory Rollout] turn={step}, bz={batch_size}, n={sampling_params.n}, num_active={sum(active_mask)}')
        if sum(active_mask) == 0:
            break

        active_indices = [idx for idx, is_active in enumerate(active_mask) if is_active]
        if ract_enabled:
            for prompt_index in range(batch_size):
                group_start = prompt_index * 4
                for owner, shadow in ((group_start + 2, group_start + 3),):
                    if (
                        not ract_branch_reached_list[owner]
                        and active_mask[owner] != active_mask[shadow]
                    ):
                        raise RuntimeError(
                            "Causal-RACT siblings diverged before their branch"
                        )
                    if (
                        active_mask[owner]
                        and not ract_branch_reached_list[owner]
                        and step == ract_branch_target_turn_list[owner]
                    ):
                        assert_physical_signatures_match(
                            ract_current_physical_signatures[owner],
                            ract_current_physical_signatures[shadow],
                            label="Causal-RACT pre-action branch state",
                        )
                        owner_hash = _ract_model_context_sha256(
                            vllm_input_list[owner],
                            running_states[owner],
                            mm_input_list[owner],
                        )
                        shadow_hash = _ract_model_context_sha256(
                            vllm_input_list[shadow],
                            running_states[shadow],
                            mm_input_list[shadow],
                        )
                        if owner_hash != shadow_hash:
                            raise RuntimeError(
                                "Causal-RACT policy histories differ at branch time"
                            )
                        state_key = str(
                            ract_current_physical_signatures[owner].get(
                                "state_key", ""
                            )
                        )
                        if not state_key:
                            raise RuntimeError(
                                "Causal-RACT branch state lacks a physical state key"
                            )
                        boundary = int(running_states[owner].shape[-1])
                        if int(running_states[shadow].shape[-1]) != boundary:
                            raise RuntimeError(
                                "Causal-RACT sibling token lengths differ at branch"
                            )
                        for idx in (owner, shadow):
                            ract_branch_reached_list[idx] = True
                            ract_branch_token_start_list[idx] = boundary
                            ract_physical_state_key_list[idx] = state_key
                            ract_policy_context_hash_list[idx] = owner_hash

        if ract_enabled:
            generation_indices = [
                idx
                for idx in active_indices
                if ract_child_id_list[idx] == 0
                or ract_branch_reached_list[idx]
            ]
        else:
            generation_indices = list(active_indices)
        active_vllm_inputs = [vllm_input_list[idx] for idx in generation_indices]
        active_pre_navigation_states = {
            idx: deepcopy(current_navigation_state_list[idx])
            for idx in active_indices
        }
        generation_sampling_params = agent_sampling_params
        if ract_enabled:
            generation_sampling_params = []
            for idx in generation_indices:
                prompt_index = idx // 4
                seed = make_rollout_seed(
                    base_seed=ract_base_seed,
                    global_step=ract_global_step,
                    prompt_index=prompt_index,
                    tree_id=ract_tree_id_list[idx],
                    child_id=ract_child_id_list[idx],
                    turn=step,
                )
                params = deepcopy(agent_sampling_params)
                params.seed = seed
                generation_sampling_params.append(params)
                ract_decode_seed_list[idx] = seed
                ract_decode_seed_trace_list[idx].append(seed)
                ract_context_tokens_list[idx] += len(
                    vllm_input_list[idx].get("prompt_token_ids", [])
                )
        decode_start = time.perf_counter()
        generated_actions = vllm_engine.generate(
            prompts=active_vllm_inputs,
            sampling_params=generation_sampling_params,
            use_tqdm=False
        )
        decode_seconds = time.perf_counter() - decode_start
        action_by_idx = dict(zip(generation_indices, generated_actions))
        if ract_enabled:
            per_request_decode_seconds = decode_seconds / max(
                1, len(generation_indices)
            )
            for idx, act in action_by_idx.items():
                ract_decoded_tokens_list[idx] += len(act.outputs[0].token_ids)
                ract_decode_seconds_list[idx] += per_request_decode_seconds
            for idx in active_indices:
                if idx not in action_by_idx:
                    owner = idx - 1
                    if ract_child_id_list[idx] != 1 or owner not in action_by_idx:
                        raise RuntimeError(
                            "Causal-RACT shared-prefix action has no owner"
                        )
                    action_by_idx[idx] = action_by_idx[owner]
        actions = [action_by_idx[idx] for idx in active_indices]
        if sapo_enabled:
            for action in actions:
                assert_no_value_tokens(action.outputs[0].token_ids, reserved_ids)
        state_aux_reward_by_idx = {}
        predicted_state_by_idx = {}
        if predicted_state_prompt_enabled:
            for idx, act in zip(active_indices, actions):
                predicted_state = parse_predicted_navigation_state(
                    act.outputs[0].text
                )
                predicted_state_by_idx[idx] = predicted_state
                score = score_predicted_navigation_state(
                    predicted_state=predicted_state,
                    oracle_state=active_pre_navigation_states.get(idx, {}),
                    reward_scale=state_aux_scale,
                    invalid_penalty=state_aux_invalid_penalty,
                )
                state_prediction_steps_list[idx] += 1
                state_prediction_valid_list[idx] += int(score.valid)
                state_prediction_comparable_list[idx] += int(score.comparable)
                state_progress_correct_list[idx] += score.progress_correct
                state_clause_correct_list[idx] += score.clause_correct
                state_route_offset_correct_list[idx] += score.route_offset_correct
                state_target_direction_correct_list[idx] += score.target_direction_correct
                state_stop_readiness_correct_list[idx] += score.stop_readiness_correct
                state_aux_reward_list[idx] += score.aux_reward
                if state_aux_enabled and not is_validate:
                    state_aux_reward_by_idx[idx] = score.aux_reward
        env_start = time.perf_counter()
        if pg.is_first_rank:
            obs_results = env.step(active_indices, actions)
        else:
            obs_results = None

        obs_results = pg.broadcast_object(obs_results)
        env_seconds = time.perf_counter() - env_start
        if ract_enabled:
            per_env_seconds = env_seconds / max(1, len(active_indices))
            for idx in active_indices:
                ract_env_seconds_list[idx] += per_env_seconds
        observations, rewards, dones, infos = obs_results


        for idx, obs, act, rew, done, info in zip(active_indices, observations, actions, rewards, dones, infos):
            # process response token ids
            response_token_ids = torch.tensor(act.outputs[0].token_ids, dtype=torch.int64, device=running_states[idx].device)
            if sapo_enabled:
                start = int(running_states[idx].numel())
                previous_steps = sum(row['env_actions'] for row in sapo_records[idx])
                executed = int(info['env_local_step']) - previous_steps
                if executed < 0:
                    raise ValueError('Environment step counter moved backwards')
                sapo_records[idx].append({
                    'turn_id': len(sapo_records[idx]), 'action_start': start,
                    'action_end': start + response_token_ids.numel(),
                    'observation_start': int(config.prompt_length) if not sapo_records[idx] else sapo_records[idx][-1]['action_end'],
                    'reward': float(rew), 'done': bool(done), 'env_actions': executed,
                    'termination_type': termination_type(done, info),
                    'environment_reason': str(info.get('end_reason', info.get('reason', ''))),
                })
                if config.get('sapo',{}).get('rcvt',{}).get('enabled',False):
                    sapo_records[idx][-1]['executed_actions']=list(info.get('actions',[]))
                    sapo_records[idx][-1]['distance_to_goal']=float(info['distance_to_goal'])
            # Preserve the exact final current-policy chunk boundary.  PAC
            # later masks only this chunk when it is a true successful STOP;
            # observation and replay-prefix tokens remain causal context only.
            info = {
                **info,
                "pac_last_policy_response_tokens": int(
                    response_token_ids.numel()
                ),
            }
            running_states[idx] = torch.cat([running_states[idx], response_token_ids])
            vllm_input_list[idx]['prompt_token_ids'] = _concat_vllm_input(
                vllm_input_list[idx]['prompt_token_ids'], 
                response_token_ids,
                tokenizer=tokenizer,
            )

            action_reward = torch.zeros_like(response_token_ids, dtype=torch.float, device=reward_tensor_list[idx].device)
            reward_tensor_list[idx] = torch.cat([reward_tensor_list[idx], action_reward])
            reward_tensor_list[idx][-1] += rew
            if idx in state_aux_reward_by_idx:
                reward_tensor_list[idx][-1] += float(state_aux_reward_by_idx[idx])
            if predicted_state_prompt_enabled:
                parsed_actions = [str(action) for action in info.get("actions", [])]
                expected_start = int(episode_len[idx])
                expected_actions = reference_action_list[idx][
                    expected_start: expected_start + len(parsed_actions)
                ]
                _record_free_prediction(
                    idx,
                    act.outputs[0].text,
                    active_pre_navigation_states.get(idx, {}),
                    expected_actions=expected_actions if expected_actions else None,
                    parsed_actions=parsed_actions,
                    actions_valid=bool(info.get("format_correct", True))
                    and len(parsed_actions) > 0,
                )
                consistency = evaluate_state_action_consistency(
                    predicted_state=predicted_state_by_idx.get(idx, {}),
                    actions=parsed_actions,
                    previous_clause_idx=last_predicted_clause_idx_list[idx],
                    scale=state_consistency_scale,
                    clause_mono_scale=state_consistency_clause_mono_scale,
                )
                if state_consistency_enabled and not is_validate:
                    reward_tensor_list[idx][-1] += consistency.reward
                state_consistency_wrong_stop_list[
                    idx
                ] += consistency.wrong_stop_by_stop_readiness
                state_consistency_premature_stop_list[
                    idx
                ] += consistency.premature_stop_by_clause
                state_consistency_direction_mismatch_list[
                    idx
                ] += consistency.target_direction_action_mismatch
                state_consistency_clause_regression_list[
                    idx
                ] += consistency.clause_regression
                state_consistency_reward_list[idx] += consistency.reward
                if predicted_state_by_idx.get(idx, {}).get("clause_valid"):
                    last_predicted_clause_idx_list[idx] = int(
                        predicted_state_by_idx[idx].get("clause_idx", 0)
                    )

            is_current_policy_sample = (
                not ract_enabled or idx in generation_indices
            )
            action_mask = torch.full_like(
                response_token_ids,
                fill_value=int(is_current_policy_sample),
                dtype=torch.int64,
                device=running_action_masks[idx].device,
            )
            running_action_masks[idx] = torch.cat([running_action_masks[idx], action_mask])
            running_attn_masks[idx] = torch.cat(
                [running_attn_masks[idx], torch.ones_like(action_mask)]
            )

            if ract_enabled:
                ract_simulator_actions_list[idx] += len(info.get("actions", []))
                signature = info.get("physical_state_signature")
                if not signature:
                    raise RuntimeError(
                        "Causal-RACT requires a physical signature after every turn"
                    )
                ract_current_physical_signatures[idx] = deepcopy(signature)

            # Ensure the last token is not obs
            if running_states[idx].shape[-1] >= max_total_length or len(vllm_input_list[idx]['prompt_token_ids']) >= max_total_length:
                assert False
            
            if info['task_success']:
                task_success_list[idx] = True
                assert done

            if recovery_enabled:
                recovery_records[idx]["final_info"] = deepcopy(info)

            if done:
                active_mask[idx] = False
                info_list[idx] = info
                continue
            
            tool_call_cnt_list[idx] += len(info['actions'])
            episode_len[idx] += len(info['actions'])

            # process obs tokens and images
            if 'prompt_token_ids_vllm' in obs.keys() and 'prompt_token_ids_model' in obs.keys():
                obs_token_ids_vllm = obs['prompt_token_ids_vllm']
                obs_token_ids_model = obs['prompt_token_ids_model'].to(running_states[idx].device)

                if len(vllm_input_list[idx]['prompt_token_ids']) + len(obs_token_ids_vllm) >= max_total_length:
                    assert False
                if running_states[idx].shape[-1] + len(obs_token_ids_model) >= max_total_length:
                    assert False

                vllm_input_list[idx]['prompt_token_ids'] = _concat_vllm_input(
                    vllm_input_list[idx]['prompt_token_ids'], 
                    obs_token_ids_vllm,
                    tokenizer=tokenizer,
                )

                running_states[idx] = torch.cat([running_states[idx], obs_token_ids_model])
                obs_reward = torch.zeros(len(obs_token_ids_model), dtype=torch.float, device=reward_tensor_list[idx].device)
                reward_tensor_list[idx] = torch.cat([reward_tensor_list[idx], obs_reward], dim=-1)

                obs_mask = torch.zeros(len(obs_token_ids_model), dtype=torch.int64, device=running_action_masks[idx].device)
                running_action_masks[idx] = torch.cat([running_action_masks[idx], obs_mask])
                attn_mask = torch.ones(len(obs_token_ids_model), dtype=torch.int64, device=running_attn_masks[idx].device)
                running_attn_masks[idx] = torch.cat([running_attn_masks[idx], attn_mask])

                mm_data = obs.get('multi_modal_data', {})
                if 'image' in mm_data.keys():
                    if 'multi_modal_data' not in vllm_input_list[idx].keys():
                        vllm_input_list[idx]['multi_modal_data'] = {"image": []}
                    vllm_input_list[idx]['multi_modal_data']['image'] += mm_data['image']

                mm_input = obs.get('multi_modal_inputs', {})
                if mm_input:
                    mm_input_list[idx] = _merge_multi_modal_inputs(mm_input_list[idx], mm_input)

            policy_turn_boundary_ends_list[idx].append(
                int(running_states[idx].shape[-1])
            )
            if running_states[idx].shape[-1] >= max_total_length or len(vllm_input_list[idx]['prompt_token_ids']) >= max_total_length:
                assert False

            if recovery_enabled and info.get("state_id"):
                distance_to_goal = float(info["distance_to_goal"])
                current_snapshot = _capture_recovery_snapshot(
                    state_id=info["state_id"],
                    distance_to_goal=distance_to_goal,
                    env_local_step=info["env_local_step"],
                    env_local_turn=info["env_local_turn"],
                    navigation_state=info.get("navigation_state", {}),
                    vllm_input=vllm_input_list[idx],
                    running_state=running_states[idx],
                    running_action_mask=running_action_masks[idx],
                    running_attn_mask=running_attn_masks[idx],
                    reward_tensor=reward_tensor_list[idx],
                    mm_input=mm_input_list[idx],
                    tool_call_cnt=tool_call_cnt_list[idx],
                    episode_len=episode_len[idx],
                )
                recovery_records[idx]["latest_snapshot"] = current_snapshot
                if distance_to_goal < recovery_records[idx]["best_distance"]:
                    recovery_records[idx]["best_distance"] = distance_to_goal
                    recovery_records[idx]["best_step"] = int(info["env_local_step"])
                    recovery_records[idx]["best_snapshot"] = current_snapshot
                if sgca_enabled and info.get("navigation_state"):
                    navigation_state = info["navigation_state"]
                    previous_navigation_state = recovery_records[idx].get(
                        "last_navigation_state",
                        {},
                    )
                    hard_decision = evaluate_state_guided_hard_state(
                        navigation_state=navigation_state,
                        actions=info.get("actions", []),
                        previous_distance=recovery_records[idx]["last_distance"],
                        current_distance=distance_to_goal,
                        previous_progress=recovery_records[idx]["last_progress"],
                        current_progress=float(
                            navigation_state.get("progress_ratio", 0.0)
                        ),
                        best_distance=recovery_records[idx]["best_distance"],
                        current_step=info["env_local_step"],
                        min_step=int(recovery_cfg.get("sgca_min_step", 2)),
                        stagnation_epsilon_m=float(
                            recovery_cfg.get("sgca_stagnation_epsilon_m", 0.25)
                        ),
                        progress_epsilon=float(
                            recovery_cfg.get("sgca_progress_epsilon", 0.01)
                        ),
                        regression_normalization_m=float(
                            recovery_cfg.get("sgca_regression_normalization_m", 2.0)
                        ),
                        min_hard_score=float(
                            recovery_cfg.get("sgca_min_hard_score", 1.0)
                        ),
                        stagnation_weight=float(
                            recovery_cfg.get("sgca_stagnation_weight", 1.0)
                        ),
                        route_offset_weight=float(
                            recovery_cfg.get("sgca_route_offset_weight", 1.0)
                        ),
                        wrong_stop_weight=float(
                            recovery_cfg.get("sgca_wrong_stop_weight", 1.2)
                        ),
                        direction_mismatch_weight=float(
                            recovery_cfg.get("sgca_direction_mismatch_weight", 0.7)
                        ),
                        regression_weight=float(
                            recovery_cfg.get("sgca_regression_weight", 0.5)
                        ),
                        previous_clause_idx=previous_navigation_state.get(
                            "clause_idx"
                        ),
                        current_clause_idx=navigation_state.get("clause_idx"),
                        num_clauses=navigation_state.get("num_clauses"),
                        semantic_stagnation_weight=float(
                            recovery_cfg.get("sgca_semantic_stagnation_weight", 0.0)
                        ),
                        semantic_regression_weight=float(
                            recovery_cfg.get("sgca_semantic_regression_weight", 0.0)
                        ),
                        premature_stop_clause_weight=float(
                            recovery_cfg.get("sgca_premature_stop_clause_weight", 0.0)
                        ),
                    )
                    old_decision = recovery_records[idx].get("hard_decision")
                    if hard_decision.triggered and (
                        old_decision is None
                        or compute_sgca_priority(hard_decision.to_dict())
                        > compute_sgca_priority(old_decision)
                    ):
                        recovery_records[idx]["hard_decision"] = hard_decision.to_dict()
                        recovery_records[idx]["hard_snapshot"] = current_snapshot
                if info.get("navigation_state"):
                    recovery_records[idx]["last_progress"] = float(
                        info["navigation_state"].get("progress_ratio", 0.0)
                    )
                    recovery_records[idx]["last_navigation_state"] = info[
                        "navigation_state"
                    ]
                    current_navigation_state_list[idx] = info["navigation_state"]
                recovery_records[idx]["last_distance"] = distance_to_goal
            elif info.get("navigation_state"):
                current_navigation_state_list[idx] = info["navigation_state"]
    
    ract_valid_list = [True] * len(running_states)
    if ract_enabled:
        for idx in range(len(running_states)):
            is_shadow = ract_child_id_list[idx] == 1
            is_valid = not is_shadow or ract_branch_reached_list[idx]
            ract_valid_list[idx] = bool(is_valid)
            if not is_valid:
                # The prompt part is initialized from the prompt attention
                # mask and is intentionally 1. Only the response region can
                # contain actor-loss tokens. An early-terminated shadow has
                # physically replayed its owner's actions, so that response
                # region must stay entirely masked.
                response_actor_mask = running_action_masks[idx][
                    int(config.prompt_length):
                ]
                if torch.any(response_actor_mask != 0):
                    raise RuntimeError(
                        "unbranched Causal-RACT shadow unexpectedly has actor tokens"
                    )
                running_action_masks[idx] = torch.zeros_like(
                    running_action_masks[idx]
                )
                # The duplicate environment outcome is retained in info for
                # audit, but it must not count as an additional training/eval
                # success or return.
                info_list[idx] = {
                    **info_list[idx],
                    "ract_invalid_shadow_task_success": bool(
                        task_success_list[idx]
                    ),
                }
                task_success_list[idx] = False
                reward_tensor_list[idx] = torch.zeros_like(
                    reward_tensor_list[idx]
                )

    recovery_original_failed_list = [
        not bool(task_success) for task_success in task_success_list
    ]

    if recovery_enabled:
        recovery_candidates = []
        for idx, record in enumerate(recovery_records):
            final_info = record["final_info"]
            if final_info is None:
                continue
            if sgca_enabled:
                decision = record.get("hard_decision")
                if (
                    decision is None
                    and not task_success_list[idx]
                    and str(final_info.get("end_reason", "")).lower().find("goal not reached") >= 0
                    and record.get("latest_snapshot") is not None
                ):
                    navigation_state = final_info.get(
                        "navigation_state",
                        record.get("last_navigation_state", {}),
                    )
                    wrong_stop_decision = evaluate_state_guided_hard_state(
                        navigation_state=navigation_state,
                        actions=final_info.get("actions", ["stop"]),
                        previous_distance=record["last_distance"],
                        current_distance=float(final_info["distance_to_goal"]),
                        previous_progress=record["last_progress"],
                        current_progress=float(
                            navigation_state.get(
                                "progress_ratio",
                                record["last_progress"],
                            )
                        ),
                        best_distance=record["best_distance"],
                        current_step=final_info["env_local_step"],
                        min_step=0,
                        min_hard_score=0.0,
                    ).to_dict()
                    wrong_stop_decision["triggered"] = True
                    record["hard_decision"] = wrong_stop_decision
                    record["hard_snapshot"] = record["latest_snapshot"]
                    decision = wrong_stop_decision

                if decision is not None and not task_success_list[idx]:
                    record["decision"] = decision
                else:
                    fallback_decision = evaluate_recoverable_drift(
                        task_success=task_success_list[idx],
                        start_distance=record["start_distance"],
                        best_distance=record["best_distance"],
                        final_distance=final_info["distance_to_goal"],
                        best_step=record["best_step"],
                        final_step=final_info["env_local_step"],
                        min_progress_m=float(recovery_cfg.get("min_progress_m", 1.0)),
                        min_progress_ratio=float(recovery_cfg.get("min_progress_ratio", 0.15)),
                        min_regression_m=float(recovery_cfg.get("min_regression_m", 1.5)),
                        min_regression_ratio=float(recovery_cfg.get("min_regression_ratio", 0.20)),
                        min_steps_after_best=int(recovery_cfg.get("min_steps_after_best", 2)),
                        success_distance=float(recovery_cfg.get("success_distance", 3.0)),
                    )
                    record["decision"] = fallback_decision.to_dict()
                    if fallback_decision.triggered:
                        record["hard_snapshot"] = record["best_snapshot"]
            else:
                decision = evaluate_recoverable_drift(
                    task_success=task_success_list[idx],
                    start_distance=record["start_distance"],
                    best_distance=record["best_distance"],
                    final_distance=final_info["distance_to_goal"],
                    best_step=record["best_step"],
                    final_step=final_info["env_local_step"],
                    min_progress_m=float(recovery_cfg.get("min_progress_m", 1.0)),
                    min_progress_ratio=float(recovery_cfg.get("min_progress_ratio", 0.15)),
                    min_regression_m=float(recovery_cfg.get("min_regression_m", 1.5)),
                    min_regression_ratio=float(recovery_cfg.get("min_regression_ratio", 0.20)),
                    min_steps_after_best=int(recovery_cfg.get("min_steps_after_best", 2)),
                    success_distance=float(recovery_cfg.get("success_distance", 3.0)),
                )
                record["decision"] = decision.to_dict()

            if record["decision"].get("triggered", False):
                recovery_triggered_list[idx] = True
                if sgca_enabled and "hard_score" in record["decision"]:
                    sgca_hard_score_list[idx] = float(
                        record["decision"].get("hard_score", 0.0)
                    )
                    sgca_route_offset_risk_list[idx] = float(
                        record["decision"].get("route_offset_risk", 0.0)
                    )
                    sgca_semantic_stagnation_list[idx] = float(
                        record["decision"].get("semantic_stagnation", 0.0)
                    )
                    sgca_semantic_regression_list[idx] = float(
                        record["decision"].get("semantic_regression", 0.0)
                    )
                    sgca_premature_stop_by_clause_list[idx] = float(
                        record["decision"].get("premature_stop_by_clause", 0.0)
                    )
                    sgca_semantic_hard_score_list[idx] = float(
                        record["decision"].get("semantic_hard_score", 0.0)
                    )
                recovery_candidates.append(idx)

        if recovery_candidates:
            max_branches_per_group = int(
                recovery_cfg.get("max_branches_per_group", 2)
            )
            recovery_candidates = select_recovery_candidates(
                candidate_indices=recovery_candidates,
                decisions=[
                    record.get("decision", {}) for record in recovery_records
                ],
                rollout_n=sampling_params.n,
                max_branches_per_group=max_branches_per_group,
            )
            for idx in recovery_candidates:
                recovery_attempted_branches_list[idx] = 1

            branch_snapshots = [
                recovery_records[idx].get("hard_snapshot")
                or recovery_records[idx]["best_snapshot"]
                for idx in recovery_candidates
            ]
            if pg.is_first_rank:
                restore_infos = env.restore(
                    recovery_candidates,
                    [snapshot["state_id"] for snapshot in branch_snapshots],
                )
            else:
                restore_infos = None
            restore_infos = pg.broadcast_object(restore_infos)
            for snapshot, restore_info in zip(branch_snapshots, restore_infos):
                if not math.isclose(
                    float(snapshot["distance_to_goal"]),
                    float(restore_info["distance_to_goal"]),
                    rel_tol=0.0,
                    abs_tol=1e-4,
                ):
                    raise RuntimeError(
                        "Restored recovery state does not match the saved prefix: "
                        f"{snapshot['distance_to_goal']=}, {restore_info['distance_to_goal']=}"
                    )

            branch_vllm_inputs = [deepcopy(snapshot["vllm_input"]) for snapshot in branch_snapshots]
            branch_running_states = [snapshot["running_state"].clone() for snapshot in branch_snapshots]
            branch_running_action_masks = [
                snapshot["running_action_mask"].clone() for snapshot in branch_snapshots
            ]
            branch_running_attn_masks = [
                snapshot["running_attn_mask"].clone() for snapshot in branch_snapshots
            ]
            branch_reward_tensor_list = [
                snapshot["reward_tensor"].clone() for snapshot in branch_snapshots
            ]
            branch_mm_input_list = [deepcopy(snapshot["mm_input"]) for snapshot in branch_snapshots]
            branch_tool_call_cnt_list = [snapshot["tool_call_cnt"] for snapshot in branch_snapshots]
            branch_episode_len = [snapshot["episode_len"] for snapshot in branch_snapshots]
            branch_active_mask = [True] * len(recovery_candidates)
            branch_task_success = [False] * len(recovery_candidates)
            branch_info_list = [{} for _ in recovery_candidates]
            branch_last_action_reward_index = [None] * len(recovery_candidates)
            branch_current_navigation_state_list = [
                deepcopy(snapshot.get("navigation_state", {}))
                for snapshot in branch_snapshots
            ]

            branch_max_turns = int(recovery_cfg.get("branch_max_turns", 3))
            if branch_max_turns <= 0:
                raise ValueError("recovery_sampling.branch_max_turns must be positive")
            branch_sampling_params = agent_sampling_params.clone()
            branch_temperature = float(
                recovery_cfg.get(
                    "branch_temperature",
                    agent_sampling_params.temperature,
                )
            )
            if branch_temperature <= 0:
                raise ValueError(
                    "recovery_sampling.branch_temperature must be positive"
                )
            branch_sampling_params.temperature = branch_temperature

            for branch_turn in range(branch_max_turns):
                if not any(branch_active_mask):
                    break
                active_branch_indices = [
                    branch_idx
                    for branch_idx, is_active in enumerate(branch_active_mask)
                    if is_active
                ]
                active_env_indices = [
                    recovery_candidates[branch_idx]
                    for branch_idx in active_branch_indices
                ]
                active_branch_inputs = [
                    branch_vllm_inputs[branch_idx]
                    for branch_idx in active_branch_indices
                ]
                print(
                    " [Recovery Branch] "
                    f"turn={branch_turn}, candidates={len(recovery_candidates)}, "
                    f"num_active={len(active_branch_indices)}"
                )
                branch_actions = vllm_engine.generate(
                    prompts=active_branch_inputs,
                    sampling_params=branch_sampling_params,
                    use_tqdm=False,
                )
                branch_state_aux_reward_by_branch_idx = {}
                branch_predicted_state_by_branch_idx = {}
                if predicted_state_prompt_enabled:
                    for branch_idx, act in zip(active_branch_indices, branch_actions):
                        source_idx = recovery_candidates[branch_idx]
                        predicted_state = parse_predicted_navigation_state(
                            act.outputs[0].text
                        )
                        branch_predicted_state_by_branch_idx[branch_idx] = predicted_state
                        score = score_predicted_navigation_state(
                            predicted_state=predicted_state,
                            oracle_state=branch_current_navigation_state_list[
                                branch_idx
                            ],
                            reward_scale=state_aux_scale,
                            invalid_penalty=state_aux_invalid_penalty,
                        )
                        state_prediction_steps_list[source_idx] += 1
                        state_prediction_valid_list[source_idx] += int(score.valid)
                        state_prediction_comparable_list[source_idx] += int(
                            score.comparable
                        )
                        state_progress_correct_list[
                            source_idx
                        ] += score.progress_correct
                        state_clause_correct_list[source_idx] += score.clause_correct
                        state_route_offset_correct_list[
                            source_idx
                        ] += score.route_offset_correct
                        state_target_direction_correct_list[
                            source_idx
                        ] += score.target_direction_correct
                        state_stop_readiness_correct_list[
                            source_idx
                        ] += score.stop_readiness_correct
                        state_aux_reward_list[source_idx] += score.aux_reward
                        if state_aux_enabled and not is_validate:
                            branch_state_aux_reward_by_branch_idx[branch_idx] = (
                                score.aux_reward
                            )
                if pg.is_first_rank:
                    branch_results = env.step(active_env_indices, branch_actions)
                else:
                    branch_results = None
                branch_results = pg.broadcast_object(branch_results)
                branch_observations, branch_rewards, branch_dones, branch_infos = branch_results

                for (
                    branch_idx,
                    obs,
                    act,
                    rew,
                    done,
                    info,
                ) in zip(
                    active_branch_indices,
                    branch_observations,
                    branch_actions,
                    branch_rewards,
                    branch_dones,
                    branch_infos,
                ):
                    response_token_ids = torch.tensor(
                        act.outputs[0].token_ids,
                        dtype=torch.int64,
                        device=branch_running_states[branch_idx].device,
                    )
                    if response_token_ids.numel() == 0:
                        raise RuntimeError("Recovery branch generated an empty response")
                    branch_running_states[branch_idx] = torch.cat(
                        [branch_running_states[branch_idx], response_token_ids]
                    )
                    branch_vllm_inputs[branch_idx]["prompt_token_ids"] = _concat_vllm_input(
                        branch_vllm_inputs[branch_idx]["prompt_token_ids"],
                        response_token_ids,
                        tokenizer=tokenizer,
                    )

                    action_reward = torch.zeros_like(
                        response_token_ids,
                        dtype=torch.float,
                        device=branch_reward_tensor_list[branch_idx].device,
                    )
                    action_reward[-1] += rew
                    if branch_idx in branch_state_aux_reward_by_branch_idx:
                        action_reward[-1] += float(
                            branch_state_aux_reward_by_branch_idx[branch_idx]
                        )
                    if predicted_state_prompt_enabled:
                        source_idx = recovery_candidates[branch_idx]
                        parsed_actions = [str(action) for action in info.get("actions", [])]
                        consistency = evaluate_state_action_consistency(
                            predicted_state=branch_predicted_state_by_branch_idx.get(
                                branch_idx,
                                {},
                            ),
                            actions=parsed_actions,
                            previous_clause_idx=last_predicted_clause_idx_list[
                                source_idx
                            ],
                            scale=state_consistency_scale,
                            clause_mono_scale=state_consistency_clause_mono_scale,
                        )
                        if state_consistency_enabled and not is_validate:
                            action_reward[-1] += consistency.reward
                        state_consistency_wrong_stop_list[
                            source_idx
                        ] += consistency.wrong_stop_by_stop_readiness
                        state_consistency_premature_stop_list[
                            source_idx
                        ] += consistency.premature_stop_by_clause
                        state_consistency_direction_mismatch_list[
                            source_idx
                        ] += consistency.target_direction_action_mismatch
                        state_consistency_clause_regression_list[
                            source_idx
                        ] += consistency.clause_regression
                        state_consistency_reward_list[source_idx] += consistency.reward
                        if branch_predicted_state_by_branch_idx.get(
                            branch_idx,
                            {},
                        ).get("clause_valid"):
                            last_predicted_clause_idx_list[source_idx] = int(
                                branch_predicted_state_by_branch_idx[branch_idx].get(
                                    "clause_idx",
                                    0,
                                )
                            )
                    branch_reward_tensor_list[branch_idx] = torch.cat(
                        [branch_reward_tensor_list[branch_idx], action_reward]
                    )
                    branch_last_action_reward_index[branch_idx] = (
                        branch_reward_tensor_list[branch_idx].shape[-1] - 1
                    )
                    action_mask = torch.ones_like(
                        response_token_ids,
                        dtype=torch.int64,
                        device=branch_running_action_masks[branch_idx].device,
                    )
                    branch_running_action_masks[branch_idx] = torch.cat(
                        [branch_running_action_masks[branch_idx], action_mask]
                    )
                    branch_running_attn_masks[branch_idx] = torch.cat(
                        [branch_running_attn_masks[branch_idx], action_mask]
                    )
                    branch_info_list[branch_idx] = info

                    if info["task_success"]:
                        branch_task_success[branch_idx] = True
                        if not done:
                            raise RuntimeError("Successful recovery branch must terminate")
                    if done:
                        branch_active_mask[branch_idx] = False
                        continue

                    branch_tool_call_cnt_list[branch_idx] += len(info["actions"])
                    branch_episode_len[branch_idx] += len(info["actions"])
                    if "prompt_token_ids_vllm" in obs and "prompt_token_ids_model" in obs:
                        obs_token_ids_vllm = obs["prompt_token_ids_vllm"]
                        obs_token_ids_model = obs["prompt_token_ids_model"].to(
                            branch_running_states[branch_idx].device
                        )
                        if (
                            len(branch_vllm_inputs[branch_idx]["prompt_token_ids"])
                            + len(obs_token_ids_vllm)
                            >= max_total_length
                            or branch_running_states[branch_idx].shape[-1]
                            + len(obs_token_ids_model)
                            >= max_total_length
                        ):
                            branch_active_mask[branch_idx] = False
                            branch_info_list[branch_idx] = {
                                **info,
                                "recovery_rejected_reason": "token_budget",
                            }
                            continue

                        branch_vllm_inputs[branch_idx]["prompt_token_ids"] = _concat_vllm_input(
                            branch_vllm_inputs[branch_idx]["prompt_token_ids"],
                            obs_token_ids_vllm,
                            tokenizer=tokenizer,
                        )
                        branch_running_states[branch_idx] = torch.cat(
                            [branch_running_states[branch_idx], obs_token_ids_model]
                        )
                        obs_reward = torch.zeros(
                            len(obs_token_ids_model),
                            dtype=torch.float,
                            device=branch_reward_tensor_list[branch_idx].device,
                        )
                        branch_reward_tensor_list[branch_idx] = torch.cat(
                            [branch_reward_tensor_list[branch_idx], obs_reward]
                        )
                        obs_mask = torch.zeros(
                            len(obs_token_ids_model),
                            dtype=torch.int64,
                            device=branch_running_action_masks[branch_idx].device,
                        )
                        branch_running_action_masks[branch_idx] = torch.cat(
                            [branch_running_action_masks[branch_idx], obs_mask]
                        )
                        branch_running_attn_masks[branch_idx] = torch.cat(
                            [
                                branch_running_attn_masks[branch_idx],
                                torch.ones_like(obs_mask),
                            ]
                        )
                        mm_data = obs.get("multi_modal_data", {})
                        if "image" in mm_data:
                            branch_vllm_inputs[branch_idx].setdefault(
                                "multi_modal_data", {"image": []}
                            )
                            branch_vllm_inputs[branch_idx]["multi_modal_data"].setdefault(
                                "image", []
                            )
                            branch_vllm_inputs[branch_idx]["multi_modal_data"]["image"] += mm_data[
                                "image"
                            ]
                        mm_input = obs.get("multi_modal_inputs", {})
                        if mm_input:
                            branch_mm_input_list[branch_idx] = _merge_multi_modal_inputs(
                                branch_mm_input_list[branch_idx],
                                mm_input,
                            )
                    if info.get("navigation_state"):
                        branch_current_navigation_state_list[branch_idx] = info[
                            "navigation_state"
                        ]

            unfinished_branch_indices = [
                branch_idx
                for branch_idx, is_active in enumerate(branch_active_mask)
                if is_active
            ]
            if unfinished_branch_indices:
                unfinished_env_indices = [
                    recovery_candidates[branch_idx]
                    for branch_idx in unfinished_branch_indices
                ]
                if pg.is_first_rank:
                    endpoint_results = env.finalize(unfinished_env_indices)
                else:
                    endpoint_results = None
                endpoint_results = pg.broadcast_object(endpoint_results)
                endpoint_rewards, endpoint_dones, endpoint_infos = endpoint_results
                for branch_idx, rew, done, info in zip(
                    unfinished_branch_indices,
                    endpoint_rewards,
                    endpoint_dones,
                    endpoint_infos,
                ):
                    if not done:
                        raise RuntimeError("Recovery endpoint stop must terminate the environment")
                    reward_index = branch_last_action_reward_index[branch_idx]
                    if reward_index is None:
                        raise RuntimeError(
                            "Recovery endpoint stop has no sampled action to credit"
                        )
                    branch_reward_tensor_list[branch_idx][reward_index] += rew
                    branch_task_success[branch_idx] = bool(info["task_success"])
                    branch_info_list[branch_idx] = {
                        **info,
                        "recovery_forced_endpoint_stop": True,
                    }
                    branch_active_mask[branch_idx] = False

            min_reward_improvement = float(
                recovery_cfg.get("min_reward_improvement", 1e-6)
            )
            accept_success_only = bool(recovery_cfg.get("accept_success_only", True))
            sgca_pair_retention_cfg = recovery_cfg.get(
                "counterfactual_preference", {}
            ).get("pair_retention", {})
            sgca_pair_retention_enabled = sgca_enabled and bool(
                sgca_pair_retention_cfg.get("enable", True)
            )
            sgca_reserved_pair_slots = set()
            sgca_protected_pair_sources = set(recovery_candidates)
            for branch_idx, idx in enumerate(recovery_candidates):
                original_score = float(reward_tensor_list[idx].sum().item())
                branch_start_distance = float(
                    branch_snapshots[branch_idx]["distance_to_goal"]
                )
                branch_final_distance = branch_info_list[branch_idx].get(
                    "distance_to_goal"
                )
                branch_success = bool(branch_task_success[branch_idx])
                local_bonus_cfg = recovery_cfg.get("local_bonus", {})
                local_bonus = 0.0
                if (
                    bool(local_bonus_cfg.get("enable", False))
                    and branch_final_distance is not None
                ):
                    local_bonus = compute_local_recovery_bonus(
                        branch_start_distance=branch_start_distance,
                        branch_final_distance=float(branch_final_distance),
                        scale=float(local_bonus_cfg.get("scale", 1.0)),
                        normalization_m=float(
                            local_bonus_cfg.get("normalization_m", 2.0)
                        ),
                        clip_value=float(local_bonus_cfg.get("clip_value", 1.0)),
                        min_improvement_m=float(
                            local_bonus_cfg.get("min_improvement_m", 0.5)
                        ),
                    )
                    if local_bonus > 0:
                        # The forced endpoint stop is not a policy action. Credit
                        # the last sampled recovery action instead.
                        reward_index = branch_last_action_reward_index[branch_idx]
                        if reward_index is None:
                            raise RuntimeError(
                                "Recovery bonus has no sampled action to credit"
                            )
                        branch_reward_tensor_list[branch_idx][reward_index] += local_bonus

                regret_bonus_cfg = recovery_cfg.get("regret_reduction_bonus", {})
                regret_reduction_bonus = 0.0
                if (
                    bool(regret_bonus_cfg.get("enable", False))
                    and branch_final_distance is not None
                ):
                    regret_reduction_bonus = compute_regret_reduction_bonus(
                        branch_start_distance=branch_start_distance,
                        original_final_distance=float(
                            recovery_records[idx]["final_info"]["distance_to_goal"]
                        ),
                        branch_final_distance=float(branch_final_distance),
                        scale=float(regret_bonus_cfg.get("scale", 0.5)),
                        normalization_m=float(
                            regret_bonus_cfg.get("normalization_m", 2.0)
                        ),
                        clip_value=float(
                            regret_bonus_cfg.get("clip_value", 1.0)
                        ),
                        min_improvement_m=float(
                            regret_bonus_cfg.get("min_improvement_m", 0.5)
                        ),
                        max_prefix_regression_m=float(
                            regret_bonus_cfg.get(
                                "max_prefix_regression_m",
                                1.0,
                            )
                        ),
                    )

                sgca_original_cf_score = None
                sgca_branch_cf_score = None
                sgca_preference_bonus = 0.0
                sgca_preference_advantage = 0.0
                sgca_original_penalty = 0.0
                sgca_preference_signal = None
                preference_delta = 0.0
                sgca_preference_cfg = recovery_cfg.get("counterfactual_preference", {})
                suffix_credit_cfg = sgca_preference_cfg.get("suffix_credit", {})
                sgca_suffix_credit_enabled = bool(
                    sgca_enabled and suffix_credit_cfg.get("enable", False)
                )
                sgca_suffix_credit_decay = float(
                    suffix_credit_cfg.get("decay", 0.9)
                )
                sgca_suffix_credit_normalize = bool(
                    suffix_credit_cfg.get("normalize", True)
                )
                sgca_suffix_credit_max_tokens = int(
                    suffix_credit_cfg.get("max_tokens", 256)
                )
                sgca_suffix_credit_tokens = 0
                sgca_suffix_credit_applied = False
                if (
                    sgca_enabled
                    and bool(sgca_preference_cfg.get("enable", True))
                    and branch_final_distance is not None
                ):
                    start_state = branch_snapshots[branch_idx].get(
                        "navigation_state",
                        {},
                    )
                    original_final_info = recovery_records[idx]["final_info"]
                    original_horizon_steps = max(
                        0,
                        int(original_final_info.get("env_local_step", 0))
                        - int(branch_snapshots[branch_idx]["env_local_step"]),
                    )
                    branch_horizon_steps = max(
                        0,
                        int(branch_info_list[branch_idx].get("env_local_step", 0))
                        - int(branch_snapshots[branch_idx]["env_local_step"]),
                    )
                    original_cf = compute_counterfactual_suffix_score(
                        start_distance=branch_start_distance,
                        final_distance=float(
                            original_final_info["distance_to_goal"]
                        ),
                        start_state=start_state,
                        final_state=original_final_info.get(
                            "navigation_state",
                            {},
                        ),
                        task_success=bool(task_success_list[idx]),
                        end_reason=str(original_final_info.get("end_reason", "")),
                        horizon_steps=original_horizon_steps,
                        alpha_goal=float(
                            sgca_preference_cfg.get("alpha_goal", 1.0)
                        ),
                        beta_route=float(
                            sgca_preference_cfg.get("beta_route", 0.7)
                        ),
                        gamma_progress=float(
                            sgca_preference_cfg.get("gamma_progress", 0.5)
                        ),
                        delta_stop=float(
                            sgca_preference_cfg.get("delta_stop", 0.3)
                        ),
                        eta_wrong_stop=float(
                            sgca_preference_cfg.get("eta_wrong_stop", 0.5)
                        ),
                        mu_loop=float(sgca_preference_cfg.get("mu_loop", 0.3)),
                        semantic_progress_weight=float(
                            sgca_preference_cfg.get("semantic_progress_weight", 0.0)
                        ),
                    )
                    branch_cf = compute_counterfactual_suffix_score(
                        start_distance=branch_start_distance,
                        final_distance=float(branch_final_distance),
                        start_state=start_state,
                        final_state=branch_info_list[branch_idx].get(
                            "navigation_state",
                            {},
                        ),
                        task_success=branch_success,
                        end_reason=str(
                            branch_info_list[branch_idx].get("end_reason", "")
                        ),
                        horizon_steps=branch_horizon_steps,
                        alpha_goal=float(
                            sgca_preference_cfg.get("alpha_goal", 1.0)
                        ),
                        beta_route=float(
                            sgca_preference_cfg.get("beta_route", 0.7)
                        ),
                        gamma_progress=float(
                            sgca_preference_cfg.get("gamma_progress", 0.5)
                        ),
                        delta_stop=float(
                            sgca_preference_cfg.get("delta_stop", 0.3)
                        ),
                        eta_wrong_stop=float(
                            sgca_preference_cfg.get("eta_wrong_stop", 0.5)
                        ),
                        mu_loop=float(sgca_preference_cfg.get("mu_loop", 0.3)),
                        semantic_progress_weight=float(
                            sgca_preference_cfg.get("semantic_progress_weight", 0.0)
                        ),
                    )
                    sgca_original_cf_score = original_cf.to_dict()
                    sgca_branch_cf_score = branch_cf.to_dict()
                    sgca_semantic_progress_gain_original_list[
                        idx
                    ] = original_cf.semantic_progress_gain
                    sgca_semantic_progress_gain_recovery_list[
                        idx
                    ] = branch_cf.semantic_progress_gain
                    sgca_semantic_progress_delta_list[idx] = (
                        branch_cf.semantic_progress_gain
                        - original_cf.semantic_progress_gain
                    )
                    signal = compute_counterfactual_preference_signal(
                        original_score=original_cf.total,
                        recovery_score=branch_cf.total,
                        scale=float(sgca_preference_cfg.get("scale", 0.5)),
                        normalization=float(
                            sgca_preference_cfg.get("normalization", 2.0)
                        ),
                        clip_value=float(
                            sgca_preference_cfg.get("clip_value", 1.0)
                        ),
                        min_margin=float(
                            sgca_preference_cfg.get("min_margin", 0.1)
                        ),
                        negative_scale=float(
                            sgca_preference_cfg.get("negative_scale", 0.5)
                        ),
                    )
                    sgca_preference_signal = signal.to_dict()
                    preference_delta = signal.delta
                    sgca_preference_advantage = signal.branch_advantage
                    sgca_original_penalty = signal.original_penalty
                    # Backward-compatible name for old dashboards.  It is now
                    # the bounded suffix-level preference advantage, not an
                    # unconditioned reward bonus.
                    sgca_preference_bonus = sgca_preference_advantage
                    sgca_counterfactual_delta_list[idx] = preference_delta
                    sgca_preference_bonus_list[idx] = sgca_preference_bonus
                    sgca_preference_advantage_list[idx] = sgca_preference_advantage
                    sgca_preference_margin_hit_list[idx] = float(
                        bool(sgca_preference_signal["triggered"])
                    )

                sgca_last_token_advantage = sgca_preference_advantage
                if (
                    sgca_suffix_credit_enabled
                    and sgca_preference_signal is not None
                    and bool(sgca_preference_signal["triggered"])
                    and sgca_preference_advantage > 0.0
                ):
                    suffix_start_index = int(
                        branch_snapshots[branch_idx]["reward_tensor"].shape[-1]
                    )
                    sgca_suffix_credit_tokens = _apply_suffix_level_signal(
                        reward_tensor=branch_reward_tensor_list[branch_idx],
                        action_mask=branch_running_action_masks[branch_idx],
                        start_index=suffix_start_index,
                        total_signal=sgca_preference_advantage,
                        decay=sgca_suffix_credit_decay,
                        normalize=sgca_suffix_credit_normalize,
                        max_tokens=sgca_suffix_credit_max_tokens,
                    )
                    sgca_suffix_credit_applied = sgca_suffix_credit_tokens > 0
                    if sgca_suffix_credit_applied:
                        sgca_last_token_advantage = 0.0
                        sgca_suffix_credit_tokens_list[idx] = (
                            sgca_suffix_credit_tokens
                        )
                        sgca_suffix_credit_applied_list[idx] = 1.0

                # All local signals score the same recovery suffix. Use the
                # strongest bounded signal rather than summing them, keeping the
                # intervention
                # bounded relative to the main success reward.
                selected_recovery_bonus = max(
                    local_bonus,
                    regret_reduction_bonus,
                    sgca_last_token_advantage,
                )
                if selected_recovery_bonus > local_bonus:
                    reward_index = branch_last_action_reward_index[branch_idx]
                    if reward_index is None:
                        raise RuntimeError(
                            "Recovery bonus has no sampled action to credit"
                        )
                    branch_reward_tensor_list[branch_idx][reward_index] += (
                        selected_recovery_bonus - local_bonus
                    )

                branch_score = float(
                    branch_reward_tensor_list[branch_idx].sum().item()
                )
                recovery_branch_success_list[idx] = branch_success
                recovery_successful_branches_list[idx] = int(branch_success)
                if branch_final_distance is not None:
                    recovery_regret_reduction_list[idx] = float(
                        recovery_records[idx]["final_info"]["distance_to_goal"]
                    ) - float(branch_final_distance)
                branch_final_step = branch_info_list[branch_idx].get(
                    "env_local_step"
                )
                if branch_final_step is not None:
                    recovery_extra_steps_list[idx] = max(
                        0,
                        int(branch_final_step)
                        - int(branch_snapshots[branch_idx]["env_local_step"]),
                    )
                accepted = branch_score > original_score + min_reward_improvement
                if sgca_enabled:
                    accepted = bool(
                        sgca_preference_signal is not None
                        and sgca_preference_signal["triggered"]
                    )
                if accept_success_only:
                    accepted = accepted and branch_success

                recovery_metadata = {
                    "trigger": recovery_records[idx]["decision"],
                    "branch_start_step": branch_snapshots[branch_idx]["env_local_step"],
                    "branch_start_turn": branch_snapshots[branch_idx]["env_local_turn"],
                    "branch_start_distance": branch_start_distance,
                    "branch_final_distance": branch_final_distance,
                    "branch_distance_improvement": (
                        branch_start_distance - float(branch_final_distance)
                        if branch_final_distance is not None
                        else None
                    ),
                    "local_recovery_bonus": local_bonus,
                    "regret_reduction_bonus": regret_reduction_bonus,
                    "sgca_preference_advantage": sgca_preference_advantage,
                    "sgca_original_penalty": sgca_original_penalty,
                    "sgca_preference_signal": sgca_preference_signal,
                    "sgca_preference_bonus": sgca_preference_bonus,
                    "sgca_suffix_credit_enabled": sgca_suffix_credit_enabled,
                    "sgca_suffix_credit_tokens": sgca_suffix_credit_tokens,
                    "sgca_suffix_credit_applied": sgca_suffix_credit_applied,
                    "sgca_original_cf_score": sgca_original_cf_score,
                    "sgca_branch_cf_score": sgca_branch_cf_score,
                    "selected_recovery_bonus": selected_recovery_bonus,
                    "branch_temperature": branch_temperature,
                    "original_reward": original_score,
                    "branch_reward": branch_score,
                    "branch_success": branch_success,
                    "attempted_branches": 1,
                    "successful_branches": int(branch_success),
                    "regret_reduction_m": recovery_regret_reduction_list[idx],
                    "extra_simulator_steps": recovery_extra_steps_list[idx],
                    "accepted": accepted,
                }
                if accepted:
                    insertion_idx = idx
                    if sgca_pair_retention_enabled:
                        insertion_idx = _select_sgca_pair_insertion_target(
                            source_idx=idx,
                            rollout_n=sampling_params.n,
                            task_success_list=task_success_list,
                            reward_tensor_list=reward_tensor_list,
                            protected_indices=sgca_protected_pair_sources,
                            reserved_indices=sgca_reserved_pair_slots,
                        )
                    pair_retained = insertion_idx != idx
                    if pair_retained:
                        sgca_reserved_pair_slots.add(insertion_idx)
                        sgca_pair_retained_list[idx] = 1.0
                        if sgca_original_penalty > 0.0:
                            if sgca_suffix_credit_enabled:
                                suffix_start_index = int(
                                    branch_snapshots[branch_idx][
                                        "reward_tensor"
                                    ].shape[-1]
                                )
                                penalty_tokens = _apply_suffix_level_signal(
                                    reward_tensor=reward_tensor_list[idx],
                                    action_mask=running_action_masks[idx],
                                    start_index=suffix_start_index,
                                    total_signal=-sgca_original_penalty,
                                    decay=sgca_suffix_credit_decay,
                                    normalize=sgca_suffix_credit_normalize,
                                    max_tokens=sgca_suffix_credit_max_tokens,
                                )
                                sgca_suffix_credit_tokens_list[idx] += penalty_tokens
                            else:
                                reward_tensor_list[idx][-1] -= sgca_original_penalty
                            sgca_original_penalty_list[idx] = sgca_original_penalty
                        recovery_triggered_list[insertion_idx] = False
                        recovery_accepted_list[insertion_idx] = False
                        recovery_branch_success_list[insertion_idx] = False
                        recovery_attempted_branches_list[insertion_idx] = 0
                        recovery_successful_branches_list[insertion_idx] = 0
                        recovery_regret_reduction_list[insertion_idx] = 0.0
                        recovery_extra_steps_list[insertion_idx] = 0
                        recovery_original_failed_list[insertion_idx] = False
                        sgca_hard_score_list[insertion_idx] = 0.0
                        sgca_route_offset_risk_list[insertion_idx] = 0.0
                        sgca_preference_bonus_list[insertion_idx] = 0.0
                        sgca_counterfactual_delta_list[insertion_idx] = 0.0
                        sgca_preference_advantage_list[insertion_idx] = 0.0
                        sgca_original_penalty_list[insertion_idx] = 0.0
                        sgca_preference_margin_hit_list[insertion_idx] = 0.0
                        sgca_pair_retained_list[insertion_idx] = 0.0
                        sgca_suffix_credit_tokens_list[insertion_idx] = 0
                        sgca_suffix_credit_applied_list[insertion_idx] = 0.0
                        _reset_rollout_diagnostics(insertion_idx)
                        source_metadata = {
                            **recovery_metadata,
                            "paired_role": "original_counterfactual",
                            "paired_recovery_slot": insertion_idx,
                        }
                        info_list[idx] = {
                            **info_list[idx],
                            "recovery_sampling": source_metadata,
                        }
                    recovery_metadata = {
                        **recovery_metadata,
                        "paired_role": (
                            "recovery_counterfactual"
                            if pair_retained
                            else "recovery_replacement"
                        ),
                        "paired_original_slot": idx,
                        "paired_recovery_slot": insertion_idx,
                        "pair_retained": pair_retained,
                    }
                    recovery_accepted_list[idx] = True
                    running_states[insertion_idx] = branch_running_states[branch_idx]
                    running_action_masks[insertion_idx] = branch_running_action_masks[
                        branch_idx
                    ]
                    running_attn_masks[insertion_idx] = branch_running_attn_masks[
                        branch_idx
                    ]
                    reward_tensor_list[insertion_idx] = branch_reward_tensor_list[
                        branch_idx
                    ]
                    mm_input_list[insertion_idx] = branch_mm_input_list[branch_idx]
                    tool_call_cnt_list[insertion_idx] = branch_tool_call_cnt_list[
                        branch_idx
                    ]
                    task_success_list[insertion_idx] = branch_success
                    episode_len[insertion_idx] = branch_episode_len[branch_idx]
                    info_list[insertion_idx] = {
                        **branch_info_list[branch_idx],
                        "recovery_sampling": recovery_metadata,
                    }
                else:
                    info_list[idx] = {
                        **info_list[idx],
                        "recovery_sampling": recovery_metadata,
                    }

    # Freeze episode-start outcomes before any retry replaces a group.  These
    # are the only outcomes allowed to update the outer length controller.
    initial_task_success_list = [bool(value) for value in task_success_list]
    initial_oracle_success_list = [
        bool(info.get("orcale_success", info.get("oracle_success", False)))
        for info in info_list
    ]
    initial_group_success_counts = [
        int(
            sum(
                initial_task_success_list[
                    group_idx
                    * int(sampling_params.n):(group_idx + 1)
                    * int(sampling_params.n)
                ]
            )
        )
        for group_idx in range(batch_size)
    ]
    initial_group_oracle_success_counts = [
        int(
            sum(
                initial_oracle_success_list[
                    group_idx
                    * int(sampling_params.n):(group_idx + 1)
                    * int(sampling_params.n)
                ]
            )
        )
        for group_idx in range(batch_size)
    ]
    initial_episode_ids = [
        int(prompts[group_idx].non_tensor_batch.get("episode_id"))
        for group_idx in range(batch_size)
    ]
    initial_length_bins = [
        int(prompts[group_idx].non_tensor_batch.get("length_bin", -1))
        for group_idx in range(batch_size)
    ]
    initial_raw_gt_lengths = [
        int(prompts[group_idx].non_tensor_batch.get("raw_gt_length", -1))
        for group_idx in range(batch_size)
    ]
    initial_frontier_roles = [
        str(prompts[group_idx].non_tensor_batch.get("frontier_role", "uniform"))
        for group_idx in range(batch_size)
    ]
    dynamic_sampling_fixed_g4_roles = {
        str(role)
        for role in list(
            config.agent.get("dynamic_sampling_fixed_g4_roles", []) or []
        )
    }
    unknown_fixed_g4_roles = dynamic_sampling_fixed_g4_roles.difference(
        set(initial_frontier_roles)
        | {"moving_frontier_trial", "moving_frontier_marginal"}
    )
    if unknown_fixed_g4_roles:
        raise ValueError(
            "dynamic_sampling_fixed_g4_roles contains unsupported roles: "
            f"{sorted(unknown_fixed_g4_roles)}"
        )
    fixed_g4_group_tensor = torch.tensor(
        [
            role in dynamic_sampling_fixed_g4_roles
            for role in initial_frontier_roles
        ],
        dtype=torch.bool,
    )
    initial_closed_loop_trace_list = [
        (
            _closed_loop_decision_trace(
                info,
                initial_episode_ids[row_index // int(sampling_params.n)],
            )
            if initial_frontier_roles[
                row_index // int(sampling_params.n)
            ] == "moving_retention"
            else []
        )
        for row_index, info in enumerate(info_list)
    ]
    initial_scene_ids = [
        str(prompts[group_idx].non_tensor_batch.get("scene_id", ""))
        for group_idx in range(batch_size)
    ]

    online_rbs_group_candidates = {}
    online_rbs_applied_groups = set()
    online_rbs_buffer = None
    online_rbs_target_quota = 0
    amr_buffer = None
    completion_buffer = None
    amr_scheduled_bundle = None
    amr_scheduled_buffer = None
    amr_scheduled_cfg = None
    amr_scheduled_queue = None
    amr_attempt_records = {}
    online_rbs_source_step = int(prompts.meta_info.get("global_step", -1))
    if counterfactual_rbs_enabled:
        online_rbs_group_candidates = (
            select_counterfactual_rbs_group_candidates(
                info_list,
                task_success_list,
                rollout_n=sampling_params.n,
                source_step=online_rbs_source_step,
                min_progress_m=float(
                    counterfactual_rbs_cfg.get("min_progress_m", 1.0)
                ),
                success_distance=float(
                    counterfactual_rbs_cfg.get("success_distance", 3.0)
                ),
                near_best_tolerance_m=float(
                    counterfactual_rbs_cfg.get(
                        "near_best_tolerance_m", 0.5
                    )
                ),
                min_remaining_actions=int(
                    counterfactual_rbs_cfg.get(
                        "min_remaining_actions", 20
                    )
                ),
                min_remaining_turns=int(
                    counterfactual_rbs_cfg.get("min_remaining_turns", 8)
                ),
                distance_tie_tolerance_m=float(
                    counterfactual_rbs_cfg.get(
                        "distance_tie_tolerance_m", 0.5
                    )
                ),
            )
        )
        if maturation_enabled:
            amr_buffer = _get_amr_buffer(
                config, maturation_cfg, queue_type="navigation"
            )
            amr_buffer.maybe_decay(current_step=online_rbs_source_step)
            maturation_buffers = {"navigation": amr_buffer}
            maturation_configs = {"navigation": maturation_cfg}
            completion_group_candidates = {}
            if completion_enabled:
                completion_buffer = _get_amr_buffer(
                    config, completion_cfg, queue_type="completion"
                )
                completion_buffer.maybe_decay(
                    current_step=online_rbs_source_step
                )
                maturation_buffers["completion"] = completion_buffer
                maturation_configs["completion"] = completion_cfg
                completion_group_candidates = (
                    select_goal_completion_group_candidates(
                        info_list,
                        task_success_list,
                        rollout_n=sampling_params.n,
                        source_step=online_rbs_source_step,
                        goal_distance=float(
                            completion_cfg.get("goal_distance", 3.0)
                        ),
                        min_remaining_actions=int(
                            completion_cfg.get(
                                "min_remaining_actions", 4
                            )
                        ),
                        min_remaining_turns=int(
                            completion_cfg.get(
                                "min_remaining_turns", 2
                            )
                        ),
                    )
                )
            amr_rank, amr_world_size = _online_rbs_rank_and_world()
            scheduled_rank = (
                max(0, online_rbs_source_step - 1) % amr_world_size
            )
            if (
                amr_rank == scheduled_rank
                and any(
                    count == 0 for count in initial_group_success_counts
                )
            ):
                # Select before inserting this step's new candidates. Age
                # checks also fail closed against immediate same-step reuse.
                # Exactly one distributed rank owns the global AMR slot.
                if completion_enabled:
                    preferred_queue = (
                        ("completion", "completion", "navigation")[
                            max(0, online_rbs_source_step - 1) % 3
                        ]
                    )
                    queue_order = [preferred_queue] + [
                        queue_type
                        for queue_type in ("completion", "navigation")
                        if queue_type != preferred_queue
                    ]
                else:
                    queue_order = ["navigation"]
                for queue_type in queue_order:
                    scheduled = maturation_buffers[queue_type].pop_mature(
                        current_step=online_rbs_source_step
                    )
                    if scheduled is None:
                        continue
                    amr_scheduled_bundle = scheduled
                    amr_scheduled_buffer = maturation_buffers[queue_type]
                    amr_scheduled_cfg = maturation_configs[queue_type]
                    amr_scheduled_queue = queue_type
                    break

            def _add_maturation_candidates(
                group_candidates, *, queue_type, target_buffer
            ):
                added = 0
                for source_group_idx, raw_candidate in (
                    group_candidates.items()
                ):
                    source_idx = int(raw_candidate["source_rollout_index"])
                    source_rollout_group = source_idx // int(
                        sampling_params.n
                    )
                    if source_rollout_group != int(source_group_idx):
                        raise RuntimeError(
                            "maturation candidate/source prompt group "
                            f"mismatch: {source_rollout_group} != "
                            f"{source_group_idx}"
                        )
                    best_turn = int(raw_candidate["best_turn"])
                    boundaries = policy_turn_boundary_ends_list[source_idx]
                    if best_turn <= 0 or best_turn > len(boundaries):
                        raise RuntimeError(
                            "maturation candidate lacks an exact model turn "
                            f"boundary: best_turn={best_turn}, "
                            f"boundaries={len(boundaries)}"
                        )
                    prefix_start = int(config.prompt_length)
                    prefix_end = int(boundaries[best_turn - 1])
                    if prefix_end <= prefix_start:
                        raise RuntimeError(
                            "maturation causal model prefix is empty"
                        )
                    candidate = dict(raw_candidate)
                    candidate.update(
                        {
                            "maturation_queue": queue_type,
                            "source_scene_id": str(
                                prompts[
                                    source_group_idx
                                ].non_tensor_batch.get("scene_id", "")
                            ),
                            "source_length_bin": int(
                                prompts[
                                    source_group_idx
                                ].non_tensor_batch.get("length_bin", -1)
                            ),
                            "source_raw_gt_length": int(
                                prompts[
                                    source_group_idx
                                ].non_tensor_batch.get(
                                    "raw_gt_length", -1
                                )
                            ),
                            "prefix_turn_count": int(
                                candidate["best_turn"]
                            ),
                            "prefix_action_count": int(
                                candidate["best_action_count"]
                            ),
                            "saved_official_step_budget": int(
                                candidate["official_step_budget"]
                            ),
                            "saved_official_turn_budget": int(
                                candidate["official_turn_budget"]
                            ),
                            "expected_model_prefix_token_ids": (
                                running_states[source_idx][
                                    prefix_start:prefix_end
                                ]
                                .detach()
                                .cpu()
                                .tolist()
                            ),
                        }
                    )
                    bundle = _snapshot_online_rbs_source(
                        prompts,
                        vllm_inputs,
                        multi_modal_inputs,
                        source_group_idx=source_group_idx,
                        candidate=candidate,
                    )
                    added += int(
                        target_buffer.add_fresh(
                            bundle, current_step=online_rbs_source_step
                        )
                    )
                return added

            navigation_added = _add_maturation_candidates(
                online_rbs_group_candidates,
                queue_type="navigation",
                target_buffer=amr_buffer,
            )
            completion_added = 0
            if completion_enabled:
                completion_added = _add_maturation_candidates(
                    completion_group_candidates,
                    queue_type="completion",
                    target_buffer=completion_buffer,
                )

            navigation_state_path = _persist_amr_buffer(
                config,
                maturation_cfg,
                amr_buffer,
                current_step=online_rbs_source_step,
                queue_type="navigation",
            )
            completion_state_path = None
            if completion_enabled:
                completion_state_path = _persist_amr_buffer(
                    config,
                    completion_cfg,
                    completion_buffer,
                    current_step=online_rbs_source_step,
                    queue_type="completion",
                )
            print(
                " [Dual-State AMR] "
                f"rank={amr_rank}/{amr_world_size}, "
                f"scheduled_rank={scheduled_rank}, "
                f"scheduled_queue={amr_scheduled_queue}, "
                f"navigation_added={navigation_added}, "
                f"completion_added={completion_added}, "
                f"navigation_state={navigation_state_path}, "
                f"completion_state={completion_state_path}, "
                f"navigation_buffer="
                f"{amr_buffer.stats(current_step=online_rbs_source_step)}, "
                f"completion_buffer="
                f"{None if completion_buffer is None else completion_buffer.stats(current_step=online_rbs_source_step)}"
            )
        print(
            " [Counterfactual RBS] "
            f"eligible_initial_zero_groups="
            f"{len(online_rbs_group_candidates)}/{batch_size}"
        )
    elif online_rbs_enabled:
        online_rbs_group_candidates = select_online_rbs_group_candidates(
            info_list,
            task_success_list,
            rollout_n=sampling_params.n,
            source_step=int(prompts.meta_info.get("global_step", -1)),
            min_progress_m=float(online_rbs_cfg.get("min_progress_m", 1.0)),
            min_regression_m=float(
                online_rbs_cfg.get("min_regression_m", 0.5)
            ),
            min_steps_after_best=int(
                online_rbs_cfg.get("min_steps_after_best", 3)
            ),
            success_distance=float(
                online_rbs_cfg.get("success_distance", 3.0)
            ),
            max_best_distance=float(
                online_rbs_cfg.get("max_best_distance", 6.0)
            ),
            near_best_tolerance_m=float(
                online_rbs_cfg.get("near_best_tolerance_m", 0.5)
            ),
            max_prefix_actions=int(
                online_rbs_cfg.get("max_prefix_actions", 30)
            ),
            require_all_failed_group=False,
        )
        online_rbs_buffer = _get_online_rbs_buffer(config, online_rbs_cfg)
        added_candidates = 0
        for source_group_idx, candidate in online_rbs_group_candidates.items():
            source_rollout_group = int(candidate["source_rollout_index"]) // int(
                sampling_params.n
            )
            if source_rollout_group != int(source_group_idx):
                raise RuntimeError(
                    "online RBS candidate/source prompt group mismatch: "
                    f"{source_rollout_group} != {source_group_idx}"
                )
            bundle = _snapshot_online_rbs_source(
                prompts,
                vllm_inputs,
                multi_modal_inputs,
                source_group_idx=source_group_idx,
                candidate=candidate,
            )
            added_candidates += int(
                online_rbs_buffer.add(
                    bundle,
                    current_step=online_rbs_source_step,
                )
            )
        warmup_steps = int(online_rbs_cfg.get("warmup_steps", 0))
        if online_rbs_source_step > warmup_steps:
            online_rbs_target_quota = online_rbs_buffer.allocate_quota(
                batch_size=batch_size,
                fraction=float(online_rbs_cfg.get("target_fraction", 0.25)),
            )
        print(
            " [Online RBS] "
            f"mined_groups={len(online_rbs_group_candidates)}/{batch_size}, "
            f"added={added_candidates}, target_quota={online_rbs_target_quota}, "
            f"buffer={online_rbs_buffer.stats()}"
        )

    if (
        counterfactual_rbs_enabled
        and not is_validate
        and not state_action_il_enabled
    ):
        def _run_counterfactual_resample_batch(
            group_indices,
            *,
            candidates,
            bundles=None,
            n_branches,
            retry_round,
        ):
            """Roll out immediate C, historical AMR, or official retry groups."""

            group_indices = [int(group_idx) for group_idx in group_indices]
            n_branches = int(n_branches)
            if not group_indices:
                return None
            if len(candidates) != len(group_indices):
                raise RuntimeError("counterfactual retry candidate/group mismatch")
            if bundles is None:
                bundles = [None] * len(group_indices)
            if len(bundles) != len(group_indices):
                raise RuntimeError("counterfactual retry bundle/group mismatch")
            if n_branches not in {3, 4}:
                raise ValueError(f"unsupported retry branch count: {n_branches}")
            if n_branches == 3 and any(
                candidate is None for candidate in candidates
            ):
                raise RuntimeError("C retry requires one candidate per group")
            if n_branches == 4 and any(
                candidate is not None and bundle is None
                for candidate, bundle in zip(candidates, bundles)
            ):
                raise RuntimeError(
                    "historical n=4 retry requires an atomic prompt bundle"
                )
            if any(
                candidate is None and bundle is not None
                for candidate, bundle in zip(candidates, bundles)
            ):
                raise RuntimeError("retry bundle provided without a candidate")

            group_tensor = torch.tensor(group_indices, dtype=torch.long)
            ds_prompts = deepcopy(prompts[group_tensor])
            ds_vllm_inputs = [
                deepcopy(vllm_inputs[group_idx])
                for group_idx in group_indices
            ]
            ds_multi_modal_inputs = [
                deepcopy(multi_modal_inputs[group_idx])
                for group_idx in group_indices
            ]
            for ds_group_idx, (candidate, bundle) in enumerate(
                zip(candidates, bundles)
            ):
                if candidate is None:
                    continue
                if bundle is not None:
                    _install_online_rbs_source(
                        ds_prompts,
                        ds_vllm_inputs,
                        ds_multi_modal_inputs,
                        target_group_idx=ds_group_idx,
                        bundle=bundle,
                    )
                else:
                    source_group_idx = int(
                        candidate["source_rollout_index"]
                    ) // int(sampling_params.n)
                    if source_group_idx != group_indices[ds_group_idx]:
                        raise RuntimeError(
                            "counterfactual candidate/source group mismatch: "
                            f"{source_group_idx} != "
                            f"{group_indices[ds_group_idx]}"
                        )
                ds_prompts.non_tensor_batch["history_actions"][
                    ds_group_idx
                ] = list(candidate["history_actions"])
                ds_prompts.non_tensor_batch["history_action_groups"][
                    ds_group_idx
                ] = [
                    list(group)
                    for group in candidate["history_action_groups"]
                ]
                ds_prompts.non_tensor_batch["history_responses"][
                    ds_group_idx
                ] = list(candidate["history_responses"])
                ds_prompts.non_tensor_batch["expected_replay_trace"][
                    ds_group_idx
                ] = deepcopy(candidate["expected_replay_trace"])
                ds_prompts.non_tensor_batch["rbs_state_type"][
                    ds_group_idx
                ] = "recoverable_best"
                ds_prompts.non_tensor_batch["step_budget"][
                    ds_group_idx
                ] = int(candidate["remaining_action_budget"])
                ds_prompts.non_tensor_batch["turn_budget"][
                    ds_group_idx
                ] = int(candidate["remaining_turn_budget"])

            ds_observations, _, _, _ = env.reset(
                ds_prompts,
                ds_vllm_inputs,
                n=n_branches,
            )
            ds_vllm_input_list = []
            ds_running_states = []
            ds_running_action_masks = []
            ds_running_attn_masks = []
            ds_reward_tensor_list = []
            ds_active_mask = []
            ds_mm_input_list = []
            ds_tool_call_cnt_list = []
            ds_task_success_list = []
            ds_info_list = []
            ds_episode_len = []
            ds_replay_prefix_token_counts = []

            for ds_group_idx in range(len(group_indices)):
                candidate = candidates[ds_group_idx]
                for _ in range(n_branches):
                    ds_vllm_input_list.append(
                        deepcopy(ds_vllm_inputs[ds_group_idx])
                    )
                    prompt_ids = ds_prompts.batch["input_ids"][
                        ds_group_idx, :
                    ].clone()
                    ds_running_states.append(prompt_ids)
                    prompt_mask = ds_prompts.batch["attention_mask"][
                        ds_group_idx, :
                    ].clone()
                    ds_running_action_masks.append(prompt_mask)
                    ds_running_attn_masks.append(prompt_mask)
                    ds_reward_tensor_list.append(
                        torch.zeros_like(prompt_ids, dtype=torch.float)
                    )
                    ds_active_mask.append(True)
                    ds_mm_input_list.append(
                        deepcopy(ds_multi_modal_inputs[ds_group_idx])
                    )
                    ds_tool_call_cnt_list.append(0)
                    ds_task_success_list.append(False)
                    ds_info_list.append({})
                    ds_episode_len.append(
                        len(
                            ds_prompts[ds_group_idx].non_tensor_batch.get(
                                "history_actions"
                            )
                        )
                    )
                    ds_replay_prefix_token_counts.append(
                        -1 if candidate is not None else 0
                    )

            for idx, obs in enumerate(ds_observations):
                if (
                    "prompt_token_ids_vllm" not in obs
                    or "prompt_token_ids_model" not in obs
                ):
                    raise RuntimeError(
                        "VLNCE retry reset omitted model-context tokens"
                    )
                obs_token_ids_vllm = obs["prompt_token_ids_vllm"]
                obs_token_ids_model = obs["prompt_token_ids_model"].to(
                    ds_running_states[idx].device
                )
                if (
                    len(ds_vllm_input_list[idx]["prompt_token_ids"])
                    + len(obs_token_ids_vllm)
                    >= max_total_length
                    or ds_running_states[idx].shape[-1]
                    + len(obs_token_ids_model)
                    >= max_total_length
                ):
                    raise RuntimeError(
                        "counterfactual replay prefix exceeded max_total_length"
                    )
                ds_vllm_input_list[idx]["prompt_token_ids"] = (
                    _concat_vllm_input(
                        ds_vllm_input_list[idx]["prompt_token_ids"],
                        obs_token_ids_vllm,
                        tokenizer=tokenizer,
                    )
                )
                ds_running_states[idx] = torch.cat(
                    [ds_running_states[idx], obs_token_ids_model]
                )
                ds_reward_tensor_list[idx] = torch.cat(
                    [
                        ds_reward_tensor_list[idx],
                        torch.zeros(
                            len(obs_token_ids_model),
                            dtype=torch.float,
                            device=ds_reward_tensor_list[idx].device,
                        ),
                    ],
                    dim=-1,
                )
                obs_mask = torch.zeros(
                    len(obs_token_ids_model),
                    dtype=torch.int64,
                    device=ds_running_action_masks[idx].device,
                )
                ds_running_action_masks[idx] = torch.cat(
                    [ds_running_action_masks[idx], obs_mask]
                )
                ds_running_attn_masks[idx] = torch.cat(
                    [ds_running_attn_masks[idx], torch.ones_like(obs_mask)]
                )
                candidate = candidates[idx // n_branches]
                if candidate is not None:
                    ds_replay_prefix_token_counts[idx] = len(
                        obs_token_ids_model
                    )
                    if torch.any(
                        ds_running_action_masks[idx][
                            -len(obs_token_ids_model):
                        ]
                        != 0
                    ):
                        raise RuntimeError(
                            "counterfactual replay prefix entered policy loss"
                        )
                    expected_model_prefix = candidate.get(
                        "expected_model_prefix_token_ids"
                    )
                    if expected_model_prefix is not None:
                        expected_model_prefix = torch.tensor(
                            expected_model_prefix,
                            dtype=obs_token_ids_model.dtype,
                            device=obs_token_ids_model.device,
                        )
                        if not torch.equal(
                            obs_token_ids_model, expected_model_prefix
                        ):
                            raise RuntimeError(
                                "AMR replayed model token context differs from "
                                "the saved causal prefix"
                            )
                mm_data = obs.get("multi_modal_data", {})
                if "image" in mm_data:
                    ds_vllm_input_list[idx].setdefault(
                        "multi_modal_data", {"image": []}
                    )
                    ds_vllm_input_list[idx]["multi_modal_data"].setdefault(
                        "image", []
                    )
                    ds_vllm_input_list[idx]["multi_modal_data"]["image"] += (
                        mm_data["image"]
                    )
                mm_input = obs.get("multi_modal_inputs", {})
                if mm_input:
                    ds_mm_input_list[idx] = _merge_multi_modal_inputs(
                        ds_mm_input_list[idx], mm_input
                    )

            for turn in range(config.agent.max_turn_budget + 1):
                if not any(ds_active_mask):
                    break
                print(
                    " [Trajectory Rollout "
                    f"(C-RBS retry #{retry_round})] turn={turn}, "
                    f"bz={len(group_indices)}, n={n_branches}, "
                    f"num_active={sum(ds_active_mask)}"
                )
                ds_active_indices = [
                    idx
                    for idx, is_active in enumerate(ds_active_mask)
                    if is_active
                ]
                ds_active_vllm_inputs = [
                    ds_vllm_input_list[idx] for idx in ds_active_indices
                ]
                ds_actions = vllm_engine.generate(
                    prompts=ds_active_vllm_inputs,
                    sampling_params=agent_sampling_params,
                    use_tqdm=False,
                )
                if pg.is_first_rank:
                    obs_results = env.step(ds_active_indices, ds_actions)
                else:
                    obs_results = None
                ds_observations, ds_rewards, ds_dones, ds_infos = (
                    pg.broadcast_object(obs_results)
                )
                for idx, obs, act, rew, done, info in zip(
                    ds_active_indices,
                    ds_observations,
                    ds_actions,
                    ds_rewards,
                    ds_dones,
                    ds_infos,
                ):
                    response_token_ids = torch.tensor(
                        act.outputs[0].token_ids,
                        dtype=torch.int64,
                        device=ds_running_states[idx].device,
                    )
                    ds_running_states[idx] = torch.cat(
                        [ds_running_states[idx], response_token_ids]
                    )
                    ds_vllm_input_list[idx]["prompt_token_ids"] = (
                        _concat_vllm_input(
                            ds_vllm_input_list[idx]["prompt_token_ids"],
                            response_token_ids,
                            tokenizer=tokenizer,
                        )
                    )
                    action_reward = torch.zeros_like(
                        response_token_ids,
                        dtype=torch.float,
                        device=ds_reward_tensor_list[idx].device,
                    )
                    ds_reward_tensor_list[idx] = torch.cat(
                        [ds_reward_tensor_list[idx], action_reward]
                    )
                    ds_reward_tensor_list[idx][-1] += rew
                    action_mask = torch.ones_like(
                        response_token_ids,
                        dtype=torch.int64,
                        device=ds_running_action_masks[idx].device,
                    )
                    ds_running_action_masks[idx] = torch.cat(
                        [ds_running_action_masks[idx], action_mask]
                    )
                    ds_running_attn_masks[idx] = torch.cat(
                        [ds_running_attn_masks[idx], action_mask]
                    )
                    if (
                        ds_running_states[idx].shape[-1] >= max_total_length
                        or len(ds_vllm_input_list[idx]["prompt_token_ids"])
                        >= max_total_length
                    ):
                        raise RuntimeError(
                            "counterfactual retry exceeded max_total_length"
                        )
                    if info["task_success"]:
                        ds_task_success_list[idx] = True
                        if not done:
                            raise RuntimeError(
                                "successful VLNCE retry did not terminate"
                            )
                    if done:
                        ds_active_mask[idx] = False
                        ds_info_list[idx] = {
                            **info,
                            "from_dynamic_sampling": True,
                            "is_dynamic_sampling": True,
                            "dynamic_sampling_round": int(retry_round),
                        }
                        continue

                    ds_tool_call_cnt_list[idx] += len(info["actions"])
                    ds_episode_len[idx] += len(info["actions"])
                    if (
                        "prompt_token_ids_vllm" in obs
                        and "prompt_token_ids_model" in obs
                    ):
                        obs_token_ids_vllm = obs["prompt_token_ids_vllm"]
                        obs_token_ids_model = obs[
                            "prompt_token_ids_model"
                        ].to(ds_running_states[idx].device)
                        if (
                            len(ds_vllm_input_list[idx]["prompt_token_ids"])
                            + len(obs_token_ids_vllm)
                            >= max_total_length
                            or ds_running_states[idx].shape[-1]
                            + len(obs_token_ids_model)
                            >= max_total_length
                        ):
                            raise RuntimeError(
                                "counterfactual retry observation exceeded "
                                "max_total_length"
                            )
                        ds_vllm_input_list[idx]["prompt_token_ids"] = (
                            _concat_vllm_input(
                                ds_vllm_input_list[idx]["prompt_token_ids"],
                                obs_token_ids_vllm,
                                tokenizer=tokenizer,
                            )
                        )
                        ds_running_states[idx] = torch.cat(
                            [ds_running_states[idx], obs_token_ids_model]
                        )
                        ds_reward_tensor_list[idx] = torch.cat(
                            [
                                ds_reward_tensor_list[idx],
                                torch.zeros(
                                    len(obs_token_ids_model),
                                    dtype=torch.float,
                                    device=ds_reward_tensor_list[idx].device,
                                ),
                            ],
                            dim=-1,
                        )
                        obs_mask = torch.zeros(
                            len(obs_token_ids_model),
                            dtype=torch.int64,
                            device=ds_running_action_masks[idx].device,
                        )
                        ds_running_action_masks[idx] = torch.cat(
                            [ds_running_action_masks[idx], obs_mask]
                        )
                        ds_running_attn_masks[idx] = torch.cat(
                            [
                                ds_running_attn_masks[idx],
                                torch.ones_like(obs_mask),
                            ]
                        )
                        mm_data = obs.get("multi_modal_data", {})
                        if "image" in mm_data:
                            ds_vllm_input_list[idx].setdefault(
                                "multi_modal_data", {"image": []}
                            )
                            ds_vllm_input_list[idx][
                                "multi_modal_data"
                            ].setdefault("image", [])
                            ds_vllm_input_list[idx]["multi_modal_data"][
                                "image"
                            ] += mm_data["image"]
                        mm_input = obs.get("multi_modal_inputs", {})
                        if mm_input:
                            ds_mm_input_list[idx] = (
                                _merge_multi_modal_inputs(
                                    ds_mm_input_list[idx], mm_input
                                )
                            )
            if any(ds_active_mask):
                unfinished = [
                    idx
                    for idx, is_active in enumerate(ds_active_mask)
                    if is_active
                ]
                raise RuntimeError(
                    "counterfactual retry did not finish within turn budget: "
                    f"{unfinished[:8]}"
                )
            return {
                "states": ds_running_states,
                "action_masks": ds_running_action_masks,
                "attention_masks": ds_running_attn_masks,
                "rewards": ds_reward_tensor_list,
                "tool_counts": ds_tool_call_cnt_list,
                "successes": ds_task_success_list,
                "infos": ds_info_list,
                "episode_lengths": ds_episode_len,
                "mm_inputs": ds_mm_input_list,
                "prefix_token_counts": ds_replay_prefix_token_counts,
            }

        def _reset_replaced_branch_metadata(target_idx):
            recovery_triggered_list[target_idx] = False
            recovery_accepted_list[target_idx] = False
            recovery_branch_success_list[target_idx] = False
            recovery_attempted_branches_list[target_idx] = 0
            recovery_successful_branches_list[target_idx] = 0
            recovery_regret_reduction_list[target_idx] = 0.0
            recovery_extra_steps_list[target_idx] = 0
            recovery_original_failed_list[target_idx] = False
            sgca_hard_score_list[target_idx] = 0.0
            sgca_route_offset_risk_list[target_idx] = 0.0
            sgca_preference_bonus_list[target_idx] = 0.0
            sgca_counterfactual_delta_list[target_idx] = 0.0
            sgca_preference_advantage_list[target_idx] = 0.0
            sgca_original_penalty_list[target_idx] = 0.0
            sgca_preference_margin_hit_list[target_idx] = 0.0
            sgca_pair_retained_list[target_idx] = 0.0
            sgca_suffix_credit_tokens_list[target_idx] = 0
            sgca_suffix_credit_applied_list[target_idx] = 0.0
            state_action_il_loss_mask_list[target_idx] = torch.zeros_like(
                running_action_masks[target_idx]
            )
            state_action_il_steps_list[target_idx] = 0
            state_action_il_tokens_list[target_idx] = 0
            state_action_il_active_list[target_idx] = 0.0
            _reset_rollout_diagnostics(target_idx)

        def _discard_current_branch(target_idx):
            discarded_sampling_policy_tokens_list[target_idx] += int(
                running_action_masks[target_idx][
                    int(config.prompt_length):
                ].sum().item()
            )
            discarded_simulator_actions_list[target_idx] += int(
                info_list[target_idx].get("env_local_step", 0)
            ) + len(info_list[target_idx].get("replay_history_actions", []))
            dynamic_resample_rounds_list[target_idx] += 1

        def _install_official_retry(group_indices, retry_result):
            for result_group_idx, group_idx in enumerate(group_indices):
                group_idx = int(group_idx)
                group_start = group_idx * int(sampling_params.n)
                result_start = result_group_idx * int(sampling_params.n)
                online_rbs_applied_groups.discard(group_idx)
                for branch_idx in range(int(sampling_params.n)):
                    target_idx = group_start + branch_idx
                    result_idx = result_start + branch_idx
                    _discard_current_branch(target_idx)
                    running_states[target_idx] = retry_result["states"][
                        result_idx
                    ]
                    running_action_masks[target_idx] = retry_result[
                        "action_masks"
                    ][result_idx]
                    running_attn_masks[target_idx] = retry_result[
                        "attention_masks"
                    ][result_idx]
                    reward_tensor_list[target_idx] = retry_result["rewards"][
                        result_idx
                    ]
                    tool_call_cnt_list[target_idx] = retry_result[
                        "tool_counts"
                    ][result_idx]
                    task_success_list[target_idx] = retry_result["successes"][
                        result_idx
                    ]
                    info_list[target_idx] = retry_result["infos"][result_idx]
                    episode_len[target_idx] = retry_result[
                        "episode_lengths"
                    ][result_idx]
                    mm_input_list[target_idx] = retry_result["mm_inputs"][
                        result_idx
                    ]
                    replay_prefix_token_count_list[target_idx] = 0
                    rbs_is_sample_list[target_idx] = False
                    rbs_group_accepted_list[target_idx] = True
                    policy_turn_boundary_ends_list[target_idx] = []
                    _reset_replaced_branch_metadata(target_idx)

        def _install_amr_retry(group_idx, retry_result, bundle):
            group_idx = int(group_idx)
            group_start = group_idx * int(sampling_params.n)
            candidate = bundle["candidate"]
            branch_successes = [
                bool(value) for value in retry_result["successes"]
            ]
            success_count = sum(branch_successes)
            if len(branch_successes) != int(sampling_params.n):
                raise RuntimeError("AMR retry must contain exactly four branches")
            online_rbs_applied_groups.add(group_idx)
            for branch_idx in range(int(sampling_params.n)):
                target_idx = group_start + branch_idx
                _discard_current_branch(target_idx)
                running_states[target_idx] = retry_result["states"][branch_idx]
                running_action_masks[target_idx] = retry_result[
                    "action_masks"
                ][branch_idx]
                running_attn_masks[target_idx] = retry_result[
                    "attention_masks"
                ][branch_idx]
                reward_tensor_list[target_idx] = retry_result["rewards"][
                    branch_idx
                ]
                tool_call_cnt_list[target_idx] = retry_result["tool_counts"][
                    branch_idx
                ]
                task_success_list[target_idx] = branch_successes[branch_idx]
                branch_info = retry_result["infos"][branch_idx]
                info_list[target_idx] = {
                    **branch_info,
                    "recovery_sampling": {
                        "strategy": (
                            "goal_completion_maturation_4new"
                            if amr_scheduled_queue == "completion"
                            else "adaptive_maturation_4new"
                        ),
                        "maturation_queue": amr_scheduled_queue,
                        "candidate_id": candidate["candidate_id"],
                        "source_episode_id": candidate["episode_id"],
                        "source_scene_id": candidate.get(
                            "source_scene_id", ""
                        ),
                        "source_length_bin": candidate.get(
                            "source_length_bin", -1
                        ),
                        "scheduled_pool": candidate["scheduled_pool"],
                        "scheduled_age_bin": candidate[
                            "scheduled_age_bin"
                        ],
                        "attempt_count_before": candidate["attempt_count"],
                        "created_optimizer_step": candidate[
                            "created_optimizer_step"
                        ],
                        "scheduled_optimizer_step": candidate[
                            "scheduled_optimizer_step"
                        ],
                        "branch_index": branch_idx,
                        "branch_type": "current_policy_suffix",
                        "replay_prefix_actions": candidate[
                            "best_action_count"
                        ],
                        "replay_prefix_turns": candidate["best_turn"],
                        "official_step_budget": candidate[
                            "official_step_budget"
                        ],
                        "official_turn_budget": candidate[
                            "official_turn_budget"
                        ],
                        "remaining_action_budget": candidate[
                            "remaining_action_budget"
                        ],
                        "remaining_turn_budget": candidate[
                            "remaining_turn_budget"
                        ],
                        "group_success_count": success_count,
                        "accepted": bool(success_count > 0),
                    },
                }
                episode_len[target_idx] = retry_result[
                    "episode_lengths"
                ][branch_idx]
                mm_input_list[target_idx] = retry_result["mm_inputs"][
                    branch_idx
                ]
                replay_prefix_token_count_list[target_idx] = retry_result[
                    "prefix_token_counts"
                ][branch_idx]
                rbs_is_sample_list[target_idx] = True
                rbs_group_accepted_list[target_idx] = bool(success_count > 0)
                policy_turn_boundary_ends_list[target_idx] = []
                _reset_replaced_branch_metadata(target_idx)
                recovery_triggered_list[target_idx] = True
                recovery_accepted_list[target_idx] = bool(success_count > 0)
                recovery_branch_success_list[target_idx] = branch_successes[
                    branch_idx
                ]
                recovery_attempted_branches_list[target_idx] = 1
                recovery_successful_branches_list[target_idx] = int(
                    branch_successes[branch_idx]
                )
                recovery_original_failed_list[target_idx] = True
                recovery_extra_steps_list[target_idx] = int(
                    branch_info.get("env_local_step", 0)
                )
                try:
                    recovery_regret_reduction_list[target_idx] = float(
                        candidate["final_distance"]
                    ) - float(branch_info.get("distance_to_goal"))
                except (TypeError, ValueError):
                    recovery_regret_reduction_list[target_idx] = 0.0
            if (
                amr_scheduled_buffer is None
                or amr_scheduled_cfg is None
                or amr_scheduled_queue is None
            ):
                raise RuntimeError(
                    "maturation result lacks its scheduled queue state"
                )
            amr_scheduled_buffer.record_result(
                bundle,
                current_step=online_rbs_source_step,
                success_count=success_count,
            )
            amr_attempt_records[group_idx] = {
                "maturation_queue": amr_scheduled_queue,
                "candidate_id": candidate["candidate_id"],
                "source_episode_id": candidate["episode_id"],
                "scheduled_pool": candidate["scheduled_pool"],
                "scheduled_age_bin": candidate["scheduled_age_bin"],
                "attempt_count_before": candidate["attempt_count"],
                "success_count": success_count,
                "prefix_replay_actions": candidate["best_action_count"],
                "prefix_replay_turns": candidate["best_turn"],
                "remaining_action_budget": candidate[
                    "remaining_action_budget"
                ],
                "remaining_turn_budget": candidate[
                    "remaining_turn_budget"
                ],
                "recycled_after_attempt": bool(
                    success_count == 0
                    and int(candidate["attempt_count"]) + 1
                    < int(amr_scheduled_cfg.get("max_attempts", 2))
                ),
            }
            state_path = _persist_amr_buffer(
                config,
                amr_scheduled_cfg,
                amr_scheduled_buffer,
                current_step=online_rbs_source_step,
                queue_type=amr_scheduled_queue,
            )
            print(
                " [Dual-State AMR] result "
                f"target_initial_group={group_idx}, K={success_count}/4, "
                f"queue={amr_scheduled_queue}, "
                f"candidate={candidate['candidate_id']}, "
                f"state={state_path}, "
                f"buffer={amr_scheduled_buffer.stats(current_step=online_rbs_source_step)}"
            )
            return success_count

        initial_zero_groups = [
            group_idx
            for group_idx in range(batch_size)
            if not any(
                task_success_list[
                    group_idx
                    * int(sampling_params.n):(group_idx + 1)
                    * int(sampling_params.n)
                ]
            )
        ]
        amr_target_group = None
        if maturation_enabled and amr_scheduled_bundle is not None:
            if not initial_zero_groups:
                raise RuntimeError(
                    "AMR candidate was popped without an initial 0/4 slot"
                )
            amr_target_group = initial_zero_groups[0]
            amr_candidate = amr_scheduled_bundle["candidate"]
            amr_result = _run_counterfactual_resample_batch(
                [amr_target_group],
                candidates=[amr_candidate],
                bundles=[amr_scheduled_bundle],
                n_branches=4,
                retry_round=1,
            )
            _install_amr_retry(
                amr_target_group, amr_result, amr_scheduled_bundle
            )

        if maturation_enabled:
            # Every newly mined state is delayed in the buffer; none is used
            # by the immediate historical-anchor C path.
            c_groups = []
            ordinary_first_groups = [
                group_idx
                for group_idx in initial_zero_groups
                if group_idx != amr_target_group
            ]
        else:
            c_groups = [
                group_idx
                for group_idx in initial_zero_groups
                if group_idx in online_rbs_group_candidates
            ]
            ordinary_first_groups = [
                group_idx
                for group_idx in initial_zero_groups
                if group_idx not in online_rbs_group_candidates
            ]

        if c_groups:
            c_candidates = [
                online_rbs_group_candidates[group_idx]
                for group_idx in c_groups
            ]
            c_result = _run_counterfactual_resample_batch(
                c_groups,
                candidates=c_candidates,
                n_branches=3,
                retry_round=1,
            )
            for result_group_idx, (group_idx, candidate) in enumerate(
                zip(c_groups, c_candidates)
            ):
                group_start = group_idx * int(sampling_params.n)
                source_idx = int(candidate["source_rollout_index"])
                best_turn = int(candidate["best_turn"])
                if best_turn <= 0 or best_turn > len(
                    policy_turn_boundary_ends_list[source_idx]
                ):
                    raise RuntimeError(
                        "counterfactual best turn has no recorded tensor "
                        f"boundary: best_turn={best_turn}"
                    )
                prefix_end = int(
                    policy_turn_boundary_ends_list[source_idx][best_turn - 1]
                )
                prefix_start = int(config.prompt_length)
                if prefix_end <= prefix_start:
                    raise RuntimeError("counterfactual tensor prefix is empty")
                original_state = running_states[source_idx]
                original_action_mask = running_action_masks[source_idx].clone()
                original_attention_mask = running_attn_masks[source_idx]
                original_reward = reward_tensor_list[source_idx].clone()
                original_action_mask[prefix_start:prefix_end] = 0
                original_reward[prefix_start:prefix_end] = 0
                original_prefix_tokens = prefix_end - prefix_start
                original_info = deepcopy(info_list[source_idx])
                original_success = bool(task_success_list[source_idx])
                if original_success:
                    raise RuntimeError(
                        "counterfactual original suffix must be a failure"
                    )

                result_start = result_group_idx * 3
                for branch_idx in range(3):
                    result_idx = result_start + branch_idx
                    if (
                        c_result["prefix_token_counts"][result_idx]
                        != original_prefix_tokens
                    ):
                        raise RuntimeError(
                            "replayed model prefix length differs from the "
                            "original causal context: "
                            f"{c_result['prefix_token_counts'][result_idx]} "
                            f"!= {original_prefix_tokens}"
                        )
                    replayed_prefix = c_result["states"][result_idx][
                        prefix_start:prefix_end
                    ]
                    original_prefix = original_state[
                        prefix_start:prefix_end
                    ]
                    if not torch.equal(replayed_prefix, original_prefix):
                        raise RuntimeError(
                            "replayed model token context differs from the "
                            "original rollout prefix"
                        )

                old_group_indices = list(
                    range(group_start, group_start + int(sampling_params.n))
                )
                old_discard_tokens = [
                    int(
                        running_action_masks[idx][
                            int(config.prompt_length):
                        ].sum().item()
                    )
                    for idx in old_group_indices
                ]
                old_discard_actions = [
                    int(info_list[idx].get("env_local_step", 0))
                    for idx in old_group_indices
                ]
                old_rounds = [
                    int(dynamic_resample_rounds_list[idx])
                    for idx in old_group_indices
                ]

                for branch_idx in range(int(sampling_params.n)):
                    target_idx = group_start + branch_idx
                    if branch_idx == 0:
                        running_states[target_idx] = original_state
                        running_action_masks[target_idx] = original_action_mask
                        running_attn_masks[target_idx] = (
                            original_attention_mask
                        )
                        reward_tensor_list[target_idx] = original_reward
                        tool_call_cnt_list[target_idx] = tool_call_cnt_list[
                            source_idx
                        ]
                        task_success_list[target_idx] = original_success
                        episode_len[target_idx] = episode_len[source_idx]
                        mm_input_list[target_idx] = mm_input_list[source_idx]
                        branch_info = original_info
                        branch_type = "original_failed_suffix"
                        branch_success = original_success
                    else:
                        result_idx = result_start + branch_idx - 1
                        running_states[target_idx] = c_result["states"][
                            result_idx
                        ]
                        running_action_masks[target_idx] = c_result[
                            "action_masks"
                        ][result_idx]
                        running_attn_masks[target_idx] = c_result[
                            "attention_masks"
                        ][result_idx]
                        reward_tensor_list[target_idx] = c_result["rewards"][
                            result_idx
                        ]
                        tool_call_cnt_list[target_idx] = c_result[
                            "tool_counts"
                        ][result_idx]
                        task_success_list[target_idx] = c_result["successes"][
                            result_idx
                        ]
                        episode_len[target_idx] = c_result[
                            "episode_lengths"
                        ][result_idx]
                        mm_input_list[target_idx] = c_result["mm_inputs"][
                            result_idx
                        ]
                        branch_info = c_result["infos"][result_idx]
                        branch_type = "resampled_suffix"
                        branch_success = bool(
                            c_result["successes"][result_idx]
                        )
                    policy_turn_boundary_ends_list[target_idx] = []
                    replay_prefix_token_count_list[
                        target_idx
                    ] = original_prefix_tokens
                    rbs_is_sample_list[target_idx] = True
                    _reset_replaced_branch_metadata(target_idx)
                    dynamic_resample_rounds_list[target_idx] = (
                        old_rounds[branch_idx] + 1
                    )
                    if old_group_indices[branch_idx] != source_idx:
                        discarded_sampling_policy_tokens_list[
                            target_idx
                        ] += old_discard_tokens[branch_idx]
                        discarded_simulator_actions_list[
                            target_idx
                        ] += old_discard_actions[branch_idx]
                    recovery_triggered_list[target_idx] = True
                    recovery_branch_success_list[
                        target_idx
                    ] = branch_success
                    recovery_attempted_branches_list[target_idx] = 1
                    recovery_successful_branches_list[target_idx] = int(
                        branch_success
                    )
                    recovery_original_failed_list[target_idx] = True
                    branch_distance = branch_info.get("distance_to_goal")
                    try:
                        recovery_regret_reduction_list[target_idx] = float(
                            candidate["final_distance"]
                        ) - float(branch_distance)
                    except (TypeError, ValueError):
                        recovery_regret_reduction_list[target_idx] = 0.0
                    recovery_extra_steps_list[target_idx] = int(
                        branch_info.get("env_local_step", 0)
                    )
                    info_list[target_idx] = {
                        **branch_info,
                        "recovery_sampling": {
                            "strategy": "counterfactual_budget_preserving_rbs",
                            "candidate_id": candidate["candidate_id"],
                            "source_rollout_index": source_idx,
                            "branch_index": branch_idx,
                            "branch_type": branch_type,
                            "start_distance": candidate["start_distance"],
                            "best_distance": candidate["best_distance"],
                            "replay_prefix_actions": candidate[
                                "best_action_count"
                            ],
                            "replay_prefix_turns": candidate["best_turn"],
                            "official_step_budget": candidate[
                                "official_step_budget"
                            ],
                            "official_turn_budget": candidate[
                                "official_turn_budget"
                            ],
                            "remaining_action_budget": candidate[
                                "remaining_action_budget"
                            ],
                            "remaining_turn_budget": candidate[
                                "remaining_turn_budget"
                            ],
                            "original_final_distance": candidate[
                                "final_distance"
                            ],
                        },
                    }

                group_successes = task_success_list[
                    group_start:group_start + int(sampling_params.n)
                ]
                group_accepted = any(group_successes)
                online_rbs_applied_groups.add(group_idx)
                for target_idx in range(
                    group_start, group_start + int(sampling_params.n)
                ):
                    recovery_accepted_list[target_idx] = group_accepted
                    rbs_group_accepted_list[target_idx] = group_accepted
                    info_list[target_idx]["recovery_sampling"][
                        "group_success_count"
                    ] = int(sum(bool(value) for value in group_successes))
                    info_list[target_idx]["recovery_sampling"][
                        "accepted"
                    ] = group_accepted

        if ordinary_first_groups:
            ordinary_result = _run_counterfactual_resample_batch(
                ordinary_first_groups,
                candidates=[None] * len(ordinary_first_groups),
                n_branches=4,
                retry_round=1,
            )
            _install_official_retry(
                ordinary_first_groups, ordinary_result
            )

        second_retry_groups = [
            group_idx
            for group_idx in range(batch_size)
            if not any(
                task_success_list[
                    group_idx
                    * int(sampling_params.n):(group_idx + 1)
                    * int(sampling_params.n)
                ]
            )
        ]
        if second_retry_groups:
            second_result = _run_counterfactual_resample_batch(
                second_retry_groups,
                candidates=[None] * len(second_retry_groups),
                n_branches=4,
                retry_round=2,
            )
            _install_official_retry(second_retry_groups, second_result)

    # Legacy buffered online RBS and baseline dynamic sampling keep their
    # original homogeneous n=4 replacement path.
    if (
        not is_validate
        and not state_action_il_enabled
        and config.agent.get('enable_dynamic_sampling', False)
        and not counterfactual_rbs_enabled
    ):
        max_sample_attempts = int(config.agent.get('max_sample_attempts'))
        assert max_sample_attempts > 0
        n_attempts = 0
        while n_attempts < max_sample_attempts:
            n_attempts += 1
            group_success_tensor = torch.tensor(task_success_list, dtype=int).reshape(batch_size, sampling_params.n)
            group_success_count = group_success_tensor.sum(dim=1)
            group_recovery_accepted_tensor = torch.tensor(
                recovery_accepted_list,
                dtype=int,
            ).reshape(batch_size, sampling_params.n)
            group_recovery_accepted_count = (
                group_recovery_accepted_tensor.sum(dim=1)
            )
            groups_need_resample = torch.where(
                (group_success_count < 1)
                & (group_recovery_accepted_count < 1)
                & (~fixed_g4_group_tensor)
            )[0]
            if len(groups_need_resample) <= 0:
                break
            ds_prompts = deepcopy(prompts[groups_need_resample])
            ds_vllm_inputs = [vllm_inputs[i] for i in groups_need_resample]
            ds_multi_modal_inputs = [multi_modal_inputs[i] for i in groups_need_resample]

            ds_online_bundles = [None] * len(groups_need_resample)
            if online_rbs_enabled and online_rbs_target_quota > 0:
                scheduled_bundles = online_rbs_buffer.pop_best(
                    count=min(
                        online_rbs_target_quota,
                        len(groups_need_resample),
                    ),
                    current_step=online_rbs_source_step,
                )
                for ds_group_idx, bundle in enumerate(scheduled_bundles):
                    ds_online_bundles[ds_group_idx] = bundle
                print(
                    " [Online RBS] "
                    f"retry_groups={len(groups_need_resample)}, "
                    f"scheduled={len(scheduled_bundles)}, "
                    f"shortage={max(0, online_rbs_target_quota - len(scheduled_bundles))}, "
                    f"buffer={online_rbs_buffer.stats()}"
                )
            ds_online_candidates = [
                None if bundle is None else bundle["candidate"]
                for bundle in ds_online_bundles
            ]
            for ds_group_idx, bundle in enumerate(ds_online_bundles):
                if bundle is None:
                    continue
                _install_online_rbs_source(
                    ds_prompts,
                    ds_vllm_inputs,
                    ds_multi_modal_inputs,
                    target_group_idx=ds_group_idx,
                    bundle=bundle,
                )
                candidate = bundle["candidate"]
                ds_prompts.non_tensor_batch["history_actions"][ds_group_idx] = list(
                    candidate["history_actions"]
                )
                ds_prompts.non_tensor_batch["history_action_groups"][
                    ds_group_idx
                ] = [list(group) for group in candidate["history_action_groups"]]
                ds_prompts.non_tensor_batch["history_responses"][ds_group_idx] = list(
                    candidate["history_responses"]
                )
                ds_prompts.non_tensor_batch["expected_replay_trace"][
                    ds_group_idx
                ] = deepcopy(candidate["expected_replay_trace"])
                ds_prompts.non_tensor_batch["rbs_state_type"][
                    ds_group_idx
                ] = "recoverable_best"
                ds_prompts.non_tensor_batch["step_budget"][ds_group_idx] = int(
                    rbs_cfg.get("fixed_step_budget", 60)
                )
                ds_prompts.non_tensor_batch["turn_budget"][ds_group_idx] = int(
                    rbs_cfg.get("fixed_turn_budget", 20)
                )

            ds_observations, ds_rewards, ds_dones, ds_infos = env.reset(ds_prompts, ds_vllm_inputs, n=sampling_params.n)

            ds_vllm_input_list = []
            ds_running_states = []
            ds_running_action_masks = []
            ds_running_attn_masks = []
            ds_reward_tensor_list = []
            ds_active_mask = []
            ds_mm_input_list = []
            ds_tool_call_cnt_list = []
            ds_task_success_list = []
            ds_info_list = []
            ds_episode_len = []
            ds_ract_seed_traces = []

            for i in range(len(groups_need_resample)):
                for _ in range(sampling_params.n):
                    ds_vllm_input_list.append(deepcopy(ds_vllm_inputs[i]))
                    prompt_ids = ds_prompts.batch['input_ids'][i, :].clone()
                    ds_running_states.append(prompt_ids)
                    prompt_mask = ds_prompts.batch['attention_mask'][i, :].clone()
                    ds_running_action_masks.append(prompt_mask)
                    ds_running_attn_masks.append(prompt_mask)
                    reward_tensor = torch.zeros_like(prompt_ids, dtype=torch.float)
                    ds_reward_tensor_list.append(reward_tensor)
                    ds_active_mask.append(True)
                    ds_mm_input_list.append(deepcopy(ds_multi_modal_inputs[i]))
                    ds_tool_call_cnt_list.append(0)
                    ds_task_success_list.append(False)
                    ds_info_list.append({})
                    ds_ract_seed_traces.append([])

                    n_history_actions = len(ds_prompts[i].non_tensor_batch.get('history_actions'))
                    ds_episode_len.append(n_history_actions)

            # handle gt actions
            for idx, obs in enumerate(ds_observations):
                assert 'prompt_token_ids_vllm' in obs.keys() and 'prompt_token_ids_model' in obs.keys()
                obs_token_ids_vllm = obs['prompt_token_ids_vllm']
                obs_token_ids_model = obs['prompt_token_ids_model'].to(ds_running_states[idx].device)

                if len(ds_vllm_input_list[idx]['prompt_token_ids']) + len(obs_token_ids_vllm) >= max_total_length:
                    assert False
                if ds_running_states[idx].shape[-1] + len(obs_token_ids_model) >= max_total_length:
                    assert False

                ds_vllm_input_list[idx]['prompt_token_ids'] = _concat_vllm_input(
                    ds_vllm_input_list[idx]['prompt_token_ids'],
                    obs_token_ids_vllm,
                    tokenizer=tokenizer,
                )

                ds_running_states[idx] = torch.cat([ds_running_states[idx], obs_token_ids_model])
                obs_reward = torch.zeros(len(obs_token_ids_model), dtype=torch.float, device=ds_reward_tensor_list[idx].device)
                ds_reward_tensor_list[idx] = torch.cat([ds_reward_tensor_list[idx], obs_reward], dim=-1)

                if not config.agent.get('unmask_gt_actions', False):
                    obs_mask = torch.zeros(len(obs_token_ids_model), dtype=torch.int64, device=ds_running_action_masks[idx].device)
                    ds_running_action_masks[idx] = torch.cat([ds_running_action_masks[idx], obs_mask])
                else:
                    ds_running_action_masks[idx] = torch.cat([ds_running_action_masks[idx], obs["response_mask"].to(ds_running_action_masks[idx].device)])

                if rbs_pair_enabled:
                    source_group = int(
                        groups_need_resample[idx // sampling_params.n]
                    )
                    source_idx = (
                        source_group * sampling_params.n
                        + idx % sampling_params.n
                    )
                    online_candidate = ds_online_candidates[
                        idx // sampling_params.n
                    ]
                    if online_candidate is not None:
                        replay_prefix_token_count_list[source_idx] = len(
                            obs_token_ids_model
                        )
                        rbs_is_sample_list[source_idx] = True
                    else:
                        expected_prefix_tokens = replay_prefix_token_count_list[
                            source_idx
                        ]
                        if len(obs_token_ids_model) != expected_prefix_tokens:
                            raise RuntimeError(
                                "Dynamic replay prefix length changed across resets: "
                                f"expected={expected_prefix_tokens} "
                                f"actual={len(obs_token_ids_model)}"
                            )
                    if torch.any(
                        ds_running_action_masks[idx][
                            -len(obs_token_ids_model):
                        ]
                        != 0
                    ):
                        raise RuntimeError(
                            "Dynamic replay prefix entered the policy mask"
                        )
                
                attn_mask = torch.ones(len(obs_token_ids_model), dtype=torch.int64, device=ds_running_attn_masks[idx].device)
                ds_running_attn_masks[idx] = torch.cat([ds_running_attn_masks[idx], attn_mask])                

                mm_data = obs.get('multi_modal_data', {})
                if 'image' in mm_data.keys():
                    if 'multi_modal_data' not in ds_vllm_input_list[idx].keys():
                        ds_vllm_input_list[idx]['multi_modal_data'] = {"image": []}
                    if 'image' not in ds_vllm_input_list[idx]['multi_modal_data'].keys():
                        ds_vllm_input_list[idx]['multi_modal_data']['image'] = []
                    ds_vllm_input_list[idx]['multi_modal_data']['image'] += mm_data['image']


                mm_input = obs.get('multi_modal_inputs', {})
                if mm_input:
                    ds_mm_input_list[idx] = _merge_multi_modal_inputs(ds_mm_input_list[idx], mm_input)

                if ds_running_states[idx].shape[-1] >= max_total_length or len(ds_vllm_input_list[idx]['prompt_token_ids']) >= max_total_length:
                    assert False
                    
            for step in range(config.agent.max_turn_budget + 1):
                print(f' [Trajectory Rollout (Dynamic Sampling #{n_attempts})] turn={step}, bz={len(groups_need_resample)}, n={sampling_params.n}, num_active={sum(ds_active_mask)}')
                if sum(ds_active_mask) == 0:
                    break

                ds_active_indices = [idx for idx, is_active in enumerate(ds_active_mask) if is_active]
                ds_active_vllm_inputs = [vinput for vinput, is_active in zip(ds_vllm_input_list, ds_active_mask) if is_active]
                ds_sampling_params = agent_sampling_params
                if ract_enabled:
                    ds_sampling_params = []
                    for ds_idx in ds_active_indices:
                        ds_group_idx = ds_idx // int(sampling_params.n)
                        local_root = ds_idx % int(sampling_params.n)
                        source_prompt_idx = int(groups_need_resample[ds_group_idx])
                        seed = make_rollout_seed(
                            base_seed=ract_base_seed,
                            global_step=ract_global_step,
                            prompt_index=source_prompt_idx,
                            tree_id=100 + 10 * n_attempts + local_root,
                            child_id=0,
                            turn=step,
                        )
                        params = deepcopy(agent_sampling_params)
                        params.seed = seed
                        ds_sampling_params.append(params)
                        ds_ract_seed_traces[ds_idx].append(seed)
                ds_actions = vllm_engine.generate(
                    prompts=ds_active_vllm_inputs,
                    sampling_params=ds_sampling_params,
                    use_tqdm=False
                )
                if pg.is_first_rank:
                    obs_results = env.step(ds_active_indices, ds_actions)
                else:
                    obs_results = None
                obs_results = pg.broadcast_object(obs_results)
                ds_observations, ds_rewards, ds_dones, ds_infos = obs_results
               
                for idx, obs, act, rew, done, info in zip(ds_active_indices, ds_observations, ds_actions, ds_rewards, ds_dones, ds_infos):
                    # process response token ids
                    response_token_ids = torch.tensor(act.outputs[0].token_ids, dtype=torch.int64, device=ds_running_states[idx].device)
                    ds_running_states[idx] = torch.cat([ds_running_states[idx], response_token_ids])
                    ds_vllm_input_list[idx]['prompt_token_ids'] = _concat_vllm_input(
                        ds_vllm_input_list[idx]['prompt_token_ids'], 
                        response_token_ids,
                        tokenizer=tokenizer,
                    )

                    action_reward = torch.zeros_like(response_token_ids, dtype=torch.float, device=ds_reward_tensor_list[idx].device)
                    ds_reward_tensor_list[idx] = torch.cat([ds_reward_tensor_list[idx], action_reward])
                    ds_reward_tensor_list[idx][-1] += rew

                    action_mask = torch.ones_like(response_token_ids, dtype=torch.int64, device=ds_running_action_masks[idx].device)
                    ds_running_action_masks[idx] = torch.cat([ds_running_action_masks[idx], action_mask])
                    ds_running_attn_masks[idx] = torch.cat([ds_running_attn_masks[idx], action_mask])

                    # Ensure the last token is not obs
                    if ds_running_states[idx].shape[-1] >= max_total_length or len(ds_vllm_input_list[idx]['prompt_token_ids']) >= max_total_length:
                        assert False
                    
                    if info['task_success']:
                        ds_task_success_list[idx] = True
                        assert done

                    if done:
                        ds_active_mask[idx] = False
                        ds_info_list[idx] = {
                            **info,
                            "from_dynamic_sampling": True,
                            "is_dynamic_sampling": True,
                        }
                        continue

                    ds_tool_call_cnt_list[idx] += len(info['actions'])
                    ds_episode_len[idx] += len(info['actions'])

                    # process obs tokens and images
                    if 'prompt_token_ids_vllm' in obs.keys() and 'prompt_token_ids_model' in obs.keys():
                        obs_token_ids_vllm = obs['prompt_token_ids_vllm']
                        obs_token_ids_model = obs['prompt_token_ids_model'].to(ds_running_states[idx].device)

                        if len(ds_vllm_input_list[idx]['prompt_token_ids']) + len(obs_token_ids_vllm) >= max_total_length:
                            assert False
                        if ds_running_states[idx].shape[-1] + len(obs_token_ids_model) >= max_total_length:
                            assert False
                        
                        ds_vllm_input_list[idx]['prompt_token_ids'] = _concat_vllm_input(
                            ds_vllm_input_list[idx]['prompt_token_ids'], 
                            obs_token_ids_vllm,
                            tokenizer=tokenizer,
                        )

                        ds_running_states[idx] = torch.cat([ds_running_states[idx], obs_token_ids_model])
                        obs_reward = torch.zeros(len(obs_token_ids_model), dtype=torch.float, device=ds_reward_tensor_list[idx].device)
                        ds_reward_tensor_list[idx] = torch.cat([ds_reward_tensor_list[idx], obs_reward], dim=-1)

                        obs_mask = torch.zeros(len(obs_token_ids_model), dtype=torch.int64, device=ds_running_action_masks[idx].device)
                        ds_running_action_masks[idx] = torch.cat([ds_running_action_masks[idx], obs_mask])
                        attn_mask = torch.ones(len(obs_token_ids_model), dtype=torch.int64, device=ds_running_attn_masks[idx].device)
                        ds_running_attn_masks[idx] = torch.cat([ds_running_attn_masks[idx], attn_mask])

                        mm_data = obs.get('multi_modal_data', {})
                        if 'image' in mm_data.keys():
                            if 'multi_modal_data' not in ds_vllm_input_list[idx].keys():
                                ds_vllm_input_list[idx]['multi_modal_data'] = {"image": []}
                            ds_vllm_input_list[idx]['multi_modal_data']['image'] += mm_data['image']

                        
                        mm_input = obs.get('multi_modal_inputs', {})
                        if mm_input:
                            ds_mm_input_list[idx] = _merge_multi_modal_inputs(ds_mm_input_list[idx], mm_input)

                    if ds_running_states[idx].shape[-1] >= max_total_length or len(ds_vllm_input_list[idx]['prompt_token_ids']) >= max_total_length:
                        assert False
                        
            for i, idx in enumerate(groups_need_resample):
                group_idx = int(idx)
                from_range = slice(
                    group_idx * sampling_params.n,
                    (group_idx + 1) * sampling_params.n,
                )
                to_range = slice(i * sampling_params.n, (i + 1) * sampling_params.n)

                for discarded_idx in range(from_range.start, from_range.stop):
                    dynamic_resample_rounds_list[discarded_idx] += 1
                    discarded_sampling_policy_tokens_list[discarded_idx] += int(
                        running_action_masks[discarded_idx][
                            int(config.prompt_length):
                        ].sum().item()
                    )
                    discarded_simulator_actions_list[discarded_idx] += int(
                        info_list[discarded_idx].get("env_local_step", 0)
                    )

                running_states[from_range] = ds_running_states[to_range]
                running_action_masks[from_range] = ds_running_action_masks[to_range]
                running_attn_masks[from_range] = ds_running_attn_masks[to_range]
                reward_tensor_list[from_range] = ds_reward_tensor_list[to_range]
                tool_call_cnt_list[from_range] = ds_tool_call_cnt_list[to_range]
                task_success_list[from_range] = ds_task_success_list[to_range]
                episode_len[from_range] = ds_episode_len[to_range]
                info_list[from_range] = ds_info_list[to_range]
                mm_input_list[from_range] = ds_mm_input_list[to_range]
                recovery_triggered_list[from_range] = [False] * sampling_params.n
                recovery_accepted_list[from_range] = [False] * sampling_params.n
                recovery_branch_success_list[from_range] = [False] * sampling_params.n
                recovery_attempted_branches_list[from_range] = [0] * sampling_params.n
                recovery_successful_branches_list[from_range] = [0] * sampling_params.n
                recovery_regret_reduction_list[from_range] = [0.0] * sampling_params.n
                recovery_extra_steps_list[from_range] = [0] * sampling_params.n
                recovery_original_failed_list[from_range] = [
                    not bool(success)
                    for success in ds_task_success_list[to_range]
                ]
                sgca_hard_score_list[from_range] = [0.0] * sampling_params.n
                sgca_route_offset_risk_list[from_range] = [0.0] * sampling_params.n
                sgca_preference_bonus_list[from_range] = [0.0] * sampling_params.n
                sgca_counterfactual_delta_list[from_range] = [0.0] * sampling_params.n
                sgca_preference_advantage_list[from_range] = [0.0] * sampling_params.n
                sgca_original_penalty_list[from_range] = [0.0] * sampling_params.n
                sgca_preference_margin_hit_list[from_range] = [0.0] * sampling_params.n
                sgca_pair_retained_list[from_range] = [0.0] * sampling_params.n
                sgca_suffix_credit_tokens_list[from_range] = [0] * sampling_params.n
                sgca_suffix_credit_applied_list[from_range] = [0.0] * sampling_params.n
                state_prediction_steps_list[from_range] = [0] * sampling_params.n
                state_prediction_valid_list[from_range] = [0] * sampling_params.n
                state_prediction_comparable_list[from_range] = [0] * sampling_params.n
                state_progress_correct_list[from_range] = [0.0] * sampling_params.n
                state_route_offset_correct_list[from_range] = [0.0] * sampling_params.n
                state_target_direction_correct_list[from_range] = [0.0] * sampling_params.n
                state_stop_readiness_correct_list[from_range] = [0.0] * sampling_params.n
                state_aux_reward_list[from_range] = [0.0] * sampling_params.n
                for reset_idx in range(from_range.start, from_range.stop):
                    _reset_rollout_diagnostics(reset_idx)

                if ract_enabled:
                    # An official all-zero retry is deliberately four fresh,
                    # independent roots.  It restores the signal-density
                    # safeguard without pretending those roots share a state.
                    for local_root, target_idx in enumerate(
                        range(from_range.start, from_range.stop)
                    ):
                        ds_idx = to_range.start + local_root
                        ract_tree_id_list[target_idx] = local_root
                        ract_child_id_list[target_idx] = 0
                        ract_branch_stratum_list[target_idx] = -1
                        ract_branch_target_turn_list[target_idx] = -1
                        ract_branch_propensity_list[target_idx] = 0.0
                        ract_branch_reached_list[target_idx] = False
                        ract_branch_token_start_list[target_idx] = -1
                        ract_decode_seed_list[target_idx] = (
                            ds_ract_seed_traces[ds_idx][-1]
                            if ds_ract_seed_traces[ds_idx]
                            else -1
                        )
                        ract_decode_seed_trace_list[target_idx] = list(
                            ds_ract_seed_traces[ds_idx]
                        )
                        ract_physical_state_key_list[target_idx] = ""
                        ract_policy_context_hash_list[target_idx] = ""
                        ract_decoded_tokens_list[target_idx] = int(
                            ds_running_action_masks[ds_idx][
                                int(config.prompt_length):
                            ].sum().item()
                        )
                        ract_context_tokens_list[target_idx] = 0
                        ract_simulator_actions_list[target_idx] = int(
                            ds_info_list[ds_idx].get("env_local_step", 0)
                        )
                        ract_decode_seconds_list[target_idx] = 0.0
                        ract_env_seconds_list[target_idx] = 0.0
                        ract_valid_list[target_idx] = True
                        info_list[target_idx] = {
                            **info_list[target_idx],
                            "ract_retry_mode": "four_independent_roots",
                            "ract_retry_round": int(n_attempts),
                        }

                online_candidate = ds_online_candidates[i]
                if online_candidate is not None:
                    online_rbs_applied_groups.add(group_idx)
                    branch_successes = [
                        bool(success)
                        for success in ds_task_success_list[to_range]
                    ]
                    group_accepted = any(branch_successes)
                    successful_branches = sum(branch_successes)
                    for branch_idx, target_idx in enumerate(
                        range(from_range.start, from_range.stop)
                    ):
                        branch_info = info_list[target_idx]
                        branch_distance = branch_info.get("distance_to_goal")
                        try:
                            regret_reduction = float(
                                online_candidate["final_distance"]
                            ) - float(branch_distance)
                        except (TypeError, ValueError):
                            regret_reduction = 0.0
                        rbs_is_sample_list[target_idx] = True
                        rbs_group_accepted_list[target_idx] = group_accepted
                        recovery_triggered_list[target_idx] = True
                        recovery_accepted_list[target_idx] = group_accepted
                        recovery_branch_success_list[target_idx] = branch_successes[
                            branch_idx
                        ]
                        recovery_attempted_branches_list[target_idx] = 1
                        recovery_successful_branches_list[
                            target_idx
                        ] = int(branch_successes[branch_idx])
                        recovery_regret_reduction_list[
                            target_idx
                        ] = regret_reduction
                        recovery_extra_steps_list[target_idx] = int(
                            branch_info.get("env_local_step", 0)
                        )
                        recovery_original_failed_list[target_idx] = True
                        info_list[target_idx] = {
                            **branch_info,
                            "recovery_sampling": {
                                "strategy": "online_rbs",
                                "candidate_id": online_candidate["candidate_id"],
                                "source_rollout_index": online_candidate[
                                    "source_rollout_index"
                                ],
                                "branch_index": branch_idx,
                                "start_distance": online_candidate[
                                    "start_distance"
                                ],
                                "best_distance": online_candidate[
                                    "best_distance"
                                ],
                                "replay_prefix_actions": online_candidate[
                                    "best_action_count"
                                ],
                                "original_final_distance": online_candidate[
                                    "final_distance"
                                ],
                                "group_success_count": successful_branches,
                                "accepted": group_accepted,
                            },
                        }
    
    # rollout fallback
    if (
        not is_validate
        and not state_action_il_enabled
        and config.agent.get('enable_fallback', False)
    ):
        group_success_tensor = torch.tensor(task_success_list, dtype=int).reshape(batch_size, sampling_params.n)
        group_success_count = group_success_tensor.sum(dim=1)
        groups_need_fallback = torch.where(group_success_count < 1)[0]
        if len(groups_need_fallback) > 0:
            
            fb_prompts = prompts[groups_need_fallback]
            fb_vllm_inputs = [vllm_inputs[i] for i in groups_need_fallback]
            fb_multi_modal_inputs = [multi_modal_inputs[i] for i in groups_need_fallback]

            fb_observations, fb_rewards, fb_dones, fb_infos = env.reset(fb_prompts, fb_vllm_inputs, n=1)

            fb_running_states = []
            fb_running_action_masks = []
            fb_running_attn_masks = []
            fb_reward_tensor_list = []
            fb_active_mask = []
            fb_mm_input_list = []
            fb_tool_call_cnt_list = []
            fb_task_success_list = []
            fb_info_list = []
            fb_episode_len = []
            
            fb_actions_list = []

            for i in range(len(groups_need_fallback)):
                prompt_ids = fb_prompts.batch['input_ids'][i, :].clone()
                fb_running_states.append(prompt_ids)
                prompt_mask = fb_prompts.batch['attention_mask'][i, :].clone()
                fb_running_action_masks.append(prompt_mask)
                fb_running_attn_masks.append(prompt_mask)
                reward_tensor = torch.zeros_like(prompt_ids, dtype=torch.float)
                fb_reward_tensor_list.append(reward_tensor)
                fb_active_mask.append(True)
                fb_mm_input_list.append(deepcopy(fb_multi_modal_inputs[i]))
                fb_tool_call_cnt_list.append(0)
                fb_task_success_list.append(False)
                fb_info_list.append({})
                
                n_history_actions = len(fb_prompts[i].non_tensor_batch.get('history_actions'))
                fb_episode_len.append(n_history_actions)
                
                full_gt_actions = fb_prompts[i].non_tensor_batch.get('full_gt_action_seqs')
                fb_actions = full_gt_actions[n_history_actions:]
                fb_actions_list.append(fb_actions)
                assert len(fb_actions) >= 1

            max_total_length = config.prompt_length + config.response_length

            # handle gt actions
            for idx, obs in enumerate(fb_observations):
                assert 'prompt_token_ids_model' in obs.keys()
                obs_token_ids_model = obs['prompt_token_ids_model'].to(fb_running_states[idx].device)

                if fb_running_states[idx].shape[-1] + len(obs_token_ids_model) >= max_total_length:
                    assert False

                fb_running_states[idx] = torch.cat([fb_running_states[idx], obs_token_ids_model])
                obs_reward = torch.zeros(len(obs_token_ids_model), dtype=torch.float, device=fb_reward_tensor_list[idx].device)
                fb_reward_tensor_list[idx] = torch.cat([fb_reward_tensor_list[idx], obs_reward], dim=-1)
               
                if not config.agent.get('unmask_gt_actions', False):
                    obs_mask = torch.zeros(len(obs_token_ids_model), dtype=torch.int64, device=fb_running_action_masks[idx].device)
                    fb_running_action_masks[idx] = torch.cat([fb_running_action_masks[idx], obs_mask])
                else:
                    fb_running_action_masks[idx] = torch.cat([fb_running_action_masks[idx], obs["response_mask"].to(fb_running_action_masks[idx].device)])
                
                attn_mask = torch.ones(len(obs_token_ids_model), dtype=torch.int64, device=fb_running_attn_masks[idx].device)
                fb_running_attn_masks[idx] = torch.cat([fb_running_attn_masks[idx], attn_mask])                

                mm_input = obs.get('multi_modal_inputs', {})
                if mm_input:
                    fb_mm_input_list[idx] = _merge_multi_modal_inputs(fb_mm_input_list[idx], mm_input)

                if fb_running_states[idx].shape[-1] >= max_total_length:
                    assert False
    
    
            max_actions_per_step = config.agent.max_actions_per_step
            action_sep = config.agent.action_sep
            
            fb_max_turns = math.ceil(max(len(fb_actions) for fb_actions in fb_actions_list) / max_actions_per_step)
            assert fb_max_turns <= config.agent.max_turn_budget
            
            for step in range(config.agent.max_turn_budget + 1):
                print(f' [Trajectory Rollout (Fallback)] turn={step}, bz={len(groups_need_fallback)}, n={1}, num_active={sum(fb_active_mask)}')

                if sum(fb_active_mask) == 0:
                    break

                fb_active_indices = [idx for idx, is_active in enumerate(fb_active_mask) if is_active]
               
                # fake vllm generation output                
                left_bound = step * max_actions_per_step
                right_bound = left_bound + max_actions_per_step
                fb_act = [f"{(action_sep + ' ').join(fb_actions_list[idx][left_bound:right_bound])}<|im_end|>" for idx in fb_active_indices]
                
                fb_token_ids = [tokenizer.encode(act, add_special_tokens=False) for act in fb_act]
                fb_actions = [SimpleNamespace(outputs=[SimpleNamespace(token_ids=token_ids, text=act, finish_reason='')]) for act, token_ids in zip(fb_act, fb_token_ids)]
                
                obs_results = env.step(fb_active_indices, fb_actions)
                fb_observations, fb_rewards, fb_dones, fb_infos = obs_results

                for idx, obs, act, rew, done, info in zip(fb_active_indices, fb_observations, fb_actions, fb_rewards, fb_dones, fb_infos):
                    # process response token ids
                    response_token_ids = torch.tensor(act.outputs[0].token_ids, dtype=torch.int64, device=fb_running_states[idx].device)
                    fb_running_states[idx] = torch.cat([fb_running_states[idx], response_token_ids])

                    action_reward = torch.zeros_like(response_token_ids, dtype=torch.float, device=fb_reward_tensor_list[idx].device)
                    fb_reward_tensor_list[idx] = torch.cat([fb_reward_tensor_list[idx], action_reward])
                    fb_reward_tensor_list[idx][-1] += rew

                    action_mask = torch.ones_like(response_token_ids, dtype=torch.int64, device=fb_running_action_masks[idx].device)
                    fb_running_action_masks[idx] = torch.cat([fb_running_action_masks[idx], action_mask])
                    fb_running_attn_masks[idx] = torch.cat([fb_running_attn_masks[idx], action_mask])

                    # Ensure the last token is not obs
                    if fb_running_states[idx].shape[-1] >= max_total_length:
                        assert False
                    
                    if info['task_success']:
                        fb_task_success_list[idx] = True
                        assert done

                    if done:
                        fb_active_mask[idx] = False
                        fb_info_list[idx] = {
                            **info,
                            "is_fallback": True,
                        }
                        continue
                    
                    fb_tool_call_cnt_list[idx] += len(info['actions'])
                    fb_episode_len[idx] += len(info['actions'])

                    # process obs tokens and images
                    if 'prompt_token_ids_model' in obs.keys():
                        obs_token_ids_model = obs['prompt_token_ids_model'].to(fb_running_states[idx].device)

                        if fb_running_states[idx].shape[-1] + len(obs_token_ids_model) >= max_total_length:
                            assert False

                        fb_running_states[idx] = torch.cat([fb_running_states[idx], obs_token_ids_model])
                        obs_reward = torch.zeros(len(obs_token_ids_model), dtype=torch.float, device=fb_reward_tensor_list[idx].device)
                        fb_reward_tensor_list[idx] = torch.cat([fb_reward_tensor_list[idx], obs_reward], dim=-1)

                        obs_mask = torch.zeros(len(obs_token_ids_model), dtype=torch.int64, device=fb_running_action_masks[idx].device)
                        fb_running_action_masks[idx] = torch.cat([fb_running_action_masks[idx], obs_mask])
                        attn_mask = torch.ones(len(obs_token_ids_model), dtype=torch.int64, device=fb_running_attn_masks[idx].device)
                        fb_running_attn_masks[idx] = torch.cat([fb_running_attn_masks[idx], attn_mask])

                        mm_input = obs.get('multi_modal_inputs', {})
                        if mm_input:
                            fb_mm_input_list[idx] = _merge_multi_modal_inputs(fb_mm_input_list[idx], mm_input)

                    if fb_running_states[idx].shape[-1] >= max_total_length:
                        assert False
                                                
            assert all(fb_task_success_list)

            # Restore the fallback results to the original lists.
            # Here, we replace the last item in each group that requires a fallback with the corresponding fallback results.
            for i, idx in enumerate(groups_need_fallback):
                idx_to_replace = idx * sampling_params.n + (sampling_params.n - 1)
                running_states[idx_to_replace] = fb_running_states[i]
                running_action_masks[idx_to_replace] = fb_running_action_masks[i]
                running_attn_masks[idx_to_replace] = fb_running_attn_masks[i]
                reward_tensor_list[idx_to_replace] = fb_reward_tensor_list[i]
                tool_call_cnt_list[idx_to_replace] = fb_tool_call_cnt_list[i]
                task_success_list[idx_to_replace] = fb_task_success_list[i]
                episode_len[idx_to_replace] = fb_episode_len[i]
                info_list[idx_to_replace] = fb_info_list[i]
                mm_input_list[idx_to_replace] = fb_mm_input_list[i]
                recovery_triggered_list[idx_to_replace] = False
                recovery_accepted_list[idx_to_replace] = False
                recovery_branch_success_list[idx_to_replace] = False
                recovery_attempted_branches_list[idx_to_replace] = 0
                recovery_successful_branches_list[idx_to_replace] = 0
                recovery_regret_reduction_list[idx_to_replace] = 0.0
                recovery_extra_steps_list[idx_to_replace] = 0
                recovery_original_failed_list[idx_to_replace] = False
                sgca_hard_score_list[idx_to_replace] = 0.0
                sgca_route_offset_risk_list[idx_to_replace] = 0.0
                sgca_preference_bonus_list[idx_to_replace] = 0.0
                sgca_counterfactual_delta_list[idx_to_replace] = 0.0
                sgca_preference_advantage_list[idx_to_replace] = 0.0
                sgca_original_penalty_list[idx_to_replace] = 0.0
                sgca_preference_margin_hit_list[idx_to_replace] = 0.0
                sgca_pair_retained_list[idx_to_replace] = 0.0
                sgca_suffix_credit_tokens_list[idx_to_replace] = 0
                sgca_suffix_credit_applied_list[idx_to_replace] = 0.0
                state_prediction_steps_list[idx_to_replace] = 0
                state_prediction_valid_list[idx_to_replace] = 0
                state_prediction_comparable_list[idx_to_replace] = 0
                state_progress_correct_list[idx_to_replace] = 0.0
                state_route_offset_correct_list[idx_to_replace] = 0.0
                state_target_direction_correct_list[idx_to_replace] = 0.0
                state_stop_readiness_correct_list[idx_to_replace] = 0.0
                state_aux_reward_list[idx_to_replace] = 0.0
                _reset_rollout_diagnostics(idx_to_replace)

    # Capture sampled suffix tokens before a rejected RBS group is masked out.
    # This lets paired runs report both generation compute and actor-used tokens.
    sampled_policy_token_count_list = [
        int(mask[int(config.prompt_length):].sum().item())
        for mask in running_action_masks
    ]
    total_sampled_policy_token_count_list = [
        sampled + discarded
        for sampled, discarded in zip(
            sampled_policy_token_count_list,
            discarded_sampling_policy_tokens_list,
        )
    ]

    if rbs_pair_enabled:
        require_success_group = bool(
            rbs_cfg.get("require_success_group", True)
        )
        mask_zero_success_groups = bool(
            rbs_cfg.get("mask_zero_success_groups", False)
        )
        for group_idx, state_type in enumerate(prompt_rbs_state_types):
            group_start = group_idx * sampling_params.n
            group_end = group_start + sampling_params.n
            is_rbs_group = not (
                state_type != "recoverable_best"
                and group_idx not in online_rbs_applied_groups
            )
            if not is_rbs_group and not mask_zero_success_groups:
                continue
            group_has_success = any(task_success_list[group_start:group_end])
            accepted = group_has_success or not require_success_group
            for idx in range(group_start, group_end):
                rbs_group_accepted_list[idx] = accepted
                if not accepted:
                    # Keep tensor shapes stable while making the entire group
                    # invisible to GRPO and the actor policy loss.
                    running_action_masks[idx] = torch.zeros_like(
                        running_action_masks[idx]
                    )
                    info_list[idx] = {
                        **info_list[idx],
                        "rbs_rejected_reason": (
                            "no_success_after_rbs_resampling"
                            if is_rbs_group
                            else "no_success_after_normal_resampling"
                        ),
                    }

    policy_loss_token_count_list = [
        int(mask[int(config.prompt_length):].sum().item())
        for mask in running_action_masks
    ]

    pac_anchor_candidate_mask_list = []
    for state, action_mask, success in zip(
        running_states, running_action_masks, task_success_list
    ):
        anchor_mask = torch.zeros_like(state, dtype=torch.int64)
        if bool(success):
            if action_mask.shape != state.shape:
                raise RuntimeError(
                    "PAC route action mask/state shape mismatch: "
                    f"{tuple(action_mask.shape)} != {tuple(state.shape)}"
                )
            anchor_mask.copy_(action_mask.to(torch.int64))
            # The shared policy-action mask already excludes observations and
            # replay prefix. Keep an explicit prompt invariant so a future
            # rollout refactor cannot silently train on the prompt.
            anchor_mask[: int(config.prompt_length)] = 0
        pac_anchor_candidate_mask_list.append(anchor_mask)
    
    for idx, info in enumerate(info_list):
        initial_group_idx = idx // int(sampling_params.n)
        policy_action_spans = _response_policy_action_spans(
            running_action_masks[idx],
            int(config.prompt_length),
        )
        info_list[idx] = {
            **info,
            "initial_normal_episode_id": initial_episode_ids[
                initial_group_idx
            ],
            "initial_normal_group_success_count": (
                initial_group_success_counts[initial_group_idx]
            ),
            "initial_normal_branch_task_success": bool(
                initial_task_success_list[idx]
            ),
            "initial_normal_branch_oracle_success": bool(
                initial_oracle_success_list[idx]
            ),
            "initial_normal_group_oracle_success_count": (
                initial_group_oracle_success_counts[initial_group_idx]
            ),
            "initial_normal_length_bin": initial_length_bins[
                initial_group_idx
            ],
            "initial_normal_raw_gt_length": initial_raw_gt_lengths[
                initial_group_idx
            ],
            "initial_normal_frontier_role": initial_frontier_roles[
                initial_group_idx
            ],
            "precommitted_fixed_g4": bool(
                initial_frontier_roles[initial_group_idx]
                in dynamic_sampling_fixed_g4_roles
            ),
            "initial_normal_scene_id": initial_scene_ids[
                initial_group_idx
            ],
            "initial_normal_closed_loop_trace": deepcopy(
                initial_closed_loop_trace_list[idx]
            ),
            "amr_attempt": deepcopy(
                amr_attempt_records.get(initial_group_idx)
            ),
            "recovery_triggered": recovery_triggered_list[idx],
            "recovery_accepted": recovery_accepted_list[idx],
            "recovery_branch_success": recovery_branch_success_list[idx],
            "recovery_attempted_branches": recovery_attempted_branches_list[idx],
            "recovery_successful_branches": recovery_successful_branches_list[idx],
            "recovery_regret_reduction_m": recovery_regret_reduction_list[idx],
            "recovery_extra_simulator_steps": recovery_extra_steps_list[idx],
            "recovery_original_failed": recovery_original_failed_list[idx],
            "sgca_hard_score": sgca_hard_score_list[idx],
            "sgca_route_offset_risk": sgca_route_offset_risk_list[idx],
            "sgca_preference_bonus": sgca_preference_bonus_list[idx],
            "sgca_counterfactual_delta": sgca_counterfactual_delta_list[idx],
            "sgca_preference_advantage": sgca_preference_advantage_list[idx],
            "sgca_original_penalty": sgca_original_penalty_list[idx],
            "sgca_preference_margin_hit": sgca_preference_margin_hit_list[idx],
            "sgca_pair_retained": sgca_pair_retained_list[idx],
            "sgca_suffix_credit_tokens": sgca_suffix_credit_tokens_list[idx],
            "sgca_suffix_credit_applied": sgca_suffix_credit_applied_list[idx],
            "state_prediction_steps": state_prediction_steps_list[idx],
            "state_prediction_valid": state_prediction_valid_list[idx],
            "state_prediction_comparable": state_prediction_comparable_list[idx],
            "state_progress_correct": state_progress_correct_list[idx],
            "state_clause_correct": state_clause_correct_list[idx],
            "state_route_offset_correct": state_route_offset_correct_list[idx],
            "state_target_direction_correct": state_target_direction_correct_list[idx],
            "state_stop_readiness_correct": state_stop_readiness_correct_list[idx],
            "state_aux_reward": state_aux_reward_list[idx],
            "free_state_steps": free_state_steps_list[idx],
            "free_state_valid": free_state_valid_list[idx],
            "free_state_comparable": free_state_comparable_list[idx],
            "free_state_clause_correct": free_state_clause_correct_list[idx],
            "free_state_progress_correct": free_state_progress_correct_list[idx],
            "free_state_route_offset_correct": free_state_route_offset_correct_list[idx],
            "free_state_target_direction_correct": free_state_target_direction_correct_list[idx],
            "free_state_stop_readiness_correct": free_state_stop_readiness_correct_list[idx],
            "free_action_steps": free_action_steps_list[idx],
            "free_action_valid": free_action_valid_list[idx],
            "free_action_expert_match": free_action_expert_match_list[idx],
            "state_consistency_wrong_stop_by_stop_readiness": state_consistency_wrong_stop_list[idx],
            "state_consistency_premature_stop_by_clause": state_consistency_premature_stop_list[idx],
            "state_consistency_target_direction_action_mismatch": state_consistency_direction_mismatch_list[idx],
            "state_consistency_clause_regression": state_consistency_clause_regression_list[idx],
            "state_consistency_reward": state_consistency_reward_list[idx],
            "sgca_semantic_stagnation": sgca_semantic_stagnation_list[idx],
            "sgca_semantic_regression": sgca_semantic_regression_list[idx],
            "sgca_premature_stop_by_clause": sgca_premature_stop_by_clause_list[idx],
            "sgca_semantic_hard_score": sgca_semantic_hard_score_list[idx],
            "sgca_semantic_progress_gain_original": sgca_semantic_progress_gain_original_list[idx],
            "sgca_semantic_progress_gain_recovery": sgca_semantic_progress_gain_recovery_list[idx],
            "sgca_semantic_progress_delta": sgca_semantic_progress_delta_list[idx],
            "state_action_il_active": state_action_il_active_list[idx],
            "state_action_il_steps": state_action_il_steps_list[idx],
            "state_action_il_tokens": state_action_il_tokens_list[idx],
            "rbs_is_sample": rbs_is_sample_list[idx],
            "rbs_group_accepted": rbs_group_accepted_list[idx],
            "replay_prefix_tokens": replay_prefix_token_count_list[idx],
            "sampled_policy_tokens": sampled_policy_token_count_list[idx],
            "policy_loss_tokens": policy_loss_token_count_list[idx],
            "policy_action_token_spans": policy_action_spans,
            "total_sampled_policy_tokens": total_sampled_policy_token_count_list[idx],
            "discarded_sampling_policy_tokens": discarded_sampling_policy_tokens_list[idx],
            "dynamic_resample_rounds": dynamic_resample_rounds_list[idx],
            "discarded_simulator_actions": discarded_simulator_actions_list[idx],
            "ract_enabled": bool(ract_enabled),
            "ract_tree_id": ract_tree_id_list[idx],
            "ract_child_id": ract_child_id_list[idx],
            "ract_branch_stratum": ract_branch_stratum_list[idx],
            "ract_branch_target_turn": ract_branch_target_turn_list[idx],
            "ract_branch_propensity": ract_branch_propensity_list[idx],
            "ract_branch_reached": ract_branch_reached_list[idx],
            "ract_valid": ract_valid_list[idx],
            "ract_branch_token_start": ract_branch_token_start_list[idx],
            "ract_decode_seed_trace": list(ract_decode_seed_trace_list[idx]),
            "ract_physical_state_key": ract_physical_state_key_list[idx],
            "ract_policy_context_hash": ract_policy_context_hash_list[idx],
            "ract_decoded_tokens": ract_decoded_tokens_list[idx],
            "ract_context_tokens": ract_context_tokens_list[idx],
            "ract_simulator_actions": ract_simulator_actions_list[idx],
            "ract_decode_seconds": ract_decode_seconds_list[idx],
            "ract_env_seconds": ract_env_seconds_list[idx],
        }

    env.close()
    target_device = prompts.batch['input_ids'].device
    running_states = [state[: max_total_length] for state in running_states]
    state_tensor = pad_2d_list_to_length(running_states, tokenizer.pad_token_id, max_total_length).to(target_device)

    running_action_masks = [mask[: max_total_length] for mask in running_action_masks]
    action_mask_tensor = pad_2d_list_to_length(running_action_masks, 0, max_total_length).to(target_device)

    ract_prefix_masks = []
    ract_cf_masks = []
    for idx, action_mask in enumerate(running_action_masks):
        prefix_mask = torch.zeros_like(action_mask, dtype=torch.int64)
        cf_mask = torch.zeros_like(action_mask, dtype=torch.int64)
        if ract_enabled and ract_valid_list[idx]:
            child_id = ract_child_id_list[idx]
            reached = ract_branch_reached_list[idx]
            if child_id == 0:
                if reached:
                    boundary = int(ract_branch_token_start_list[idx])
                    if boundary < int(config.prompt_length):
                        raise RuntimeError(
                            "Causal-RACT branch boundary precedes the prompt"
                        )
                    prefix_mask[:boundary] = action_mask[:boundary]
                    cf_mask[boundary:] = action_mask[boundary:]
                else:
                    prefix_mask.copy_(action_mask)
            elif reached:
                # The shadow's shared prefix was physically replayed and has
                # action_mask=0.  Only independently decoded suffix actions
                # can receive counterfactual credit.
                cf_mask.copy_(action_mask)
        if torch.any(prefix_mask.bool() & cf_mask.bool()):
            raise RuntimeError("Causal-RACT credit masks overlap")
        if torch.any((prefix_mask | cf_mask).bool() & ~action_mask.bool()):
            raise RuntimeError("Causal-RACT credits a non-policy token")
        ract_prefix_masks.append(prefix_mask)
        ract_cf_masks.append(cf_mask)
    ract_prefix_mask_tensor = pad_2d_list_to_length(
        ract_prefix_masks, 0, max_total_length
    ).to(target_device)[:, -config.response_length:]
    ract_cf_mask_tensor = pad_2d_list_to_length(
        ract_cf_masks, 0, max_total_length
    ).to(target_device)[:, -config.response_length:]

    replay_prefix_masks = []
    for state, prefix_token_count in zip(
        running_states, replay_prefix_token_count_list
    ):
        prefix_mask = torch.zeros_like(state, dtype=torch.int64)
        prefix_start = int(config.prompt_length)
        prefix_end = min(
            int(state.shape[-1]), prefix_start + int(prefix_token_count)
        )
        prefix_mask[prefix_start:prefix_end] = 1
        replay_prefix_masks.append(prefix_mask)
    replay_prefix_mask_tensor = pad_2d_list_to_length(
        replay_prefix_masks, 0, max_total_length
    ).to(target_device)
    assert_no_replay_prefix_loss(
        action_mask_tensor,
        replay_prefix_mask_tensor,
        context="rollout action mask",
    )

    running_attn_masks = [mask[: max_total_length] for mask in running_attn_masks]
    attn_mask_tensor = pad_2d_list_to_length(running_attn_masks, 0, max_total_length).to(target_device)
    if processor is not None and processor.image_processor.__class__.__name__ == "Qwen2VLImageProcessor":
        # For Qwen-VL: (n*bs, 3, seq_len)
        position_ids_list = [
            get_rope_index(
                processor,
                input_ids=state_tensor[i, :],
                image_grid_thw=mm_input_list[i].get("image_grid_thw", None),
                video_grid_thw=mm_input_list[i].get("video_grid_thw", None),
                second_per_grid_ts=mm_input_list[i].get("second_per_grid_ts", None),
                attention_mask=attn_mask_tensor[i, :],
            ) for i in range(batch_size * sampling_params.n)
        ]
        position_ids_tensor = torch.stack(position_ids_list, dim=0)
    else:
        # For LM: (n*bs, seq_len)
        position_ids_tensor = compute_position_id_with_mask(attn_mask_tensor)

    reward_tensor_list = [reward[: max_total_length] for reward in reward_tensor_list]
    reward_tensor = pad_2d_list_to_length(reward_tensor_list, 0.0, max_total_length).to(target_device)

    tool_call_tensor = torch.tensor(tool_call_cnt_list, dtype=torch.float32).to(target_device).unsqueeze(1)
    task_success_tensor = torch.tensor(task_success_list, dtype=torch.bool).to(target_device).unsqueeze(1)
    episode_len_tensor = torch.tensor(episode_len, dtype=torch.int32).to(target_device).unsqueeze(1)
    recovery_triggered_tensor = torch.tensor(
        recovery_triggered_list, dtype=torch.bool, device=target_device
    ).unsqueeze(1)
    recovery_accepted_tensor = torch.tensor(
        recovery_accepted_list, dtype=torch.bool, device=target_device
    ).unsqueeze(1)
    recovery_branch_success_tensor = torch.tensor(
        recovery_branch_success_list, dtype=torch.bool, device=target_device
    ).unsqueeze(1)
    recovery_attempted_branches_tensor = torch.tensor(
        recovery_attempted_branches_list, dtype=torch.int32, device=target_device
    ).unsqueeze(1)
    recovery_successful_branches_tensor = torch.tensor(
        recovery_successful_branches_list, dtype=torch.int32, device=target_device
    ).unsqueeze(1)
    recovery_regret_reduction_tensor = torch.tensor(
        recovery_regret_reduction_list, dtype=torch.float32, device=target_device
    ).unsqueeze(1)
    recovery_extra_steps_tensor = torch.tensor(
        recovery_extra_steps_list, dtype=torch.int32, device=target_device
    ).unsqueeze(1)
    recovery_original_failed_tensor = torch.tensor(
        recovery_original_failed_list, dtype=torch.bool, device=target_device
    ).unsqueeze(1)
    sgca_hard_score_tensor = torch.tensor(
        sgca_hard_score_list, dtype=torch.float32, device=target_device
    ).unsqueeze(1)
    sgca_route_offset_risk_tensor = torch.tensor(
        sgca_route_offset_risk_list, dtype=torch.float32, device=target_device
    ).unsqueeze(1)
    sgca_preference_bonus_tensor = torch.tensor(
        sgca_preference_bonus_list, dtype=torch.float32, device=target_device
    ).unsqueeze(1)
    sgca_counterfactual_delta_tensor = torch.tensor(
        sgca_counterfactual_delta_list, dtype=torch.float32, device=target_device
    ).unsqueeze(1)
    sgca_preference_advantage_tensor = torch.tensor(
        sgca_preference_advantage_list, dtype=torch.float32, device=target_device
    ).unsqueeze(1)
    sgca_original_penalty_tensor = torch.tensor(
        sgca_original_penalty_list, dtype=torch.float32, device=target_device
    ).unsqueeze(1)
    sgca_preference_margin_hit_tensor = torch.tensor(
        sgca_preference_margin_hit_list, dtype=torch.float32, device=target_device
    ).unsqueeze(1)
    sgca_pair_retained_tensor = torch.tensor(
        sgca_pair_retained_list, dtype=torch.float32, device=target_device
    ).unsqueeze(1)
    sgca_suffix_credit_tokens_tensor = torch.tensor(
        sgca_suffix_credit_tokens_list, dtype=torch.float32, device=target_device
    ).unsqueeze(1)
    sgca_suffix_credit_applied_tensor = torch.tensor(
        sgca_suffix_credit_applied_list, dtype=torch.float32, device=target_device
    ).unsqueeze(1)
    state_prediction_steps_tensor = torch.tensor(
        state_prediction_steps_list, dtype=torch.float32, device=target_device
    ).unsqueeze(1)
    state_prediction_valid_tensor = torch.tensor(
        state_prediction_valid_list, dtype=torch.float32, device=target_device
    ).unsqueeze(1)
    state_prediction_comparable_tensor = torch.tensor(
        state_prediction_comparable_list, dtype=torch.float32, device=target_device
    ).unsqueeze(1)
    state_progress_correct_tensor = torch.tensor(
        state_progress_correct_list, dtype=torch.float32, device=target_device
    ).unsqueeze(1)
    state_clause_correct_tensor = torch.tensor(
        state_clause_correct_list, dtype=torch.float32, device=target_device
    ).unsqueeze(1)
    state_route_offset_correct_tensor = torch.tensor(
        state_route_offset_correct_list, dtype=torch.float32, device=target_device
    ).unsqueeze(1)
    state_target_direction_correct_tensor = torch.tensor(
        state_target_direction_correct_list, dtype=torch.float32, device=target_device
    ).unsqueeze(1)
    state_stop_readiness_correct_tensor = torch.tensor(
        state_stop_readiness_correct_list, dtype=torch.float32, device=target_device
    ).unsqueeze(1)
    state_aux_reward_tensor = torch.tensor(
        state_aux_reward_list, dtype=torch.float32, device=target_device
    ).unsqueeze(1)
    free_state_steps_tensor = torch.tensor(
        free_state_steps_list, dtype=torch.float32, device=target_device
    ).unsqueeze(1)
    free_state_valid_tensor = torch.tensor(
        free_state_valid_list, dtype=torch.float32, device=target_device
    ).unsqueeze(1)
    free_state_comparable_tensor = torch.tensor(
        free_state_comparable_list, dtype=torch.float32, device=target_device
    ).unsqueeze(1)
    free_state_clause_correct_tensor = torch.tensor(
        free_state_clause_correct_list, dtype=torch.float32, device=target_device
    ).unsqueeze(1)
    free_state_progress_correct_tensor = torch.tensor(
        free_state_progress_correct_list, dtype=torch.float32, device=target_device
    ).unsqueeze(1)
    free_state_route_offset_correct_tensor = torch.tensor(
        free_state_route_offset_correct_list, dtype=torch.float32, device=target_device
    ).unsqueeze(1)
    free_state_target_direction_correct_tensor = torch.tensor(
        free_state_target_direction_correct_list,
        dtype=torch.float32,
        device=target_device,
    ).unsqueeze(1)
    free_state_stop_readiness_correct_tensor = torch.tensor(
        free_state_stop_readiness_correct_list,
        dtype=torch.float32,
        device=target_device,
    ).unsqueeze(1)
    free_action_steps_tensor = torch.tensor(
        free_action_steps_list, dtype=torch.float32, device=target_device
    ).unsqueeze(1)
    free_action_valid_tensor = torch.tensor(
        free_action_valid_list, dtype=torch.float32, device=target_device
    ).unsqueeze(1)
    free_action_expert_match_tensor = torch.tensor(
        free_action_expert_match_list, dtype=torch.float32, device=target_device
    ).unsqueeze(1)
    state_consistency_wrong_stop_tensor = torch.tensor(
        state_consistency_wrong_stop_list, dtype=torch.float32, device=target_device
    ).unsqueeze(1)
    state_consistency_premature_stop_tensor = torch.tensor(
        state_consistency_premature_stop_list, dtype=torch.float32, device=target_device
    ).unsqueeze(1)
    state_consistency_direction_mismatch_tensor = torch.tensor(
        state_consistency_direction_mismatch_list,
        dtype=torch.float32,
        device=target_device,
    ).unsqueeze(1)
    state_consistency_clause_regression_tensor = torch.tensor(
        state_consistency_clause_regression_list,
        dtype=torch.float32,
        device=target_device,
    ).unsqueeze(1)
    state_consistency_reward_tensor = torch.tensor(
        state_consistency_reward_list, dtype=torch.float32, device=target_device
    ).unsqueeze(1)
    sgca_semantic_stagnation_tensor = torch.tensor(
        sgca_semantic_stagnation_list, dtype=torch.float32, device=target_device
    ).unsqueeze(1)
    sgca_semantic_regression_tensor = torch.tensor(
        sgca_semantic_regression_list, dtype=torch.float32, device=target_device
    ).unsqueeze(1)
    sgca_premature_stop_by_clause_tensor = torch.tensor(
        sgca_premature_stop_by_clause_list, dtype=torch.float32, device=target_device
    ).unsqueeze(1)
    sgca_semantic_hard_score_tensor = torch.tensor(
        sgca_semantic_hard_score_list, dtype=torch.float32, device=target_device
    ).unsqueeze(1)
    sgca_semantic_progress_gain_original_tensor = torch.tensor(
        sgca_semantic_progress_gain_original_list,
        dtype=torch.float32,
        device=target_device,
    ).unsqueeze(1)
    sgca_semantic_progress_gain_recovery_tensor = torch.tensor(
        sgca_semantic_progress_gain_recovery_list,
        dtype=torch.float32,
        device=target_device,
    ).unsqueeze(1)
    sgca_semantic_progress_delta_tensor = torch.tensor(
        sgca_semantic_progress_delta_list,
        dtype=torch.float32,
        device=target_device,
    ).unsqueeze(1)
    label_num_clauses_sum_tensor = torch.tensor(
        label_num_clauses_sum_list, dtype=torch.float32, device=target_device
    ).unsqueeze(1)
    label_num_clauses_count_tensor = torch.tensor(
        label_num_clauses_count_list, dtype=torch.float32, device=target_device
    ).unsqueeze(1)
    stop_yes_label_tensor = torch.tensor(
        stop_yes_label_list, dtype=torch.float32, device=target_device
    ).unsqueeze(1)
    stop_yes_pred_tensor = torch.tensor(
        stop_yes_pred_list, dtype=torch.float32, device=target_device
    ).unsqueeze(1)
    stop_yes_tp_tensor = torch.tensor(
        stop_yes_tp_list, dtype=torch.float32, device=target_device
    ).unsqueeze(1)
    state_action_il_steps_tensor = torch.tensor(
        state_action_il_steps_list, dtype=torch.float32, device=target_device
    ).unsqueeze(1)
    state_action_il_tokens_tensor = torch.tensor(
        state_action_il_tokens_list, dtype=torch.float32, device=target_device
    ).unsqueeze(1)
    state_action_il_active_tensor = torch.tensor(
        state_action_il_active_list, dtype=torch.float32, device=target_device
    ).unsqueeze(1)
    replay_prefix_tokens_tensor = torch.tensor(
        replay_prefix_token_count_list,
        dtype=torch.int32,
        device=target_device,
    ).unsqueeze(1)
    rbs_is_sample_tensor = torch.tensor(
        rbs_is_sample_list, dtype=torch.bool, device=target_device
    ).unsqueeze(1)
    rbs_group_accepted_tensor = torch.tensor(
        rbs_group_accepted_list, dtype=torch.bool, device=target_device
    ).unsqueeze(1)
    sampled_policy_tokens_tensor = torch.tensor(
        sampled_policy_token_count_list,
        dtype=torch.int32,
        device=target_device,
    ).unsqueeze(1)
    policy_loss_tokens_tensor = torch.tensor(
        policy_loss_token_count_list,
        dtype=torch.int32,
        device=target_device,
    ).unsqueeze(1)
    total_sampled_policy_tokens_tensor = torch.tensor(
        total_sampled_policy_token_count_list,
        dtype=torch.int32,
        device=target_device,
    ).unsqueeze(1)
    dynamic_resample_rounds_tensor = torch.tensor(
        dynamic_resample_rounds_list,
        dtype=torch.int32,
        device=target_device,
    ).unsqueeze(1)
    discarded_simulator_actions_tensor = torch.tensor(
        discarded_simulator_actions_list,
        dtype=torch.int32,
        device=target_device,
    ).unsqueeze(1)
    ract_tree_id_tensor = torch.tensor(
        ract_tree_id_list, dtype=torch.int16, device=target_device
    ).unsqueeze(1)
    ract_child_id_tensor = torch.tensor(
        ract_child_id_list, dtype=torch.int16, device=target_device
    ).unsqueeze(1)
    ract_branch_stratum_tensor = torch.tensor(
        ract_branch_stratum_list, dtype=torch.int16, device=target_device
    ).unsqueeze(1)
    ract_branch_target_turn_tensor = torch.tensor(
        ract_branch_target_turn_list, dtype=torch.int16, device=target_device
    ).unsqueeze(1)
    ract_branch_propensity_tensor = torch.tensor(
        ract_branch_propensity_list, dtype=torch.float32, device=target_device
    ).unsqueeze(1)
    ract_branch_reached_tensor = torch.tensor(
        ract_branch_reached_list, dtype=torch.bool, device=target_device
    ).unsqueeze(1)
    ract_valid_tensor = torch.tensor(
        ract_valid_list, dtype=torch.bool, device=target_device
    ).unsqueeze(1)
    ract_last_decode_seed_tensor = torch.tensor(
        ract_decode_seed_list, dtype=torch.int64, device=target_device
    ).unsqueeze(1)
    ract_decoded_tokens_tensor = torch.tensor(
        ract_decoded_tokens_list, dtype=torch.int32, device=target_device
    ).unsqueeze(1)
    ract_context_tokens_tensor = torch.tensor(
        ract_context_tokens_list, dtype=torch.int64, device=target_device
    ).unsqueeze(1)
    ract_simulator_actions_tensor = torch.tensor(
        ract_simulator_actions_list, dtype=torch.int32, device=target_device
    ).unsqueeze(1)
    ract_decode_seconds_tensor = torch.tensor(
        ract_decode_seconds_list, dtype=torch.float32, device=target_device
    ).unsqueeze(1)
    ract_env_seconds_tensor = torch.tensor(
        ract_env_seconds_list, dtype=torch.float32, device=target_device
    ).unsqueeze(1)
    peak_memory = 0
    if torch.cuda.is_available() and target_device.type == "cuda":
        peak_memory = int(torch.cuda.max_memory_allocated(target_device))
    ract_peak_memory_bytes_tensor = torch.full(
        (len(running_states), 1),
        peak_memory,
        dtype=torch.int64,
        device=target_device,
    )

    state_action_il_loss_mask_list = [
        mask[: max_total_length] for mask in state_action_il_loss_mask_list
    ]
    state_action_il_loss_mask_tensor = pad_2d_list_to_length(
        state_action_il_loss_mask_list,
        0,
        max_total_length,
    ).to(target_device)
    pac_anchor_candidate_mask_tensor = pad_2d_list_to_length(
        [mask[:max_total_length] for mask in pac_anchor_candidate_mask_list],
        0,
        max_total_length,
    ).to(target_device)[:, -config.response_length:]
    if torch.any(
        pac_anchor_candidate_mask_tensor.to(torch.bool)
        & replay_prefix_mask_tensor[:, -config.response_length:].to(torch.bool)
    ):
        raise RuntimeError("PAC candidate tokens overlap replay prefix")
    
    non_tensors_dict = {}
    if processor is not None:
        non_tensors_dict["multi_modal_inputs"] = mm_input_list
    non_tensors_dict["info"] = info_list
    extra_metric_tensors = {}
    for label in progress_labels:
        extra_metric_tensors[f"label_dist_progress_{label}"] = torch.tensor(
            label_progress_counts[label],
            dtype=torch.float32,
            device=target_device,
        ).unsqueeze(1)
    for label in route_labels:
        extra_metric_tensors[f"label_dist_route_offset_{label}"] = torch.tensor(
            label_route_counts[label],
            dtype=torch.float32,
            device=target_device,
        ).unsqueeze(1)
        extra_metric_tensors[f"free_state_route_offset_label_{label}"] = torch.tensor(
            route_label_counts[label],
            dtype=torch.float32,
            device=target_device,
        ).unsqueeze(1)
        extra_metric_tensors[f"free_state_route_offset_correct_{label}"] = torch.tensor(
            route_correct_counts[label],
            dtype=torch.float32,
            device=target_device,
        ).unsqueeze(1)
    for label in target_labels:
        extra_metric_tensors[f"label_dist_target_direction_{label}"] = torch.tensor(
            label_target_counts[label],
            dtype=torch.float32,
            device=target_device,
        ).unsqueeze(1)
        extra_metric_tensors[f"free_state_target_direction_label_{label}"] = torch.tensor(
            target_label_counts[label],
            dtype=torch.float32,
            device=target_device,
        ).unsqueeze(1)
        extra_metric_tensors[f"free_state_target_direction_pred_{label}"] = torch.tensor(
            target_pred_counts[label],
            dtype=torch.float32,
            device=target_device,
        ).unsqueeze(1)
        extra_metric_tensors[f"free_state_target_direction_tp_{label}"] = torch.tensor(
            target_tp_counts[label],
            dtype=torch.float32,
            device=target_device,
        ).unsqueeze(1)
    for label in stop_labels:
        extra_metric_tensors[f"label_dist_stop_{label}"] = torch.tensor(
            label_stop_counts[label],
            dtype=torch.float32,
            device=target_device,
        ).unsqueeze(1)
    
    sapo_tensors = {}
    if sapo_enabled:
        sapo_tensors = pack_turns(sapo_records, int(config.agent.max_turn_budget) + 1,
                                  target_device, info_list, prompts.meta_info.get('global_step', -1), sapo_cfg.r_max)
    return DataProto.from_dict(
        tensors={
            # These two keys intentionally override the rollout wrapper's
            # original episode-start prompt.  They are identical in ordinary
            # and same-group retries, but are essential when a buffered RBS
            # state is installed into a different retry slot: policy log-probs
            # must be conditioned on the candidate's own instruction prompt.
            "prompts": state_tensor[:, : int(config.prompt_length)],
            "input_ids": state_tensor,
            **sapo_tensors,
            "response": state_tensor[:, -config.response_length: ],
            "action_mask": action_mask_tensor,
            "replay_prefix_mask": replay_prefix_mask_tensor,
            "attention_mask": attn_mask_tensor,
            "position_ids": position_ids_tensor,
            "env_reward": reward_tensor[:, -config.response_length: ],
            "tool_cnt": tool_call_tensor,
            "task_success": task_success_tensor,
            "episode_len": episode_len_tensor,
            "recovery_triggered": recovery_triggered_tensor,
            "recovery_accepted": recovery_accepted_tensor,
            "recovery_branch_success": recovery_branch_success_tensor,
            "recovery_attempted_branches": recovery_attempted_branches_tensor,
            "recovery_successful_branches": recovery_successful_branches_tensor,
            "recovery_regret_reduction_m": recovery_regret_reduction_tensor,
            "recovery_extra_simulator_steps": recovery_extra_steps_tensor,
            "recovery_original_failed": recovery_original_failed_tensor,
            "sgca_hard_score": sgca_hard_score_tensor,
            "sgca_route_offset_risk": sgca_route_offset_risk_tensor,
            "sgca_preference_bonus": sgca_preference_bonus_tensor,
            "sgca_counterfactual_delta": sgca_counterfactual_delta_tensor,
            "sgca_preference_advantage": sgca_preference_advantage_tensor,
            "sgca_original_penalty": sgca_original_penalty_tensor,
            "sgca_preference_margin_hit": sgca_preference_margin_hit_tensor,
            "sgca_pair_retained": sgca_pair_retained_tensor,
            "sgca_suffix_credit_tokens": sgca_suffix_credit_tokens_tensor,
            "sgca_suffix_credit_applied": sgca_suffix_credit_applied_tensor,
            "state_prediction_steps": state_prediction_steps_tensor,
            "state_prediction_valid": state_prediction_valid_tensor,
            "state_prediction_comparable": state_prediction_comparable_tensor,
            "state_progress_correct": state_progress_correct_tensor,
            "state_clause_correct": state_clause_correct_tensor,
            "state_route_offset_correct": state_route_offset_correct_tensor,
            "state_target_direction_correct": state_target_direction_correct_tensor,
            "state_stop_readiness_correct": state_stop_readiness_correct_tensor,
            "state_aux_reward": state_aux_reward_tensor,
            "free_state_steps": free_state_steps_tensor,
            "free_state_valid": free_state_valid_tensor,
            "free_state_comparable": free_state_comparable_tensor,
            "free_state_clause_correct": free_state_clause_correct_tensor,
            "free_state_progress_correct": free_state_progress_correct_tensor,
            "free_state_route_offset_correct": free_state_route_offset_correct_tensor,
            "free_state_target_direction_correct": free_state_target_direction_correct_tensor,
            "free_state_stop_readiness_correct": free_state_stop_readiness_correct_tensor,
            "free_action_steps": free_action_steps_tensor,
            "free_action_valid": free_action_valid_tensor,
            "free_action_expert_match": free_action_expert_match_tensor,
            "state_consistency_wrong_stop_by_stop_readiness": state_consistency_wrong_stop_tensor,
            "state_consistency_premature_stop_by_clause": state_consistency_premature_stop_tensor,
            "state_consistency_target_direction_action_mismatch": state_consistency_direction_mismatch_tensor,
            "state_consistency_clause_regression": state_consistency_clause_regression_tensor,
            "state_consistency_reward": state_consistency_reward_tensor,
            "sgca_semantic_stagnation": sgca_semantic_stagnation_tensor,
            "sgca_semantic_regression": sgca_semantic_regression_tensor,
            "sgca_premature_stop_by_clause": sgca_premature_stop_by_clause_tensor,
            "sgca_semantic_hard_score": sgca_semantic_hard_score_tensor,
            "sgca_semantic_progress_gain_original": sgca_semantic_progress_gain_original_tensor,
            "sgca_semantic_progress_gain_recovery": sgca_semantic_progress_gain_recovery_tensor,
            "sgca_semantic_progress_delta": sgca_semantic_progress_delta_tensor,
            "label_dist_num_clauses_sum": label_num_clauses_sum_tensor,
            "label_dist_num_clauses_count": label_num_clauses_count_tensor,
            "free_state_stop_yes_label": stop_yes_label_tensor,
            "free_state_stop_yes_pred": stop_yes_pred_tensor,
            "free_state_stop_yes_tp": stop_yes_tp_tensor,
            "state_action_il_loss_mask": state_action_il_loss_mask_tensor,
            "state_action_il_steps": state_action_il_steps_tensor,
            "state_action_il_tokens": state_action_il_tokens_tensor,
            "state_action_il_active": state_action_il_active_tensor,
            "pac_anchor_candidate_mask": pac_anchor_candidate_mask_tensor,
            "replay_prefix_tokens": replay_prefix_tokens_tensor,
            "rbs_is_sample": rbs_is_sample_tensor,
            "rbs_group_accepted": rbs_group_accepted_tensor,
            "sampled_policy_tokens": sampled_policy_tokens_tensor,
            "policy_loss_tokens": policy_loss_tokens_tensor,
            "total_sampled_policy_tokens": total_sampled_policy_tokens_tensor,
            "dynamic_resample_rounds": dynamic_resample_rounds_tensor,
            "discarded_simulator_actions": discarded_simulator_actions_tensor,
            "ract_prefix_mask": ract_prefix_mask_tensor,
            "ract_cf_mask": ract_cf_mask_tensor,
            "ract_tree_id": ract_tree_id_tensor,
            "ract_child_id": ract_child_id_tensor,
            "ract_branch_stratum": ract_branch_stratum_tensor,
            "ract_branch_target_turn": ract_branch_target_turn_tensor,
            "ract_branch_propensity": ract_branch_propensity_tensor,
            "ract_branch_reached": ract_branch_reached_tensor,
            "ract_valid": ract_valid_tensor,
            "ract_last_decode_seed": ract_last_decode_seed_tensor,
            "ract_decoded_tokens": ract_decoded_tokens_tensor,
            "ract_context_tokens": ract_context_tokens_tensor,
            "ract_simulator_actions": ract_simulator_actions_tensor,
            "ract_decode_seconds": ract_decode_seconds_tensor,
            "ract_env_seconds": ract_env_seconds_tensor,
            "ract_peak_memory_bytes": ract_peak_memory_bytes_tensor,
            **extra_metric_tensors,
        },
        # non_tensors={"multi_modal_inputs": mm_input_list} if processor is not None else None
        non_tensors=non_tensors_dict
    )


class ParallelVlnceEnv:
    """
    The interface is designed to be the similar to : https://github.com/openai/gym
    """
    def __init__(self, cfg, tokenizer, processor, **kwargs):
        self.config = cfg
        self.tokenizer = tokenizer
        self.processor = processor
        
        self.env_client = BatchEnvClient(base_url=cfg.base_url ,timeout=cfg.timeout)

        self.index_2_env_id = {} # map index to a unique env id (not env config id)
        self.env_id_2_config = {} # map env id to its env config

    def step(self, active_indices, actions):
        """
        Input:
        - actions: vllm.RequestOutput

        Output:
        - observations: List[Dict], content like {"prompt_token_ids": ..., "multi_modal_data": ...}, 
                multi_modal_data only appears when there are images/videos in obs
        - rewards: List[ float ].
                each time after an action being executed, procedure rewards can be assigned to 
                the last valid token of model outputs. This might be useful for ..., 
                e.g., invalid action, code execution error, format error,
                or video game envs where immediate feedback is available.
        - dones: List[ Boolean ]
        - infos: Dict, for debugging only
        """
        assert len(active_indices) == len(actions), f"{len(active_indices)=}, {len(actions)=}"
        obs_list = [{}] * len(actions)
        reward_list = [0.0] * len(actions) 
        done_list = [False] * len(actions) 
        info_list = [{}] * len(actions)
        
        valid_indices = []
        real_indices = []
        valid_actions = []
        
        # 1. filtering valid actions
        for i, (idx, act) in enumerate(zip(active_indices, actions)):

            if len(act.outputs[0].token_ids) == 0:
                assert False

            real_indices.append(i)
            valid_indices.append(idx)
            
            act_text = act.outputs[0].text
            if act_text.endswith("<|im_end|>"):
                valid_actions.append(act_text[:-len("<|im_end|>")])
            else:
                valid_actions.append(act_text)
                print(f"[WARN] expect {act_text=} ends with <|im_end|>")

        ids2actions = {}

        env_id_2_real_index = {}
        for i, idx, action in zip(real_indices, valid_indices, valid_actions):
            env_id = self.index_2_env_id[idx]
            ids2actions[env_id] = action
            env_id_2_real_index[env_id] = i
        
        step_results = self.env_client.step_batch(ids2actions)

        env_id_2_index = {v: k for k, v in self.index_2_env_id.items()}
        for env_id, rst in step_results.items():
            idx = env_id_2_index[env_id]
            real_idx = env_id_2_real_index[env_id]
            obs, reward, done, info = rst
            if done:
                print(info)
            multi_modal_data = {
                "image": [img for img in obs["multi_modal_data"]['<image>']]
            }
            messages = [
                {"role": "user", "content": obs['obs_str']}
            ]
            prompt_str = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
            prompt_str = _strip_system_block(prompt_str)
            prompt_str_vllm, obs_token_ids_model, mm_inputs = _preprocess_multi_modal_inputs(prompt_str, self.processor, multi_modal_data=multi_modal_data, max_pixels=self.config.max_pixels, min_pixels=self.config.min_pixels)
            obs_token_ids_vllm = self.tokenizer.encode(prompt_str_vllm, add_special_tokens=False, return_tensors='pt')[0]
            tool_result_info = {
                "prompt_token_ids_vllm": obs_token_ids_vllm,
                "prompt_token_ids_model": obs_token_ids_model,
                "multi_modal_inputs": mm_inputs,
                "multi_modal_data": multi_modal_data
            }       
            
            reward_list[real_idx] = reward
            obs_list[real_idx] = tool_result_info
            done_list[real_idx] = done 
            info_list[real_idx] = info
            
        return obs_list, reward_list, done_list, info_list

    def restore(self, indices, state_ids):
        assert len(indices) == len(state_ids)
        ids2state_ids = {
            self.index_2_env_id[idx]: state_id
            for idx, state_id in zip(indices, state_ids)
        }
        restored = self.env_client.restore_batch(ids2state_ids)
        return [restored[self.index_2_env_id[idx]] for idx in indices]

    def finalize(self, indices):
        ids2actions = {
            self.index_2_env_id[idx]: "stop"
            for idx in indices
        }
        results = self.env_client.step_batch(ids2actions)
        rewards = []
        dones = []
        infos = []
        for idx in indices:
            _, reward, done, info = results[self.index_2_env_id[idx]]
            rewards.append(reward)
            dones.append(done)
            infos.append(info)
        return rewards, dones, infos

    def reset(self, prompts, vllm_inputs, n=1, **kwargs):
        assert len(prompts) == len(vllm_inputs), f"{len(prompts)=}, {len(vllm_inputs)=}"

        
        self.index_2_env_id = {}
        env_buckets = defaultdict(set) # maps env_config_id to env_id
        env_ids_reset = []
        env_ids_create = []
        idx = 0
                    
        for env_id, cfg in self.env_id_2_config.items():
            bucket_key = cfg.config_id()
            env_buckets[bucket_key].add(env_id)
            
        
        for i in range(len(prompts)):
            data_item = prompts[i]  # DataProtoItem
            tool_name = data_item.non_tensor_batch.pop(self.config.tool_name_key, '')
            raw_prompt = data_item.non_tensor_batch.pop('raw_prompt', None)
            
            assert tool_name == 'vlnce'
            vllm_input_item = vllm_inputs[i]   # {"prompt_token_ids": ..., "multi_modal_data": ...}
            multi_modal_data = vllm_input_item.get("multi_modal_data", None)
            
            episode_id = data_item.non_tensor_batch.pop('episode_id', None)
            history_actions = data_item.non_tensor_batch.pop('history_actions', None)
            history_action_groups = data_item.non_tensor_batch.pop(
                'history_action_groups', []
            )
            history_responses = data_item.non_tensor_batch.pop(
                'history_responses', []
            )
            expected_replay_trace = data_item.non_tensor_batch.pop(
                'expected_replay_trace', []
            )
            rbs_state_type = str(
                data_item.non_tensor_batch.pop('rbs_state_type', 'normal')
            ).lower()
            data_source = data_item.non_tensor_batch.pop('data_source', None)
            split = data_item.non_tensor_batch.pop('split', None)
            step_budget = data_item.non_tensor_batch.pop('step_budget', None)
            turn_budget = data_item.non_tensor_batch.pop('turn_budget', None) 
            assert episode_id is not None and history_actions is not None and data_source is not None
            assert step_budget is not None
            if split is None or not str(split).strip():
                raise ValueError(
                    "VLNCE rollout is missing split; episode IDs are not "
                    "unique across dataset splits"
                )
            
            history_actions = history_actions.tolist() if isinstance(history_actions, (np.ndarray)) else history_actions
            history_action_groups = (
                history_action_groups.tolist()
                if isinstance(history_action_groups, np.ndarray)
                else history_action_groups
            )
            history_responses = (
                history_responses.tolist()
                if isinstance(history_responses, np.ndarray)
                else history_responses
            )
            expected_replay_trace = (
                expected_replay_trace.tolist()
                if isinstance(expected_replay_trace, np.ndarray)
                else expected_replay_trace
            )
            assert isinstance(history_actions, (list, tuple))
            assert isinstance(history_action_groups, (list, tuple))
            assert isinstance(history_responses, (list, tuple))
            assert isinstance(expected_replay_trace, (list, tuple))

            episode_id = int(episode_id)
            data_source = str(data_source)
            split = str(split).strip()
            step_budget = int(step_budget)
            turn_budget = int(turn_budget)
            recovery_cfg = self.config.get("recovery_sampling", {})
            rbs_cfg = self.config.get("rbs", {})
            structural_cfg = self.config.get("structural_milestone", {})
            recovery_strategy = str(recovery_cfg.get("strategy", "legacy")).lower()
            sgca_cfg = self.config.get("sgca", {})
            sgca_state_prompt_cfg = sgca_cfg.get("state_prompt", {})
            sgca_state_aux_cfg = sgca_cfg.get("state_auxiliary", {})
            use_clause_state = bool(sgca_cfg.get("use_clause_state", False))
            subgoal_prompt_cfg = sgca_cfg.get("subgoal_prompt", {})
            enable_subgoal_prompt = bool(
                subgoal_prompt_cfg.get("enable", use_clause_state)
            )
            max_subgoals = int(subgoal_prompt_cfg.get("max_subgoals", 8))
            state_action_il_cfg = self.config.get("state_action_imitation", {})
            state_action_il_enabled = bool(state_action_il_cfg.get("enable", False))
            is_sgca_strategy = recovery_strategy in {"sgca", "sgca_grpo", "state_guided"}
            sgca_state_source = str(
                sgca_cfg.get("state_source", "oracle_label")
            ).lower()
            sgca_prompt_source = str(
                sgca_state_prompt_cfg.get("source", "none")
            ).lower()
            valid_state_sources = {"oracle_label", "none"}
            valid_prompt_sources = {"none", "oracle_label", "predicted"}
            if sgca_state_source not in valid_state_sources:
                raise ValueError(
                    f"Unknown SGCA state_source={sgca_state_source!r}; "
                    f"expected one of {sorted(valid_state_sources)}"
                )
            if sgca_prompt_source not in valid_prompt_sources:
                raise ValueError(
                    f"Unknown SGCA state_prompt.source={sgca_prompt_source!r}; "
                    f"expected one of {sorted(valid_prompt_sources)}"
                )
            if (
                recovery_cfg.get("enable", False)
                and is_sgca_strategy
                and sgca_state_source != "oracle_label"
            ):
                raise ValueError(
                    "SGCA recovery scoring requires state_source=oracle_label. "
                    "This label is used for training-time hard-state scoring, "
                    "not injected into the policy prompt unless state_prompt.source=oracle_label."
                )
            enable_predicted_state_action_prompt = bool(
                sgca_state_prompt_cfg.get("enable", False)
                and sgca_prompt_source == "predicted"
            )
            enable_navigation_state = bool(
                (
                    recovery_cfg.get("enable", False)
                    and is_sgca_strategy
                    and sgca_state_source == "oracle_label"
                )
                or (
                    sgca_state_prompt_cfg.get("enable", False)
                    and sgca_prompt_source == "oracle_label"
                )
                or enable_predicted_state_action_prompt
                or bool(sgca_state_aux_cfg.get("enable", False))
                or state_action_il_enabled
            )
            enable_navigation_state_prompt = bool(
                sgca_state_prompt_cfg.get("enable", False)
                and is_sgca_strategy
                and sgca_prompt_source == "oracle_label"
            )
            
            for _ in range(n):
                env_config = VLNCEEnvConfig(
                    episode_id=episode_id, 
                    history_actions=history_actions, 
                    history_action_groups=history_action_groups,
                    history_responses=history_responses,
                    expected_replay_trace=expected_replay_trace,
                    strict_replay_validation=bool(
                        rbs_cfg.get("strict_replay_validation", True)
                        and rbs_state_type == "recoverable_best"
                    ),
                    sample_state_type=rbs_state_type,
                    data_source=data_source,
                    split=split,
                    action_space="r2r",

                    step_budget=step_budget,
                    turn_budget=turn_budget,

                    format_reward=0, # no format reward
                    success_reward_base=self.config.reward.success_reward_base,
                    ndtw_reward_base=self.config.reward.ndtw_reward_base,
                    reward_type=self.config.reward.reward_type,

                    max_actions_per_step=self.config.max_actions_per_step,
                    action_sep=self.config.action_sep,
                    prompt_format=self.config.prompt_format,

                    save_as_video=self.config.save_as_video,
                    experiment_name=self.config.experiment_name,
                    enable_state_checkpointing=bool(
                        recovery_cfg.get("enable", False)
                    ),
                    enable_navigation_state=enable_navigation_state,
                    enable_navigation_state_prompt=enable_navigation_state_prompt,
                    enable_predicted_state_action_prompt=enable_predicted_state_action_prompt,
                    enable_clause_state=use_clause_state,
                    enable_subgoal_prompt=enable_subgoal_prompt,
                    enable_rbs_trace=bool(
                        rbs_cfg.get("collect_trace", False)
                        or rbs_cfg.get("mining", {}).get("enable", False)
                        or rbs_cfg.get("online", {}).get("enable", False)
                        or self.config.get("causal_ract", {}).get(
                            "enable", False
                        )
                    ),
                    enable_structural_milestones=bool(
                        structural_cfg.get("enable", False)
                    ),
                    structural_independent_terminal_edges=bool(
                        structural_cfg.get(
                            "independent_terminal_edges", False
                        )
                    ),
                    structural_resample_spacing_m=float(
                        structural_cfg.get("resample_spacing_m", 0.25)
                    ),
                    structural_turn_lookaround_m=float(
                        structural_cfg.get("turn_lookaround_m", 0.75)
                    ),
                    structural_turn_threshold_deg=float(
                        structural_cfg.get("turn_threshold_deg", 35.0)
                    ),
                    structural_post_turn_offset_m=float(
                        structural_cfg.get("post_turn_offset_m", 0.625)
                    ),
                    structural_min_spacing_m=float(
                        structural_cfg.get("min_spacing_m", 1.5)
                    ),
                    structural_max_spacing_m=float(
                        structural_cfg.get("max_spacing_m", 4.0)
                    ),
                    structural_reach_radius_m=float(
                        structural_cfg.get("reach_radius_m", 1.0)
                    ),
                    structural_goal_radius_m=float(
                        structural_cfg.get("goal_radius_m", 3.0)
                    ),
                    strict_budget_enforcement=bool(
                        rbs_cfg.get("enable", False)
                        and not (
                            rbs_cfg.get("online", {}).get("enable", False)
                            and rbs_cfg.get("online", {})
                            .get("counterfactual", {})
                            .get("enable", False)
                        )
                    ),
                    max_subgoals=max_subgoals,
                    navigation_state_prompt_source=sgca_prompt_source,
                    navigation_state_target_lookahead_m=float(
                        sgca_cfg.get("target_lookahead_m", 1.5)
                    ),
                    navigation_state_on_route_threshold_m=float(
                        sgca_cfg.get("on_route_threshold_m", 0.5)
                    ),
                    navigation_state_off_route_threshold_m=float(
                        sgca_cfg.get("off_route_threshold_m", 1.5)
                    ),
                )
                env_config_id = env_config.config_id()

                # Check if we can reuse the environment that have the same config
                if env_config_id in env_buckets and env_buckets[env_config_id]:
                    
                    old_env_id = env_buckets[env_config_id].pop()
                    env_ids_reset.append(old_env_id)
                    self.index_2_env_id[idx] = old_env_id
                else:
                    
                    env_id = str(uuid.uuid4())
                    env_ids_create.append(env_id)
                    self.env_id_2_config[env_id] = env_config
                    self.index_2_env_id[idx] = env_id

                idx += 1
        
        # Step 2: Collect ids which need to be closed 
        env_ids_to_close=[]
        # Close unused environments
        for bucket_key, env_ids in env_buckets.items():
            for env_id in env_ids:
                env_ids_to_close.append(env_id)
                self.env_id_2_config.pop(env_id)

        # Step 3: Close unused environments
        self.env_client.close_batch(env_ids_to_close)

        # Step 4: Create new environments
        ids2configs_create = {env_id: {
            'env_name': 'vlnce',
            'env_config': asdict(self.env_id_2_config[env_id]),
        } for env_id in env_ids_create}
        env_ids_reset.extend(env_ids_create)
        self.env_client.create_environments_batch(ids2configs_create)


        # Step 5: Reset environments
        assert len(env_ids_reset) == len(prompts) * n 
        # {env_id: seed} Currently seed is not used.
        reset_results=self.env_client.reset_batch({env_id: 42 for env_id in env_ids_reset})            
            
        n_total = n * len(prompts)
        obs_list = []
        info_list = []
        for idx in range(n_total):
            env_id = self.index_2_env_id[idx]
            reset_res = reset_results[env_id]
            observations, reset_info = reset_res
            validate_replay_model_context(
                observations=observations,
                history_actions=self.env_id_2_config[env_id].history_actions,
                history_action_groups=self.env_id_2_config[
                    env_id
                ].history_action_groups,
                history_responses=self.env_id_2_config[env_id].history_responses,
                replay_trace=reset_info["replay_trace"],
                max_actions_per_step=self.config.max_actions_per_step,
                action_sep=self.config.action_sep,
            )
            multi_modal_data = {
                "image": [img for obs in observations for img in obs["multi_modal_data"]['<image>']]
            }
            messages = [
                {"role": "user", "content": observations[0]['obs_str']}
            ]
            for j, obs in enumerate(observations[1:]):
                messages.append({
                    "role": "assistant", "content": obs['response']
                })
                messages.append({
                    "role": "user", "content": obs['obs_str']
                })
            assert len(multi_modal_data['image'])*2-1 == len(messages)
            prompt_str = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
            prompt_str = _strip_system_block(prompt_str)
            prompt_str_vllm, obs_token_ids_model, mm_inputs = _preprocess_multi_modal_inputs(prompt_str, self.processor, multi_modal_data=multi_modal_data, max_pixels=self.config.max_pixels, min_pixels=self.config.min_pixels)
            obs_token_ids_vllm = self.tokenizer.encode(prompt_str_vllm, add_special_tokens=False, return_tensors='pt')[0]
                
            start_tokens = torch.tensor([151644, 77091, 198]) # <|im_start|>assistant\n
            end_tokens = torch.tensor([151645]) # <|im_end|>
            im_start_locs = torch.sort(torch.where(obs_token_ids_model == 151644)[0]).values[:-1] # exclude the last <|im_start|> token ( generation prompt )
            im_end_locs = torch.sort(torch.where(obs_token_ids_model == 151645)[0]).values
            
            response_mask = torch.zeros_like(obs_token_ids_model, dtype=torch.int64)
            
            n_response_blocks = 0
            for start_loc in im_start_locs:
                if torch.equal(obs_token_ids_model[start_loc: start_loc + len(start_tokens)], start_tokens):
                    end_candidates = torch.where(im_end_locs >= start_loc + len(start_tokens))[0]
                    assert len(end_candidates) > 0, f"no end token found after start token at {start_loc}"
                    end_loc = im_end_locs[torch.min(end_candidates)]
                    
                    response_mask[start_loc + len(start_tokens): end_loc + 1] = 1 # include <|im_end|> 
                    n_response_blocks += 1
            
            assert n_response_blocks == len(multi_modal_data['image']) - 1
            
            tool_result_info = {
                "prompt_token_ids_vllm": obs_token_ids_vllm,
                "prompt_token_ids_model": obs_token_ids_model,
                "multi_modal_inputs": mm_inputs,
                "multi_modal_data": multi_modal_data,
                "response_mask": response_mask,
            }
            obs_list.append(tool_result_info)
            info_list.append(reset_info)

        for prompt_index in range(len(prompts)):
            start = prompt_index * n
            end = start + n
            replay_keys = {
                str(info_list[index]["replay_state_key"])
                for index in range(start, end)
            }
            replay_trace_keys = {
                tuple(
                    state["state_key"]
                    for state in info_list[index]["replay_trace"]
                )
                for index in range(start, end)
            }
            if len(replay_keys) != 1 or len(replay_trace_keys) != 1:
                raise RuntimeError(
                    "Repeated GRPO environments did not replay to identical "
                    f"physical states for prompt index {prompt_index}"
                )
       
        
        return obs_list, [0.0] * n_total, [False] * n_total, info_list

    def close(self):
        ids_to_close = list(self.index_2_env_id.values())
        self.env_client.close_batch(ids_to_close)
