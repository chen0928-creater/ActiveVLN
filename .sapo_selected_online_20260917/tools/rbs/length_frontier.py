from __future__ import annotations

import hashlib
import itertools
import json
import math
import random
from collections import Counter, deque
from pathlib import Path
from typing import Any, Mapping, Sequence


LENGTH_BIN_NAMES = ("B0", "B1", "B2", "B3", "B4")
EXPECTED_R2R_4000_BIN_COUNTS = (813, 822, 799, 809, 757)
PROGRESSIVE_GROUP_WEIGHTS = (0.0, 1.0, 1.0, 0.5, 0.0)


def raw_length_bin(raw_length: int) -> int:
    raw_length = int(raw_length)
    if raw_length <= 42:
        return 0
    if raw_length <= 51:
        return 1
    if raw_length <= 60:
        return 2
    if raw_length <= 73:
        return 3
    return 4


def outcome_metrics(counts: Sequence[float]) -> dict[str, float]:
    if len(counts) != 5:
        raise ValueError("K-count vector must have five entries")
    total = float(sum(float(value) for value in counts))
    if total <= 0:
        q = [0.2] * 5
    else:
        q = [float(value) / total for value in counts]
    return {
        **{f"q{k}": q[k] for k in range(5)},
        "B": 0.75 * (q[1] + q[3]) + q[2],
        "R": 0.25 * q[1] + 0.5 * q[2] + 0.75 * q[3] + q[4],
        "D": q[4] - q[0],
        "A": q[1] - q[3],
    }


def progressive_group_score(success_count: int) -> float:
    """Direction-aware acquisition score for one four-branch initial group.

    ``B + 0.25 A`` gives weights ``0, 1, 1, 0.5, 0`` for K=0..4.  This keeps
    1/4 and 2/4 as the strongest capability-acquisition evidence while
    retaining half credit for a useful but already easier 3/4 group.
    """

    success_count = int(success_count)
    if not 0 <= success_count <= 4:
        raise ValueError(f"success_count must be in [0, 4], got {success_count}")
    return float(PROGRESSIVE_GROUP_WEIGHTS[success_count])


def _quantile(values: Sequence[float], probability: float) -> float:
    if not values:
        return 0.0
    probability = float(probability)
    if not 0.0 <= probability <= 1.0:
        raise ValueError("quantile probability must be in [0, 1]")
    ordered = sorted(float(value) for value in values)
    position = probability * (len(ordered) - 1)
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _read_json(path: str | Path) -> Any:
    import gzip

    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as handle:
        return json.load(handle)


def _integer_compositions(total: int, parts: int):
    if parts == 1:
        yield (int(total),)
        return
    for value in range(int(total) + 1):
        for suffix in _integer_compositions(int(total) - value, parts - 1):
            yield (value,) + suffix


class LengthFrontierController:
    """Direction-aware, raw-GT-length sampler for eight initial GRPO groups.

    The controller deliberately owns episode selection in the trainer driver,
    rather than inside rollout workers. This gives checkpoint-resumable queues
    and one group-level posterior update per initial episode.
    """

    schema_version = "activevln.length_frontier.v3"
    progressive31_schema_version = "activevln.length_frontier.v3.1"
    pac_schema_version = "activevln.length_frontier.pac_v1"
    constrained_schema_version = "activevln.length_frontier.constrained_v4"
    uplift_schema_version = "activevln.length_frontier.uplift_anchor_v5"
    moving_anchor_schema_version = "activevln.length_frontier.moving_anchor_v6_1"
    marginal_moving_schema_version = "activevln.length_frontier.completion_aligned_v15"
    residual_flow_schema_version = "activevln.length_frontier.residual_flow_v16"
    fast_residual_flow_schema_version = (
        "activevln.length_frontier.residual_flow_v16_fast_acquisition"
    )
    local_schema_version = "activevln.length_frontier.v2"
    legacy_schema_version = "activevln.length_frontier.v1"

    def __init__(
        self,
        *,
        dataset,
        raw_gt_path: str,
        train_episodes_path: str,
        seed: int,
        batch_size: int = 8,
        warmup_steps: int = 20,
        controller_period: int = 20,
        posterior_decay: float = 0.85,
        min_frontier_slots: int = 2,
        max_frontier_slots: int = 5,
        exploration_slots: int = 1,
        max_per_length_bin: int = 3,
        max_per_scene: int = 2,
        health_r_low: float = 0.47,
        health_r_high: float = 0.53,
        health_d_max: float = 0.10,
        b_tie_tolerance: float = 0.01,
        kl_tie_tolerance: float = 1.0e-8,
        a_drop_trigger: float = 0.08,
        posterior_direction_trigger: float = 0.80,
        direction_mc_samples: int = 512,
        sampling_mode: str = "global_v1",
        progressive_history_steps: int = 50,
        progressive_min_groups: int = 20,
        progressive_min_mixed_groups: int = 5,
        progressive_bootstrap_samples: int = 1000,
        progressive_ci_lower: float = 0.10,
        progressive_ci_upper: float = 0.90,
        progressive_promotion_windows: int = 2,
        progressive_rollback_windows: int = 3,
        progressive_cooldown_steps: int = 20,
        progressive_hard_slot_r_high: float = 0.50,
        progressive_hard_slot_r_low: float = 0.45,
        progressive_hard_slot_tail_margin: float = 0.03,
        progressive_hard_slot_windows: int = 2,
        progressive_probe_ratio: float = 0.80,
        progressive_probe_probability: float = 0.80,
        progressive_probe_score_threshold: float = 0.75,
        progressive_transition_lcb_ratio: float = 0.70,
        progressive_rollback_ratio: float = 0.70,
        progressive_rollback_probability: float = 0.20,
        constrained_min_groups: int = 8,
        constrained_min_mixed_groups: int = 2,
        constrained_max_sim_cost_ratio: float = 1.50,
        constrained_max_token_cost_ratio: float = 1.50,
        constrained_min_sim_lcb: float = 0.0,
        constrained_min_token_lcb: float = 0.0,
        constrained_reserved_amr_slots: int = 1,
        uplift_min_relative_gain: float = 0.05,
        uplift_deploy_probability: float = 0.80,
        moving_structural_signal: bool = False,
        moving_challenger_gate: bool = False,
        moving_task_primary_signal: bool = False,
        moving_marginal_gate: bool = False,
        moving_residual_flow_gate: bool = False,
        moving_optimistic_lease: bool = False,
        expected_bin_counts: Sequence[int] | None = EXPECTED_R2R_4000_BIN_COUNTS,
    ) -> None:
        if int(batch_size) != 8:
            raise ValueError("first-version length frontier requires train_batch_size=8")
        if not 0.0 < float(posterior_decay) <= 1.0:
            raise ValueError("posterior_decay must be in (0, 1]")
        if not (
            0
            <= int(min_frontier_slots)
            <= int(max_frontier_slots)
            <= int(batch_size) - int(exploration_slots) - 2
        ):
            raise ValueError("frontier slot bounds violate the two-uniform-slot floor")

        self.dataset = dataset
        self.seed = int(seed)
        # Queue order, reference coverage, acquisition probing, frontier
        # bootstrap, and AMR scheduling must be reproducible independently.
        # Legacy modes continue to use ``self.rng`` (the queue stream) so an
        # old checkpoint is not silently reinterpreted.
        self.queue_rng = random.Random(self.seed)
        self.reference_rng = random.Random(self.seed + 1_000_033)
        self.probe_rng = random.Random(self.seed + 2_000_033)
        self.frontier_rng = random.Random(self.seed + 3_000_033)
        self.amr_rng = random.Random(self.seed + 4_000_033)
        self.rng = self.queue_rng
        self.batch_size = int(batch_size)
        self.warmup_steps = int(warmup_steps)
        self.controller_period = int(controller_period)
        self.posterior_decay = float(posterior_decay)
        self.min_frontier_slots = int(min_frontier_slots)
        self.max_frontier_slots = int(max_frontier_slots)
        self.exploration_slots = int(exploration_slots)
        self.max_per_length_bin = int(max_per_length_bin)
        self.max_per_scene = int(max_per_scene)
        self.health_r_low = float(health_r_low)
        self.health_r_high = float(health_r_high)
        self.health_d_max = float(health_d_max)
        self.b_tie_tolerance = float(b_tie_tolerance)
        self.kl_tie_tolerance = float(kl_tie_tolerance)
        self.a_drop_trigger = float(a_drop_trigger)
        self.posterior_direction_trigger = float(
            posterior_direction_trigger
        )
        self.direction_mc_samples = int(direction_mc_samples)
        self.sampling_mode = str(sampling_mode).strip().lower()
        self.moving_marginal_gate = bool(moving_marginal_gate)
        self.moving_residual_flow_gate = bool(moving_residual_flow_gate)
        self.moving_optimistic_lease = bool(moving_optimistic_lease)
        if self.moving_residual_flow_gate and not self.moving_marginal_gate:
            raise ValueError(
                "residual-flow candidate selection requires the marginal "
                "deployment gate"
            )
        if self.moving_optimistic_lease and not (
            self.moving_marginal_gate and self.moving_residual_flow_gate
        ):
            raise ValueError(
                "optimistic acquisition lease requires the marginal and "
                "residual-flow gates"
            )
        if self.sampling_mode not in {
            "global_v1",
            "local_v2",
            "progressive_v3",
            "progressive_v3_1",
            "pac_v1",
            "constrained_v4",
            "uplift_anchor_v5",
            "moving_anchor_v6",
        }:
            raise ValueError(
                "length-frontier sampling_mode must be global_v1, local_v2, "
                "progressive_v3, progressive_v3_1, pac_v1, constrained_v4, "
                "uplift_anchor_v5, or moving_anchor_v6"
            )
        if self.sampling_mode == "local_v2" and (
            self.min_frontier_slots != 2
            or self.max_frontier_slots != 2
            or self.exploration_slots != 1
        ):
            raise ValueError(
                f"{self.sampling_mode} freezes the 8-group layout at "
                "5 uniform + 2 frontier + 1 coverage-exploration"
            )
        if self.sampling_mode == "progressive_v3" and (
            self.min_frontier_slots != 2
            or self.max_frontier_slots not in {2, 3}
            or self.exploration_slots != 1
        ):
            raise ValueError(
                "progressive_v3 requires min slots=2, max slots in {2,3}, "
                "and one coverage slot"
            )
        if self.sampling_mode == "progressive_v3_1" and (
            self.min_frontier_slots != 2
            or self.max_frontier_slots != 2
            or self.exploration_slots != 1
        ):
            raise ValueError(
                "progressive_v3_1 freezes the 8-group layout at "
                "5 uniform + 1 main + 1 harder probe + 1 coverage"
            )
        if self.sampling_mode == "pac_v1" and (
            self.min_frontier_slots != 2
            or self.max_frontier_slots != 2
            or self.exploration_slots != 0
        ):
            raise ValueError(
                "pac_v1 freezes the 8-group layout at "
                "6 uniform + 1 cost-aware progress + 1 regression/completion"
            )
        if self.sampling_mode == "constrained_v4" and (
            self.min_frontier_slots != 0
            or self.max_frontier_slots != 2
            or self.exploration_slots != 0
        ):
            raise ValueError(
                "constrained_v4 requires a dynamic 0--2 intervention budget "
                "and no legacy exploration slot"
            )
        if self.sampling_mode == "uplift_anchor_v5" and (
            self.min_frontier_slots != 0
            or self.max_frontier_slots != 2
            or self.exploration_slots != 0
        ):
            raise ValueError(
                "uplift_anchor_v5 requires a dynamic 0--2 intervention "
                "budget and no legacy exploration slot"
            )
        if self.sampling_mode == "moving_anchor_v6" and (
            self.min_frontier_slots != (0 if self.moving_marginal_gate else 1)
            or self.max_frontier_slots != 2
            or self.exploration_slots != 0
        ):
            raise ValueError(
                "moving_anchor_v6 requires min slots=0 only with the marginal "
                "gate (otherwise 1), max slots=2, and no exploration slot"
            )
        self.progressive_history_steps = int(progressive_history_steps)
        self.progressive_min_groups = int(progressive_min_groups)
        self.progressive_min_mixed_groups = int(
            progressive_min_mixed_groups
        )
        self.progressive_bootstrap_samples = int(
            progressive_bootstrap_samples
        )
        self.progressive_ci_lower = float(progressive_ci_lower)
        self.progressive_ci_upper = float(progressive_ci_upper)
        self.progressive_promotion_windows = int(
            progressive_promotion_windows
        )
        self.progressive_rollback_windows = int(
            progressive_rollback_windows
        )
        self.progressive_cooldown_steps = int(
            progressive_cooldown_steps
        )
        self.progressive_hard_slot_r_high = float(
            progressive_hard_slot_r_high
        )
        self.progressive_hard_slot_r_low = float(
            progressive_hard_slot_r_low
        )
        self.progressive_hard_slot_tail_margin = float(
            progressive_hard_slot_tail_margin
        )
        self.progressive_hard_slot_windows = int(
            progressive_hard_slot_windows
        )
        self.progressive_probe_ratio = float(progressive_probe_ratio)
        self.progressive_probe_probability = float(
            progressive_probe_probability
        )
        self.progressive_probe_score_threshold = float(
            progressive_probe_score_threshold
        )
        self.progressive_transition_lcb_ratio = float(
            progressive_transition_lcb_ratio
        )
        self.progressive_rollback_ratio = float(
            progressive_rollback_ratio
        )
        self.progressive_rollback_probability = float(
            progressive_rollback_probability
        )
        self.constrained_min_groups = int(constrained_min_groups)
        self.constrained_min_mixed_groups = int(
            constrained_min_mixed_groups
        )
        self.constrained_max_sim_cost_ratio = float(
            constrained_max_sim_cost_ratio
        )
        self.constrained_max_token_cost_ratio = float(
            constrained_max_token_cost_ratio
        )
        self.constrained_min_sim_lcb = float(constrained_min_sim_lcb)
        self.constrained_min_token_lcb = float(constrained_min_token_lcb)
        self.constrained_reserved_amr_slots = int(
            constrained_reserved_amr_slots
        )
        self.uplift_min_relative_gain = float(uplift_min_relative_gain)
        self.uplift_deploy_probability = float(
            uplift_deploy_probability
        )
        self.moving_structural_signal = bool(moving_structural_signal)
        self.moving_challenger_gate = bool(moving_challenger_gate)
        self.moving_task_primary_signal = bool(moving_task_primary_signal)
        if self.moving_structural_signal and self.moving_task_primary_signal:
            raise ValueError(
                "moving structural and task-primary signals are mutually exclusive"
            )
        if (
            self.moving_structural_signal
            or self.moving_challenger_gate
            or self.moving_task_primary_signal
            or self.moving_marginal_gate
            or self.moving_optimistic_lease
        ) and self.sampling_mode != "moving_anchor_v6":
            raise ValueError(
                "moving structural/challenger controls require "
                "sampling_mode=moving_anchor_v6"
            )
        if self.progressive_history_steps < self.controller_period:
            raise ValueError(
                "progressive history must cover at least one controller period"
            )
        if self.progressive_min_groups <= 0:
            raise ValueError("progressive_min_groups must be positive")
        if not 0 <= self.progressive_min_mixed_groups <= self.progressive_min_groups:
            raise ValueError(
                "progressive_min_mixed_groups must be in "
                "[0, progressive_min_groups]"
            )
        if self.progressive_bootstrap_samples <= 0:
            raise ValueError("progressive_bootstrap_samples must be positive")
        if not (
            0.0
            <= self.progressive_ci_lower
            < self.progressive_ci_upper
            <= 1.0
        ):
            raise ValueError("invalid progressive bootstrap interval")
        if (
            self.progressive_promotion_windows <= 0
            or self.progressive_rollback_windows <= 0
            or self.progressive_cooldown_steps < 0
            or self.progressive_hard_slot_windows <= 0
        ):
            raise ValueError("invalid progressive hysteresis configuration")
        if not (
            0.0
            <= self.progressive_hard_slot_r_low
            < self.progressive_hard_slot_r_high
            <= 1.0
            and 0.0 <= self.progressive_hard_slot_tail_margin <= 1.0
        ):
            raise ValueError("invalid progressive hard-slot thresholds")
        if not (
            0.0 < self.progressive_probe_ratio <= 1.0
            and 0.0 <= self.progressive_probe_probability <= 1.0
            and 0.0 <= self.progressive_probe_score_threshold <= 1.0
            and 0.0 < self.progressive_transition_lcb_ratio <= 1.0
            and 0.0 < self.progressive_rollback_ratio <= 1.0
            and 0.0 <= self.progressive_rollback_probability <= 1.0
        ):
            raise ValueError("invalid progressive-v3.1 thresholds")
        if (
            self.constrained_min_groups <= 0
            or not 0
            <= self.constrained_min_mixed_groups
            <= self.constrained_min_groups
            or self.constrained_max_sim_cost_ratio <= 0.0
            or self.constrained_max_token_cost_ratio <= 0.0
            or self.constrained_min_sim_lcb < 0.0
            or self.constrained_min_token_lcb < 0.0
            or not 0 <= self.constrained_reserved_amr_slots <= 2
        ):
            raise ValueError("invalid constrained-v4 evidence/cost thresholds")
        if (
            self.uplift_min_relative_gain < 0.0
            or not 0.0 <= self.uplift_deploy_probability <= 1.0
        ):
            raise ValueError("invalid uplift-anchor-v5 deployment thresholds")

        raw_gt = _read_json(raw_gt_path)
        episode_rows = _read_json(train_episodes_path)["episodes"]
        scene_by_episode = {
            int(row["episode_id"]): str(row["scene_id"]) for row in episode_rows
        }

        self.index_metadata: dict[int, dict[str, Any]] = {}
        self.episode_to_index: dict[int, int] = {}
        self.indices_by_bin: list[list[int]] = [[] for _ in range(5)]
        for index, extra_info in enumerate(dataset.dataframe["extra_info"]):
            episode_id = int(extra_info["episode_id"])
            raw_entry = raw_gt.get(str(episode_id), raw_gt.get(episode_id))
            if raw_entry is None:
                raise KeyError(f"raw train GT lacks episode {episode_id}")
            if episode_id not in scene_by_episode:
                raise KeyError(f"train episode metadata lacks episode {episode_id}")
            raw_length = len(raw_entry["actions"])
            length_bin = raw_length_bin(raw_length)
            if episode_id in self.episode_to_index:
                raise ValueError(f"duplicate train episode ID: {episode_id}")
            metadata = {
                "index": int(index),
                "episode_id": episode_id,
                "scene_id": scene_by_episode[episode_id],
                "raw_gt_length": int(raw_length),
                "length_bin": int(length_bin),
                "length_bin_name": LENGTH_BIN_NAMES[length_bin],
            }
            self.index_metadata[index] = metadata
            self.episode_to_index[episode_id] = index
            self.indices_by_bin[length_bin].append(index)

        observed_counts = tuple(len(values) for values in self.indices_by_bin)
        if expected_bin_counts is not None and observed_counts != tuple(
            int(value) for value in expected_bin_counts
        ):
            raise RuntimeError(
                "raw-GT length-bin counts do not match the frozen R2R-4000 "
                f"contract: observed={observed_counts}, "
                f"expected={tuple(expected_bin_counts)}"
            )
        self.original_distribution = [
            count / float(len(self.index_metadata)) for count in observed_counts
        ]
        self.dataset_fingerprint = hashlib.sha256(
            json.dumps(
                [
                    (
                        self.index_metadata[index]["episode_id"],
                        self.index_metadata[index]["raw_gt_length"],
                        self.index_metadata[index]["scene_id"],
                    )
                    for index in sorted(self.index_metadata)
                ],
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()

        self.alpha = [[1.0] * 5 for _ in range(5)]
        self.frontier_slots = self.min_frontier_slots
        # A closed-loop retention request is issued only from training
        # successful-route memory.  It replaces the optional Probe for one
        # batch and is checkpointed so an interruption cannot silently change
        # which historical capability is rehearsed next.
        self.pending_retention_request: dict[str, Any] | None = None
        self.retention_request_history: list[dict[str, Any]] = []
        self.consolidation_signal_state: dict[str, Any] = {
            "learned_regression_probability": 0.0,
            "comparable_checks": 0,
            "effective_window": 0,
            "recent_regression_mass": 0.0,
        }
        # Training-objective lifecycle state.  It is deliberately colocated
        # with the episode sampler because ``progressive_history`` contains
        # the uncontaminated Uniform/reference outcomes used by the decision,
        # and this state is already checkpointed atomically with queue/RNG
        # state.  Merely constructing the controller does not activate the
        # phase logic; named launchers must call
        # ``update_adaptive_structural_phase`` explicitly.
        self.adaptive_structural_phase_state: dict[str, Any] = {
            "phase": "acquire",
            "readiness_streak": 0,
            "rollback_streak": 0,
            "last_evaluated_observation_step": 0,
            "last_transition_step": 0,
            "cooldown_until": -1,
            "last_report": None,
            "history": [],
        }
        # V14 uses the same uncontaminated reference rows, but reacts to the
        # quantity that actually collapsed during the V6 mid-training
        # plateau: successful positive task-update energy per sampled token.
        # The first complete high-signal window is the online baseline; no
        # validation score or fixed optimizer step enters this state.
        self.adaptive_structural_energy_state: dict[str, Any] = {
            "phase": "acquire",
            "decline_streak": 0,
            "recovery_streak": 0,
            "last_evaluated_observation_step": 0,
            "last_transition_step": 0,
            "cooldown_until": -1,
            "task_efficiency_anchor": None,
            "last_report": None,
            "history": [],
        }
        self.bin_visit_counts = [0] * 5
        self.frontier_visit_counts = [0] * 5
        self.bin_cycles = [0] * 5
        self.bin_queues: list[deque[int]] = [deque() for _ in range(5)]
        for length_bin in range(5):
            self._refill_bin(length_bin)

        self.window_steps: deque[dict[str, Any]] = deque(
            maxlen=self.controller_period
        )
        self.a_ref: float | None = None
        self.drift_windows = 0
        self.healthy_windows = 0
        self.last_control_step = 0
        self.last_sample: dict[str, Any] | None = None
        self.control_history: list[dict[str, Any]] = []
        # V16 capability-flow evidence is produced after one optimizer batch
        # and may affect only a future sample_batch call.  Keeping the latest
        # report in sampler state makes that temporal firewall resumable.
        self.residual_flow_signal: dict[str, Any] | None = None
        # Keep controller/bootstrap randomness independent from the episode
        # queue RNG. A controller update must not silently alter within-bin
        # episode order.
        self.progressive_rng = random.Random(self.seed + 1_000_003)
        self.progressive_history: deque[dict[str, Any]] = deque(
            maxlen=self.progressive_history_steps * self.batch_size
        )
        self.frontier_level: int | None = None
        self.promotion_counter = 0
        self.promotion_probe_bin: int | None = None
        self.rollback_counter = 0
        self.cooldown_until = -1
        self.progressive_last_report: dict[str, Any] | None = None
        self.hard_slot_promotion_counter = 0
        self.hard_slot_rollback_counter = 0
        if self.sampling_mode == "moving_anchor_v6":
            # The historical step-1--50 audit identifies B1 as the strongest
            # reliable acquisition boundary. This is a frozen training-log
            # prior, not an estimate made from the validation set. The online
            # controller may move it only one adjacent bin at a time.
            self.frontier_level = 1
            self.frontier_slots = 0 if self.moving_marginal_gate else 1
            self.progressive_last_report = {
                "step": 0,
                "frontier_level": 1,
                "frontier_name": LENGTH_BIN_NAMES[1],
                "probe_bin": 2,
                "probe_name": LENGTH_BIN_NAMES[2],
                "probe_enabled": False,
                "frontier_slots": self.frontier_slots,
                "intervention_bins": [],
                "trial_bins": [],
                "decision": (
                    "marginal_gate_cold_start_uniform"
                    if self.moving_marginal_gate
                    else "frozen_B1_training_log_prior"
                ),
                "controller_move": "none",
                "bins": [],
            }

    def _refill_bin(self, length_bin: int) -> None:
        values = list(self.indices_by_bin[int(length_bin)])
        self.queue_rng.shuffle(values)
        self.bin_queues[int(length_bin)] = deque(values)
        self.bin_cycles[int(length_bin)] += 1

    def _posterior_means(self) -> list[dict[str, float]]:
        return [outcome_metrics(row) for row in self.alpha]

    def _progressive_config(self) -> dict[str, Any]:
        config = {
            "history_steps": self.progressive_history_steps,
            "min_groups": self.progressive_min_groups,
            "min_mixed_groups": self.progressive_min_mixed_groups,
            "bootstrap_samples": self.progressive_bootstrap_samples,
            "ci_lower": self.progressive_ci_lower,
            "ci_upper": self.progressive_ci_upper,
            "promotion_windows": self.progressive_promotion_windows,
            "rollback_windows": self.progressive_rollback_windows,
            "cooldown_steps": self.progressive_cooldown_steps,
            "hard_slot_r_high": self.progressive_hard_slot_r_high,
            "hard_slot_r_low": self.progressive_hard_slot_r_low,
            "hard_slot_tail_margin": (
                self.progressive_hard_slot_tail_margin
            ),
            "hard_slot_windows": self.progressive_hard_slot_windows,
            "group_weights": list(PROGRESSIVE_GROUP_WEIGHTS),
        }
        if self.sampling_mode == "progressive_v3_1":
            config.update(
                {
                    "signal": "successful_positive_advantage_squared",
                    "probe_scope": "all_harder_bins",
                    "probe_ratio": self.progressive_probe_ratio,
                    "probe_probability": (
                        self.progressive_probe_probability
                    ),
                    "probe_score_threshold": (
                        self.progressive_probe_score_threshold
                    ),
                    "transition_lcb_ratio": (
                        self.progressive_transition_lcb_ratio
                    ),
                    "rollback_ratio": self.progressive_rollback_ratio,
                    "rollback_probability": (
                        self.progressive_rollback_probability
                    ),
                    "fixed_frontier_slots": 2,
                }
            )
        elif self.sampling_mode == "pac_v1":
            config.update(
                {
                    "signal": "positive_advantage_squared_per_simulator_action",
                    "layout": "6_uniform+1_progress+1_regression_completion",
                    "fixed_frontier_slots": 2,
                }
            )
        elif self.sampling_mode == "constrained_v4":
            config.update(
                {
                    "signal": "positive_advantage_squared_per_full_cost",
                    "layout": (
                        "5_capability_reference+1_coverage_reference+"
                        "0_to_2_cost_gated_interventions"
                    ),
                    "min_groups": self.constrained_min_groups,
                    "min_mixed_groups": self.constrained_min_mixed_groups,
                    "max_sim_cost_ratio": (
                        self.constrained_max_sim_cost_ratio
                    ),
                    "max_token_cost_ratio": (
                        self.constrained_max_token_cost_ratio
                    ),
                    "min_sim_lcb": self.constrained_min_sim_lcb,
                    "min_token_lcb": self.constrained_min_token_lcb,
                    "max_intervention_slots": 2,
                    "reserved_amr_slots": (
                        self.constrained_reserved_amr_slots
                    ),
                }
            )
        elif self.sampling_mode == "uplift_anchor_v5":
            config.update(
                {
                    "signal": "uniform_relative_positive_update_energy",
                    "layout": "8_uniform_or_7_uniform+1_uplift;AMR<=1",
                    "min_groups": self.constrained_min_groups,
                    "min_mixed_groups": self.constrained_min_mixed_groups,
                    "max_sim_cost_ratio": (
                        self.constrained_max_sim_cost_ratio
                    ),
                    "max_token_cost_ratio": (
                        self.constrained_max_token_cost_ratio
                    ),
                    "min_relative_gain": self.uplift_min_relative_gain,
                    "deploy_probability": (
                        self.uplift_deploy_probability
                    ),
                    "max_direct_intervention_slots": 1,
                    "reserved_amr_slots": 1,
                    "reference_roles_only": True,
                }
            )
        elif self.sampling_mode == "moving_anchor_v6":
            config.update(
                {
                    "signal": (
                        "successful_positive_advantage_squared_per_"
                        "simulator_action_and_sampled_token"
                    ),
                    "layout": (
                        "8_uniform_or_0_to_2_same_bin_uplift_gated_interventions"
                        if self.moving_marginal_gate
                        else "7_uniform+1_persistent_main_or_6_uniform+main+probe"
                    ),
                    "initial_frontier_bin": 1,
                    "main_never_disabled": not self.moving_marginal_gate,
                    "adjacent_moves_only": True,
                    "transition_rows": "reference_only",
                    "transition_rule": "current_mature_and_next_learnable",
                    "min_groups": self.constrained_min_groups,
                    "min_mixed_groups": self.constrained_min_mixed_groups,
                    "probe_ratio": self.progressive_probe_ratio,
                    "probe_probability": self.progressive_probe_probability,
                    "promotion_windows": self.progressive_promotion_windows,
                    "rollback_windows": self.progressive_rollback_windows,
                    "cooldown_steps": self.progressive_cooldown_steps,
                    "min_frontier_slots": 0 if self.moving_marginal_gate else 1,
                    "max_frontier_slots": 2,
                }
            )
            if self.moving_marginal_gate:
                config.update(
                    {
                        "moving_marginal_gate": True,
                        "marginal_reference": "same_length_bin_uniform",
                        "marginal_costs": ["simulator_actions", "sampled_tokens"],
                        "marginal_rule": (
                            "immediate_and_delayed_reference_sim_lcb_gt_0_"
                            "and_token_lcb_ge_0"
                        ),
                        "evidence_collection": "balanced_randomized_trial",
                        "missing_evidence_is_safe": False,
                    }
                )
                if self.moving_residual_flow_gate:
                    config.update(
                        {
                            "moving_residual_flow_gate": True,
                            "candidate_source": (
                                "lagged_uniform_risk_set_residual_model"
                            ),
                            "randomized_trial_probability": 0.5,
                            "max_randomized_trial_slots": 1,
                            "actor_group_size": 4,
                        }
                    )
                if self.moving_optimistic_lease:
                    config.update(
                        {
                            "moving_optimistic_lease": True,
                            "marginal_reference": (
                                "displaced_uniform_mixture"
                            ),
                            "exploration_rule": (
                                "ucb_lease_then_lcb_deploy"
                            ),
                            "delayed_reference_rule": (
                                "renewal_or_conclusive_harm_veto"
                            ),
                            "cold_start_trial_slots": 2,
                            "mature_uncertainty_probe_slots": 2,
                            "trial_randomization": False,
                        }
                    )
            # Omit disabled V10 keys so historical V6/V9 checkpoints retain
            # byte-for-byte configuration compatibility on resume.
            if (
                self.moving_structural_signal
                or self.moving_challenger_gate
                or self.moving_task_primary_signal
            ):
                config.update(
                    {
                        "moving_structural_signal": (
                            self.moving_structural_signal
                        ),
                        "moving_challenger_gate": (
                            self.moving_challenger_gate
                        ),
                        "moving_task_primary_signal": (
                            self.moving_task_primary_signal
                        ),
                        "signal": (
                            "task_success_positive_task_advantage_energy_"
                            "per_simulator_action_and_sampled_token"
                            if self.moving_task_primary_signal
                            else
                            "task_success_expansion_plus_positive_"
                            "structural_advantage_energy_per_simulator_"
                            "action_and_sampled_token"
                        ),
                        "transition_rule": (
                            "task_maturity_or_realized_safe_challenger"
                        ),
                        "probe_safety": (
                            "same_bin_uniform_relative_realized_efficiency"
                        ),
                    }
                )
        return config

    def _frontier_signal_numerator(
        self, observation: Mapping[str, Any]
    ) -> float:
        key = (
            "frontier_acquisition_numerator"
            if self.moving_structural_signal
            else "task_expand_numerator"
            if self.moving_task_primary_signal
            else "e_expand_numerator"
        )
        return max(0.0, float(observation.get(key, 0.0)))

    def _bootstrap_interval(
        self,
        values: Sequence[float],
        *,
        rng: random.Random | None = None,
    ) -> tuple[float, float]:
        values = [float(value) for value in values]
        if not values:
            return 0.0, 0.0
        sample_count = len(values)
        rng = self.progressive_rng if rng is None else rng
        bootstrap_means = []
        for _ in range(self.progressive_bootstrap_samples):
            total = 0.0
            for _ in range(sample_count):
                total += values[
                    rng.randrange(sample_count)
                ]
            bootstrap_means.append(total / sample_count)
        return (
            _quantile(bootstrap_means, self.progressive_ci_lower),
            _quantile(bootstrap_means, self.progressive_ci_upper),
        )

    def _bootstrap_probability_at_least_ratio(
        self,
        candidate_values: Sequence[float],
        reference_values: Sequence[float],
        ratio: float,
        *,
        rng: random.Random | None = None,
    ) -> float:
        candidate_values = [float(value) for value in candidate_values]
        reference_values = [float(value) for value in reference_values]
        if not candidate_values or not reference_values:
            return 0.0
        candidate_count = len(candidate_values)
        reference_count = len(reference_values)
        rng = self.progressive_rng if rng is None else rng
        wins = 0
        for _ in range(self.progressive_bootstrap_samples):
            candidate_mean = sum(
                candidate_values[
                    rng.randrange(candidate_count)
                ]
                for _ in range(candidate_count)
            ) / candidate_count
            reference_mean = sum(
                reference_values[
                    rng.randrange(reference_count)
                ]
                for _ in range(reference_count)
            ) / reference_count
            wins += int(candidate_mean >= float(ratio) * reference_mean)
        return wins / float(self.progressive_bootstrap_samples)

    def _progressive_expand_values_by_bin(self) -> list[list[float]]:
        values: list[list[float]] = [[] for _ in range(5)]
        for observation in self.progressive_history:
            values[int(observation["length_bin"])].append(
                float(observation.get("e_expand", 0.0))
            )
        return values

    def _progressive_role_efficiency(self) -> dict[str, Any]:
        totals = {
            "frontier": {"groups": 0, "numerator": 0.0, "tokens": 0.0},
            "uniform": {"groups": 0, "numerator": 0.0, "tokens": 0.0},
            "coverage": {"groups": 0, "numerator": 0.0, "tokens": 0.0},
        }
        for observation in self.progressive_history:
            role = str(observation.get("frontier_role", "unknown"))
            if "frontier" in role:
                category = "frontier"
            elif role == "uniform" or "reference" in role:
                category = "uniform"
            else:
                category = "coverage"
            totals[category]["groups"] += 1
            totals[category]["numerator"] += (
                self._frontier_signal_numerator(observation)
            )
            totals[category]["tokens"] += float(
                observation.get("sampled_tokens", 0.0)
            )
        for row in totals.values():
            row["token_efficiency"] = (
                row["numerator"] / row["tokens"]
                if row["tokens"] > 0.0
                else 0.0
            )
        uniform_efficiency = totals["uniform"]["token_efficiency"]
        frontier_efficiency = totals["frontier"]["token_efficiency"]
        return {
            **totals,
            "frontier_to_uniform_ratio": (
                frontier_efficiency / uniform_efficiency
                if uniform_efficiency > 0.0
                else 0.0
            ),
        }

    def _progressive_bin_statistics(self) -> list[dict[str, Any]]:
        by_bin: list[list[dict[str, Any]]] = [[] for _ in range(5)]
        for observation in self.progressive_history:
            by_bin[int(observation["length_bin"])].append(observation)

        rows = []
        for length_bin, observations in enumerate(by_bin):
            counts = [0] * 5
            progress_values = []
            acquisition_values = []
            expand_values = []
            cost_aware_progress_values = []
            for observation in observations:
                success_count = int(observation["success_count"])
                counts[success_count] += 1
                progress_values.append(
                    float(observation["progress_score"])
                )
                acquisition_values.append(
                    float(observation.get("g_acq", 0.0))
                )
                expand_values.append(
                    float(observation.get("e_expand", 0.0))
                )
                cost_aware_progress_values.append(
                    float(observation.get("cost_aware_progress", 0.0))
                )
            progress_lcb, progress_ucb = self._bootstrap_interval(
                progress_values
            )
            g_acq_lcb, g_acq_ucb = self._bootstrap_interval(
                acquisition_values
            )
            expand_lcb, expand_ucb = self._bootstrap_interval(
                expand_values
            )
            cost_progress_lcb, cost_progress_ucb = self._bootstrap_interval(
                cost_aware_progress_values
            )
            metrics = outcome_metrics(counts)
            recent_count = len(observations)
            mixed_count = sum(counts[1:4])

            def mean_field(name: str) -> float:
                if not observations:
                    return 0.0
                return sum(
                    float(observation.get(name, 0.0))
                    for observation in observations
                ) / len(observations)

            rows.append(
                {
                    "length_bin": length_bin,
                    "name": LENGTH_BIN_NAMES[length_bin],
                    "recent_group_count": recent_count,
                    "mixed_group_count": mixed_count,
                    "evidence_ready": (
                        recent_count >= self.progressive_min_groups
                        and mixed_count
                        >= self.progressive_min_mixed_groups
                    ),
                    "counts": counts,
                    **metrics,
                    "mean_progress_score": (
                        sum(progress_values) / len(progress_values)
                        if progress_values
                        else 0.0
                    ),
                    "progress_lcb": progress_lcb,
                    "progress_ucb": progress_ucb,
                    "mean_g_all": mean_field("g_all"),
                    "mean_g_acq": mean_field("g_acq"),
                    "g_acq_lcb": g_acq_lcb,
                    "g_acq_ucb": g_acq_ucb,
                    "mean_e_expand": (
                        sum(expand_values) / len(expand_values)
                        if expand_values
                        else 0.0
                    ),
                    "e_expand_lcb": expand_lcb,
                    "e_expand_ucb": expand_ucb,
                    "mean_cost_aware_progress": (
                        sum(cost_aware_progress_values)
                        / len(cost_aware_progress_values)
                        if cost_aware_progress_values
                        else 0.0
                    ),
                    "cost_aware_progress_lcb": cost_progress_lcb,
                    "cost_aware_progress_ucb": cost_progress_ucb,
                    "mean_oracle_success_count": mean_field(
                        "oracle_success_count"
                    ),
                    "mean_completion_failure_count": mean_field(
                        "completion_failure_count"
                    ),
                    "completion_failure_rate": (
                        mean_field("completion_failure_count") / 4.0
                    ),
                    "sum_e_expand_numerator": sum(
                        float(
                            observation.get(
                                "e_expand_numerator", 0.0
                            )
                        )
                        for observation in observations
                    ),
                    "token_efficiency": (
                        sum(
                            float(
                                observation.get(
                                    "e_expand_numerator", 0.0
                                )
                            )
                            for observation in observations
                        )
                        / max(
                            1.0,
                            sum(
                                float(
                                    observation.get(
                                        "sampled_tokens", 0.0
                                    )
                                )
                                for observation in observations
                            ),
                        )
                    ),
                    "mean_actor_tokens": mean_field("actor_tokens"),
                    "mean_sampled_tokens": mean_field("sampled_tokens"),
                    "mean_simulator_actions": mean_field(
                        "simulator_actions"
                    ),
                    "mean_reward_std": mean_field("reward_std"),
                }
            )
        return rows

    def _constrained_bin_statistics(self) -> list[dict[str, Any]]:
        """Estimate acquisition value per *executed* simulator/model cost.

        These are deliberately training-signal diagnostics, not claims about
        unseen generalization.  Zero-signal groups remain in the bootstrap so
        an uncertain bucket cannot win merely because only its successes were
        retained.
        """

        by_bin: list[list[dict[str, Any]]] = [[] for _ in range(5)]
        for observation in self.progressive_history:
            by_bin[int(observation["length_bin"])].append(observation)

        rows: list[dict[str, Any]] = []
        all_observations = list(self.progressive_history)
        reference_sim_cost = (
            sum(
                max(1.0, float(row.get("simulator_actions", 0.0)))
                for row in all_observations
            )
            / max(1, len(all_observations))
        )
        reference_token_cost = (
            sum(
                max(1.0, float(row.get("sampled_tokens", 0.0)))
                for row in all_observations
            )
            / max(1, len(all_observations))
        )
        for length_bin, observations in enumerate(by_bin):
            counts = [0] * 5
            sim_values = []
            token_values = []
            sim_costs = []
            token_costs = []
            for observation in observations:
                success_count = int(observation["success_count"])
                counts[success_count] += 1
                numerator = max(
                    0.0,
                    float(observation.get("e_expand_numerator", 0.0)),
                )
                sim_cost = max(
                    1.0, float(observation.get("simulator_actions", 0.0))
                )
                token_cost = max(
                    1.0, float(observation.get("sampled_tokens", 0.0))
                )
                sim_values.append(numerator / sim_cost)
                token_values.append(numerator / token_cost)
                sim_costs.append(sim_cost)
                token_costs.append(token_cost)
            sim_lcb, sim_ucb = self._bootstrap_interval(
                sim_values, rng=self.frontier_rng
            )
            token_lcb, token_ucb = self._bootstrap_interval(
                token_values, rng=self.frontier_rng
            )
            group_count = len(observations)
            mixed_count = sum(counts[1:4])
            mean_sim_cost = sum(sim_costs) / max(1, group_count)
            mean_token_cost = sum(token_costs) / max(1, group_count)
            evidence_ready = bool(
                group_count >= self.constrained_min_groups
                and mixed_count >= self.constrained_min_mixed_groups
            )
            cost_safe = bool(
                mean_sim_cost
                <= self.constrained_max_sim_cost_ratio * reference_sim_cost
                and mean_token_cost
                <= self.constrained_max_token_cost_ratio
                * reference_token_cost
            )
            positive_lcb = bool(
                sim_lcb > self.constrained_min_sim_lcb
                and token_lcb > self.constrained_min_token_lcb
            )
            rows.append(
                {
                    "length_bin": length_bin,
                    "name": LENGTH_BIN_NAMES[length_bin],
                    "counts": counts,
                    "recent_group_count": group_count,
                    "mixed_group_count": mixed_count,
                    "evidence_ready": evidence_ready,
                    "cost_safe": cost_safe,
                    "positive_lcb": positive_lcb,
                    "eligible": evidence_ready and cost_safe and positive_lcb,
                    "sim_efficiency_mean": (
                        sum(sim_values) / max(1, group_count)
                    ),
                    "sim_efficiency_lcb": sim_lcb,
                    "sim_efficiency_ucb": sim_ucb,
                    "token_efficiency_mean": (
                        sum(token_values) / max(1, group_count)
                    ),
                    "token_efficiency_lcb": token_lcb,
                    "token_efficiency_ucb": token_ucb,
                    "mean_simulator_actions": mean_sim_cost,
                    "mean_sampled_tokens": mean_token_cost,
                    "reference_mean_simulator_actions": reference_sim_cost,
                    "reference_mean_sampled_tokens": reference_token_cost,
                }
            )
        return rows

    def _update_constrained_controller(self, *, step: int) -> dict[str, Any]:
        stats = self._constrained_bin_statistics()
        candidates = [row for row in stats if bool(row["eligible"])]
        candidates.sort(
            key=lambda row: (
                float(row["sim_efficiency_lcb"]),
                float(row["token_efficiency_lcb"]),
                float(row["sim_efficiency_mean"]),
                -int(row["length_bin"]),
            ),
            reverse=True,
        )
        direct_slot_budget = 2 - self.constrained_reserved_amr_slots
        selected = candidates[:direct_slot_budget]
        self.frontier_slots = len(selected)
        report = {
            "step": int(step),
            "intervention_slots": self.frontier_slots,
            "reserved_amr_slots": self.constrained_reserved_amr_slots,
            "total_intervention_budget": 2,
            # Keep the complete, score-ordered eligible set.  Sampling may
            # discover that the highest-ranked bin is temporarily unavailable
            # because of the per-bin/per-scene constraints.  In that case it
            # may substitute only another bin that passed the same gate; an
            # arbitrary neighbouring bin must never inherit intervention
            # status from the planned bin.
            "eligible_intervention_bins": [
                int(row["length_bin"]) for row in candidates
            ],
            "intervention_bins": [
                int(row["length_bin"]) for row in selected
            ],
            "decision": (
                "positive_cost_safe_lcb"
                if selected
                else "reference_only_no_positive_lcb"
            ),
            "bins": stats,
        }
        self.progressive_last_report = json.loads(json.dumps(report))
        return report

    def _bootstrap_uplift(
        self,
        candidate_values: Sequence[float],
        reference_values: Sequence[float],
    ) -> tuple[float, float, float]:
        """Return a conservative CI and relative-gain probability.

        Candidate and reference draws are resampled independently.  Although
        the naturally occurring candidate-bin rows are also part of the
        marginal Uniform reference, treating them as independent widens the
        interval instead of granting a selected bucket an optimistic paired
        advantage.
        """

        candidate_values = [float(value) for value in candidate_values]
        reference_values = [float(value) for value in reference_values]
        if not candidate_values or not reference_values:
            return 0.0, 0.0, 0.0
        candidate_count = len(candidate_values)
        reference_count = len(reference_values)
        differences = []
        wins = 0
        target_ratio = 1.0 + self.uplift_min_relative_gain
        for _ in range(self.progressive_bootstrap_samples):
            candidate_mean = sum(
                candidate_values[
                    self.frontier_rng.randrange(candidate_count)
                ]
                for _ in range(candidate_count)
            ) / candidate_count
            reference_mean = sum(
                reference_values[
                    self.frontier_rng.randrange(reference_count)
                ]
                for _ in range(reference_count)
            ) / reference_count
            differences.append(candidate_mean - reference_mean)
            wins += int(candidate_mean >= target_ratio * reference_mean)
        return (
            _quantile(differences, self.progressive_ci_lower),
            _quantile(differences, self.progressive_ci_upper),
            wins / float(self.progressive_bootstrap_samples),
        )

    @staticmethod
    def _is_uplift_reference_role(role: str) -> bool:
        role = str(role)
        return role == "uniform" or role.startswith("uplift_reference")

    @staticmethod
    def _is_moving_reference_role(role: str) -> bool:
        """Return whether a row may vote on a V6.1 boundary transition.

        Directed Main/Probe rows are deliberately excluded.  They still train
        the actor and remain in diagnostic totals, but cannot tighten their
        own confidence interval and keep the controller locked to the bucket
        it selected.
        """

        role = str(role)
        return role == "uniform" or role == "moving_reference_uniform"

    def update_adaptive_structural_phase(self, *, step: int) -> dict[str, Any]:
        """Select V6 acquisition or V9 structural refinement from train data.

        The decision uses only recent Uniform/reference groups.  Directed
        Main/Probe rows cannot vote to activate their own auxiliary objective,
        and validation metrics are never consulted.

        Each reference group contributes ``-1`` for task-acquisition outcomes
        K in {1,2}, ``+1`` for task-mature outcomes K in {3,4}, and ``0`` for
        K=0.  A one-sided normal approximation estimates
        ``P(mature_share >= acquisition_share)``.  Structural refinement is
        allowed only after task-acquisition dominance can no longer be
        established at the controller's existing confidence level, for the
        existing promotion-window count.  The longer existing rollback
        hysteresis restores exact V6 acquisition if that evidence disappears.

        No new dataset-specific step, reward coefficient, or validation
        threshold is introduced.  History length, confidence, promotion,
        rollback, and cooldown reuse the already checkpointed moving-frontier
        controller settings.
        """

        if self.sampling_mode != "moving_anchor_v6":
            raise RuntimeError(
                "adaptive structural phase requires moving_anchor_v6 reference roles"
            )
        step = int(step)
        state = self.adaptive_structural_phase_state
        history = list(self.progressive_history)
        if not history:
            report = {
                "step": step,
                "phase": str(state["phase"]),
                "active": False,
                "controlled": False,
                "decision": "waiting_for_reference_history",
                "evidence_ready": False,
                "reference_group_count": 0,
            }
            state["last_report"] = report
            return json.loads(json.dumps(report))

        latest_observed_step = max(int(row["step"]) for row in history)
        last_evaluated = int(state["last_evaluated_observation_step"])
        previous_report = state.get("last_report")
        if (
            previous_report is not None
            and latest_observed_step - last_evaluated < self.controller_period
        ):
            return json.loads(json.dumps(previous_report))

        first_observed_step = max(
            1, latest_observed_step - self.progressive_history_steps + 1
        )
        reference_rows = [
            row
            for row in history
            if int(row["step"]) >= first_observed_step
            and self._is_moving_reference_role(
                row.get("frontier_role", "")
            )
        ]
        observed_steps = {
            int(row["step"])
            for row in reference_rows
        }
        counts = [0] * 5
        for row in reference_rows:
            success_count = int(row["success_count"])
            if not 0 <= success_count <= 4:
                raise RuntimeError(
                    "adaptive structural phase observed invalid K: "
                    f"{success_count}"
                )
            counts[success_count] += 1

        reference_group_count = len(reference_rows)
        minimum_reference_groups = (
            self.progressive_history_steps
            * (self.batch_size - self.max_frontier_slots)
        )
        evidence_ready = bool(
            len(observed_steps) >= self.progressive_history_steps
            and reference_group_count >= minimum_reference_groups
            and sum(counts[1:]) > 0
        )
        acquisition_count = counts[1] + counts[2]
        mature_count = counts[3] + counts[4]
        acquisition_share = acquisition_count / max(1, reference_group_count)
        mature_share = mature_count / max(1, reference_group_count)

        # z=+1 means mature, z=-1 means acquisition, and z=0 means K=0.
        # This is the paired multinomial contrast C-A, not two independent
        # binomial estimates.
        contrast_values = [
            (
                1.0
                if int(row["success_count"]) in {3, 4}
                else -1.0
                if int(row["success_count"]) in {1, 2}
                else 0.0
            )
            for row in reference_rows
        ]
        contrast_mean = (
            sum(contrast_values) / max(1, len(contrast_values))
        )
        if len(contrast_values) > 1:
            contrast_variance = sum(
                (value - contrast_mean) ** 2
                for value in contrast_values
            ) / (len(contrast_values) - 1)
            contrast_se = math.sqrt(
                contrast_variance / len(contrast_values)
            )
        else:
            contrast_se = 0.0
        if contrast_se > 0.0:
            probability_mature_ge_acquisition = 0.5 * (
                1.0
                + math.erf(
                    contrast_mean / contrast_se / math.sqrt(2.0)
                )
            )
        elif contrast_mean > 0.0:
            probability_mature_ge_acquisition = 1.0
        elif contrast_mean < 0.0:
            probability_mature_ge_acquisition = 0.0
        else:
            probability_mature_ge_acquisition = 0.5

        # ``posterior_direction_trigger`` is already the controller's
        # confidence requirement (0.80 in the frozen protocol).  Here the
        # complementary tail asks whether acquisition dominance has ceased to
        # be statistically reliable, rather than inventing a length- or
        # step-specific switch threshold.
        readiness_probability_floor = 1.0 - self.posterior_direction_trigger
        refinement_ready = bool(
            evidence_ready
            and probability_mature_ge_acquisition
            >= readiness_probability_floor
        )

        old_phase = str(state["phase"])
        decision = "hold_" + old_phase
        controlled = True
        if old_phase == "acquire":
            state["readiness_streak"] = (
                int(state["readiness_streak"]) + 1
                if refinement_ready
                else 0
            )
            state["rollback_streak"] = 0
            if (
                int(state["readiness_streak"])
                >= self.progressive_promotion_windows
                and step >= int(state["cooldown_until"])
            ):
                state["phase"] = "structural_refine"
                state["readiness_streak"] = 0
                state["last_transition_step"] = step
                state["cooldown_until"] = (
                    step + self.progressive_cooldown_steps
                )
                decision = "promote_to_structural_refine"
        elif old_phase == "structural_refine":
            state["rollback_streak"] = (
                0
                if refinement_ready
                else int(state["rollback_streak"]) + 1
            )
            state["readiness_streak"] = 0
            if (
                int(state["rollback_streak"])
                >= self.progressive_rollback_windows
                and step >= int(state["cooldown_until"])
            ):
                state["phase"] = "acquire"
                state["rollback_streak"] = 0
                state["last_transition_step"] = step
                state["cooldown_until"] = (
                    step + self.progressive_cooldown_steps
                )
                decision = "rollback_to_acquire"
        else:
            raise RuntimeError(
                f"invalid adaptive structural phase: {old_phase!r}"
            )

        state["last_evaluated_observation_step"] = latest_observed_step
        metrics = outcome_metrics(counts)
        report = {
            "step": step,
            "latest_observed_step": latest_observed_step,
            "window_first_step": first_observed_step,
            "phase": str(state["phase"]),
            "active": str(state["phase"]) == "structural_refine",
            "controlled": controlled,
            "decision": decision,
            "evidence_ready": evidence_ready,
            "reference_group_count": reference_group_count,
            "minimum_reference_groups": minimum_reference_groups,
            "counts": counts,
            **metrics,
            "acquisition_share": acquisition_share,
            "mature_share": mature_share,
            "mature_minus_acquisition": contrast_mean,
            "contrast_standard_error": contrast_se,
            "probability_mature_ge_acquisition": (
                probability_mature_ge_acquisition
            ),
            "readiness_probability_floor": readiness_probability_floor,
            "refinement_ready": refinement_ready,
            "readiness_streak": int(state["readiness_streak"]),
            "rollback_streak": int(state["rollback_streak"]),
            "last_transition_step": int(state["last_transition_step"]),
            "cooldown_until": int(state["cooldown_until"]),
        }
        state["last_report"] = json.loads(json.dumps(report))
        state["history"].append(json.loads(json.dumps(report)))
        state["history"] = state["history"][-200:]
        return json.loads(json.dumps(report))

    def update_adaptive_structural_energy(self, *, step: int) -> dict[str, Any]:
        """Continuously fill a measured task-signal deficit with V9 credit.

        Only recent Uniform/reference initial groups are eligible.  Their
        successful-positive advantage-square numerator is divided by the
        *actual sampled policy tokens*.  The first complete window becomes a
        task-acquisition anchor and may move upward only when a later window
        is confidently better.  Two confidently degraded windows activate
        structural refinement; three recovered windows deactivate it.

        Once active, the structural scale is a monotonic deficit response

        ``sqrt(max(0, 1 - (current / anchor) ** 2))``.

        This schedule is not an exact energy-conservation identity because
        task and structural advantages need not be orthogonal.  The ordinary
        task advantage is never reduced, a small deficit receives a small
        auxiliary contribution, and a collapsed task signal approaches the
        already validated V9 objective.  This is a token-space single-pass
        mixture, not a parameter-gradient projection.
        """

        if self.sampling_mode != "moving_anchor_v6":
            raise RuntimeError(
                "adaptive structural energy requires moving_anchor_v6 "
                "reference roles"
            )
        step = int(step)
        state = self.adaptive_structural_energy_state
        history = list(self.progressive_history)
        # This controller must remain causally independent of the auxiliary
        # signal it controls. ``e_expand_numerator`` is computed from the
        # actor's combined task + structural advantage after refinement is
        # enabled, whereas this tensor is copied before structural credit is
        # added. Never fall back to the combined field: missing pure-task
        # attribution must disable the decision rather than create a
        # self-confirming feedback loop.
        task_signal_key = "task_expand_numerator"
        if not history:
            report = {
                "step": step,
                "phase": str(state["phase"]),
                "active": False,
                "structural_scale": 0.0,
                "controlled": False,
                "decision": "waiting_for_reference_history",
                "evidence_ready": False,
                "reference_group_count": 0,
                "task_signal_numerator_key": task_signal_key,
            }
            state["last_report"] = report
            return json.loads(json.dumps(report))

        latest_observed_step = max(int(row["step"]) for row in history)
        last_evaluated = int(state["last_evaluated_observation_step"])
        previous_report = state.get("last_report")
        if (
            previous_report is not None
            and latest_observed_step - last_evaluated < self.controller_period
        ):
            return json.loads(json.dumps(previous_report))

        first_observed_step = max(
            1, latest_observed_step - self.progressive_history_steps + 1
        )
        reference_rows = [
            row
            for row in history
            if int(row["step"]) >= first_observed_step
            and self._is_moving_reference_role(
                row.get("frontier_role", "")
            )
        ]
        observed_steps = {int(row["step"]) for row in reference_rows}
        counts = [0] * 5
        for row in reference_rows:
            success_count = int(row["success_count"])
            if not 0 <= success_count <= 4:
                raise RuntimeError(
                    "adaptive structural energy observed invalid K: "
                    f"{success_count}"
                )
            counts[success_count] += 1

        minimum_reference_groups = (
            self.progressive_history_steps
            * (self.batch_size - self.max_frontier_slots)
        )
        signal_rows_complete = all(
            task_signal_key in row
            and "sampled_tokens" in row
            and math.isfinite(float(row[task_signal_key]))
            and math.isfinite(float(row["sampled_tokens"]))
            and float(row[task_signal_key]) >= 0.0
            and float(row["sampled_tokens"]) > 0.0
            for row in reference_rows
        )
        evidence_ready = bool(
            len(observed_steps) >= self.progressive_history_steps
            and len(reference_rows) >= minimum_reference_groups
            and signal_rows_complete
        )

        def weighted_efficiency(rows: list[Mapping[str, Any]]) -> dict[str, float]:
            if not rows:
                return {
                    "mean": 0.0,
                    "standard_error": 0.0,
                    "effective_groups": 0.0,
                    "numerator": 0.0,
                    "sampled_tokens": 0.0,
            }
            weights = [max(1.0, float(row["sampled_tokens"])) for row in rows]
            values = [
                max(0.0, float(row[task_signal_key])) / weight
                for row, weight in zip(rows, weights)
            ]
            weight_sum = sum(weights)
            weight_square_sum = sum(weight * weight for weight in weights)
            mean = sum(
                weight * value for weight, value in zip(weights, values)
            ) / weight_sum
            effective_groups = weight_sum * weight_sum / max(
                weight_square_sum, 1.0
            )
            variance = sum(
                weight * (value - mean) ** 2
                for weight, value in zip(weights, values)
            ) / weight_sum
            if effective_groups > 1.0:
                variance *= effective_groups / (effective_groups - 1.0)
            standard_error = math.sqrt(
                max(0.0, variance) / max(1.0, effective_groups)
            )
            return {
                "mean": mean,
                "standard_error": standard_error,
                "effective_groups": effective_groups,
                "numerator": sum(
                    max(0.0, float(row[task_signal_key]))
                    for row in rows
                ),
                "sampled_tokens": weight_sum,
            }

        current = weighted_efficiency(reference_rows) if evidence_ready else {
            "mean": 0.0,
            "standard_error": 0.0,
            "effective_groups": 0.0,
            "numerator": 0.0,
            "sampled_tokens": 0.0,
        }
        anchor = state.get("task_efficiency_anchor")
        decision = "waiting_for_complete_reference_window"
        decline_probability = 0.0
        improvement_probability = 0.0
        if evidence_ready and anchor is None:
            anchor = {
                **current,
                "observation_step": latest_observed_step,
            }
            state["task_efficiency_anchor"] = dict(anchor)
            decision = "initialize_task_efficiency_anchor"
        elif evidence_ready and anchor is not None:
            difference_se = math.sqrt(
                float(anchor["standard_error"]) ** 2
                + float(current["standard_error"]) ** 2
            )
            difference = float(anchor["mean"]) - float(current["mean"])
            if difference_se > 0.0:
                decline_probability = 0.5 * (
                    1.0
                    + math.erf(
                        difference / difference_se / math.sqrt(2.0)
                    )
                )
            elif difference > 0.0:
                decline_probability = 1.0
            elif difference < 0.0:
                decline_probability = 0.0
            else:
                decline_probability = 0.5
            improvement_probability = 1.0 - decline_probability
            decision = "hold_" + str(state["phase"])

        confidence = self.posterior_direction_trigger
        confidently_degraded = bool(
            evidence_ready
            and anchor is not None
            and float(current["mean"]) < float(anchor["mean"])
            and decline_probability >= confidence
        )
        confidently_improved = bool(
            evidence_ready
            and anchor is not None
            and float(current["mean"]) > float(anchor["mean"])
            and improvement_probability >= confidence
        )

        old_phase = str(state["phase"])
        if old_phase == "acquire":
            if confidently_improved:
                anchor = {
                    **current,
                    "observation_step": latest_observed_step,
                }
                state["task_efficiency_anchor"] = dict(anchor)
                state["decline_streak"] = 0
                decision = "raise_task_efficiency_anchor"
            else:
                # A barely-passing posterior must not count the same as a
                # near-certain collapse.  Each controller window contributes
                # confidence mass in [0,1]; the existing promotion-window
                # budget is therefore reached by two certain windows or more
                # weaker-but-consistent windows. Any contradictory window
                # resets the evidence and rejects transient early dips.
                decline_mass = (
                    max(0.0, 2.0 * decline_probability - 1.0)
                    if confidently_degraded
                    else 0.0
                )
                state["decline_streak"] = (
                    float(state["decline_streak"]) + decline_mass
                    if decline_mass > 0.0
                    else 0.0
                )
            state["recovery_streak"] = 0
            if (
                float(state["decline_streak"])
                >= self.progressive_promotion_windows
                and step >= int(state["cooldown_until"])
            ):
                state["phase"] = "structural_refine"
                state["decline_streak"] = 0
                state["last_transition_step"] = step
                state["cooldown_until"] = (
                    step + self.progressive_cooldown_steps
                )
                decision = "activate_task_signal_deficit_compensation"
        elif old_phase == "structural_refine":
            recovered = bool(
                evidence_ready
                and anchor is not None
                and improvement_probability >= confidence
            )
            recovery_mass = (
                max(0.0, 2.0 * improvement_probability - 1.0)
                if recovered
                else 0.0
            )
            state["recovery_streak"] = (
                float(state["recovery_streak"]) + recovery_mass
                if recovery_mass > 0.0
                else 0.0
            )
            state["decline_streak"] = 0
            if (
                float(state["recovery_streak"])
                >= self.progressive_rollback_windows
                and step >= int(state["cooldown_until"])
            ):
                state["phase"] = "acquire"
                state["recovery_streak"] = 0
                state["last_transition_step"] = step
                state["cooldown_until"] = (
                    step + self.progressive_cooldown_steps
                )
                anchor = {
                    **current,
                    "observation_step": latest_observed_step,
                }
                state["task_efficiency_anchor"] = dict(anchor)
                decision = "deactivate_after_task_signal_recovery"
        else:
            raise RuntimeError(
                f"invalid adaptive structural energy phase: {old_phase!r}"
            )

        structural_scale = 0.0
        anchor = state.get("task_efficiency_anchor")
        if (
            str(state["phase"]) == "structural_refine"
            and evidence_ready
            and anchor is not None
            and float(anchor["mean"]) > 0.0
        ):
            retained_fraction = min(
                1.0,
                max(0.0, float(current["mean"]) / float(anchor["mean"])),
            )
            structural_scale = math.sqrt(
                max(0.0, 1.0 - retained_fraction * retained_fraction)
            )

        state["last_evaluated_observation_step"] = latest_observed_step
        outcome = outcome_metrics(counts)
        report = {
            "step": step,
            "latest_observed_step": latest_observed_step,
            "window_first_step": first_observed_step,
            "phase": str(state["phase"]),
            "active": structural_scale > 0.0,
            "structural_scale": structural_scale,
            "controlled": True,
            "decision": decision,
            "evidence_ready": evidence_ready,
            "reference_group_count": len(reference_rows),
            "minimum_reference_groups": minimum_reference_groups,
            "task_signal_numerator_key": task_signal_key,
            "counts": counts,
            **outcome,
            "task_efficiency": float(current["mean"]),
            "task_efficiency_standard_error": float(
                current["standard_error"]
            ),
            "task_efficiency_effective_groups": float(
                current["effective_groups"]
            ),
            "task_efficiency_anchor": (
                0.0 if anchor is None else float(anchor["mean"])
            ),
            "task_efficiency_anchor_standard_error": (
                0.0
                if anchor is None
                else float(anchor["standard_error"])
            ),
            "task_efficiency_anchor_observation_step": (
                0 if anchor is None else int(anchor["observation_step"])
            ),
            "decline_probability": decline_probability,
            "improvement_probability": improvement_probability,
            "confidently_degraded": confidently_degraded,
            "confidently_improved": confidently_improved,
            "decline_streak": float(state["decline_streak"]),
            "recovery_streak": float(state["recovery_streak"]),
            "last_transition_step": int(state["last_transition_step"]),
            "cooldown_until": int(state["cooldown_until"]),
        }
        state["last_report"] = json.loads(json.dumps(report))
        state["history"].append(json.loads(json.dumps(report)))
        state["history"] = state["history"][-200:]
        return json.loads(json.dumps(report))

    def _uplift_bin_statistics(self) -> list[dict[str, Any]]:
        """Compare each natural Uniform bucket with the marginal Uniform arm.

        Only reference-distribution rows are used to decide deployment.  Once
        a bucket is selected, its directed rows therefore cannot reinforce
        their own gate.  Zero-signal 0/4 and 4/4 groups remain in all ratios.
        """

        reference_rows = [
            row
            for row in self.progressive_history
            if self._is_uplift_reference_role(row.get("frontier_role", ""))
        ]

        def efficiency(row: Mapping[str, Any], cost_name: str) -> float:
            return max(
                0.0, float(row.get("e_expand_numerator", 0.0))
            ) / max(1.0, float(row.get(cost_name, 0.0)))

        reference_sim_values = [
            efficiency(row, "simulator_actions") for row in reference_rows
        ]
        reference_token_values = [
            efficiency(row, "sampled_tokens") for row in reference_rows
        ]
        reference_sim_cost = sum(
            max(1.0, float(row.get("simulator_actions", 0.0)))
            for row in reference_rows
        ) / max(1, len(reference_rows))
        reference_token_cost = sum(
            max(1.0, float(row.get("sampled_tokens", 0.0)))
            for row in reference_rows
        ) / max(1, len(reference_rows))

        rows: list[dict[str, Any]] = []
        for length_bin in range(5):
            observations = [
                row
                for row in reference_rows
                if int(row["length_bin"]) == length_bin
            ]
            counts = [0] * 5
            for observation in observations:
                counts[int(observation["success_count"])] += 1
            sim_values = [
                efficiency(row, "simulator_actions")
                for row in observations
            ]
            token_values = [
                efficiency(row, "sampled_tokens") for row in observations
            ]
            sim_lcb, sim_ucb, sim_probability = self._bootstrap_uplift(
                sim_values, reference_sim_values
            )
            token_lcb, token_ucb, token_probability = (
                self._bootstrap_uplift(
                    token_values, reference_token_values
                )
            )
            group_count = len(observations)
            mixed_count = sum(counts[1:4])
            mean_sim_cost = sum(
                max(1.0, float(row.get("simulator_actions", 0.0)))
                for row in observations
            ) / max(1, group_count)
            mean_token_cost = sum(
                max(1.0, float(row.get("sampled_tokens", 0.0)))
                for row in observations
            ) / max(1, group_count)
            evidence_ready = bool(
                group_count >= self.constrained_min_groups
                and mixed_count >= self.constrained_min_mixed_groups
                and len(reference_rows) >= self.batch_size
            )
            cost_safe = bool(
                mean_sim_cost
                <= self.constrained_max_sim_cost_ratio * reference_sim_cost
                and mean_token_cost
                <= self.constrained_max_token_cost_ratio
                * reference_token_cost
            )
            positive_uplift = bool(
                sim_lcb > 0.0
                and token_lcb >= 0.0
                and sim_probability >= self.uplift_deploy_probability
                and token_probability >= self.uplift_deploy_probability
            )
            rows.append(
                {
                    "length_bin": length_bin,
                    "name": LENGTH_BIN_NAMES[length_bin],
                    "counts": counts,
                    "reference_group_count": group_count,
                    "mixed_group_count": mixed_count,
                    "evidence_ready": evidence_ready,
                    "cost_safe": cost_safe,
                    "positive_uplift": positive_uplift,
                    "eligible": evidence_ready and cost_safe and positive_uplift,
                    "sim_efficiency_mean": sum(sim_values)
                    / max(1, group_count),
                    "token_efficiency_mean": sum(token_values)
                    / max(1, group_count),
                    "sim_uplift_lcb": sim_lcb,
                    "sim_uplift_ucb": sim_ucb,
                    "token_uplift_lcb": token_lcb,
                    "token_uplift_ucb": token_ucb,
                    "sim_gain_probability": sim_probability,
                    "token_gain_probability": token_probability,
                    "mean_simulator_actions": mean_sim_cost,
                    "mean_sampled_tokens": mean_token_cost,
                    "reference_group_total": len(reference_rows),
                    "reference_sim_efficiency": sum(reference_sim_values)
                    / max(1, len(reference_sim_values)),
                    "reference_token_efficiency": sum(reference_token_values)
                    / max(1, len(reference_token_values)),
                }
            )
        return rows

    def _update_uplift_controller(self, *, step: int) -> dict[str, Any]:
        stats = self._uplift_bin_statistics()
        eligible = [row for row in stats if bool(row["eligible"])]
        eligible.sort(
            key=lambda row: (
                min(
                    float(row["sim_gain_probability"]),
                    float(row["token_gain_probability"]),
                ),
                float(row["sim_uplift_lcb"]),
                float(row["token_uplift_lcb"]),
                -int(row["length_bin"]),
            ),
            reverse=True,
        )
        selected = eligible[:1]
        self.frontier_slots = len(selected)
        report = {
            "step": int(step),
            "intervention_slots": self.frontier_slots,
            "reserved_amr_slots": 1,
            "total_intervention_budget": 2,
            "intervention_bins": [
                int(row["length_bin"]) for row in selected
            ],
            "eligible_intervention_bins": [
                int(row["length_bin"]) for row in eligible
            ],
            "decision": (
                "deploy_positive_uniform_relative_uplift"
                if selected
                else "uniform_only_no_conservative_uplift"
            ),
            "bins": stats,
        }
        self.progressive_last_report = json.loads(json.dumps(report))
        return report

    def _moving_anchor_bin_statistics(self) -> list[dict[str, Any]]:
        """Measure reference-side readiness and all-role diagnostics.

        Only natural Uniform/reference rows vote on Main movement.  This keeps
        the persistent directed slot from increasing its own sample count,
        narrowing its own LCB, and then using that artificial confidence as a
        reason to remain selected.  Main/Probe outcomes are still reported so
        their realized training efficiency can be audited separately.
        """

        reference_by_bin: list[list[dict[str, Any]]] = [[] for _ in range(5)]
        main_by_bin: list[list[dict[str, Any]]] = [[] for _ in range(5)]
        probe_by_bin: list[list[dict[str, Any]]] = [[] for _ in range(5)]
        all_by_bin: list[list[dict[str, Any]]] = [[] for _ in range(5)]
        for observation in self.progressive_history:
            length_bin = int(observation["length_bin"])
            all_by_bin[length_bin].append(observation)
            role = str(observation.get("frontier_role", ""))
            if self._is_moving_reference_role(role):
                reference_by_bin[length_bin].append(observation)
            elif role == "moving_frontier_main":
                main_by_bin[length_bin].append(observation)
            elif role == "moving_frontier_probe":
                probe_by_bin[length_bin].append(observation)

        def efficiency_values(
            observations: Sequence[Mapping[str, Any]],
        ) -> tuple[list[float], list[float], list[float]]:
            joint_values: list[float] = []
            sim_values: list[float] = []
            token_values: list[float] = []
            for observation in observations:
                numerator = self._frontier_signal_numerator(observation)
                sim_cost = max(
                    1.0, float(observation.get("simulator_actions", 0.0))
                )
                token_cost = max(
                    1.0, float(observation.get("sampled_tokens", 0.0))
                )
                sim_efficiency = numerator / sim_cost
                token_efficiency = numerator / token_cost
                sim_values.append(sim_efficiency)
                token_values.append(token_efficiency)
                joint_values.append(
                    math.sqrt(sim_efficiency * token_efficiency)
                )
            return joint_values, sim_values, token_values

        rows: list[dict[str, Any]] = []
        for length_bin, observations in enumerate(reference_by_bin):
            counts = [0] * 5
            for observation in observations:
                counts[int(observation["success_count"])] += 1
            joint_values, sim_values, token_values = efficiency_values(
                observations
            )
            main_joint_values, _, _ = efficiency_values(
                main_by_bin[length_bin]
            )
            probe_joint_values, _, _ = efficiency_values(
                probe_by_bin[length_bin]
            )
            joint_lcb, joint_ucb = self._bootstrap_interval(
                joint_values, rng=self.frontier_rng
            )
            metrics = outcome_metrics(counts)
            group_count = len(observations)
            mixed_count = sum(counts[1:4])
            all_counts = [0] * 5
            for observation in all_by_bin[length_bin]:
                all_counts[int(observation["success_count"])] += 1
            coverage_ready = group_count >= self.constrained_min_groups
            signal_ready = bool(
                coverage_ready
                and mixed_count >= self.constrained_min_mixed_groups
            )
            rows.append(
                {
                    "length_bin": length_bin,
                    "name": LENGTH_BIN_NAMES[length_bin],
                    "counts": counts,
                    **metrics,
                    "reference_group_count": group_count,
                    "reference_mixed_group_count": mixed_count,
                    "recent_group_count": group_count,
                    "mixed_group_count": mixed_count,
                    "coverage_ready": coverage_ready,
                    "evidence_ready": signal_ready,
                    "all_role_counts": all_counts,
                    "all_role_group_count": len(all_by_bin[length_bin]),
                    "directed_group_count": (
                        len(all_by_bin[length_bin]) - group_count
                    ),
                    "main_group_count": len(main_joint_values),
                    "probe_group_count": len(probe_joint_values),
                    "main_joint_efficiency_mean": sum(main_joint_values)
                    / max(1, len(main_joint_values)),
                    "probe_joint_efficiency_mean": sum(probe_joint_values)
                    / max(1, len(probe_joint_values)),
                    "joint_efficiency_mean": sum(joint_values)
                    / max(1, group_count),
                    "joint_efficiency_lcb": joint_lcb,
                    "joint_efficiency_ucb": joint_ucb,
                    "sim_efficiency_mean": sum(sim_values)
                    / max(1, group_count),
                    "token_efficiency_mean": sum(token_values)
                    / max(1, group_count),
                    # Kept for paired bootstrap readiness of the adjacent
                    # harder bucket; this private field is removed from logs.
                    "_joint_values": joint_values,
                    "_main_joint_values": main_joint_values,
                    "_probe_joint_values": probe_joint_values,
                }
            )
        return rows

    def _update_marginal_moving_controller(self, *, step: int) -> dict[str, Any]:
        """Allocate zero to two directed slots from conservative uplift.

        The legacy V15/V16 path compares randomized trial rows with natural
        Uniform rows from the same raw-GT stratum.  The opt-in fast-acquisition
        path instead evaluates the intervention that is actually being made:
        spending one slot on a selected stratum rather than on the displaced
        Uniform mixture.  It gives cold candidates a precommitted fixed-G4 UCB
        exploration lease, uses LCB for persistent deployment, and treats
        conclusive delayed-reference harm as a veto.  No current rollout
        outcome can decide whether that rollout enters actor loss.
        """

        current = int(self.frontier_level if self.frontier_level is not None else 1)
        candidates = [current]
        if current < 4:
            candidates.append(current + 1)
        if self.moving_residual_flow_gate and self.residual_flow_signal is not None:
            residual_bins = [
                row
                for row in self.residual_flow_signal.get("bins", [])
                if int(row.get("edge_count", 0)) > 0
            ]
            residual_bins.sort(
                key=lambda row: (
                    float(row.get("residual_priority", 0.0)),
                    int(row.get("length_bin", -1)),
                ),
                reverse=True,
            )
            ranked = [
                int(row["length_bin"])
                for row in residual_bins
                if float(row.get("residual_priority", 0.0)) > 0.0
            ]
            if ranked:
                candidates = ranked[:2]
        history = list(self.progressive_history)
        reference_by_bin = {length_bin: [] for length_bin in candidates}
        trial_by_bin = {length_bin: [] for length_bin in candidates}
        all_reference = []
        for observation in history:
            length_bin = int(observation["length_bin"])
            role = str(observation.get("frontier_role", ""))
            if self._is_moving_reference_role(role):
                all_reference.append(observation)
            if length_bin not in reference_by_bin:
                continue
            if role == "moving_frontier_trial" or (
                self.moving_optimistic_lease
                and role == "moving_frontier_marginal"
            ):
                trial_by_bin[length_bin].append(observation)
            elif self._is_moving_reference_role(role):
                reference_by_bin[length_bin].append(observation)

        def values(rows: Sequence[Mapping[str, Any]], cost: str) -> list[float]:
            return [
                self._frontier_signal_numerator(row)
                / max(1.0, float(row.get(cost, 0.0)))
                for row in rows
            ]

        def delayed_reference_values(
            length_bin: int, role: str, cost: str
        ) -> list[float]:
            """Reference K improvement after an arm, per arm cost.

            The outcome is deliberately measured on later natural Uniform
            groups rather than on the selected batch itself.  A preceding
            reference window removes the bucket's local capability level.
            Trial and control rows are compared within the same bucket and
            rolling policy window.
            """

            output = []
            horizon = self.controller_period
            for arm in history:
                if int(arm["length_bin"]) != int(length_bin):
                    continue
                arm_role = str(arm.get("frontier_role", ""))
                if role == "trial" and arm_role not in (
                    {"moving_frontier_trial", "moving_frontier_marginal"}
                    if self.moving_optimistic_lease
                    else {"moving_frontier_trial"}
                ):
                    continue
                if role == "control" and not self._is_moving_reference_role(arm_role):
                    continue
                arm_step = int(arm.get("step", -1))
                before = [
                    row
                    for row in history
                    if int(row["length_bin"]) == int(length_bin)
                    and self._is_moving_reference_role(row.get("frontier_role", ""))
                    and arm_step - horizon <= int(row.get("step", -1)) < arm_step
                ]
                after = [
                    row
                    for row in history
                    if int(row["length_bin"]) == int(length_bin)
                    and self._is_moving_reference_role(row.get("frontier_role", ""))
                    and arm_step < int(row.get("step", -1)) <= arm_step + horizon
                ]
                if not before or not after:
                    continue
                before_success = sum(float(row["success_count"]) / 4.0 for row in before) / len(before)
                after_success = sum(float(row["success_count"]) / 4.0 for row in after) / len(after)
                output.append(
                    (after_success - before_success)
                    / max(1.0, float(arm.get(cost, 0.0)))
                )
            return output

        rows = []
        eligible = []
        optimistic = []
        under_evidenced = []
        for length_bin in candidates:
            reference = reference_by_bin[length_bin]
            trials = trial_by_bin[length_bin]
            # A selected length stratum displaces an ordinary Uniform draw,
            # not a counterfactual draw from that same stratum.  Conditioning
            # both arms on the stratum makes the immediate contrast zero in
            # expectation and was the reason V16 almost never opened a slot.
            marginal_reference = (
                all_reference
                if self.moving_optimistic_lease
                else reference
            )
            trial_mixed = sum(
                0 < int(row.get("success_count", 0)) < 4 for row in trials
            )
            sim_lcb, sim_ucb, sim_probability = self._bootstrap_uplift(
                values(trials, "simulator_actions"),
                values(marginal_reference, "simulator_actions"),
            )
            token_lcb, token_ucb, token_probability = self._bootstrap_uplift(
                values(trials, "sampled_tokens"),
                values(marginal_reference, "sampled_tokens"),
            )
            delayed_trial_sim = delayed_reference_values(
                length_bin, "trial", "simulator_actions"
            )
            delayed_control_sim = delayed_reference_values(
                length_bin, "control", "simulator_actions"
            )
            delayed_trial_token = delayed_reference_values(
                length_bin, "trial", "sampled_tokens"
            )
            delayed_control_token = delayed_reference_values(
                length_bin, "control", "sampled_tokens"
            )
            delayed_sim_lcb, delayed_sim_ucb, delayed_sim_probability = self._bootstrap_uplift(
                delayed_trial_sim, delayed_control_sim
            )
            delayed_token_lcb, delayed_token_ucb, delayed_token_probability = self._bootstrap_uplift(
                delayed_trial_token, delayed_control_token
            )
            evidence_ready = bool(
                len(trials) >= self.constrained_min_groups
                and len(reference) >= self.constrained_min_groups
                and trial_mixed >= self.constrained_min_mixed_groups
            )
            delayed_evidence_ready = bool(
                len(delayed_trial_sim) >= self.constrained_min_groups
                and len(delayed_control_sim) >= self.constrained_min_groups
            )
            delayed_harm_veto = bool(
                delayed_evidence_ready
                and (
                    delayed_sim_ucb < 0.0
                    or delayed_token_ucb < 0.0
                )
            )
            if self.moving_optimistic_lease:
                positive = bool(
                    evidence_ready
                    and sim_lcb > 0.0
                    and token_lcb >= 0.0
                    and not delayed_harm_veto
                )
                optimistic_candidate = bool(
                    not delayed_harm_veto
                    and (
                        not evidence_ready
                        or (sim_ucb > 0.0 and token_ucb >= 0.0)
                    )
                )
            else:
                positive = bool(
                    evidence_ready
                    and delayed_evidence_ready
                    and sim_lcb > 0.0
                    and token_lcb >= 0.0
                    and delayed_sim_lcb > 0.0
                    and delayed_token_lcb >= 0.0
                )
                optimistic_candidate = False
            row = {
                "length_bin": length_bin,
                "name": LENGTH_BIN_NAMES[length_bin],
                # Compatibility diagnostics consumed by the common trainer.
                # They never vote in the marginal gate.
                "reference_group_count": len(reference),
                "main_group_count": 0,
                "probe_group_count": 0,
                "joint_efficiency_mean": sum(
                    math.sqrt(max(0.0, sim_value * token_value))
                    for sim_value, token_value in zip(
                        values(reference, "simulator_actions"),
                        values(reference, "sampled_tokens"),
                    )
                ) / max(1, len(reference)),
                "main_joint_efficiency_mean": 0.0,
                "probe_joint_efficiency_mean": 0.0,
                "trial_groups": len(trials),
                "trial_mixed_groups": trial_mixed,
                "same_bin_reference_groups": len(reference),
                "marginal_reference_groups": len(marginal_reference),
                "marginal_reference_scope": (
                    "displaced_uniform_mixture"
                    if self.moving_optimistic_lease
                    else "same_length_bin_uniform"
                ),
                "evidence_ready": evidence_ready,
                "delayed_reference_evidence_ready": delayed_evidence_ready,
                "sim_uplift_lcb": sim_lcb,
                "sim_uplift_ucb": sim_ucb,
                "sim_gain_probability": sim_probability,
                "token_uplift_lcb": token_lcb,
                "token_uplift_ucb": token_ucb,
                "token_gain_probability": token_probability,
                "delayed_trial_groups": len(delayed_trial_sim),
                "delayed_control_groups": len(delayed_control_sim),
                "delayed_sim_uplift_lcb": delayed_sim_lcb,
                "delayed_sim_uplift_ucb": delayed_sim_ucb,
                "delayed_sim_gain_probability": delayed_sim_probability,
                "delayed_token_uplift_lcb": delayed_token_lcb,
                "delayed_token_uplift_ucb": delayed_token_ucb,
                "delayed_token_gain_probability": delayed_token_probability,
                "delayed_harm_veto": delayed_harm_veto,
                "optimistic": optimistic_candidate,
                "eligible": positive,
            }
            rows.append(row)
            if positive:
                eligible.append(row)
            elif (
                not evidence_ready
                if self.moving_optimistic_lease
                else (not evidence_ready or not delayed_evidence_ready)
            ):
                under_evidenced.append(length_bin)
            if optimistic_candidate and not positive:
                optimistic.append(row)

        eligible.sort(
            key=lambda row: (
                min(float(row["sim_uplift_lcb"]), float(row["token_uplift_lcb"])),
                -int(row["length_bin"]),
            ),
            reverse=True,
        )
        intervention_bins = [
            int(row["length_bin"]) for row in eligible[: self.max_frontier_slots]
        ]
        remaining = [value for value in candidates if value not in intervention_bins]
        if self.moving_optimistic_lease:
            # Cold candidates receive one complete controller-window lease,
            # up to the two-slot intervention budget.  Mature but uncertain
            # arms keep a lease only while their multi-resource UCB remains
            # positive.  Thus 6U+2 can persist while both arms remain
            # promising, without forcing two low-value slots forever.
            remaining_capacity = self.max_frontier_slots - len(intervention_bins)
            cold = [
                value
                for value in candidates
                if value in under_evidenced and value in remaining
            ]
            if cold:
                trial_bins = cold[:remaining_capacity]
            else:
                optimistic.sort(
                    key=lambda row: (
                        min(
                            float(row["sim_uplift_ucb"]),
                            float(row["token_uplift_ucb"]),
                        ),
                        -int(row["length_bin"]),
                    ),
                    reverse=True,
                )
                trial_bins = [
                    int(row["length_bin"])
                    for row in optimistic
                    if int(row["length_bin"]) in remaining
                ][:remaining_capacity]
        elif under_evidenced:
            trial_bins = [under_evidenced[int(step) % len(under_evidenced)]]
        elif remaining and int(step) % self.controller_period == 0:
            trial_bins = [remaining[(int(step) // self.controller_period) % len(remaining)]]
        else:
            trial_bins = []
        self.frontier_slots = (
            len(intervention_bins) + len(trial_bins)
            if self.moving_optimistic_lease
            else len(intervention_bins)
        )
        report = {
            "step": int(step),
            "marginal_gate": True,
            "residual_flow_gate": bool(self.moving_residual_flow_gate),
            "optimistic_lease": bool(self.moving_optimistic_lease),
            "candidate_bins": list(candidates),
            "frontier_level": current,
            "frontier_name": LENGTH_BIN_NAMES[current],
            "probe_bin": min(4, current + 1),
            "probe_name": LENGTH_BIN_NAMES[min(4, current + 1)],
            "probe_enabled": min(4, current + 1) in intervention_bins,
            "challenger_probability": 0.0,
            "challenger_efficiency_ratio": 0.0,
            "probe_realized_probability": 0.0,
            "probe_realized_efficiency_ratio": 0.0,
            "probe_realized_safe": bool(
                min(4, current + 1) in intervention_bins
            ),
            "intervention_bins": intervention_bins,
            "trial_bins": trial_bins,
            "under_evidenced_bins": under_evidenced,
            "frontier_slots": self.frontier_slots,
            "missing_evidence_is_safe": False,
            "decision": (
                "deploy_positive_displaced_uniform_uplift"
                if intervention_bins and self.moving_optimistic_lease
                else "deploy_same_bin_positive_multi_cost_uplift"
                if intervention_bins
                else "optimistic_fixed_g4_acquisition_lease"
                if trial_bins and self.moving_optimistic_lease
                else "uniform_with_randomized_evidence_trial"
                if trial_bins
                else "uniform_only_no_positive_marginal_uplift"
            ),
            "controller_move": "none",
            "bins": rows,
        }
        self.progressive_last_report = json.loads(json.dumps(report))
        return report

    def _update_moving_anchor_controller(self, *, step: int) -> dict[str, Any]:
        """Track an adjacent learnable boundary without self-voting.

        Main never disappears. Promotion requires two independent facts from
        reference-distribution rows: the current bucket has matured and the
        immediately harder bucket is already learnable.  Collapse uses a
        separate rollback counter and the configured, longer hysteresis.  A
        distant high-energy bucket can therefore neither skip an intermediate
        capability nor pull Main toward itself through directed observations.
        """

        step = int(step)
        if self.moving_marginal_gate:
            return self._update_marginal_moving_controller(step=step)
        stats = self._moving_anchor_bin_statistics()
        current = int(self.frontier_level if self.frontier_level is not None else 1)

        def transition_evidence(main_bin: int) -> dict[str, Any]:
            main = stats[int(main_bin)]
            next_bin = int(main_bin) + 1
            current_mature = bool(
                main["coverage_ready"]
                and float(main["R"]) >= self.progressive_hard_slot_r_high
                and float(main["q3"]) + float(main["q4"])
                >= float(main["q0"])
                + float(main["q1"])
                + self.progressive_hard_slot_tail_margin
            )
            if next_bin >= 5:
                return {
                    "next_bin": 4,
                    "current_mature": current_mature,
                    "next_basic_learnable": False,
                    "next_learnable": False,
                    "next_failure_rate": 0.0,
                    "next_mixed_rate": 0.0,
                    "readiness_probability": 0.0,
                    "efficiency_ratio": 0.0,
                    "challenger_evidence_ready": False,
                    "challenger_probability": 0.0,
                    "challenger_efficiency_ratio": 0.0,
                    "challenger_dominates": False,
                    "probe_realized_evidence_ready": False,
                    "probe_realized_probability": 0.0,
                    "probe_realized_efficiency_ratio": 0.0,
                    "probe_realized_safe": True,
                }
            next_row = stats[next_bin]
            readiness_probability = 0.0
            efficiency_ratio = 0.0
            if bool(main["coverage_ready"]) and bool(
                next_row["evidence_ready"]
            ):
                readiness_probability = (
                    self._bootstrap_probability_at_least_ratio(
                        next_row["_joint_values"],
                        main["_joint_values"],
                        self.progressive_probe_ratio,
                        rng=self.frontier_rng,
                    )
                )
                main_mean = float(main["joint_efficiency_mean"])
                next_mean = float(next_row["joint_efficiency_mean"])
                efficiency_ratio = (
                    next_mean / main_mean
                    if main_mean > 0.0
                    else float(next_mean > 0.0)
                )
            next_failure_rate = float(next_row["q0"])
            next_mixed_rate = (
                float(next_row["q1"])
                + float(next_row["q2"])
                + float(next_row["q3"])
            )
            min_mixed_rate = (
                self.constrained_min_mixed_groups
                / float(self.constrained_min_groups)
            )
            next_basic_learnable = bool(
                next_row["evidence_ready"]
                and next_failure_rate
                <= 1.0 - self.progressive_hard_slot_r_low
                and next_mixed_rate >= min_mixed_rate
            )
            next_learnable = bool(
                next_basic_learnable
                and readiness_probability
                >= self.progressive_probe_probability
                and efficiency_ratio >= self.progressive_probe_ratio
            )

            challenger_evidence_ready = False
            challenger_probability = 0.0
            challenger_efficiency_ratio = 0.0
            challenger_dominates = False
            probe_realized_evidence_ready = False
            probe_realized_probability = 0.0
            probe_realized_efficiency_ratio = 0.0
            probe_realized_safe = True
            if self.moving_challenger_gate:
                main_values = main["_main_joint_values"]
                probe_values = next_row["_probe_joint_values"]
                reference_values = next_row["_joint_values"]
                challenger_evidence_ready = bool(
                    len(main_values) >= self.constrained_min_groups
                    and len(probe_values) >= self.constrained_min_groups
                )
                if challenger_evidence_ready:
                    challenger_probability = (
                        self._bootstrap_probability_at_least_ratio(
                            probe_values,
                            main_values,
                            1.0,
                            rng=self.frontier_rng,
                        )
                    )
                    main_role_mean = sum(main_values) / len(main_values)
                    probe_role_mean = sum(probe_values) / len(probe_values)
                    challenger_efficiency_ratio = (
                        probe_role_mean / main_role_mean
                        if main_role_mean > 0.0
                        else float(probe_role_mean > 0.0)
                    )
                    challenger_dominates = bool(
                        challenger_probability
                        >= self.progressive_probe_probability
                        and challenger_efficiency_ratio >= 1.0
                    )
                probe_realized_evidence_ready = bool(
                    len(probe_values) >= self.constrained_min_groups
                    and len(reference_values) >= self.constrained_min_groups
                )
                if probe_realized_evidence_ready:
                    probe_realized_probability = (
                        self._bootstrap_probability_at_least_ratio(
                            probe_values,
                            reference_values,
                            self.progressive_probe_ratio,
                            rng=self.frontier_rng,
                        )
                    )
                    reference_mean = sum(reference_values) / len(
                        reference_values
                    )
                    probe_mean = sum(probe_values) / len(probe_values)
                    probe_realized_efficiency_ratio = (
                        probe_mean / reference_mean
                        if reference_mean > 0.0
                        else float(probe_mean > 0.0)
                    )
                    probe_realized_safe = bool(
                        probe_realized_probability
                        >= self.progressive_probe_probability
                        and probe_realized_efficiency_ratio
                        >= self.progressive_probe_ratio
                    )
            return {
                "next_bin": next_bin,
                "current_mature": current_mature,
                "next_basic_learnable": next_basic_learnable,
                "next_learnable": next_learnable,
                "next_failure_rate": next_failure_rate,
                "next_mixed_rate": next_mixed_rate,
                "readiness_probability": readiness_probability,
                "efficiency_ratio": efficiency_ratio,
                "challenger_evidence_ready": challenger_evidence_ready,
                "challenger_probability": challenger_probability,
                "challenger_efficiency_ratio": (
                    challenger_efficiency_ratio
                ),
                "challenger_dominates": challenger_dominates,
                "probe_realized_evidence_ready": (
                    probe_realized_evidence_ready
                ),
                "probe_realized_probability": (
                    probe_realized_probability
                ),
                "probe_realized_efficiency_ratio": (
                    probe_realized_efficiency_ratio
                ),
                "probe_realized_safe": probe_realized_safe,
            }

        transition = transition_evidence(current)
        consolidation_risk = min(
            1.0,
            max(
                0.0,
                float(
                    self.consolidation_signal_state.get(
                        "learned_regression_probability", 0.0
                    )
                ),
            ),
        )
        retained_fraction = 1.0 - consolidation_risk
        support_probability = max(
            float(transition["readiness_probability"]),
            float(transition["challenger_probability"]),
        )
        support_efficiency = max(
            float(transition["efficiency_ratio"]),
            float(transition["challenger_efficiency_ratio"]),
        )
        adjusted_probe_probability = support_probability * retained_fraction
        adjusted_probe_efficiency = support_efficiency * retained_fraction
        consolidation_allows_probe = bool(
            adjusted_probe_probability >= self.progressive_probe_probability
            and adjusted_probe_efficiency >= self.progressive_probe_ratio
        )
        challenger_transition = bool(
            transition["next_basic_learnable"]
            and transition["challenger_dominates"]
        )
        promotion_signal = bool(
            current < 4
            and (
                transition["current_mature"]
                or transition["challenger_dominates"]
            )
            and (transition["next_learnable"] or challenger_transition)
            and transition["probe_realized_safe"]
            and consolidation_allows_probe
        )
        self.promotion_counter = (
            self.promotion_counter + 1 if promotion_signal else 0
        )
        self.promotion_probe_bin = (
            int(transition["next_bin"]) if promotion_signal else None
        )

        rollback_probability = 1.0
        rollback_signal = False
        if current > 0:
            main = stats[current]
            previous = stats[current - 1]
            current_collapse = bool(
                main["coverage_ready"]
                and float(main["q0"])
                > 1.0 - self.progressive_hard_slot_r_low
            )
            if current_collapse and bool(previous["evidence_ready"]):
                rollback_probability = (
                    self._bootstrap_probability_at_least_ratio(
                        main["_joint_values"],
                        previous["_joint_values"],
                        self.progressive_rollback_ratio,
                        rng=self.frontier_rng,
                    )
                )
                rollback_signal = bool(
                    rollback_probability
                    < self.progressive_rollback_probability
                )
        self.rollback_counter = (
            self.rollback_counter + 1 if rollback_signal else 0
        )
        if not consolidation_allows_probe:
            self.promotion_counter = 0
            self.promotion_probe_bin = None

        moved = "none"
        if step >= self.cooldown_until:
            if (
                current < 4
                and self.promotion_counter
                >= self.progressive_promotion_windows
            ):
                current += 1
                self.frontier_level = current
                moved = "promote_one_bin"
                self.promotion_counter = 0
                self.promotion_probe_bin = None
                self.rollback_counter = 0
                self.cooldown_until = step + self.progressive_cooldown_steps
                transition = transition_evidence(current)
            elif (
                current > 0
                and self.rollback_counter
                >= self.progressive_rollback_windows
            ):
                current -= 1
                self.frontier_level = current
                moved = "rollback_one_bin"
                self.promotion_counter = 0
                self.promotion_probe_bin = None
                self.rollback_counter = 0
                self.cooldown_until = step + self.progressive_cooldown_steps
                transition = transition_evidence(current)

        if self.moving_challenger_gate and moved != "none":
            support_probability = max(
                float(transition["readiness_probability"]),
                float(transition["challenger_probability"]),
            )
            support_efficiency = max(
                float(transition["efficiency_ratio"]),
                float(transition["challenger_efficiency_ratio"]),
            )
            adjusted_probe_probability = (
                support_probability * retained_fraction
            )
            adjusted_probe_efficiency = (
                support_efficiency * retained_fraction
            )
            consolidation_allows_probe = bool(
                adjusted_probe_probability
                >= self.progressive_probe_probability
                and adjusted_probe_efficiency
                >= self.progressive_probe_ratio
            )
        probe_supported = bool(
            transition["next_learnable"]
            or (
                transition["next_basic_learnable"]
                and transition["challenger_dominates"]
            )
        )
        probe_enabled = bool(
            current < 4
            and probe_supported
            and transition["probe_realized_safe"]
            and consolidation_allows_probe
        )
        self.frontier_slots = 2 if probe_enabled else 1
        public_stats = [
            {
                key: value
                for key, value in row.items()
                if not key.startswith("_")
            }
            for row in stats
        ]
        report = {
            "step": step,
            "frontier_level": current,
            "frontier_name": LENGTH_BIN_NAMES[current],
            "transition_bin": int(transition["next_bin"]),
            "transition_name": LENGTH_BIN_NAMES[int(transition["next_bin"])],
            "current_mature": bool(transition["current_mature"]),
            "next_basic_learnable": bool(
                transition["next_basic_learnable"]
            ),
            "next_learnable": bool(transition["next_learnable"]),
            "next_failure_rate": float(transition["next_failure_rate"]),
            "next_mixed_rate": float(transition["next_mixed_rate"]),
            "probe_bin": int(transition["next_bin"]),
            "probe_name": LENGTH_BIN_NAMES[int(transition["next_bin"])],
            "probe_enabled": probe_enabled,
            "probe_probability": float(
                transition["readiness_probability"]
            ),
            "probe_efficiency_ratio": float(
                transition["efficiency_ratio"]
            ),
            "challenger_evidence_ready": bool(
                transition["challenger_evidence_ready"]
            ),
            "challenger_probability": float(
                transition["challenger_probability"]
            ),
            "challenger_efficiency_ratio": float(
                transition["challenger_efficiency_ratio"]
            ),
            "challenger_dominates": bool(
                transition["challenger_dominates"]
            ),
            "probe_realized_evidence_ready": bool(
                transition["probe_realized_evidence_ready"]
            ),
            "probe_realized_probability": float(
                transition["probe_realized_probability"]
            ),
            "probe_realized_efficiency_ratio": float(
                transition["probe_realized_efficiency_ratio"]
            ),
            "probe_realized_safe": bool(
                transition["probe_realized_safe"]
            ),
            "frontier_signal": (
                "task_plus_structural"
                if self.moving_structural_signal
                else "task_primary"
                if self.moving_task_primary_signal
                else "legacy_e_expand"
            ),
            "frontier_slots": self.frontier_slots,
            "decision": (
                "persistent_main_plus_supported_harder_probe"
                if probe_enabled
                else "persistent_main_uniform_fallback"
            ),
            "controller_move": moved,
            "promotion_target": self.promotion_probe_bin,
            "promotion_counter": self.promotion_counter,
            "rollback_signal": rollback_signal,
            "rollback_probability": rollback_probability,
            "rollback_counter": self.rollback_counter,
            "cooldown_until": self.cooldown_until,
            "learned_regression_probability": consolidation_risk,
            "adjusted_probe_probability": adjusted_probe_probability,
            "adjusted_probe_efficiency_ratio": adjusted_probe_efficiency,
            "consolidation_allows_probe": consolidation_allows_probe,
            "consolidation_signal": dict(self.consolidation_signal_state),
            "role_efficiency": self._progressive_role_efficiency(),
            "bins": public_stats,
        }
        self.progressive_last_report = json.loads(json.dumps(report))
        return report

    def _update_pac_controller(self, *, step: int) -> dict[str, Any]:
        """Select one acquisition bin and one behavioral-regression bin.

        Main progress is conservative (bootstrap LCB) and cost-aware.  The
        regression/completion slot is intentionally different: it targets the
        observed oracle-success/task-failure gap, with B0/B1 as the deterministic
        cold-start prior supported by the full-1839 error analysis.
        """

        stats = self._progressive_bin_statistics()
        progress_evidence = [
            row for row in stats if bool(row["evidence_ready"])
        ]
        regression_evidence = [
            row
            for row in stats
            if int(row["recent_group_count"])
            >= self.progressive_min_groups
        ]
        if progress_evidence:
            progress_bin = int(
                max(
                    progress_evidence,
                    key=lambda row: (
                        float(row["cost_aware_progress_lcb"]),
                        float(row["mean_cost_aware_progress"]),
                        -int(row["length_bin"]),
                    ),
                )["length_bin"]
            )
        else:
            progress_bin = 2

        if regression_evidence:
            regression_bin = int(
                max(
                    regression_evidence,
                    key=lambda row: (
                        float(row["completion_failure_rate"]),
                        int(row["length_bin"] in {0, 1}),
                        -int(row["length_bin"]),
                    ),
                )["length_bin"]
            )
        else:
            regression_bin = 0

        if progress_evidence and regression_evidence:
            reason = "observed_cost_and_completion_evidence"
        elif progress_evidence:
            reason = "observed_cost_with_B0_completion_prior"
        elif regression_evidence:
            reason = "B2_progress_prior_with_observed_completion_evidence"
        else:
            reason = "cold_start_B2_progress_B0_completion_prior"
        report = {
            "step": int(step),
            "frontier_level": progress_bin,
            "frontier_name": LENGTH_BIN_NAMES[progress_bin],
            "probe_bin": regression_bin,
            "probe_name": LENGTH_BIN_NAMES[regression_bin],
            "probe_reason": reason,
            "progress_bin": progress_bin,
            "regression_bin": regression_bin,
            "progress_evidence_bins": [
                int(row["length_bin"]) for row in progress_evidence
            ],
            "regression_evidence_bins": [
                int(row["length_bin"]) for row in regression_evidence
            ],
            "frontier_slots": 2,
            "role_efficiency": self._progressive_role_efficiency(),
            "bins": stats,
        }
        self.frontier_level = progress_bin
        self.progressive_last_report = json.loads(json.dumps(report))
        return report

    @staticmethod
    def _progressive_candidate_ready(
        candidate: Mapping[str, Any],
        reference: Mapping[str, Any],
    ) -> bool:
        return bool(
            candidate["evidence_ready"]
            and reference["evidence_ready"]
            and float(candidate["progress_ucb"])
            >= float(reference["progress_lcb"])
        )

    def _initialize_progressive_level(
        self, stats: Sequence[Mapping[str, Any]]
    ) -> tuple[int, list[int]]:
        evidence_bins = [
            row for row in stats if bool(row["evidence_ready"])
        ]
        if not evidence_bins:
            # This is reachable only during a very short fresh warmup. Pick
            # the most observed bin, breaking ties toward the harder bin.
            level = max(
                range(5),
                key=lambda length_bin: (
                    int(stats[length_bin]["recent_group_count"]),
                    length_bin,
                ),
            )
            return int(level), []
        max_lcb = max(float(row["progress_lcb"]) for row in evidence_bins)
        learnable = [
            int(row["length_bin"])
            for row in evidence_bins
            if float(row["progress_ucb"]) >= max_lcb
        ]
        return max(learnable), learnable

    def _initialize_progressive31_level(
        self, stats: Sequence[Mapping[str, Any]]
    ) -> tuple[int, list[int]]:
        evidence_bins = [
            row for row in stats if bool(row["evidence_ready"])
        ]
        if not evidence_bins:
            level = max(
                range(5),
                key=lambda length_bin: (
                    int(stats[length_bin]["recent_group_count"]),
                    int(stats[length_bin]["mixed_group_count"]),
                    -length_bin,
                ),
            )
            return int(level), []
        selected = max(
            evidence_bins,
            key=lambda row: (
                float(row["e_expand_lcb"]),
                float(row["mean_e_expand"]),
                float(row["token_efficiency"]),
                -int(row["length_bin"]),
            ),
        )
        return int(selected["length_bin"]), [
            int(row["length_bin"]) for row in evidence_bins
        ]

    def _select_progressive31_probe(
        self,
        *,
        stats: Sequence[Mapping[str, Any]],
        main_bin: int,
    ) -> dict[str, Any]:
        main_bin = int(main_bin)
        if main_bin >= 4:
            return {
                "probe_bin": 3,
                "probe_reason": "upper_boundary_consolidate_previous",
                "readiness_probability": 0.0,
                "cost_ratio": 0.0,
                "probe_score": 0.0,
                "candidates": [],
            }

        expand_values = self._progressive_expand_values_by_bin()
        main_efficiency = float(stats[main_bin]["token_efficiency"])
        candidates = []
        for length_bin in range(main_bin + 1, 5):
            row = stats[length_bin]
            if not bool(row["evidence_ready"]):
                continue
            readiness_probability = (
                self._bootstrap_probability_at_least_ratio(
                    expand_values[length_bin],
                    expand_values[main_bin],
                    self.progressive_probe_ratio,
                )
            )
            candidate_efficiency = float(row["token_efficiency"])
            cost_ratio = (
                min(1.0, candidate_efficiency / main_efficiency)
                if main_efficiency > 0.0
                else 1.0
            )
            probe_score = readiness_probability * cost_ratio
            candidates.append(
                {
                    "length_bin": length_bin,
                    "name": LENGTH_BIN_NAMES[length_bin],
                    "readiness_probability": readiness_probability,
                    "token_efficiency": candidate_efficiency,
                    "cost_ratio": cost_ratio,
                    "probe_score": probe_score,
                }
            )

        if candidates:
            selected = max(
                candidates,
                key=lambda row: (
                    float(row["probe_score"]),
                    float(row["readiness_probability"]),
                    float(row["cost_ratio"]),
                    -int(row["length_bin"]),
                ),
            )
            return {
                "probe_bin": int(selected["length_bin"]),
                "probe_reason": "global_harder_probe_score",
                "readiness_probability": float(
                    selected["readiness_probability"]
                ),
                "cost_ratio": float(selected["cost_ratio"]),
                "probe_score": float(selected["probe_score"]),
                "candidates": candidates,
            }

        # Coverage remains a separate slot, but a fresh controller can still
        # lack enough harder-bin evidence to score any probe. In that case the
        # probe gathers data from the least-observed harder bucket.
        harder_bins = list(range(main_bin + 1, 5))
        probe_bin = min(
            harder_bins,
            key=lambda length_bin: (
                int(stats[length_bin]["recent_group_count"]),
                int(stats[length_bin]["mixed_group_count"]),
                length_bin,
            ),
        )
        return {
            "probe_bin": int(probe_bin),
            "probe_reason": "global_harder_probe_under_observed",
            "readiness_probability": 0.0,
            "cost_ratio": 0.0,
            "probe_score": 0.0,
            "candidates": [],
        }

    def _update_progressive31_controller(
        self, *, step: int
    ) -> dict[str, Any]:
        step = int(step)
        stats = self._progressive_bin_statistics()
        old_level = self.frontier_level
        initialized = old_level is None
        if initialized:
            self.frontier_level, evidence_bins = (
                self._initialize_progressive31_level(stats)
            )
            self.promotion_counter = 0
            self.promotion_probe_bin = None
            self.rollback_counter = 0
        else:
            evidence_bins = [
                int(row["length_bin"])
                for row in stats
                if bool(row["evidence_ready"])
            ]

        level_before_move = int(self.frontier_level)
        probe = self._select_progressive31_probe(
            stats=stats,
            main_bin=level_before_move,
        )
        probe_bin_before_move = int(probe["probe_bin"])
        transition_bin = min(4, level_before_move + 1)
        transition_safe = bool(
            level_before_move < 4
            and stats[level_before_move]["evidence_ready"]
            and stats[transition_bin]["evidence_ready"]
            and float(stats[transition_bin]["e_expand_lcb"])
            >= self.progressive_transition_lcb_ratio
            * float(stats[level_before_move]["e_expand_lcb"])
        )
        promotion_signal = bool(
            probe_bin_before_move > level_before_move
            and float(probe["readiness_probability"])
            >= self.progressive_probe_probability
            and float(probe["probe_score"])
            >= self.progressive_probe_score_threshold
            and transition_safe
        )
        if promotion_signal:
            if self.promotion_probe_bin == probe_bin_before_move:
                self.promotion_counter += 1
            else:
                self.promotion_probe_bin = probe_bin_before_move
                self.promotion_counter = 1
        else:
            self.promotion_counter = 0
            self.promotion_probe_bin = None

        rollback_probability = 1.0
        rollback_signal = False
        if level_before_move > 0:
            current = stats[level_before_move]
            previous = stats[level_before_move - 1]
            if not bool(current["evidence_ready"]):
                rollback_signal = True
                rollback_probability = 0.0
            elif bool(previous["evidence_ready"]):
                expand_values = self._progressive_expand_values_by_bin()
                rollback_probability = (
                    self._bootstrap_probability_at_least_ratio(
                        expand_values[level_before_move],
                        expand_values[level_before_move - 1],
                        self.progressive_rollback_ratio,
                    )
                )
                rollback_signal = (
                    rollback_probability
                    < self.progressive_rollback_probability
                )
        self.rollback_counter = (
            self.rollback_counter + 1 if rollback_signal else 0
        )

        moved = "none"
        if step >= self.cooldown_until:
            if (
                level_before_move < 4
                and self.promotion_counter
                >= self.progressive_promotion_windows
            ):
                self.frontier_level = level_before_move + 1
                moved = "promote_one_bin"
                self.promotion_counter = 0
                self.promotion_probe_bin = None
                self.rollback_counter = 0
                self.cooldown_until = (
                    step + self.progressive_cooldown_steps
                )
            elif (
                level_before_move > 0
                and self.rollback_counter
                >= self.progressive_rollback_windows
            ):
                self.frontier_level = level_before_move - 1
                moved = "rollback_one_bin"
                self.promotion_counter = 0
                self.promotion_probe_bin = None
                self.rollback_counter = 0
                self.cooldown_until = (
                    step + self.progressive_cooldown_steps
                )

        level = int(self.frontier_level)
        if level != level_before_move:
            probe = self._select_progressive31_probe(
                stats=stats,
                main_bin=level,
            )

        # v3.1 deliberately fixes two frontier roles. No outcome statistic is
        # allowed to steal a sixth uniform slot in this formal branch.
        self.frontier_slots = 2
        self.hard_slot_promotion_counter = 0
        self.hard_slot_rollback_counter = 0
        report = {
            "step": step,
            "initialized": initialized,
            "frontier_level_before": old_level,
            "frontier_level": level,
            "frontier_name": LENGTH_BIN_NAMES[level],
            "probe_bin": int(probe["probe_bin"]),
            "probe_name": LENGTH_BIN_NAMES[int(probe["probe_bin"])],
            "probe_reason": str(probe["probe_reason"]),
            "probe_readiness_probability": float(
                probe["readiness_probability"]
            ),
            "probe_cost_ratio": float(probe["cost_ratio"]),
            "probe_score": float(probe["probe_score"]),
            "probe_candidates": probe["candidates"],
            "evidence_bins": evidence_bins,
            "promotion_probe_bin": self.promotion_probe_bin,
            "promotion_counter": self.promotion_counter,
            "promotion_signal": promotion_signal,
            "transition_bin": transition_bin,
            "transition_safe": transition_safe,
            "rollback_probability": rollback_probability,
            "rollback_signal": rollback_signal,
            "rollback_counter": self.rollback_counter,
            "controller_move": moved,
            "cooldown_until": self.cooldown_until,
            "frontier_slots_before": 2,
            "frontier_slots": 2,
            "hard_slot_promotion_counter": 0,
            "hard_slot_rollback_counter": 0,
            "role_efficiency": self._progressive_role_efficiency(),
            "bins": stats,
        }
        self.progressive_last_report = json.loads(json.dumps(report))
        return report

    def _update_progressive_controller(self, *, step: int) -> dict[str, Any]:
        step = int(step)
        stats = self._progressive_bin_statistics()
        old_level = self.frontier_level
        initialized = old_level is None
        evidence_bins = [
            row for row in stats if bool(row["evidence_ready"])
        ]
        max_lcb = (
            max(float(row["progress_lcb"]) for row in evidence_bins)
            if evidence_bins
            else 0.0
        )
        learnable_bins = [
            int(row["length_bin"])
            for row in evidence_bins
            if float(row["progress_ucb"]) >= max_lcb
        ]

        if self.frontier_level is None:
            self.frontier_level, learnable_bins = (
                self._initialize_progressive_level(stats)
            )
            self.promotion_counter = 0
            self.rollback_counter = 0
        else:
            level = int(self.frontier_level)
            next_ready = (
                level < 4
                and self._progressive_candidate_ready(
                    stats[level + 1], stats[level]
                )
            )
            current_viable = bool(stats[level]["evidence_ready"])
            if level > 0 and current_viable and stats[level - 1][
                "evidence_ready"
            ]:
                current_viable = (
                    float(stats[level]["progress_ucb"])
                    >= float(stats[level - 1]["progress_lcb"])
                )

            self.promotion_counter = (
                self.promotion_counter + 1 if next_ready else 0
            )
            self.rollback_counter = (
                self.rollback_counter + 1
                if not current_viable
                else 0
            )
            if step >= self.cooldown_until:
                if (
                    level < 4
                    and self.promotion_counter
                    >= self.progressive_promotion_windows
                ):
                    self.frontier_level = level + 1
                    self.promotion_counter = 0
                    self.rollback_counter = 0
                    self.cooldown_until = (
                        step + self.progressive_cooldown_steps
                    )
                elif (
                    level > 0
                    and self.rollback_counter
                    >= self.progressive_rollback_windows
                ):
                    self.frontier_level = level - 1
                    self.promotion_counter = 0
                    self.rollback_counter = 0
                    self.cooldown_until = (
                        step + self.progressive_cooldown_steps
                    )

        level = int(self.frontier_level)
        if level == 0:
            probe_bin = 1
            probe_reason = "lower_boundary_probe_next"
        elif level == 4:
            probe_bin = 3
            probe_reason = "upper_boundary_consolidate_previous"
        else:
            next_row = stats[level + 1]
            if not bool(next_row["evidence_ready"]):
                probe_bin = level + 1
                probe_reason = "next_bin_under_observed"
            elif self._progressive_candidate_ready(
                next_row, stats[level]
            ):
                probe_bin = level + 1
                probe_reason = "next_bin_interval_overlaps"
            else:
                probe_bin = level - 1
                probe_reason = "next_bin_not_ready_consolidate_previous"

        window = self._aggregate_window()["aggregate"]
        raw_easy_tail = (
            level >= 3
            and float(window["R"])
            >= self.progressive_hard_slot_r_high
            and float(window["q3"]) + float(window["q4"])
            >= float(window["q0"])
            + float(window["q1"])
            + self.progressive_hard_slot_tail_margin
        )
        raw_too_hard = (
            float(window["R"]) <= self.progressive_hard_slot_r_low
            or float(window["q0"])
            >= float(window["q4"])
            + self.progressive_hard_slot_tail_margin
        )
        # A bimodal window can contain many K=0 and K=3 groups at once. That
        # is neither clean evidence to add difficulty nor clean evidence to
        # remove it, so contradictory triggers deliberately reset both
        # hysteresis counters.
        easy_tail = raw_easy_tail and not raw_too_hard
        too_hard = raw_too_hard and not raw_easy_tail
        self.hard_slot_promotion_counter = (
            self.hard_slot_promotion_counter + 1 if easy_tail else 0
        )
        self.hard_slot_rollback_counter = (
            self.hard_slot_rollback_counter + 1 if too_hard else 0
        )
        old_frontier_slots = self.frontier_slots
        if (
            self.hard_slot_promotion_counter
            >= self.progressive_hard_slot_windows
            and self.frontier_slots < self.max_frontier_slots
        ):
            self.frontier_slots += 1
            self.hard_slot_promotion_counter = 0
            self.hard_slot_rollback_counter = 0
        elif (
            self.hard_slot_rollback_counter
            >= self.progressive_hard_slot_windows
            and self.frontier_slots > self.min_frontier_slots
        ):
            self.frontier_slots -= 1
            self.hard_slot_promotion_counter = 0
            self.hard_slot_rollback_counter = 0

        report = {
            "step": step,
            "initialized": initialized,
            "frontier_level_before": old_level,
            "frontier_level": level,
            "frontier_name": LENGTH_BIN_NAMES[level],
            "probe_bin": int(probe_bin),
            "probe_name": LENGTH_BIN_NAMES[int(probe_bin)],
            "probe_reason": probe_reason,
            "learnable_bins": learnable_bins,
            "promotion_counter": self.promotion_counter,
            "rollback_counter": self.rollback_counter,
            "cooldown_until": self.cooldown_until,
            "frontier_slots_before": old_frontier_slots,
            "frontier_slots": self.frontier_slots,
            "raw_easy_tail": raw_easy_tail,
            "raw_too_hard": raw_too_hard,
            "easy_tail": easy_tail,
            "too_hard": too_hard,
            "hard_slot_promotion_counter": (
                self.hard_slot_promotion_counter
            ),
            "hard_slot_rollback_counter": (
                self.hard_slot_rollback_counter
            ),
            "bins": stats,
        }
        self.progressive_last_report = json.loads(json.dumps(report))
        return report

    def _normalize_progressive_observation(
        self,
        *,
        step: int,
        observation: Mapping[str, Any] | Sequence[Any],
    ) -> dict[str, Any]:
        if isinstance(observation, Mapping):
            length_bin = int(observation["length_bin"])
            success_count = int(
                observation.get("success_count", observation.get("K"))
            )
            if (
                self.sampling_mode
                in {
                    "progressive_v3_1",
                    "pac_v1",
                    "constrained_v4",
                    "uplift_anchor_v5",
                    "moving_anchor_v6",
                }
                and 0 < success_count < 4
                and (
                    "e_expand" not in observation
                    or "e_expand_numerator" not in observation
                )
            ):
                raise RuntimeError(
                    f"{self.sampling_mode} mixed groups require exact "
                    "e_expand and e_expand_numerator"
                )
            if (
                self.moving_structural_signal
                and 0 < success_count < 4
                and "frontier_acquisition_numerator" not in observation
            ):
                raise RuntimeError(
                    "moving structural signal requires exact "
                    "frontier_acquisition_numerator"
                )
            values = {
                name: float(observation.get(name, 0.0))
                for name in (
                    "g_all",
                    "g_acq",
                    "e_expand",
                    "e_expand_numerator",
                    "task_expand_numerator",
                    "structural_expand_numerator",
                    "frontier_acquisition_numerator",
                    "actor_tokens",
                    "sampled_tokens",
                    "simulator_actions",
                    "reward_std",
                    "oracle_success_count",
                    "completion_failure_count",
                )
            }
            values["cost_aware_progress"] = float(
                observation.get(
                    "cost_aware_progress",
                    values["e_expand_numerator"]
                    / max(1.0, values["simulator_actions"]),
                )
            )
            episode_id = int(observation.get("episode_id", -1))
            frontier_role = str(
                observation.get("frontier_role", "unknown")
            )
        else:
            if len(observation) != 2:
                raise ValueError(
                    "tuple progressive observations must be (bin, K)"
                )
            length_bin = int(observation[0])
            success_count = int(observation[1])
            values = {
                "g_all": 0.0,
                "g_acq": 0.0,
                "e_expand": 0.0,
                "e_expand_numerator": 0.0,
                "task_expand_numerator": 0.0,
                "structural_expand_numerator": 0.0,
                "frontier_acquisition_numerator": 0.0,
                "actor_tokens": 0.0,
                "sampled_tokens": 0.0,
                "simulator_actions": 0.0,
                "reward_std": 0.0,
                "oracle_success_count": 0.0,
                "completion_failure_count": 0.0,
                "cost_aware_progress": 0.0,
            }
            episode_id = -1
            frontier_role = "unknown"
        if not 0 <= length_bin < 5 or not 0 <= success_count <= 4:
            raise ValueError(
                f"invalid progressive observation: "
                f"bin={length_bin}, K={success_count}"
            )
        if any(not math.isfinite(value) or value < 0.0 for value in values.values()):
            raise ValueError(
                f"progressive diagnostic values must be finite/nonnegative: "
                f"{values}"
            )
        if success_count in {0, 4} and (
            values["e_expand"] != 0.0
            or values["e_expand_numerator"] != 0.0
            or values["task_expand_numerator"] != 0.0
            or values["structural_expand_numerator"] != 0.0
            or values["frontier_acquisition_numerator"] != 0.0
        ):
            raise RuntimeError(
                "non-mixed groups must have zero expansion signal: "
                f"K={success_count}, values={values}"
            )
        return {
            "step": int(step),
            "episode_id": episode_id,
            "frontier_role": frontier_role,
            "length_bin": length_bin,
            "success_count": success_count,
            "progress_score": progressive_group_score(success_count),
            **values,
        }

    def initialize_progressive_state(
        self,
        *,
        step: int,
        observations: Sequence[Mapping[str, Any]],
    ) -> dict[str, Any]:
        if self.sampling_mode not in {
            "progressive_v3",
            "progressive_v3_1",
        }:
            raise RuntimeError(
                "progressive state requires a progressive sampling mode"
            )
        if self.progressive_history:
            raise RuntimeError("progressive history is already initialized")
        for observation in observations:
            self.progressive_history.append(
                self._normalize_progressive_observation(
                    step=int(observation["step"]),
                    observation=observation,
                )
            )
        if self.sampling_mode == "progressive_v3_1":
            report = self._update_progressive31_controller(step=int(step))
        else:
            report = self._update_progressive_controller(step=int(step))
        self.last_control_step = int(step)
        return report

    def _pop_from_bin(
        self,
        length_bin: int,
        *,
        selected: set[int],
        bin_counts: Counter,
        scene_counts: Counter,
    ) -> int | None:
        length_bin = int(length_bin)
        if bin_counts[length_bin] >= self.max_per_length_bin:
            return None
        for refill_attempt in range(2):
            queue = self.bin_queues[length_bin]
            inspected = 0
            while inspected < len(queue):
                index = queue.popleft()
                inspected += 1
                metadata = self.index_metadata[index]
                if (
                    index in selected
                    or scene_counts[metadata["scene_id"]] >= self.max_per_scene
                ):
                    queue.append(index)
                    continue
                return index
            if refill_attempt == 0:
                self._refill_bin(length_bin)
        return None

    def _choose_uniform_bin(self, bin_counts: Counter) -> list[int]:
        eligible = [
            length_bin
            for length_bin in range(5)
            if bin_counts[length_bin] < self.max_per_length_bin
        ]
        weighted = []
        for length_bin in eligible:
            weight = self.original_distribution[length_bin]
            weighted.extend([length_bin] * max(1, int(round(weight * 1000))))
        self.rng.shuffle(weighted)
        return weighted or eligible

    def _sample_dirichlet_metrics(self, length_bin: int) -> dict[str, float]:
        draws = [
            self.rng.gammavariate(max(float(value), 1.0e-6), 1.0)
            for value in self.alpha[int(length_bin)]
        ]
        return outcome_metrics(draws)

    def _choose_exploration_bins(self, bin_counts: Counter) -> list[int]:
        if self.sampling_mode in {
            "local_v2",
            "progressive_v3",
            "progressive_v3_1",
        }:
            # This is a real coverage slot. Normalizing by bucket population
            # prevents a slightly smaller raw-GT bucket from being treated as
            # sufficiently explored merely because it contains fewer rows.
            rows = []
            recent_counts = [0] * 5
            ci_widths = [0.0] * 5
            if (
                self.sampling_mode
                in {"progressive_v3", "progressive_v3_1"}
                and self.progressive_history
            ):
                latest_step = max(
                    int(row["step"]) for row in self.progressive_history
                )
                first_step = latest_step - self.controller_period + 1
                for row in self.progressive_history:
                    if int(row["step"]) >= first_step:
                        recent_counts[int(row["length_bin"])] += 1
                if self.progressive_last_report is not None:
                    for row in self.progressive_last_report["bins"]:
                        length_bin = int(row["length_bin"])
                        if self.sampling_mode == "progressive_v3_1":
                            ci_widths[length_bin] = float(
                                row["e_expand_ucb"]
                            ) - float(row["e_expand_lcb"])
                        else:
                            ci_widths[length_bin] = float(
                                row["progress_ucb"]
                            ) - float(row["progress_lcb"])
            for length_bin in range(5):
                if bin_counts[length_bin] >= self.max_per_length_bin:
                    continue
                if self.sampling_mode in {
                    "progressive_v3",
                    "progressive_v3_1",
                }:
                    expected = (
                        max(1, sum(recent_counts))
                        * self.original_distribution[length_bin]
                    )
                    normalized_visits = recent_counts[length_bin] / expected
                    recent_count = recent_counts[length_bin]
                    uncertainty_key = -ci_widths[length_bin]
                else:
                    normalized_visits = self.bin_visit_counts[
                        length_bin
                    ] / float(max(1, len(self.indices_by_bin[length_bin])))
                    recent_count = self.bin_visit_counts[length_bin]
                    uncertainty_key = 0.0
                rows.append(
                    (
                        normalized_visits,
                        recent_count,
                        uncertainty_key,
                        self.rng.random(),
                        length_bin,
                    )
                )
            rows.sort()
            return [row[-1] for row in rows]

        max_visits = max(self.bin_visit_counts) if self.bin_visit_counts else 0
        rows = []
        for length_bin in range(5):
            if bin_counts[length_bin] >= self.max_per_length_bin:
                continue
            sampled = self._sample_dirichlet_metrics(length_bin)
            under_visit = (max_visits + 1.0) / (
                self.bin_visit_counts[length_bin] + 1.0
            )
            rows.append(
                (
                    sampled["B"],
                    under_visit,
                    -self.bin_visit_counts[length_bin],
                    -length_bin,
                    length_bin,
                )
            )
        rows.sort(reverse=True)
        return [row[-1] for row in rows]

    def _choose_constrained_coverage_bins(
        self, bin_counts: Counter
    ) -> list[int]:
        """Choose a reference probe from the least exposed capability bin."""

        recent = list(self.progressive_history)
        if recent:
            latest_step = max(int(row["step"]) for row in recent)
            first_step = latest_step - self.controller_period + 1
            recent = [row for row in recent if int(row["step"]) >= first_step]
        group_counts = [0] * 5
        actor_tokens = [0.0] * 5
        for row in recent:
            length_bin = int(row["length_bin"])
            group_counts[length_bin] += 1
            actor_tokens[length_bin] += float(row.get("actor_tokens", 0.0))
        rows = []
        for length_bin in range(5):
            if bin_counts[length_bin] >= self.max_per_length_bin:
                continue
            rows.append(
                (
                    actor_tokens[length_bin],
                    group_counts[length_bin],
                    self.bin_visit_counts[length_bin],
                    self.reference_rng.random(),
                    length_bin,
                )
            )
        rows.sort()
        return [row[-1] for row in rows]

    def _local_frontier_bin_order(
        self,
        candidates: Sequence[int],
        *,
        excluded: set[int] | None = None,
    ) -> list[int]:
        excluded = set() if excluded is None else set(excluded)
        posterior = self._posterior_means()
        rows = []
        for length_bin in candidates:
            length_bin = int(length_bin)
            if length_bin in excluded:
                continue
            metrics = posterior[length_bin]
            rows.append(
                (
                    -float(metrics["B"]),
                    abs(float(metrics["R"]) - 0.5),
                    int(self.frontier_visit_counts[length_bin]),
                    self.rng.random(),
                    length_bin,
                )
            )
        rows.sort()
        return [row[-1] for row in rows]

    def _allocation_metrics(self, counts: Sequence[int]) -> dict[str, float]:
        posterior = self._posterior_means()
        pi = [float(count) / self.batch_size for count in counts]
        result = {
            key: sum(pi[b] * posterior[b][key] for b in range(5))
            for key in ("B", "R", "D", "A")
        }
        result["KL"] = sum(
            p * math.log(p / self.original_distribution[b])
            for b, p in enumerate(pi)
            if p > 0
        )
        result["health_violation"] = (
            max(self.health_r_low - result["R"], 0.0)
            + max(result["R"] - self.health_r_high, 0.0)
            + max(result["D"] - self.health_d_max, 0.0)
        )
        return result

    def _frontier_allocation(self, base_counts: Counter) -> tuple[int, ...]:
        rows = []
        for allocation in _integer_compositions(self.frontier_slots, 5):
            final_counts = tuple(
                int(base_counts[length_bin]) + allocation[length_bin]
                for length_bin in range(5)
            )
            if any(
                count > self.max_per_length_bin for count in final_counts
            ):
                continue
            metrics = self._allocation_metrics(final_counts)
            rows.append((allocation, final_counts, metrics))
        if not rows:
            raise RuntimeError("no legal frontier allocation for the 8-slot batch")

        min_violation = min(row[2]["health_violation"] for row in rows)
        rows = [
            row
            for row in rows
            if abs(row[2]["health_violation"] - min_violation) <= 1.0e-12
        ]
        best_b = max(row[2]["B"] for row in rows)
        rows = [
            row
            for row in rows
            if best_b - row[2]["B"] < self.b_tie_tolerance
        ]
        best_kl = min(row[2]["KL"] for row in rows)
        rows = [
            row
            for row in rows
            if row[2]["KL"] - best_kl <= self.kl_tie_tolerance
        ]
        rows.sort(
            key=lambda row: (
                -row[2]["A"],
                tuple(-value for value in row[0]),
            )
        )
        return tuple(int(value) for value in rows[0][0])

    def sample_batch(self, *, step: int) -> tuple[list[int], dict[str, Any]]:
        step = int(step)
        selected: list[int] = []
        selected_set: set[int] = set()
        bin_counts: Counter = Counter()
        scene_counts: Counter = Counter()
        roles: list[str] = []
        # Uplift-v5 has a real Uniform warmup, so its metadata variables must
        # exist even before the first controller decision at step 20.
        planned_interventions: list[int] = []
        eligible_interventions: list[int] = []
        actual_interventions: list[int] = []
        planned_main = (
            None if self.frontier_level is None else int(self.frontier_level)
        )
        actual_main: int | None = None
        actual_probe: int | None = None
        actual_trial: int | None = None
        actual_trials: list[int] = []
        trial_bin: int | None = None
        trial_bins: list[int] = []
        actual_retention_episode: int | None = None
        actual_retention_bin: int | None = None

        def choose_from_bins(
            bin_order: Sequence[int],
            role: str,
            *,
            required: bool = True,
        ) -> int | None:
            for length_bin in bin_order:
                index = self._pop_from_bin(
                    length_bin,
                    selected=selected_set,
                    bin_counts=bin_counts,
                    scene_counts=scene_counts,
                )
                if index is None:
                    continue
                metadata = self.index_metadata[index]
                selected.append(index)
                selected_set.add(index)
                bin_counts[metadata["length_bin"]] += 1
                scene_counts[metadata["scene_id"]] += 1
                self.bin_visit_counts[metadata["length_bin"]] += 1
                roles.append(role)
                if role.startswith(
                    (
                        "local_frontier",
                        "progressive_frontier",
                        "pac_",
                        "constrained_acquisition_frontier",
                        "uplift_acquisition_frontier",
                        "moving_frontier",
                    )
                ):
                    self.frontier_visit_counts[metadata["length_bin"]] += 1
                return int(metadata["length_bin"])
            if required:
                raise RuntimeError(
                    "unable to satisfy length/scene coverage for "
                    f"role={role}"
                )
            return None

        def choose_specific_episode(episode_id: int, role: str) -> int | None:
            index = self.episode_to_index.get(int(episode_id))
            if index is None or index in selected_set:
                return None
            metadata = self.index_metadata[index]
            length_bin = int(metadata["length_bin"])
            scene_id = str(metadata["scene_id"])
            if bin_counts[length_bin] >= self.max_per_length_bin:
                return None
            if scene_counts[scene_id] >= self.max_per_scene:
                return None
            # Retention is deliberate rehearsal and therefore must not consume
            # or reorder the without-replacement reference queue.
            selected.append(index)
            selected_set.add(index)
            bin_counts[length_bin] += 1
            scene_counts[scene_id] += 1
            self.bin_visit_counts[length_bin] += 1
            roles.append(role)
            return length_bin

        if (
            step <= self.warmup_steps
            and self.sampling_mode != "constrained_v4"
        ):
            for _ in range(self.batch_size):
                choose_from_bins(self._choose_uniform_bin(bin_counts), "uniform")
            allocation = (0, 0, 0, 0, 0)
        elif self.sampling_mode == "global_v1":
            uniform_slots = (
                self.batch_size - self.frontier_slots - self.exploration_slots
            )
            for _ in range(uniform_slots):
                choose_from_bins(self._choose_uniform_bin(bin_counts), "uniform")
            for _ in range(self.exploration_slots):
                choose_from_bins(
                    self._choose_exploration_bins(bin_counts), "exploration"
                )
            allocation = self._frontier_allocation(bin_counts)
            for length_bin, count in enumerate(allocation):
                for _ in range(count):
                    fallback_order = [length_bin] + [
                        other
                        for other in range(5)
                        if other != length_bin
                    ]
                    choose_from_bins(fallback_order, "frontier")
        elif self.sampling_mode == "local_v2":
            # Reserve the two local-frontier slots before sampling the five
            # uniform groups. This prevents the global per-bin cap or a scene
            # collision in an earlier uniform draw from silently stealing the
            # B1/B2 and B2/B3 capacity-boundary slots.
            chosen_frontier_bins: list[int] = []
            slot1_order = self._local_frontier_bin_order((1, 2))
            if self._posterior_means()[0]["R"] <= 0.55:
                slot1_order.append(0)
            choose_from_bins(slot1_order, "local_frontier_1")
            chosen_frontier_bins.append(
                int(self.index_metadata[selected[-1]]["length_bin"])
            )

            slot2_order = self._local_frontier_bin_order(
                (2, 3), excluded=set(chosen_frontier_bins)
            )
            if not slot2_order:
                slot2_order = self._local_frontier_bin_order((2, 3))
            else:
                slot2_order.extend(
                    value
                    for value in self._local_frontier_bin_order((2, 3))
                    if value not in slot2_order
                )
            choose_from_bins(slot2_order, "local_frontier_2")
            chosen_frontier_bins.append(
                int(self.index_metadata[selected[-1]]["length_bin"])
            )

            for _ in range(5):
                choose_from_bins(self._choose_uniform_bin(bin_counts), "uniform")
            choose_from_bins(
                self._choose_exploration_bins(bin_counts),
                "coverage_exploration",
            )
            allocation = tuple(
                chosen_frontier_bins.count(length_bin)
                for length_bin in range(5)
            )
        elif self.sampling_mode == "moving_anchor_v6":
            if self.frontier_level is None or self.progressive_last_report is None:
                raise RuntimeError("moving_anchor_v6 has no initialized Main state")

            def moving_fallbacks(length_bin: int) -> list[int]:
                return sorted(
                    range(5),
                    key=lambda candidate: (
                        abs(candidate - int(length_bin)),
                        -candidate,
                    ),
                )

            if self.moving_marginal_gate:
                planned_interventions = [
                    int(value)
                    for value in self.progressive_last_report.get(
                        "intervention_bins", []
                    )
                ]
                under_evidenced = [
                    int(value)
                    for value in self.progressive_last_report.get(
                        "under_evidenced_bins", []
                    )
                    if int(value) not in planned_interventions
                ]
                actual_interventions = []
                for planned_bin in planned_interventions[:2]:
                    actual = choose_from_bins(
                        moving_fallbacks(planned_bin),
                        "moving_frontier_marginal",
                        required=False,
                    )
                    if actual is not None:
                        actual_interventions.append(int(actual))
                remaining_capacity = 2 - len(actual_interventions)
                if self.moving_optimistic_lease:
                    # The controller selected these arms using only evidence
                    # from earlier optimizer steps.  Commit every leased arm
                    # before rollout and always keep its fixed G=4 group.
                    trial_bins = [
                        int(value)
                        for value in self.progressive_last_report.get(
                            "trial_bins", []
                        )
                        if int(value) not in planned_interventions
                    ][:remaining_capacity]
                else:
                    # Legacy V16 keeps a randomized single training trial.
                    trial_coin = bool(self.probe_rng.random() < 0.5)
                    if remaining_capacity > 0 and under_evidenced and trial_coin:
                        trial_bins = [
                            under_evidenced[int(step) % len(under_evidenced)]
                        ]
                    elif (
                        remaining_capacity > 0
                        and trial_coin
                        and int(step) % self.controller_period == 0
                    ):
                        remaining = [
                            value
                            for value in (
                                int(self.frontier_level),
                                min(4, int(self.frontier_level) + 1),
                            )
                            if value not in planned_interventions
                        ]
                        if remaining:
                            trial_bins = [
                                remaining[
                                    (int(step) // self.controller_period)
                                    % len(remaining)
                                ]
                            ]
                for planned_trial_bin in trial_bins:
                    actual = choose_from_bins(
                        moving_fallbacks(planned_trial_bin),
                        "moving_frontier_trial",
                        required=False,
                    )
                    if actual is not None:
                        actual_trials.append(int(actual))
                actual_trial = actual_trials[0] if actual_trials else None
                trial_bin = trial_bins[0] if trial_bins else None
                while len(selected) < self.batch_size:
                    choose_from_bins(
                        self._choose_uniform_bin(bin_counts),
                        "moving_reference_uniform",
                    )
                self.frontier_slots = (
                    len(actual_interventions) + len(actual_trials)
                    if self.moving_optimistic_lease
                    else len(actual_interventions)
                )
                chosen = list(actual_interventions)
                chosen.extend(actual_trials)
                allocation = tuple(chosen.count(length_bin) for length_bin in range(5))
                planned_main = int(self.frontier_level)
                actual_main = None
                actual_probe = None
                actual_retention_bin = None
                actual_retention_episode = None
            else:
                retention_request = self.pending_retention_request
            if not self.moving_marginal_gate and retention_request is not None:
                requested_episode = int(retention_request["episode_id"])
                actual_retention_bin = choose_specific_episode(
                    requested_episode, "moving_retention"
                )
                if actual_retention_bin is not None:
                    actual_retention_episode = requested_episode
                    consumed = dict(retention_request)
                    consumed.update(
                        {
                            "sampled_step": int(step),
                            "length_bin": int(actual_retention_bin),
                            "status": "sampled",
                        }
                    )
                    self.retention_request_history.append(consumed)
                    self.retention_request_history = (
                        self.retention_request_history[-200:]
                    )
                    self.pending_retention_request = None

            if not self.moving_marginal_gate:
                planned_main = int(self.frontier_level)
                actual_main = choose_from_bins(
                    moving_fallbacks(planned_main),
                    "moving_frontier_main",
                )
                actual_probe = None
            if not self.moving_marginal_gate and self.frontier_slots == 2 and actual_retention_episode is None:
                planned_probe = int(self.progressive_last_report["probe_bin"])
                probe_order = [
                    value
                    for value in moving_fallbacks(planned_probe)
                    if value != actual_main
                ]
                actual_probe = choose_from_bins(
                    probe_order,
                    "moving_frontier_probe",
                )
                if actual_probe is None:
                    raise RuntimeError("moving_anchor_v6 failed to allocate Probe")
            while not self.moving_marginal_gate and len(selected) < self.batch_size:
                choose_from_bins(
                    self._choose_uniform_bin(bin_counts),
                    "moving_reference_uniform",
                )
            if not self.moving_marginal_gate:
                chosen = [int(actual_main)]
                if actual_probe is not None:
                    chosen.append(int(actual_probe))
                if actual_retention_bin is not None:
                    chosen.append(int(actual_retention_bin))
                allocation = tuple(
                    chosen.count(length_bin) for length_bin in range(5)
                )
        elif self.sampling_mode == "uplift_anchor_v5":
            planned_interventions = (
                []
                if self.progressive_last_report is None
                else [
                    int(value)
                    for value in self.progressive_last_report.get(
                        "intervention_bins", []
                    )
                ]
            )
            eligible_interventions = (
                []
                if self.progressive_last_report is None
                else [
                    int(value)
                    for value in self.progressive_last_report.get(
                        "eligible_intervention_bins", []
                    )
                ]
            )
            invalid_plans = sorted(
                set(planned_interventions).difference(
                    eligible_interventions
                )
            )
            if invalid_plans:
                raise RuntimeError(
                    "uplift intervention plan contains bins without "
                    f"eligible evidence: {invalid_plans}"
                )
            actual_interventions = []
            if planned_interventions:
                actual_bin = choose_from_bins(
                    planned_interventions[:1],
                    "uplift_acquisition_frontier",
                    required=False,
                )
                if actual_bin is not None:
                    actual_interventions.append(int(actual_bin))
            while len(selected) < self.batch_size:
                choose_from_bins(
                    self._choose_uniform_bin(bin_counts),
                    "uplift_reference_uniform",
                )
            self.frontier_slots = len(actual_interventions)
            allocation = tuple(
                actual_interventions.count(length_bin)
                for length_bin in range(5)
            )
        elif self.sampling_mode == "constrained_v4":
            # Five reference slots guarantee capability coverage.  The sixth
            # reference slot repairs the largest recent group/token deficit.
            # Only the final two slots are eligible for directed acquisition;
            # without conservative positive evidence they revert to reference.
            for length_bin in range(5):
                choose_from_bins(
                    [length_bin],
                    f"capability_reference_{LENGTH_BIN_NAMES[length_bin]}",
                )
            choose_from_bins(
                self._choose_constrained_coverage_bins(bin_counts),
                "coverage_reference",
            )
            planned_interventions = (
                []
                if self.progressive_last_report is None
                else [
                    int(value)
                    for value in self.progressive_last_report.get(
                        "intervention_bins", []
                    )
                ]
            )
            eligible_interventions = (
                []
                if self.progressive_last_report is None
                else [
                    int(value)
                    for value in self.progressive_last_report.get(
                        "eligible_intervention_bins",
                        [
                            int(row["length_bin"])
                            for row in self.progressive_last_report.get(
                                "bins", []
                            )
                            if bool(row.get("eligible", False))
                        ],
                    )
                ]
            )
            # A restored pre-fix state can omit the explicit eligible list,
            # but it must still be derivable from the saved per-bin evidence.
            # Planned interventions without matching gate evidence indicate a
            # corrupt/incompatible controller state and are rejected.
            invalid_plans = sorted(
                set(planned_interventions).difference(
                    eligible_interventions
                )
            )
            if invalid_plans:
                raise RuntimeError(
                    "constrained intervention plan contains bins without "
                    f"eligible evidence: {invalid_plans}"
                )
            actual_interventions = []
            intervention_attempts = []
            direct_slot_budget = 2 - self.constrained_reserved_amr_slots
            for length_bin in planned_interventions[:direct_slot_budget]:
                eligible_order = [int(length_bin)] + [
                    candidate
                    for candidate in eligible_interventions
                    if int(candidate) != int(length_bin)
                ]
                actual_bin = choose_from_bins(
                    eligible_order,
                    "constrained_acquisition_frontier",
                    required=False,
                )
                if actual_bin is None:
                    intervention_attempts.append(
                        {
                            "planned_bin": int(length_bin),
                            "actual_bin": None,
                            "eligible_bins": list(eligible_order),
                            "fallback_reason": (
                                "no_eligible_bin_available_reference_fallback"
                            ),
                        }
                    )
                    continue
                actual_interventions.append(int(actual_bin))
                intervention_attempts.append(
                    {
                        "planned_bin": int(length_bin),
                        "actual_bin": int(actual_bin),
                        "eligible_bins": list(eligible_order),
                        "fallback_reason": (
                            "planned_bin_selected"
                            if int(actual_bin) == int(length_bin)
                            else "planned_unavailable_other_eligible_selected"
                        ),
                    }
                )
            for fallback_index in range(
                2 - len(actual_interventions)
            ):
                choose_from_bins(
                    self._choose_uniform_bin(bin_counts),
                    f"reference_fallback_{fallback_index + 1}",
                )
            self.frontier_slots = len(actual_interventions)
            allocation = tuple(
                actual_interventions.count(length_bin)
                for length_bin in range(5)
            )
        elif self.sampling_mode == "pac_v1":
            if self.progressive_last_report is None:
                planned_progress = 2
                planned_regression = 0
                pac_reason = "cold_start_B2_progress_B0_completion_prior"
            else:
                planned_progress = int(
                    self.progressive_last_report["progress_bin"]
                )
                planned_regression = int(
                    self.progressive_last_report["regression_bin"]
                )
                pac_reason = str(
                    self.progressive_last_report["probe_reason"]
                )

            def pac_fallbacks(length_bin: int) -> list[int]:
                return sorted(
                    range(5),
                    key=lambda candidate: (
                        abs(candidate - int(length_bin)),
                        candidate,
                    ),
                )

            choose_from_bins(
                pac_fallbacks(planned_progress),
                "pac_progress_frontier",
            )
            actual_progress = int(
                self.index_metadata[selected[-1]]["length_bin"]
            )
            regression_order = [
                value
                for value in pac_fallbacks(planned_regression)
                if value != actual_progress
            ]
            regression_order.extend(
                value
                for value in pac_fallbacks(planned_regression)
                if value not in regression_order
            )
            choose_from_bins(
                regression_order,
                "pac_behavioral_regression_completion",
            )
            actual_regression = int(
                self.index_metadata[selected[-1]]["length_bin"]
            )
            for _ in range(6):
                choose_from_bins(
                    self._choose_uniform_bin(bin_counts), "uniform"
                )
            allocation = tuple(
                [actual_progress, actual_regression].count(length_bin)
                for length_bin in range(5)
            )
        else:
            if (
                self.frontier_level is None
                or self.progressive_last_report is None
            ):
                raise RuntimeError(
                    f"{self.sampling_mode} reached a frontier sampling step before "
                    "its controller state was initialized"
                )
            planned_main = int(self.frontier_level)
            planned_probe = int(
                self.progressive_last_report["probe_bin"]
            )

            def adjacent_fallbacks(length_bin: int) -> list[int]:
                return sorted(
                    range(5),
                    key=lambda candidate: (
                        abs(candidate - int(length_bin)),
                        -candidate,
                    ),
                )

            choose_from_bins(
                adjacent_fallbacks(planned_main),
                "progressive_frontier_main",
            )
            actual_main = int(
                self.index_metadata[selected[-1]]["length_bin"]
            )
            probe_order = [
                length_bin
                for length_bin in adjacent_fallbacks(planned_probe)
                if length_bin != actual_main
            ]
            probe_order.extend(
                length_bin
                for length_bin in adjacent_fallbacks(planned_probe)
                if length_bin not in probe_order
            )
            choose_from_bins(
                probe_order,
                "progressive_frontier_probe",
            )
            actual_probe = int(
                self.index_metadata[selected[-1]]["length_bin"]
            )

            actual_hard_extra_bins = []
            hardest_planned_bin = max(planned_main, planned_probe)
            for extra_index in range(max(0, self.frontier_slots - 2)):
                choose_from_bins(
                    adjacent_fallbacks(hardest_planned_bin),
                    f"progressive_frontier_hard_extra_{extra_index + 1}",
                )
                actual_hard_extra_bins.append(
                    int(self.index_metadata[selected[-1]]["length_bin"])
                )

            uniform_slots = (
                self.batch_size
                - self.frontier_slots
                - self.exploration_slots
            )
            for _ in range(uniform_slots):
                choose_from_bins(
                    self._choose_uniform_bin(bin_counts), "uniform"
                )
            choose_from_bins(
                self._choose_exploration_bins(bin_counts),
                "coverage_exploration",
            )
            chosen_frontier_bins = [
                actual_main,
                actual_probe,
                *actual_hard_extra_bins,
            ]
            allocation = tuple(
                chosen_frontier_bins.count(length_bin)
                for length_bin in range(5)
            )

        if len(selected) != self.batch_size or len(selected_set) != self.batch_size:
            raise RuntimeError("length frontier did not produce eight unique episodes")
        if max(bin_counts.values()) > self.max_per_length_bin:
            raise RuntimeError("length-bin coverage constraint was violated")
        if max(scene_counts.values()) > self.max_per_scene:
            raise RuntimeError("scene coverage constraint was violated")

        metadata = {
            "step": step,
            "frontier_slots": (
                0 if step <= self.warmup_steps else self.frontier_slots
            ),
            "roles": roles,
            "indices": list(selected),
            "episode_ids": [
                self.index_metadata[index]["episode_id"] for index in selected
            ],
            "length_bins": [
                self.index_metadata[index]["length_bin"] for index in selected
            ],
            "raw_gt_lengths": [
                self.index_metadata[index]["raw_gt_length"] for index in selected
            ],
            "scenes": [
                self.index_metadata[index]["scene_id"] for index in selected
            ],
            "frontier_allocation": list(allocation),
            "sampling_mode": self.sampling_mode,
            "batch_bin_counts": [
                int(bin_counts[length_bin]) for length_bin in range(5)
            ],
        }
        metadata["predicted"] = self._allocation_metrics(
            metadata["batch_bin_counts"]
        )
        if self.sampling_mode in {
            "progressive_v3",
            "progressive_v3_1",
        }:
            metadata["progressive"] = {
                "frontier_level": int(self.frontier_level),
                "frontier_name": LENGTH_BIN_NAMES[int(self.frontier_level)],
                "planned_main_bin": int(planned_main),
                "planned_probe_bin": int(planned_probe),
                "actual_main_bin": int(actual_main),
                "actual_probe_bin": int(actual_probe),
                "actual_hard_extra_bins": actual_hard_extra_bins,
                "frontier_slots": self.frontier_slots,
                "uniform_slots": uniform_slots,
                "probe_reason": self.progressive_last_report[
                    "probe_reason"
                ],
                "promotion_counter": self.promotion_counter,
                "rollback_counter": self.rollback_counter,
                "cooldown_until": self.cooldown_until,
            }
        elif self.sampling_mode == "pac_v1":
            metadata["pac"] = {
                "planned_progress_bin": planned_progress,
                "planned_regression_bin": planned_regression,
                "actual_progress_bin": actual_progress,
                "actual_regression_bin": actual_regression,
                "reason": pac_reason,
                "uniform_slots": 6,
            }
        elif self.sampling_mode == "constrained_v4":
            metadata["constrained"] = {
                "planned_intervention_bins": planned_interventions,
                "eligible_intervention_bins": eligible_interventions,
                "actual_intervention_bins": actual_interventions,
                "intervention_attempts": intervention_attempts,
                "intervention_slots": len(actual_interventions),
                "reference_slots": 8 - len(actual_interventions),
                "decision": (
                    "cold_start_reference_only"
                    if self.progressive_last_report is None
                    else self.progressive_last_report["decision"]
                ),
            }
        elif self.sampling_mode == "uplift_anchor_v5":
            metadata["uplift"] = {
                "planned_intervention_bins": planned_interventions,
                "eligible_intervention_bins": eligible_interventions,
                "actual_intervention_bins": actual_interventions,
                "intervention_slots": len(actual_interventions),
                "reference_slots": 8 - len(actual_interventions),
                "decision": (
                    "warmup_uniform_only"
                    if self.progressive_last_report is None
                    else self.progressive_last_report["decision"]
                ),
            }
        elif self.sampling_mode == "moving_anchor_v6":
            if self.moving_marginal_gate:
                actual_slots = len(actual_interventions) + len(actual_trials)
            else:
                actual_slots = 1 + int(actual_probe is not None) + int(
                    actual_retention_episode is not None
                )
            metadata["moving_anchor"] = {
                "planned_main_bin": planned_main,
                "actual_main_bin": (
                    None if actual_main is None else int(actual_main)
                ),
                "planned_probe_bin": (
                    int(self.progressive_last_report["probe_bin"])
                    if not self.moving_marginal_gate
                    and step > self.warmup_steps
                    and self.frontier_slots == 2
                    else None
                ),
                "actual_probe_bin": (
                    None if actual_probe is None else int(actual_probe)
                ),
                "marginal_gate": bool(self.moving_marginal_gate),
                "planned_intervention_bins": list(planned_interventions),
                "actual_intervention_bins": list(actual_interventions),
                "planned_trial_bin": trial_bin,
                "actual_trial_bin": actual_trial,
                "planned_trial_bins": list(trial_bins),
                "actual_trial_bins": list(actual_trials),
                "randomized_trial_probability": (
                    0.5
                    if self.moving_marginal_gate
                    and not self.moving_optimistic_lease
                    else 0.0
                ),
                "optimistic_lease": bool(self.moving_optimistic_lease),
                "frontier_slots": 0 if step <= self.warmup_steps else actual_slots,
                "reference_slots": (
                    self.batch_size
                    if step <= self.warmup_steps
                    else self.batch_size - actual_slots
                ),
                "retention_episode_id": actual_retention_episode,
                "retention_bin": actual_retention_bin,
                "retention_replaced_probe": bool(
                    actual_retention_episode is not None
                ),
                "decision": (
                    "official_uniform_warmup"
                    if step <= self.warmup_steps
                    else self.progressive_last_report["decision"]
                ),
                "controller_move": (
                    "none"
                    if step <= self.warmup_steps
                    else self.progressive_last_report["controller_move"]
                ),
            }
        self.last_sample = metadata
        return selected, metadata

    def set_retention_request(self, request: Mapping[str, Any] | None) -> None:
        """Queue one training-only closed-loop rehearsal request."""

        if request is None:
            return
        episode_id = int(request.get("episode_id", -1))
        if episode_id not in self.episode_to_index:
            raise RuntimeError(
                f"retention request references unknown train episode {episode_id}"
            )
        normalized = {
            "episode_id": episode_id,
            "anchor_id": int(request.get("anchor_id", -1)),
            "risk": float(request.get("risk", 0.0)),
            "requested_step": int(request.get("requested_step", -1)),
            "reason": str(request.get("reason", "route_bottleneck_risk")),
        }
        if self.pending_retention_request is None or float(
            normalized["risk"]
        ) >= float(self.pending_retention_request.get("risk", 0.0)):
            self.pending_retention_request = normalized

    def set_residual_flow_signal(self, signal: Mapping[str, Any]) -> None:
        """Install lagged Uniform/reference capability evidence for V16.

        The trainer calls this only after the current actor batch and flow
        credit have already been frozen.  ``sample_batch`` therefore consumes
        it no earlier than the next optimizer step.
        """

        if not self.moving_residual_flow_gate:
            return
        signal = json.loads(json.dumps(dict(signal)))
        if not bool(signal.get("temporal_firewall", False)):
            raise RuntimeError(
                "residual-flow sampler signal lacks temporal-firewall proof"
            )
        if int(signal.get("actor_group_size", -1)) != 4:
            raise RuntimeError("residual-flow sampler requires fixed actor G=4")
        bins = list(signal.get("bins") or [])
        if len(bins) != 5 or {
            int(row.get("length_bin", -1)) for row in bins
        } != set(range(5)):
            raise RuntimeError("residual-flow signal must contain B0--B4")
        if self.last_sample is not None and int(signal.get("step", -1)) != int(
            self.last_sample.get("step", -2)
        ):
            raise RuntimeError(
                "residual-flow signal/sample step mismatch: "
                f"{signal.get('step')} != {self.last_sample.get('step')}"
            )
        self.residual_flow_signal = signal

    def set_consolidation_signal(self, signal: Mapping[str, Any]) -> None:
        """Apply training-only retention evidence to Probe/promotion safety."""

        normalized = {
            "learned_regression_probability": float(
                signal.get("learned_regression_probability", 0.0)
            ),
            "comparable_checks": int(signal.get("comparable_checks", 0)),
            "effective_window": int(signal.get("effective_window", 0)),
            "recent_regression_mass": float(
                signal.get("recent_regression_mass", 0.0)
            ),
        }
        self.consolidation_signal_state = normalized
        if self.moving_marginal_gate:
            # V15 does not let the legacy null regression signal silently
            # create slots; its only deployment authority is same-bin uplift.
            return
        if self.sampling_mode != "moving_anchor_v6" or self.progressive_last_report is None:
            return
        retained_fraction = 1.0 - min(
            1.0, max(0.0, normalized["learned_regression_probability"])
        )
        support_probability = max(
            float(
                self.progressive_last_report.get(
                    "probe_probability", 0.0
                )
            ),
            float(
                self.progressive_last_report.get(
                    "challenger_probability", 0.0
                )
            ),
        )
        support_efficiency = max(
            float(
                self.progressive_last_report.get(
                    "probe_efficiency_ratio", 0.0
                )
            ),
            float(
                self.progressive_last_report.get(
                    "challenger_efficiency_ratio", 0.0
                )
            ),
        )
        adjusted_probability = support_probability * retained_fraction
        adjusted_efficiency = support_efficiency * retained_fraction
        supported = bool(
            self.progressive_last_report.get("next_learnable", False)
            or (
                self.progressive_last_report.get(
                    "next_basic_learnable", False
                )
                and self.progressive_last_report.get(
                    "challenger_dominates", False
                )
            )
        )
        allowed = bool(
            supported
            and self.progressive_last_report.get(
                "probe_realized_safe", True
            )
            and adjusted_probability >= self.progressive_probe_probability
            and adjusted_efficiency >= self.progressive_probe_ratio
        )
        self.frontier_slots = 2 if allowed else 1
        if not allowed:
            self.promotion_counter = 0
            self.promotion_probe_bin = None
        self.progressive_last_report["probe_enabled"] = allowed
        self.progressive_last_report["frontier_slots"] = self.frontier_slots
        self.progressive_last_report["learned_regression_probability"] = (
            normalized["learned_regression_probability"]
        )
        self.progressive_last_report["adjusted_probe_probability"] = (
            adjusted_probability
        )
        self.progressive_last_report["adjusted_probe_efficiency_ratio"] = (
            adjusted_efficiency
        )
        self.progressive_last_report["consolidation_allows_probe"] = allowed
        self.progressive_last_report["consolidation_signal"] = dict(normalized)
        if not allowed:
            self.progressive_last_report["decision"] = (
                "persistent_main_learned_consolidation_uniform_fallback"
            )
        else:
            self.progressive_last_report["decision"] = (
                "persistent_main_plus_supported_harder_probe"
            )

    def annotate_extra_infos(
        self, extra_infos: Sequence[Mapping[str, Any]]
    ) -> None:
        if self.last_sample is None:
            raise RuntimeError("sample_batch must run before annotation")
        expected_ids = self.last_sample["episode_ids"]
        if len(extra_infos) != self.batch_size:
            raise RuntimeError("unexpected frontier batch size during annotation")
        for position, extra_info in enumerate(extra_infos):
            episode_id = int(extra_info["episode_id"])
            if episode_id != int(expected_ids[position]):
                raise RuntimeError(
                    "sampled episode/order changed during collation: "
                    f"{episode_id} != {expected_ids[position]}"
                )
            metadata = self.index_metadata[self.episode_to_index[episode_id]]
            extra_info["raw_gt_length"] = metadata["raw_gt_length"]
            extra_info["length_bin"] = metadata["length_bin"]
            extra_info["length_bin_name"] = metadata["length_bin_name"]
            extra_info["scene_id"] = metadata["scene_id"]
            extra_info["frontier_role"] = self.last_sample["roles"][position]

    def _aggregate_window(self) -> dict[str, Any]:
        aggregate = [0] * 5
        by_bin = [[0] * 5 for _ in range(5)]
        for step_row in self.window_steps:
            for length_bin, success_count in step_row["groups"]:
                aggregate[int(success_count)] += 1
                by_bin[int(length_bin)][int(success_count)] += 1
        return {
            "aggregate": outcome_metrics(aggregate),
            "aggregate_counts": aggregate,
            "by_bin": [
                {**outcome_metrics(counts), "counts": counts}
                for counts in by_bin
            ],
        }

    def _posterior_probability_q3_gt_q1(self) -> float:
        wins = 0
        for _ in range(self.direction_mc_samples):
            aggregate_draw = [0.0] * 5
            for length_bin in range(5):
                weight = self.original_distribution[length_bin]
                draws = [
                    self.rng.gammavariate(max(value, 1.0e-6), 1.0)
                    for value in self.alpha[length_bin]
                ]
                total = sum(draws)
                for k in range(5):
                    aggregate_draw[k] += weight * draws[k] / total
            wins += int(aggregate_draw[3] > aggregate_draw[1])
        return wins / float(self.direction_mc_samples)

    def observe_initial_groups(
        self,
        *,
        step: int,
        groups: Sequence[Mapping[str, Any] | Sequence[Any]],
    ) -> dict[str, Any]:
        step = int(step)
        if len(groups) != self.batch_size:
            raise RuntimeError(
                f"expected eight initial groups, observed {len(groups)}"
            )
        normalized = []
        progressive_observations = []
        for group in groups:
            observation = self._normalize_progressive_observation(
                step=step,
                observation=group,
            )
            length_bin = int(observation["length_bin"])
            success_count = int(observation["success_count"])
            if not 0 <= length_bin < 5 or not 0 <= success_count <= 4:
                raise ValueError(
                    f"invalid initial outcome: bin={length_bin}, K={success_count}"
                )
            self.alpha[length_bin][success_count] += 1.0
            normalized.append((length_bin, success_count))
            progressive_observations.append(observation)
        self.window_steps.append({"step": step, "groups": normalized})
        if self.sampling_mode in {
            "progressive_v3",
            "progressive_v3_1",
            "pac_v1",
            "constrained_v4",
            "uplift_anchor_v5",
            "moving_anchor_v6",
        }:
            self.progressive_history.extend(progressive_observations)

        report = {
            "step": step,
            "controlled": False,
            "frontier_slots": self.frontier_slots,
            **self._aggregate_window(),
        }
        if self.sampling_mode == "local_v2":
            if (
                step % self.controller_period == 0
                and len(self.window_steps) == self.controller_period
            ):
                for length_bin in range(5):
                    self.alpha[length_bin] = [
                        1.0 + self.posterior_decay * (value - 1.0)
                        for value in self.alpha[length_bin]
                    ]
                self.last_control_step = step
                report["controlled"] = True
                self.control_history.append(json.loads(json.dumps(report)))
            # Local v2 intentionally records R/D/A but never feeds them back
            # into the number of slots or the loss.
            report["frontier_slots"] = 2
            return report
        if self.sampling_mode == "constrained_v4":
            initializing = self.progressive_last_report is None
            should_control = bool(
                not initializing
                and step - self.last_control_step >= self.controller_period
                and len(self.window_steps) == self.controller_period
            )
            if initializing or should_control:
                constrained_report = self._update_constrained_controller(
                    step=step
                )
                if should_control:
                    self.last_control_step = step
                report["controlled"] = should_control
                report["constrained"] = constrained_report
                if should_control:
                    self.control_history.append(json.loads(json.dumps(report)))
            else:
                report["constrained"] = self.progressive_last_report
            report["frontier_slots"] = self.frontier_slots
            return report
        if self.sampling_mode == "uplift_anchor_v5":
            should_control = bool(
                step >= self.warmup_steps
                and (
                    self.progressive_last_report is None
                    or (
                        step - self.last_control_step
                        >= self.controller_period
                        and len(self.window_steps) == self.controller_period
                    )
                )
            )
            if should_control:
                uplift_report = self._update_uplift_controller(step=step)
                self.last_control_step = step
                report["controlled"] = True
                report["uplift"] = uplift_report
                self.control_history.append(json.loads(json.dumps(report)))
            else:
                report["uplift"] = self.progressive_last_report
            report["frontier_slots"] = self.frontier_slots
            return report
        if self.sampling_mode == "moving_anchor_v6":
            should_control = bool(
                step >= self.warmup_steps
                and step - self.last_control_step >= self.controller_period
                and len(self.window_steps) == self.controller_period
            )
            if should_control:
                moving_report = self._update_moving_anchor_controller(step=step)
                self.last_control_step = step
                report["controlled"] = True
                report["moving_anchor"] = moving_report
                self.control_history.append(json.loads(json.dumps(report)))
            else:
                report["moving_anchor"] = self.progressive_last_report
            allowed_slots = {0, 1, 2} if self.moving_marginal_gate else {1, 2}
            if self.frontier_slots not in allowed_slots:
                raise RuntimeError("moving_anchor_v6 has invalid intervention slots")
            report["frontier_slots"] = self.frontier_slots
            return report
        if self.sampling_mode == "pac_v1":
            should_control = bool(
                self.progressive_last_report is None
                or (
                    step - self.last_control_step >= self.controller_period
                    and len(self.window_steps) == self.controller_period
                )
            )
            if should_control:
                pac_report = self._update_pac_controller(step=step)
                self.last_control_step = step
                report["controlled"] = True
                report["pac"] = pac_report
                self.control_history.append(json.loads(json.dumps(report)))
            else:
                report["pac"] = self.progressive_last_report
            self.frontier_slots = 2
            report["frontier_slots"] = 2
            return report
        if self.sampling_mode in {
            "progressive_v3",
            "progressive_v3_1",
        }:
            if (
                step - self.last_control_step >= self.controller_period
                and len(self.window_steps) == self.controller_period
            ):
                if self.sampling_mode == "progressive_v3_1":
                    progressive_report = (
                        self._update_progressive31_controller(step=step)
                    )
                else:
                    progressive_report = (
                        self._update_progressive_controller(step=step)
                    )
                for length_bin in range(5):
                    self.alpha[length_bin] = [
                        1.0 + self.posterior_decay * (value - 1.0)
                        for value in self.alpha[length_bin]
                    ]
                self.last_control_step = step
                report["controlled"] = True
                report["progressive"] = progressive_report
                self.control_history.append(json.loads(json.dumps(report)))
            else:
                report["progressive"] = self.progressive_last_report
            if self.sampling_mode == "progressive_v3_1":
                self.frontier_slots = 2
            report["frontier_slots"] = self.frontier_slots
            return report
        if (
            step % self.controller_period != 0
            or len(self.window_steps) < self.controller_period
        ):
            return report

        window = report["aggregate"]
        posterior_direction_probability = (
            self._posterior_probability_q3_gt_q1()
        )
        healthy = (
            self.health_r_low <= window["R"] <= self.health_r_high
            and window["D"] <= self.health_d_max
        )
        if self.a_ref is None and healthy and step > self.warmup_steps:
            self.a_ref = float(window["A"])
        direction_drop = (
            self.a_ref is not None
            and float(window["A"]) - self.a_ref < -self.a_drop_trigger
        )
        drift = (
            window["R"] > self.health_r_high
            or window["D"] > self.health_d_max
            or direction_drop
            or posterior_direction_probability
            > self.posterior_direction_trigger
        )
        stable_b = (
            not self.control_history
            or window["B"]
            >= self.control_history[-1]["aggregate"]["B"] - 0.01
        )
        recovery_healthy = healthy and not direction_drop and stable_b

        self.drift_windows = self.drift_windows + 1 if drift else 0
        self.healthy_windows = (
            self.healthy_windows + 1 if recovery_healthy else 0
        )
        old_slots = self.frontier_slots
        if self.drift_windows >= 2 and self.frontier_slots < self.max_frontier_slots:
            self.frontier_slots += 1
            self.drift_windows = 0
            self.healthy_windows = 0
        elif (
            self.healthy_windows >= 2
            and self.frontier_slots > self.min_frontier_slots
        ):
            self.frontier_slots -= 1
            self.drift_windows = 0
            self.healthy_windows = 0
            if self.frontier_slots == self.min_frontier_slots:
                self.a_ref = float(window["A"])

        for length_bin in range(5):
            self.alpha[length_bin] = [
                1.0 + self.posterior_decay * (value - 1.0)
                for value in self.alpha[length_bin]
            ]
        self.last_control_step = step
        report.update(
            {
                "controlled": True,
                "posterior_probability_q3_gt_q1": (
                    posterior_direction_probability
                ),
                "healthy": healthy,
                "drift": drift,
                "direction_drop": direction_drop,
                "stable_b": stable_b,
                "a_ref": self.a_ref,
                "frontier_slots_before": old_slots,
                "frontier_slots": self.frontier_slots,
                "drift_windows": self.drift_windows,
                "healthy_windows": self.healthy_windows,
            }
        )
        self.control_history.append(json.loads(json.dumps(report)))
        return report

    def state_dict(self) -> dict[str, Any]:
        return {
            "schema_version": (
                (
                    self.fast_residual_flow_schema_version
                    if self.moving_optimistic_lease
                    else self.residual_flow_schema_version
                    if self.moving_residual_flow_gate
                    else self.marginal_moving_schema_version
                    if self.moving_marginal_gate
                    else self.moving_anchor_schema_version
                )
                if self.sampling_mode == "moving_anchor_v6"
                else (
                    self.uplift_schema_version
                    if self.sampling_mode == "uplift_anchor_v5"
                    else (
                        self.constrained_schema_version
                        if self.sampling_mode == "constrained_v4"
                        else (
                            self.pac_schema_version
                            if self.sampling_mode == "pac_v1"
                            else (
                                self.progressive31_schema_version
                                if self.sampling_mode == "progressive_v3_1"
                                else self.schema_version
                            )
                        )
                    )
                )
            ),
            "sampling_mode": self.sampling_mode,
            "dataset_fingerprint": self.dataset_fingerprint,
            "seed": self.seed,
            "rng_state": self.rng.getstate(),
            "queue_rng_state": self.queue_rng.getstate(),
            "reference_rng_state": self.reference_rng.getstate(),
            "probe_rng_state": self.probe_rng.getstate(),
            "frontier_rng_state": self.frontier_rng.getstate(),
            "amr_rng_state": self.amr_rng.getstate(),
            "alpha": [list(row) for row in self.alpha],
            "frontier_slots": self.frontier_slots,
            "bin_visit_counts": list(self.bin_visit_counts),
            "frontier_visit_counts": list(self.frontier_visit_counts),
            "bin_cycles": list(self.bin_cycles),
            "bin_queues": [list(queue) for queue in self.bin_queues],
            "window_steps": json.loads(json.dumps(list(self.window_steps))),
            "a_ref": self.a_ref,
            "drift_windows": self.drift_windows,
            "healthy_windows": self.healthy_windows,
            "last_control_step": self.last_control_step,
            "last_sample": (
                None
                if self.last_sample is None
                else json.loads(json.dumps(self.last_sample))
            ),
            "control_history": json.loads(json.dumps(self.control_history)),
            "progressive_config": self._progressive_config(),
            "progressive_rng_state": self.progressive_rng.getstate(),
            "progressive_history": json.loads(
                json.dumps(list(self.progressive_history))
            ),
            "frontier_level": self.frontier_level,
            "promotion_counter": self.promotion_counter,
            "promotion_probe_bin": self.promotion_probe_bin,
            "rollback_counter": self.rollback_counter,
            "cooldown_until": self.cooldown_until,
            "progressive_last_report": (
                None
                if self.progressive_last_report is None
                else json.loads(json.dumps(self.progressive_last_report))
            ),
            "hard_slot_promotion_counter": (
                self.hard_slot_promotion_counter
            ),
            "hard_slot_rollback_counter": (
                self.hard_slot_rollback_counter
            ),
            "pending_retention_request": (
                None
                if self.pending_retention_request is None
                else dict(self.pending_retention_request)
            ),
            "retention_request_history": list(
                self.retention_request_history[-200:]
            ),
            "consolidation_signal_state": dict(
                self.consolidation_signal_state
            ),
            "adaptive_structural_phase_state": json.loads(
                json.dumps(self.adaptive_structural_phase_state)
            ),
            "adaptive_structural_energy_state": json.loads(
                json.dumps(self.adaptive_structural_energy_state)
            ),
            "residual_flow_signal": (
                None
                if self.residual_flow_signal is None
                else json.loads(json.dumps(self.residual_flow_signal))
            ),
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        state_schema = state.get("schema_version")
        if state_schema not in {
            self.schema_version,
            self.progressive31_schema_version,
            self.pac_schema_version,
            self.constrained_schema_version,
            self.uplift_schema_version,
            self.moving_anchor_schema_version,
            self.marginal_moving_schema_version,
            self.residual_flow_schema_version,
            self.fast_residual_flow_schema_version,
            self.local_schema_version,
            self.legacy_schema_version,
        }:
            raise RuntimeError(
                f"unsupported length-frontier state: {state_schema}"
            )
        saved_mode = str(state.get("sampling_mode", "global_v1")).lower()
        if state_schema in {
            self.schema_version,
            self.progressive31_schema_version,
            self.pac_schema_version,
            self.constrained_schema_version,
            self.uplift_schema_version,
            self.moving_anchor_schema_version,
            self.marginal_moving_schema_version,
            self.residual_flow_schema_version,
            self.fast_residual_flow_schema_version,
            self.local_schema_version,
        } and saved_mode != self.sampling_mode:
            raise RuntimeError(
                "length-frontier sampling mode mismatch: "
                f"{saved_mode} != {self.sampling_mode}"
            )
        if (
            state_schema == self.legacy_schema_version
            and self.sampling_mode != "global_v1"
        ):
            raise RuntimeError(
                "legacy global_v1 state must be explicitly migrated before "
                f"starting {self.sampling_mode}; refusing an implicit reset"
            )
        if (
            state_schema == self.local_schema_version
            and self.sampling_mode
            in {
                "progressive_v3",
                "progressive_v3_1",
                "pac_v1",
                "constrained_v4",
                "uplift_anchor_v5",
                "moving_anchor_v6",
            }
        ):
            raise RuntimeError(
                "local_v2 state must be explicitly migrated before starting "
                f"{self.sampling_mode}"
            )
        if state.get("dataset_fingerprint") != self.dataset_fingerprint:
            raise RuntimeError("length-frontier dataset fingerprint mismatch")
        self.queue_rng.setstate(
            state.get("queue_rng_state", state["rng_state"])
        )
        if "reference_rng_state" in state:
            self.reference_rng.setstate(state["reference_rng_state"])
            self.probe_rng.setstate(state["probe_rng_state"])
            self.frontier_rng.setstate(state["frontier_rng_state"])
            self.amr_rng.setstate(state["amr_rng_state"])
        self.alpha = [
            [float(value) for value in row] for row in state["alpha"]
        ]
        self.frontier_slots = int(state["frontier_slots"])
        if (
            self.sampling_mode in {"progressive_v3_1", "pac_v1"}
            and self.frontier_slots != 2
        ):
            raise RuntimeError(
                f"{self.sampling_mode} state must contain exactly two frontier slots"
            )
        moving_allowed_slots = {0, 1, 2} if self.moving_marginal_gate else {1, 2}
        if self.sampling_mode == "moving_anchor_v6" and self.frontier_slots not in moving_allowed_slots:
            raise RuntimeError(
                "moving_anchor_v6 state has invalid intervention slot count"
            )
        self.bin_visit_counts = [
            int(value) for value in state["bin_visit_counts"]
        ]
        self.frontier_visit_counts = [
            int(value)
            for value in state.get("frontier_visit_counts", [0] * 5)
        ]
        self.bin_cycles = [int(value) for value in state["bin_cycles"]]
        self.bin_queues = [
            deque(int(value) for value in queue)
            for queue in state["bin_queues"]
        ]
        self.window_steps = deque(
            state["window_steps"], maxlen=self.controller_period
        )
        self.a_ref = (
            None if state["a_ref"] is None else float(state["a_ref"])
        )
        self.drift_windows = int(state["drift_windows"])
        self.healthy_windows = int(state["healthy_windows"])
        self.last_control_step = int(state["last_control_step"])
        self.last_sample = state["last_sample"]
        self.control_history = list(state["control_history"])
        restored_residual_flow = state.get("residual_flow_signal")
        self.residual_flow_signal = (
            None
            if restored_residual_flow is None
            else json.loads(json.dumps(restored_residual_flow))
        )
        pending_retention = state.get("pending_retention_request")
        self.pending_retention_request = (
            None
            if pending_retention is None
            else dict(pending_retention)
        )
        self.retention_request_history = list(
            state.get("retention_request_history", [])
        )[-200:]
        self.consolidation_signal_state = dict(
            state.get(
                "consolidation_signal_state",
                {
                    "learned_regression_probability": 0.0,
                    "comparable_checks": 0,
                    "effective_window": 0,
                    "recent_regression_mass": 0.0,
                },
            )
        )
        restored_structural_phase = state.get(
            "adaptive_structural_phase_state"
        )
        if restored_structural_phase is None:
            # Historical V6/V9 checkpoints predate the automatic objective
            # lifecycle.  They retain their full reference history, so the
            # first post-resume controller decision can initialize the phase
            # without inventing missing observations.
            self.adaptive_structural_phase_state = {
                "phase": "acquire",
                "readiness_streak": 0,
                "rollback_streak": 0,
                "last_evaluated_observation_step": 0,
                "last_transition_step": 0,
                "cooldown_until": -1,
                "last_report": None,
                "history": [],
            }
        else:
            self.adaptive_structural_phase_state = json.loads(
                json.dumps(restored_structural_phase)
            )
            if self.adaptive_structural_phase_state.get("phase") not in {
                "acquire",
                "structural_refine",
            }:
                raise RuntimeError(
                    "invalid restored adaptive structural phase state: "
                    f"{self.adaptive_structural_phase_state}"
                )
        restored_structural_energy = state.get(
            "adaptive_structural_energy_state"
        )
        if restored_structural_energy is None:
            self.adaptive_structural_energy_state = {
                "phase": "acquire",
                "decline_streak": 0,
                "recovery_streak": 0,
                "last_evaluated_observation_step": 0,
                "last_transition_step": 0,
                "cooldown_until": -1,
                "task_efficiency_anchor": None,
                "last_report": None,
                "history": [],
            }
        else:
            self.adaptive_structural_energy_state = json.loads(
                json.dumps(restored_structural_energy)
            )
            if self.adaptive_structural_energy_state.get("phase") not in {
                "acquire",
                "structural_refine",
            }:
                raise RuntimeError(
                    "invalid restored adaptive structural energy state: "
                    f"{self.adaptive_structural_energy_state}"
                )
        if self.sampling_mode in {
            "progressive_v3",
            "progressive_v3_1",
            "pac_v1",
            "constrained_v4",
            "uplift_anchor_v5",
            "moving_anchor_v6",
        }:
            saved_config = state.get("progressive_config")
            if saved_config != self._progressive_config():
                raise RuntimeError(
                    "progressive-v3 configuration mismatch: "
                    f"saved={saved_config}, current={self._progressive_config()}"
                )
            self.progressive_rng.setstate(state["progressive_rng_state"])
            self.progressive_history = deque(
                (
                    dict(observation)
                    for observation in state["progressive_history"]
                ),
                maxlen=self.progressive_history_steps * self.batch_size,
            )
            if self.sampling_mode in {
                "constrained_v4",
                "uplift_anchor_v5",
            }:
                saved_report = state.get("progressive_last_report")
                self.progressive_last_report = (
                    None
                    if saved_report is None
                    else dict(saved_report)
                )
                return
            level = state.get("frontier_level")
            if level is None and self.progressive_history:
                self.frontier_level = None
                self.promotion_counter = 0
                self.promotion_probe_bin = None
                self.rollback_counter = 0
                self.hard_slot_promotion_counter = int(
                    state.get("hard_slot_promotion_counter", 0)
                )
                self.hard_slot_rollback_counter = int(
                    state.get("hard_slot_rollback_counter", 0)
                )
                self.cooldown_until = int(
                    state.get("cooldown_until", -1)
                )
                self.progressive_last_report = None
                if self.sampling_mode == "uplift_anchor_v5":
                    self._update_uplift_controller(
                        step=self.last_control_step
                    )
                elif self.sampling_mode == "moving_anchor_v6":
                    self.frontier_level = 1
                    self._update_moving_anchor_controller(
                        step=self.last_control_step
                    )
                elif self.sampling_mode == "constrained_v4":
                    self._update_constrained_controller(
                        step=self.last_control_step
                    )
                elif self.sampling_mode == "pac_v1":
                    self._update_pac_controller(
                        step=self.last_control_step
                    )
                elif self.sampling_mode == "progressive_v3_1":
                    self._update_progressive31_controller(
                        step=self.last_control_step
                    )
                else:
                    self._update_progressive_controller(
                        step=self.last_control_step
                    )
                return
            if level is None or not 0 <= int(level) < 5:
                raise RuntimeError(
                    f"invalid progressive frontier level: {level}"
                )
            self.frontier_level = int(level)
            self.promotion_counter = int(state["promotion_counter"])
            saved_probe_bin = state.get("promotion_probe_bin")
            self.promotion_probe_bin = (
                None
                if saved_probe_bin is None
                else int(saved_probe_bin)
            )
            self.rollback_counter = int(state["rollback_counter"])
            self.cooldown_until = int(state["cooldown_until"])
            self.progressive_last_report = dict(
                state["progressive_last_report"]
            )
            self.hard_slot_promotion_counter = int(
                state.get("hard_slot_promotion_counter", 0)
            )
            self.hard_slot_rollback_counter = int(
                state.get("hard_slot_rollback_counter", 0)
            )
