import json
import math
import numpy as np
import os
import time
import ray
import uuid
import gzip
from copy import deepcopy

import habitat
from habitat.tasks.utils import cartesian_to_polar
from habitat.utils.geometry_utils import quaternion_rotate_vector
from habitat.core.registry import registry
from habitat.core.embodied_task import Measure
from VLN_CE.habitat_extensions.task import RxRVLNCEDatasetV1
from dtw import dtw
from fastdtw import fastdtw
from VLN_CE.vlnce_baselines.config.default import get_config   

from .utils.context_utils import convert_numpy_to_PIL
from .utils.parse_utils import PARSE_FUNC_MAP
from .utils.draw_utils import render_frame_pil, save_video
from .utils.parse_utils import parse_action
from .constants import ACTION_LOOKUP, STOP, MOVE_FORWARD, TURN_LEFT, TURN_RIGHT
from .prompt import (
    action_template,
    format_prompt,
    init_observation_template,
    predicted_state_action_prompt,
)
from .env_config import VLNCEEnvConfig
from .constants import REASON_FORMAT_MISMATCH, REASON_SUCCESS, REASON_GOAL_NOT_REACHED, REWARD_SUCCESS, REWARD_SUCCESS_NDTW, REWARD_WEIGHTED_SUCCESS, REWARD_WEIGHTED_SUCCESS_NDTW, REASON_EPISODE_STEPS_EXCEEDED, REASON_EPISODE_TURNS_EXCEEDED
from .utils.sgca_state import (
    format_navigation_state_token,
    infer_compact_navigation_state,
)
from .utils.semantic_progress import (
    attach_clause_label,
    format_subgoals_block,
    split_instruction_into_subgoals,
)
from .utils.structural_milestones import (
    PLANNER_VERSION,
    build_structural_milestones,
    validate_ordered_milestones,
)
from .replay import (
    attach_model_observation,
    assert_replay_traces_match,
    make_physical_state_signature,
    resolve_replay_turns,
)


def euclidean_distance(
    pos_a, pos_b
) -> float:
    return np.linalg.norm(np.array(pos_b) - np.array(pos_a), ord=2)

 
@ray.remote(num_cpus=1)
class VLNDataset:
    def __init__(self, config_path, splits=None):
        requested_splits = [str(split).strip() for split in (splits or ["train"])]
        requested_splits = list(dict.fromkeys(requested_splits))
        if not requested_splits or any(not split for split in requested_splits):
            raise ValueError("VLNDataset requires at least one non-empty split")

        self.loaded_splits = tuple(requested_splits)
        self.episodes = []
        self.mapping = {}
        self.gt_json_by_split = {}
        self.config = None
        self.dataset = None

        for split in self.loaded_splits:
            config = get_config(config_path, None)
            config.defrost()
            config.TASK_CONFIG.DATASET.SPLIT = split
            config.TASK_CONFIG.TASK.NDTW.SPLIT = split
            config.freeze()

            dataset = habitat.datasets.make_dataset(
                id_dataset=config.TASK_CONFIG.DATASET.TYPE,
                config=config.TASK_CONFIG.DATASET,
            )
            split_mapping = {}
            for episode in dataset.episodes:
                episode_id = str(episode.episode_id)
                if episode_id in split_mapping:
                    raise ValueError(
                        f"duplicate episode_id={episode_id!r} in split={split!r}"
                    )
                # The split travels with the episode into the Simulator actor so
                # split-qualified GT lookup remains correct during metric reset.
                setattr(episode, "_activevln_split", split)
                split_mapping[episode_id] = episode
            self.mapping[split] = split_mapping
            self.episodes.extend(dataset.episodes)

            gt_json = {}
            gt_path = config.TASK_CONFIG.TASK.NDTW.GT_PATH
            if "{role}" in gt_path:
                for role in RxRVLNCEDatasetV1.annotation_roles:
                    with gzip.open(
                        gt_path.format(split=split, role=role), "rt"
                    ) as f:
                        gt_json.update(json.load(f))
            else:
                with gzip.open(gt_path.format(split=split), "rt") as f:
                    gt_json.update(json.load(f))
            self.gt_json_by_split[split] = gt_json

            if self.config is None:
                self.config = config
                # Simulator construction only needs a small valid dataset.  All
                # actual episodes are injected explicitly by start_new_episode.
                dataset.episodes = dataset.episodes[:2]
                self.dataset = dataset

        print(
            "Loaded VLN dataset splits: "
            + ", ".join(
                f"{split}={len(self.mapping[split])}"
                for split in self.loaded_splits
            )
        )

    def _normalize_key(self, episode_id, split):
        split = str(split).strip()
        episode_id = str(episode_id)
        return split, episode_id

    def get_episode(self, episode_id, split):
        split, episode_id = self._normalize_key(episode_id, split)
        if split not in self.mapping:
            raise KeyError(
                f"split={split!r} is not loaded; loaded_splits={self.loaded_splits}"
            )
        if episode_id not in self.mapping[split]:
            raise KeyError(
                f"episode_id={episode_id!r} is not present in split={split!r}"
            )
        return self.mapping[split][episode_id]

    def get_gt_locations(self, episode_id, split):
        split, episode_id = self._normalize_key(episode_id, split)
        if split not in self.gt_json_by_split:
            raise KeyError(
                f"GT split={split!r} is not loaded; loaded_splits={self.loaded_splits}"
            )
        if episode_id not in self.gt_json_by_split[split]:
            raise KeyError(
                f"GT episode_id={episode_id!r} is not present in split={split!r}"
            )
        return self.gt_json_by_split[split][episode_id]["locations"]

    def missing_episode_keys(self, episode_keys):
        missing = []
        for split, episode_id in episode_keys:
            split, episode_id = self._normalize_key(episode_id, split)
            if split not in self.mapping or episode_id not in self.mapping[split]:
                missing.append({"split": split, "episode_id": episode_id})
        return missing

    def describe(self):
        return {
            "loaded_splits": list(self.loaded_splits),
            "episodes_per_split": {
                split: len(self.mapping[split]) for split in self.loaded_splits
            },
        }

    def get_task_config(self):
        return self.config.TASK_CONFIG
    
    def get_slim_dataset(self):
        return self.dataset
        
    
@ray.remote(num_cpus=0.5)
class Simulator:
    def __init__(self, gpu_id, dataset: VLNDataset):
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        self.dataset = dataset
        self.current_split = None
        self._init_env()
        self._checkpoint = {}

    def _init_env(self):
        habitat_cfg, habitat_dataset = ray.get([
            self.dataset.get_task_config.remote(),
            self.dataset.get_slim_dataset.remote(),
        ])
        self._register_ndtw_measure()
        env = habitat.Env(habitat_cfg,dataset=habitat_dataset)
        self.env = env   
        
    def _register_ndtw_measure(self):
    # Re-register the NDTW measure to save memory, by avoiding duplicated GT_PATH loading
        dataset = self.dataset
        
        @registry.register_measure
        class NDTW(Measure):
            """NDTW (Normalized Dynamic Time Warping)
            ref: https://arxiv.org/abs/1907.05446
            """

            cls_uuid: str = "ndtw"

            def __init__(
                self, *args, sim, config, **kwargs
            ):
                self._sim = sim
                self._config = config
                self.dtw_func = fastdtw if config.FDTW else dtw
                super().__init__()

            def _get_uuid(self, *args, **kwargs) -> str:
                return self.cls_uuid

            def reset_metric(self, *args, episode, **kwargs):
                self.locations = []
                split = getattr(episode, "_activevln_split", None)
                if split is None:
                    raise RuntimeError(
                        f"episode_id={episode.episode_id!r} has no ActiveVLN split metadata"
                    )
                self.gt_locations = ray.get(
                    dataset.get_gt_locations.remote(episode.episode_id, split)
                )
                self.update_metric()

            def update_metric(self, *args, **kwargs):
                current_position = self._sim.get_agent_state().position.tolist()
                if len(self.locations) == 0:
                    self.locations.append(current_position)
                else:
                    if current_position == self.locations[-1]:
                        return
                    self.locations.append(current_position)

                dtw_distance = self.dtw_func(
                    self.locations, self.gt_locations, dist=euclidean_distance
                )[0]

                nDTW = np.exp(
                    -dtw_distance
                    / (len(self.gt_locations) * self._config.SUCCESS_DISTANCE)
                )
                self._metric = nDTW                              

        import VLN_CE
        VLN_CE.habitat_extensions.measures.NDTW = NDTW
    
    def start_new_episode(self, episode_id, split):
        self._checkpoint = {}
        env = self.env
        split = str(split).strip()
        if not split:
            raise ValueError("start_new_episode requires a non-empty split")
        self.current_split = split
    
        env._reset_stats()
        assert len(env.episodes) > 0, "Episodes list is empty"
        if env._current_episode is not None:
            env._current_episode._shortest_path_cache = None
        
        env._current_episode = ray.get(
            self.dataset.get_episode.remote(episode_id, split)
        )
        env.reconfigure(env._config)

        observations = env.task.reset(episode=env.current_episode)
        env._task.measurements.reset_measures(
            episode=env.current_episode, task=env.task
        )
        return observations
    
    def save_current_state(self):
        env = self.env
        
        previous_state = env.sim.get_agent_state()
        measure_state = {}
        stateful_measure_attributes = {
            "_metric",
            "_previous_position",
            "_start_end_episode_distance",
            "_agent_episode_distance",
            "_previous_distance_to_goal",
            "_prev_position",
            "_step_count",
            "locations",
        }
        for measure_name, measure in env._task.measurements.measures.items():
            measure_state[measure_name] = {
                attr: deepcopy(value)
                for attr, value in measure.__dict__.items()
                if attr in stateful_measure_attributes
            }
        
        state_id = str(uuid.uuid4())
        self._checkpoint[state_id] = {
            "episode_id": env.current_episode.episode_id,
            "split": self.current_split,
            "state": {
                "previous_state": previous_state,
                "elapsed_steps": env._elapsed_steps,
                "episode_over": env._episode_over,
                "task_is_episode_active": getattr(env._task, "_is_episode_active", True),
                "task_is_stop_called": getattr(env._task, "is_stop_called", False),
                "measure_state": measure_state,
            }
        }
        return state_id
        
    def load_state(self, state_id):
        assert state_id in self._checkpoint, f"State ID {state_id} not found in checkpoint"
        state = self._checkpoint[state_id]["state"]
        episode_id = self._checkpoint[state_id]["episode_id"]
        split = self._checkpoint[state_id]["split"]
        assert episode_id == self.env.current_episode.episode_id, f"Episode ID {episode_id} does not match current episode ID {self.env.current_episode.episode_id}"
        assert split == self.current_split, (
            f"Split {split!r} does not match current split {self.current_split!r}"
        )

        previous_state = state["previous_state"]
        env = self.env
        
        env._episode_start_time = time.time()
        env._elapsed_steps = state["elapsed_steps"]
        env._episode_over = state["episode_over"]
        env._task._is_episode_active = state["task_is_episode_active"]
        env._task.is_stop_called = state["task_is_stop_called"]

        env.sim.set_agent_state(previous_state.position, previous_state.rotation)
        for measure_name, attributes in state["measure_state"].items():
            measure = env._task.measurements.measures[measure_name]
            for attr, value in attributes.items():
                setattr(measure, attr, deepcopy(value))

    def step(self, action_index):
        assert action_index != 0
        return self.env.step(action_index)
    
    def get_metrics(self):
        return self.env.get_metrics()
    
    def close(self):
        assert False, "should not close the env"
        return self.env.close()
    
    def get_sensor_observations(self):
        return self.env.sim.get_sensor_observations()
    
    def get_locations(self):
        return {
            "locations": np.array(self.env._task.measurements.measures['ndtw'].locations),
            "gt_locations": np.array(self.env._task.measurements.measures['ndtw'].gt_locations),
        }

    def geodesic_distance_to(self, target_position):
        current_position = self.env.sim.get_agent_state().position
        return float(
            self.env.sim.geodesic_distance(current_position, target_position)
        )

    def geodesic_distance_between(self, source_position, target_position):
        """Query a historical position without mutating simulator state."""

        return float(
            self.env.sim.geodesic_distance(
                source_position, target_position
            )
        )

    def prefix_milestone_cursor(
        self,
        milestones,
        history_locations,
        reach_radius_m,
        goal_radius_m,
    ):
        """Find milestones already crossed by an exact replay prefix.

        Euclidean distance is only a safe rejection prefilter.  Every possible
        hit is verified with Habitat geodesic distance so two rooms separated
        by a wall cannot alias.  ``correct_stop`` is never consumed by a replay
        prefix because ActiveVLN prefixes cannot contain STOP.
        """

        cursor = 0
        search_from = 0
        positions = np.asarray(history_locations, dtype=np.float64)
        while cursor < len(milestones):
            milestone = milestones[cursor]
            milestone_type = str(milestone["type"])
            if milestone_type == "correct_stop":
                break
            target = np.asarray(milestone["position"], dtype=np.float64)
            radius = (
                float(goal_radius_m)
                if milestone_type == "goal_entry"
                else float(reach_radius_m)
            )
            matched_at = None
            for position_index in range(search_from, len(positions)):
                position = positions[position_index]
                if float(np.linalg.norm(position - target)) > radius:
                    continue
                distance = float(
                    self.env.sim.geodesic_distance(position, target)
                )
                if math.isfinite(distance) and distance <= radius:
                    matched_at = position_index
                    break
            if matched_at is None:
                break
            cursor += 1
            search_from = matched_at
        return int(cursor)

    def get_physical_state_signature(self):
        agent_state = self.env.sim.get_agent_state()
        rotation = agent_state.rotation
        if hasattr(rotation, "real") and hasattr(rotation, "imag"):
            rotation_values = [float(rotation.real)] + [
                float(value) for value in np.asarray(rotation.imag).reshape(-1)
            ]
        else:
            rotation_values = [
                float(getattr(rotation, name))
                for name in ("w", "x", "y", "z")
            ]
        metrics = self.env.get_metrics()
        rgb = self.env.sim.get_sensor_observations()["rgb"]
        return make_physical_state_signature(
            position=agent_state.position.tolist(),
            rotation=rotation_values,
            metrics=metrics,
            rgb=rgb,
        )

    def get_navigation_state(
        self,
        distance_to_goal,
        success_distance=3.0,
        target_lookahead_m=1.5,
        on_route_threshold_m=0.5,
        off_route_threshold_m=1.5,
    ):
        agent_state = self.env.sim.get_agent_state()
        current_position = agent_state.position.tolist()
        heading_vector = quaternion_rotate_vector(
            agent_state.rotation.inverse(),
            np.array([0, 0, -1]),
        )
        current_heading = (
            cartesian_to_polar(-heading_vector[2], heading_vector[0])[1]
            % (2 * np.pi)
        )
        gt_locations = self.env._task.measurements.measures['ndtw'].gt_locations
        state = infer_compact_navigation_state(
            current_position=current_position,
            gt_locations=gt_locations,
            distance_to_goal=distance_to_goal,
            current_heading=current_heading,
            success_distance=success_distance,
            target_lookahead_m=target_lookahead_m,
            on_route_threshold_m=on_route_threshold_m,
            off_route_threshold_m=off_route_threshold_m,
        ).to_dict()
        state["current_heading"] = float(current_heading)
        return state

    
class VLNCEEnv:

    def __init__(self, config: VLNCEEnvConfig, simulator, save_video_dir):
        self.config = config
        self.save_video_dir = save_video_dir

        self.sim = simulator
        obs = ray.get(
            self.sim.start_new_episode.remote(
                self.config.episode_id,
                self.config.split,
            )
        )
        
        self.instruction = obs["instruction"]["text"]
        self.subgoals = split_instruction_into_subgoals(
            self.instruction,
            max_subgoals=self.config.max_subgoals,
        )
        self._current_local_step = 0 # start from 1, not take into account the gt actions
        self._current_local_turn = 0
        self._history_renders = [] # store gt action renders
        self._start_step = len(self.config.history_actions) + 1
        self._gen_traj = [] # record the action generated by the agent at each step, including the reward receving from the env
        
        self._save_as_video_raw = []
        
        self._reset_keys = ['ndtw', 'success', 'spl', 'oracle_success', 'oracle_spl']
        
        self._reward_list = [] # store rewards for each step
        
        # Store the format prompt function for later usage
        self.format_prompt_func = format_prompt[self.config.prompt_format]
        self.parse_func = PARSE_FUNC_MAP[self.config.prompt_format]       
        self._episode_start_time = 0
        self._success = False
        self._recovery_checkpoints = {}
        self.initial_state_id = self._get_initial_checkpoint()
        self.structural_milestones = []
        self._structural_prefix_cursor = 0
        self._structural_cursor = 0
        self._structural_events = []
        self._structural_terminal_prefix_entry = False
        self._structural_terminal_events = []
        if self.config.enable_structural_milestones:
            self.structural_milestones = build_structural_milestones(
                self.gt_locations,
                resample_spacing_m=self.config.structural_resample_spacing_m,
                turn_lookaround_m=self.config.structural_turn_lookaround_m,
                turn_threshold_deg=self.config.structural_turn_threshold_deg,
                post_turn_offset_m=self.config.structural_post_turn_offset_m,
                min_spacing_m=self.config.structural_min_spacing_m,
                max_spacing_m=self.config.structural_max_spacing_m,
            )
            validate_ordered_milestones(self.structural_milestones)
            self._structural_prefix_cursor = ray.get(
                self.sim.prefix_milestone_cursor.remote(
                    self.structural_milestones,
                    self.history_locations,
                    self.config.structural_reach_radius_m,
                    self.config.structural_goal_radius_m,
                )
            )
            self._structural_cursor = self._structural_prefix_cursor
            if self.config.structural_independent_terminal_edges:
                goal_target = np.asarray(
                    self.structural_milestones[-1]["position"],
                    dtype=np.float64,
                )
                history_positions = np.asarray(
                    self.history_locations, dtype=np.float64
                )
                for history_position in history_positions:
                    if float(np.linalg.norm(history_position - goal_target)) > float(
                        self.config.structural_goal_radius_m
                    ):
                        continue
                    distance = ray.get(
                        self.sim.geodesic_distance_between.remote(
                            history_position.tolist(), goal_target.tolist()
                        )
                    )
                    if math.isfinite(float(distance)) and float(distance) <= float(
                        self.config.structural_goal_radius_m
                    ):
                        self._structural_terminal_prefix_entry = True
                        break

    def _get_initial_checkpoint(self):
        history_actions = self.config.history_actions
        replay_groups, replay_responses = resolve_replay_turns(
            history_actions=history_actions,
            history_action_groups=self.config.history_action_groups,
            history_responses=self.config.history_responses,
            max_actions_per_step=self.config.max_actions_per_step,
            action_sep=self.config.action_sep,
        )
        self.replay_action_groups = replay_groups
        self.replay_responses = replay_responses
        self.replay_trace = []
        
        self._history_renders.append(self._render(init_obs=True))
        self.replay_trace.append(
            attach_model_observation(
                ray.get(self.sim.get_physical_state_signature.remote()),
                self._history_renders[-1],
            )
        )
        self._save_as_video_raw.append({
            "render": self._history_renders[-1],
            "metrics": self._get_metrics(),
        })
        
        for ready_actions, replay_response in zip(
            replay_groups, replay_responses
        ):
            for j, action_str in enumerate(ready_actions):
                action_name, action_value = parse_action(action_str, action_space=self.config.action_space)
                action_index = ACTION_LOOKUP[action_name]
                num_action_repeat = 0
                if action_name == STOP:
                    assert False
                elif action_name == MOVE_FORWARD:
                    num_action_repeat = action_value // 25
                elif action_name == TURN_LEFT or action_name == TURN_RIGHT:
                    if self.config.action_space == 'r2r':
                        num_action_repeat = action_value // 15
                    elif self.config.action_space == 'rxr':
                        num_action_repeat = action_value // 30
                    else:
                        assert False
                else:
                    assert False

                for _ in range(num_action_repeat):
                    ray.get(self.sim.step.remote(action_index))
                    
                if j == len(ready_actions) - 1:
                    self._history_renders.append({
                        **self._render(init_obs=False),
                        "response": replay_response,
                    })
                    self.replay_trace.append(
                        attach_model_observation(
                            ray.get(
                                self.sim.get_physical_state_signature.remote()
                            ),
                            self._history_renders[-1],
                        )
                    )
                    
                    if self.config.save_as_video:
                        self._save_as_video_raw[-1]["response"] = replay_response
                        self._save_as_video_raw.append({
                            "render": self._history_renders[-1],
                            "metrics": self._get_metrics(),
                        })

        if self.config.strict_replay_validation:
            if not self.config.expected_replay_trace:
                raise RuntimeError(
                    "strict replay validation requires expected_replay_trace"
                )
            assert_replay_traces_match(
                self.config.expected_replay_trace,
                self.replay_trace,
            )
        locations = ray.get(self.sim.get_locations.remote())
        self.history_locations = locations["locations"]
        gt_locations = locations["gt_locations"]
        self.gt_locations = gt_locations
        if self.config.strict_replay_validation:
            # RBS prefixes are sampled policy trajectories, not prefixes of the
            # expert reference path.  They can therefore be longer than the
            # expert trajectory.  Exact replay has already been verified above
            # against the recorded physical/model-observation trace, which is
            # the correct invariant for an RBS start state.
            print(
                "Strict replay trace validated; skipping expert-trajectory "
                f"length check (replay_locations={len(self.history_locations)}, "
                f"gt_locations={len(gt_locations)})."
            )
        else:
            assert len(self.history_locations) <= len(gt_locations)

            # assert np.allclose(self.history_locations, gt_locations[:len(self.history_locations)])
            mean_diff = np.linalg.norm(
                self.history_locations
                - gt_locations[: len(self.history_locations)],
                ord=2,
            ).mean()
            print(
                "Mean difference between history locations and gt locations: "
                f"{mean_diff:.4f}"
            )
    
        return ray.get(self.sim.save_current_state.remote())
        
        
    def reset(self, seed=None):
        assert len(self._history_renders) == len(self.replay_action_groups) + 1
        if self.config.save_as_video:
            self._save_as_video_raw = self._save_as_video_raw[:len(self._history_renders)]
            
        assert self._start_step == len(self.config.history_actions) + 1, f"Start step {self._start_step} does not match history actions length {len(self.config.history_actions)}"
        self._current_local_step = 0
        self._current_local_turn = 0
        self._episode_start_time = time.time()
        self._success = False
        self._gen_traj = []
        self._reward_list = []
        self._structural_cursor = self._structural_prefix_cursor
        self._structural_events = []
        self._structural_terminal_events = []

        ray.get(self.sim.load_state.remote(self.initial_state_id))
        self._recovery_checkpoints = {}
        if self.config.enable_state_checkpointing:
            self._record_local_checkpoint(self.initial_state_id)

        metrics = self._get_metrics()
        self._rollout_start_distance = float(metrics["distance_to_goal"])
        info = {
            "state_id": self.initial_state_id if self.config.enable_state_checkpointing else None,
            "distance_to_goal": metrics["distance_to_goal"],
            "env_local_step": self._current_local_step,
            "env_local_turn": self._current_local_turn,
            "sample_state_type": self.config.sample_state_type,
            "replay_history_actions": list(self.config.history_actions),
            "replay_action_groups": deepcopy(self.replay_action_groups),
            "replay_responses": list(self.replay_responses),
            "replay_trace": deepcopy(self.replay_trace),
            "replay_state_key": self.replay_trace[-1]["state_key"],
        }
        navigation_state = self._get_navigation_state(metrics)
        if navigation_state is not None:
            info["navigation_state"] = navigation_state
        if self.config.enable_structural_milestones:
            info["structural_milestones"] = self._structural_milestone_info()
        return self._history_renders, info

    def _record_local_checkpoint(self, state_id):
        self._recovery_checkpoints[state_id] = {
            "current_local_step": self._current_local_step,
            "current_local_turn": self._current_local_turn,
            "gen_traj": deepcopy(self._gen_traj),
            "reward_list": list(self._reward_list),
            "success": self._success,
            "save_as_video_raw": deepcopy(self._save_as_video_raw) if self.config.save_as_video else None,
            "structural_cursor": int(self._structural_cursor),
            "structural_events": deepcopy(self._structural_events),
            "structural_terminal_events": deepcopy(
                self._structural_terminal_events
            ),
        }

    def _save_recovery_checkpoint(self):
        state_id = ray.get(self.sim.save_current_state.remote())
        self._record_local_checkpoint(state_id)
        return state_id

    def restore_state(self, state_id):
        if not self.config.enable_state_checkpointing:
            raise RuntimeError("State checkpointing is disabled for this environment")
        if state_id not in self._recovery_checkpoints:
            raise KeyError(f"Unknown recovery state ID: {state_id}")

        ray.get(self.sim.load_state.remote(state_id))
        state = self._recovery_checkpoints[state_id]
        self._current_local_step = state["current_local_step"]
        self._current_local_turn = state["current_local_turn"]
        self._gen_traj = deepcopy(state["gen_traj"])
        self._reward_list = list(state["reward_list"])
        self._success = state["success"]
        self._structural_cursor = int(
            state.get("structural_cursor", self._structural_prefix_cursor)
        )
        self._structural_events = deepcopy(
            state.get("structural_events", [])
        )
        self._structural_terminal_events = deepcopy(
            state.get("structural_terminal_events", [])
        )
        self._episode_start_time = time.time()
        if self.config.save_as_video:
            self._save_as_video_raw = deepcopy(state["save_as_video_raw"])

        metrics = self._get_metrics()
        info = {
            "state_id": state_id,
            "distance_to_goal": metrics["distance_to_goal"],
            "env_local_step": self._current_local_step,
            "env_local_turn": self._current_local_turn,
        }
        navigation_state = self._get_navigation_state(metrics)
        if navigation_state is not None:
            info["navigation_state"] = navigation_state
        if self.config.enable_structural_milestones:
            info["structural_milestones"] = self._structural_milestone_info()
        return info

    def _structural_milestone_info(self, events_this_turn=None):
        return {
            "planner_version": PLANNER_VERSION,
            "planned_count": int(len(self.structural_milestones)),
            "prefix_completed_count": int(self._structural_prefix_cursor),
            "completed_count": int(self._structural_cursor),
            "next_index": int(self._structural_cursor),
            "plan": deepcopy(self.structural_milestones),
            "events": deepcopy(self._structural_events),
            "independent_terminal_edges": bool(
                self.config.structural_independent_terminal_edges
            ),
            "terminal_prefix_goal_entry": bool(
                self._structural_terminal_prefix_entry
            ),
            "terminal_events": deepcopy(self._structural_terminal_events),
            "events_this_turn": deepcopy(events_this_turn or []),
        }

    def _advance_independent_terminal_edges(
        self,
        *,
        metrics,
        task_success,
        action_count,
    ):
        """Record the terminal capability independently of the GT cursor.

        A valid policy may reach the destination by a route that never enters
        the radius of an intermediate GT polyline waypoint.  Terminal events
        therefore live in a separate ordered list and cannot unblock, skip,
        or otherwise reinterpret the historical route-milestone cursor.
        """

        if not self.config.structural_independent_terminal_edges:
            return []
        existing_types = {
            str(event.get("type", ""))
            for event in self._structural_terminal_events
        }
        decision_turn = len(self._gen_traj)
        output = []

        def append_terminal(milestone_type, distance):
            milestone = next(
                row
                for row in self.structural_milestones
                if str(row["type"]) == milestone_type
            )
            event = {
                "milestone_index": int(milestone["milestone_index"]),
                "type": milestone_type,
                "route_s": float(milestone["route_s"]),
                "decision_turn": int(decision_turn),
                "env_local_turn": int(self._current_local_turn),
                "env_local_step": int(self._current_local_step),
                "action_count": int(action_count),
                "geodesic_distance_m": float(distance),
            }
            self._structural_terminal_events.append(event)
            output.append(event)
            existing_types.add(milestone_type)

        if (
            "goal_entry" not in existing_types
            and bool(metrics["orcale_success"])
        ):
            append_terminal("goal_entry", metrics["distance_to_goal"])
        if "correct_stop" not in existing_types and bool(task_success):
            # Habitat success implies a valid goal entry, but keep this
            # fail-closed in case a future metric implementation changes.
            if (
                "goal_entry" not in existing_types
                and not self._structural_terminal_prefix_entry
            ):
                append_terminal("goal_entry", metrics["distance_to_goal"])
            append_terminal("correct_stop", 0.0)
        return output

    def _advance_structural_milestones(
        self,
        *,
        metrics,
        task_success,
        action_count,
    ):
        if not self.config.enable_structural_milestones:
            return []
        terminal_events = self._advance_independent_terminal_edges(
            metrics=metrics,
            task_success=task_success,
            action_count=action_count,
        )
        events = []
        decision_turn = len(self._gen_traj)
        while self._structural_cursor < len(self.structural_milestones):
            milestone = self.structural_milestones[self._structural_cursor]
            milestone_type = str(milestone["type"])
            if (
                self.config.structural_independent_terminal_edges
                and milestone_type in {"goal_entry", "correct_stop"}
            ):
                # Terminal progress is deliberately not allowed to mutate the
                # ordered GT-route cursor.  The independent event list above
                # is the sole V16 source for the terminal edge.
                break
            distance = math.inf
            if milestone_type == "correct_stop":
                reached = bool(task_success)
                if reached:
                    distance = 0.0
            elif milestone_type == "goal_entry":
                reached = bool(metrics["orcale_success"])
                distance = float(metrics["distance_to_goal"])
            else:
                distance = ray.get(
                    self.sim.geodesic_distance_to.remote(
                        milestone["position"]
                    )
                )
                reached = (
                    math.isfinite(float(distance))
                    and float(distance)
                    <= float(self.config.structural_reach_radius_m)
                )
            if not reached:
                break
            event = {
                "milestone_index": int(milestone["milestone_index"]),
                "type": milestone_type,
                "route_s": float(milestone["route_s"]),
                "decision_turn": int(decision_turn),
                "env_local_turn": int(self._current_local_turn),
                "env_local_step": int(self._current_local_step),
                "action_count": int(action_count),
                "geodesic_distance_m": float(distance),
            }
            self._structural_events.append(event)
            events.append(event)
            self._structural_cursor += 1
        return events + terminal_events

    def step(self, response: str):
        self._current_local_turn += 1
        rst = self.parse_func(
            response=response,
            special_token_list=[],
            action_sep=self.config.action_sep,
            max_actions=self.config.max_actions_per_step,
        )
        
        format_correct = len(rst['actions']) > 0 and rst.get("format_correct", True)
        parsed_action_list = [] # each element is a tuple of (action_name, action_value, action_str)
        
        for action in rst['actions']:
            try:
                action_name, action_value = parse_action(action, action_space=self.config.action_space)

                parsed_action_list.append((action_name, action_value, action))
            except ValueError as e:
                print(f"Failed to parse action: {action}. Error: {e}")
                parsed_action_list.append((None, None, action))
                format_correct = False
        
        reward = 0.0    # step reward
        done = False    # whether the episode is over
        success = False # whether the episode is successful (reached the goal)
        end_reason = '' # reason for ending the episode
        
        reward_components = {
            "success_reward": 0.0,
            "ndtw_reward": 0.0,
        }
                
        def set_ending_signals(is_goal_reached, reason):
            nonlocal done, success, reward, end_reason
            end_reason = reason
            done = True
            success = is_goal_reached
            
            metr = self._get_metrics(return_gen_ndtw=True)
            ndtw = metr['gen_ndtw']
            # sometimes d2g goes inf. we need to be careful with that
            d2g = metr["distance_to_goal"]
            if math.isinf(d2g):
                print("Warning: distance to goal is inf")
            
            if self.config.reward_type == REWARD_SUCCESS:
                reward_components["success_reward"] = is_goal_reached * self.config.success_reward_base
                reward_components["ndtw_reward"] = 0.0
                
            elif self.config.reward_type == REWARD_WEIGHTED_SUCCESS:
                reward_components["success_reward"] = is_goal_reached * self.config.success_reward_base * (1 - min(d2g / 3.0, 1))
                reward_components["ndtw_reward"] = 0.0
                
            elif self.config.reward_type == REWARD_SUCCESS_NDTW:
                reward_components["success_reward"] = is_goal_reached * self.config.success_reward_base
                if reason in [REASON_SUCCESS, REASON_GOAL_NOT_REACHED]:
                    reward_components["ndtw_reward"] = ndtw * self.config.ndtw_reward_base
                else:
                    reward_components["ndtw_reward"] = 0.0
                    
            elif self.config.reward_type == REWARD_WEIGHTED_SUCCESS_NDTW:
                reward_components["success_reward"] = is_goal_reached * self.config.success_reward_base * (1 - min(d2g / 3.0, 1))
                if reason in [REASON_SUCCESS, REASON_GOAL_NOT_REACHED]:
                    reward_components["ndtw_reward"] = ndtw * self.config.ndtw_reward_base
                else:
                    reward_components["ndtw_reward"] = 0.0
            else:
                raise ValueError(f"Unknown reward type: {self.config.reward_type}")
            
            reward += sum(reward_components.values())
            assert isinstance(reward, (int, float)) and not math.isnan(reward)
            self._reward_list.append(reward)
        
        if self._current_local_turn > self.config.turn_budget:
            set_ending_signals(
                is_goal_reached=False,
                reason=REASON_EPISODE_TURNS_EXCEEDED,
            )  
        elif not format_correct:
            set_ending_signals(
                is_goal_reached=False, 
                reason=REASON_FORMAT_MISMATCH
            )
        else:
            assert len(parsed_action_list) <= self.config.get('max_actions_per_step')
            for action_name, action_value, action_str in parsed_action_list:
                
                assert action_name is not None
                
                self._current_local_step += 1
                
                # For sake of efficiency, we don't execute the stop action in the simulator.
                if action_name != STOP:
                    self._execute_action(action_name, action_value)
                
                # Check whether the conditions of terminating the episode are met
                if action_name == STOP:
                    metr = self._get_metrics()
                    orcale_success = metr['orcale_success'] 
                               
                    if orcale_success:
                        # successfully reached the goal
                        set_ending_signals(
                            is_goal_reached=True, 
                            reason=REASON_SUCCESS, 
                        )
                    else:
                        # stopped but goal not reached
                        set_ending_signals(
                            is_goal_reached=False, 
                            reason=REASON_GOAL_NOT_REACHED
                        )
                elif (
                    self._current_local_step >= self.config.step_budget
                    if self.config.strict_budget_enforcement
                    else self._current_local_step > self.config.step_budget
                ):
                    # episode length exceeded
                    set_ending_signals(
                        is_goal_reached=False,
                        reason=REASON_EPISODE_STEPS_EXCEEDED,
                    )
                
                # Terminate the episode if `done` is set to True (by the set_ending_signals function)
                if done:
                    break

            if (
                self.config.strict_budget_enforcement
                and not done
                and self._current_local_turn >= self.config.turn_budget
            ):
                set_ending_signals(
                    is_goal_reached=False,
                    reason=REASON_EPISODE_TURNS_EXCEEDED,
                )
    
        # Format reward
        if format_correct:
            reward += self.config.format_reward
       
        # Update info dict
        metrics = self._get_metrics()
        distance_to_goal = metrics['distance_to_goal']
        orcale_success = metrics['orcale_success']
        navigation_state = self._get_navigation_state(metrics)
        structural_events_this_turn = self._advance_structural_milestones(
            metrics=metrics,
            task_success=success,
            action_count=len(rst.get("actions", [])),
        )
        
        render_result = self._render()
        physical_state_signature = None
        if self.config.enable_rbs_trace:
            physical_state_signature = attach_model_observation(
                ray.get(self.sim.get_physical_state_signature.remote()),
                render_result,
            )

        self._gen_traj.append({
            "response": response,
            "extracted_actions": rst['actions'],
            "reward": reward,
            "done": done,
            "task_success": success,
            "distance_to_goal": float(distance_to_goal),
            "oracle_success": bool(orcale_success),
            "env_local_step": int(self._current_local_step),
            "env_local_turn": int(self._current_local_turn),
            "physical_state_signature": physical_state_signature,
            "structural_milestone_events": deepcopy(
                structural_events_this_turn
            ),
        })
        
        info = {
            **rst,

            # outcome of this step
            "done": done,
            "task_success": success,
            "end_reason": end_reason,

            # latest metrics
            "distance_to_goal": distance_to_goal,
            "orcale_success": orcale_success,

            # episode metadata
            "episode_id": self.config.episode_id,
            "data_source": self.config.data_source,
            "split": self.config.split,
            "action_space": self.config.action_space,
            "instruction": self.instruction,
            "sample_state_type": self.config.sample_state_type,
            "rollout_start_distance": self._rollout_start_distance,
            "replay_history_actions": list(self.config.history_actions),
            "replay_action_groups": deepcopy(self.replay_action_groups),
            "replay_responses": list(self.replay_responses),
            "replay_trace": deepcopy(self.replay_trace),
            "replay_state_key": self.replay_trace[-1]["state_key"],
            # Current generated state (unlike replay_state_key, which refers
            # only to the installed history prefix).  Causal-RACT uses this
            # exact rendered/physical signature to fail closed before two
            # siblings are allowed to branch.
            "physical_state_signature": physical_state_signature,

            # step counters
            "env_local_step": self._current_local_step,
            "env_local_turn": self._current_local_turn,
            "env_global_step": self._current_local_step + len(self.config.history_actions), # count gt and gen actions
            "episode_elapsed_seconds": time.time() - self._episode_start_time,
            "global_start_step": self._start_step,

            # budgets
            "step_budget": self.config.step_budget,
            "turn_budget": self.config.turn_budget,

            # rewards
            "total_reward": sum(self._reward_list),
            "reward_components": reward_components,

            # trajectory generated so far
            "gen_traj": self._gen_traj,
        }
        if self.config.enable_state_checkpointing and not done:
            info["state_id"] = self._save_recovery_checkpoint()
        else:
            info["state_id"] = None
        if navigation_state is not None:
            info["navigation_state"] = navigation_state
        if self.config.enable_structural_milestones:
            info["structural_milestones"] = self._structural_milestone_info(
                structural_events_this_turn
            )
                
        if self.config.save_as_video:
            self._save_as_video_raw[-1]["response"] = response
            self._save_as_video_raw.append({
                "render": render_result,
                "metrics": self._get_metrics(),
            })
            if done:
                video_path = self._save_as_video(self._save_as_video_raw, success)
                info['saved_video_path'] = video_path
        
        return render_result, reward, done, info
    
    def _save_as_video(self, dict_list, success):
        if not self.config.save_as_video:
            return
        
        assert len(dict_list) > len(self._history_renders)
        
        n_total_steps = len(dict_list) - 1
        n_gt_steps = len(self._history_renders) - 1 
        n_gen_steps = n_total_steps - n_gt_steps
        
        video_path = os.path.join(self.save_video_dir, self.config.experiment_name, self.config.data_source, str(self.config.episode_id))
        if success:
            video_path = os.path.join(video_path, "success")
        else:
            video_path = os.path.join(video_path, "failure")

        os.makedirs(video_path, exist_ok=True)

        video_path = os.path.join(video_path,
            f"{n_total_steps}={n_gt_steps}+{n_gen_steps}_{int(time.time())}.mp4"
        )

        video_frames = []
        for i, item in enumerate(self._save_as_video_raw, 1):
            
            if i < len(self._save_as_video_raw):
                response = item["response"]
                
                if i <= n_gt_steps:
                    img_text = f"[GT] {response}"
                else:
                    img_text = f"[Gen] {response}"
                
                user_text = item['render']['obs_str']
                assistant_text = img_text
            else:
                user_text = ''
                assistant_text = ''
                    
            status = {
                'Distance2Goal': f"{item['metrics']['distance_to_goal']:.2f}m", 
                'Path Length': f"{item['metrics']['path_length']:.2f}m",
                'nDTW': f"{item['metrics']['ndtw']:.2f}", 
                'Step': f"{i}/{n_total_steps}" if i <= n_total_steps else "done",
            }
                
            output_im = np.array(item["render"]["multi_modal_data"][self.config.image_placeholder][0])
            render_img = render_frame_pil(
                image_np=output_im,
                status_info=status,
                instruction=self.instruction,
                user_text=user_text,
                assistant_text=assistant_text,
                image_width=640,
                image_height=480,
                text_width=640,
                font_path=os.path.join(os.path.dirname(__file__), "resources/NotoSans-Regular.ttf"),
                bold_font_path=os.path.join(os.path.dirname(__file__), "resources/NotoSans-Bold.ttf"),
            )
            video_frames.append(render_img)
            
        video_frames = np.array(video_frames)
        save_video(video_frames, video_path, fps=1)
        print(f"Video saved to {video_path}")
        return video_path

    def close(self):
        raise NotImplementedError("VLNCEEnv close method should not be called directly. Should be handled by the resource pool.")
        # self.env.close()

    def _execute_action(self, action_name, action_value):
        assert action_name in ACTION_LOOKUP, f"Invalid action name: {action_name}"
        action_index = ACTION_LOOKUP[action_name]
        if action_name == STOP:
            assert False, "Stop action should not be executed"
        elif action_name == MOVE_FORWARD:
            assert action_value in [25, 50, 75]
            for _ in range(action_value // 25):
                ray.get(self.sim.step.remote((action_index)))
        elif action_name == TURN_LEFT or action_name == TURN_RIGHT:
            if self.config.action_space == "r2r":
                assert action_value in [15, 30, 45], "Turn left/right action should be 15, 30 or 45 degrees"
                for _ in range(action_value // 15):
                    ray.get(self.sim.step.remote(action_index))
            elif self.config.action_space == "rxr":
                assert action_value in [30, 60, 90], "Turn left/right action should be 30, 60 or 90 degrees"
                for _ in range(action_value // 30):
                    ray.get(self.sim.step.remote(action_index))
            else:
                assert False, f"Unknown action space: {self.config.action_space}"
        
    def _get_metrics(self, return_gen_ndtw=False):
        all_metrics = ray.get(self.sim.get_metrics.remote())
        distance_to_goal = all_metrics['distance_to_goal']
        oracle_success = distance_to_goal <= 3.0
        metrics = {
            "orcale_success": oracle_success,
            "distance_to_goal": distance_to_goal,
            "ndtw": all_metrics['ndtw'],
            "path_length": all_metrics['path_length'],
            
        }
        if return_gen_ndtw:
            locations = ray.get(self.sim.get_locations.remote())
            gt_locations_remain = locations["gt_locations"][len(self.history_locations):]
            gen_locations = locations["locations"][len(self.history_locations):]
            if len(gt_locations_remain) == 0 and len(gen_locations) == 0:
                gen_nDTW = 1.0
            elif len(gt_locations_remain) == 0:
                gen_nDTW = 0.0
            elif len(gen_locations) == 0:
                gen_nDTW = 0.0
            else:
                dtw_distance = fastdtw(gen_locations, gt_locations_remain, dist=euclidean_distance)[0]
                gen_nDTW = np.exp(
                    -dtw_distance
                    / (len(gt_locations_remain) * 3.0)
                )
                # self._config.SUCCESS_DISTANCE = 3.0
            metrics.update({
                "gen_ndtw": gen_nDTW,
            })
        
        return metrics

    def _get_navigation_state(self, metrics=None):
        if not (
            self.config.enable_navigation_state
            or self.config.enable_navigation_state_prompt
        ):
            return None
        if metrics is None:
            metrics = self._get_metrics()
        distance_to_goal = metrics["distance_to_goal"]
        try:
            state = ray.get(
                self.sim.get_navigation_state.remote(
                    distance_to_goal=distance_to_goal,
                    success_distance=3.0,
                    target_lookahead_m=self.config.navigation_state_target_lookahead_m,
                    on_route_threshold_m=self.config.navigation_state_on_route_threshold_m,
                    off_route_threshold_m=self.config.navigation_state_off_route_threshold_m,
                )
            )
            if self.config.enable_clause_state:
                state = attach_clause_label(state, self.subgoals)
            return state
        except Exception as exc:
            print(f"Warning: failed to compute navigation state: {exc}")
            stop_readiness = (
                "stop_yes"
                if math.isfinite(float(distance_to_goal)) and float(distance_to_goal) <= 3.0
                else "stop_no"
            )
            fallback_state = {
                "progress_ratio": 0.0,
                "progress_bucket": "P?",
                "route_offset_m": float("inf"),
                "route_offset": "unknown",
                "target_direction": "unknown",
                "stop_readiness": stop_readiness,
                "nearest_index": -1,
                "target_index": -1,
                "path_length": 0,
                "distance_to_goal": float(distance_to_goal),
            }
            if self.config.enable_clause_state:
                fallback_state = attach_clause_label(fallback_state, self.subgoals)
            return fallback_state
    
    def _render(self, init_obs=False):
        """
        Render the environment as an observation.
        
        This method creates either a text representation or an image of the environment
        state, depending on the configured render mode. It formats the observation string
        based on whether this is the initial observation or a subsequent one.
        
        Returns:
            Dict: Observation dictionary containing:
                - "obs_str": String observation for the LLM
                - "multi_modal_data": Optional dictionary with image data for vision mode
        """
        if init_obs:
            assert len(self._history_renders) == 0
        img_placeholder = self.config.get("image_placeholder", "<image>")
        
        # Get format prompt without examples for action/init templates
        format_prompt_text = self.format_prompt_func(
            max_actions_per_step=self.config.max_actions_per_step,
            action_sep=self.config.action_sep,
            add_example=False,
        ) 
        navigation_state_text = ""
        if (
            self.config.enable_navigation_state_prompt
            and self.config.navigation_state_prompt_source == "oracle_label"
        ):
            navigation_state = self._get_navigation_state()
            if navigation_state is not None:
                navigation_state_text = (
                    "\n"
                    + format_navigation_state_token(navigation_state)
                    + "\nDiagnostic oracle-state guidance: stay on route, recover toward the target direction, and only stop when stop_readiness=stop_yes."
                )
        subgoals_text = ""
        if self.config.enable_subgoal_prompt:
            subgoals_text = "\n" + format_subgoals_block(self.subgoals)
        predicted_state_text = ""
        if self.config.enable_predicted_state_action_prompt:
            predicted_state_text = (
                "\n"
                + predicted_state_action_prompt(
                    max_actions_per_step=self.config.max_actions_per_step,
                    action_sep=self.config.action_sep,
                    use_clause_state=self.config.enable_clause_state,
                )
            )
        
        frame = ray.get(self.sim.get_sensor_observations.remote())['rgb'][:,:,:-1]
        frame = np.copy(frame)
        multi_modal_data = {
            img_placeholder: [convert_numpy_to_PIL(frame)]
        }
        
        if init_obs:
            obs_str = init_observation_template(
                observation=img_placeholder,
                instruction=self.instruction,
            ) + subgoals_text + navigation_state_text + predicted_state_text + "\n" + format_prompt_text
        else:
            obs_str = action_template(
                observation=img_placeholder,
                instruction=self.instruction,
            ) + subgoals_text + navigation_state_text + predicted_state_text + "\n" + format_prompt_text
        
        return {
            "obs_str": obs_str,
            "multi_modal_data": multi_modal_data
        }
