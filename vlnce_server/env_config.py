from dataclasses import dataclass, fields,field
from typing import Any, Optional, List
import hashlib
import json
from .constants import REWARD_SUCCESS

@dataclass
class VLNCEEnvConfig:
    # properties below should have the default value
    env_name: str = "vlnce"
    prompt_format: str = "no_think" 
    max_actions_per_step: int = 3 
    action_sep: str = ","
    image_placeholder: str = "<image>"
    special_token_list: Optional[List[str]] = field(default_factory=lambda: ["<think>", "</think>", "<answer>", "</answer>"])

    # episode dependent properties
    episode_id: int = 1
    history_actions: List[str] = field(default_factory=list)
    history_action_groups: List[List[str]] = field(default_factory=list)
    history_responses: List[str] = field(default_factory=list)
    expected_replay_trace: List[dict[str, Any]] = field(default_factory=list)
    strict_replay_validation: bool = False
    sample_state_type: str = "normal"
    data_source: str = "r2r"
    # Dataset episode IDs are only unique inside a split.  Keep the split in
    # the environment identity so train and val_unseen can never alias.
    split: str = "train"
    action_space: str = "r2r"
    step_budget: int = 0
    turn_budget: int = 0
    
    # reward settings
    reward_type: str = REWARD_SUCCESS
    success_reward_base: float = 10.0
    ndtw_reward_base: float = 5.0
    format_reward: float = 0

    # utility settings
    experiment_name: str = "expr"
    save_as_video: bool = False
    enable_state_checkpointing: bool = False
    enable_navigation_state: bool = False
    enable_navigation_state_prompt: bool = False
    enable_predicted_state_action_prompt: bool = False
    enable_clause_state: bool = False
    enable_subgoal_prompt: bool = False
    enable_rbs_trace: bool = False
    # Structural milestone credit is training-only supervision.  It changes
    # neither the policy prompt nor official evaluation behavior.
    enable_structural_milestones: bool = False
    # V16 records goal-entry and successful-STOP as an independent terminal
    # edge.  Otherwise an alternate valid route can reach the goal while an
    # unmatched GT-route waypoint keeps the ordered milestone cursor blocked.
    # This is opt-in so historical V9/V15 runs retain byte-for-byte metadata.
    structural_independent_terminal_edges: bool = False
    structural_resample_spacing_m: float = 0.25
    structural_turn_lookaround_m: float = 0.75
    structural_turn_threshold_deg: float = 35.0
    structural_post_turn_offset_m: float = 0.625
    structural_min_spacing_m: float = 1.5
    structural_max_spacing_m: float = 4.0
    structural_reach_radius_m: float = 1.0
    structural_goal_radius_m: float = 3.0
    strict_budget_enforcement: bool = False
    max_subgoals: int = 8
    navigation_state_prompt_source: str = "none"
    navigation_state_target_lookahead_m: float = 1.5
    navigation_state_on_route_threshold_m: float = 0.5
    navigation_state_off_route_threshold_m: float = 1.5

    def get(self, key, default=None):
        return getattr(self, key, default)
    
    def config_id(self) -> str:
        # Environment reuse is safe only when every behavior-affecting field is
        # identical.  In particular, never reuse a normal-start environment for
        # an RBS prefix or across different rollout/reward budgets.
        config_values = {
            config_field.name: getattr(self, config_field.name)
            for config_field in fields(self)
        }
        id_str = hashlib.sha256(
            json.dumps(config_values, sort_keys=True).encode()
        ).hexdigest()
        return f"VLNCEEnvConfig({id_str})"

    @property
    def cache_key(self):
        cache_fields = ["data_source", "split", "episode_id"]
        id_str = {field.name: getattr(self, field.name) for field in fields(self) if field.name in cache_fields}
        id_str = hashlib.sha256(json.dumps(id_str, sort_keys=True).encode()).hexdigest()
        return str(id_str)

if __name__ == "__main__":
    config = VLNCEEnvConfig()
    print(config.config_id())
