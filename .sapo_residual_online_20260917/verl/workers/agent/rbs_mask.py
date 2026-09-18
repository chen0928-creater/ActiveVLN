import torch


def assert_no_replay_prefix_loss(
    policy_mask: torch.Tensor,
    replay_prefix_mask: torch.Tensor,
    *,
    context: str,
) -> None:
    if policy_mask.shape != replay_prefix_mask.shape:
        raise RuntimeError(
            f"{context}: mask shape mismatch: policy={tuple(policy_mask.shape)} "
            f"replay={tuple(replay_prefix_mask.shape)}"
        )
    overlap = policy_mask.bool() & replay_prefix_mask.bool()
    if torch.any(overlap):
        raise RuntimeError(
            f"{context}: {int(overlap.sum().item())} replay prefix tokens "
            "entered the policy loss mask"
        )
