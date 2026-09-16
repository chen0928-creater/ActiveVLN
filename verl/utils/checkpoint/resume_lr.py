"""Explicit, opt-in constant learning-rate override after full-state restore."""

import math


def assert_constant_lr(optimizer, scheduler, target):
    target = float(target)
    values = [group["lr"] for group in optimizer.param_groups]
    values += list(scheduler.get_last_lr())
    if not values or any(not math.isclose(float(v), target, rel_tol=1e-12, abs_tol=0.0) for v in values):
        raise RuntimeError(f"Resumed LR drift: expected {target:.9e}, observed {values}")


def override_resumed_constant_lr(optimizer, scheduler, target, warmup_style):
    """Keep Adam moments, scheduler position and RNG; change only LR fields."""
    target = float(target)
    if not math.isfinite(target) or target <= 0:
        raise ValueError("resume_lr must be finite and positive")
    if warmup_style != "constant" or not hasattr(scheduler, "lr_lambdas"):
        raise ValueError("resume_lr is supported only for the constant LambdaLR schedule")
    if any(fn(scheduler.last_epoch) != 1.0 or fn(scheduler.last_epoch + 1) != 1.0
           for fn in scheduler.lr_lambdas):
        raise ValueError("Cannot override a scheduler still in warmup")
    before = [float(group["lr"]) for group in optimizer.param_groups]
    for group in optimizer.param_groups:
        group["lr"] = target
        group["initial_lr"] = target
    scheduler.base_lrs = [target] * len(optimizer.param_groups)
    scheduler._last_lr = [target] * len(optimizer.param_groups)
    assert_constant_lr(optimizer, scheduler, target)
    return {"previous_lrs": before, "lr": target, "scheduler_epoch": scheduler.last_epoch}
