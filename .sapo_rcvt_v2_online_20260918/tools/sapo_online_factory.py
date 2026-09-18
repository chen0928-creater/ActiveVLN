"""Versioned online head factory; preserves all previous scalar/categorical arms."""
from tools.sapo_cvt_probe import make_model as original_factory,ARMS as ORIGINAL_ARMS
from verl.trainer.ppo.sapo_residual_transport import ResidualOutcomeCritic

ARMS=(*ORIGINAL_ARMS,'residual_transport')


def make_model(arm,delta,scale,constant,prior):
    if arm=='residual_transport':
        return ResidualOutcomeCritic(scale,prior,shared_encoder=True)
    return original_factory(arm,delta,scale,constant,prior)
