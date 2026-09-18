"""Extra small-head updates; no actor graph, fresh rollout, or target changes."""


def replay_head(critic,cache,episode_count,updates,device):
    if not 0<=updates<=7 or not cache:
        raise ValueError('Invalid bounded critic replay')
    if sum(len(batch['sapo_turn_mask']) for _,batch in cache)!=episode_count:
        raise ValueError('Replay must preserve full local minibatch episode weighting')
    norms=[]
    saved_rho=critic.rho
    critic.rho=0.
    try:
        for _ in range(updates):
            critic.optimizer.zero_grad(set_to_none=True)
            for features,b in cache:
                if any(x.requires_grad or x.grad_fn is not None for x in features):
                    raise RuntimeError('Head replay cache still contains actor graph')
                b={k:v.to(device) for k,v in b.items()}
                vh,qh=(x.to(device) for x in features)
                v,q=critic.forward(vh,qh,b['sapo_turn_mask'].bool())
                loss=critic.loss_per_episode(v,q,b).sum()/episode_count
                if not loss.isfinite():raise FloatingPointError('Nonfinite replay loss')
                loss.backward()
            norms.append(critic.step())
    finally:
        critic.rho=saved_rho
    return norms
