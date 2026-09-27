"""Read-only causal pre-action token windows for frozen representation probes."""
import torch


def gather_window(hidden,starts,attention_mask,turn_mask,k=16):
    if hidden.ndim!=3 or starts.shape!=turn_mask.shape or k<1:
        raise ValueError('Invalid window inputs')
    indices=starts[...,None]+torch.arange(-k,0,device=starts.device)
    rows=torch.arange(hidden.shape[0],device=hidden.device)[:,None,None]
    valid=(indices>=0)&(indices<hidden.shape[1])&turn_mask[...,None]
    safe=indices.clamp(0,hidden.shape[1]-1)
    valid=valid&attention_mask[rows,safe].bool()
    if torch.any(turn_mask&~valid.any(-1)):
        raise ValueError('No valid causal context tokens')
    if torch.any(turn_mask & (starts>hidden.shape[1])):
        raise ValueError('Action boundary outside context')
    return hidden[rows,safe]*valid[...,None],valid
