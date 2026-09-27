"""Fit the existing shared V/Q contrast on frozen TRAIN features, not a policy.

Fixed hyperparameters and episode-level hash split; the holdout never enters
optimization, normalization, early stopping or checkpoint selection. This is
MC regression capacity/calibration evidence, not an SR evaluation or a TD test.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch


def episode_split(episode_id):
    return 'holdout' if int(hashlib.sha256(('2026:r2r:train:' + str(episode_id)).encode()).hexdigest(), 16) % 4 == 0 else 'fit'


def regression_metrics(prediction, target, weights, constant):
    p, y, w = [a.double() for a in (prediction, target, weights)]
    w = w / w.sum()
    mean = lambda a: float((a * w).sum())
    variance = mean((y - mean(y)).square())
    residual = y-p
    mse = mean(residual.square())
    baseline = mean((y-constant).square())
    pvar = mean((p-mean(p)).square())
    corr = mean((y-mean(y))*(p-mean(p))) / max((variance*pvar)**.5, 1e-12)
    return dict(mse=mse, constant_mse=baseline, skill_vs_fit_mean=1-mse/baseline if baseline > 1e-12 else 0.,
                explained_variance=1-mean((residual-mean(residual)).square())/variance if variance > 1e-12 else 0.,
                pearson=corr, prediction_mean=mean(p), prediction_std=pvar**.5,
                target_mean=mean(y), target_std=variance**.5, turns=int(y.numel()))


def pack(records):
    # Each trajectory has equal total weight; adjacent turns are not independent samples.
    return dict(
        vh=torch.cat([r['vh'] for r in records]), qh=torch.cat([r['qh'] for r in records]),
        y=torch.cat([r['target'] for r in records]), done=torch.cat([r['done'] for r in records]),
        w=torch.cat([torch.full_like(r['target'], 1/len(r['target'])) for r in records]),
    )


def fit_contrast(features, initial_delta, r_max, temperature, iterations=300):
    # Diagonal feature scaling is fitted on the FIT split only. It is a
    # reparameterization of the original bias-free contrast, not an extra head.
    h = torch.cat([features['vh'], features['qh']])
    y = torch.cat([features['y'], features['y']])
    w = torch.cat([features['w'], features['w']]); w = w / w.sum()
    scale = h.square().mean(0).sqrt().clamp_min(.01)
    x = h / scale
    initial = initial_delta * scale
    parameter = torch.nn.Parameter(initial.clone())
    optimizer = torch.optim.Adam([parameter], lr=1e-4)
    curve = []
    for step in range(iterations+1):
        prediction = r_max * (x @ parameter / temperature).clamp(-1, 1)
        mse = ((prediction-y).square()*w).sum()
        loss = mse / r_max**2 + 1e-3 * (parameter-initial).square().sum()
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite contrast regression loss')
        if step in (0, 1, 10, 50, 100, iterations):
            curve.append(dict(iteration=step, fit_mse=float(mse.detach())))
        if step < iterations:
            optimizer.zero_grad(); loss.backward(); optimizer.step()
    return (parameter.detach()/scale), curve


def report(run, expected_batches):
    records, initial = [], None
    for batch in range(1, expected_batches+1):
        for rank in range(2):
            path = run / f'checkpoints/critic_features/batch{batch:03d}_rank{rank}.pt'
            shard = torch.load(path, map_location='cpu', weights_only=False)
            if shard['policy_weight_version'] != 0:
                raise RuntimeError('Probe policy changed')
            if initial is None:
                initial = shard['delta']
                r_max, temperature = shard['r_max'], shard['temperature']
            torch.testing.assert_close(initial, shard['delta'], atol=0, rtol=0)
            records.extend(shard['records'])
    if len(records) != expected_batches*8:
        raise ValueError('Incomplete training trajectory collection')
    import pyarrow.parquet as pq
    allowed = {str(r['extra_info']['episode_id']) for r in pq.read_table(
        '/userdata/chenkq/rae_vln/data/activevln_training/r2r_4000_train.parquet',
        columns=['extra_info']).to_pylist() if r['extra_info']['split'] == 'train'}
    ids = [r['episode_id'] for r in records]
    if len(set(ids)) != len(ids) or not set(ids) <= allowed:
        raise ValueError('Duplicate episodes or non-training data found')
    for r in records:
        for key in ('vh', 'qh', 'target', 'v', 'q'):
            if not torch.isfinite(r[key]).all():
                raise FloatingPointError(f'Nonfinite collected {key}')
    groups = {name: [r for r in records if episode_split(r['episode_id']) == name]
              for name in ('fit', 'holdout')}
    if any(not rows for rows in groups.values()):
        raise ValueError('Empty fit/holdout split: collect more episodes')
    fit = pack(groups['fit'])
    constant = float((fit['y']*fit['w']).sum()/fit['w'].sum())
    delta, curve = fit_contrast(fit, initial, r_max, temperature)
    metrics = {}
    for split, rows in groups.items():
        d = pack(rows)
        metrics[split] = dict(episodes=len(rows), successes=sum(r['success'] for r in rows), values={})
        for name in ('v', 'q'):
            for stage, vector in (('initial', initial), ('fitted', delta)):
                pred = r_max*(d[name+'h'] @ vector / temperature).clamp(-1, 1)
                metrics[split]['values'][name+'_'+stage] = {
                    subset: regression_metrics(pred[mask], d['y'][mask], d['w'][mask], constant)
                    for subset, mask in [('all', torch.ones_like(d['done'])), ('nonterminal', ~d['done'])]
                    if bool(mask.any())}
    # Paired, trajectory-clustered bootstrap of MSE improvement over FIT mean.
    rng = np.random.default_rng(2026)
    ci = {}
    for name in ('v', 'q'):
        improvements = []
        for r in groups['holdout']:
            mask = ~r['done']
            if not mask.any():
                continue
            y = r['target'][mask]
            pred = r_max*(r[name+'h'][mask] @ delta / temperature).clamp(-1, 1)
            improvements.append(float(((y-constant).square()-(y-pred).square()).mean()))
        if not improvements:
            raise ValueError('No nonterminal holdout states')
        samples = rng.choice(improvements, (2000, len(improvements)), replace=True).mean(1)
        ci[name] = dict(nonterminal_episode_mse_improvement=float(np.mean(improvements)),
                        bootstrap95=np.quantile(samples, [.025, .975]).tolist())
    enough = (len(groups['fit']) >= 64 and len(groups['holdout']) >= 24
              and all(min(sum(r['success'] for r in rows), sum(not r['success'] for r in rows)) >= 5
                      for rows in groups.values()))
    criterion = []
    for name in ('v', 'q'):
        metric = metrics['holdout']['values'][name+'_fitted'].get('nonterminal', {})
        criterion.append(metric.get('skill_vs_fit_mean', -1) > .05
                         and metric.get('explained_variance', -1) > .02
                         and ci[name]['bootstrap95'][0] > 0)
    result = dict(status='promising_short_probe' if enough and all(criterion) else
                  ('inconclusive_sample_size' if not enough else 'not_passed'),
                  policy_optimizer_steps=0, benchmark_episodes_used=0, seed=2026,
                  initial_model='official_rl350', episodes=len(records), fit_constant=constant,
                  fit_iterations=300, fit_learning_rate=1e-4, metrics=metrics,
                  fit_curve=curve, nonterminal_bootstrap=ci,
                  split_episode_ids={k: [r['episode_id'] for r in v] for k, v in groups.items()},
                  criterion='>=64 fit/>=24 holdout; >=5 successes/failures each; both V/Q nonterminal skill>.05, EV>.02, bootstrap95 lower>0',
                  limitation='Train-only MC regression capacity probe, not TD convergence, navigation improvement, or independent multi-seed validation. No automatic formal training.')
    torch.save(dict(initial_delta=initial, fitted_delta=delta, r_max=r_max, temperature=temperature,
                    fit_episode_ids=result['split_episode_ids']['fit']), run / 'critic_readout_probe.pt')
    # Round-trip the small readout checkpoint; no large model export needed.
    reloaded = torch.load(run / 'critic_readout_probe.pt', weights_only=True)
    torch.testing.assert_close(reloaded['fitted_delta'], delta, atol=0, rtol=0)
    (run / 'critic_probe_report.json').write_text(json.dumps(result, indent=2, allow_nan=False))
    print(json.dumps({k: v for k, v in result.items() if k != 'split_episode_ids'}, indent=2), flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--expected-batches', type=int, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    report(args.run_dir, args.expected_batches)
