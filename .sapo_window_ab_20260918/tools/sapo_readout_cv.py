"""Train-only cached-feature readout screening; never loads/updates a VLN policy."""
import argparse
import hashlib
import json
import os
import signal
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch
from torch import nn

from tools.analyze_sapo_critic_probe import pack, regression_metrics

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path('/userdata/chenkq/rae_vln/logs/activevln_sapo/ra_sapo_critic_probe_0123_20260917')
ARMS = ('shared_linear', 'independent_linear', 'independent_mlp')
SEEDS = (2026, 2027, 2028)
ITERATIONS = 300


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False))
    temporary.replace(path)


def fold_of(episode):
    # Same four hash buckets as the initial probe. No label-based fold tuning.
    return int(hashlib.sha256(('2026:r2r:train:' + str(episode)).encode()).hexdigest(), 16) % 4


def load_records(source):
    records, delta, manifest = [], None, {}
    for batch in range(1, 17):
        for rank in range(2):
            file = source / f'checkpoints/critic_features/batch{batch:03d}_rank{rank}.pt'
            manifest[str(file.relative_to(source))] = hashlib.sha256(file.read_bytes()).hexdigest()
            shard = torch.load(file, map_location='cpu', weights_only=False)
            if shard['policy_weight_version'] != 0 or shard['batch'] != batch or shard['rank'] != rank:
                raise ValueError('Bad source feature shard metadata')
            if delta is None:
                delta = shard['delta']
                r_max, temperature = shard['r_max'], shard['temperature']
            torch.testing.assert_close(shard['delta'], delta, atol=0, rtol=0)
            if (r_max, temperature) != (shard['r_max'], shard['temperature']):
                raise ValueError('Source readout scales changed')
            records.extend(shard['records'])
    if len(records) != 128 or len({r['episode_id'] for r in records}) != 128:
        raise ValueError('Need exactly128 unique training episodes')
    import pyarrow.parquet as pq
    rows = pq.read_table('/userdata/chenkq/rae_vln/data/activevln_training/r2r_4000_train.parquet',
                         columns=['extra_info']).to_pylist()
    allowed = {str(r['extra_info']['episode_id']) for r in rows if r['extra_info']['split'] == 'train'}
    if not {r['episode_id'] for r in records} <= allowed:
        raise ValueError('Non-training episode detected')
    for r in records:
        n = len(r['target'])
        if n == 0 or r['vh'].shape != (n, len(delta)) or r['qh'].shape != r['vh'].shape:
            raise ValueError('Invalid feature shapes')
        if not r['done'][-1] or r['done'][:-1].any():
            raise ValueError('Unexpected terminal mask')
        for key in ('vh', 'qh', 'target', 'v', 'q'):
            if not torch.isfinite(r[key]).all():
                raise FloatingPointError('Nonfinite source feature')
    return records, delta, r_max, temperature, manifest


class Readout(nn.Module):
    def __init__(self, arm, delta, scale, r_max=15., temperature=5.):
        super().__init__()
        self.arm, self.r_max, self.temperature = arm, r_max, temperature
        self.register_buffer('scale', scale.clone())
        count = 1 if arm == 'shared_linear' else 2
        if arm not in ARMS:
            raise ValueError(arm)
        self.weights = nn.ParameterList([nn.Parameter((delta*scale).clone()) for _ in range(count)])
        self.residuals = nn.ModuleList()
        if arm == 'independent_mlp':
            for _ in range(2):
                net = nn.Sequential(nn.Linear(len(delta), 32), nn.SiLU(), nn.Linear(32, 1, bias=False))
                nn.init.zeros_(net[-1].weight)
                self.residuals.append(net)

    def forward(self, v_features, q_features):
        outputs = []
        for i, features in enumerate((v_features, q_features)):
            x = features / self.scale
            z = x @ self.weights[0 if self.arm == 'shared_linear' else i]
            if self.arm == 'independent_mlp':
                z = z + self.residuals[i](x).squeeze(-1)
            outputs.append(self.r_max * (z/self.temperature).clamp(-1, 1))
        return outputs


def score_records(records, name, subset='nonterminal'):
    predictions, targets, weights, constants, improvements = [], [], [], [], []
    for r in records:
        mask = torch.tensor([not d for d in r['done']]) if subset == 'nonterminal' else torch.ones(len(r['y']), dtype=torch.bool)
        if not mask.any():
            continue
        y, p = torch.tensor(r['y'])[mask], torch.tensor(r[name])[mask]
        predictions.append(p); targets.append(y)
        weights.append(torch.full_like(y, 1/len(y)))
        constants.append(torch.full_like(y, r['constant']))
        improvements.append(float(((y-r['constant']).square()-(y-p).square()).mean()))
    if not targets:
        raise ValueError('No states to score')
    result = regression_metrics(torch.cat(predictions), torch.cat(targets), torch.cat(weights), torch.cat(constants))
    result['episodes'] = len(targets)
    return result, np.asarray(improvements)


def fit_one(records, delta, r_max, temperature, fold, arm, seed, device, iterations):
    fit = [r for r in records if fold_of(r['episode_id']) != fold]
    holdout = [r for r in records if fold_of(r['episode_id']) == fold]
    if not fit or not holdout:
        raise ValueError('Empty fold')
    torch.manual_seed(seed)
    features = pack(fit)
    scale = torch.cat([features['vh'], features['qh']]).square().mean(0).sqrt().clamp_min(.01)
    model = Readout(arm, delta, scale, r_max, temperature).to(device)
    features = {k: v.to(device) for k, v in features.items()}
    initial = [p.detach().clone() for p in model.parameters()]
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    constant = float((features['y']*features['w']).sum()/features['w'].sum())
    offsets = np.cumsum([0] + [len(r['target']) for r in fit])
    # Same trajectory minibatch order across arms for each seed/fold. Repeated
    # linear seeds test sampling variability, not fictitious random initialization.
    rng = np.random.default_rng(seed)
    permutations = []
    while len(permutations) < iterations:
        order = rng.permutation(len(fit))
        permutations.extend([order[i:i+16] for i in range(0, len(order), 16)])
    curve = []
    for step in range(iterations+1):
        if step in (0, 10, 100, iterations):
            with torch.no_grad():
                v, q = model(features['vh'], features['qh'])
                mse = (((v-features['y']).square()+(q-features['y']).square())*.5*features['w']).sum()/features['w'].sum()
                curve.append({'step': step, 'fit_mse': float(mse)})
        if step == iterations:
            break
        idx = torch.tensor(np.concatenate([np.arange(offsets[i], offsets[i+1]) for i in permutations[step]]), device=device)
        v, q = model(features['vh'][idx], features['qh'][idx])
        y, w = features['y'][idx], features['w'][idx]
        mse = (((v-y).square()+(q-y).square())*.5*w).sum()/w.sum()
        penalty = sum((p-start).square().sum() for p, start in zip(model.parameters(), initial))
        loss = mse/r_max**2 + 1e-3*penalty
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite readout fitting loss')
        optimizer.zero_grad(); loss.backward()
        if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
            raise FloatingPointError('Nonfinite readout gradient')
        optimizer.step()
    result_rows = []
    with torch.no_grad():
        for r in holdout:
            v, q = model(r['vh'].to(device), r['qh'].to(device))
            result_rows.append(dict(episode_id=r['episode_id'], fold=fold, y=r['target'].tolist(),
                done=r['done'].tolist(), v=v.cpu().tolist(), q=q.cpu().tolist(), constant=constant))
    metrics = {name: {subset: score_records(result_rows, name, subset)[0]
                     for subset in ('all', 'nonterminal')} for name in ('v', 'q')}
    change = max(float((p-start).abs().max()) for p, start in zip(model.parameters(), initial))
    if change <= 0:
        raise RuntimeError('Readout did not update')
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    replica = Readout(arm, delta, scale, r_max, temperature).to(device)
    replica.load_state_dict(state)
    with torch.no_grad():
        expected = model(features['vh'][:5], features['qh'][:5])
        actual = replica(features['vh'][:5], features['qh'][:5])
        for a, b in zip(actual, expected):
            torch.testing.assert_close(a, b, atol=0, rtol=0)
    return dict(arm=arm, seed=seed, fold=fold, iterations=iterations, fit_episodes=len(fit),
                holdout_episodes=len(holdout), parameters=sum(p.numel() for p in model.parameters()),
                max_parameter_change=change, fit_curve=curve, metrics=metrics, oof=result_rows), state


def prepare(out, source):
    if out.exists() or not out.resolve().is_relative_to('/userdata/chenkq'):
        raise ValueError('Use a new user-owned output directory')
    records, delta, r_max, temp, source_hashes = load_records(source)
    folds = {str(f): [r['episode_id'] for r in records if fold_of(r['episode_id']) == f] for f in range(4)}
    out.mkdir(parents=True)
    script = Path(__file__)
    (out/'script_snapshot.py').write_text(script.read_text())
    (out/'working_tree.diff').write_bytes(subprocess.check_output(['git', 'diff', '--', '.'], cwd=ROOT))
    manifest = dict(source=str(source), source_sha256=source_hashes, folds=folds, seeds=SEEDS, arms=ARMS,
        feature_dim=len(delta), episodes=len(records), r_max=r_max, temperature=temp,
        iterations=ITERATIONS, lr=1e-4, minibatch_trajectories=16, regularization=1e-3,
        nonlinear='Independent linear readout plus zero-output-initialized 32-wide SiLU residual for each of V/Q',
        selection='Final300 only; no held-out early stopping or hyperparameter search',
        policy_optimizer_steps=0, benchmark_episodes_used=0, physical_gpus='0,1,2,3',
        python=sys.executable, torch_version=torch.__version__, start_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        git_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        code_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in (script, ROOT/'tools/analyze_sapo_critic_probe.py')},
        limitation='Exploratory same128 train episodes, episode-grouped not scene-held-out. Seeds are paired and not independent datasets. Fresh data required before RL.')
    write_json(out/'manifest.json', manifest)
    write_json(out/'status.json', dict(phase='prepared', fold_counts={f: len(ids) for f, ids in folds.items()}))


def summarize(out, smoke):
    directory = out / ('smoke' if smoke else 'fits')
    results = [json.loads((directory/f'fold{f}_{arm}_seed{s}.json').read_text())
               for f in range(4) for arm in ARMS for s in SEEDS]
    expected_iterations = 3 if smoke else ITERATIONS
    if any(r['iterations'] != expected_iterations for r in results):
        raise ValueError('Wrong optimization budget')
    by_arm = {}
    for arm in ARMS:
        seeds = {}
        improvement_by_head = {'v': [], 'q': []}
        for seed in SEEDS:
            jobs = [r for r in results if r['arm'] == arm and r['seed'] == seed]
            rows = sorted([row for r in jobs for row in r['oof']], key=lambda x: x['episode_id'])
            if len(rows) != 128 or len({r['episode_id'] for r in rows}) != 128:
                raise ValueError('OOF coverage is not exactly128 unique episodes')
            heads = {}
            for head in ('v', 'q'):
                m, improvement = score_records(rows, head)
                improvement_by_head[head].append(improvement)
                heads[head] = m
            seeds[str(seed)] = heads
        aggregate = {}
        for head in ('v', 'q'):
            # Average paired seeds per episode BEFORE bootstrap. Do not pretend
            # 3 seeds x128 episodes are384 independent navigation trajectories.
            gains = np.stack(improvement_by_head[head]).mean(0)
            rng = np.random.default_rng(2026)
            means = rng.choice(gains, (2000, len(gains)), replace=True).mean(1)
            skills = [seeds[str(s)][head]['skill_vs_fit_mean'] for s in SEEDS]
            evs = [seeds[str(s)][head]['explained_variance'] for s in SEEDS]
            positive_folds = sum(np.mean([r['metrics'][head]['nonterminal']['skill_vs_fit_mean']
                                         for r in results if r['arm'] == arm and r['fold'] == f]) > 0 for f in range(4))
            ci = np.quantile(means, [.025, .975]).tolist()
            aggregate[head] = dict(skill_mean=float(np.mean(skills)), skill_min=float(min(skills)),
                skill_max=float(max(skills)), ev_mean=float(np.mean(evs)), positive_folds=int(positive_folds),
                episode_mse_improvement=float(gains.mean()), bootstrap95=ci,
                promising=bool(min(skills) > .05 and min(evs) > .02 and positive_folds >= 3 and ci[0] > 0))
        by_arm[arm] = dict(seeds=seeds, aggregate=aggregate,
                          promising=all(aggregate[h]['promising'] for h in ('v', 'q')))
    report = dict(phase='smoke_complete' if smoke else 'complete', jobs=len(results), episodes=128,
        policy_optimizer_steps=0, benchmark_episodes_used=0, arms=by_arm,
        interpretation='Exploratory screening only. Episode bootstrap ignores cross-fold training overlap; not confirmatory significance. No automatic policy training.')
    write_json(out/('smoke_report.json' if smoke else 'report.json'), report)
    write_json(out/'status.json', dict(phase=report['phase'], completed_jobs=len(results),
        promising_arms=[a for a in ARMS if by_arm[a]['promising']], automatic_formal_training=False))
    print(json.dumps({a: by_arm[a]['aggregate'] for a in ARMS}, indent=2), flush=True)


def run_controller(out, source):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '0,1,2,3':
        raise ValueError('Explicitly authorize GPUs0,1,2,3')
    subprocess.run(['nvidia-smi'], check=True)
    subprocess.run(['df', '-h', '/userdata', '/dev/shm'], check=True)
    owned = subprocess.check_output(['find', '/userdata/chenkq', '-user', 'root', '-print', '-quit'], text=True).strip()
    if owned:
        raise RuntimeError(f'Root-owned user file: {owned}')
    memory = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.used', '--format=csv,noheader,nounits'], text=True)
    for line in memory.splitlines():
        index, used = map(int, line.split(','))
        if index in range(4) and used > 0:
            raise RuntimeError(f'GPU{index} became occupied; no process will be stopped')
    prepare(out, source)
    env = {**os.environ, 'CUDA_VISIBLE_DEVICES': '0,1,2,3', 'PYTHONPATH': str(ROOT),
           'CUBLAS_WORKSPACE_CONFIG': ':4096:8', 'OMP_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2',
           'OPENBLAS_NUM_THREADS': '2', 'PYTHONUNBUFFERED': '1',
           'TMPDIR': '/userdata/chenkq/tmp', 'TORCH_HOME': '/userdata/chenkq/cache/torch',
           'XDG_CACHE_HOME': '/userdata/chenkq/cache'}
    def interrupt(signum, frame):
        raise KeyboardInterrupt(f'Controller signal {signum}')
    signal.signal(signal.SIGTERM, interrupt)
    try:
        for smoke in (True, False):
            phase = 'smoke' if smoke else 'cross_validation'
            write_json(out/'status.json', dict(phase=phase, gpus='0,1,2,3', jobs=36))
            command = [sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nproc_per_node=4',
                       str(Path(__file__).resolve()), '--phase', 'fit', '--run-dir', str(out), '--source', str(source)]
            if smoke:
                command.append('--smoke')
            subprocess.run(['nvidia-smi'], check=True)
            print('LAUNCH', json.dumps(dict(command=command, gpu_ids='0,1,2,3', log=str(out/f'{phase}.log'))), flush=True)
            with (out/f'{phase}.log').open('w') as log:
                job = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                                       start_new_session=True)
                write_json(out/f'{phase}_process.json', dict(pid=job.pid, command=command, gpus='0,1,2,3'))
                try:
                    code = job.wait(timeout=600 if smoke else 1800)
                    if code:
                        raise RuntimeError(f'{phase} exited{code}; inspect {phase}.log')
                finally:
                    if job.poll() is None:
                        subprocess.run(['ps', '-fp', str(job.pid)], check=False)
                        subprocess.run(['nvidia-smi'], check=False)
                        os.killpg(job.pid, signal.SIGTERM)
                        try:
                            job.wait(timeout=20)
                        except subprocess.TimeoutExpired:
                            os.killpg(job.pid, signal.SIGKILL)
                            job.wait(timeout=10)
            summarize(out, smoke)
    except BaseException as error:
        write_json(out/'status.json', dict(phase='failed', error=repr(error), automatic_formal_training=False))
        raise
    finally:
        subprocess.run(['df', '-h', '/userdata', '/dev/shm'], check=False)
        subprocess.run(['nvidia-smi'], check=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase', choices=['run', 'prepare', 'fit', 'summarize'], required=True)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--source', type=Path, default=SOURCE)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.phase == 'run':
        run_controller(args.run_dir, args.source)
        return
    if args.phase == 'prepare':
        prepare(args.run_dir, args.source)
        return
    if args.phase == 'summarize':
        summarize(args.run_dir, args.smoke)
        return
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '0,1,2,3' or int(os.environ['WORLD_SIZE']) != 4:
        raise ValueError('This run requires exactly the authorized GPUs0,1,2,3 and four fold workers')
    fold = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(fold)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    device = torch.device('cuda', fold)
    records, delta, r_max, temp, hashes = load_records(args.source)
    manifest = json.loads((args.run_dir/'manifest.json').read_text())
    if hashes != manifest['source_sha256']:
        raise RuntimeError('Source features changed since preparation')
    for filename, expected in manifest['code_sha256'].items():
        if hashlib.sha256((ROOT/filename).read_bytes()).hexdigest() != expected:
            raise RuntimeError('Code changed after experiment preparation')
    directory = args.run_dir / ('smoke' if args.smoke else 'fits')
    directory.mkdir(exist_ok=True)
    for arm in ARMS:
        for seed in SEEDS:
            start = time.monotonic()
            result, state = fit_one(records, delta, r_max, temp, fold, arm, seed, device,
                                    3 if args.smoke else ITERATIONS)
            result['seconds'] = time.monotonic()-start
            file = directory/f'fold{fold}_{arm}_seed{seed}'
            if file.with_suffix('.json').exists():
                raise FileExistsError(file)
            torch.save(dict(state_dict=state, arm=arm, seed=seed, fold=fold,
                            r_max=r_max, temperature=temp), file.with_suffix('.pt'))
            loaded = torch.load(file.with_suffix('.pt'), weights_only=True, map_location='cpu')
            for name, value in state.items():
                torch.testing.assert_close(loaded['state_dict'][name], value, atol=0, rtol=0)
            write_json(file.with_suffix('.json'), result)
            print(f'FOLD_DONE fold={fold} arm={arm} seed={seed} steps={result["iterations"]} seconds={result["seconds"]:.2f}', flush=True)


if __name__ == '__main__':
    main()
