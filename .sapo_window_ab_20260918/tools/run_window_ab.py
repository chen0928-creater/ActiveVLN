"""User-authorized 25-step A/B pilot, bounded CPU checks, GPU smoke, then613.

A is PPO with zero-V fixed GAE; B is the identical PPO with mean16 MC value.
This is not an official GRPO reproduction or a test of the full RCVT algorithm.
The shadow critic is updated in A for matching compute, but never used in A's
advantages or policy gradients. No automatic100-step continuation.
"""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess

ROOT = Path(__file__).resolve().parents[1]
STORAGE = Path('/userdata/chenkq/rae_vln')
PYTHON = str(STORAGE/'envs/activevln_vllm/bin/python')
CRITIC = STORAGE/'logs/activevln_sapo/rcvt_window_mse_fresh512_20260918/mean16_clock32_seed2026.pt'
BASELINE = STORAGE/'eval_results/activevln_completion_aligned_v15_official_rl350_seed2026_local50_official613_20260914_v15_official_rl350_freshopt_v1/step0/metrics.json'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run-dir', type=Path, required=True)
    args = p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '0,1,2,3':
        raise RuntimeError('User explicitly authorized0123 only')
    root = args.run_dir.resolve()
    if not root.is_relative_to('/userdata/chenkq') or root.exists():
        raise ValueError('New user-owned A/B output directory required')
    root.mkdir(parents=True)
    os.chdir(ROOT)
    env = {**os.environ, 'PYTHONPATH': str(ROOT), 'OMP_NUM_THREADS': '2',
           'MKL_NUM_THREADS': '2', 'OPENBLAS_NUM_THREADS': '2',
           'TMPDIR': '/userdata/chenkq/tmp', 'PYTHONUNBUFFERED': '1'}
    def write(name, value):
        (root/name).write_text(json.dumps(value, indent=2, allow_nan=False))
    def state(phase, **kw):
        value = dict(phase=phase, utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), **kw)
        write('status.json', value); print(json.dumps(value), flush=True)
    active = None
    def terminate(signum, frame):
        raise KeyboardInterrupt(f'A/B controller signal{signum}')
    signal.signal(signal.SIGTERM, terminate)
    def run(name, cmd, gpu, seconds):
        nonlocal active
        log = root/f'{name}.log'
        state(name, log=str(log), command=cmd, CUDA_VISIBLE_DEVICES=gpu)
        with log.open('w') as handle:
            active = subprocess.Popen(cmd, cwd=ROOT, env={**env, 'CUDA_VISIBLE_DEVICES': gpu},
                                      stdout=handle, stderr=subprocess.STDOUT)
        write(f'{name}.command.json', dict(command=cmd, pid=active.pid, gpu=gpu, log=str(log)))
        try:
            code = active.wait(timeout=seconds)
            if code:
                raise RuntimeError(f'{name} exited{code}; see{log}')
        finally:
            if active.poll() is None:
                active.terminate()
                try:
                    active.wait(timeout=180)
                except subprocess.TimeoutExpired:
                    # Child owns GPU cleanup. Do not force-kill its supervisor
                    # and strand workers; preserve PID and report failure.
                    raise RuntimeError(f'Controller cleanup timeout PID{active.pid}')
            active = None
    try:
        subprocess.run(['nvidia-smi'], check=True)
        if __import__('shutil').disk_usage('/userdata').free < 290*1024**3:
            raise RuntimeError('Need290GiB for two smoke and two formal checkpoints; no deletion')
        sha = hashlib.sha256(CRITIC.read_bytes()).hexdigest()
        write('protocol.json', dict(
            model=str(STORAGE/'hf_cache/activevln/Qwen2.5-VL-3B_rl_r2r_4000'),
            critic=str(CRITIC), critic_sha256=sha, seed=2026, GPUs=[0,1,2,3],
            policy_lr=1e-6, critic_lr=1e-4, gamma=.99, fixed_lambda=.95,
            batch_episodes=8, actor_updates_each=25, smoke_steps_each=3,
            candidate='mean16 + FIT clock residual + raw MC MSE, detached backbone',
            control='same PPO/GAE with V=0; shadow critic has no effect on actor',
            only_treatment='sapo.window_mc.use_for_advantage',
            caveat='Exploratory single-seed online pilot. Offline15% gate was not passed; user authorized this bounded test explicitly.',
            evaluation=dict(episodes=613, baseline=str(BASELINE), report_all=True),
            automatic100=False, source_root=str(ROOT), python=PYTHON))
        run('cpu_tests', [PYTHON, '-m', 'unittest', 'tests.trainer.test_window_online',
                         'tests.trainer.test_sapo_actor_integration', 'tests.trainer.test_sapo'], '', 240)
        run('distributed_cpu', [PYTHON, '-m', 'torch.distributed.run', '--standalone', '--nproc_per_node=2',
                                'tools/window_ab_distributed_smoke.py', '--run-dir', str(root)], '', 240)
        for phase in ('smoke', 'train-eval'):
            for arm, config in (('A', 'window_mc_control'), ('B', 'window_mc_candidate')):
                if hashlib.sha256(CRITIC.read_bytes()).hexdigest() != sha:
                    raise RuntimeError('Initial critic changed during A/B run')
                stage = f'{arm}_smoke' if phase == 'smoke' else f'{arm}_formal25'
                command = [PYTHON, 'tools/run_sapo_experiment.py', '--phase', phase,
                           '--run-dir', str(root/stage), '--config-name', config,
                           '--steps', '25', '--save-steps', '25', '--smoke-steps', '3',
                           '--critic-checkpoint', str(CRITIC), '--server-port', '5023',
                           '--vllm-port', '8023', '--proxy-port', '8024']
                if phase == 'train-eval':
                    command += ['--smoke-proof', str(root/f'{arm}_smoke/SMOKE_PASS.json')]
                run(stage, command, '0,1,2,3', 4*3600)
        metrics = {arm: json.loads((root/f'{arm}_formal25/eval613/step25/metrics.json').read_text()) for arm in ('A','B')}
        for arm in metrics:
            if metrics[arm]['episodes'] != 613:
                raise RuntimeError('Incomplete paired613 evaluation')
        # The same training task IDs/order, not the same generated trajectories.
        def episode_order(arm):
            path = root/f'{arm}_formal25/checkpoints/rollout.jsonl'
            # Token-length balancing can reorder rows across ranks after generation.
            # Compare task multiset per update, preserving update/batch chronology.
            return [sorted(str(info['episode_id']) for info in json.loads(line)['info']) for line in path.open()]
        a_order, b_order = episode_order('A'), episode_order('B')
        if a_order != b_order or len(a_order) != 25:
            raise RuntimeError('A/B training episode order mismatch')
        ids = [json.loads((root/f'{arm}_formal25/eval_episode_ids.json').read_text()) for arm in ('A','B')]
        if ids[0] != ids[1]:
            raise RuntimeError('A/B evaluation episode IDs mismatch')
        baseline = json.loads(BASELINE.read_text())
        report = dict(phase='complete', baseline=baseline, arms=metrics,
                      B_minus_A={k: metrics['B'][k]-metrics['A'][k] for k in ('sr','spl','osr')},
                      identical_train_episode_batches=True, automatic100=False)
        write('report.json', report)
        text = '# Official350 +25 online window A/B\n\n|Run|SR|SPL|OSR|\n|---|---:|---:|---:|\n'
        for label, m in [('Official350',baseline), ('A zero-V PPO',metrics['A']), ('B window MC PPO',metrics['B'])]:
            text += f"|{label}|{100*m['sr']:.2f}%|{100*m['spl']:.2f}%|{100*m['osr']:.2f}%|\n"
        text += '\nSingle-seed screening only; no automatic100-step continuation. Training task order and613 IDs matched.\n'
        (root/'REPORT.md').write_text(text)
        state('complete', report=str(root/'report.json'), metrics=metrics)
    except BaseException as exc:
        state('failed_outputs_preserved', error=repr(exc))
        raise


if __name__ == '__main__':
    main()
