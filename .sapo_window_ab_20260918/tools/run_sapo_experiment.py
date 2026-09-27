"""Bounded, isolated SAPO smoke or 100-step+official613 controller. Run in tmux."""
import argparse
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import signal
import socket
import subprocess
import time
import urllib.request

import psutil
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
STORAGE = Path('/userdata/chenkq/rae_vln')
TRAIN = str(STORAGE / 'envs/activevln_vllm/bin/python')
SERVER = str(STORAGE / 'envs/activevln_server_017/bin/python')
IDS = STORAGE / 'eval_results/activevln_completion_aligned_v15_official_rl350_seed2026_local50_official613_20260914_v15_official_rl350_freshopt_v1/eval_episode_ids.json'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--phase', choices=['smoke', 'train-eval', 'critic-probe', 'critic-target-probe', 'critic-cvt-probe'], required=True)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--smoke-proof', type=Path)
    p.add_argument('--config-name', default='ra_sapo')
    p.add_argument('--steps', type=int, default=100)
    p.add_argument('--smoke-steps', type=int, default=2)
    p.add_argument('--save-steps', default='100')
    p.add_argument('--server-port', type=int, default=5013)
    p.add_argument('--vllm-port', type=int, default=8013)
    p.add_argument('--proxy-port', type=int, default=8014)
    p.add_argument('--critic-checkpoint', type=Path)
    p.add_argument('--window-probe',action='store_true')
    args = p.parse_args()
    window_run = args.config_name in ('window_mc_control', 'window_mc_candidate')
    rcvt_run = args.config_name in ('rcvt','rcvt_v2')
    selected_run = args.config_name == 'sapo_selected_critic' or rcvt_run or window_run
    if (selected_run and not rcvt_run) != (args.critic_checkpoint is not None):
        raise ValueError('Selected critic config/checkpoint must be supplied together')
    critic_sha = hashlib.sha256(args.critic_checkpoint.read_bytes()).hexdigest() if args.critic_checkpoint else None
    target_probe = args.phase == 'critic-target-probe'
    cvt_probe = args.phase == 'critic-cvt-probe'
    fresh_probe = target_probe or cvt_probe
    probe_helper = 'tools/sapo_cvt_probe.py' if cvt_probe else 'tools/sapo_target_probe.py'
    if args.window_probe:
        if not cvt_probe:raise ValueError('Window collection requires frozen critic-cvt-probe phase')
        probe_helper='tools/rcvt_window_probe.py'
    frozen_probe = args.phase in ('critic-probe', 'critic-target-probe', 'critic-cvt-probe')
    if cvt_probe != (args.config_name == 'ra_sapo_critic_cvt_probe'):
        raise ValueError('CVT probe phase/config must be selected together')
    if target_probe != (args.config_name == 'ra_sapo_critic_target_probe'):
        raise ValueError('Target probe phase/config must be selected together')
    if fresh_probe and args.steps != 64:
        raise ValueError('Target probe budget is exactly64 batches/512 training episodes')
    if (args.phase == 'critic-probe') != (args.config_name == 'ra_sapo_critic_probe'):
        raise ValueError('critic-probe phase and ra_sapo_critic_probe config must be selected together')
    if args.phase == 'critic-probe' and not 2 <= args.steps <= 16:
        raise ValueError('Frozen critic diagnostic is bounded to2..16 batches')
    save_steps = [int(s) for s in args.save_steps.split(',')]
    if args.steps <= 0 or sorted(set(save_steps)) != save_steps or save_steps[-1] != args.steps or save_steps[0] <= 0:
        raise ValueError('Use increasing positive save steps ending at the training budget')
    assigned = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if assigned not in ('0,1,2,3', '4,5,6,7'):
        raise RuntimeError('Explicitly assign the four authorized GPUs as 0,1,2,3 or 4,5,6,7')
    gpu_ids = assigned.split(',')
    habitat_gpus, model_gpus = ','.join(gpu_ids[:2]), ','.join(gpu_ids[2:])
    os.chdir(ROOT)
    run = args.run_dir.resolve()
    if not run.is_relative_to('/userdata/chenkq') or run.exists():
        raise ValueError('Use a new experiment directory under /userdata/chenkq')
    if args.phase == 'train-eval':
        if args.smoke_proof is None:
            raise ValueError('Formal training requires the completed smoke proof')
        proof = json.loads(args.smoke_proof.read_text())
        if proof.get('passed') is not True: raise ValueError('Smoke did not pass')
        if proof.get('config_name', 'ra_sapo') != args.config_name:
            raise ValueError('Smoke config differs from formal experiment')
        if selected_run and proof.get('critic_sha256') != critic_sha:
            raise ValueError('Selected critic differs from smoke validation')
    for port in (args.server_port, args.vllm_port, args.proxy_port):
        with socket.socket() as sock: sock.bind(('127.0.0.1', port))
    subprocess.run(['nvidia-smi'], check=True)
    if frozen_probe or selected_run:
        usage = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.used',
                                         '--format=csv,noheader,nounits'], text=True)
        for line in usage.splitlines():
            index, memory = [x.strip() for x in line.split(',')]
            if index in gpu_ids and int(memory) > 0:
                raise RuntimeError(f'Assigned GPU{index} is occupied; do not affect other experiments')
    subprocess.run(['df', '-h', '/userdata', '/dev/shm'], check=True)
    if psutil.disk_usage('/userdata').free < 90 * 1024**3:
        raise RuntimeError('Need >=90GiB free for full state and HF export; no auto-deletion')
    root_owned = subprocess.check_output(['find', '/userdata/chenkq', '-user', 'root', '-print', '-quit'], text=True).strip()
    if root_owned: raise RuntimeError(f'Root-owned file: {root_owned}')
    run.mkdir(parents=True)
    env = os.environ.copy()
    env.update(PYTHONPATH=str(ROOT) + ':' + str(ROOT / 'vlnce_server'), PYTHONUNBUFFERED='1',
               ACTIVEVLN_ROOT=str(ROOT),
               HF_HOME=str(STORAGE / 'hf_cache'), TRANSFORMERS_CACHE=str(STORAGE / 'hf_cache'),
               HF_DATASETS_CACHE=str(STORAGE / 'hf_cache/datasets'), TORCH_HOME=str(STORAGE / 'cache/torch'),
               XDG_CACHE_HOME=str(STORAGE / 'cache'), TMPDIR='/userdata/chenkq/t/sapo',
               VLLM_USE_V1='0', HYDRA_FULL_ERROR='1', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2',
               OPENBLAS_NUM_THREADS='2', NUMEXPR_NUM_THREADS='2', TOKENIZERS_PARALLELISM='false',
               NO_PROXY='127.0.0.1,localhost', no_proxy='127.0.0.1,localhost',
               MAGNUM_LOG='quiet', HABITAT_SIM_LOG='quiet', RAY_DEDUP_LOGS='0')
    env.pop('RAY_ADDRESS', None)
    Path(env['TMPDIR']).mkdir(parents=True, exist_ok=True)
    server_lib = STORAGE / 'envs/activevln_server_017/lib'
    extension = next(server_lib.glob('python*/site-packages/habitat_sim/_ext'))
    server_env = {**env, 'LD_LIBRARY_PATH': f'{extension}:{server_lib}:' + env.get('LD_LIBRARY_PATH', '')}
    children = []

    def state(phase, **detail):
        status = {'phase': phase, 'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(), **detail}
        (run / 'status.json').write_text(json.dumps(status, indent=2))
        print(json.dumps(status), flush=True)

    def spawn(name, command, gpu, extra=None, base=None):
        subprocess.run(['nvidia-smi'], check=True)
        log = run / f'{name}.log'
        job_env = {**(base or env), 'CUDA_VISIBLE_DEVICES': gpu,
                   'RAY_TMPDIR': f'/userdata/chenkq/ray/sa{os.getpid()}{len(children)}', **(extra or {})}
        Path(job_env['RAY_TMPDIR']).mkdir(parents=True, exist_ok=True)
        print(f'LAUNCH GPUs={gpu} background-child log={log}: {shlex.join(command)}', flush=True)
        with log.open('w') as handle:
            job = subprocess.Popen(command, env=job_env, stdout=handle, stderr=subprocess.STDOUT, start_new_session=True)
        children.append(job)
        (run / f'{name}.pid').write_text(str(job.pid))
        (run / f'{name}.command.json').write_text(json.dumps({'command': command, 'CUDA_VISIBLE_DEVICES': gpu,
            'python': command[0], 'pid': job.pid, 'log': str(log), 'ray_tmp': job_env['RAY_TMPDIR']}, indent=2))
        return job

    def stop(job):
        # Only descendants of our recorded job. Never ray stop / pkill or unrelated PIDs.
        if not psutil.pid_exists(job.pid): return
        parent = psutil.Process(job.pid)
        targets = parent.children(recursive=True) + [parent]
        subprocess.run(['nvidia-smi'], check=True)
        for process in targets:
            try:
                if process.uids().real != os.getuid(): raise RuntimeError('Foreign child owner')
                print(f'STOP owned child PID={process.pid} command={process.cmdline()}', flush=True)
                process.terminate()
            except psutil.NoSuchProcess: pass
        _, alive = psutil.wait_procs(targets, timeout=20)
        for process in alive:
            try:
                print(f'KILL unresponsive owned child PID={process.pid}', flush=True)
                process.kill()
            except psutil.NoSuchProcess: pass
        psutil.wait_procs(alive, timeout=10)

    def wait_url(url, job, seconds=1200):
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            if job.poll() is not None: raise RuntimeError(f'Child {job.pid} exited {job.returncode}; inspect log')
            try:
                with opener.open(url, timeout=3) as response:
                    if response.status == 200: return
            except Exception: pass
            time.sleep(5)
        raise TimeoutError(f'Health timeout: {url}')

    def wait_job(job, seconds):
        try: code = job.wait(timeout=seconds)
        except subprocess.TimeoutExpired:
            raise TimeoutError(f'Bounded job {job.pid} exceeded {seconds}s')
        if code: raise RuntimeError(f'Child {job.pid} failed with exit={code}; inspect log')

    # Audit the actual (dirty) sources, not just a commit hash.
    with (run / 'working_tree.diff').open('w') as handle:
        subprocess.run(['git', 'diff', '--', '.'], stdout=handle, check=True)
    manifest = {}
    for pattern in ('verl/**/*.py', 'examples/vlnce/*.yaml', 'examples/vlnce/algorithm/*.yaml',
                    'tools/*sapo*.py', 'tools/*rcvt*.py', 'tools/*window*.py', 'eval/vlnce/eval_vlnce.py', 'vlnce_server/*.py'):
        for file in ROOT.glob(pattern):
            manifest[str(file.relative_to(ROOT))] = hashlib.sha256(file.read_bytes()).hexdigest()
    (run / 'source_sha256.json').write_text(json.dumps(manifest, indent=2))
    if args.phase == 'train-eval':
        changed = [name for name, value in manifest.items() if proof['source_sha256'].get(name) != value]
        if changed:
            raise RuntimeError(f'Sources changed since smoke; revalidate before formal training: {changed}')
    (run / 'git_commit.txt').write_text(subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True))
    def interrupted(signum, frame):
        raise KeyboardInterrupt(f'Controller interrupted by signal {signum}; clean up owned children')
    signal.signal(signal.SIGTERM, interrupted)
    try:
        training_parquet = STORAGE / 'data/activevln_training/r2r_4000_train.parquet'
        if fresh_probe:
            state('preparing_fresh_training_subset')
            subprocess.run([TRAIN, probe_helper, '--phase', 'prepare', '--run-dir', str(run)],
                           env={**env, 'CUDA_VISIBLE_DEVICES': ''}, check=True)
            training_parquet = run / 'train512.parquet'
            state('target_math_smoke')
            smoke_command = [TRAIN, probe_helper, '--phase', 'smoke', '--run-dir', str(run)]
            if cvt_probe:
                smoke_command += ['--source', str(STORAGE/'logs/activevln_sapo/sapo_target512_0123_20260917')]
            subprocess.run(smoke_command,
                           env={**env, 'CUDA_VISIBLE_DEVICES': ''}, check=True, timeout=180)
        state('starting_habitat', allowed_gpus=assigned, model_init='official_rl350_model_only', seed=2026)
        server = spawn('habitat_train', ['bash', 'examples/vlnce/start_server_h800.sh'], habitat_gpus,
                       {'SERVER_PORT': str(args.server_port), 'SERVER_GPU_PLAN': '8,8'})
        wait_url(f'http://127.0.0.1:{args.server_port}/health', server)
        coverage = [TRAIN, 'tools/rbs/check_vlnce_server_coverage.py', '--server-url',
                        f'http://127.0.0.1:{args.server_port}', '--parquet',
                        str(training_parquet)]
        if not frozen_probe:
            coverage += ['--parquet', str(STORAGE / 'data/activevln_training/r2r_val_unseen_stratified613_seed5552.parquet')]
        subprocess.run(coverage, env={**env, 'CUDA_VISIBLE_DEVICES': ''}, check=True)
        steps = args.smoke_steps if args.phase == 'smoke' else args.steps
        if not 2 <= steps <= args.steps:
            raise ValueError('Smoke/run length must be between2 and total steps')
        checkpoint_steps = [steps] if args.phase == 'smoke' else save_steps
        batch = 8 if args.config_name == 'ra_sapo_lifecycle' or selected_run or args.phase != 'smoke' else 2
        overrides = [f'trainer.experiment_name={run.name}', f'trainer.default_local_dir={run}/checkpoints',
                     f'trainer.total_training_steps={args.steps}', f'trainer.run_until_step={steps}',
                     'trainer.save_freq=-1', f'trainer.checkpoint_save_steps={str(checkpoint_steps).replace(" ", "")}',
                     f'trainer.save_steps={str(checkpoint_steps).replace(" ", "")}',
                     'trainer.total_epochs=1', 'trainer.save_best_only=false',
                     f'data.train_batch_size={batch}', f'actor_rollout_ref.actor.ppo_mini_batch_size={batch}',
                     f'actor_rollout_ref.rollout.agent.base_url=http://127.0.0.1:{args.server_port}',
                     'actor_rollout_ref.model.enable_activation_offload=true',
                     'actor_rollout_ref.rollout.gpu_memory_utilization=0.40',
                     'ray_init.num_cpus=8', 'ray_init.include_dashboard=false',
                     'hydra.run.dir=' + str(run / 'hydra')]
        if args.phase == 'smoke': overrides += ['ra_sapo.warmup_steps=1', 'ra_sapo.ramp_steps=1']
        if selected_run and not rcvt_run:
            overrides += [f'sapo.selected_critic_checkpoint={args.critic_checkpoint.resolve()}',
                          f'sapo.selected_critic_sha256={critic_sha}']
        if fresh_probe:
            overrides += [f'data.train_files=[{training_parquet}]', 'data.shuffle=false']
        if args.window_probe:overrides+=['+sapo.capture_window=true']
        with initialize_config_dir(version_base=None, config_dir=str(ROOT / 'examples/vlnce')):
            cfg = compose(config_name=args.config_name, overrides=overrides)
        from verl.trainer.ppo.sapo_config import validate_sapo_config
        validate_sapo_config(cfg)
        if cfg.sapo.get('integrity_checks', False):
            if args.phase == 'smoke' and steps < (3 if window_run else 10):
                raise ValueError('Lifecycle gate requires at least10 real optimizer steps')
            if args.phase == 'train-eval' and not proof.get('lifecycle_verified', False):
                raise ValueError('Formal lifecycle experiment requires fresh-process reload proof')
        OmegaConf.save(cfg, run / 'resolved_config.yaml', resolve=True)
        train = spawn('train', [TRAIN, '-m', 'verl.trainer.main_ppo', '--config-path', str(ROOT / 'examples/vlnce'),
                                '--config-name', args.config_name, *overrides], model_gpus)
        state('frozen_critic_collection' if frozen_probe else
              ('smoke_training' if args.phase == 'smoke' else 'training'), local_steps=steps, training_pid=train.pid)
        wait_job(train, 6 * 3600 if args.phase == 'smoke' or frozen_probe or window_run else 72 * 3600)
        if frozen_probe:
            updates = [json.loads(s) for s in (run / 'checkpoints/sapo_updates.jsonl').read_text().splitlines()]
            if len(updates) != steps or any(u['metrics']['sapo/integrity_weight_version'] != 0
                                           or u['metrics']['sapo/critic_probe_only'] != 1 for u in updates):
                raise RuntimeError('Frozen probe incomplete or policy changed')
            stop(server)
            stop(train)
            state('fitting_frozen_critic', collected_episodes=8*steps)
            if cvt_probe:
                analysis = spawn('cvt_analysis', [TRAIN, probe_helper, '--phase', 'fit',
                    '--run-dir', str(run), '--device', 'cpu' if args.window_probe else 'cuda'], '' if args.window_probe else gpu_ids[2])
                wait_job(analysis, 7200 if args.window_probe else 3600)
                report = json.loads((run/('window_fits' if args.window_probe else 'cvt_fits')/'report.json').read_text())
                state('critic_cvt_probe_complete', episodes=512, promising_arms=[k for k,v in report['arms'].items() if v['passes']] if args.window_probe else report['promising_arms'],
                      policy_optimizer_steps=0, automatic_formal_training=False)
                return
            if target_probe:
                analysis = spawn('target_analysis', [TRAIN, 'tools/sapo_target_probe.py',
                    '--phase', 'fit', '--run-dir', str(run)], '')
                wait_job(analysis, 1800)
                report = json.loads((run / 'target_probe_report.json').read_text())
                state('critic_target_probe_complete', result=report['status'], episodes=512,
                      promising_arms=report['promising_arms'], policy_optimizer_steps=0,
                      automatic_formal_training=False)
                return
            analysis = spawn('critic_analysis', [TRAIN, 'tools/analyze_sapo_critic_probe.py',
                '--run-dir', str(run), '--expected-batches', str(steps)], '')
            wait_job(analysis, 1800)
            report = json.loads((run / 'critic_probe_report.json').read_text())
            state('critic_probe_complete', result=report['status'], episodes=report['episodes'],
                  policy_optimizer_steps=0, automatic_formal_training=False)
            return
        ckpt = run / f'checkpoints/global_step_{steps}'
        for required in ('sapo_state.json', 'data.pt', 'actor/huggingface/config.json'):
            if not (ckpt / required).is_file(): raise RuntimeError(f'Missing checkpoint file: {required}')
        lines = [json.loads(s) for s in (run / 'checkpoints/sapo_diagnostics.jsonl').read_text().splitlines()]
        if len(lines) != steps or lines[-1]['step'] != steps:
            raise RuntimeError('Incomplete diagnostics/global step')
        updates = [json.loads(s) for s in (run / 'checkpoints/sapo_updates.jsonl').read_text().splitlines()]
        if len(updates) != steps or updates[-1]['step'] != steps:
            raise RuntimeError('Training did not complete all optimizer updates')
        for update in updates:
            values = update['metrics']
            for key in ('actor/grad_norm', 'actor/pg_loss', 'sapo/value_loss', 'sapo/q_loss', 'sapo/ratio_mean'):
                if not math.isfinite(values[key]): raise RuntimeError(f'Invalid training metric: {key}')
            if values['actor/grad_norm'] <= 0: raise RuntimeError('No nonzero gradient observed')
        if not list((ckpt / 'actor').glob('optim_world_size_*_rank_*.pt')):
            raise RuntimeError('Optimizer state missing from checkpoint')
        stop(server)
        if args.phase == 'smoke':
            lifecycle_verified = False
            if cfg.sapo.get('integrity_checks', False):
                values = updates[-1]['metrics']
                if not window_run and values['sapo/probe_positive_return'] <= 0:
                    raise RuntimeError('No positive-return fixed probe to validate learning')
                if not selected_run and (values['sapo/probe_v_mse_improvement'] <= 1e-4 or values['sapo/probe_v_max_change'] <= 1e-4):
                    raise RuntimeError('Fixed real RGB probe did not learn V; do not launch formal run')
                if values['sapo/probe_q_max_change'] <= 1e-4:
                    raise RuntimeError('Fixed probe Q did not change across updates')
                if selected_run:
                    for update in updates:
                        metrics=update['metrics']
                        if metrics['selected_critic/grad_norm']<=0 or not math.isfinite(metrics['selected_critic/loss']):
                            raise RuntimeError('Selected critic failed learning checks')
                    if (values['selected_critic/max_change']<=1e-6
                            or values['sapo/probe_policy_logp_max_change']<=1e-5
                            or values['selected_critic/online_steps']!=steps*(int(cfg.rcvt.head_updates_per_batch) if args.config_name=='rcvt_v2' else 1)):
                        raise RuntimeError('Policy/critic update verification failed')
                if window_run:
                    active = float(cfg.sapo.window_mc.use_for_advantage)
                    for number, update in enumerate(updates, 1):
                        if update['metrics']['sapo/integrity_weight_version'] != number:
                            raise RuntimeError('Window pilot policy version did not advance')
                    for row in lines:
                        m = row['metrics']
                        if m['sapo/window_critic_active'] != active:
                            raise RuntimeError('A/B treatment flag mismatch')
                        change = m['sapo/window_used_advantage_change']
                        if not math.isfinite(change) or (not active and change != 0):
                            raise RuntimeError('Unexpected baseline advantage change')
                        if abs(m['sapo/lambda_mean'] - .95) > 1e-5:
                            raise RuntimeError('Window pilot lambda changed')
                    if active and max(r['metrics']['sapo/window_used_advantage_change'] for r in lines) <= 1e-4:
                        raise RuntimeError('Window critic did not influence policy advantages')
                if rcvt_run:
                    for row in lines[:10]:
                        if row['metrics']['rcvt/gate_used']!=0 or row['metrics']['sapo/lambda_mean']<.94999 or row['metrics']['sapo/lambda_mean']>.95001:
                            raise RuntimeError('RCVT readiness opened before ten completed batches')
                    if any(u['metrics']['rcvt/rho']!=0 or u['metrics']['rcvt/critic_hidden_grad_norm']!=0 for u in updates[:10]):
                        raise RuntimeError('Closed RCVT gate leaked backbone gradient')
                    saved=json.loads((ckpt/'sapo_state.json').read_text())['critic_readiness']
                    if saved['batches']!=steps:
                        raise RuntimeError('Readiness checkpoint lags optimizer step')
                reload_job = spawn('reload_probe', [TRAIN, '-m', 'torch.distributed.run', '--standalone',
                    '--nproc_per_node=2', 'tools/check_sapo_checkpoint_probe.py', '--run-dir', str(run),
                    '--step', str(steps)], model_gpus)
                wait_job(reload_job, 1800)
                for rank in range(2):
                    if json.loads((run / f'reload_probe_rank{rank}.json').read_text()).get('passed') is not True:
                        raise RuntimeError('Fresh-process checkpoint probe failed')
                lifecycle_verified = True
            if cfg.sapo.get('fp32_value_contrast', False) and not selected_run:
                for line in lines:
                    if line['metrics']['sapo/v_exact_zero_fraction'] > .95 or line['metrics']['sapo/q_exact_zero_fraction'] > .95:
                        raise RuntimeError('Value readout still collapses to exact zero; do not launch formal run')
                from safetensors import safe_open
                index = json.loads((ckpt / 'actor/huggingface/model.safetensors.index.json').read_text())
                weight_file = ckpt / 'actor/huggingface' / index['weight_map']['lm_head.weight']
                with safe_open(str(weight_file), framework='pt', device='cpu') as handle:
                    rows = handle.get_slice('lm_head.weight')[151665:151667].float()
                initial_index = json.loads((Path(cfg.actor_rollout_ref.model.path) / 'model.safetensors.index.json').read_text())
                with safe_open(str(Path(cfg.actor_rollout_ref.model.path) / initial_index['weight_map']['lm_head.weight']), framework='pt', device='cpu') as handle:
                    initial = handle.get_slice('lm_head.weight')[151665:151667].float()
                change = float(((rows[0]-rows[1])-(initial[0]-initial[1])).abs().max())
                if change <= 1e-8: raise RuntimeError('Value output rows did not update')
                (run / 'value_precision_check.json').write_text(json.dumps({'max_contrast_parameter_change': change}))
            proof = {'passed': True, 'steps': steps, 'checkpoint': str(ckpt), 'config_name': args.config_name,
                     'critic_sha256': critic_sha,
                     'lifecycle_verified': lifecycle_verified,
                     'credit_mode': 'rcvt_delayed_gated' if rcvt_run else cfg.sapo.advantage_mode,
                     'source_sha256': manifest,
                     'interactions': lines[-1]['interactions'],
                     'verified_optimizer_updates': len(updates), 'last_update': updates[-1]['metrics']}
            (run / 'SMOKE_PASS.json').write_text(json.dumps(proof, indent=2))
            state('smoke_complete', **{k: v for k, v in proof.items() if k != 'source_sha256'})
            return
        results = {}
        for eval_step in save_steps:
            state('starting_official613_eval')
            out = run / 'eval613' / f'step{eval_step}'
            out.mkdir(parents=True)
            ids = json.loads(IDS.read_text())
            if len(ids) != 613 or len(set(map(str, ids))) != 613: raise RuntimeError('Fixed613 ID file invalid')
            (run / 'eval_episode_ids.json').write_text(json.dumps(ids, indent=2))
            ckpt = run / f'checkpoints/global_step_{eval_step}'
            model = ckpt / 'actor/huggingface'
            vllm = spawn(f'eval_vllm_step{eval_step}', [str(STORAGE / 'envs/activevln_vllm/bin/vllm'), 'serve', str(model),
                         '--task', 'generate', '--trust-remote-code', '--limit-mm-per-prompt', 'image=200,video=0',
                         '--mm-processor-kwargs', '{"max_pixels":80000}', '--max-model-len', '32768',
                         '--enable-prefix-caching', '--disable-log-requests', '--gpu-memory-utilization', '0.85',
                         '--tensor-parallel-size', '2', '--seed', '2026', '--port', str(args.vllm_port),
                         '--logits-processor-pattern', '^verl\\.trainer\\.ppo\\.sapo\\.ReservedValueLogitsProcessor$'], model_gpus)
            wait_url(f'http://127.0.0.1:{args.vllm_port}/v1/models', vllm)
            proxy = spawn(f'eval_proxy_step{eval_step}', [TRAIN, 'tools/sapo_eval_proxy.py', '--port', str(args.proxy_port),
                                        '--backend-port', str(args.vllm_port)], '')
            wait_url(f'http://127.0.0.1:{args.proxy_port}/v1/models', proxy)
            evaluation = spawn(f'eval613_step{eval_step}', [SERVER, 'eval/vlnce/eval_vlnce.py', '--exp-config',
                                str(ROOT / 'vlnce_server/VLN_CE/vlnce_baselines/config/r2r_baselines/activevln_r2r_test.yaml'),
                                '--split-num', '16', '--result-path', str(out), '--action-space', 'r2r', '--max-turns', '120',
                                '--max-episodes', '613', '--subset-seed', '2026', '--generation-seed', '2026',
                                '--episode-ids-file', str(run / 'eval_episode_ids.json'), '--simulator-gpu-ids', '0,1',
                                '--disable-topdown-map'], habitat_gpus,
                               {'OPENAI_API_KEY': 'EMPTY', 'OPENAI_API_BASE': f'http://127.0.0.1:{args.proxy_port}/v1'}, server_env)
            state('official613_eval', checkpoint=str(ckpt), eval_pid=evaluation.pid)
            wait_job(evaluation, 12 * 3600)
            subprocess.run([SERVER, 'tools/rbs/summarize_official_eval.py', '--result-path', str(out),
                            '--expected-episodes', '613', '--episode-ids-file', str(run / 'eval_episode_ids.json'),
                            '--output', str(out / 'metrics.json')], env={**server_env, 'CUDA_VISIBLE_DEVICES': ''}, check=True)
            results[str(eval_step)] = json.loads((out / 'metrics.json').read_text())
            for child in (evaluation, proxy, vllm):
                stop(child)
        state('complete', checkpoints=save_steps, metrics=results, interactions=lines[-1]['interactions'])
    except BaseException as error:
        state('failed_checkpoint_preserved', error=repr(error))
        raise
    finally:
        for job in reversed(children): stop(job)
        subprocess.run(['df', '-h', '/userdata', '/dev/shm'], check=False)


if __name__ == '__main__': main()
