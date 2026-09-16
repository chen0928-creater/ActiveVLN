"""Bounded, isolated SAPO smoke or 100-step+official613 controller. Run in tmux."""
import argparse
import datetime
import hashlib
import json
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

ROOT = Path('/userdata/chenkq/rae_vln/code/VLN/ActiveVLN')
HOME = Path('/userdata/chenkq/rae_vln')
TRAIN = str(HOME / 'envs/activevln_vllm/bin/python')
SERVER = str(HOME / 'envs/activevln_server_017/bin/python')
IDS = HOME / 'eval_results/activevln_completion_aligned_v15_official_rl350_seed2026_local50_official613_20260914_v15_official_rl350_freshopt_v1/eval_episode_ids.json'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--phase', choices=['smoke', 'train-eval'], required=True)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--smoke-proof', type=Path)
    p.add_argument('--server-port', type=int, default=5013)
    p.add_argument('--vllm-port', type=int, default=8013)
    p.add_argument('--proxy-port', type=int, default=8014)
    args = p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '0,1,2,3':
        raise RuntimeError('This run is authorized only on physical GPUs0,1,2,3')
    os.chdir(ROOT)
    run = args.run_dir.resolve()
    if not run.is_relative_to('/userdata/chenkq') or run.exists():
        raise ValueError('Use a new experiment directory under /userdata/chenkq')
    if args.phase == 'train-eval':
        if args.smoke_proof is None:
            raise ValueError('Formal training requires the completed smoke proof')
        proof = json.loads(args.smoke_proof.read_text())
        if proof.get('passed') is not True: raise ValueError('Smoke did not pass')
    for port in (args.server_port, args.vllm_port, args.proxy_port):
        with socket.socket() as sock: sock.bind(('127.0.0.1', port))
    subprocess.run(['nvidia-smi'], check=True)
    subprocess.run(['df', '-h', '/userdata', '/dev/shm'], check=True)
    if psutil.disk_usage('/userdata').free < 90 * 1024**3:
        raise RuntimeError('Need >=90GiB free for full state and HF export; no auto-deletion')
    root_owned = subprocess.check_output(['find', '/userdata/chenkq', '-user', 'root', '-print', '-quit'], text=True).strip()
    if root_owned: raise RuntimeError(f'Root-owned file: {root_owned}')
    run.mkdir(parents=True)
    env = os.environ.copy()
    env.update(PYTHONPATH=str(ROOT) + ':' + str(ROOT / 'vlnce_server'), PYTHONUNBUFFERED='1',
               HF_HOME=str(HOME / 'hf_cache'), TRANSFORMERS_CACHE=str(HOME / 'hf_cache'),
               HF_DATASETS_CACHE=str(HOME / 'hf_cache/datasets'), TORCH_HOME=str(HOME / 'cache/torch'),
               XDG_CACHE_HOME=str(HOME / 'cache'), TMPDIR='/userdata/chenkq/t/sapo',
               VLLM_USE_V1='0', HYDRA_FULL_ERROR='1', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2',
               OPENBLAS_NUM_THREADS='2', NUMEXPR_NUM_THREADS='2', TOKENIZERS_PARALLELISM='false',
               NO_PROXY='127.0.0.1,localhost', no_proxy='127.0.0.1,localhost',
               MAGNUM_LOG='quiet', HABITAT_SIM_LOG='quiet', RAY_DEDUP_LOGS='0')
    env.pop('RAY_ADDRESS', None)
    Path(env['TMPDIR']).mkdir(parents=True, exist_ok=True)
    server_lib = HOME / 'envs/activevln_server_017/lib'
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
                    'tools/*sapo*.py', 'eval/vlnce/eval_vlnce.py', 'vlnce_server/*.py'):
        for file in ROOT.glob(pattern):
            manifest[str(file.relative_to(ROOT))] = hashlib.sha256(file.read_bytes()).hexdigest()
    (run / 'source_sha256.json').write_text(json.dumps(manifest, indent=2))
    (run / 'git_commit.txt').write_text(subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True))
    try:
        state('starting_habitat', allowed_gpus='0,1,2,3', model_init='official_rl350_model_only', seed=2026)
        server = spawn('habitat_train', ['bash', 'examples/vlnce/start_server_h800.sh'], '0,1',
                       {'SERVER_PORT': str(args.server_port), 'SERVER_GPU_PLAN': '8,8'})
        wait_url(f'http://127.0.0.1:{args.server_port}/health', server)
        subprocess.run([TRAIN, 'tools/rbs/check_vlnce_server_coverage.py', '--server-url',
                        f'http://127.0.0.1:{args.server_port}', '--parquet',
                        str(HOME / 'data/activevln_training/r2r_4000_train.parquet'), '--parquet',
                        str(HOME / 'data/activevln_training/r2r_val_unseen_stratified613_seed5552.parquet')],
                       env={**env, 'CUDA_VISIBLE_DEVICES': ''}, check=True)
        steps = 2 if args.phase == 'smoke' else 100
        batch = 2 if args.phase == 'smoke' else 8
        overrides = [f'trainer.experiment_name={run.name}', f'trainer.default_local_dir={run}/checkpoints',
                     'trainer.total_training_steps=100', f'trainer.run_until_step={steps}',
                     f'trainer.save_freq={steps}', f'trainer.checkpoint_save_steps=[{steps}]',
                     'trainer.total_epochs=1', 'trainer.save_best_only=false',
                     f'data.train_batch_size={batch}', f'actor_rollout_ref.actor.ppo_mini_batch_size={batch}',
                     f'actor_rollout_ref.rollout.agent.base_url=http://127.0.0.1:{args.server_port}',
                     'actor_rollout_ref.model.enable_activation_offload=true',
                     'actor_rollout_ref.rollout.gpu_memory_utilization=0.40',
                     'ray_init.num_cpus=8', 'ray_init.include_dashboard=false',
                     'hydra.run.dir=' + str(run / 'hydra')]
        if args.phase == 'smoke': overrides += ['ra_sapo.warmup_steps=1', 'ra_sapo.ramp_steps=1']
        with initialize_config_dir(version_base=None, config_dir=str(ROOT / 'examples/vlnce')):
            cfg = compose(config_name='ra_sapo', overrides=overrides)
        from verl.trainer.ppo.sapo_config import validate_sapo_config
        validate_sapo_config(cfg)
        OmegaConf.save(cfg, run / 'resolved_config.yaml', resolve=True)
        train = spawn('train', [TRAIN, '-m', 'verl.trainer.main_ppo', '--config-path', str(ROOT / 'examples/vlnce'),
                                '--config-name', 'ra_sapo', *overrides], '2,3')
        state('smoke_training' if steps == 2 else 'training', local_steps=steps, training_pid=train.pid)
        wait_job(train, 6 * 3600 if steps == 2 else 72 * 3600)
        ckpt = run / f'checkpoints/global_step_{steps}'
        for required in ('sapo_state.json', 'data.pt', 'actor/huggingface/config.json'):
            if not (ckpt / required).is_file(): raise RuntimeError(f'Missing checkpoint file: {required}')
        lines = [json.loads(s) for s in (run / 'checkpoints/sapo_diagnostics.jsonl').read_text().splitlines()]
        if len(lines) != steps or lines[-1]['step'] != steps:
            raise RuntimeError('Incomplete diagnostics/global step')
        stop(server)
        if args.phase == 'smoke':
            proof = {'passed': True, 'steps': steps, 'checkpoint': str(ckpt),
                     'fixed_lambda_step': 1, 'adaptive_lambda_step': 2, 'source_sha256': manifest,
                     'interactions': lines[-1]['interactions']}
            (run / 'SMOKE_PASS.json').write_text(json.dumps(proof, indent=2))
            state('smoke_complete', **{k: v for k, v in proof.items() if k != 'source_sha256'})
            return
        state('starting_official613_eval')
        out = run / 'eval613'
        out.mkdir()
        ids = json.loads(IDS.read_text())
        if len(ids) != 613 or len(set(map(str, ids))) != 613: raise RuntimeError('Fixed613 ID file invalid')
        (run / 'eval_episode_ids.json').write_text(json.dumps(ids, indent=2))
        model = ckpt / 'actor/huggingface'
        vllm = spawn('eval_vllm', [str(HOME / 'envs/activevln_vllm/bin/vllm'), 'serve', str(model),
                     '--task', 'generate', '--trust-remote-code', '--limit-mm-per-prompt', 'image=200,video=0',
                     '--mm-processor-kwargs', '{"max_pixels":80000}', '--max-model-len', '32768',
                     '--enable-prefix-caching', '--disable-log-requests', '--gpu-memory-utilization', '0.85',
                     '--tensor-parallel-size', '2', '--seed', '2026', '--port', str(args.vllm_port),
                     '--logits-processor-pattern', '^verl\\.trainer\\.ppo\\.sapo\\.ReservedValueLogitsProcessor$'], '2,3')
        wait_url(f'http://127.0.0.1:{args.vllm_port}/v1/models', vllm)
        proxy = spawn('eval_proxy', [TRAIN, 'tools/sapo_eval_proxy.py', '--port', str(args.proxy_port),
                                    '--backend-port', str(args.vllm_port)], '')
        wait_url(f'http://127.0.0.1:{args.proxy_port}/v1/models', proxy)
        evaluation = spawn('eval613', [SERVER, 'eval/vlnce/eval_vlnce.py', '--exp-config',
                            str(ROOT / 'vlnce_server/VLN_CE/vlnce_baselines/config/r2r_baselines/activevln_r2r_test.yaml'),
                            '--split-num', '16', '--result-path', str(out), '--action-space', 'r2r', '--max-turns', '120',
                            '--max-episodes', '613', '--subset-seed', '2026', '--generation-seed', '2026',
                            '--episode-ids-file', str(run / 'eval_episode_ids.json'), '--simulator-gpu-ids', '0,1',
                            '--disable-topdown-map'], '0,1',
                           {'OPENAI_API_KEY': 'EMPTY', 'OPENAI_API_BASE': f'http://127.0.0.1:{args.proxy_port}/v1'}, server_env)
        state('official613_eval', checkpoint=str(ckpt), eval_pid=evaluation.pid)
        wait_job(evaluation, 12 * 3600)
        subprocess.run([SERVER, 'tools/rbs/summarize_official_eval.py', '--result-path', str(out),
                        '--expected-episodes', '613', '--episode-ids-file', str(run / 'eval_episode_ids.json'),
                        '--output', str(out / 'metrics.json')], env={**server_env, 'CUDA_VISIBLE_DEVICES': ''}, check=True)
        state('complete', checkpoint=str(ckpt), metrics=json.loads((out / 'metrics.json').read_text()),
              interactions=lines[-1]['interactions'])
    except BaseException as error:
        state('failed_checkpoint_preserved', error=repr(error))
        raise
    finally:
        for job in reversed(children): stop(job)
        subprocess.run(['df', '-h', '/userdata', '/dev/shm'], check=False)


if __name__ == '__main__': main()
