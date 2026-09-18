"""Bounded CPU supervisor: tests -> real smoke -> fresh official350+100 ->613.

Run inside tmux. Never skips acceptance tests or deletes old artifacts.
"""
import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time

import psutil

ROOT=Path(__file__).resolve().parents[1]
PY='/userdata/chenkq/rae_vln/envs/activevln_vllm/bin/python'
BASE=Path('/userdata/chenkq/rae_vln')
BASELINE=BASE/'eval_results/activevln_completion_aligned_v15_official_rl350_seed2026_local50_official613_20260914_v15_official_rl350_freshopt_v1/step0/metrics.json'


def main():
    p=argparse.ArgumentParser();p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--formal100',action='store_true');args=p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':
        raise ValueError('Supervisor must be CPU-only; GPU children explicitly use0123')
    root=args.run_dir.resolve()
    if not root.is_relative_to('/userdata/chenkq') or root.exists():
        raise ValueError('New user-owned output required')
    root.mkdir(parents=True);os.chdir(ROOT)
    env={**os.environ,'PYTHONPATH':str(ROOT),'ACTIVEVLN_ROOT':str(ROOT),'PYTHONUNBUFFERED':'1',
         'OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'2','TMPDIR':'/userdata/chenkq/tmp',
         'HF_HOME':str(BASE/'hf_cache'),'XDG_CACHE_HOME':str(BASE/'cache')}
    hashes={}
    for pattern in ('verl/**/*.py','tools/*.py','examples/vlnce/*.yaml','examples/vlnce/algorithm/*.yaml',
                    'tests/trainer/test*rcvt*.py','vlnce_server/*.py','eval/vlnce/*.py'):
        for path in ROOT.glob(pattern):
            relative=path.relative_to(ROOT)
            hashes[str(relative)]=hashlib.sha256(path.read_bytes()).hexdigest()
            dest=root/'source_snapshot'/relative;dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(path,dest)
    protocol=dict(source_root=str(ROOT),source_sha256=hashes,seed=2026,python=PY,gpus='0,1,2,3',
        official350=str(BASE/'hf_cache/activevln/Qwen2.5-VL-3B_rl_r2r_4000'),smoke_steps=10,formal_steps=100,
        fresh_actor_optimizer=True,fresh_critic=True,fresh_readiness=True,eval_episodes=613,save_steps=[100],
        normalization='stateless RMS',critic_width=32,prior_success_mass=.01,
        readiness_min_batches=10,readiness_full_skill=.20,lambda_range=[.90,.95,.98],rho_max=.05,
        source_spec=str(ROOT.parent/'RCVT_Codex_Implementation_Spec.md'),
        deviations=['Infrastructure failures stop fail-closed; no automatic silent resampling.',
                    'Legacy independent-MC remains stopped per latest explicit user instruction.',
                    'Gradient norm diagnostics at hidden interface; no claim of parameter-gradient norm cap.',
                    'Clock-only prior is logged, not part of readiness formula.'],
        initialized_utc=dt.datetime.now(dt.timezone.utc).isoformat())
    spec=ROOT.parent/'RCVT_Codex_Implementation_Spec.md'
    protocol['spec_sha256']=hashlib.sha256(spec.read_bytes()).hexdigest()
    (root/'protocol.json').write_text(json.dumps(protocol,indent=2))
    shutil.copyfile(spec,root/'IMPLEMENTATION_SPEC.md')
    child=None

    def status(phase,**detail):
        value=dict(phase=phase,utc=dt.datetime.now(dt.timezone.utc).isoformat(),**detail)
        tmp=root/'status.tmp';tmp.write_text(json.dumps(value,indent=2));tmp.replace(root/'status.json')
        print(json.dumps(value),flush=True)

    def execute(name,command,gpus,seconds):
        nonlocal child
        changed=[p for p,h in hashes.items() if hashlib.sha256((ROOT/p).read_bytes()).hexdigest()!=h]
        if changed:raise RuntimeError(f'Source changed after acceptance snapshot: {changed}')
        if gpus:
            subprocess.run(['nvidia-smi'],check=True)
            subprocess.run(['df','-h','/userdata','/dev/shm'],check=True)
        log=root/f'{name}.log'
        print(f'LAUNCH GPUs={gpus!r} child-background log={log} command={command}',flush=True)
        with log.open('w') as handle:
            child=subprocess.Popen(command,env={**env,'CUDA_VISIBLE_DEVICES':gpus},stdout=handle,stderr=subprocess.STDOUT,start_new_session=True)
        (root/f'{name}.command.json').write_text(json.dumps(dict(command=command,gpus=gpus,pid=child.pid,log=str(log)),indent=2))
        status(name,pid=child.pid,log=str(log))
        start=time.monotonic()
        while child.poll() is None:
            if time.monotonic()-start>seconds:
                raise TimeoutError(f'{name} exceeded bounded {seconds}s budget')
            time.sleep(10)
        if child.returncode:raise RuntimeError(f'{name} failed: exit{child.returncode}; see {log}')
        child=None

    def stop(signum,frame):raise KeyboardInterrupt(f'Supervisor signal{signum}')
    signal.signal(signal.SIGTERM,stop)
    try:
        if psutil.disk_usage('/userdata').free<150*1024**3:
            raise RuntimeError('Need150GiB free; no automatic deletion')
        owned=subprocess.check_output(['find','/userdata/chenkq','-user','root','-print','-quit'],text=True).strip()
        if owned:raise RuntimeError(f'Root-owned file: {owned}')
        # TRAIN-only evidence for fixed support; no benchmark-guided choices.
        source=BASE/'logs/activevln_sapo/residual_official350_100_0123_20260917/formal100/checkpoints/sapo_diagnostics.jsonl'
        rows=[r for line in source.open() for r in json.loads(line)['turns']]
        rewards=[r['reward'] for r in rows if r['done'] and r['reward']>0]
        if any(r['reward']!=0 and not r['done'] for r in rows):raise ValueError('Nonterminal reward outside RCVT v1')
        if not rewards or all(abs(r-15)<1e-5 for r in rewards):raise ValueError('Revisit predeclared reward-bin choice')
        (root/'reward_preflight.json').write_text(json.dumps(dict(source=str(source),sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
            split='train',turns=len(rows),successes=len(rewards),min_reward=min(rewards),max_reward=max(rewards),reward_bins=6),indent=2))
        execute('cpu_tests',[PY,'-m','unittest','tests.trainer.test_rcvt','tests.trainer.test_selected_critic',
            'tests.trainer.test_sapo_actor_integration','tests.trainer.test_sapo','tests.trainer.test_sapo_cvt','tests.trainer.test_sapo_precision'],'',300)
        execute('two_rank_cpu',[PY,'-m','torch.distributed.run','--standalone','--nproc_per_node=2',
            'tools/rcvt_distributed_smoke.py','--run-dir',str(root)],'',180)
        common=[PY,'tools/run_sapo_experiment.py','--config-name','rcvt','--steps','100','--save-steps','100']
        execute('real10_smoke',common+['--phase','smoke','--smoke-steps','10','--run-dir',str(root/'smoke')],'0,1,2,3',5400)
        proof=json.loads((root/'smoke/SMOKE_PASS.json').read_text())
        reloads=[json.loads((root/f'smoke/reload_probe_rank{r}.json').read_text()) for r in range(2)]
        if not proof['passed'] or not proof['lifecycle_verified'] or not all(r['passed'] and r.get('forced_rho_probe_only_no_optimizer_steps') for r in reloads):
            raise RuntimeError('Incomplete RCVT acceptance evidence')
        acceptance=dict(passed=True,smoke=proof,reloads=reloads,formal_from_smoke=False)
        (root/'ACCEPTANCE.json').write_text(json.dumps(acceptance,indent=2))
        status('acceptance_passed',summary=str(root/'ACCEPTANCE.json'),last_update=proof['last_update'])
        if not args.formal100:return
        execute('formal100_eval613',common+['--phase','train-eval','--run-dir',str(root/'formal100'),
            '--smoke-proof',str(root/'smoke/SMOKE_PASS.json')],'0,1,2,3',8*3600)
        metrics=json.loads((root/'formal100/eval613/step100/metrics.json').read_text())
        baseline=json.loads(BASELINE.read_text())
        if metrics['episodes']!=613:raise RuntimeError('Incorrect evaluation count')
        result=dict(metrics=metrics,baseline=baseline,sr_delta=metrics['sr']-baseline['sr'],spl_delta=metrics['spl']-baseline['spl'])
        (root/'result.json').write_text(json.dumps(result,indent=2))
        (root/'REPORT.md').write_text(f'# Fresh RCVT official350 +100, same613\n\nSR {metrics["sr"]:.2%} vs {baseline["sr"]:.2%}; SPL {metrics["spl"]:.2%} vs {baseline["spl"]:.2%}.\n\nSingle-seed pilot, not proof of generalization or novelty.\n')
        status('complete',**result)
    except BaseException as error:
        status('failed_outputs_preserved',error=repr(error));raise
    finally:
        if child is not None and child.poll() is None:
            subprocess.run(['ps','-fp',str(child.pid)],check=False)
            subprocess.run(['nvidia-smi'],check=False)
            if psutil.Process(child.pid).uids().real!=os.getuid():raise RuntimeError('Foreign child')
            child.terminate()
            try:child.wait(timeout=60)
            except subprocess.TimeoutExpired:
                targets=psutil.Process(child.pid).children(recursive=True)+[psutil.Process(child.pid)]
                for p in targets:
                    if p.uids().real!=os.getuid():raise RuntimeError('Foreign descendant')
                    print(f'STOP owned {p.pid} {p.cmdline()}',flush=True);p.terminate()
                _,alive=psutil.wait_procs(targets,timeout=20)
                for p in alive:p.kill()


if __name__=='__main__':main()
