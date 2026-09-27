"""CPU supervisor: first full independentMC eval, then one residual100+613 run."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time

ROOT=Path(__file__).resolve().parents[1]
PYTHON='/userdata/chenkq/rae_vln/envs/activevln_vllm/bin/python'


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--prior-run',type=Path,required=True)
    parser.add_argument('--critic-run',type=Path,required=True)
    parser.add_argument('--run-dir',type=Path,required=True)
    args=parser.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise ValueError('CPU-only supervisor required')
    run=args.run_dir.resolve()
    if not run.is_relative_to('/userdata/chenkq') or run.exists():raise ValueError('New user-owned queue directory required')
    run.mkdir(parents=True)
    os.chdir(ROOT)
    hashes={}
    for pattern in ('verl/**/*.py','tools/*.py','examples/vlnce/**/*.yaml','tests/trainer/test_selected*.py'):
        for path in ROOT.glob(pattern):
            relative=str(path.relative_to(ROOT));hashes[relative]=hashlib.sha256(path.read_bytes()).hexdigest()
            target=run/'source_snapshot'/relative;target.parent.mkdir(parents=True,exist_ok=True)
            target.write_bytes(path.read_bytes())
    (run/'protocol.json').write_text(json.dumps(dict(prior_run=str(args.prior_run),critic_run=str(args.critic_run),
        source_sha256=hashes,arm='residual_transport',seed=2026,steps=100,eval=613,
        policy_origin='official350 model-only, not previous experiment final checkpoint',
        gpus='0,1,2,3',shared_task_encoder=True,backbone_critic_gradients=False,adaptive_lambda=False,
        wait_timeout_hours=12,formal_timeout_hours=8,stop_on_prior_failure=True),indent=2))
    child=None
    def status(phase,**detail):
        obj=dict(phase=phase,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),**detail)
        temporary=run/'status.tmp';temporary.write_text(json.dumps(obj,indent=2));temporary.replace(run/'status.json')
        print(json.dumps(obj),flush=True)
    def interrupted(signum,frame):raise KeyboardInterrupt(f'signal{signum}')
    signal.signal(signal.SIGTERM,interrupted)
    try:
        status('waiting_for_independent_mc_eval_and_residual_fit')
        start=time.monotonic()
        while True:
            if time.monotonic()-start>12*3600:raise TimeoutError('Predecessor wait exceeded12hours')
            states=[]
            for path in (args.prior_run,args.critic_run):
                state=json.loads((path/'status.json').read_text()) if (path/'status.json').exists() else {}
                phase=state.get('phase','')
                if phase.startswith(('failed','stopped')):raise RuntimeError(f'Predecessor {path} failed/stopped: {state}')
                states.append(phase=='complete')
            if all(states):break
            time.sleep(30)
        metrics=json.loads((args.prior_run/'formal100/eval613/step100/metrics.json').read_text())
        if metrics['episodes']!=613:raise ValueError('Prior evaluation must finish exactly613')
        if any(hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=h for name,h in hashes.items()):
            raise RuntimeError('New version code changed during wait')
        checkpoint=args.critic_run/'residual_transport_seed2026.pt'
        env={**os.environ,'CUDA_VISIBLE_DEVICES':'','PYTHONPATH':str(ROOT),'ACTIVEVLN_ROOT':str(ROOT),
             'OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'2','PYTHONUNBUFFERED':'1',
             'TMPDIR':'/userdata/chenkq/tmp','XDG_CACHE_HOME':'/userdata/chenkq/rae_vln/cache',
             'HF_HOME':'/userdata/chenkq/rae_vln/hf_cache'}
        command=[PYTHON,'tools/auto_selected_handoff.py','--report-root',
                 '/userdata/chenkq/rae_vln/logs/activevln_sapo/cvt_ablations_0123_20260917',
                 '--run-dir',str(run/'residual100'),'--user-requested-exploratory-arm','residual_transport',
                 '--exploratory-critic-checkpoint',str(checkpoint)]
        log=run/'residual100.controller.log'
        print(f'LAUNCH CPU supervisor; child GPUs0123; background log={log}; command={command}',flush=True)
        with log.open('w') as handle:
            child=subprocess.Popen(command,env=env,stdout=handle,stderr=subprocess.STDOUT,start_new_session=True)
        (run/'command.json').write_text(json.dumps(dict(command=command,pid=child.pid,log=str(log)),indent=2))
        status('residual_smoke_then100_eval613',pid=child.pid)
        code=child.wait(timeout=8*3600)
        if code:raise RuntimeError(f'Residual controller exit{code}; see{log}')
        result=json.loads((run/'residual100/result.json').read_text())
        comparison=dict(independent_mc=metrics,residual=result['metrics'],
            sr_delta=result['metrics']['sr']-metrics['sr'],spl_delta=result['metrics']['spl']-metrics['spl'],
            limitation='Single-seed exploratory comparison; not a causal effect estimate or confirmation of generalization')
        (run/'comparison.json').write_text(json.dumps(comparison,indent=2))
        status('complete',comparison=comparison)
    except BaseException as error:
        status('failed_outputs_preserved',error=repr(error));raise
    finally:
        if child is not None and child.poll() is None:
            subprocess.run(['ps','-fp',str(child.pid)],check=False)
            # Child has a bounded SIGTERM handler that cleans its own descendants.
            child.terminate()
            try:child.wait(timeout=180)
            except subprocess.TimeoutExpired:
                status('cleanup_requires_inspection',pid=child.pid)


if __name__=='__main__':main()
