"""Bounded sequential ablation queue. Run in tmux with explicit GPUs0123."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys

import psutil

# The controller must not create CUDA contexts merely by importing verl's
# torch.cuda.is_available() check. Only explicitly assigned children use GPUs.
_assigned = os.environ.get('CUDA_VISIBLE_DEVICES')
os.environ['CUDA_VISIBLE_DEVICES'] = ''
from tools.sapo_readout_cv import write_json
from tools.sapo_cvt_probe import PREVIOUS, specification
if _assigned is None:
    os.environ.pop('CUDA_VISIBLE_DEVICES', None)
else:
    os.environ['CUDA_VISIBLE_DEVICES'] = _assigned

ROOT = Path(__file__).resolve().parents[1]
PYTHON = '/userdata/chenkq/rae_vln/envs/activevln_vllm/bin/python'


def gpu_preflight(ids=('0','1','2','3')):
    subprocess.run(['nvidia-smi'],check=True)
    rows=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used',
                                  '--format=csv,noheader,nounits'],text=True)
    found={}
    for row in rows.splitlines():
        i,m=[v.strip() for v in row.split(',')]
        if i in ids:
            found[i]=int(m)
    if set(found)!=set(ids) or any(found.values()):
        raise RuntimeError(f'Authorized GPUs occupied or unavailable: {found}; no process will be killed')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--run-dir',type=Path,required=True)
    args=parser.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='0,1,2,3':
        raise ValueError('Queue requires explicit authorized GPUs0,1,2,3')
    run=args.run_dir.resolve()
    if not run.is_relative_to('/userdata/chenkq') or run.exists():
        raise ValueError('Use a new user-owned queue directory')
    os.chdir(ROOT)
    gpu_preflight()
    subprocess.run(['df','-h','/userdata','/dev/shm'],check=True)
    if psutil.disk_usage('/userdata').free<90*1024**3:
        raise RuntimeError('Less than90GiB free; no automatic deletion')
    owned=subprocess.check_output(['find','/userdata/chenkq','-user','root','-print','-quit'],text=True).strip()
    if owned:
        raise RuntimeError(f'Root-owned file: {owned}')
    run.mkdir(parents=True)
    env={**os.environ,'PYTHONPATH':str(ROOT),'PYTHONUNBUFFERED':'1','OMP_NUM_THREADS':'2',
         'MKL_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'2','TMPDIR':'/userdata/chenkq/tmp',
         'HF_HOME':'/userdata/chenkq/rae_vln/hf_cache','XDG_CACHE_HOME':'/userdata/chenkq/rae_vln/cache'}
    paths=set()
    for pattern in ('verl/**/*.py','tools/*sapo*.py','examples/vlnce/*.yaml',
                    'examples/vlnce/algorithm/*.yaml','tests/trainer/test_sapo*.py'):
        paths.update(ROOT.glob(pattern))
    hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}
    for name in hashes:
        destination=run/'source_snapshot'/name
        destination.parent.mkdir(parents=True,exist_ok=True)
        destination.write_bytes((ROOT/name).read_bytes())
    manifest={**specification(),'source_sha256':hashes,'allowed_gpus':'0,1,2,3','python':PYTHON,
              'source_features':str(PREVIOUS),'start_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
              'git_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
              'stages':['unit_tests','gpu_smoke','old512_exploratory21_fits','fresh512_collection_and21_fits'],
              'automatic_formal_training':False}
    write_json(run/'queue_protocol.json',manifest)
    (run/'working_tree.diff').write_text(subprocess.check_output(['git','diff','--','.'],text=True))
    child=None

    def status(phase,**detail):
        data=dict(phase=phase,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),**detail)
        write_json(run/'status.json',data)
        print(json.dumps(data),flush=True)

    def interrupted(signum,frame):
        raise KeyboardInterrupt(f'Queue signal{signum}')
    signal.signal(signal.SIGTERM,interrupted)

    def execute(name,command,gpus,timeout):
        nonlocal child
        changed=[p for p,h in hashes.items() if hashlib.sha256((ROOT/p).read_bytes()).hexdigest()!=h]
        if changed:
            raise RuntimeError(f'Code changed after queue precommit: {changed}')
        if gpus:
            gpu_preflight(tuple(gpus.split(',')))
        log=run/f'{name}.log'
        print(f'LAUNCH {name} GPUs={gpus!r} background-child log={log}: {shlex.join(command)}',flush=True)
        with log.open('w') as handle:
            child=subprocess.Popen(command,env={**env,'CUDA_VISIBLE_DEVICES':gpus},stdout=handle,
                                   stderr=subprocess.STDOUT,start_new_session=True)
        write_json(run/f'{name}.command.json',dict(command=command,pid=child.pid,gpus=gpus,log=str(log)))
        status(name,pid=child.pid,log=str(log))
        child.wait(timeout=timeout)
        if child.returncode:
            raise RuntimeError(f'{name} exited{child.returncode}; see{log}')
        child=None

    try:
        tests=['tests.trainer.test_sapo_cvt','tests.trainer.test_sapo_target_probe',
               'tests.trainer.test_sapo_readout_cv','tests.trainer.test_sapo_critic_probe',
               'tests.trainer.test_sapo','tests.trainer.test_sapo_precision','tests.trainer.test_sapo_actor_integration']
        execute('unit_tests',[PYTHON,'-m','unittest',*tests], '',300)
        execute('gpu_smoke',[PYTHON,'tools/sapo_cvt_probe.py','--phase','smoke','--source',str(PREVIOUS),
                            '--run-dir',str(run),'--device','cuda'],'2',300)
        execute('development_fits',[PYTHON,'tools/sapo_cvt_probe.py','--phase','fit','--source',str(PREVIOUS),
                    '--run-dir',str(run),'--device','cuda','--exploratory'],'2',3600)
        execute('fresh_confirmation',[PYTHON,'tools/run_sapo_experiment.py','--phase','critic-cvt-probe',
                    '--config-name','ra_sapo_critic_cvt_probe','--run-dir',str(run/'fresh512'),
                    '--steps','64','--save-steps','64'],'0,1,2,3',8*3600)
        dev=json.loads((run/'cvt_fits/report.json').read_text())
        fresh=json.loads((run/'fresh512/cvt_fits/report.json').read_text())
        write_json(run/'report.json',dict(development=dev,confirmation=fresh,
            policy_optimizer_steps=0,benchmark_episodes_used=0,
            next_action='Online lifecycle smoke then paired613 eval only for convincing candidates; no automatic blind RL.'))
        lines=['# CVT critic ablations','',
               'No policy optimizer steps; these are not navigation SR results.','',
               '| Arm | Fresh V skill | Fresh Q skill | Pass screening |',
               '|---|---:|---:|---|']
        for arm,entry in fresh['arms'].items():
            lines.append(f'| {arm} | {entry["heads"]["v"]["skill_mean"]:.2%} | {entry["heads"]["q"]["skill_mean"]:.2%} | {entry["promising"]} |')
        lines += ['',f'Promising: {fresh["promising_arms"]}',
                  'Full diagnostics and corrected paired bootstrap intervals are in report.json.',
                  'Reliability JS is diagnostic only; low inconsistency is not proof of accurate values.']
        (run/'REPORT.md').write_text('\n'.join(lines)+'\n')
        status('complete',promising_arms=fresh['promising_arms'],report=str(run/'REPORT.md'),
               policy_optimizer_steps=0,benchmark_episodes_used=0)
    except BaseException as error:
        status('failed_outputs_preserved',error=repr(error))
        raise
    finally:
        if child is not None and child.poll() is None:
            # Ask only our child controller to clean up its recorded workers.
            subprocess.run(['ps','-fp',str(child.pid)],check=False)
            subprocess.run(['nvidia-smi'],check=False)
            parent=psutil.Process(child.pid)
            descendants=parent.children(recursive=True)
            if parent.uids().real!=os.getuid():
                raise RuntimeError('Refusing to stop foreign process')
            child.terminate()
            try:
                child.wait(timeout=90)
            except subprocess.TimeoutExpired:
                for process in descendants+[parent]:
                    try:
                        if process.uids().real!=os.getuid():
                            raise RuntimeError('Refusing to stop foreign descendant')
                        print(f'STOP owned PID={process.pid} cmd={process.cmdline()}',flush=True)
                        process.terminate()
                    except psutil.NoSuchProcess:
                        pass
                _,alive=psutil.wait_procs(descendants+[parent],timeout=20)
                for process in alive:
                    print(f'KILL unresponsive owned PID={process.pid}',flush=True)
                    process.kill()
        subprocess.run(['df','-h','/userdata','/dev/shm'],check=False)


if __name__=='__main__':
    main()
