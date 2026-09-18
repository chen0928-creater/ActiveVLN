"""Wait for the precommitted fresh report, then gate one official350+100 run."""
import argparse
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time

import psutil

ROOT=Path(__file__).resolve().parents[1]
PYTHON='/userdata/chenkq/rae_vln/envs/activevln_vllm/bin/python'
ARMS=('independent_td1','independent_n5','independent_mc','mlp_mc','cvt_mc','cvt_transport')
BASELINE=Path('/userdata/chenkq/rae_vln/eval_results/activevln_completion_aligned_v15_official_rl350_seed2026_local50_official613_20260914_v15_official_rl350_freshopt_v1/step0/metrics.json')


def select(report):
    if report.get('phase')!='complete' or report.get('exploratory') is not False:
        raise ValueError('Require completed FRESH confirmation, not old512 exploratory scores')
    if report.get('policy_optimizer_steps')!=0 or report.get('benchmark_episodes_used')!=0:
        raise ValueError('Unexpected policy/benchmark use during critic screening')
    choices=[]
    for arm in ARMS:
        row=report['arms'][arm]
        good=row['promising'] and arm in report['promising_arms']
        for head in ('v','q'):
            metrics=row['heads'][head]
            good=good and metrics['passes'] and metrics['skill_min']>.05 and metrics['ev_mean']>.02
            good=good and metrics['gain_vs_shared_td1_familywise_ci'][0]>0
            good=good and metrics['gain_vs_fit_constant_ci95'][0]>0
            if arm.startswith('cvt_'):
                good=good and metrics['gain_vs_clock_prior_familywise_ci'][0]>0
            if arm=='cvt_transport':
                good=good and metrics['gain_vs_cvt_mc_familywise_ci'][0]>0
        score=min(row['heads'][h]['skill_mean'] for h in ('v','q'))
        if not math.isfinite(score):
            raise ValueError('Nonfinite candidate score')
        if good:
            choices.append((score,-ARMS.index(arm),arm))
    return max(choices)[2] if choices else None


def write_json(path,value):
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(value,indent=2,allow_nan=False))
    temp.replace(path)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--report-root',type=Path,required=True)
    parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--deadline',default='2026-09-18T00:00:00+00:00')
    parser.add_argument('--user-requested-exploratory-arm',choices=['independent_mc','residual_transport'],
                        help='Explicit user-authorized pilot despite failed jointV/Q screening; safety smoke still mandatory')
    parser.add_argument('--exploratory-critic-checkpoint',type=Path)
    args=parser.parse_args()
    if (args.user_requested_exploratory_arm=='residual_transport') != (args.exploratory_critic_checkpoint is not None):
        raise ValueError('Residual experiment requires explicit pretrained critic input')
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':
        raise ValueError('Waiting controller itself must be CPU-only; children explicitly use0123')
    deadline=dt.datetime.fromisoformat(args.deadline)
    if deadline.tzinfo is None:
        raise ValueError('Deadline requires an explicit timezone')
    root=args.run_dir.resolve()
    if not root.is_relative_to('/userdata/chenkq') or root.exists():
        raise ValueError('Use a new user-owned handoff directory')
    root.mkdir(parents=True)
    os.chdir(ROOT)
    env={**os.environ,'PYTHONPATH':str(ROOT),'ACTIVEVLN_ROOT':str(ROOT),'PYTHONUNBUFFERED':'1',
         'OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'2',
         'TMPDIR':'/userdata/chenkq/tmp','XDG_CACHE_HOME':'/userdata/chenkq/rae_vln/cache',
         'HF_HOME':'/userdata/chenkq/rae_vln/hf_cache'}
    hashes={}
    for pattern in ('verl/**/*.py','tools/*sapo*.py','tools/auto_selected_handoff.py',
                    'examples/vlnce/*.yaml','examples/vlnce/algorithm/*.yaml','tests/trainer/test_selected*.py'):
        for path in ROOT.glob(pattern):
            name=str(path.relative_to(ROOT));hashes[name]=hashlib.sha256(path.read_bytes()).hexdigest()
            target=root/'source_snapshot'/name
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(path,target)
    write_json(root/'protocol.json',dict(report_root=str(args.report_root),source_root=str(ROOT),source_sha256=hashes,
        python=PYTHON,gpus='0,1,2,3',target_utc=deadline.isoformat(),planning_budget_hours=5.75,
        seed=2026,selection=(f'User-requested exploratory {args.user_requested_exploratory_arm}; no confirmation pass claimed'
                            if args.user_requested_exploratory_arm else
                            'Only predeclared passing arms; maximize min(Vskill,Qskill); fixed tie order'),
        user_requested_exploratory_arm=args.user_requested_exploratory_arm,
        policy_origin='official350 model only; fresh optimizer',smoke_steps=10,formal_steps=100,
        evaluate_episodes=613,save_steps=[100],keep_all_old_weights=True,
        algorithm='Selected pretrained V/Q head learns on detached current backbone features; PPO updates backbone; fixedGAE0.95',
        caveat='Offline selection is not online efficacy evidence. No improvement or finish-time guarantee.'))
    child=None

    def status(phase,**detail):
        now=dt.datetime.now(dt.timezone.utc)
        payload=dict(phase=phase,utc=now.isoformat(),deadline_passed=now>=deadline,**detail)
        write_json(root/'status.json',payload)
        print(json.dumps(payload),flush=True)

    def check_code():
        changed=[p for p,h in hashes.items() if hashlib.sha256((ROOT/p).read_bytes()).hexdigest()!=h]
        if changed:
            raise RuntimeError(f'Isolated code changed after precommit: {changed}')

    def execute(name,command,gpus,timeout):
        nonlocal child
        check_code()
        if gpus:
            subprocess.run(['nvidia-smi'],check=True)
            subprocess.run(['df','-h','/userdata','/dev/shm'],check=True)
            owned=subprocess.check_output(['find','/userdata/chenkq','-user','root','-print','-quit'],text=True).strip()
            if owned:raise RuntimeError(f'Root-owned file: {owned}')
        log=root/f'{name}.log'
        print(f'LAUNCH GPUs={gpus!r} background child log={log} command={command}',flush=True)
        with log.open('w') as handle:
            child=subprocess.Popen(command,env={**env,'CUDA_VISIBLE_DEVICES':gpus},stdout=handle,
                                   stderr=subprocess.STDOUT,start_new_session=True)
        write_json(root/f'{name}.command.json',dict(command=command,gpus=gpus,pid=child.pid,log=str(log)))
        status(name,pid=child.pid,log=str(log))
        start=time.monotonic()
        while child.poll() is None:
            if time.monotonic()-start>timeout:
                raise TimeoutError(f'{name} exceeded bounded budget{timeout}s')
            if dt.datetime.now(dt.timezone.utc)>=deadline:
                status(name,pid=child.pid,deadline_missed=True,action='Finish bounded job; preserve checkpoints')
            time.sleep(30)
        if child.returncode:
            raise RuntimeError(f'{name} exited{child.returncode}; inspect{log}')
        child=None

    def interrupted(signum,frame):
        raise KeyboardInterrupt(f'Handoff signal{signum}')
    signal.signal(signal.SIGTERM,interrupted)
    try:
        execute('cpu_tests',[PYTHON,'-m','unittest','tests.trainer.test_selected_critic',
            'tests.trainer.test_sapo_actor_integration','tests.trainer.test_sapo_cvt',
            'tests.trainer.test_sapo','tests.trainer.test_sapo_precision'], '',300)
        execute('distributed_cpu_smoke',[PYTHON,'-m','torch.distributed.run','--standalone',
            '--nproc_per_node=2','tools/sapo_selected_distributed_smoke.py','--run-dir',str(root)],'',180)
        status('waiting_for_fresh_report',report=str(args.report_root/'report.json'))
        waiting_since=time.monotonic()
        while True:
            if time.monotonic()-waiting_since>8*3600:
                raise TimeoutError('Fresh report wait exceeded8hours')
            if dt.datetime.now(dt.timezone.utc)>=deadline:
                status('waiting_for_fresh_report',target_missed=True,policy_optimizer_steps=0)
            path=args.report_root/'status.json'
            state=json.loads(path.read_text()) if path.exists() else {}
            if str(state.get('phase','')).startswith('failed'):
                raise RuntimeError(f'Upstream critic queue failed: {state}')
            if state.get('phase')=='complete':break
            time.sleep(30)
        report_path=args.report_root/'fresh512/cvt_fits/report.json'
        report=json.loads(report_path.read_text())
        shutil.copyfile(report_path,root/'selection_report.json')
        screened_arm=select(report)
        arm=args.user_requested_exploratory_arm or screened_arm
        screening_passed=report['arms'].get(arm,{}).get('promising',False)
        if args.user_requested_exploratory_arm:
            status('user_requested_exploratory_candidate',arm=arm,
                   screening_passed=screening_passed,
                   reason='Explicit user request for official350+100; preserve all safety tests and original report')
        if arm is None:
            status('stopped_no_qualified_candidate',policy_optimizer_steps=0,
                   reason='No candidate passes BOTH V/Q predeclared thresholds; no fallback blind training')
            (root/'REPORT.md').write_text('# No automatic RL launched\n\nNo fresh-report candidate passed the predeclared V/Q gate. Official350 and bestV15 remain unchanged.\n')
            return
        hours=(deadline-dt.datetime.now(dt.timezone.utc)).total_seconds()/3600
        if hours<5.75:
            status('qualified_candidate_likely_after_target',selected_arm=arm,remaining_hours=hours,
                   action='Proceed with requested bounded experiment; do not skip safety tests to meet target')
        if psutil.disk_usage('/userdata').free<150*1024**3:
            raise RuntimeError('Need150GiB free for smoke and final checkpoints; no automatic deletion')
        checkpoint=args.exploratory_critic_checkpoint or args.report_root/f'fresh512/cvt_fits/{arm}_seed2026.pt'
        if args.exploratory_critic_checkpoint is not None:
            # Preserve optimizer/model tensors and change the architecture tag
            # only for this explicitly registered online factory.
            import torch
            checkpoint=checkpoint.resolve()
            if not checkpoint.is_relative_to('/userdata/chenkq'):
                raise ValueError('User-owned residual checkpoint required')
            c=torch.load(checkpoint,map_location='cpu',weights_only=False)
            if c.get('residual_arm')!=arm or c.get('seed')!=2026:
                raise ValueError('Wrong residual candidate/seed')
            c['arm']=arm
            torch.save(c,root/'residual_online_input.pt')
            checkpoint=root/'residual_online_input.pt'
        selected=root/'selected_critic_input.pt'
        shutil.copyfile(checkpoint,selected)
        write_json(root/'selection.json',dict(arm=arm,seed=2026,source=str(checkpoint),
            user_requested_exploratory=bool(args.user_requested_exploratory_arm),
            screening_passed=screening_passed,
            sha256=hashlib.sha256(selected.read_bytes()).hexdigest(),report_sha256=hashlib.sha256(report_path.read_bytes()).hexdigest()))
        # The previous queue's complete state is written only after GPU cleanup.
        # If another user obtains0123 afterwards, the new controller refuses use.
        common=[PYTHON,'tools/run_sapo_experiment.py','--config-name','sapo_selected_critic',
                '--steps','100','--save-steps','100','--critic-checkpoint',str(selected)]
        execute('online_smoke',common+['--phase','smoke','--smoke-steps','10','--run-dir',str(root/'smoke')],
                '0,1,2,3',3600)
        execute('official350_plus100_eval613',common+['--phase','train-eval','--run-dir',str(root/'formal100'),
                '--smoke-proof',str(root/'smoke/SMOKE_PASS.json')],'0,1,2,3',6*3600)
        metrics=json.loads((root/'formal100/eval613/step100/metrics.json').read_text())
        baseline=json.loads(BASELINE.read_text())
        if metrics['episodes']!=613 or baseline['episodes']!=613:
            raise ValueError('Wrong benchmark episode count')
        result=dict(selected_arm=arm,metrics=metrics,baseline=baseline,
                    sr_delta=metrics['sr']-baseline['sr'],spl_delta=metrics['spl']-baseline['spl'])
        write_json(root/'result.json',result)
        (root/'REPORT.md').write_text('# Official350 +100, same613 evaluation\n\n'
            f'Candidate: {arm}, seed2026.\n\n'
            f'SR: {metrics["sr"]:.2%} (baseline {baseline["sr"]:.2%}); SPL: {metrics["spl"]:.2%} (baseline {baseline["spl"]:.2%}).\n\n'
            'This is a single-seed decoupled-critic transfer experiment, not proof of generalization or a full paper benchmark.\n')
        status('complete',report=str(root/'REPORT.md'),**result)
    except BaseException as error:
        status('failed_outputs_preserved',error=repr(error))
        raise
    finally:
        if child is not None and child.poll() is None:
            subprocess.run(['ps','-fp',str(child.pid)],check=False)
            subprocess.run(['nvidia-smi'],check=False)
            parent=psutil.Process(child.pid)
            descendants=parent.children(recursive=True)
            if parent.uids().real!=os.getuid():raise RuntimeError('Foreign child process')
            child.terminate()
            try:child.wait(timeout=120)
            except subprocess.TimeoutExpired:
                for process in descendants+[parent]:
                    try:
                        if process.uids().real!=os.getuid():raise RuntimeError('Foreign descendant')
                        print(f'STOP owned PID={process.pid} cmd={process.cmdline()}',flush=True)
                        process.terminate()
                    except psutil.NoSuchProcess:pass
                _,alive=psutil.wait_procs(descendants+[parent],timeout=20)
                for process in alive:process.kill()


if __name__=='__main__':main()
