"""Capture small immutable launch inputs; never copies or edits source weights."""
import datetime
import hashlib
import importlib.metadata
import json
import pathlib
import re
import shutil
import subprocess
import sys

ROOT = pathlib.Path('/userdata/chenkq/rae_vln/code/VLN/ActiveVLN')
LOGS = pathlib.Path('/userdata/chenkq/rae_vln/logs/activevln_completion_aligned_v15')
RUN = LOGS / 'activevln_v15_low_lr_2e7_seed2026_350to400_20260915'
SOURCE = LOGS / 'activevln_completion_aligned_v15_seed2026_step350_official613_20260830_completion_aligned_v15_from_v9_step300/checkpoints/global_step_350'
OLD = LOGS / 'activevln_completion_aligned_v15_from350_seed2026_step400_official613_20260910_completion_aligned_v15_from350_to400/controller_resume_step350_20260910T071905Z.txt'
FILES = [
    'scripts/run_activevln_v15_low_lr_350_to400.sh',
    'scripts/run_activevln_completion_aligned_v15_from350_400_controller.sh',
    'scripts/run_activevln_counterfactual_rbs_grpo.sh',
    'scripts/run_activevln_counterfactual_rbs350_controller.sh',
    'verl/utils/checkpoint/resume_lr.py', 'verl/utils/checkpoint/fsdp_checkpoint_manager.py',
    'verl/workers/fsdp_workers.py', 'verl/workers/actor/dp_actor.py',
    'verl/workers/agent/parallel_env_vlnce.py', 'verl/trainer/ppo/ray_trainer.py',
    'verl/trainer/ppo/structural_milestone.py', 'tools/rbs/length_frontier.py',
    'vlnce_server/utils/structural_milestones.py', 'vlnce_server/env.py',
    'eval/vlnce/eval_vlnce.py', 'examples/vlnce/train_vlnce_official_2gpu_h800.yaml',
    'examples/vlnce/train_vlnce_2gpu_h800_sgca.yaml',
    'examples/vlnce/start_server_h800.sh', 'vlnce_server/config/server_h800.yaml',
    'tests/trainer/test_resume_lr.py', 'tools/record_v15_low_lr_run.py',
]


def main():
    snapshot = RUN / 'launch_snapshot'
    if snapshot.exists():
        raise RuntimeError(f'Refusing to overwrite launch snapshot: {snapshot}')
    old_hashes = {}
    for line in OLD.read_text().splitlines():
        match = re.fullmatch(r'([0-9a-f]{64})  (.+)', line)
        if match:
            old_hashes[match[2]] = match[1]
    manifest = {
        'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'python': sys.executable,
        'git_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        'source_checkpoint': str(SOURCE), 'previous_resume_manifest': str(OLD),
        'lr': 2e-7, 'previous_lr': 1e-6, 'seed': 2026,
        'gpu_environment': [0, 1], 'gpu_learner': [2, 3],
        'train_until': 400, 'save_and_eval_steps': [375, 400],
        'keep_all_run_checkpoints': True,
        'command': 'CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/run_activevln_v15_low_lr_350_to400.sh',
        'planned_differences': ['constant LR override after full-state restore',
                                'save375 without train/eval interruption',
                                'physical GPUs0123 instead of4567; independent ports and output paths'],
        'source_files': {}, 'source_checkpoint_inventory': [],
        'packages': {p: importlib.metadata.version(p) for p in ['torch', 'transformers', 'vllm', 'ray']},
    }
    for name in FILES:
        source = ROOT / name
        dest = snapshot / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, dest)
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        manifest['source_files'][name] = {'sha256': digest,
                                        'matches_old_resume': digest == old_hashes[name] if name in old_hashes else None}
    for source in sorted(SOURCE.rglob('*')):
        if source.is_file():
            stat = source.stat()
            manifest['source_checkpoint_inventory'].append({
                'path': str(source.relative_to(SOURCE)), 'bytes': stat.st_size, 'mtime_ns': stat.st_mtime_ns})
    (RUN / 'low_lr_launch_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps({'manifest': str(RUN / 'low_lr_launch_manifest.json'),
                      'protected_source': str(SOURCE), 'files_snapshotted': len(FILES)}))


if __name__ == '__main__':
    main()
