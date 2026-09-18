"""User-requested post-run retention for one exact experiment; CPU only."""
import argparse
import fcntl
import json
import os
import pathlib
import shutil
import time

RUN = pathlib.Path('/userdata/chenkq/rae_vln/logs/activevln_completion_aligned_v15/activevln_v15_low_lr_2e7_seed2026_350to400_20260915')
ROOT = RUN / 'checkpoints'
DROP = ROOT / 'global_step_375'
KEEP = ROOT / 'global_step_400'
EVAL = pathlib.Path('/userdata/chenkq/rae_vln/eval_results') / RUN.name


def atomic_json(path, data):
    temporary = path.with_name('.' + path.name + '.retain400.tmp')
    with temporary.open('x') as stream:
        json.dump(data, stream, indent=2)
        stream.write('\n')
    os.replace(temporary, path)


def retain():
    if ROOT.is_symlink() or DROP.is_symlink() or KEEP.is_symlink():
        raise RuntimeError('Refusing symlinked checkpoint directories')
    if DROP.resolve().parent != ROOT.resolve():
        raise RuntimeError('Checkpoint path escaped the exact run')
    for name in ['data.pt', 'length_frontier.pt', 'pac_anchor.pt',
                 'method_state/amr_rank0.pt', 'method_state/amr_rank1.pt']:
        if not (KEEP / name).is_file():
            raise RuntimeError(f'Incomplete400: {name}')
    for rank in [0, 1]:
        for kind in ['model', 'optim', 'extra_state']:
            if not (KEEP / 'actor' / f'{kind}_world_size_2_rank_{rank}.pt').is_file():
                raise RuntimeError(f'Incomplete400: rank{rank} {kind}')
    hf = KEEP / 'actor/huggingface'
    index = json.loads((hf / 'model.safetensors.index.json').read_text())
    for name in set(index['weight_map'].values()):
        if not (hf / name).is_file():
            raise RuntimeError(f'Missing400 shard: {name}')
    metrics = json.loads((EVAL / 'step400/metrics.json').read_text())
    if metrics['episodes'] != 613:
        raise RuntimeError('Incomplete613 evaluation')
    manifest = json.loads((RUN / 'low_lr_launch_manifest.json').read_text())
    source = pathlib.Path(manifest['source_checkpoint'])
    if source == DROP.resolve() or not (source / 'actor/huggingface/config.json').is_file():
        raise RuntimeError('Protected350 is missing or overlaps deletion')
    best_path = ROOT / 'best_official500.json'
    best = json.loads(best_path.read_text())
    if int(best['step']) == 375:
        atomic_json(RUN / 'best_before_retention.json', best)
        candidates = []
        for step, checkpoint in [(350, source), (400, KEEP)]:
            candidates.append({
                'step': step, 'protocol': best['protocol'],
                'episode_ids': str(EVAL / 'eval_episode_ids.json'),
                'checkpoint': str(checkpoint / 'actor/huggingface'),
                'training_checkpoint': str(checkpoint),
                'metrics': json.loads((EVAL / f'step{step}/metrics.json').read_text()),
            })
        best = max(candidates, key=lambda c: (c['metrics']['sr'], c['metrics']['spl'], -c['metrics']['distance_to_goal']))
        atomic_json(best_path, best)
        tmp = ROOT / '.best_checkpoint.retain400.tmp'
        tmp.symlink_to(best['training_checkpoint'])
        os.replace(tmp, ROOT / 'best_checkpoint')
    if (ROOT / 'best_checkpoint').resolve() == DROP.resolve():
        raise RuntimeError('375 is still referenced by best_checkpoint')
    size = 0
    if DROP.exists():
        paths = [DROP, *DROP.rglob('*')]
        if any(p.is_symlink() or p.stat().st_uid != os.getuid() for p in paths):
            raise RuntimeError('375 contains symlinks or non-user-owned files; preserving')
        size = sum(p.stat().st_size for p in paths if p.is_file())
        print(json.dumps({'deleting_exact_path': str(DROP), 'bytes': size,
                          'reason': 'user requested retaining only new400;400 saved and evaluated'}), flush=True)
        shutil.rmtree(DROP)
    atomic_json(RUN / 'retention400_complete.json', {'kept': str(KEEP), 'removed': str(DROP),
                'removed_bytes': size, 'protected350': str(source), 'best_retained_step': best['step']})
    print('Retention complete: new400 and original350 preserved.', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    print(json.dumps({'wait_for': str(RUN / 'controller_exit_status.txt'),
                      'delete_only': str(DROP), 'keep': str(KEEP)}), flush=True)
    if args.check_only:
        return
    with (RUN / 'retention400.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        deadline = time.monotonic() + 48 * 3600
        while time.monotonic() < deadline:
            status = RUN / 'controller_exit_status.txt'
            if status.exists() and status.read_text().strip():
                if status.read_text().strip() != '0':
                    raise RuntimeError('Controller failed: retaining all recovery checkpoints')
                retain()
                return
            time.sleep(30)
        raise TimeoutError('48-hour retention wait expired; no checkpoints deleted')


if __name__ == '__main__':
    main()
