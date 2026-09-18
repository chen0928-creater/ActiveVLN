"""Download the official RxR SFT and VLN-CE annotations into personal storage."""
import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import stat
import zipfile

import requests
from huggingface_hub import snapshot_download

ROOT = Path('/userdata/chenkq/rae_vln')
REVISION = 'aa084e8d4f47fa2d93661cba77e1ee076d2dbaca'
REPO = 'Arvil/Qwen2.5-VL-3B_sft_r2r_envdrop_rxr_multiturn'
URL = 'https://drive.usercontent.google.com/download?id=145xzLjxBaNTbVgBfQ8e9EsBAV8W-SM0t&export=download&confirm=t'


def dataset():
    parent = ROOT / 'data/datasets'
    archive = parent / 'RxR_VLNCE_v0.zip'
    target = parent / 'RxR_VLNCE_v0'
    parent.mkdir(parents=True, exist_ok=True)
    if not archive.exists():
        temporary = archive.with_suffix('.zip.partial')
        with requests.get(URL, stream=True, timeout=(30, 90)) as response:
            response.raise_for_status()
            expected = int(response.headers.get('Content-Length', 0))
            with temporary.open('wb') as out:
                for chunk in response.iter_content(1024 * 1024):
                    out.write(chunk)
            if expected and temporary.stat().st_size != expected:
                raise RuntimeError('incomplete RxR archive')
        if not zipfile.is_zipfile(temporary):
            raise RuntimeError('RxR download is not a ZIP')
        temporary.rename(archive)
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    with zipfile.ZipFile(archive) as z:
        for info in z.infolist():
            path = (parent / info.filename).resolve()
            if target not in path.parents and path != target:
                raise RuntimeError(f'Unexpected archive path: {info.filename}')
            if stat.S_ISLNK(info.external_attr >> 16):
                raise RuntimeError('Archive symlinks not allowed')
        bad = z.testzip()
        if bad:
            raise RuntimeError(f'Archive CRC failure: {bad}')
        if not target.exists():
            z.extractall(parent)
    for split in ('train', 'val_unseen'):
        for suffix in ('guide.json.gz', 'guide_gt.json.gz'):
            if not (target / split / f'{split}_{suffix}').is_file():
                raise RuntimeError(f'Missing RxR input: {split}/{suffix}')
    print(json.dumps({'dataset': str(target), 'archive_sha256': digest}), flush=True)


def model():
    target = ROOT / 'hf_cache/activevln' / REPO.split('/')[-1]
    snapshot_download(repo_id=REPO, revision=REVISION, local_dir=target, max_workers=3)
    index = json.loads((target / 'model.safetensors.index.json').read_text())
    for name in set(index['weight_map'].values()):
        if not (target / name).is_file():
            raise RuntimeError(f'Missing model shard: {name}')
    print(json.dumps({'model': str(target), 'revision': REVISION}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--only', choices=['data', 'model', 'both'], default='both')
    args = parser.parse_args()
    jobs = {'data': dataset, 'model': model}
    selected = list(jobs.values()) if args.only == 'both' else [jobs[args.only]]
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        for future in [pool.submit(fn) for fn in selected]:
            future.result()
