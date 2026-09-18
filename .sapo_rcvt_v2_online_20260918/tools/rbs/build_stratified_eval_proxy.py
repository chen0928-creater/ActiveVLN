from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from tools.rbs.length_frontier import raw_length_bin


def _read_json_gz(path: Path):
    with gzip.open(path, "rt") as handle:
        return json.load(handle)


def _geo_bin(distance: float) -> str:
    distance = float(distance)
    if distance <= 5.0:
        return "G0_le5"
    if distance <= 8.0:
        return "G1_5to8"
    if distance <= 11.0:
        return "G2_8to11"
    return "G3_gt11"


def _stable_key(seed: int, episode_id: int) -> str:
    return hashlib.sha256(f"{seed}:{episode_id}".encode()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--full-parquet", type=Path, required=True)
    parser.add_argument("--episodes", type=Path, required=True)
    parser.add_argument("--gt", type=Path, required=True)
    parser.add_argument("--output-parquet", type=Path, required=True)
    parser.add_argument("--output-manifest", type=Path, required=True)
    parser.add_argument("--target-size", type=int, default=613)
    parser.add_argument("--seed", type=int, default=5552)
    args = parser.parse_args()

    table = pq.read_table(args.full_parquet)
    extra_infos = table["extra_info"].to_pylist()
    ids = [int(row["episode_id"]) for row in extra_infos]
    if len(ids) != len(set(ids)):
        raise RuntimeError("full evaluation parquet contains duplicate episode IDs")
    episodes = {
        int(row["episode_id"]): row
        for row in _read_json_gz(args.episodes)["episodes"]
    }
    gt = _read_json_gz(args.gt)
    if set(ids) != set(episodes) or set(ids) != {int(key) for key in gt}:
        raise RuntimeError("parquet/episode/GT ID sets do not match")

    strata: dict[tuple[str, int, str], list[int]] = defaultdict(list)
    metadata = {}
    for episode_id in ids:
        episode = episodes[episode_id]
        raw_length = len(gt[str(episode_id)]["actions"])
        scene = Path(str(episode["scene_id"])).stem
        geodesic = float(episode["info"]["geodesic_distance"])
        stratum = (scene, raw_length_bin(raw_length), _geo_bin(geodesic))
        strata[stratum].append(episode_id)
        metadata[episode_id] = {
            "scene": scene,
            "raw_gt_length": raw_length,
            "length_bin": stratum[1],
            "initial_geodesic_distance": geodesic,
            "geodesic_bin": stratum[2],
        }

    full_size = len(ids)
    if not 0 < args.target_size < full_size:
        raise ValueError("target size must lie in (0, full size)")
    ideal = {
        stratum: len(values) * args.target_size / full_size
        for stratum, values in strata.items()
    }
    quotas = {stratum: int(value) for stratum, value in ideal.items()}
    remainder = args.target_size - sum(quotas.values())
    remainder_order = sorted(
        strata,
        key=lambda stratum: (
            -(ideal[stratum] - quotas[stratum]),
            hashlib.sha256(
                f"{args.seed}:{stratum}".encode()
            ).hexdigest(),
        ),
    )
    for stratum in remainder_order[:remainder]:
        quotas[stratum] += 1

    selected = set()
    for stratum, episode_ids in strata.items():
        ordered = sorted(
            episode_ids, key=lambda episode_id: _stable_key(args.seed, episode_id)
        )
        selected.update(ordered[: quotas[stratum]])
    if len(selected) != args.target_size:
        raise RuntimeError(
            f"stratified selection produced {len(selected)} != {args.target_size}"
        )
    selected_indices = [index for index, episode_id in enumerate(ids) if episode_id in selected]
    selected_table = table.take(pa.array(selected_indices, type=pa.int64()))

    args.output_parquet.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output_parquet.with_suffix(args.output_parquet.suffix + ".tmp")
    pq.write_table(selected_table, temporary)
    os.replace(temporary, args.output_parquet)

    def histogram(rows, key):
        return dict(sorted(Counter(metadata[episode_id][key] for episode_id in rows).items()))

    selected_ids = [episode_id for episode_id in ids if episode_id in selected]
    manifest = {
        "schema_version": "activevln.eval_proxy.stratified_v1",
        "purpose": "fixed development proxy; full val_unseen remains authoritative",
        "selection_seed": args.seed,
        "selection_seed_note": (
            "seed was frozen after calibration on pre-existing evaluations; "
            "no PAC result was used"
        ),
        "source_parquet": str(args.full_parquet.resolve()),
        "source_parquet_sha256": hashlib.sha256(
            args.full_parquet.read_bytes()
        ).hexdigest(),
        "target_size": args.target_size,
        "full_size": full_size,
        "strata": "scene_id x raw_GT_length_B0..B4 x initial_geodesic_bin",
        "geodesic_bins": ["<=5", "(5,8]", "(8,11]", ">11"],
        "raw_length_bins": ["<=42", "43-51", "52-60", "61-73", ">73"],
        "nonempty_strata": len(strata),
        "episode_ids": selected_ids,
        "selected_histograms": {
            "length_bin": histogram(selected_ids, "length_bin"),
            "geodesic_bin": histogram(selected_ids, "geodesic_bin"),
            "scene": histogram(selected_ids, "scene"),
        },
        "output_parquet": str(args.output_parquet.resolve()),
    }
    temporary_manifest = args.output_manifest.with_suffix(
        args.output_manifest.suffix + ".tmp"
    )
    temporary_manifest.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )
    os.replace(temporary_manifest, args.output_manifest)
    print(json.dumps({key: manifest[key] for key in (
        "target_size", "full_size", "nonempty_strata", "selected_histograms"
    )}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
