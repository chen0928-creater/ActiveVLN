#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pyarrow.parquet as pq

from vlnce_server.client import BatchEnvClient


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fail fast unless the VLNCE server covers every parquet episode."
    )
    parser.add_argument("--server-url", required=True)
    parser.add_argument("--parquet", action="append", required=True)
    args = parser.parse_args()

    unique_items = {}
    rows = 0
    for raw_path in args.parquet:
        path = Path(raw_path).resolve()
        table = pq.read_table(path, columns=["data_source", "extra_info"])
        for row in table.to_pylist():
            rows += 1
            extra_info = row.get("extra_info") or {}
            data_source = str(row.get("data_source", "")).strip()
            split = str(extra_info.get("split", "")).strip()
            episode_id = extra_info.get("episode_id")
            if not data_source or not split or episode_id is None:
                raise ValueError(
                    f"{path} contains a row without data_source, split, or episode_id"
                )
            key = (data_source, split, str(episode_id))
            unique_items[key] = {
                "data_source": data_source,
                "split": split,
                "episode_id": episode_id,
            }

    client = BatchEnvClient(args.server_url)
    result = client.check_episode_coverage(list(unique_items.values()))
    missing = result.get("missing", [])
    if missing:
        raise RuntimeError(
            "VLNCE server episode coverage failed: "
            + json.dumps(missing[:20], sort_keys=True)
        )
    print(
        json.dumps(
            {
                "status": "ok",
                "rows": rows,
                "unique_episode_keys": len(unique_items),
                "server": result,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
