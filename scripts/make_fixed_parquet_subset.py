#!/usr/bin/env python3
import argparse
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


def main():
    parser = argparse.ArgumentParser(
        description="Create a deterministic parquet subset without replacement."
    )
    parser.add_argument("--source", required=True)
    parser.add_argument("--destination", required=True)
    parser.add_argument("--rows", required=True, type=int)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    source = Path(args.source)
    destination = Path(args.destination)
    if args.rows <= 0:
        raise ValueError("--rows must be positive")
    if not source.is_file():
        raise FileNotFoundError(source)

    table = pq.read_table(source)
    if args.rows > table.num_rows:
        raise ValueError(
            f"Requested {args.rows} rows from a {table.num_rows}-row source"
        )

    rng = np.random.default_rng(args.seed)
    indices = np.sort(rng.choice(table.num_rows, size=args.rows, replace=False))
    subset = table.take(indices)
    destination.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(subset, destination)
    print(
        f"Wrote {subset.num_rows} deterministic rows to {destination} "
        f"(seed={args.seed})"
    )


if __name__ == "__main__":
    main()
