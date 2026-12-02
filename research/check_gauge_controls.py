"""Compare factor-SVD sensitivity under norm-preserving and rescaling gauges."""

import argparse
import json
from pathlib import Path

import numpy as np

from audit_lora_geometry import (
    EXPECTED_HASHES,
    SNAPSHOTS,
    factor_bases,
    project,
    read_snapshot,
    update_distance,
    update_norm,
    update_svd,
)


SEED = 46127
RANK = 8


def run(hub_cache):
    checkpoints = {}
    for role, (repository, revision) in SNAPSHOTS.items():
        path = hub_cache / ("models--" + repository.replace("/", "--")) / "snapshots" / revision
        checkpoints[role], _ = read_snapshot(path, repository, revision, EXPECTED_HASHES[role])
    primary = checkpoints["classifier"]
    secondary = checkpoints["math"]
    if set(primary) != set(secondary):
        raise ValueError("The two adapter snapshots must cover the same modules")
    rank = next(iter(primary.values()))[0].shape[1]
    rng = np.random.default_rng(SEED)
    exponents = np.tile(np.array([-2, -1, 0, 1, 2, -2, -1, 0]), 2)
    gauges = {"orthogonal": [np.linalg.qr(rng.normal(size=(rank, rank)))[0] for _ in range(4)],
              "diagonal": [np.diag(2.0 ** rng.permutation(exponents)) for _ in range(8)]}
    results = {"seed": SEED, "retained_rank": RANK, "modules": len(primary), "numpy": np.__version__}
    for family, transforms in gauges.items():
        cases = []
        for transform in transforms:
            factor_errors, update_errors, equivalent_errors = [], [], []
            for name, (b, a) in primary.items():
                gauged = (b @ transform, np.linalg.solve(transform, a))
                equivalent_errors.append(update_distance((b, a), gauged) / update_norm(b, a))
                incoming = secondary[name]
                norm = update_norm(*incoming)
                before_u, before_v = factor_bases(b, a)
                after_u, after_v = factor_bases(*gauged)
                factor_errors.append(update_distance(
                    project(*incoming, before_u[:, :RANK], before_v[:, :RANK]),
                    project(*incoming, after_u[:, :RANK], after_v[:, :RANK]),
                ) / norm)
                before_u, _, before_v = update_svd(b, a)
                after_u, _, after_v = update_svd(*gauged)
                update_errors.append(update_distance(
                    project(*incoming, before_u[:, :RANK], before_v[:, :RANK]),
                    project(*incoming, after_u[:, :RANK], after_v[:, :RANK]),
                ) / norm)
            cases.append({"condition_number": float(np.linalg.cond(transform)),
                          "diagonal": np.diag(transform).tolist() if family == "diagonal" else None,
                          "factor_median_relative_change": float(np.median(factor_errors)),
                          "factor_max_relative_change": float(max(factor_errors)),
                          "update_max_relative_change": float(max(update_errors)),
                          "primary_max_relative_change": float(max(equivalent_errors))})
        results[family] = cases
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hub-cache", type=Path, default=Path.home() / ".cache/huggingface/hub")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.hub_cache), indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
