"""Reproduce the weight-space experiment from two pinned PEFT snapshots."""

import argparse
import csv
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

from verify_preservation_limits import run as verify_counterexamples


SNAPSHOTS = {
    "math": ("xue10/qwen2.5-0.5B-MathInstruct-lora", "8a7bf539d5417ac4c7174930a2c4987ea653810c"),
    "classifier": (
        "1shoomun/Multilingual-classifier-qwen-2.5-0.5b-lora",
        "4c44e1cd1c06733a226b45812bb6f6c09a17378f",
    ),
}
EXPECTED_HASHES = {
    "math": (
        "a5e55fffcf41ba3ca0f5cc944a38bd8af9dfe65676de3a324060b8193ab592be",
        "abdf7e2ce7c37656b704c48d89dd3c7ded51b112967e245d83b18b78061e48fe",
    ),
    "classifier": (
        "4cd2e4cec9ac20f0cb8f66f35f65b1b7aa59b9332054c38d170a8b6ff21e2eab",
        "36239562ecd0d2864f67b6c5017e61851b9b359df1d22ea2e94daef3c7e27567",
    ),
}
MODES = ("add", "left", "right", "two-sided")


def read_snapshot(directory, repo, revision, expected_hashes):
    config_path = directory / "adapter_config.json"
    weights_path = directory / "adapter_model.safetensors"
    config_bytes = config_path.read_bytes()
    config_hash = hashlib.sha256(config_bytes).hexdigest()
    weights_hash = hashlib.sha256(weights_path.read_bytes()).hexdigest()
    if (config_hash, weights_hash) != expected_hashes:
        raise ValueError(f"Checkpoint file hashes do not match {repo}@{revision}.")
    config = json.loads(config_bytes)
    for key in ("alpha_pattern", "rank_pattern", "fan_in_fan_out", "use_dora", "modules_to_save"):
        if config.get(key):
            raise ValueError(f"This experiment expects uniform plain LoRA factors, got {key}.")
    if config["peft_type"] != "LORA" or config["bias"] != "none":
        raise ValueError("Expected bias-free LoRA weights.")

    factors = {}
    for key, matrix in load_file(weights_path).items():
        module, factor = key.rsplit(".lora_", 1)
        if matrix.dtype != np.float32 or matrix.ndim != 2 or factor not in ("A.weight", "B.weight"):
            raise ValueError(f"Unexpected tensor format for {key}.")
        factors.setdefault(module, {})[factor] = matrix.astype(np.float64)

    rank, alpha = config["r"], config["lora_alpha"]
    scale = alpha / (np.sqrt(rank) if config.get("use_rslora") else rank)
    pairs = {}
    for name, pair in factors.items():
        a, b = pair["A.weight"], pair["B.weight"]
        if a.shape[0] != rank or b.shape[1] != rank:
            raise ValueError(f"Unexpected factor rank for {name}.")
        pairs[name] = (b, a)
    return pairs, {
        "repository": repo,
        "revision": revision,
        "base_model_metadata": config["base_model_name_or_path"],
        "rank": rank,
        "alpha": alpha,
        "use_rslora": bool(config.get("use_rslora")),
        "scale": float(scale),
        "modules": len(pairs),
        "config_sha256": config_hash,
        "weights_sha256": weights_hash,
    }


def update_svd(b, a):
    qb, rb = np.linalg.qr(b)
    qa, ra = np.linalg.qr(a.T)
    u, s, vh = np.linalg.svd(rb @ ra.T, full_matrices=False)
    return qb @ u, s, qa @ vh.T


def factor_bases(b, a):
    left = np.linalg.svd(b, full_matrices=False)[0]
    right = np.linalg.svd(a, full_matrices=False)[2].T
    return left, right


def project(b, a, u, v):
    return b - u @ (u.T @ b), a - (a @ v) @ v.T


def update_norm(b, a):
    # The QR factors preserve the Frobenius norm while avoiding subtractive
    # cancellation when measuring small projection and reparameterization errors.
    rb = np.linalg.qr(b, mode="r")
    ra = np.linalg.qr(a.T, mode="r")
    return float(np.linalg.norm(rb @ ra.T))


def update_distance(first, second):
    b1, a1 = first
    b2, a2 = second
    return update_norm(np.concatenate((b1, -b2), axis=1), np.concatenate((a1, a2), axis=0))


def summaries(rows, gauge_rows):
    summary = {}
    for role in ("math", "classifier"):
        summary[role] = {}
        for mode in MODES:
            selected = [row for row in rows if row["primary"] == role and row["mode"] == mode]
            retained = [row["retained_energy"] for row in selected]
            summary[role][mode] = {
                "num_modules": len(selected),
                "aggregate_retained_energy": (
                    sum(row["projected_norm"] ** 2 for row in selected)
                    / sum(row["original_norm"] ** 2 for row in selected)
                ),
                "retained_energy_min_q1_median_q3_max": np.quantile(retained, [0, .25, .5, .75, 1]).tolist(),
                "max_left_leakage": max(row["left_leakage"] for row in selected),
                "max_right_leakage": max(row["right_leakage"] for row in selected),
                "median_left_leakage": float(np.median([row["left_leakage"] for row in selected])),
                "median_right_leakage": float(np.median([row["right_leakage"] for row in selected])),
            }
    gauge_summary = {}
    for k in sorted({row["k"] for row in gauge_rows}):
        group = [row for row in gauge_rows if row["k"] == k]
        gauge_summary[k] = {
            "factor_q1_median_q3": np.quantile([row["factor_change"] for row in group], [.25, .5, .75]).tolist(),
            "factor_max": max(row["factor_change"] for row in group),
            "delta_max": max(row["delta_change"] for row in group),
            "primary_max": max(row["primary_change"] for row in group),
        }
    return summary, gauge_summary


def audit(checkpoints, manifest):
    modules = sorted(checkpoints["math"])
    if set(modules) != set(checkpoints["classifier"]):
        raise ValueError("Expected matching module names in the two pinned checkpoints.")
    rows, gauge_rows = [], []
    for module in modules:
        for primary, secondary in (("math", "classifier"), ("classifier", "math")):
            mb, ma = checkpoints[primary][module]
            b, a = checkpoints[secondary][module]
            if mb.shape[0] != b.shape[0] or ma.shape[1] != a.shape[1]:
                raise ValueError(f"Incompatible dimensions at {module}.")
            u, singular, v = update_svd(mb, ma)
            rank = int(np.count_nonzero(singular > singular[0] * 1e-10))
            if rank != mb.shape[1] or singular[0] == 0:
                raise ValueError(f"Expected full effective rank in pinned primary at {module}.")
            original = update_norm(b, a)
            scale = manifest[secondary]["scale"]
            for mode, ul, vr in zip(MODES, (u[:, :0], u, u[:, :0], u), (v[:, :0], v[:, :0], v, v)):
                bp, ap = project(b, a, ul, vr)
                after = update_norm(bp, ap)
                rows.append({
                    "primary": primary, "module": module, "mode": mode,
                    "d_out": b.shape[0], "d_in": a.shape[1], "primary_rank": rank,
                    "original_norm": original * scale, "projected_norm": after * scale,
                    "retained_energy": (after / original) ** 2,
                    "left_leakage": update_norm(u.T @ bp, ap) / original,
                    "right_leakage": update_norm(bp, ap @ v) / original,
                })

            if primary == "classifier":
                # One exactly representable diagonal change of coordinates,
                # with maximum/minimum diagonal entry ratio 16.
                exponent = np.tile(np.array([-2, -1, 0, 1, 2, -2, -1, 0]), 2)
                diagonal = np.exp2(exponent)
                br, ar = mb * diagonal, ma / diagonal[:, None]
                primary_change = update_distance((mb, ma), (br, ar)) / update_norm(mb, ma)
                uf, vf = factor_bases(mb, ma)
                ufr, vfr = factor_bases(br, ar)
                ur, _, vr = update_svd(br, ar)
                for k in (1, 2, 4, 8, 16):
                    factor = update_distance(
                        project(b, a, uf[:, :k], vf[:, :k]),
                        project(b, a, ufr[:, :k], vfr[:, :k]),
                    ) / original
                    delta = update_distance(
                        project(b, a, u[:, :k], v[:, :k]),
                        project(b, a, ur[:, :k], vr[:, :k]),
                    ) / original
                    gauge_rows.append({
                        "module": module, "k": k, "factor_change": factor,
                        "delta_change": delta, "primary_change": primary_change,
                    })

    for row in rows:
        assert -1e-12 <= row["retained_energy"] <= 1 + 1e-12
        if row["mode"] in ("left", "two-sided"):
            assert row["left_leakage"] < 1e-12
        if row["mode"] in ("right", "two-sided"):
            assert row["right_leakage"] < 1e-12
    assert max(row["primary_change"] for row in gauge_rows) < 1e-12
    assert max(row["delta_change"] for row in gauge_rows) < 1e-10
    assert max(row["factor_change"] for row in gauge_rows if row["k"] == 16) < 1e-12
    return rows, gauge_rows


def validate_linear_algebra():
    rng = np.random.default_rng(424)
    b, a = rng.normal(size=(9, 3)), rng.normal(size=(3, 7))
    d = b @ a
    u, s, v = update_svd(b, a)
    np.testing.assert_allclose((u * s) @ v.T, d, atol=1e-12)
    np.testing.assert_allclose(update_norm(b, a), np.linalg.norm(d), atol=1e-12)
    bp, ap = project(b, a, u[:, :1], v[:, :1])
    np.testing.assert_allclose(
        bp @ ap, (np.eye(9) - u[:, :1] @ u[:, :1].T) @ d @ (np.eye(7) - v[:, :1] @ v[:, :1].T),
        atol=1e-12,
    )
    np.testing.assert_allclose(update_distance((b, a), (bp, ap)), np.linalg.norm(d - bp @ ap), atol=1e-12)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hub-cache", type=Path, default=Path.home() / ".cache/huggingface/hub")
    parser.add_argument("--math-snapshot", type=Path)
    parser.add_argument("--classifier-snapshot", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).parent / "paper_data")
    args = parser.parse_args()
    validate_linear_algebra()
    checkpoints, manifest = {}, {}
    for role, (repo, revision) in SNAPSHOTS.items():
        directory = getattr(args, f"{role}_snapshot")
        if directory is None:
            directory = args.hub_cache / ("models--" + repo.replace("/", "--")) / "snapshots" / revision
        checkpoints[role], manifest[role] = read_snapshot(directory, repo, revision, EXPECTED_HASHES[role])
    rows, gauge_rows = audit(checkpoints, manifest)
    retained, gauge = summaries(rows, gauge_rows)
    result = {
        "environment": {"python": platform.python_version(), "numpy": np.__version__},
        "snapshots": manifest, "energy": retained, "reparameterization": gauge,
        "counterexamples": verify_counterexamples(),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, data in (("projection_metrics.csv", rows), ("reparameterization.csv", gauge_rows)):
        with (args.output_dir / name).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=data[0].keys())
            writer.writeheader()
            writer.writerows(data)
    (args.output_dir / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Audited {len(checkpoints['math'])} modules, {len(rows)} projection rows, and {len(gauge_rows)} reparameterization rows.")


if __name__ == "__main__":
    main()
