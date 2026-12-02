"""Small reproducible algebra checks; no LLM inference or benchmark claims.

Run with Python + NumPy. Results are written next to this script.
"""
import json
from pathlib import Path
import numpy as np


def basis(a, k=1, right=False):
    u, _, vh = np.linalg.svd(a, full_matrices=False)
    return vh.T[:, :k] if right else u[:, :k]


def project(d, u, v):
    return (np.eye(d.shape[0]) - u @ u.T) @ d @ (np.eye(d.shape[1]) - v @ v.T)


def run():
    result = {}
    e1 = np.array([[1.0], [0.0]])
    master = np.diag([1.0, 0.0])
    plugin = np.diag([0.0, 1.0])
    x = project(plugin, e1, e1)
    h = np.ones(2)
    readout = np.array([1.0, -2.0])
    before = float(readout @ master @ h)
    after = float(readout @ (master + x) @ h)
    assert np.allclose(e1.T @ x, 0) and np.allclose(x @ e1, 0)
    assert before > 0 and after < 0
    result['orthogonality_without_prediction_preservation'] = {
        'left_leakage': float(np.linalg.norm(e1.T @ x)),
        'right_leakage': float(np.linalg.norm(x @ e1)),
        'master_logit': before, 'merged_logit': after,
        'note': 'Failure already occurs in a two-layer linear model.'}

    b = np.diag([2.0, 1.0])
    a = np.eye(2)
    r = np.diag([0.1, 10.0])
    br, ar = b @ r, np.linalg.solve(r, a)
    d = np.eye(2)
    q1 = np.eye(2) - basis(b) @ basis(b).T
    q2 = np.eye(2) - basis(br) @ basis(br).T
    change = float(np.linalg.norm(q1 @ d - q2 @ d))
    assert np.allclose(b @ a, br @ ar) and change > 1
    u1, v1 = basis(b @ a), basis(b @ a, right=True)
    u2, v2 = basis(br @ ar), basis(br @ ar, right=True)
    canonical_error = float(np.linalg.norm(project(d, u1, v1) - project(d, u2, v2)))
    assert canonical_error < 1e-12
    result['truncated_factor_basis_dependence'] = {
        'same_master_update_error': float(np.linalg.norm(b @ a - br @ ar)),
        'output_only_factor_projection_difference': change,
        'delta_svd_two_sided_difference': canonical_error,
        'note': 'Truncation matters; full active row/column spaces are invariant.'}

    d = np.diag(np.sqrt([0.995, 0.005]))
    projected = d @ np.diag([1.0, 0.0])
    task_input = np.array([0.0, 1.0])
    retention = float(np.linalg.norm(projected)**2 / np.linalg.norm(d)**2)
    assert np.isclose(retention, 0.995) and np.allclose(projected @ task_input, 0)
    result['energy_is_not_task_retention'] = {
        'squared_frobenius_energy_retained': retention,
        'task_signal_before': float(np.linalg.norm(d @ task_input)),
        'task_signal_after': float(np.linalg.norm(projected @ task_input))}

    # Same orthogonal update; different task activation second moments.
    d = np.diag([0.0, 3.0])
    c_aligned, c_unaligned = np.diag([1.0, 0.0]), np.diag([0.0, 1.0])
    risk_a = float(np.trace(d @ c_aligned @ d.T))
    risk_b = float(np.trace(d @ c_unaligned @ d.T))
    assert risk_a == 0 and risk_b == 9
    result['weights_do_not_identify_task_risk'] = {
        'aligned_task_local_squared_drift': risk_a,
        'unaligned_task_local_squared_drift': risk_b}

    rng = np.random.default_rng(2026)
    din, dout, k = 12, 9, 3
    v, _ = np.linalg.qr(rng.normal(size=(din, k)))
    q = np.eye(din) - v @ v.T
    d = rng.normal(size=(dout, din)) @ q
    h = rng.normal(size=(300, din))
    eps = float(np.mean(np.sum((h @ q)**2, axis=1)))
    risk = float(np.mean(np.sum((h @ d.T)**2, axis=1)))
    upper = float(np.linalg.norm(d, 2)**2 * eps)
    assert risk <= upper + 1e-10
    result['conditional_input_alignment_bound'] = {
        'empirical_second_moment_tail': eps,
        'local_squared_drift': risk, 'upper_bound': upper}

    # Operator-metric two-sided regularization: Sylvester equation.
    # This is a standard convex quadratic identity, not a novelty claim.
    g = np.diag([3.0, 0.5])
    c = np.diag([2.0, 0.1])
    d = rng.normal(size=(2, 2))
    lam, mu = 0.7, 1.3
    solution = d / (1 + lam * np.diag(g)[:, None] + mu * np.diag(c)[None, :])
    stationarity = solution - d + lam * g @ solution + mu * solution @ c
    assert np.linalg.norm(stationarity) < 1e-12
    result['soft_two_sided_quadratic_stationarity'] = float(np.linalg.norm(stationarity))
    return result


if __name__ == '__main__':
    results = run()
    target = Path(__file__).with_name('algebra_checks.json')
    target.write_text(json.dumps(results, indent=2), encoding='utf-8')
    print(json.dumps(results, indent=2))
