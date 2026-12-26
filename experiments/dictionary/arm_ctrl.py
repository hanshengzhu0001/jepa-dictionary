"""E029: a receiver with different controls (2026-12-25). Same table, same round tool, but the tool is moved by a two-link arm that commands JOINT speeds (u1, u2), not table directions.
Base above the table at (256, -170) px, both links 400 px, one elbow side. The same u moves the tool differently at every place: a = J(p) u / S. CTRL=arm switches it on; unset = the sender's table directions.
to_u(p, a): table action -> joint command that gives the same motion at place p. to_a(p, u): the reverse (clipped to the world's limits, as the world does)."""
import os, numpy as np
ON = os.environ.get("CTRL", "") == "arm"; BASE, L1, L2 = np.array([256., -170.]), 400., 400.; S = 220.   # S: joint-speed unit, so that nearly all of the data's commands lie in [-1, 1]
def jac(p):
    d = np.asarray(p, np.float64) - BASE; r2 = (d ** 2).sum(-1); c2 = np.clip((r2 - L1 ** 2 - L2 ** 2) / (2 * L1 * L2), -1, 1); q2 = np.arccos(c2); q1 = np.arctan2(d[..., 1], d[..., 0]) - np.arctan2(L2 * np.sin(q2), L1 + L2 * c2)
    s1, c1, s12, c12 = np.sin(q1), np.cos(q1), np.sin(q1 + q2), np.cos(q1 + q2); return np.stack([np.stack([-L1 * s1 - L2 * s12, -L2 * s12], -1), np.stack([L1 * c1 + L2 * c12, L2 * c12], -1)], -2)
def to_u(p, a): return np.linalg.solve(jac(p), np.asarray(a, np.float64)[..., None])[..., 0] * S
def to_a(p, u): return np.clip((jac(p) @ (np.clip(u, -1, 1)[..., None] / S))[..., 0], -1, 1)
L_ = np.linalg.inv(np.linalg.cholesky(np.array([[.138, -.071], [-.071, .143]])))   # spread of the training commands (first 200,000 steps of D1)
ULIM = float(os.environ.get("ULIM", 1.5))   # 2.1 until 2026-12-25 13:00: half of the random commands then asked for more than the speed limit, which the model never saw
def inside(u): return u * np.minimum(1, ULIM / np.maximum(np.linalg.norm(u @ L_.T, axis=-1, keepdims=True), 1e-9))   # planner: only commands of the size seen in training (random ones in the square often ask for more than the world's speed limit)
