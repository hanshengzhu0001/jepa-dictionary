"""A second camera for the e025v3 table (2026-12-24, E027). The world is flat, so a tilted pinhole camera sees exactly a homography of the top-down frame.
FE_CAM=tilt: camera turned 30 deg and tilted 35 deg, whole table in frame (nothing hidden), perspective shrinks the far side. Unset = the original top-down camera.
to_cam / to_table map points between table pixels (512 frame) and camera pixels (512 frame); warp(x) turns float images (n,3,h,w) into the camera's view."""
import os, numpy as np
CAM = os.environ.get("FE_CAM", "")
def _H(az=30., tilt=35., dist=2.2, margin=6.):
    a, t = np.radians([az, tilt]); T = np.array([[1 / 256, 0, -1], [0, 1 / 256, -1], [0, 0, 1.]])                          # table px -> [-1, 1]
    Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]); Rx = np.array([[1, 0, 0], [0, np.cos(t), -np.sin(t)], [0, np.sin(t), np.cos(t)]]); R = Rx @ Rz
    G = np.c_[R[:, :2], [0, 0, dist]] @ T; c = np.array([[0, 0, 1], [512, 0, 1], [512, 512, 1], [0, 512, 1.]]) @ G.T; assert (c[:, 2] > 0).all(); c = c[:, :2] / c[:, 2:]
    lo, hi = c.min(0), c.max(0); s = (512 - 2 * margin) / (hi - lo).max(); m = 256 - s * (lo + hi) / 2; return np.array([[s, 0, m[0]], [0, s, m[1]], [0, 0, 1]]) @ G
H = _H(); Hi = np.linalg.inv(H)
def _ap(M, xy): xy = np.asarray(xy, np.float64); q = np.concatenate([xy, np.ones(xy.shape[:-1] + (1,))], -1) @ M.T; return q[..., :2] / q[..., 2:]
def to_cam(xy): return _ap(H, xy) if CAM else np.asarray(xy)
def to_table(xy): return _ap(Hi, xy) if CAM else np.asarray(xy)
_g = {}
def warp(x, fill=.35):   # 3x supersampled, so that small pieces are not aliased; outside the table = flat grey
    import torch, torch.nn.functional as F
    if not CAM: return x
    n = x.shape[-1]; k = (n, x.device)
    if k not in _g:
        c = (np.arange(3 * n) + .5) * 512 / (3 * n); t = _ap(Hi, np.stack(np.meshgrid(c, c), -1)); _g[k] = torch.tensor(t / 256 - 1, dtype=torch.float32, device=x.device)[None]
    g = _g[k].expand(len(x), -1, -1, -1); inside = ((g.abs() <= 1).all(-1))[:, None].float(); y = F.grid_sample(x, g, mode="bilinear", padding_mode="border", align_corners=False)
    return F.avg_pool2d(y * inside + fill * (1 - inside), 3)
