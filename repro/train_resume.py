"""Run le-wm train.py so that relaunching it really resumes.

Why plain train.py does not resume (le-wm 8edfeb3 + stable-pretraining):
  1. It looks for <run_dir>/<name>_weights.ckpt, but the full checkpoint is written to
     $SPT_CACHE_DIR/runs/<date>/<time>/<id>/checkpoints/last.ckpt.
  2. spt.Manager defaults to weights_only=True, documented as dropping optimizer/scheduler state.
This wrapper picks the newest last.ckpt under $SPT_CACHE_DIR and loads it with full state.
$SPT_CACHE_DIR MUST be unique per run, otherwise another run's checkpoint could be picked up.

Checkpoints are written once per epoch, so an interruption loses the current partial epoch.
Not restored: the data-shuffle generator. train.py reseeds it, so a resumed run repeats the
shuffle orders from epoch 1 on; results are valid but not bit-identical to an unbroken run.

Run from inside le-wm with the same arguments as train.py.
"""
import faulthandler, os, runpy, sys
from pathlib import Path

if os.environ.get("DEBUG_STACKS"):  # print all thread stacks every N seconds
    faulthandler.dump_traceback_later(int(os.environ["DEBUG_STACKS"]), repeat=True)

if "SPT_CACHE_DIR" not in os.environ:
    sys.exit("[resume] set SPT_CACHE_DIR to a persistent directory unique to this run")
sys.path.insert(0, os.getcwd())
import stable_pretraining as spt
from lightning.pytorch.callbacks import Callback


class StartReport(Callback):
    def on_train_start(self, trainer, pl_module):
        opt = trainer.optimizers[0]
        steps = [int(s["step"]) for s in opt.state.values() if "step" in s]
        print(f"[resume] START epoch={trainer.current_epoch} global_step={trainer.global_step} "
              f"lr={opt.param_groups[0]['lr']:.3e} adam_step={max(steps, default=0)}", flush=True)


def newest_checkpoint():
    root = Path(os.environ["SPT_CACHE_DIR"]).expanduser().resolve()
    found = list(root.glob("runs/*/*/*/checkpoints/last.ckpt"))
    return max(found, key=lambda p: p.stat().st_mtime) if found else None


_Manager = spt.Manager

def ResumingManager(*args, **kwargs):
    ckpt = newest_checkpoint()
    print(f"[resume] checkpoint: {ckpt or 'none, training from scratch'}", flush=True)
    kwargs["ckpt_path"] = str(ckpt) if ckpt else None
    kwargs["weights_only"] = False
    kwargs["trainer"].callbacks.append(StartReport())
    return _Manager(*args, **kwargs)

spt.Manager = ResumingManager

if os.environ.get("TRAIN_EPS"):  # train only on the listed episodes (E019: models with disjoint demonstrations)
    import numpy as np, stable_worldmodel as swm
    _load = swm.data.load_dataset
    def load_subset(*a, **k):
        ds = _load(*a, **k); keep = set(np.load(os.environ["TRAIN_EPS"]).tolist()); n = len(ds.clip_indices)
        ds.clip_indices = [c for c in ds.clip_indices if int(c[0]) in keep]
        print(f"[subset] {len(keep)} episodes, {len(ds.clip_indices)} of {n} windows", flush=True); assert 0 < len(ds) < n
        return ds
    swm.data.load_dataset = load_subset

if int(os.environ.get("SCENE_GROUP", 0)) > 0:  # E025: each training batch = (batch / G) scenes x G windows of each, so "which scene" cannot tell windows apart
    import numpy as np, torch
    G = int(os.environ["SCENE_GROUP"]); _DL = torch.utils.data.DataLoader
    class SceneBatches:
        def __init__(self, ep, bs, seed):
            self.bs, self.g = bs, np.random.default_rng(seed); assert bs % G == 0
            d = {}
            for i, e in enumerate(ep): d.setdefault(int(e), []).append(i)
            self.by = [np.array(v) for v in d.values() if len(v) >= G]; self.n = len(ep) // bs
        def __len__(self): return self.n
        def __iter__(self):
            for _ in range(self.n):
                S = self.g.choice(len(self.by), self.bs // G, replace=False)
                yield np.concatenate([self.g.choice(self.by[s], G, replace=False) for s in S]).tolist()
    def DataLoader(ds, *a, shuffle=False, **k):
        if not shuffle: return _DL(ds, *a, shuffle=False, **k)
        base, idx = (ds.dataset, np.asarray(ds.indices)) if hasattr(ds, "indices") else (ds, np.arange(len(ds)))
        ep = np.array([int(base.clip_indices[i][0]) for i in idx]); bs = k.pop("batch_size")
        for x in ("drop_last", "generator", "sampler"): k.pop(x, None)
        bsm = SceneBatches(ep, bs, int(os.environ.get("SCENE_SEED", 0)))
        print(f"[scene-batches] {bs // G} scenes x {G} windows per batch; {len(bsm.by)} scenes, {len(bsm)} batches per epoch", flush=True)
        return _DL(ds, *a, batch_sampler=bsm, **k)
    torch.utils.data.DataLoader = DataLoader

if float(os.environ.get("WS_SIGREG_W", 0)) > 0:  # E025: within-scene SIGReg. Needs SCENE_GROUP=G (rows come in blocks of G windows of one scene).
    # Remove each scene's mean latent inside the batch, then apply the same Gaussian regulariser to what is left, so the latent must spread
    # along things that CHANGE within a scene (pusher, objects), not only along "which scene". Weight in the same units as LeWM's 0.09.
    W_WS, G_WS = float(os.environ["WS_SIGREG_W"]), int(os.environ.get("SCENE_GROUP", 0)); assert G_WS > 1, "WS_SIGREG_W needs SCENE_GROUP"
    _ModuleWS = spt.Module
    def ModuleWS(*a, forward=None, **k):
        def fwd(self, batch, stage):
            out = forward(self, batch, stage)
            e = out["emb"]
            if stage == "fit" and e.shape[0] % G_WS == 0:
                B, T, D = e.shape; r = e.reshape(B // G_WS, G_WS, T, D); r = (r - r.mean(1, keepdim=True)).reshape(B, T, D)
                ws = self.sigreg(r.transpose(0, 1)); out["loss"] = out["loss"] + W_WS * ws; self.log(f"{stage}/ws_sigreg_loss", ws.detach(), on_step=True)
                if not getattr(ModuleWS, "_said", 0): ModuleWS._said = 1; print(f"[ws-sigreg] first step: within-scene sigreg {float(ws):.3f}, weight {W_WS}", flush=True)
            return out
        return _ModuleWS(*a, forward=fwd, **k)
    spt.Module = ModuleWS

if float(os.environ.get("IDM_W", 0)) > 0 or float(os.environ.get("IDM_PRED_W", 0)) > 0 or float(os.environ.get("IDM_LONG_W", 0)) > 0:  # E025: inverse-dynamics loss (SLIM, arXiv 2610.03137): an MLP guesses the action chunk from (latent t, latent t+1)
    import torch, jepa
    W_IDM, W_PRED, W_LONG = float(os.environ.get("IDM_W", 0)), float(os.environ.get("IDM_PRED_W", 0)), float(os.environ.get("IDM_LONG_W", 0)); _init, _encode, _predict = jepa.JEPA.__init__, jepa.JEPA.encode, jepa.JEPA.predict
    # switch CF_SPLIT=C (default 0 = off), CF-JEPA (arXiv 2610.00727): latent = [controllable dims :C | other dims C:]. Every action-guessing head reads only the first C dims;
    # an adversary guesses the action from the other dims through gradient reversal (weight CF_ADV_W), so action information is pushed out of them and they are left for the rest of the scene.
    # Deviation from CF-JEPA: one shared LeWM predictor (they use an action-free predictor for the other dims). SIGReg stays on the full latent, as in the paper.
    CF, W_ADV = int(os.environ.get("CF_SPLIT", 0)), float(os.environ.get("CF_ADV_W", 1))
    class _GRL(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x): return x.view_as(x)
        @staticmethod
        def backward(ctx, g): return -g
    cs = (lambda e: e[..., :CF]) if CF > 0 else (lambda e: e)
    def init(self, *a, **k):
        _init(self, *a, **k); D, A = int(os.environ.get("IDM_D", 192)), int(os.environ.get("IDM_A", 10))   # latent size; action chunk = frameskip 5 x 2
        Dfull = D; D = CF if CF > 0 else D
        if CF > 0: self.cf_adv = torch.nn.Sequential(torch.nn.Linear(2 * (Dfull - CF), 512), torch.nn.GELU(), torch.nn.Linear(512, A))
        self.idm = torch.nn.Sequential(torch.nn.Linear(2 * D, 512), torch.nn.GELU(), torch.nn.Linear(512, A))   # created here so the optimizer sees it
        if W_LONG > 0:   # switch IDM_LONG_W (default 0 = off): multi-step inverse model (AC-State, arXiv 2207.08229): from (latent t, latent t+k), k = 2, 3, guess the FIRST action block a_t
            self.idm_long = torch.nn.ModuleDict({str(k): torch.nn.Sequential(torch.nn.Linear(2 * D, 512), torch.nn.GELU(), torch.nn.Linear(512, A)) for k in (2, 3)})
    def encode(self, info):
        info = _encode(self, info)
        if "action" in info and self.training:
            e, act = info["emb"], info["action"]
            if CF > 0: u = _GRL.apply(e[..., CF:]); info["cf_adv_loss"] = (self.cf_adv(torch.cat([u[:, :-1], u[:, 1:]], -1)) - act[:, :-1]).pow(2).mean()
            e = cs(e)
            info["idm_loss"] = (self.idm(torch.cat([e[:, :-1], e[:, 1:]], -1)) - act[:, :-1]).pow(2).mean()
            self._idm_e, self._idm_a = e, act
            if W_LONG > 0:
                ks = [k for k in (2, 3) if k < e.shape[1]]; assert ks
                info["idm_long_loss"] = sum((self.idm_long[str(k)](torch.cat([e[:, :-k], e[:, k:]], -1)) - act[:, :-k]).pow(2).mean() for k in ks) / len(ks)
        return info
    def predict(self, ctx, ctx_act, *a, **k):   # switch IDM_PRED_W (default 0 = off): same head on (latent t, PREDICTED latent t+1), as SLIM also does; gradient reaches the predictor
        pred = _predict(self, ctx, ctx_act, *a, **k)
        if W_PRED > 0 and self.training and getattr(self, "_idm_e", None) is not None:
            n = pred.shape[1]; assert n < self._idm_e.shape[1]   # pred[:, i] is the forecast of latent i+1 (num_preds = 1)
            self._idm_pred_loss = (self.idm(torch.cat([self._idm_e[:, :n], cs(pred)], -1)) - self._idm_a[:, :n]).pow(2).mean()
        return pred
    jepa.JEPA.__init__, jepa.JEPA.encode, jepa.JEPA.predict = init, encode, predict
    _Module = spt.Module
    def Module(*a, forward=None, **k):
        def fwd(self, batch, stage):
            out = forward(self, batch, stage)
            if "idm_loss" in out and W_IDM > 0: out["loss"] = out["loss"] + W_IDM * out["idm_loss"]; self.log(f"{stage}/idm_loss_w", out["idm_loss"].detach(), on_step=True)
            if "cf_adv_loss" in out:
                out["loss"] = out["loss"] + W_ADV * out["cf_adv_loss"]; self.log(f"{stage}/cf_adv_loss", out["cf_adv_loss"].detach(), on_step=True)
                if not getattr(Module, "_said_cf", 0): Module._said_cf = 1; print(f"[cf-split] first step: controllable idm {float(out['idm_loss']):.3f}, adversary on other dims {float(out['cf_adv_loss']):.3f}, split {CF}", flush=True)
            if "idm_long_loss" in out:
                out["loss"] = out["loss"] + W_LONG * out["idm_long_loss"]; self.log(f"{stage}/idm_long_loss_w", out["idm_long_loss"].detach(), on_step=True)
                if not getattr(Module, "_said_long", 0): Module._said_long = 1; print(f"[idm] first step: encoder idm {float(out['idm_loss']):.3f}, multi-step idm {float(out['idm_long_loss']):.3f}", flush=True)
            pl = getattr(self.model, "_idm_pred_loss", None)
            if pl is not None:
                out["loss"] = out["loss"] + W_PRED * pl; self.log(f"{stage}/idm_pred_loss_w", pl.detach(), on_step=True); self.model._idm_pred_loss = None
                if not getattr(Module, "_said", 0): Module._said = 1; print(f"[idm] first step: encoder idm {float(out['idm_loss']):.3f}, predicted-latent idm {float(pl):.3f}", flush=True)
            return out
        return _Module(*a, forward=fwd, **k)
    spt.Module = Module
    print(f"[idm] inverse-dynamics loss on, encoder weight {W_IDM}, predicted-latent weight {W_PRED}, multi-step weight {W_LONG}, cf split {CF} (adversary weight {W_ADV})", flush=True)
if float(os.environ.get("PATCH_W", 0)) > 0:  # E025 option 2: the latent must be able to redraw each image patch (V-JEPA-style dense targets, read out of the ONE latent vector)
    # Encoder term: from CLS latent z_t, a small decoder predicts the layer-normed, detached last-layer patch tokens of frame t.
    # Predictor term: from the PREDICTED latent z^_{t+1}, the same decoder predicts the patch tokens of frame t+1, so where pieces move costs error.
    # Ignoring an object now costs error on the patches it covers. The decoder is a training aid (dropped at eval, like the IDM head).
    import torch, jepa
    W_PATCH = float(os.environ["PATCH_W"]); _initP, _predictP = jepa.JEPA.__init__, jepa.JEPA.predict
    class PDec(torch.nn.Module):
        def __init__(s, D, P, H):
            super().__init__(); s.q = torch.nn.Parameter(torch.randn(P, 64) * .02)
            s.net = torch.nn.Sequential(torch.nn.Linear(D + 64, 512), torch.nn.GELU(), torch.nn.Linear(512, 512), torch.nn.GELU(), torch.nn.Linear(512, H))
        def forward(s, z):   # (..., D) -> (..., P, H)
            P = s.q.shape[0]; return s.net(torch.cat([z[..., None, :].expand(*z.shape[:-1], P, z.shape[-1]), s.q.expand(*z.shape[:-1], P, 64)], -1))
    def initP(self, *a, **k):
        _initP(self, *a, **k); D, H, P = int(os.environ.get("IDM_D", 192)), int(os.environ.get("PATCH_H", 192)), int(os.environ.get("PATCH_N", 256))
        self.pdec = PDec(D, P, H)
        self.encoder.register_forward_hook(lambda m, i, o: setattr(self, "_patches", o.last_hidden_state[:, 1:]) if self.training else None)
    def predictP(self, ctx, ctx_act, *a, **k):
        pred = _predictP(self, ctx, ctx_act, *a, **k)
        if self.training: self._pp_pred = pred
        return pred
    jepa.JEPA.__init__, jepa.JEPA.predict = initP, predictP
    _ModuleP = spt.Module
    def ModuleP(*a, forward=None, **k):
        def fwd(self, batch, stage):
            out = forward(self, batch, stage); m = self.model; pt = getattr(m, "_patches", None); pr = getattr(m, "_pp_pred", None)
            if stage == "fit" and pt is not None and pr is not None:
                e = out["emb"]; B, T, D = e.shape; tg = torch.nn.functional.layer_norm(pt.detach().float(), pt.shape[-1:]).reshape(B, T, *pt.shape[1:]); n = pr.shape[1]
                le = (m.pdec(e) - tg).pow(2).mean(); lp = (m.pdec(pr) - tg[:, 1:1 + n]).pow(2).mean()
                out["loss"] = out["loss"] + W_PATCH * (le + lp); m._patches = m._pp_pred = None
                self.log(f"{stage}/patch_enc_loss", le.detach(), on_step=True); self.log(f"{stage}/patch_pred_loss", lp.detach(), on_step=True)
                if not getattr(ModuleP, "_said", 0): ModuleP._said = 1; print(f"[patch] first step: encoder patch loss {float(le):.3f}, predicted patch loss {float(lp):.3f}, weight {W_PATCH}, targets {tuple(tg.shape)}", flush=True)
            return out
        return _ModuleP(*a, forward=fwd, **k)
    spt.Module = ModuleP
    print(f"[patch] dense patch-token loss on, weight {W_PATCH}", flush=True)
sys.argv[0] = os.path.join(os.getcwd(), "train.py")
runpy.run_path(sys.argv[0], run_name="__main__")
