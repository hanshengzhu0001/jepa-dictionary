"""Time one LeWM training step (forward + backward + AdamW) on synthetic data.

Same model and loss as le-wm train.py (ViT-tiny/14 @224, 6-layer predictor, SIGReg),
batch 128, 4 frames (history 3 + 1 prediction), bf16 autocast. Excludes data loading.
Run from inside le-wm:  python ../repro/bench_step.py [batch] [compile]
"""
import sys, time, torch
import os
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from module import SIGReg

B = int(sys.argv[1]) if len(sys.argv) > 1 else 128
COMPILE = len(sys.argv) > 2 and sys.argv[2] == "compile"
with initialize_config_dir(version_base=None, config_dir=os.path.abspath("config/train")):
    cfg = compose("lewm", overrides=["model.action_encoder.input_dim=10"])
model = instantiate(cfg.model).cuda().train()
print("params (M):", sum(p.numel() for p in model.parameters()) / 1e6)
sig = SIGReg(**cfg.loss.sigreg.kwargs).cuda()
opt = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=1e-3)
T = cfg.history_size + cfg.num_preds
batch = {"pixels": torch.randn(B, T, 3, 224, 224, device="cuda"),
         "action": torch.randn(B, T, 10, device="cuda")}

def step():
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = model.encode(dict(batch))
        emb, act = out["emb"], out["act_emb"]
        pred = model.predict(emb[:, :3], act[:, :3])
        loss = (pred - emb[:, 1:]).pow(2).mean() + 0.09 * sig(emb.transpose(0, 1))
    opt.zero_grad(set_to_none=True); loss.backward(); opt.step()

if COMPILE:
    step = torch.compile(step)
for _ in range(5): step()
torch.cuda.synchronize(); t = time.time(); n = 30
for _ in range(n): step()
torch.cuda.synchronize(); dt = (time.time() - t) / n
print(f"{torch.cuda.get_device_name()} B={B} compile={COMPILE}: {dt*1000:.0f} ms/step, {B/dt:.0f} samples/s")
