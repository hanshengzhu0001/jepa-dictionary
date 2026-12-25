"""Cross-check of our vec2vec re-implementation: run the OFFICIAL vec2vec training loop (commit 5efb3c0, unmodified, kept outside this project)
on the same known-answer data as v2v_debug.py. Only glue here: data loaders, config, and stand-ins for text-only packages the loop never calls.
usage: v2v_official.py OFFICIAL_DIR synth|lewm EPOCHS"""
import os, sys, types, tomllib, random, numpy as np, torch
from unittest import mock
from types import SimpleNamespace
OFF, KIND, EP = sys.argv[1], sys.argv[2], int(sys.argv[3]); sys.argv = sys.argv[:1]
for m in ("vec2text", "vec2text.models", "beir", "beir.datasets", "beir.datasets.data_loader_hf", "sentence_transformers", "nltk", "evaluate", "seaborn", "diffusers", "toml"): sys.modules.setdefault(m, mock.MagicMock())
os.environ["WANDB_MODE"] = "disabled"; sys.path.insert(0, OFF)
for pkg in ("translators", "translators.transforms", "utils", "fmri"):   # the official folders have no __init__.py; pin them so same-named installed modules cannot shadow them
    md = types.ModuleType(pkg); md.__path__ = [os.path.join(OFF, *pkg.split("."))]; sys.modules[pkg] = md
import accelerate, train as T                                          # official code
from utils.utils import load_n_translator
from translators.Discriminator import Discriminator
from utils.gan import LeastSquaresGAN
from torch.optim.lr_scheduler import LambdaLR
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 4))); random.seed(5); torch.manual_seed(5)
c = tomllib.load(open(f"{OFF}/configs/unsupervised.toml", "rb")); cfg = SimpleNamespace(**{k: v for s in c.values() for k, v in s.items()})
cfg.dataset, cfg.unsup_emb, cfg.sup_emb, cfg.mixed_precision, cfg.epochs = "fmri_known", "a", "b", "no", EP
# data: identical to v2v_debug.py
Q = np.linalg.qr(np.random.default_rng(1).standard_normal((192, 192)))[0]
if KIND == "synth":
    g = np.random.default_rng(0); C = g.standard_normal((64, 192)) * 3; S = [np.diag(np.exp(g.uniform(-2, 1, 192))) @ np.linalg.qr(g.standard_normal((192, 192)))[0] for _ in range(64)]
    k = g.integers(0, 64, 40000); A = C[k] + np.einsum("nd,nde->ne", g.standard_normal((40000, 192)), np.stack(S)[k]) * .5
else:
    sys.argv = [sys.argv[0]]; from dense_dev import lat, MF; A = lat("ours")[np.random.default_rng(0).permutation(len(MF))[:40000]].astype(float)
if os.environ.get("QMODE") == "id": Q = np.eye(192)          # troubleshooting: the answer is the identity
A -= A.mean(0); B = (A @ Q)[np.random.default_rng(2).permutation(40000)]; te = A[:2000]
L = lambda X: torch.utils.data.DataLoader(torch.tensor(X, dtype=torch.float32), batch_size=cfg.bs, shuffle=True, drop_last=True)
class Named:                                                               # batches as {name: tensor}, as the loop expects
    def __init__(s, X, n): s.d, s.n = L(X), n
    def __iter__(s): return ({s.n: x} for x in s.d)
    def __len__(s): return len(s.d)
sup, uns = Named(B, "b"), Named(A, "a")
acc = accelerate.Accelerator(cpu=True); tr = load_n_translator(cfg, {"a": 192, "b": 192}); gopt = T.build_generator_optimizers(cfg, tr)
lam = lambda s: min(1, s / cfg.warmup_length); gs = [LambdaLR(o, lam) for o in gopt]
def D(dim):
    d = Discriminator(latent_dim=dim, discriminator_dim=cfg.disc_dim, depth=cfg.disc_depth, weight_init=cfg.weight_init); o = torch.optim.Adam(d.parameters(), lr=cfg.disc_lr, eps=cfg.eps, betas=(.5, .999))
    return LeastSquaresGAN(cfg=cfg, generator=tr, discriminator=d, discriminator_opt=o, discriminator_scheduler=LambdaLR(o, lam), accelerator=acc)
gans = [D(192), D(192), D(cfg.d_adapter), D(cfg.bs)]; os.makedirs("/tmp/v2v_off/", exist_ok=True)
p0 = [q.detach().clone() for q in tr.parameters()]
def near(P, Y): return (torch.tensor(P) @ torch.tensor(Y).T).argmax(1).numpy()
for e in range(1, EP + 1):
    T.training_loop_("/tmp/v2v_off/", acc, *gans, tr, sup, None, uns, {}, {}, cfg, gopt, gs)
    if e % 5 == 0 or e == 1:
        tr.eval()
        with torch.no_grad(): x = torch.tensor(te, dtype=torch.float32); P = tr.translate_embeddings(x / x.norm(dim=1, keepdim=True), "a", "b").numpy() * np.linalg.norm(te, axis=1, keepdims=True)
        with torch.no_grad(): C = tr.translate_embeddings(torch.tensor(P / np.linalg.norm(P, axis=1, keepdims=True), dtype=torch.float32), "b", "a").numpy()
        cyc = (C * (te / np.linalg.norm(te, axis=1, keepdims=True))).sum(1).mean(); dp = sum((q - q0).norm() ** 2 for q, q0 in zip(tr.parameters(), p0)) ** .5
        print(f"DIAG epoch {e}  cycle cos {cyc:.3f}  weight change {dp:.2f}", flush=True)
        tr.train(); Y = te @ Q; print(f"OFFICIAL epoch {e} step {e * len(uns)}  R2 {1 - ((P - Y) ** 2).sum() / (Y ** 2).sum():.3f}  top-1 {(near(P, Y) == np.arange(2000)).mean():.3f}", flush=True)
