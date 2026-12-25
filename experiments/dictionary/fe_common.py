"""Frozen-encoder world model (route 3, 2026-12-24): a frozen pretrained image encoder (DINOv3 or V-JEPA 2.1) gives an 8x8 patch grid;
one PCA (fit on training frames) keeps 64 of 1024 channels per patch; latent = 64 ch x 8 x 8 = 4096 numbers, standardised.
Only the predictor and the action encoder are trained (DINO-WM style: predict the next patch grid from 3 past grids + actions).
Interface matches what e025_g0.py uses from LeWM: action_encoder(blocks) and predict(z_hist, act_emb) -> next latents."""
import torch, torch.nn as nn

G = 8                           # grid side; PCA channels C are set per model (64 first, 256 from 2026-12-24: 64 lost colour)


class FEPredictor(nn.Module):
    def __init__(self, c=64, act_dim=10, dim=384, depth=6, heads=6, hist=3):
        super().__init__()
        self.hist, self.c = hist, c; C = c
        self.inp = nn.Linear(C, dim); self.out = nn.Linear(dim, C)
        self.pos = nn.Parameter(torch.zeros(1, 1, G * G, dim)); self.time = nn.Parameter(torch.zeros(1, hist, 1, dim))
        nn.init.trunc_normal_(self.pos, std=.02); nn.init.trunc_normal_(self.time, std=.02)
        self.action_encoder = nn.Sequential(nn.Linear(act_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        layer = nn.TransformerEncoderLayer(dim, heads, 4 * dim, dropout=0.0, activation="gelu", batch_first=True, norm_first=True)
        self.tf = nn.TransformerEncoder(layer, depth); self.norm = nn.LayerNorm(dim)
        t = torch.arange(hist).repeat_interleave(G * G)                       # block-causal: a token sees its own and earlier frames
        self.register_buffer("mask", t[None, :] > t[:, None], persistent=False)

    def predict(self, z, a):
        """z (B, T<=hist, D) latents, a (B, T, dim) action embeddings of the same frames -> (B, T, D): prediction of frames 1..T"""
        B, T = z.shape[:2]; C = self.c; D = C * G * G
        x = self.inp(z.view(B, T, C, G * G).transpose(2, 3)) + self.pos + self.time[:, :T] + a[:, :, None]   # (B, T, 64 tokens, dim)
        x = self.tf(x.reshape(B, T * G * G, -1), mask=self.mask[:T * G * G, :T * G * G])
        return z + self.out(self.norm(x)).view(B, T, G * G, C).transpose(2, 3).reshape(B, T, D)       # residual: predict the change
