"""Load LeWM checkpoints across transformers versions.

The HF release (quentinll/lewm-*) was saved with transformers 4.x ViT names
(encoder.encoder.layer.N.attention.attention.query ...). transformers 5.x renamed them
(encoder.layers.N.attention.q_proj ...). swm.wm.utils.load_pretrained then fails with
missing/unexpected keys. This loader remaps the keys in either direction to the
installed version's names, then loads with strict=True.
"""
import json, re
from pathlib import Path
import torch
from hydra.utils import instantiate

_V4_TO_V5 = [
    (r"encoder\.encoder\.layer\.(\d+)\.attention\.attention\.query\.", r"encoder.layers.\1.attention.q_proj."),
    (r"encoder\.encoder\.layer\.(\d+)\.attention\.attention\.key\.", r"encoder.layers.\1.attention.k_proj."),
    (r"encoder\.encoder\.layer\.(\d+)\.attention\.attention\.value\.", r"encoder.layers.\1.attention.v_proj."),
    (r"encoder\.encoder\.layer\.(\d+)\.attention\.output\.dense\.", r"encoder.layers.\1.attention.o_proj."),
    (r"encoder\.encoder\.layer\.(\d+)\.intermediate\.dense\.", r"encoder.layers.\1.mlp.fc1."),
    (r"encoder\.encoder\.layer\.(\d+)\.output\.dense\.", r"encoder.layers.\1.mlp.fc2."),
    (r"encoder\.encoder\.layer\.(\d+)\.layernorm_", r"encoder.layers.\1.layernorm_"),
]

def _remap(sd, target_keys):
    if set(sd) <= set(target_keys):
        return sd
    out = {}
    for k, v in sd.items():
        for pat, rep in _V4_TO_V5:
            k = re.sub(pat, rep, k)
        out[k] = v
    missing = set(target_keys) - set(out)
    if missing:  # maybe the other direction (v5 checkpoint, v4 transformers)
        raise KeyError(f"unmapped keys, e.g. {sorted(missing)[:5]}")
    return out

def load_lewm(src: str, weights: str = "weights.pt"):
    """src: local dir with config.json + weights, or an HF repo id (downloaded)."""
    p = Path(src)
    if not p.exists():
        from huggingface_hub import snapshot_download
        p = Path(snapshot_download(src))
    cfg = json.loads((p / "config.json").read_text())
    model = instantiate(cfg)
    sd = torch.load(p / weights, map_location="cpu", weights_only=False)
    model.load_state_dict(_remap(sd, model.state_dict().keys()), strict=True)
    return model.eval()
