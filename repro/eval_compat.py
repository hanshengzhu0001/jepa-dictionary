"""Run le-wm eval.py with checkpoints saved under any transformers version.

swm.wm.utils.load_pretrained loads state dicts strictly. HF LeWM checkpoints use transformers-4
ViT key names, which fail under transformers 5.x (Jetson). We monkeypatch load_pretrained to
resolve the checkpoint exactly as swm does, then remap keys (experiments/common/load_lewm.py)
before a strict load. Everything else in eval.py is untouched.

Usage (from inside le-wm, same args as eval.py):
  PYTHONPATH=. python ../repro/eval_compat.py --config-name=pusht.yaml policy=quentinll/lewm-pusht cache_dir=...
"""
import os, sys
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, "..", "experiments", "common"))
sys.path.insert(0, os.getcwd())
import torch
from hydra.utils import instantiate
import stable_worldmodel as swm
from stable_worldmodel.wm import utils as wmu
from load_lewm import _remap

def load_pretrained_compat(name, cache_dir=None, extra_args=None):
    cdir = wmu.get_cache_dir(cache_dir, sub_folder="checkpoints")
    ckpt, config = wmu._resolve(name, cdir)
    if extra_args:
        for key, value in extra_args.items():
            d = config
            for part in key.split(".")[:-1]:
                d = d.setdefault(part, {})
            d[key.split(".")[-1]] = value
    model = instantiate(config)
    sd = torch.load(ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(_remap(sd, model.state_dict().keys()), strict=True)
    print(f"[eval_compat] loaded {ckpt} (strict, keys remapped if needed)")
    return model

wmu.load_pretrained = load_pretrained_compat
swm.wm.utils.load_pretrained = load_pretrained_compat

# Run le-wm/eval.py as __main__ so Hydra resolves config_path relative to eval.py.
import runpy
runpy.run_path(os.path.join(os.getcwd(), "eval.py"), run_name="__main__")
