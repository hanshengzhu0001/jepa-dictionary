"""Dataset length + dataloader throughput with the exact le-wm train.py pipeline.
Run from le-wm with STABLEWM_HOME/LOCAL_DATASET_DIR set:  python ../repro/bench_data.py [workers]"""
import os, sys, time, torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
import stable_pretraining as spt, stable_worldmodel as swm
from utils import get_column_normalizer, get_img_preprocessor

W = int(sys.argv[1]) if len(sys.argv) > 1 else 12
with initialize_config_dir(version_base=None, config_dir=os.path.abspath("config/train")):
    cfg = compose("lewm", overrides=["data.dataset.name=pusht_expert_train.h5"])
dcfg = OmegaConf.to_container(cfg.data.dataset, resolve=True); name = dcfg.pop("name")
ds = swm.data.load_dataset(name, transform=None, cache_dir=os.environ.get("LOCAL_DATASET_DIR"), **dcfg)
print("dataset samples:", len(ds), "| train (90%):", int(0.9 * len(ds)),
      "| steps/epoch @128:", int(0.9 * len(ds)) // 128)
tf = [get_img_preprocessor("pixels", "pixels", 224)]
for col in dcfg["keys_to_load"]:
    if not col.startswith("pixels"):
        tf.append(get_column_normalizer(ds, col, col))
ds.transform = spt.data.transforms.Compose(*tf)
dl = torch.utils.data.DataLoader(ds, batch_size=128, shuffle=True, num_workers=W,
                                 persistent_workers=True, prefetch_factor=3, pin_memory=True)
it = iter(dl)
for _ in range(5): next(it)
t = time.time(); n = 40
for _ in range(n): b = next(it)
dt = (time.time() - t) / n
print(f"workers={W}: {dt*1000:.0f} ms/batch  pixels {tuple(b['pixels'].shape)}")
