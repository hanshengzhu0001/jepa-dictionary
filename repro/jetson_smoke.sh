#!/usr/bin/env bash
# ADR-0004 week-1 check: can the Jetson AGX Thor (arm64) install and step LeWM?
# Run on the Jetson inside the NVIDIA PyTorch container (it ships an arm64 CUDA torch):
#   docker run --runtime nvidia -it --rm -v $HOME/jepa:/work nvcr.io/nvidia/pytorch:<thor-tag> bash
#   bash /work/JEPA/repro/jetson_smoke.sh
set -euo pipefail
python -c "import torch;print('torch',torch.__version__,'cuda',torch.cuda.is_available())"
# keep the container's torch: install deps without letting pip replace it
pip install --no-deps "stable-worldmodel[train,env,format]==0.1.1"
pip install stable-pretraining hydra-core lightning transformers h5py hdf5plugin lancedb pylance \
  pyarrow gymnasium pygame pymunk shapely opencv-python-headless loguru tabulate typer rich einops
[ -d le-wm ] || git clone -q https://github.com/lucas-maes/le-wm && (cd le-wm && git checkout -q 8edfeb3)
python - <<'PY'
import torch, time, stable_worldmodel as swm
m = swm.wm.utils.load_pretrained("quentinll/lewm-pusht").cuda().eval()
x = torch.randn(64, 1, 3, 224, 224, device="cuda")
with torch.no_grad():
    for _ in range(3): m.encode({"pixels": x})
    torch.cuda.synchronize(); t = time.time()
    for _ in range(20): m.encode({"pixels": x})
    torch.cuda.synchronize()
print(f"encode 64 frames: {(time.time()-t)/20*1000:.1f} ms  -> Jetson OK")
PY
