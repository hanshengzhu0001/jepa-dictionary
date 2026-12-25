#!/bin/bash
# Phase 2 scene check (ADR-0013, G1): three LIBERO-90 scenes and two frozen encoders. Resumable.
# Sources: LIBERO hdf5 (Apache-2.0); V-JEPA 2.1 ViT-L (MIT); DINOv3 ViT-L via the timm port (DINOv3 licence).
PY=~/venvs/jepa/bin/python; D=~/jepa_data/datasets/libero; E=~/jepa_data/checkpoints/encoders; mkdir -p $D $E
nice $PY -c "from huggingface_hub import snapshot_download as s; s('timm/vit_large_patch16_dinov3.lvd1689m', allow_patterns=['*.json','*.md','model.safetensors'], local_dir='$E/dinov3_vitl16')" || exit 1
[ -d $E/vjepa2_repo ] || git clone -q --depth 1 https://github.com/facebookresearch/vjepa2 $E/vjepa2_repo || exit 1
wget -q -c https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitl_dist_vitG_384.pt -P $E || exit 1
nice $PY -c "from huggingface_hub import snapshot_download as s; s('yifengzhu-hf/LIBERO-datasets', repo_type='dataset', allow_patterns=['libero_90/KITCHEN_SCENE4_*','libero_90/LIVING_ROOM_SCENE2_*','libero_90/STUDY_SCENE1_*'], local_dir='$D')" || exit 1
git -C $E/vjepa2_repo rev-parse HEAD; ls -la $E $D/libero_90; echo PHASE2 DOWNLOAD DONE
