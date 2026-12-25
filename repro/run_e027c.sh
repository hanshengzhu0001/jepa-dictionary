#!/bin/bash
# E027 follow-up (2026-12-25): whole-latent linear map and more attention seeds, both camera directions
PY=~/venvs/jepa/bin/python; cd ~/projects/jepa/experiments/dictionary; export PYTHONPATH=~/projects/jepa/le-wm; F=~/jepa_data/fe
go(){ local C=""; [ $5 = tilt ] && C=tilt; $PY -u fe_translate3.py $F/$1 $F/$2 $3 $4 $5 && FE_CAM=$C FE_DIR=$F/$2 MSG_DIR=$F/$2/xl_$3 $PY -u fe_msg.py eval && $PY fe_score.py $F/$2/xl_$3 && echo "XL3 $3 done" || echo "XL3 $3 FAILED"; }
go vjepa21_c256_tilt2 dinov3_c256 Vtilt_to_D_more tilt top; go dinov3_c256 vjepa21_c256_tilt2 D_to_Vtilt_more top tilt; echo E027C END
