#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
PY="${PYTHON_BIN:-$(command -v python)}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

mkdir -p ./outputs ./checkpoints

echo "========================================================================"
echo "[STAGE 1/6] SO101-SpellLZY 300-Trial Super Evaluation (12.17M LegoFlow)"
echo "========================================================================"
$PY -u eval_lzy_super.py --ckpt ./checkpoints/lzy_v4_lego_12m_best.pt --episodes 100 --workers 4 \
  --out-json ./outputs/super_eval_so101_lzy_300ep.json

echo "========================================================================"
echo "[STAGE 2/6] LIBERO-Spatial Full 500-Trial Official Evaluation (10x50)"
echo "========================================================================"
$PY -u eval_libero_parallel.py --suite libero_spatial --ckpt ./checkpoints/libero_spatial_lego_12m_best.pt \
  --eps-per-task 50 --workers 4 --out-json ./outputs/super_eval_libero_spatial_500ep.json

echo "========================================================================"
echo "[STAGE 3/6] LIBERO-Goal (10 Tasks): Prep -> 20-Ep Train -> Clean -> 500-Trial Eval"
echo "========================================================================"
$PY -u prepare_libero_suite.py --suite libero_goal
$PY -u train_libero_suite.py --suite libero_goal --epochs 20 --eval-every 10 \
  --save-path ./checkpoints/libero_goal_lego_12m_best.pt
rm -rf ./data/libero_goal_128x128
$PY -u eval_libero_parallel.py --suite libero_goal --ckpt ./checkpoints/libero_goal_lego_12m_best.pt \
  --eps-per-task 50 --workers 4 --out-json ./outputs/super_eval_libero_goal_500ep.json

echo "========================================================================"
echo "[STAGE 4/6] LIBERO-Object (10 Tasks): Prep -> 20-Ep Train -> Clean -> 500-Trial Eval"
echo "========================================================================"
$PY -u prepare_libero_suite.py --suite libero_object
$PY -u train_libero_suite.py --suite libero_object --epochs 20 --eval-every 10 \
  --save-path ./checkpoints/libero_object_lego_12m_best.pt
rm -rf ./data/libero_object_128x128
$PY -u eval_libero_parallel.py --suite libero_object --ckpt ./checkpoints/libero_object_lego_12m_best.pt \
  --eps-per-task 50 --workers 4 --out-json ./outputs/super_eval_libero_object_500ep.json

echo "========================================================================"
echo "[STAGE 5/6] LIBERO-Long / libero_10 (10 Tasks): Prep -> 24-Ep Train -> Clean -> 500-Trial Eval"
echo "========================================================================"
$PY -u prepare_libero_suite.py --suite libero_10
$PY -u train_libero_suite.py --suite libero_10 --epochs 24 --eval-every 12 \
  --save-path ./checkpoints/libero_10_lego_12m_best.pt
rm -rf ./data/libero_10_128x128
$PY -u eval_libero_parallel.py --suite libero_10 --ckpt ./checkpoints/libero_10_lego_12m_best.pt \
  --eps-per-task 50 --workers 4 --out-json ./outputs/super_eval_libero_10_500ep.json

echo "========================================================================"
echo "[STAGE 6/6] Roll-JEPA-Style 40-Task Closed-Loop 32-PC & Channel Diagnostic + HF Cache Cleanup"
echo "========================================================================"
$PY -u eval_pca_diagnostic.py --trials-per-task 3 --workers 4 --out-json ./outputs/super_eval_pca_120trials.json
rm -rf ~/.cache/huggingface/hub/datasets--lerobot--libero

echo "[ALL SUPER EVALUATION STAGES COMPLETED SUCCESSFULLY!]"
