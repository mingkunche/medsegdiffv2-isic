#!/usr/bin/env bash
set -o pipefail

PY=/environment/miniconda3/envs/myenv/bin/python
ROOT_OUT="${1:-outputs/surrogate_x0_mean_stride10_iter_sweep}"

LABELS=("iter_1_alpha_8_255" "iter_10_alpha_1_255" "iter_100_alpha_1_255")
ATTACK_STEPS=(1 10 100)
STEP_SIZES=("0.031372549" "0.0039215686" "0.0039215686")

mkdir -p "${ROOT_OUT}"

echo "[sweep_start] $(date)"
echo "[root_out] ${ROOT_OUT}"
echo "[method] surrogate_x0_mean"
echo "[stride] 10"
echo "[epsilon] 0.031372549"

for IDX in "${!LABELS[@]}"; do
  LABEL="${LABELS[$IDX]}"
  STEPS="${ATTACK_STEPS[$IDX]}"
  STEP_SIZE="${STEP_SIZES[$IDX]}"
  OUT="${ROOT_OUT}/${LABEL}"
  mkdir -p "${OUT}"

  if [ -f "${OUT}/adv_eval_summary.json" ]; then
    echo "[skip] ${LABEL} already has adv_eval_summary.json"
    continue
  fi

  echo "[config_start] label=${LABEL} attack_steps=${STEPS} step_size=${STEP_SIZE} $(date)"
  echo "${STEPS}" > "${OUT}/attack_steps.txt"
  echo "${STEP_SIZE}" > "${OUT}/step_size.txt"

  CUDA_VISIBLE_DEVICES=0 "${PY}" -u scripts/attack_e2ga.py \
    --data_name ISIC \
    --data_dir ./data/ISIC/Test/ISBI2016_ISIC_Part1_Test_Data \
    --model_path emasavedmodel_0.9999_580000.pt \
    --out_dir "${OUT}" \
    --image_size 256 \
    --num_channels 128 \
    --class_cond False \
    --num_res_blocks 2 \
    --num_heads 1 \
    --learn_sigma False \
    --use_scale_shift_norm False \
    --attention_resolutions 16 \
    --diffusion_steps 1000 \
    --noise_schedule linear \
    --rescale_learned_sigmas False \
    --rescale_timesteps False \
    --num_ensemble 1 \
    --batch_size 1 \
    --epsilon 0.031372549 \
    --step_size "${STEP_SIZE}" \
    --attack_steps "${STEPS}" \
    --attack_grad_method surrogate_x0_mean \
    --attack_timestep_stride 10 \
    --diag_probe_normalize_grad True \
    --num_samples 0 \
    --gpu_dev 0 \
    --output_ext png

  ATTACK_STATUS=$?
  echo "${ATTACK_STATUS}" > "${OUT}/attack_exit.status"
  echo "[attack_exit] label=${LABEL} status=${ATTACK_STATUS} $(date)"
  if [ "${ATTACK_STATUS}" -ne 0 ]; then
    exit "${ATTACK_STATUS}"
  fi

  "${PY}" - "${OUT}" <<'PY'
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

out = Path(sys.argv[1])
pred_dir = out / "adv_output"
gt_dir = Path("./data/ISIC/Test/ISBI2016_ISIC_Part1_Test_GroundTruth")
thresholds = [0.1, 0.3, 0.5, 0.7, 0.9]
rows = []


def load_gray(path: Path) -> np.ndarray:
    arr = np.array(
        Image.open(path).convert("L").resize((256, 256), Image.NEAREST),
        dtype=np.float32,
    )
    max_val = float(arr.max())
    if max_val > 0:
        arr = arr / max_val
    return arr


for pred_path in sorted(pred_dir.glob("ISIC_*_output_ens.png")):
    sid = pred_path.name[len("ISIC_") : -len("_output_ens.png")]
    gt_path = gt_dir / f"ISIC_{sid}_Segmentation.png"
    if not gt_path.exists():
        rows.append({"id": sid, "missing_gt": True})
        continue

    pred = load_gray(pred_path)
    gt = load_gray(gt_path)
    per_threshold = []
    for threshold in thresholds:
        pb = pred > threshold
        gb = gt > threshold
        inter = np.logical_and(pb, gb).sum(dtype=np.float64)
        union = np.logical_or(pb, gb).sum(dtype=np.float64)
        pred_sum = pb.sum(dtype=np.float64)
        gt_sum = gb.sum(dtype=np.float64)
        iou = float((inter + 1e-6) / (union + 1e-6))
        dice = float((2 * inter + 1e-4) / (pred_sum + gt_sum + 1e-4))
        per_threshold.append({"threshold": threshold, "iou": iou, "dice": dice})

    t05 = next(x for x in per_threshold if abs(x["threshold"] - 0.5) < 1e-9)
    rows.append(
        {
            "id": sid,
            "iou_mean_5thr": float(np.mean([x["iou"] for x in per_threshold])),
            "dice_mean_5thr": float(np.mean([x["dice"] for x in per_threshold])),
            "iou_0p5": t05["iou"],
            "dice_0p5": t05["dice"],
            "pred_mean": float(pred.mean()),
            "gt_mean": float(gt.mean()),
            "per_threshold": per_threshold,
        }
    )

valid = [r for r in rows if not r.get("missing_gt")]
summary = {"count": len(valid), "missing_gt_count": len(rows) - len(valid)}
for key in ["iou_mean_5thr", "dice_mean_5thr", "iou_0p5", "dice_0p5", "pred_mean", "gt_mean"]:
    vals = np.array([r[key] for r in valid], dtype=float)
    summary[f"{key}_mean"] = float(vals.mean()) if vals.size else None
    summary[f"{key}_median"] = float(np.median(vals)) if vals.size else None
    summary[f"{key}_std"] = float(vals.std()) if vals.size else None

summary["rows"] = rows
(out / "adv_eval_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=2))
PY

  EVAL_STATUS=$?
  echo "${EVAL_STATUS}" > "${OUT}/eval_exit.status"
  echo "[eval_exit] label=${LABEL} status=${EVAL_STATUS} $(date)"
  if [ "${EVAL_STATUS}" -ne 0 ]; then
    exit "${EVAL_STATUS}"
  fi
done

echo "[sweep_done] $(date)"
