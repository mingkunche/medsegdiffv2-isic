#!/usr/bin/env bash
set -euo pipefail

DATA_DIR="${DATA_DIR:-./data/ISIC/Test/ISBI2016_ISIC_Part1_Test_Data}"
MODEL_PATH="${MODEL_PATH:-emasavedmodel_0.9999_580000.pt}"
OUT_DIR="${OUT_DIR:-outputs/surrogate_x0_mean_stride10_iter100}"
GPU_DEV="${GPU_DEV:-0}"

python -u scripts/attack_e2ga.py \
  --data_name ISIC \
  --data_dir "${DATA_DIR}" \
  --model_path "${MODEL_PATH}" \
  --out_dir "${OUT_DIR}" \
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
  --step_size 0.0039215686 \
  --attack_steps 100 \
  --attack_grad_method surrogate_x0_mean \
  --attack_timestep_stride 10 \
  --diag_probe_normalize_grad True \
  --num_samples 0 \
  --gpu_dev "${GPU_DEV}" \
  --output_ext png
