# MedSegDiffV2-ISIC Surrogate x0 Attack

This repository contains the ISIC implementation used for adversarial attacks on
MedSegDiffV2-style diffusion segmentation models. It is organized in the same
spirit as [E2GA](https://github.com/mingkunche/E2GA), with the original
diffusion segmentation code under `guided_diffusion/` and runnable attack entry
points under `scripts/`.

The main added attack is `surrogate_x0_mean`, which accumulates gradients from
the current predicted clean sample `x0` across diffusion timesteps.

## Repository Layout

```text
guided_diffusion/                 diffusion model, ISIC loader, sampler
scripts/attack_e2ga.py            ISIC attack entry point
scripts/run_surrogate_x0_mean_*.sh experiment launch scripts
tools/                            Jacobian diagnostic scripts used in analysis
requirement.txt                   Python dependencies
```

Large files are intentionally not included:

- ISIC dataset
- MedSegDiffV2 checkpoint files, such as `emasavedmodel_0.9999_580000.pt`
- generated adversarial images and segmentation outputs

## Expected Data Layout

Place the ISIC data under:

```text
data/ISIC/Test/ISBI2016_ISIC_Part1_Test_Data/
data/ISIC/Test/ISBI2016_ISIC_Part1_Test_GroundTruth/
```

The model checkpoint used in our experiments was:

```text
emasavedmodel_0.9999_580000.pt
```

Put it in the repository root, or pass its path with `--model_path`.

## Environment

The original experiments used Python 3.8 and PyTorch with CUDA. Install the
Python dependencies with:

```bash
pip install -r requirement.txt
```

If you are on a server with unstable international network access, configure a
domestic mirror before installing packages.

## Run the Main Attack

The following command runs the 100-iteration setting used in the ISIC test-set
experiment:

```bash
python -u scripts/attack_e2ga.py \
  --data_name ISIC \
  --data_dir ./data/ISIC/Test/ISBI2016_ISIC_Part1_Test_Data \
  --model_path emasavedmodel_0.9999_580000.pt \
  --out_dir outputs/surrogate_x0_mean_stride10_iter100 \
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
  --gpu_dev 0 \
  --output_ext png
```

For the iteration sweep used in our comparison, run:

```bash
bash scripts/run_surrogate_x0_mean_stride10_iter_sweep.sh
```

## Reported ISIC Metrics

The following values were observed in our full-test-set comparison. Lower IoU
and Dice indicate a stronger attack.

| attack steps | step size | epsilon | IoU | Dice |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 8/255 | 8/255 | 0.7419 | 0.8311 |
| 10 | 1/255 | 8/255 | 0.5854 | 0.6987 |
| 20 | 1/255 | 8/255 | 0.4753 | 0.5951 |
| 100 | 1/255 | 8/255 | pending consolidated evaluation | pending consolidated evaluation |

## Notes

This codebase keeps the checkpoint, dataset, and generated outputs out of Git.
Use the separately archived reproduction zip files to recover those artifacts.

