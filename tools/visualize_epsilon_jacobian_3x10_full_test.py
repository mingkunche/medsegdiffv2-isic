from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch as th

from visualize_epsilon_jacobian_10x2 import (
    build_isic_dataset,
    load_checkpoint,
    local_patch_jacobian,
    set_seed,
)

from guided_diffusion import dist_util
from guided_diffusion.script_util import (
    add_dict_to_argparser,
    args_to_dict,
    create_model_and_diffusion,
    model_and_diffusion_defaults,
)


def make_parser() -> argparse.ArgumentParser:
    defaults = model_and_diffusion_defaults()
    defaults.update(
        dict(
            data_name="ISIC",
            data_dir="./data/ISIC/Test/ISBI2016_ISIC_Part1_Test_Data",
            model_path="emasavedmodel_0.9999_580000.pt",
            out_dir="./outputs/epsilon_jacobian_vs_st_identity_3x10_full_test",
            image_size=256,
            num_channels=128,
            class_cond=False,
            num_res_blocks=2,
            num_heads=1,
            learn_sigma=False,
            use_scale_shift_norm=False,
            attention_resolutions="16",
            diffusion_steps=1000,
            noise_schedule="linear",
            rescale_learned_sigmas=False,
            rescale_timesteps=False,
            batch_size=1,
            use_fp16=False,
            clip_denoised=True,
            gpu_dev="0",
            multi_gpu=None,
            seed=10,
            start_index=0,
            num_samples=0,
            patch_size=8,
            patch_y=124,
            patch_x=124,
            timestep_fracs="0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0",
        )
    )
    parser = argparse.ArgumentParser(
        description="Full-test 3x10 plot: mean epsilon Jacobian, theory (1/s_t)I, and residual."
    )
    add_dict_to_argparser(parser, defaults)
    return parser


def save_3x10(out_dir: Path, labels, timesteps, J_actual, J_theory, theory_scalars):
    residuals = J_actual - J_theory
    fig, axes = plt.subplots(3, len(labels), figsize=(45, 13), constrained_layout=True)

    for i, (label, timestep, actual, theory, scalar, residual) in enumerate(
        zip(labels, timesteps, J_actual, J_theory, theory_scalars, residuals)
    ):
        main_vmax = max(
            float(np.percentile(np.abs(actual), 99)),
            float(np.percentile(np.abs(theory), 99)),
            1e-8,
        )
        residual_vmax = max(float(np.percentile(np.abs(residual), 99)), 1e-8)

        im0 = axes[0, i].imshow(
            actual,
            cmap="coolwarm",
            vmin=-main_vmax,
            vmax=main_vmax,
            interpolation="nearest",
        )
        axes[0, i].set_title(f"{label} t={timestep}\nmean actual d eps / d x_t")

        im1 = axes[1, i].imshow(
            theory,
            cmap="coolwarm",
            vmin=-main_vmax,
            vmax=main_vmax,
            interpolation="nearest",
        )
        axes[1, i].set_title("theory\n" + rf"$\frac{{1}}{{s_t}}I={scalar:.4g}I$")

        im2 = axes[2, i].imshow(
            residual,
            cmap="PiYG",
            vmin=-residual_vmax,
            vmax=residual_vmax,
            interpolation="nearest",
        )
        axes[2, i].set_title("residual\nmean actual - theory")

        fig.colorbar(im1, ax=[axes[0, i], axes[1, i]], fraction=0.046, pad=0.02)
        fig.colorbar(im2, ax=axes[2, i], fraction=0.046, pad=0.02)

        for row in range(3):
            axes[row, i].set_xlabel("input patch pixel")
            if i == 0:
                axes[row, i].set_ylabel("epsilon patch pixel")

    fig.suptitle(
        r"Full-test mean predicted epsilon Jacobian vs $\frac{1}{s_t}I$ and residual",
        fontsize=18,
    )
    fig.savefig(
        out_dir / "epsilon_mean_actual_theory_residual_3x10_full_test.png",
        dpi=180,
    )
    plt.close(fig)


def compute_sample_jacobians(
    args,
    model,
    diffusion,
    clean_input,
    device,
    timesteps,
    labels,
    patch_y,
    patch_x,
    patch_size,
):
    step = int(args.diffusion_steps)
    target_set = set(timesteps)
    sampling_noise = th.randn_like(clean_input[:, :1, ...], device=device)

    x_t = sampling_noise.detach()
    states = {}
    with th.no_grad():
        for timestep in list(range(step))[::-1]:
            t = th.tensor([timestep], device=device)
            noise_t = th.randn_like(x_t)
            if timestep in target_set:
                states[timestep] = x_t.detach().clone()
            out = diffusion._p_sample_from_mask_state(
                model,
                x_t,
                clean_input.detach(),
                t,
                clip_denoised=args.clip_denoised,
                model_kwargs={},
                sample_noise=noise_t,
            )
            x_t = out["sample"].detach()

    sample_jacobians = []
    for label, timestep in zip(labels, timesteps):
        print(f"  Computing epsilon Jacobian {label} / t={timestep}", flush=True)
        t = th.tensor([timestep], device=device)
        x_leaf = states[timestep].detach().clone().requires_grad_(True)
        model_input = th.cat((clean_input.detach(), x_leaf), dim=1).float()
        out = diffusion.p_mean_variance(
            model,
            model_input,
            clean_input.detach(),
            t,
            clip_denoised=args.clip_denoised,
            model_kwargs={},
        )
        eps_pred = out["epsilon"]
        J_eps = local_patch_jacobian(
            eps_pred[0, 0, patch_y : patch_y + patch_size, patch_x : patch_x + patch_size],
            x_leaf,
            patch_y,
            patch_x,
            patch_size,
        )
        sample_jacobians.append(J_eps.detach().cpu())
        if th.cuda.is_available():
            th.cuda.empty_cache()

    return th.stack(sample_jacobians, dim=0)


def main() -> None:
    args = make_parser().parse_args()
    args.in_ch = 4
    set_seed(args.seed)
    dist_util.setup_dist(args)
    device = dist_util.dev()

    dataset = build_isic_dataset(args.data_dir, args.image_size)
    total = len(dataset)
    start_index = max(0, int(args.start_index))
    requested = int(args.num_samples)
    end_index = total if requested <= 0 else min(total, start_index + requested)
    if start_index >= end_index:
        raise ValueError(f"No samples selected: start_index={start_index}, end_index={end_index}.")

    model, diffusion = create_model_and_diffusion(
        **args_to_dict(args, model_and_diffusion_defaults().keys())
    )
    load_checkpoint(model, args.model_path)
    model.to(device).eval()
    if args.use_fp16:
        model.convert_to_fp16()
    for module in model.modules():
        if hasattr(module, "use_checkpoint"):
            module.use_checkpoint = False

    step = int(args.diffusion_steps)
    fracs = [float(x) for x in str(args.timestep_fracs).split(",") if x.strip()]
    timesteps = [min(step - 1, max(0, int(round(f * step)))) for f in fracs]
    labels = [f"{f:.1f}T" for f in fracs]
    patch_size = int(args.patch_size)
    patch_y = int(args.patch_y)
    patch_x = int(args.patch_x)
    patch_dim = patch_size * patch_size
    eye = th.eye(patch_dim)

    theory_scalars = []
    J_theory = []
    for timestep in timesteps:
        s_t = float(th.as_tensor(diffusion.sqrt_one_minus_alphas_cumprod[timestep]).item())
        scalar = 1.0 / max(s_t, 1e-12)
        theory_scalars.append(scalar)
        J_theory.append((scalar * eye).numpy())
    J_theory_arr = np.stack(J_theory)

    out_dir = (
        Path(args.out_dir)
        / f"full_test_{start_index}_{end_index - 1}_patch{patch_size}_y{patch_y}_x{patch_x}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    per_sample_path = out_dir / "per_sample_stats.jsonl"

    J_sum = None
    sample_stats = []
    processed = 0

    with per_sample_path.open("w", encoding="utf-8") as stats_file:
        for sample_index in range(start_index, end_index):
            clean_input, path = dataset[sample_index]
            clean_input = clean_input.unsqueeze(0).to(device)
            print(
                f"[sample {sample_index + 1}/{total}] {Path(str(path)).name}",
                flush=True,
            )
            J_sample = compute_sample_jacobians(
                args,
                model,
                diffusion,
                clean_input,
                device,
                timesteps,
                labels,
                patch_y,
                patch_x,
                patch_size,
            )
            if J_sum is None:
                J_sum = th.zeros_like(J_sample)
            J_sum += J_sample
            processed += 1

            row = {
                "sample_index": int(sample_index),
                "sample": str(path),
                "stats": [],
            }
            for i, (label, timestep) in enumerate(zip(labels, timesteps)):
                J_ref = th.from_numpy(J_theory_arr[i]).to(J_sample.dtype)
                residual = J_sample[i] - J_ref
                diag = th.diag(J_sample[i])
                off = J_sample[i][~th.eye(patch_dim).bool()]
                row["stats"].append(
                    {
                        "label": label,
                        "timestep": int(timestep),
                        "theory_scalar_1_over_s_t": float(theory_scalars[i]),
                        "actual_diag_mean": float(diag.mean()),
                        "actual_diag_abs_mean": float(diag.abs().mean()),
                        "actual_offdiag_abs_mean": float(off.abs().mean()),
                        "residual_abs_mean": float(residual.abs().mean()),
                        "residual_max_abs": float(residual.abs().max()),
                        "fro_rel_to_theory": float(th.linalg.norm(residual) / th.linalg.norm(J_ref)),
                    }
                )
            stats_file.write(json.dumps(row, ensure_ascii=False) + "\n")
            stats_file.flush()
            sample_stats.append(row)

    if processed == 0 or J_sum is None:
        raise RuntimeError("No samples were processed.")

    J_actual_arr = (J_sum / processed).numpy()
    residual_arr = J_actual_arr - J_theory_arr
    save_3x10(out_dir, labels, timesteps, J_actual_arr, J_theory_arr, theory_scalars)

    mean_stats = []
    for i, (label, timestep) in enumerate(zip(labels, timesteps)):
        actual = th.from_numpy(J_actual_arr[i])
        theory = th.from_numpy(J_theory_arr[i])
        residual = actual - theory
        diag = th.diag(actual)
        off = actual[~th.eye(patch_dim).bool()]
        mean_stats.append(
            {
                "label": label,
                "timestep": int(timestep),
                "theory_scalar_1_over_s_t": float(theory_scalars[i]),
                "mean_actual_diag_mean": float(diag.mean()),
                "mean_actual_diag_abs_mean": float(diag.abs().mean()),
                "mean_actual_offdiag_abs_mean": float(off.abs().mean()),
                "mean_residual_abs_mean": float(residual.abs().mean()),
                "mean_residual_max_abs": float(residual.abs().max()),
                "mean_fro_rel_to_theory": float(th.linalg.norm(residual) / th.linalg.norm(theory)),
            }
        )

    np.savez(
        out_dir / "epsilon_mean_actual_theory_residual_matrices_full_test.npz",
        J_actual_mean=J_actual_arr,
        J_theory=J_theory_arr,
        J_residual_mean=residual_arr,
        theory_scalars=np.array(theory_scalars),
        timesteps=np.array(timesteps),
        fracs=np.array(fracs),
        processed=np.array([processed]),
    )
    summary = {
        "figure": str(out_dir / "epsilon_mean_actual_theory_residual_3x10_full_test.png"),
        "dataset_count": int(total),
        "processed_count": int(processed),
        "start_index": int(start_index),
        "end_index_exclusive": int(end_index),
        "patch": [patch_y, patch_x, patch_size],
        "theory": "d epsilon_theta / d x_t ~= (1 / s_t) I, s_t=sqrt(1-alpha_bar_t)",
        "mean_stats": mean_stats,
        "per_sample_stats": str(per_sample_path),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
