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
            out_dir="./outputs/epsilon_001_and_xtm1_jacobians_3x11_full_test",
            previous_epsilon_npz=(
                "./outputs/epsilon_jacobian_vs_st_identity_3x10_full_test/"
                "full_test_0_378_patch8_y124_x124/"
                "epsilon_mean_actual_theory_residual_matrices_full_test.npz"
            ),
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
            timestep_fracs="0.01,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0",
        )
    )
    parser = argparse.ArgumentParser(
        description=(
            "Full-test 3x11 plots: add 0.01T epsilon Jacobian to prior 3x10 "
            "result, and compute d x_{t-1} / d x_t vs kappa_t I."
        )
    )
    add_dict_to_argparser(parser, defaults)
    return parser


def format_label(frac: float) -> str:
    return f"{frac:g}T" if frac < 0.1 else f"{frac:.1f}T"


def save_3xn(
    out_dir: Path,
    filename: str,
    labels: list[str],
    timesteps: list[int],
    J_actual: np.ndarray,
    J_theory: np.ndarray,
    theory_scalars: list[float],
    actual_title: str,
    actual_ylabel: str,
    theory_title_template: str,
    suptitle: str,
) -> None:
    residuals = J_actual - J_theory
    fig, axes = plt.subplots(3, len(labels), figsize=(4.5 * len(labels), 13), constrained_layout=True)

    for i, (label, timestep, actual, theory, scalar, residual) in enumerate(
        zip(labels, timesteps, J_actual, J_theory, theory_scalars, residuals)
    ):
        main_vmax = max(
            float(np.percentile(np.abs(actual), 99)),
            float(np.percentile(np.abs(theory), 99)),
            1e-8,
        )
        residual_vmax = max(float(np.percentile(np.abs(residual), 99)), 1e-8)

        axes[0, i].imshow(
            actual,
            cmap="coolwarm",
            vmin=-main_vmax,
            vmax=main_vmax,
            interpolation="nearest",
        )
        axes[0, i].set_title(f"{label} t={timestep}\n{actual_title}")

        im1 = axes[1, i].imshow(
            theory,
            cmap="coolwarm",
            vmin=-main_vmax,
            vmax=main_vmax,
            interpolation="nearest",
        )
        axes[1, i].set_title("theory\n" + theory_title_template.format(scalar=scalar))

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
                axes[row, i].set_ylabel(actual_ylabel)

    fig.suptitle(suptitle, fontsize=18)
    fig.savefig(out_dir / filename, dpi=180)
    plt.close(fig)


def kappa_scalar(diffusion, timestep: int) -> float:
    beta_t = float(np.asarray(diffusion.betas)[timestep])
    alpha_t = 1.0 - beta_t
    alpha_bar_t = float(np.asarray(diffusion.alphas_cumprod)[timestep])
    alpha_bar_prev = float(np.asarray(diffusion.alphas_cumprod_prev)[timestep])
    return (alpha_t**0.5) * (1.0 - alpha_bar_prev) / (1.0 - alpha_bar_t)


def compute_sample_jacobians(
    args,
    model,
    diffusion,
    clean_input,
    device,
    timesteps,
    eps_timestep,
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

    xprev_jacobians = []
    eps_001_jacobian = None
    for timestep in timesteps:
        print(f"  Computing x_tm1 Jacobian t={timestep}", flush=True)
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

        if timestep == eps_timestep:
            print(f"  Computing epsilon Jacobian t={timestep}", flush=True)
            eps_001_jacobian = local_patch_jacobian(
                out["epsilon"][0, 0, patch_y : patch_y + patch_size, patch_x : patch_x + patch_size],
                x_leaf,
                patch_y,
                patch_x,
                patch_size,
            )

        # For this fixed-variance sampler, the stochastic term is independent of x_t.
        # Therefore d x_{t-1} / d x_t equals d mean_theta / d x_t.
        J_xprev = local_patch_jacobian(
            out["mean"][0, 0, patch_y : patch_y + patch_size, patch_x : patch_x + patch_size],
            x_leaf,
            patch_y,
            patch_x,
            patch_size,
        )
        xprev_jacobians.append(J_xprev.detach().cpu())
        if th.cuda.is_available():
            th.cuda.empty_cache()

    if eps_001_jacobian is None:
        raise RuntimeError(f"eps_timestep={eps_timestep} was not in timesteps={timesteps}.")
    return eps_001_jacobian.detach().cpu(), th.stack(xprev_jacobians, dim=0)


def summarize_matrix(label, timestep, theory_scalar_name, theory_scalar, actual, theory, patch_dim):
    residual = actual - theory
    diag = th.diag(actual)
    off = actual[~th.eye(patch_dim, dtype=th.bool)]
    return {
        "label": label,
        "timestep": int(timestep),
        theory_scalar_name: float(theory_scalar),
        "mean_actual_diag_mean": float(diag.mean()),
        "mean_actual_diag_abs_mean": float(diag.abs().mean()),
        "mean_actual_offdiag_abs_mean": float(off.abs().mean()),
        "mean_residual_abs_mean": float(residual.abs().mean()),
        "mean_residual_max_abs": float(residual.abs().max()),
        "mean_fro_rel_to_theory": float(th.linalg.norm(residual) / th.linalg.norm(theory)),
    }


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
    labels = [format_label(f) for f in fracs]
    eps_timestep = timesteps[0]
    patch_size = int(args.patch_size)
    patch_y = int(args.patch_y)
    patch_x = int(args.patch_x)
    patch_dim = patch_size * patch_size
    eye = th.eye(patch_dim)

    eps_001_s_t = float(th.as_tensor(diffusion.sqrt_one_minus_alphas_cumprod[eps_timestep]).item())
    eps_001_scalar = 1.0 / max(eps_001_s_t, 1e-12)
    eps_001_theory = (eps_001_scalar * eye).numpy()

    xprev_scalars = [kappa_scalar(diffusion, timestep) for timestep in timesteps]
    xprev_theory = np.stack([(scalar * eye).numpy() for scalar in xprev_scalars])

    out_dir = (
        Path(args.out_dir)
        / f"full_test_{start_index}_{end_index - 1}_patch{patch_size}_y{patch_y}_x{patch_x}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    per_sample_path = out_dir / "per_sample_stats.jsonl"

    eps_001_sum = None
    xprev_sum = None
    processed = 0

    with per_sample_path.open("w", encoding="utf-8") as stats_file:
        for sample_index in range(start_index, end_index):
            clean_input, path = dataset[sample_index]
            clean_input = clean_input.unsqueeze(0).to(device)
            print(f"[sample {sample_index + 1}/{total}] {Path(str(path)).name}", flush=True)
            J_eps_001, J_xprev = compute_sample_jacobians(
                args,
                model,
                diffusion,
                clean_input,
                device,
                timesteps,
                eps_timestep,
                patch_y,
                patch_x,
                patch_size,
            )
            if eps_001_sum is None:
                eps_001_sum = th.zeros_like(J_eps_001)
                xprev_sum = th.zeros_like(J_xprev)
            eps_001_sum += J_eps_001
            xprev_sum += J_xprev
            processed += 1

            row = {
                "sample_index": int(sample_index),
                "sample": str(path),
                "epsilon_001_diag_mean": float(th.diag(J_eps_001).mean()),
                "xprev_diag_means": [
                    float(th.diag(J_xprev[i]).mean()) for i in range(len(timesteps))
                ],
            }
            stats_file.write(json.dumps(row, ensure_ascii=False) + "\n")
            stats_file.flush()

    if processed == 0 or eps_001_sum is None or xprev_sum is None:
        raise RuntimeError("No samples were processed.")

    eps_001_actual = (eps_001_sum / processed).numpy()
    xprev_actual = (xprev_sum / processed).numpy()

    previous = np.load(args.previous_epsilon_npz)
    previous_actual = previous["J_actual_mean"]
    previous_theory = previous["J_theory"]
    previous_scalars = previous["theory_scalars"]
    previous_timesteps = previous["timesteps"]
    previous_fracs = previous["fracs"]
    previous_labels = [format_label(float(f)) for f in previous_fracs]

    epsilon_actual_3x11 = np.concatenate([eps_001_actual[None, ...], previous_actual], axis=0)
    epsilon_theory_3x11 = np.concatenate([eps_001_theory[None, ...], previous_theory], axis=0)
    epsilon_scalars_3x11 = [eps_001_scalar] + [float(x) for x in previous_scalars]
    epsilon_timesteps_3x11 = [int(eps_timestep)] + [int(x) for x in previous_timesteps]
    epsilon_labels_3x11 = [labels[0]] + previous_labels
    epsilon_fracs_3x11 = np.concatenate([[fracs[0]], previous_fracs])

    save_3xn(
        out_dir,
        "epsilon_mean_actual_theory_residual_3x11_full_test.png",
        epsilon_labels_3x11,
        epsilon_timesteps_3x11,
        epsilon_actual_3x11,
        epsilon_theory_3x11,
        epsilon_scalars_3x11,
        "mean actual d eps / d x_t",
        "epsilon patch pixel",
        r"$\frac{{1}}{{s_t}}I={scalar:.4g}I$",
        r"Full-test mean predicted epsilon Jacobian vs $\frac{1}{s_t}I$ and residual",
    )

    save_3xn(
        out_dir,
        "xtm1_mean_actual_theory_residual_3x11_full_test.png",
        labels,
        timesteps,
        xprev_actual,
        xprev_theory,
        xprev_scalars,
        r"mean actual d $x_{t-1}$ / d $x_t$",
        r"$x_{t-1}$ patch pixel",
        r"$\kappa_t I={scalar:.4g}I$",
        r"Full-test mean $x_{t-1}$ Jacobian vs $\kappa_t I$ and residual",
    )

    np.savez(
        out_dir / "epsilon_mean_actual_theory_residual_matrices_3x11_full_test.npz",
        J_actual_mean=epsilon_actual_3x11,
        J_theory=epsilon_theory_3x11,
        J_residual_mean=epsilon_actual_3x11 - epsilon_theory_3x11,
        theory_scalars=np.array(epsilon_scalars_3x11),
        timesteps=np.array(epsilon_timesteps_3x11),
        fracs=epsilon_fracs_3x11,
        processed=np.array([processed]),
    )
    np.savez(
        out_dir / "xtm1_mean_actual_theory_residual_matrices_3x11_full_test.npz",
        J_actual_mean=xprev_actual,
        J_theory=xprev_theory,
        J_residual_mean=xprev_actual - xprev_theory,
        theory_scalars=np.array(xprev_scalars),
        timesteps=np.array(timesteps),
        fracs=np.array(fracs),
        processed=np.array([processed]),
    )

    epsilon_mean_stats = [
        summarize_matrix(
            label,
            timestep,
            "theory_scalar_1_over_s_t",
            scalar,
            th.from_numpy(actual),
            th.from_numpy(theory),
            patch_dim,
        )
        for label, timestep, scalar, actual, theory in zip(
            epsilon_labels_3x11,
            epsilon_timesteps_3x11,
            epsilon_scalars_3x11,
            epsilon_actual_3x11,
            epsilon_theory_3x11,
        )
    ]
    xprev_mean_stats = [
        summarize_matrix(
            label,
            timestep,
            "kappa_t",
            scalar,
            th.from_numpy(actual),
            th.from_numpy(theory),
            patch_dim,
        )
        for label, timestep, scalar, actual, theory in zip(
            labels,
            timesteps,
            xprev_scalars,
            xprev_actual,
            xprev_theory,
        )
    ]

    summary = {
        "dataset_count": int(total),
        "processed_count": int(processed),
        "start_index": int(start_index),
        "end_index_exclusive": int(end_index),
        "patch": [patch_y, patch_x, patch_size],
        "epsilon_figure": str(out_dir / "epsilon_mean_actual_theory_residual_3x11_full_test.png"),
        "xtm1_figure": str(out_dir / "xtm1_mean_actual_theory_residual_3x11_full_test.png"),
        "epsilon_theory": "d epsilon_theta / d x_t ~= (1 / s_t) I, s_t=sqrt(1-alpha_bar_t)",
        "xtm1_theory": (
            "d x_{t-1} / d x_t equals d mu_theta / d x_t for fixed-variance sampling, "
            "and is compared against kappa_t I, "
            "kappa_t=sqrt(alpha_t)*(1-alpha_bar_{t-1})/(1-alpha_bar_t)"
        ),
        "epsilon_mean_stats": epsilon_mean_stats,
        "xtm1_mean_stats": xprev_mean_stats,
        "per_sample_stats": str(per_sample_path),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
