"""
Gaussian diffusion utilities with an E2GA pathwise-gradient sampler.

This file started out as a PyTorch port of Ho et al.'s diffusion models:
https://github.com/hojonathanho/diffusion/blob/1e0dceb3b3495bbe19116a5e1b3596cd0706c543/diffusion_tf/diffusion_utils_2.py

The public version keeps the original DDPM/DDIM utilities and adds a cleaned
E2GA-specific sampler for ISIC conditional diffusion segmentation attacks.
"""
from torch.autograd import Variable
import enum
import torch.nn.functional as F
from torchvision.utils import save_image
import torch
import math
import os
# from visdom import Visdom
# viz = Visdom(port=8850)
import numpy as np
import torch as th
import torch.nn as nn
from .train_util import visualize
from .nn import mean_flat
from .losses import normal_kl, discretized_gaussian_log_likelihood
from scipy import ndimage
from torchvision import transforms
from .utils import staple, dice_score, norm
import torchvision.utils as vutils
from .dpm_solver import NoiseScheduleVP, model_wrapper, DPM_Solver
import string
import random

def standardize(img):
    mean = th.mean(img)
    std = th.std(img)
    img = (img - mean) / std
    return img


def get_named_beta_schedule(schedule_name, num_diffusion_timesteps):
    """
    Get a pre-defined beta schedule for the given name.
    The beta schedule library consists of beta schedules which remain similar
    in the limit of num_diffusion_timesteps.
    Beta schedules may be added, but should not be removed or changed once
    they are committed to maintain backwards compatibility.
    """
    if schedule_name == "linear":
        # Linear schedule from Ho et al, extended to work for any number of
        # diffusion steps.
        scale = 1000 / num_diffusion_timesteps
        beta_start = scale * 0.0001
        beta_end = scale * 0.02
        return np.linspace(
            beta_start, beta_end, num_diffusion_timesteps, dtype=np.float64
        )
    elif schedule_name == "cosine":
        return betas_for_alpha_bar(
            num_diffusion_timesteps,
            lambda t: math.cos((t + 0.008) / 1.008 * math.pi / 2) ** 2,
        )
    else:
        raise NotImplementedError(f"unknown beta schedule: {schedule_name}")


def betas_for_alpha_bar(num_diffusion_timesteps, alpha_bar, max_beta=0.999):
    """
    Create a beta schedule that discretizes the given alpha_t_bar function,
    which defines the cumulative product of (1-beta) over time from t = [0,1].
    :param num_diffusion_timesteps: the number of betas to produce.
    :param alpha_bar: a lambda that takes an argument t from 0 to 1 and
                      produces the cumulative product of (1-beta) up to that
                      part of the diffusion process.
    :param max_beta: the maximum beta to use; use values lower than 1 to
                     prevent singularities.
    """
    betas = []
    for i in range(num_diffusion_timesteps):
        t1 = i / num_diffusion_timesteps
        t2 = (i + 1) / num_diffusion_timesteps
        betas.append(min(1 - alpha_bar(t2) / alpha_bar(t1), max_beta))
    return np.array(betas)


class ModelMeanType(enum.Enum):
    """
    Which type of output the model predicts.
    """

    PREVIOUS_X = enum.auto()  # the model predicts x_{t-1}
    START_X = enum.auto()  # the model predicts x_0
    EPSILON = enum.auto()  # the model predicts epsilon


class ModelVarType(enum.Enum):
    """
    What is used as the model's output variance.
    The LEARNED_RANGE option has been added to allow the model to predict
    values between FIXED_SMALL and FIXED_LARGE, making its job easier.
    """

    LEARNED = enum.auto()
    FIXED_SMALL = enum.auto()
    FIXED_LARGE = enum.auto()
    LEARNED_RANGE = enum.auto()


class LossType(enum.Enum):
    MSE = enum.auto()  # use raw MSE loss (and KL when learning variances)
    RESCALED_MSE = (
        enum.auto()
    )  # use raw MSE loss (with RESCALED_KL when learning variances)
    KL = enum.auto()  # use the variational lower-bound
    RESCALED_KL = enum.auto()  # like KL, but rescale to estimate the full VLB
    BCE_DICE = enum.auto()

    def is_vb(self):
        return self == LossType.KL or self == LossType.RESCALED_KL


class GaussianDiffusion:
    """
    Utilities for training and sampling diffusion models.
    Ported directly from here, and then adapted over time to further experimentation.
    https://github.com/hojonathanho/diffusion/blob/1e0dceb3b3495bbe19116a5e1b3596cd0706c543/diffusion_tf/diffusion_utils_2.py#L42
    :param betas: a 1-D numpy array of betas for each diffusion timestep,
                  starting at T and going to 1.
    :param model_mean_type: a ModelMeanType determining what the model outputs.
    :param model_var_type: a ModelVarType determining how variance is output.
    :param loss_type: a LossType determining the loss function to use.
    :param rescale_timesteps: if True, pass floating point timesteps into the
                              model so that they are always scaled like in the
                              original paper (0 to 1000).
    """

    def __init__(
        self,
        *,
        betas,
        model_mean_type,
        model_var_type,
        loss_type,
        dpm_solver,
        rescale_timesteps=False,
    ):
        self.model_mean_type = model_mean_type
        self.model_var_type = model_var_type
        self.loss_type = loss_type
        self.rescale_timesteps = rescale_timesteps
        self.dpm_solver = dpm_solver

        # Use float64 for accuracy.
        betas = np.array(betas, dtype=np.float64)
        self.betas = betas
        assert len(betas.shape) == 1, "betas must be 1-D"
        assert (betas > 0).all() and (betas <= 1).all()

        self.num_timesteps = int(betas.shape[0])

        alphas = 1.0 - betas
        self.alphas_cumprod = np.cumprod(alphas, axis=0)
        self.alphas_cumprod_prev = np.append(1.0, self.alphas_cumprod[:-1])
        self.alphas_cumprod_next = np.append(self.alphas_cumprod[1:], 0.0)
        assert self.alphas_cumprod_prev.shape == (self.num_timesteps,)

        # calculations for diffusion q(x_t | x_{t-1}) and others
        self.sqrt_alphas_cumprod = np.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = np.sqrt(1.0 - self.alphas_cumprod)
        self.log_one_minus_alphas_cumprod = np.log(1.0 - self.alphas_cumprod)
        self.sqrt_recip_alphas_cumprod = np.sqrt(1.0 / self.alphas_cumprod)
        self.sqrt_recipm1_alphas_cumprod = np.sqrt(1.0 / self.alphas_cumprod - 1)

        # calculations for posterior q(x_{t-1} | x_t, x_0)
        self.posterior_variance = (
            betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        )
        # log calculation clipped because the posterior variance is 0 at the
        # beginning of the diffusion chain.
        self.posterior_log_variance_clipped = np.log(
            np.append(self.posterior_variance[1], self.posterior_variance[1:])
        )
        self.posterior_mean_coef1 = (
            betas * np.sqrt(self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        )
        self.posterior_mean_coef2 = (
            (1.0 - self.alphas_cumprod_prev)
            * np.sqrt(alphas)
            / (1.0 - self.alphas_cumprod)
        )
        self.coef1 = np.sqrt(1.0 / alphas)
        self.coef2 = betas / (np.sqrt(alphas) * self.sqrt_one_minus_alphas_cumprod)
        self.sigmas = np.sqrt(self.posterior_variance)
        self.coef3 = betas / (1.0 - self.alphas_cumprod)

    def q_mean_variance(self, x_start, t):
        """
        Get the distribution q(x_t | x_0).
        :param x_start: the [N x C x ...] tensor of noiseless inputs.
        :param t: the number of diffusion steps (minus 1). Here, 0 means one step.
        :return: A tuple (mean, variance, log_variance), all of x_start's shape.
        """
        mean = (
            _extract_into_tensor(self.sqrt_alphas_cumprod, t, x_start.shape) * x_start
        )
        variance = _extract_into_tensor(1.0 - self.alphas_cumprod, t, x_start.shape)
        log_variance = _extract_into_tensor(
            self.log_one_minus_alphas_cumprod, t, x_start.shape
        )
        return mean, variance, log_variance

    def q_sample(self, x_start, t, noise=None):
        """
        Diffuse the data for a given number of diffusion steps.
        In other words, sample from q(x_t | x_0).
        :param x_start: the initial data batch.
        :param t: the number of diffusion steps (minus 1). Here, 0 means one step.
        :param noise: if specified, the split-out normal noise.
        :return: A noisy version of x_start.
        """
        if noise is None:
            noise = th.randn_like(x_start)
        assert noise.shape == x_start.shape
        return (
                _extract_into_tensor(self.sqrt_alphas_cumprod, t, x_start.shape) * x_start
                + _extract_into_tensor(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape)
                * noise
        )

    def q_posterior_mean_variance(self, x_start, x_t, t):
        """
        Compute the mean and variance of the diffusion posterior:
            q(x_{t-1} | x_t, x_0)
        """
        assert x_start.shape == x_t.shape
        posterior_mean = (
            _extract_into_tensor(self.posterior_mean_coef1, t, x_t.shape) * x_start
            + _extract_into_tensor(self.posterior_mean_coef2, t, x_t.shape) * x_t
        )
        posterior_variance = _extract_into_tensor(self.posterior_variance, t, x_t.shape)
        posterior_log_variance_clipped = _extract_into_tensor(
            self.posterior_log_variance_clipped, t, x_t.shape
        )
        assert (
            posterior_mean.shape[0]
            == posterior_variance.shape[0]
            == posterior_log_variance_clipped.shape[0]
            == x_start.shape[0]
        )
        return posterior_mean, posterior_variance, posterior_log_variance_clipped


    def p_mean_variance(
        self, model, x, I_0, t, clip_denoised=True, denoised_fn=None, model_kwargs=None
    ):
        """
        Apply the model to get p(x_{t-1} | x_t), as well as a prediction of
        the initial x, x_0.
        :param model: the model, which takes a signal and a batch of timesteps
                      as input.
        :param x: the [N x C x ...] tensor at time t.
        :param t: a 1-D Tensor of timesteps.
        :param clip_denoised: if True, clip the denoised signal into [-1, 1].
        :param denoised_fn: if not None, a function which applies to the
            x_start prediction before it is used to sample. Applies before
            clip_denoised.
        :param model_kwargs: if not None, a dict of extra keyword arguments to
            pass to the model. This can be used for conditioning.
        :return: a dict with the following keys:
                 - 'mean': the model mean output.
                 - 'variance': the model variance output.
                 - 'log_variance': the log of 'variance'.
                 - 'pred_xstart': the prediction for x_0.
        """
        if model_kwargs is None:
            model_kwargs = {}
        B, C = x.shape[:2]
        C=1
        cal = 0
        assert t.shape == (B,)
        x_t = x[:,-1:,...].detach().clone()
        x_detach = torch.cat((I_0.to(x_t.device), x_t), dim=1)
        try:
            # use_reentrant=False is compatible with torch.autograd.grad, which is
            # needed by the diagonal-probe adjoint pass. Older PyTorch versions may
            # not support this keyword, so we fall back to the original call.
            model_output = torch.utils.checkpoint.checkpoint(
                model, x, self._scale_timesteps(t), use_reentrant=False, **model_kwargs
            )
        except TypeError:
            model_output = torch.utils.checkpoint.checkpoint(
                model, x, self._scale_timesteps(t), **model_kwargs
            )
        #model_output1 = model(x_detach, self._scale_timesteps(t), **model_kwargs)

        if isinstance(model_output, tuple):
            model_output, cal = model_output
            #model_output1, cal1 = model_output1
        x=x[:,-1:,...]  #loss is only calculated on the last channel, not on the input brain MR image
        if self.model_var_type in [ModelVarType.LEARNED, ModelVarType.LEARNED_RANGE]:
            assert model_output.shape == (B, C * 2, *x.shape[2:])
            model_output, model_var_values = th.split(model_output, C, dim=1)
            if self.model_var_type == ModelVarType.LEARNED:
                model_log_variance = model_var_values
                model_variance = th.exp(model_log_variance)
            else:
                min_log = _extract_into_tensor(
                    self.posterior_log_variance_clipped, t, x.shape
                )
                max_log = _extract_into_tensor(np.log(self.betas), t, x.shape)
                # The model_var_values is [-1, 1] for [min_var, max_var].
                frac = (model_var_values + 1) / 2
                model_log_variance = frac * max_log + (1 - frac) * min_log
                model_variance = th.exp(model_log_variance)
        else:
            model_output, model_var_values = th.split(model_output, C, dim=1)
            #model_output1, model_var_values1 = th.split(model_output1, C, dim=1)
            model_variance, model_log_variance = {
                # for fixedlarge, we set the initial (log-)variance like so
                # to get a better decoder log likelihood.
                ModelVarType.FIXED_LARGE: (
                    np.append(self.posterior_variance[1], self.betas[1:]),
                    np.log(np.append(self.posterior_variance[1], self.betas[1:])),
                ),
                ModelVarType.FIXED_SMALL: (
                    self.posterior_variance,
                    self.posterior_log_variance_clipped,
                ),
            }[self.model_var_type]
            model_variance = _extract_into_tensor(model_variance, t, x.shape)
            model_log_variance = _extract_into_tensor(model_log_variance, t, x.shape)

        def process_xstart(x):
            if denoised_fn is not None:
                x = denoised_fn(x)
            if clip_denoised:
                return x.clamp(-1, 1)
            return x

        if self.model_mean_type == ModelMeanType.PREVIOUS_X:
            pred_xstart = process_xstart(
                self._predict_xstart_from_xprev(x_t=x, t=t, xprev=model_output)
            )
            model_mean = model_output
        elif self.model_mean_type in [ModelMeanType.START_X, ModelMeanType.EPSILON]:
            if self.model_mean_type == ModelMeanType.START_X:
                pred_xstart = process_xstart(model_output)
            else:

                # loss = model_output1.mean()
                # loss.backward()
                # grad = I_0.grad.clone()
                pred_xstart = process_xstart(
                    self._predict_xstart_from_eps(x_t=x, t=t, eps=model_output)
                )
            model_mean, _, _ = self.q_posterior_mean_variance(
                x_start=pred_xstart, x_t=x, t=t
            )
        else:
            raise NotImplementedError(self.model_mean_type)

        assert (
            model_mean.shape == model_log_variance.shape == pred_xstart.shape == x.shape
        )
        return {
            "mean": model_mean,
            "variance": model_variance,
            "log_variance": model_log_variance,
            "pred_xstart": pred_xstart,
            'cal': cal,
            'grad':None,
            'epsilon':model_output
        }



    def _predict_xstart_from_eps(self, x_t, t, eps):

        assert x_t.shape == eps.shape
        return (
            _extract_into_tensor(self.sqrt_recip_alphas_cumprod, t, x_t.shape) * x_t
            - _extract_into_tensor(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape) * eps
        )

    def _predict_xstart_from_xprev(self, x_t, t, xprev):
        assert x_t.shape == xprev.shape
        return (  # (xprev - coef2*x_t) / coef1
            _extract_into_tensor(1.0 / self.posterior_mean_coef1, t, x_t.shape) * xprev
            - _extract_into_tensor(
                self.posterior_mean_coef2 / self.posterior_mean_coef1, t, x_t.shape
            )
            * x_t
        )

    def _predict_eps_from_xstart(self, x_t, t, pred_xstart):
        return (
            _extract_into_tensor(self.sqrt_recip_alphas_cumprod, t, x_t.shape) * x_t
            - pred_xstart
        ) / _extract_into_tensor(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape)

    def _scale_timesteps(self, t):
        if self.rescale_timesteps:

            return t.float() * (1000.0 / self.num_timesteps)
        return t

    def condition_mean(self, cond_fn, p_mean_var, x, t, org, model_kwargs=None):
        """
        Compute the mean for the previous step, given a function cond_fn that
        computes the gradient of a conditional log probability with respect to
        x. In particular, cond_fn computes grad(log(p(y|x))), and we want to
        condition on y.
        This uses the conditioning strategy from Sohl-Dickstein et al. (2015).
        """
        a, gradient = cond_fn(x, self._scale_timesteps(t),org,  **model_kwargs)


        new_mean = (
            p_mean_var["mean"].float() + p_mean_var["variance"] * gradient.float()
        )
        return a, new_mean

    def condition_score(self, cond_fn, p_mean_var, x, t,  model_kwargs=None):
        """
        Compute what the p_mean_variance output would have been, should the
        model's score function be conditioned by cond_fn.
        See condition_mean() for details on cond_fn.
        Unlike condition_mean(), this instead uses the conditioning strategy
        from Song et al (2020).
        """
        alpha_bar = _extract_into_tensor(self.alphas_cumprod, t, x.shape)

        eps = self._predict_eps_from_xstart(x, t, p_mean_var["pred_xstart"])

        eps = eps.detach() - (1 - alpha_bar).sqrt() *p_mean_var["update"]*0

        out = p_mean_var.copy()
        out["pred_xstart"] = self._predict_xstart_from_eps(x.detach(), t.detach(), eps)
        out["mean"], _, _ = self.q_posterior_mean_variance(
            x_start=out["pred_xstart"], x_t=x, t=t
        )
        return out, eps


    def sample_known(self, img, batch_size = 1):
        image_size = self.image_size
        channels = self.channels
        return self.p_sample_loop_known(model,(batch_size, channels, image_size, image_size), img)

    def p_sample(
        self,
        model,
        x,
        x0_in_xt,
        I_0,
        t,
        clip_denoised=True,
        denoised_fn=None,
        model_kwargs=None,
        sample_noise=None,
    ):
        """
        Sample x_{t-1} from the model at the given timestep.
        :param model: the model to sample from.
        :param x: the current tensor at x_{t-1}.
        :param t: the value of t, starting at 0 for the first diffusion step.
        :param clip_denoised: if True, clip the x_start prediction to [-1, 1].
        :param denoised_fn: if not None, a function which applies to the
            x_start prediction before it is used to sample.
        :param cond_fn: if not None, this is a gradient function that acts
                        similarly to the model.
        :param model_kwargs: if not None, a dict of extra keyword arguments to
            pass to the model. This can be used for conditioning.
        :return: a dict containing the following keys:
                 - 'sample': a random sample from the model.
                 - 'pred_xstart': a prediction of x_0.
        """
        out = self.p_mean_variance(
            model,
            x,
            I_0,
            t,
            clip_denoised=clip_denoised,
            denoised_fn=denoised_fn,
            model_kwargs=model_kwargs,
        )
        if sample_noise is None:
            noise = th.randn_like(x[:, -1:, ...])
        else:
            noise = sample_noise.to(device=x.device, dtype=x.dtype)
        nonzero_mask = (
            (t != 0).float().view(-1, *([1] * (len(x.shape) - 1)))
        )
        sample = out["mean"] + nonzero_mask * th.exp(0.5 * out["log_variance"]) * noise

        return {"sample": sample, "pred_xstart": out["pred_xstart"], "cal": out["cal"]}

    def p_sample_loop(
        self,
        model,
        shape,
        noise=None,
        clip_denoised=True,
        denoised_fn=None,
        cond_fn=None,
        model_kwargs=None,
        device=None,
        progress=False,

    ):
        """
        Generate samples from the model.
        :param model: the model module.
        :param shape: the shape of the samples, (N, C, H, W).
        :param noise: if specified, the noise from the encoder to sample.
                      Should be of the same shape as `shape`.
        :param clip_denoised: if True, clip x_start predictions to [-1, 1].
        :param denoised_fn: if not None, a function which applies to the
            x_start prediction before it is used to sample.
        :param cond_fn: if not None, this is a gradient function that acts
                        similarly to the model.
        :param model_kwargs: if not None, a dict of extra keyword arguments to
            pass to the model. This can be used for conditioning.
        :param device: if specified, the device to create the samples on.
                       If not specified, use a model parameter's device.
        :param progress: if True, show a tqdm progress bar.
        :return: a non-differentiable batch of samples.
        """
        final = None
        for sample in self.p_sample_loop_progressive(
            model,
            shape,
            noise=noise,
            clip_denoised=clip_denoised,
            denoised_fn=denoised_fn,
            cond_fn=cond_fn,
            model_kwargs=model_kwargs,
            device=device,
            progress=progress,
        ):
            final = sample
        return final["sample"]



    def _p_sample_from_mask_state(
        self,
        model,
        x_t,
        I_0,
        t,
        clip_denoised=True,
        denoised_fn=None,
        model_kwargs=None,
        sample_noise=None,
    ):
        """One local reverse transition: x_t -> x_{t-1} with condition I_0."""
        if model_kwargs is None:
            model_kwargs = {}
        model_input = torch.cat((I_0, x_t), dim=1).float()
        x0_in_xt = th.zeros_like(I_0)
        return self.p_sample(
            model,
            model_input,
            x0_in_xt,
            I_0,
            t,
            clip_denoised=clip_denoised,
            denoised_fn=denoised_fn,
            model_kwargs=model_kwargs,
            sample_noise=sample_noise,
        )

    @torch.no_grad()
    def _estimate_transition_gain_fd(
        self,
        model,
        x_t,
        I_0,
        t,
        clip_denoised=True,
        denoised_fn=None,
        model_kwargs=None,
        sample_noise=None,
        num_probe=1,
        delta=1e-3,
        clamp=None,
        mode="ones",
    ):
        """Estimate a local transition gain for x_t -> x_{t-1}.

        This function supports three low-memory approximations for propagating
        the adjoint variable lambda through the reverse transition

            x_{t-1} = Phi_t(x_t, I_0).

        mode == "identity":
            return ones_like(x_t), corresponding to d Phi_t / d x_t ~= I.

        mode == "ones" or "fd_gain":
            return (Phi_t(x_t + delta * 1, I_0)
                    - Phi_t(x_t - delta * 1, I_0)) / (2 delta).
            This is a deterministic finite-difference transition gain. It is
            not diag(J); it is J * 1, used as an elementwise gain.

        mode == "rademacher" or "diag_probe":
            return mean_m r_m * (Phi_t(x_t + delta r_m, I_0)
                                 - Phi_t(x_t - delta r_m, I_0)) / (2 delta).
            This is a Hutchinson/Rademacher estimator of diag(J).

        mode == "scalar_i" or "theory_scalar":
            return (rho_t + eta_t / sigma_t) * ones_like(x_t), where the
            coefficients are derived from the epsilon-parameterized DDPM
            posterior mean.  For ModelMeanType.EPSILON this scalar is
            algebraically equal to posterior_mean_coef2[t], but we compute it
            from rho_t, eta_t, and sigma_t for clarity.
        """
        if model_kwargs is None:
            model_kwargs = {}

        mode = str(mode).lower()
        if mode in ["identity", "i", "unit"]:
            return torch.ones_like(x_t).detach()

        if mode in ["scalar_i", "scalar", "theory_scalar", "rho_eta_sigma", "rho_eta"]:
            if self.model_mean_type != ModelMeanType.EPSILON:
                raise NotImplementedError(
                    "scalar_i mode currently assumes ModelMeanType.EPSILON, "
                    f"but got {self.model_mean_type}."
                )
            # For epsilon-parameterized DDPM sampling,
            #   x_{t-1} = rho_t x_t + eta_t eps_theta(x_t, I_0, t) + zeta_t,
            # where
            #   rho_t = posterior_coef1[t] * sqrt_recip_alphas_cumprod[t]
            #           + posterior_coef2[t],
            #   eta_t = - posterior_coef1[t] * sqrt_recipm1_alphas_cumprod[t],
            #   sigma_t = sqrt_one_minus_alphas_cumprod[t].
            # The theorem-motivated scalar gain is rho_t + eta_t / sigma_t.
            posterior_coef1 = _extract_into_tensor(
                self.posterior_mean_coef1, t, x_t.shape
            )
            posterior_coef2 = _extract_into_tensor(
                self.posterior_mean_coef2, t, x_t.shape
            )
            sqrt_recip_alpha_bar = _extract_into_tensor(
                self.sqrt_recip_alphas_cumprod, t, x_t.shape
            )
            sqrt_recipm1_alpha_bar = _extract_into_tensor(
                self.sqrt_recipm1_alphas_cumprod, t, x_t.shape
            )
            sigma_t = _extract_into_tensor(
                self.sqrt_one_minus_alphas_cumprod, t, x_t.shape
            ).clamp_min(1e-12)

            rho_t = posterior_coef1 * sqrt_recip_alpha_bar + posterior_coef2
            eta_t = -posterior_coef1 * sqrt_recipm1_alpha_bar
            gain = rho_t + eta_t / sigma_t

            # Numerically, gain equals posterior_coef2 for the epsilon model.
            # We keep the theorem form above, and optionally clip extreme values.
            if clamp is not None and float(clamp) > 0:
                gain = gain.clamp(-float(clamp), float(clamp))
            return gain.detach()

        if num_probe <= 0:
            raise ValueError(f"num_probe must be positive, got {num_probe}.")
        if delta <= 0:
            raise ValueError(f"delta must be positive, got {delta}.")

        gain = torch.zeros_like(x_t)
        I_const = I_0.detach()
        x_const = x_t.detach()

        for _ in range(int(num_probe)):
            if mode in ["ones", "one", "fd", "fd_gain", "finite_diff", "finite_difference"]:
                direction = torch.ones_like(x_const)
                multiply_direction = False
            elif mode in ["rademacher", "diag", "diag_probe", "diagonal_probe", "hutchinson"]:
                direction = torch.empty_like(x_const).bernoulli_(0.5).mul_(2.0).sub_(1.0)
                multiply_direction = True
            else:
                raise ValueError(
                    f"Unknown transition gain mode: {mode}. "
                    "Use identity, scalar_i, ones/fd_gain, or rademacher/diag_probe."
                )

            y_pos = self._p_sample_from_mask_state(
                model,
                x_const + delta * direction,
                I_const,
                t,
                clip_denoised=clip_denoised,
                denoised_fn=denoised_fn,
                model_kwargs=model_kwargs,
                sample_noise=sample_noise,
            )["sample"]
            y_neg = self._p_sample_from_mask_state(
                model,
                x_const - delta * direction,
                I_const,
                t,
                clip_denoised=clip_denoised,
                denoised_fn=denoised_fn,
                model_kwargs=model_kwargs,
                sample_noise=sample_noise,
            )["sample"]

            fd = (y_pos - y_neg) / (2.0 * delta)
            if multiply_direction:
                fd = direction * fd
            gain = gain + fd

        gain = gain / float(num_probe)
        if clamp is not None and float(clamp) > 0:
            gain = gain.clamp(-float(clamp), float(clamp))
        return gain.detach()

    # Backward-compatible name used by the older diag_probe branch.
    def _estimate_diag_transition_hutchinson_fd(
        self,
        model,
        x_t,
        I_0,
        t,
        clip_denoised=True,
        denoised_fn=None,
        model_kwargs=None,
        sample_noise=None,
        num_probe=1,
        delta=1e-3,
        clamp=None,
    ):
        return self._estimate_transition_gain_fd(
            model=model,
            x_t=x_t,
            I_0=I_0,
            t=t,
            clip_denoised=clip_denoised,
            denoised_fn=denoised_fn,
            model_kwargs=model_kwargs,
            sample_noise=sample_noise,
            num_probe=num_probe,
            delta=delta,
            clamp=clamp,
            mode="rademacher",
        )

    def _p_sample_loop_known_diag_probe(
        self,
        model,
        shape,
        img,
        I_0,
        step=1000,
        org=None,
        noise=None,
        clip_denoised=True,
        denoised_fn=None,
        cond_fn=None,
        model_kwargs=None,
        device=None,
        progress=False,
        attack_timestep_stride=1,
        normalization_eps=1e-12,
        diag_probe_num=1,
        diag_probe_delta=1e-3,
        diag_probe_clamp=None,
        diag_probe_propagate_all=False,
        diag_probe_normalize_grad=True,
        diag_probe_mode="rademacher",
        attack_target=None,
    ):
        """Low-memory diagonal-Jacobian probing attack gradient.

        First runs the reverse chain without autograd and caches the one-channel
        states x_t and the stochastic noises used by p_sample. Then it walks
        backward from the final output objective and computes

            grad_I += (d Phi_t / d I_0)^T lambda_{t-1},
            lambda_t = d_hat_t * lambda_{t-1},

        where d_hat_t is a local transition-gain approximation.  With
        diag_probe_mode="ones" this uses the deterministic finite difference
        (Phi_t(x_t+delta*1)-Phi_t(x_t-delta*1))/(2*delta); with
        diag_probe_mode="rademacher" it uses the Rademacher diagonal estimator;
        with diag_probe_mode="scalar_i" it uses the theorem-motivated scalar
        gain (rho_t + eta_t / sigma_t) I.
        """
        if model_kwargs is None:
            model_kwargs = {}
        if device is None:
            device = next(model.parameters()).device
        step = int(step)
        attack_timestep_stride = int(attack_timestep_stride)
        if step <= 0:
            raise ValueError(f"step must be positive, but got {step}.")
        if attack_timestep_stride <= 0:
            raise ValueError(
                f"attack_timestep_stride must be positive, got {attack_timestep_stride}."
            )

        img = img.to(device)
        I_0 = I_0.to(device)

        # Use the last channel passed by attack_e2ga.py as the fixed initial
        # noisy mask. If an explicit noise is passed, it overrides that channel.
        if noise is None:
            init_noise = img[:, -1:, ...].detach().clone().to(device)
        else:
            init_noise = noise.detach().clone().to(device)
        x_noisy = torch.cat((img[:, :-1, ...], init_noise), dim=1)

        # 1) No-grad trajectory construction. Cache x_t input to each Phi_t and
        # the stochastic noise used in that same transition.
        x_t = init_noise.detach()
        states = [None] * step
        step_noises = [None] * step
        final = None

        indices = list(range(step))[::-1]
        if progress:
            from tqdm.auto import tqdm
            indices = tqdm(indices)

        with torch.no_grad():
            for timestep in indices:
                t = th.tensor([timestep] * shape[0], device=device)
                states[timestep] = x_t.detach()
                sample_noise_t = th.randn_like(x_t)
                step_noises[timestep] = sample_noise_t.detach()
                out = self._p_sample_from_mask_state(
                    model,
                    x_t,
                    I_0.detach(),
                    t,
                    clip_denoised=clip_denoised,
                    denoised_fn=denoised_fn,
                    model_kwargs=model_kwargs,
                    sample_noise=sample_noise_t,
                )
                x_t = out["sample"].detach()
                final = {"sample": x_t, "pred_xstart": out["pred_xstart"].detach(), "cal": out["cal"]}

        if final is None:
            raise RuntimeError("Reverse diffusion sampling produced no sample.")

        cal = final["cal"]
        sample_last = final["sample"][:, -1:, ...]
        if dice_score(sample_last, cal) < 0.65:
            cal_out = torch.clamp(cal + 0.25 * sample_last, 0, 1)
        else:
            cal_out = torch.clamp(cal * 0.5 + 0.5 * sample_last, 0, 1)

        # The current attack objective is final["sample"].mean(). Therefore
        # lambda for the final output is exactly d mean / d sample.
        lambda_out = torch.ones_like(final["sample"]) / float(final["sample"].numel())
        grad = torch.zeros_like(I_0)
        used_timesteps = 0

        mode = str(diag_probe_mode).lower()
        recip_alpha_modes = [
            "recip_alpha",
            "recip_alpha_x0",
            "random_recip_alpha_x0",
            "random_recip_alpha",
            "stochastic_recip_alpha_x0",
            "single_recip_alpha_x0",
            "random_recip_alpha_x0_neg_x0_mean",
            "random_recip_alpha_neg_x0_mean",
            "stochastic_recip_alpha_x0_neg_x0_mean",
            "single_recip_alpha_x0_neg_x0_mean",
        ]

        if mode in recip_alpha_modes:
            selected_timesteps = list(range(0, step, attack_timestep_stride))
            random_modes = [
                "random_recip_alpha_x0",
                "random_recip_alpha",
                "stochastic_recip_alpha_x0",
                "single_recip_alpha_x0",
                "random_recip_alpha_x0_neg_x0_mean",
                "random_recip_alpha_neg_x0_mean",
                "stochastic_recip_alpha_x0_neg_x0_mean",
                "single_recip_alpha_x0_neg_x0_mean",
            ]
            if mode in random_modes:
                if not selected_timesteps:
                    raise RuntimeError(
                        "No candidate timesteps are available for random_recip_alpha_x0. "
                        "Try setting attack_timestep_stride <= diffusion_steps."
                    )
                random_index = int(torch.randint(
                    low=0,
                    high=len(selected_timesteps),
                    size=(1,),
                    device=device,
                ).item())
                selected_timesteps = [selected_timesteps[random_index]]

            objective_sign = -1.0 if "neg_x0_mean" in mode else 1.0
            base_lambda = objective_sign * lambda_out.detach()
            for timestep in selected_timesteps:
                t = th.tensor([timestep] * shape[0], device=device)
                x_in = states[timestep].detach()
                sample_noise_t = step_noises[timestep]

                recip_a_t = _extract_into_tensor(
                    self.sqrt_recip_alphas_cumprod, t, x_in.shape
                ).detach()
                lambda_t = (recip_a_t * base_lambda).detach()

                I_leaf = I_0.detach().clone().requires_grad_(True)
                x_tm1 = self._p_sample_from_mask_state(
                    model,
                    x_in,
                    I_leaf,
                    t,
                    clip_denoised=clip_denoised,
                    denoised_fn=denoised_fn,
                    model_kwargs=model_kwargs,
                    sample_noise=sample_noise_t,
                )["sample"]
                grad_I_t = torch.autograd.grad(
                    outputs=x_tm1,
                    inputs=I_leaf,
                    grad_outputs=lambda_t,
                    retain_graph=False,
                    create_graph=False,
                    allow_unused=False,
                )[0].detach()

                if diag_probe_normalize_grad:
                    denom = grad_I_t.abs().mean().clamp_min(float(normalization_eps))
                    grad_I_t = grad_I_t / denom

                grad = grad + grad_I_t
                used_timesteps += 1
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            if used_timesteps == 0:
                raise RuntimeError(
                    "No valid timestep gradients were collected for recip_alpha_x0. "
                    "Try setting attack_timestep_stride <= diffusion_steps."
                )

            return final["sample"], x_noisy, img, final["cal"], cal_out, grad.detach()

        # 2) Diagonal-adjoint pass from final output back to earlier states.
        for timestep in range(0, step):
            selected = (timestep % attack_timestep_stride == 0)
            if (not selected) and (not diag_probe_propagate_all):
                continue

            t = th.tensor([timestep] * shape[0], device=device)
            x_in = states[timestep].detach()
            sample_noise_t = step_noises[timestep]

            if selected:
                I_leaf = I_0.detach().clone().requires_grad_(True)
                x_tm1 = self._p_sample_from_mask_state(
                    model,
                    x_in,
                    I_leaf,
                    t,
                    clip_denoised=clip_denoised,
                    denoised_fn=denoised_fn,
                    model_kwargs=model_kwargs,
                    sample_noise=sample_noise_t,
                )["sample"]
                grad_I_t = torch.autograd.grad(
                    outputs=x_tm1,
                    inputs=I_leaf,
                    grad_outputs=lambda_out,
                    retain_graph=False,
                    create_graph=False,
                    allow_unused=False,
                )[0].detach()
                if diag_probe_normalize_grad:
                    denom = grad_I_t.abs().mean().clamp_min(float(normalization_eps))
                    grad_I_t = grad_I_t / denom
                grad = grad + grad_I_t
                used_timesteps += 1

            d_hat = self._estimate_transition_gain_fd(
                model=model,
                x_t=x_in,
                I_0=I_0.detach(),
                t=t,
                clip_denoised=clip_denoised,
                denoised_fn=denoised_fn,
                model_kwargs=model_kwargs,
                sample_noise=sample_noise_t,
                num_probe=diag_probe_num,
                delta=diag_probe_delta,
                clamp=diag_probe_clamp,
                mode=diag_probe_mode,
            )
            lambda_out = (d_hat * lambda_out).detach()

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        if used_timesteps == 0:
            raise RuntimeError(
                "No valid timestep gradients were collected for diag_probe. "
                "Try setting attack_timestep_stride <= diffusion_steps."
            )

        return final["sample"], x_noisy, img, final["cal"], cal_out, grad.detach()

    def _p_sample_loop_known_surrogate_x0(
        self,
        model,
        shape,
        img,
        I_0,
        step=1000,
        org=None,
        noise=None,
        clip_denoised=True,
        denoised_fn=None,
        cond_fn=None,
        model_kwargs=None,
        device=None,
        progress=False,
        attack_timestep_stride=1,
        normalization_eps=1e-12,
        diag_probe_normalize_grad=True,
        attack_target=None,
        objective_mode="mean",
    ):
        """Straight-through x0 objective without explicit VJP."""
        if model_kwargs is None:
            model_kwargs = {}
        if device is None:
            device = next(model.parameters()).device
        step = int(step)
        attack_timestep_stride = int(attack_timestep_stride)
        if step <= 0:
            raise ValueError(f"step must be positive, but got {step}.")
        if attack_timestep_stride <= 0:
            raise ValueError(
                f"attack_timestep_stride must be positive, but got {attack_timestep_stride}."
            )

        img = img.to(device)
        I_0 = I_0.to(device)
        if attack_target is not None:
            attack_target = attack_target.to(device=device, dtype=I_0.dtype)

        if noise is None:
            init_noise = img[:, -1:, ...].detach().clone().to(device)
        else:
            init_noise = noise.detach().clone().to(device)
        x_noisy = torch.cat((img[:, :-1, ...], init_noise), dim=1)

        x_t = init_noise.detach()
        states = [None] * step
        step_noises = [None] * step
        final = None

        indices = list(range(step))[::-1]
        if progress:
            from tqdm.auto import tqdm
            indices = tqdm(indices)

        with torch.no_grad():
            for timestep in indices:
                t = th.tensor([timestep] * shape[0], device=device)
                states[timestep] = x_t.detach()
                sample_noise_t = th.randn_like(x_t)
                step_noises[timestep] = sample_noise_t.detach()
                out = self._p_sample_from_mask_state(
                    model,
                    x_t,
                    I_0.detach(),
                    t,
                    clip_denoised=clip_denoised,
                    denoised_fn=denoised_fn,
                    model_kwargs=model_kwargs,
                    sample_noise=sample_noise_t,
                )
                x_t = out["sample"].detach()
                final = {
                    "sample": x_t,
                    "pred_xstart": out["pred_xstart"].detach(),
                    "cal": out["cal"],
                }

        if final is None:
            raise RuntimeError("Reverse diffusion sampling produced no sample.")

        cal = final["cal"]
        sample_last = final["sample"][:, -1:, ...]
        if dice_score(sample_last, cal) < 0.65:
            cal_out = torch.clamp(cal + 0.25 * sample_last, 0, 1)
        else:
            cal_out = torch.clamp(cal * 0.5 + 0.5 * sample_last, 0, 1)

        final_x0 = final["sample"].detach()
        grad = torch.zeros_like(I_0)
        used_timesteps = 0

        for timestep in range(0, step, attack_timestep_stride):
            t = th.tensor([timestep] * shape[0], device=device)
            x_in = states[timestep].detach()
            I_leaf = I_0.detach().clone().requires_grad_(True)
            out = self._p_sample_from_mask_state(
                model,
                x_in,
                I_leaf,
                t,
                clip_denoised=clip_denoised,
                denoised_fn=denoised_fn,
                model_kwargs=model_kwargs,
                sample_noise=step_noises[timestep],
            )
            x0_prime = out["pred_xstart"]
            x0_surrogate = x0_prime + (final_x0 - x0_prime).detach()
            recip_a_t = _extract_into_tensor(
                self.sqrt_recip_alphas_cumprod, t, x0_surrogate.shape
            ).detach()

            if objective_mode == "mse":
                if attack_target is None:
                    raise ValueError("attack_target is required for surrogate_x0_mse.")
                target = attack_target
                if target.shape[2:] != x0_surrogate.shape[2:]:
                    target = torch.nn.functional.interpolate(
                        target,
                        size=x0_surrogate.shape[2:],
                        mode="nearest",
                    )
                loss = (recip_a_t * (x0_surrogate - target).pow(2)).mean()
            else:
                loss = (recip_a_t * x0_surrogate).mean()

            grad_I_t = torch.autograd.grad(
                outputs=loss,
                inputs=I_leaf,
                retain_graph=False,
                create_graph=False,
                allow_unused=False,
            )[0].detach()

            if diag_probe_normalize_grad:
                denom = grad_I_t.abs().mean().clamp_min(float(normalization_eps))
                grad_I_t = grad_I_t / denom

            grad = grad + grad_I_t
            used_timesteps += 1

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        if used_timesteps == 0:
            raise RuntimeError(
                "No valid timestep gradients were collected for surrogate_x0. "
                "Try setting attack_timestep_stride <= diffusion_steps."
            )

        return final["sample"], x_noisy, img, final["cal"], cal_out, grad.detach()

    def p_sample_loop_known(
        self,
        model,
        shape,
        img,
        I_0,
        step=1000,
        org=None,
        noise=None,
        clip_denoised=True,
        denoised_fn=None,
        cond_fn=None,
        model_kwargs=None,
        device=None,
        progress=False,
        conditioner=None,
        classifier=None,
        attack_timestep_stride=10,
        normalization_eps=1e-12,
        attack_grad_method="e2ga",
        diag_probe_num=1,
        diag_probe_delta=1e-3,
        diag_probe_clamp=None,
        diag_probe_propagate_all=False,
        diag_probe_normalize_grad=True,
        diag_probe_mode="rademacher",
        attack_target=None,
    ):
        """Sample from a known conditional input and estimate the E2GA gradient.

        This function is the E2GA-specific variant used by ``attack_e2ga_isic.py``.
        The conditional input ``img`` is expected to contain the ISIC image channels
        followed by one auxiliary noisy segmentation channel.  During reverse
        sampling, each timestep receives an independent leaf copy of the
        conditional image ``I_0`` so that the pathwise gradient contribution of
        that timestep can be recovered after backpropagation from the final
        output objective.

        Args:
            model: Conditional diffusion segmentation model.
            shape: Expected sample shape, usually ``(B, 3, H, W)`` for the ISIC
                setting used in this repository.
            img: Tensor containing conditional image channels and one noisy mask
                channel.
            I_0: Clean or adversarial conditional image whose gradient is needed.
            step: Number of reverse diffusion timesteps.
            attack_timestep_stride: Stride used when accumulating cross-timestep
                gradient contributions.  The default ``10`` follows the original
                experimental setting.
            normalization_eps: Small value used to avoid division by zero in the
                timestep-wise normalization.

        Returns:
            ``(sample, x_noisy, img, cal, cal_out, grad)``, where ``grad`` is the
            cross-timestep normalized E2GA gradient with respect to ``I_0``.
        """
        if model_kwargs is None:
            model_kwargs = {}
        if device is None:
            device = next(model.parameters()).device

        assert isinstance(shape, (tuple, list))
        step = int(step)
        if step <= 0:
            raise ValueError(f"step must be positive, but got {step}.")
        if attack_timestep_stride <= 0:
            raise ValueError(
                f"attack_timestep_stride must be positive, but got {attack_timestep_stride}."
            )

        img = img.to(device)
        I_0 = I_0.to(device)

        # Use the last channel supplied by attack_e2ga.py as the fixed initial noisy mask.
        # This keeps the PGD iterations comparable and also allows the diagonal-probe
        # branch to replay the same reverse trajectory.
        if noise is None:
            noise = img[:, -1:, ...].detach().clone().to(device)
        else:
            noise = noise.detach().clone().to(device)
        x_noisy = torch.cat((img[:, :-1, ...], noise), dim=1)

        if str(attack_grad_method).lower() in ["none", "sample", "forward", "forward_only"]:
            x_t = noise.detach()
            final = None
            indices = list(range(step))[::-1]
            if progress:
                from tqdm.auto import tqdm
                indices = tqdm(indices)
            with torch.no_grad():
                for timestep in indices:
                    t = th.tensor([timestep] * shape[0], device=device)
                    out = self._p_sample_from_mask_state(
                        model,
                        x_t,
                        I_0.detach(),
                        t,
                        clip_denoised=clip_denoised,
                        denoised_fn=denoised_fn,
                        model_kwargs=model_kwargs,
                    )
                    x_t = out["sample"].detach()
                    final = {"sample": x_t, "pred_xstart": out["pred_xstart"].detach(), "cal": out["cal"]}
            if final is None:
                raise RuntimeError("Reverse diffusion sampling produced no sample.")
            cal = final["cal"]
            sample_last = final["sample"][:, -1:, ...]
            if dice_score(sample_last, cal) < 0.65:
                cal_out = torch.clamp(cal + 0.25 * sample_last, 0, 1)
            else:
                cal_out = torch.clamp(cal * 0.5 + 0.5 * sample_last, 0, 1)
            return final["sample"], x_noisy, img, final["cal"], cal_out, None

        attack_method = str(attack_grad_method).lower()
        if attack_method in [
            "surrogate_x0",
            "surrogate_x0_mean",
            "x0_surrogate",
            "no_vjp",
            "straight_through_x0",
            "st_x0",
            "objective_x0",
            "surrogate_x0_mse",
            "x0_mse",
            "no_vjp_mse",
        ]:
            return self._p_sample_loop_known_surrogate_x0(
                model=model,
                shape=shape,
                img=x_noisy,
                I_0=I_0,
                step=step,
                org=org,
                noise=noise,
                clip_denoised=clip_denoised,
                denoised_fn=denoised_fn,
                cond_fn=cond_fn,
                model_kwargs=model_kwargs,
                device=device,
                progress=progress,
                attack_timestep_stride=attack_timestep_stride,
                normalization_eps=normalization_eps,
                diag_probe_normalize_grad=diag_probe_normalize_grad,
                attack_target=attack_target,
                objective_mode="mse" if attack_method in [
                    "surrogate_x0_mse",
                    "x0_mse",
                    "no_vjp_mse",
                ] else "mean",
            )

        if attack_method in [
            "diag",
            "diag_probe",
            "diagonal_probe",
            "rademacher",
            "fd_gain",
            "fd",
            "finite_diff",
            "finite_difference",
            "ones",
            "identity",
            "scalar_i",
            "scalar",
            "theory_scalar",
            "rho_eta_sigma",
            "rho_eta",
            "recip_alpha",
            "recip_alpha_x0",
            "random_recip_alpha_x0",
            "random_recip_alpha",
            "stochastic_recip_alpha_x0",
            "single_recip_alpha_x0",
            "random_recip_alpha_x0_neg_x0_mean",
            "random_recip_alpha_neg_x0_mean",
            "stochastic_recip_alpha_x0_neg_x0_mean",
            "single_recip_alpha_x0_neg_x0_mean",
        ]:
            if attack_method in ["fd_gain", "fd", "finite_diff", "finite_difference", "ones"]:
                diag_probe_mode = "ones"
            elif attack_method in ["identity"]:
                diag_probe_mode = "identity"
            elif attack_method in ["scalar_i", "scalar", "theory_scalar", "rho_eta_sigma", "rho_eta"]:
                diag_probe_mode = "scalar_i"
            elif attack_method in [
                "recip_alpha",
                "recip_alpha_x0",
                "random_recip_alpha_x0",
                "random_recip_alpha",
                "stochastic_recip_alpha_x0",
                "single_recip_alpha_x0",
                "random_recip_alpha_x0_neg_x0_mean",
                "random_recip_alpha_neg_x0_mean",
                "stochastic_recip_alpha_x0_neg_x0_mean",
                "single_recip_alpha_x0_neg_x0_mean",
            ]:
                diag_probe_mode = attack_method
            elif attack_method in ["diag", "diag_probe", "diagonal_probe", "rademacher"]:
                diag_probe_mode = "rademacher"
            return self._p_sample_loop_known_diag_probe(
                model=model,
                shape=shape,
                img=x_noisy,
                I_0=I_0,
                step=step,
                org=org,
                noise=noise,
                clip_denoised=clip_denoised,
                denoised_fn=denoised_fn,
                cond_fn=cond_fn,
                model_kwargs=model_kwargs,
                device=device,
                progress=progress,
                attack_timestep_stride=attack_timestep_stride,
                normalization_eps=normalization_eps,
                diag_probe_num=diag_probe_num,
                diag_probe_delta=diag_probe_delta,
                diag_probe_clamp=diag_probe_clamp,
                diag_probe_propagate_all=diag_probe_propagate_all,
                diag_probe_normalize_grad=diag_probe_normalize_grad,
                diag_probe_mode=diag_probe_mode,
            )

        if self.dpm_solver:
            final = {}
            noise_schedule = NoiseScheduleVP(schedule="discrete", betas=th.from_numpy(self.betas))
            model_fn = model_wrapper(
                model,
                noise_schedule,
                model_type="noise",
                model_kwargs=model_kwargs,
            )
            dpm_solver = DPM_Solver(
                model_fn,
                noise_schedule,
                algorithm_type="dpmsolver++",
                correcting_x0_fn="dynamic_thresholding",
                img=img[:, :-1, ...],
            )
            sample, cal = dpm_solver.sample(
                noise.to(dtype=th.float),
                steps=step,
                order=2,
                skip_type="time_uniform",
                method="multistep",
            )
            sample = sample.detach()
            sample[:, -1, :, :] = norm(sample[:, -1, :, :])
            final["sample"] = sample
            final["cal"] = cal
            cal_out = torch.clamp(
                final["cal"] + 0.25 * final["sample"][:, -1, :, :].unsqueeze(1),
                0,
                1,
            )
            # DPM-Solver sampling is detached here and therefore cannot provide
            # the pathwise E2GA gradient.
            grad = None
            return final["sample"], x_noisy, img, final["cal"], cal_out, grad

        timestep_inputs = [I_0.detach().clone().requires_grad_(True) for _ in range(step)]
        intermediate_samples = [None] * step
        final = None

        for sample, timestep in self.p_sample_loop_progressive(
            model,
            shape,
            time=step,
            noise=x_noisy,
            I_0_list=timestep_inputs,
            clip_denoised=clip_denoised,
            denoised_fn=denoised_fn,
            cond_fn=cond_fn,
            org=org,
            model_kwargs=model_kwargs,
            device=device,
            progress=progress,
        ):
            sample["sample"].retain_grad()
            intermediate_samples[timestep] = sample["sample"]
            final = sample

        if final is None:
            raise RuntimeError("Reverse diffusion sampling produced no sample.")

        # The default E2GA objective used in the ISIC attack maximizes the mean
        # value of the final segmentation-channel sample.
        loss = final["sample"].mean()
        loss.backward()

        cal = final["cal"]
        sample_last = final["sample"][:, -1:, ...]
        if dice_score(sample_last, cal) < 0.65:
            cal_out = torch.clamp(cal + 0.25 * sample_last, 0, 1)
        else:
            cal_out = torch.clamp(cal * 0.5 + 0.5 * sample_last, 0, 1)

        grad = torch.zeros_like(I_0)
        used_timesteps = 0
        for timestep in range(0, step, attack_timestep_stride):
            xt = intermediate_samples[timestep]
            input_t = timestep_inputs[timestep]
            if xt is None or xt.grad is None or input_t.grad is None:
                continue

            normalizer = xt.grad.detach().mean()
            if normalizer.abs() < normalization_eps:
                normalizer = normalizer.sign() * normalization_eps
                if normalizer == 0:
                    normalizer = torch.as_tensor(normalization_eps, device=device, dtype=xt.grad.dtype)

            grad = grad + input_t.grad.to(device) / normalizer
            used_timesteps += 1

        if used_timesteps == 0:
            raise RuntimeError(
                "No valid timestep gradients were collected for E2GA. "
                "Please check the sampling graph and attack_timestep_stride."
            )

        return final["sample"], x_noisy, img, final["cal"], cal_out, grad

    def p_sample_loop_known1(
            self,
            model,
            shape,
            img,
            step=1000,
            org=None,
            noise=None,
            clip_denoised=True,
            denoised_fn=None,
            cond_fn=None,
            model_kwargs=None,
            device=None,
            progress=False,
            conditioner=None,
            classifier=None,
            steps = None,
    ):
        if device is None:
            device = next(model.parameters()).device
        assert isinstance(shape, (tuple, list))
        img = img.to(device)

        noise = th.randn_like(img[:, :1, ...]).to(device)
        x_noisy = torch.cat((img[:, :-1, ...], noise), dim=1)  # add noise as the last channel
        img = img.to(device)

        if self.dpm_solver:
            final = {}
            noise_schedule = NoiseScheduleVP(schedule='discrete', betas=th.from_numpy(self.betas))

            model_fn = model_wrapper(
                model,
                noise_schedule,
                model_type="noise",  # or "x_start" or "v" or "score"
                model_kwargs=model_kwargs,
            )

            dpm_solver = DPM_Solver(model_fn, noise_schedule, algorithm_type="dpmsolver++",
                                    correcting_x0_fn="dynamic_thresholding", img=img[:, :-1, ...])

            ## Steps in [20, 30] can generate quite good samples.
            sample, cal = dpm_solver.sample(
                noise.to(dtype=th.float),
                steps=step,
                order=2,
                skip_type="time_uniform",
                method="multistep",
            )
            sample = sample.detach()  ### MODIFIED: for DPM-Solver OOM issue
            sample[:, -1, :, :] = norm(sample[:, -1, :, :])
            final["sample"] = sample
            final["cal"] = cal

            cal_out = torch.clamp(final["cal"] + 0.25 * final["sample"][:, -1, :, :].unsqueeze(1), 0, 1)
        else:
            print('no dpm-solver')
            i = 0
            letters = string.ascii_lowercase
            name = ''.join(random.choice(letters) for i in range(10))
            for sample in self.p_sample_loop_progressive1(
                    model,
                    shape,
                    time=step,
                    noise=x_noisy,
                    clip_denoised=clip_denoised,
                    denoised_fn=denoised_fn,
                    cond_fn=cond_fn,
                    org=org,
                    model_kwargs=model_kwargs,
                    device=device,
                    progress=progress,
                    steps =steps
            ):
                final = sample
                # i += 1
                # '''vis each step sample'''
                # if i % 5 == 0:

                #     o1 = th.tensor(img)[:,0,:,:].unsqueeze(1)
                #     o2 = th.tensor(img)[:,1,:,:].unsqueeze(1)
                #     o3 = th.tensor(img)[:,2,:,:].unsqueeze(1)
                #     o4 = th.tensor(img)[:,3,:,:].unsqueeze(1)
                #     s = th.tensor(final["sample"])[:,-1,:,:].unsqueeze(1)
                #     tup = (o1/o1.max(),o2/o2.max(),o3/o3.max(),o4/o4.max(),s)
                #     compose = th.cat(tup,0)
                #     vutils.save_image(s, fp = os.path.join('../res_temp_norm_6000_100', name+str(i)+".jpg"), nrow = 1, padding = 10)

            if dice_score(final["sample"][:, -1, :, :].unsqueeze(1), final["cal"]) < 0.65:
                cal_out = torch.clamp(final["cal"] + 0.25 * final["sample"][:, -1, :, :].unsqueeze(1), 0, 1)
            else:
                cal_out = torch.clamp(final["cal"] * 0.5 + 0.5 * final["sample"][:, -1, :, :].unsqueeze(1), 0, 1)

        return final["sample"], x_noisy, img, final["cal"], cal_out

    def p_sample_loop_progressive(
        self,
        model,
        shape,
        time=1000,
        noise=None,
        I_0_list=None,
        clip_denoised=True,
        denoised_fn=None,
        cond_fn=None,
        org=None,
        model_kwargs=None,
        device=None,
        progress=False,
    ):
        """Yield reverse diffusion samples for the E2GA pathwise estimator.

        ``I_0_list`` should contain one leaf tensor for each reverse timestep.
        This design allows ``p_sample_loop_known`` to recover a timestep-wise
        gradient contribution with respect to the conditional input after a
        single backward pass from the final output objective.
        """
        if model_kwargs is None:
            model_kwargs = {}
        if device is None:
            device = next(model.parameters()).device

        assert isinstance(shape, (tuple, list))
        time = int(time)
        if time <= 0:
            raise ValueError(f"time must be positive, but got {time}.")
        if I_0_list is None or len(I_0_list) < time:
            raise ValueError(
                "I_0_list must provide one conditional input tensor for each timestep "
                "when using the E2GA pathwise sampler."
            )

        if noise is not None:
            img = noise.to(device)
        else:
            img = th.randn(*shape, device=device)

        indices = list(range(time))[::-1]
        if progress:
            from tqdm.auto import tqdm
            indices = tqdm(indices)

        x0_in_xt = th.zeros(img[:, :-1, ...].shape, device=device)
        img = img[:, -1:, ...]

        for timestep in indices:
            t = th.tensor([timestep] * shape[0], device=device)
            conditional_input = I_0_list[timestep].to(device)
            model_input = torch.cat((conditional_input, img), dim=1)

            out = self.p_sample(
                model,
                model_input.float(),
                x0_in_xt,
                conditional_input,
                t,
                clip_denoised=clip_denoised,
                denoised_fn=denoised_fn,
                model_kwargs=model_kwargs,
            )
            yield out, timestep
            img = out["sample"]

    def p_sample_loop_progressive1(
            self,
            model,
            shape,
            time=1000,
            noise=None,
            clip_denoised=True,
            denoised_fn=None,
            cond_fn=None,
            org=None,
            model_kwargs=None,
            device=None,
            progress=False,
            steps= None
    ):
        """
        Generate samples from the model and yield intermediate samples from
        each timestep of diffusion.
        Arguments are the same as p_sample_loop().
        Returns a generator over dicts, where each dict is the return value of
        p_sample().
        """

        if device is None:
            device = next(model.parameters()).device
        assert isinstance(shape, (tuple, list))
        if noise is not None:
            img = noise
        else:
            img = th.randn(*shape, device=device)
        indices = list(range(time))[::-1]
        org_c = img.size(1)
        org_MRI = img[:, :-1, ...]  # original brain MR image
        if progress:
            # Lazy import so that we don't depend on tqdm.
            from tqdm.auto import tqdm

            indices = tqdm(indices)

        else:
            for i in indices:
                if i <= steps:
                    t = th.tensor([i] * shape[0], device=device)
                    # if i%100==0:
                    # print('sampling step', i)
                    # viz.image(visualize(img.cpu()[0, -1,...]), opts=dict(caption="sample"+ str(i) ))

                    # print('img bef size',img.size())
                    if img.size(1) != org_c:
                        img = torch.cat((org_MRI, img),
                                        dim=1)  # in every step, make sure to concatenate the original image to the sampled segmentation mask

                    out = self.p_sample(
                        model,
                        img.float(),
                        t,
                        clip_denoised=clip_denoised,
                        denoised_fn=denoised_fn,
                        model_kwargs=model_kwargs,
                    )
                    yield out
                    img = out["sample"]
                else:
                    with torch.no_grad():
                        t = th.tensor([i] * shape[0], device=device)
                        # if i%100==0:
                        # print('sampling step', i)
                        # viz.image(visualize(img.cpu()[0, -1,...]), opts=dict(caption="sample"+ str(i) ))

                        # print('img bef size',img.size())
                        if img.size(1) != org_c:
                            img = torch.cat((org_MRI, img),
                                            dim=1)  # in every step, make sure to concatenate the original image to the sampled segmentation mask

                        out = self.p_sample(
                            model,
                            img.float(),
                            t,
                            clip_denoised=clip_denoised,
                            denoised_fn=denoised_fn,
                            model_kwargs=model_kwargs,
                        )
                        yield out
                        img = out["sample"]

    def ddim_sample(
            self,
            model,
            x,
            t,
            clip_denoised=True,
            denoised_fn=None,
            cond_fn=None,
            model_kwargs=None,
            eta=0.0,
    ):
        """
        Sample x_{t-1} from the model using DDIM.
        Same usage as p_sample().
        """
        out = self.p_mean_variance(
            model,
            x,
            t,
            clip_denoised=clip_denoised,
            denoised_fn=denoised_fn,
            model_kwargs=model_kwargs,
        )


        if cond_fn is not None:
            out = self.condition_score(cond_fn, out, x, t, model_kwargs=model_kwargs)

        # Usually our model outputs epsilon, but we re-derive it
        # in case we used x_start or x_prev prediction.
        eps = self._predict_eps_from_xstart(x, t, out["pred_xstart"])

        alpha_bar = _extract_into_tensor(self.alphas_cumprod, t, x.shape)
        alpha_bar_prev = _extract_into_tensor(self.alphas_cumprod_prev, t, x.shape)
        sigma = (
                eta
                * th.sqrt((1 - alpha_bar_prev) / (1 - alpha_bar))
                * th.sqrt(1 - alpha_bar / alpha_bar_prev)
        )
        # Equation 12.
        noise = th.randn_like(x[:, -1:, ...])

        mean_pred = (
                out["pred_xstart"] * th.sqrt(alpha_bar_prev)
                + th.sqrt(1 - alpha_bar_prev - sigma ** 2) * eps
        )
        nonzero_mask = (
            (t != 0).float().view(-1, *([1] * (len(x.shape) - 1)))
        )  # no noise when t == 0
        sample = mean_pred + nonzero_mask * sigma * noise
        return {"sample": sample, "pred_xstart": out["pred_xstart"]}


    def ddim_reverse_sample(
        self,
        model,
        x,
        t,
        clip_denoised=True,
        denoised_fn=None,
        model_kwargs=None,
        eta=0.0,
    ):
        """
        Sample x_{t+1} from the model using DDIM reverse ODE.
        """
        assert eta == 0.0, "Reverse ODE only for deterministic path"
        out = self.p_mean_variance(
            model,
            x,
            t,
            clip_denoised=clip_denoised,
            denoised_fn=denoised_fn,
            model_kwargs=model_kwargs,
        )
        # Usually our model outputs epsilon, but we re-derive it
        # in case we used x_start or x_prev prediction.
        eps = (
            _extract_into_tensor(self.sqrt_recip_alphas_cumprod, t, x.shape) * x
            - out["pred_xstart"]
        ) / _extract_into_tensor(self.sqrt_recipm1_alphas_cumprod, t, x.shape)
        alpha_bar_next = _extract_into_tensor(self.alphas_cumprod_next, t, x.shape)

        # Equation 12. reversed
        mean_pred = (
            out["pred_xstart"] * th.sqrt(alpha_bar_next)
            + th.sqrt(1 - alpha_bar_next) * eps
        )

        return {"sample": mean_pred, "pred_xstart": out["pred_xstart"]}



    def ddim_sample_loop_interpolation(
        self,
        model,
        shape,
        img1,
        img2,
        lambdaint,
        noise=None,
        clip_denoised=True,
        denoised_fn=None,
        cond_fn=None,
        model_kwargs=None,
        device=None,
        progress=False,
    ):
        if device is None:
            device = next(model.parameters()).device
        assert isinstance(shape, (tuple, list))
        b = shape[0]
        t = th.randint(499,500, (b,), device=device).long().to(device)

        img1=torch.tensor(img1).to(device)
        img2 = torch.tensor(img2).to(device)

        noise = th.randn_like(img1).to(device)
        x_noisy1 = self.q_sample(x_start=img1, t=t, noise=noise).to(device)
        x_noisy2 = self.q_sample(x_start=img2, t=t, noise=noise).to(device)
        interpol=lambdaint*x_noisy1+(1-lambdaint)*x_noisy2

        for sample in self.ddim_sample_loop_progressive(
            model,
            shape,
            time=t,
            noise=interpol,
            clip_denoised=clip_denoised,
            denoised_fn=denoised_fn,
            cond_fn=cond_fn,
            model_kwargs=model_kwargs,
            device=device,
            progress=progress,
        ):
            final = sample
        return final["sample"], interpol, img1, img2

    def ddim_sample_loop(
        self,
        model,
        shape,
        noise=None,
        clip_denoised=True,
        denoised_fn=None,
        cond_fn=None,
        model_kwargs=None,
        device=None,
        progress=False,
        eta=0.0,
    ):
        """
        Generate samples from the model using DDIM.
        Same usage as p_sample_loop().
        """
        final = None
        if device is None:
            device = next(model.parameters()).device
        assert isinstance(shape, (tuple, list))
        b = shape[0]
        t = th.randint(99, 100, (b,), device=device).long().to(device)

        for sample in self.ddim_sample_loop_progressive(
            model,
            shape,
            time=t,
            noise=noise,
            clip_denoised=clip_denoised,
            denoised_fn=denoised_fn,
            cond_fn=cond_fn,
            model_kwargs=model_kwargs,
            device=device,
            progress=progress,
            eta=eta,
        ):

            final = sample
       # viz.image(visualize(final["sample"].cpu()[0, ...]), opts=dict(caption="sample"+ str(10) ))
        return final["sample"]



    def ddim_sample_loop_known(
            self,
            model,
            shape,
            img,
            clip_denoised=True,
            denoised_fn=None,
            cond_fn=None,
            model_kwargs=None,
            device=None,
            progress=False,
            eta = 0.0
    ):
        if device is None:
            device = next(model.parameters()).device
        assert isinstance(shape, (tuple, list))
        b = shape[0]

        img = img.to(device)

        t = th.randint(499,500, (b,), device=device).long().to(device)
        noise = th.randn_like(img[:, :1, ...]).to(device)

        x_noisy = torch.cat((img[:, :-1, ...], noise), dim=1).float()
        img = img.to(device)

        final = None
        for sample in self.ddim_sample_loop_progressive(
            model,
            shape,
            time=t,
            noise=x_noisy,
            clip_denoised=clip_denoised,
            denoised_fn=denoised_fn,
            cond_fn=cond_fn,
            model_kwargs=model_kwargs,
            device=device,
            progress=progress,
            eta=eta,
        ):
            final = sample

        return final["sample"], x_noisy, img


    def ddim_sample_loop_progressive(
        self,
        model,
        shape,
        time=1000,
        noise=None,
        clip_denoised=True,
        denoised_fn=None,
        cond_fn=None,
        model_kwargs=None,
        device=None,
        progress=False,
        eta=0.0,
    ):
        """
        Use DDIM to sample from the model and yield intermediate samples from
        each timestep of DDIM.
        Same usage as p_sample_loop_progressive().
        """
        if device is None:
            device = next(model.parameters()).device
        assert isinstance(shape, (tuple, list))
        if noise is not None:
            img = noise
        else:
            img = th.randn(*shape, device=device)
        indices = list(range(time-1))[::-1]
        orghigh = img[:, :-1, ...]


        if progress:
            # Lazy import so that we don't depend on tqdm.
            from tqdm.auto import tqdm

            indices = tqdm(indices)

        for i in indices:
                t = th.tensor([i] * shape[0], device=device)
                with th.no_grad():
                 if img.shape != (1, 5, 224, 224):
                     img = torch.cat((orghigh,img), dim=1).float()

                 out = self.ddim_sample(
                    model,
                    img,
                    t,
                    clip_denoised=clip_denoised,
                    denoised_fn=denoised_fn,
                    cond_fn=cond_fn,
                    model_kwargs=model_kwargs,
                    eta=eta,
                 )
                yield out
                img = out["sample"]

    def _vb_terms_bpd(
        self, model, x_start, x_t, t, clip_denoised=True, model_kwargs=None
    ):
        """
        Get a term for the variational lower-bound.
        The resulting units are bits (rather than nats, as one might expect).
        This allows for comparison to other papers.
        :return: a dict with the following keys:
                 - 'output': a shape [N] tensor of NLLs or KLs.
                 - 'pred_xstart': the x_0 predictions.
        """
        true_mean, _, true_log_variance_clipped = self.q_posterior_mean_variance(
            x_start=x_start, x_t=x_t, t=t
        )
        out = self.p_mean_variance(
            model, x_t, t, clip_denoised=clip_denoised, model_kwargs=model_kwargs
        )
        kl = normal_kl(
            true_mean, true_log_variance_clipped, out["mean"], out["log_variance"]
        )
        kl = mean_flat(kl) / np.log(2.0)

        decoder_nll = -discretized_gaussian_log_likelihood(
            x_start, means=out["mean"], log_scales=0.5 * out["log_variance"]
        )
        assert decoder_nll.shape == x_start.shape
        decoder_nll = mean_flat(decoder_nll) / np.log(2.0)

        # At the first timestep return the decoder NLL,
        # otherwise return KL(q(x_{t-1}|x_t,x_0) || p(x_{t-1}|x_t))
        output = th.where((t == 0), decoder_nll, kl)
        return {"output": output, "pred_xstart": out["pred_xstart"]}



    def training_losses_segmentation(self, model, classifier, x_start, t, model_kwargs=None, noise=None):
        """
        Compute training losses for a single timestep.
        :param model: the model to evaluate loss on.
        :param x_start: the [N x C x ...] tensor of inputs.
        :param t: a batch of timestep indices.
        :param model_kwargs: if not None, a dict of extra keyword arguments to
            pass to the model. This can be used for conditioning.
        :param noise: if specified, the specific Gaussian noise to try to remove.
        :return: a dict with the key "loss" containing a tensor of shape [N].
                 Some mean or variance settings may also have other keys.
        """
        if model_kwargs is None:
            model_kwargs = {}
        if noise is None:
            noise = th.randn_like(x_start[:, -1:, ...])


        mask = x_start[:, -1:, ...]
        res = torch.where(mask > 0, 1, 0)   #merge all tumor classes into one to get a binary segmentation mask

        res_t = self.q_sample(res, t, noise=noise)     #add noise to the segmentation channel
        x_t=x_start.float()
        x_t[:, -1:, ...]=res_t.float()
        terms = {}


        if self.loss_type == LossType.MSE or self.loss_type == LossType.BCE_DICE or self.loss_type == LossType.RESCALED_MSE:

            model_output, cal = model(x_t, self._scale_timesteps(t), **model_kwargs)
            if self.model_var_type in [
                ModelVarType.LEARNED,
                ModelVarType.LEARNED_RANGE,
            ]:
                B, C = x_t.shape[:2]
                C=1
                assert model_output.shape == (B, C * 2, *x_t.shape[2:])
                model_output, model_var_values = th.split(model_output, C, dim=1) 
                # Learn the variance using the variational bound, but don't let
                # it affect our mean prediction.
                frozen_out = th.cat([model_output.detach(), model_var_values], dim=1)
                terms["vb"] = self._vb_terms_bpd(
                    model=lambda *args, r=frozen_out: r,
                    x_start=res,
                    x_t=res_t,
                    t=t,
                    clip_denoised=False,
                )["output"]
                if self.loss_type == LossType.RESCALED_MSE:
                    # Divide by 1000 for equivalence with initial implementation.
                    # Without a factor of 1/1000, the VB term hurts the MSE term.
                    terms["vb"] *= self.num_timesteps / 1000.0

            target = {
                ModelMeanType.PREVIOUS_X: self.q_posterior_mean_variance(
                    x_start=res, x_t=res_t, t=t
                )[0],
                ModelMeanType.START_X: res,
                ModelMeanType.EPSILON: noise,
            }[self.model_mean_type]

            # model_output = (cal > 0.5) * (model_output >0.5) * model_output if 2. * (cal*model_output).sum() / (cal+model_output).sum() < 0.75 else model_output
            # terms["loss_diff"] = nn.BCELoss(model_output, target)
            terms["loss_diff"] = mean_flat((target - model_output) ** 2 )
            terms["loss_cal"] = mean_flat((res - cal) ** 2)
            # terms["loss_cal"] = nn.BCELoss()(cal.type(th.float), res.type(th.float)) 
            # terms["mse"] = (terms["mse_diff"] + terms["mse_cal"]) / 2.
            if "vb" in terms:
                terms["loss"] = terms["loss_diff"] + terms["vb"]
            else:
                terms["loss"] = terms["loss_diff"]

        else:
            raise NotImplementedError(self.loss_type)

        return (terms, model_output)


    def _prior_bpd(self, x_start):
        """
        Get the prior KL term for the variational lower-bound, measured in
        bits-per-dim.
        This term can't be optimized, as it only depends on the encoder.
        :param x_start: the [N x C x ...] tensor of inputs.
        :return: a batch of [N] KL values (in bits), one per batch element.
        """
        batch_size = x_start.shape[0]
        t = th.tensor([self.num_timesteps - 1] * batch_size, device=x_start.device)
        qt_mean, _, qt_log_variance = self.q_mean_variance(x_start, t)
        kl_prior = normal_kl(
            mean1=qt_mean, logvar1=qt_log_variance, mean2=0.0, logvar2=0.0
        )
        return mean_flat(kl_prior) / np.log(2.0)

    def calc_bpd_loop(self, model, x_start, clip_denoised=True, model_kwargs=None):
        """
        Compute the entire variational lower-bound, measured in bits-per-dim,
        as well as other related quantities.
        :param model: the model to evaluate loss on.
        :param x_start: the [N x C x ...] tensor of inputs.
        :param clip_denoised: if True, clip denoised samples.
        :param model_kwargs: if not None, a dict of extra keyword arguments to
            pass to the model. This can be used for conditioning.
        :return: a dict containing the following keys:
                 - total_bpd: the total variational lower-bound, per batch element.
                 - prior_bpd: the prior term in the lower-bound.
                 - vb: an [N x T] tensor of terms in the lower-bound.
                 - xstart_mse: an [N x T] tensor of x_0 MSEs for each timestep.
                 - mse: an [N x T] tensor of epsilon MSEs for each timestep.
        """
        device = x_start.device
        batch_size = x_start.shape[0]

        vb = []
        xstart_mse = []
        mse = []
        for t in list(range(self.num_timesteps))[::-1]:
            t_batch = th.tensor([t] * batch_size, device=device)
            noise = th.randn_like(x_start)
            x_t = self.q_sample(x_start=x_start, t=t_batch, noise=noise)

            # Calculate VLB term at the current timestep
            with th.no_grad():
                out = self._vb_terms_bptimestepsd(
                    model,
                    x_start=x_start,
                    x_t=x_t,
                    t=t_batch,
                    clip_denoised=clip_denoised,
                    model_kwargs=model_kwargs,
                )
            vb.append(out["output"])
            xstart_mse.append(mean_flat((out["pred_xstart"] - x_start) ** 2))
            eps = self._predict_eps_from_xstart(x_t, t_batch, out["pred_xstart"])
            mse.append(mean_flat((eps - noise) ** 2))

        vb = th.stack(vb, dim=1)
        xstart_mse = th.stack(xstart_mse, dim=1)
        mse = th.stack(mse, dim=1)

        prior_bpd = self._prior_bpd(x_start)
        total_bpd = vb.sum(dim=1) + prior_bpd
        return {
            "total_bpd": total_bpd,
            "prior_bpd": prior_bpd,
            "vb": vb,
            "xstart_mse": xstart_mse,
            "mse": mse,
        }


def _extract_into_tensor(arr, timesteps, broadcast_shape):
    """
    Extract values from a 1-D numpy array for a batch of indices.
    :param arr: the 1-D numpy array.
    :param timesteps: a tensor of indices into the array to extract.
    :param broadcast_shape: a larger shape of K dimensions with the batch
                            dimension equal to the length of timesteps.
    :return: a tensor of shape [batch_size, 1, ...] where the shape has K dims.
    """
    res = th.from_numpy(arr).to(device=timesteps.device)[timesteps].float()
    while len(res.shape) < len(broadcast_shape):
        res = res[..., None]
    return res.expand(broadcast_shape)
