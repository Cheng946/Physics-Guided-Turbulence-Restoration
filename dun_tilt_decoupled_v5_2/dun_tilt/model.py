from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F


FLOW_DIRECTION = "degraded_to_clear"
FLOW_DEFINITION = "clean_xy = degraded_xy + flow_xy"


V4_NEW_PARAMETER_PREFIXES = (
    "raw_flow_precond",
    "raw_image_precond",
    "raw_flow_prox_scale",
    "raw_image_prox_scale",
)

# Parameters that existed only in the experimental v3 branch and are intentionally
# removed in v4 because they changed the baseline forward pass at initialization.
V3_REMOVED_PARAMETER_PREFIXES = (
    "raw_flow_gn_",
    "raw_flow_momentum",
    "raw_image_momentum",
    "raw_flow_relaxation",
    "raw_image_relaxation",
    "raw_consensus_steps",
)

# v5/v5.1 experimental spatial gates are intentionally absent in v5.2.
# They may be ignored when importing such checkpoints, but the recommended
# v5.2 baseline is the stronger v4 checkpoint.
V5_REMOVED_PARAMETER_PREFIXES = (
    "flow_dc_gates.",
    "image_dc_gates.",
)

REMOVED_EXPERIMENTAL_PARAMETER_PREFIXES = (
    *V3_REMOVED_PARAMETER_PREFIXES,
    *V5_REMOVED_PARAMETER_PREFIXES,
)


def bounded_positive_scale(raw: torch.Tensor, max_log_scale: float) -> torch.Tensor:
    """Return a positive scale with exact identity at raw=0.

    ``exp(a*tanh(raw))`` equals 1 exactly when ``raw == 0`` and is bounded to
    ``[exp(-a), exp(a)]``.  It is therefore suitable for conservative deep
    unfolding parameters that must reproduce the v2 baseline at initialization.
    """
    a = float(max_log_scale)
    if a < 0:
        raise ValueError("max_log_scale must be >= 0")
    return torch.exp(a * torch.tanh(raw))


def load_dun_tilt_state_dict_compatible(
    model: nn.Module, state_dict: dict[str, torch.Tensor]
) -> tuple[list[str], list[str]]:
    """Load v2/v4 checkpoints while rejecting accidental architecture mismatch.

    Missing v4 unfolding scalars are allowed and keep their identity defaults.
    Experimental v3-only scalar parameters are ignored deliberately. All other
    missing/unexpected keys remain errors, so width/depth/stage mismatches are not
    silently hidden.
    """
    ignored = [
        key for key in state_dict
        if key.startswith(REMOVED_EXPERIMENTAL_PARAMETER_PREFIXES)
    ]
    filtered = {
        key: value for key, value in state_dict.items()
        if not key.startswith(REMOVED_EXPERIMENTAL_PARAMETER_PREFIXES)
    }
    incompatible = model.load_state_dict(filtered, strict=False)
    allowed_missing = [
        key for key in incompatible.missing_keys
        if key.startswith(V4_NEW_PARAMETER_PREFIXES)
    ]
    bad_missing = [
        key for key in incompatible.missing_keys
        if not key.startswith(V4_NEW_PARAMETER_PREFIXES)
    ]
    bad_unexpected = list(incompatible.unexpected_keys)
    if bad_missing or bad_unexpected:
        raise RuntimeError(
            "Checkpoint/model architecture mismatch. "
            f"missing={bad_missing}, unexpected={bad_unexpected}"
        )
    return allowed_missing, ignored


def scale_gradient(x: torch.Tensor, scale: float) -> torch.Tensor:
    """Keep the forward value unchanged while scaling its backward gradient.

    ``x.detach() + scale * (x - x.detach())`` is numerically equal to ``x`` in
    the forward pass.  Only the gradient flowing through this edge is multiplied
    by ``scale``.  v5.2 uses it to reduce image-restoration gradients that feed
    back into the flow subproblem without changing the physical forward model.
    """
    scale = float(scale)
    if not 0.0 <= scale <= 1.0:
        raise ValueError("image_to_flow_grad_scale must be in [0, 1]")
    detached = x.detach()
    return detached + scale * (x - detached)


def clamp_identity_grad(x: torch.Tensor, low: float, high: float) -> torch.Tensor:
    """Clamp in the forward pass while keeping an identity backward derivative.

    This prevents a predicted flow that temporarily reaches the configured bound
    from becoming permanently stuck in the zero-gradient region of hard clamp.
    """
    clipped = torch.clamp(x, float(low), float(high))
    return x + (clipped - x).detach()


def bounded_pixel_update(x: torch.Tensor, limit: float) -> torch.Tensor:
    """Smoothly bound a pixel-valued residual with unit derivative at zero."""
    limit = float(limit)
    if limit <= 0:
        raise ValueError("limit must be > 0")
    return limit * torch.tanh(x / limit)


def _make_base_grid(batch: int, height: int, width: int, device, dtype) -> torch.Tensor:
    """Return an align_corners=True normalized grid [B,H,W,2]."""
    ys = torch.linspace(-1.0, 1.0, height, device=device, dtype=dtype)
    xs = torch.linspace(-1.0, 1.0, width, device=device, dtype=dtype)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    grid = torch.stack((xx, yy), dim=-1)
    return grid.unsqueeze(0).expand(batch, -1, -1, -1)


def warp_2d(image: torch.Tensor, flow_target_to_source: torch.Tensor, padding_mode: str = "border") -> torch.Tensor:
    """Differentiable backward warp.

    ``flow_target_to_source`` is defined on the output/target grid. For output
    pixel ``(x, y)``, the source is sampled at
    ``(x + flow[:, 0], y + flow[:, 1])``.

    Args:
        image: [N,C,H,W] source image/tensor.
        flow_target_to_source: [N,2,H,W], with channel 0 = dx and 1 = dy.
    """
    if image.ndim != 4 or flow_target_to_source.ndim != 4:
        raise ValueError("image and flow_target_to_source must be 4D tensors")
    n, _, h, w = image.shape
    if flow_target_to_source.shape != (n, 2, h, w):
        raise ValueError(
            f"flow shape {tuple(flow_target_to_source.shape)} incompatible with image {tuple(image.shape)}"
        )

    # Iterative flow inversion repeatedly feeds grid_sample outputs back into
    # grid_sample. Keep the coordinate path in fp32 under AMP; fp16 coordinate
    # quantization is unnecessarily noisy for sub-pixel fixed-point updates.
    original_dtype = image.dtype
    use_fp32 = image.dtype in (torch.float16, torch.bfloat16) or flow_target_to_source.dtype in (
        torch.float16,
        torch.bfloat16,
    )
    work_image = image.float() if use_fp32 else image
    work_flow = flow_target_to_source.float() if use_fp32 else flow_target_to_source

    grid = _make_base_grid(n, h, w, work_image.device, work_image.dtype)
    norm = torch.empty_like(work_flow)
    norm[:, 0] = work_flow[:, 0] * (2.0 / max(w - 1, 1))
    norm[:, 1] = work_flow[:, 1] * (2.0 / max(h - 1, 1))
    grid = grid + norm.permute(0, 2, 3, 1)
    out = F.grid_sample(
        work_image,
        grid,
        mode="bilinear",
        padding_mode=padding_mode,
        align_corners=True,
    )
    return out.to(original_dtype) if out.dtype != original_dtype else out


def warp_sequence(images: torch.Tensor, flows_target_to_source: torch.Tensor) -> torch.Tensor:
    """Warp [B,T,C,H,W] with target-to-source flow [B,T,2,H,W]."""
    if images.ndim != 5 or flows_target_to_source.ndim != 5:
        raise ValueError("images and flows_target_to_source must be 5D tensors")
    b, t, c, h, w = images.shape
    if flows_target_to_source.shape != (b, t, 2, h, w):
        raise ValueError(
            f"flow shape {tuple(flows_target_to_source.shape)} incompatible with images {tuple(images.shape)}"
        )
    flat_img = images.reshape(b * t, c, h, w)
    flat_flow = flows_target_to_source.reshape(b * t, 2, h, w)
    out = warp_2d(flat_img, flat_flow)
    return out.reshape(b, t, c, h, w)


def invert_degraded_to_clear_flow(
    flow_degraded_to_clear: torch.Tensor,
    iterations: int = 5,
    relaxation: float = 0.8,
    max_flow: float | None = None,
) -> torch.Tensor:
    """Numerically invert degraded->clear flow into clear->degraded flow.

    The dataset stores ``F_d2c`` on the degraded grid:

    ``p_clear = q_degraded + F_d2c(q_degraded)``.

    A backward warp from the degraded image to the clear grid needs ``B_c2d``:

    ``q_degraded = p_clear + B_c2d(p_clear)``.

    It is obtained with the differentiable fixed-point iteration
    ``B(p) = -F(p + B(p))``. Spatially varying flow must not be inverted by
    simply using ``-F``.
    """
    if flow_degraded_to_clear.ndim != 5 or flow_degraded_to_clear.size(2) != 2:
        raise ValueError("flow_degraded_to_clear must have shape [B,T,2,H,W]")
    if iterations < 1:
        raise ValueError("iterations must be >= 1")
    if not 0.0 < relaxation <= 1.0:
        raise ValueError("relaxation must be in (0, 1]")

    inverse = -flow_degraded_to_clear
    for _ in range(iterations):
        sampled_forward = warp_sequence(flow_degraded_to_clear, inverse)
        fixed_point = -sampled_forward
        inverse = (1.0 - relaxation) * inverse + relaxation * fixed_point
        if max_flow is not None:
            inverse = clamp_identity_grad(inverse, -float(max_flow), float(max_flow))
    return inverse


def spatial_gradients(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Forward finite differences for [B,T,C,H,W], replicated at boundaries."""
    gx_core = x[..., :, 1:] - x[..., :, :-1]
    gy_core = x[..., 1:, :] - x[..., :-1, :]
    gx = torch.cat((gx_core, gx_core[..., -1:]), dim=-1)
    gy = torch.cat((gy_core, gy_core[..., -1:, :]), dim=-2)
    return gx, gy


def btc_to_bcthw(x: torch.Tensor) -> torch.Tensor:
    return x.permute(0, 2, 1, 3, 4).contiguous()


def bcthw_to_btc(x: torch.Tensor) -> torch.Tensor:
    return x.permute(0, 2, 1, 3, 4).contiguous()


class ResBlock3D(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        groups = min(8, channels)
        while channels % groups != 0:
            groups -= 1
        self.block = nn.Sequential(
            nn.Conv3d(channels, channels, 3, padding=1),
            nn.GroupNorm(groups, channels),
            nn.SiLU(inplace=True),
            nn.Conv3d(channels, channels, 3, padding=1),
            nn.GroupNorm(groups, channels),
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.block(x))


class ProxNet3D(nn.Module):
    """Compact spatio-temporal learned proximal operator."""

    def __init__(self, in_channels: int, out_channels: int, width: int = 32, depth: int = 4):
        super().__init__()
        self.in_proj = nn.Conv3d(in_channels, width, 3, padding=1)
        self.body = nn.Sequential(*[ResBlock3D(width) for _ in range(depth)])
        self.out_proj = nn.Conv3d(width, out_channels, 3, padding=1)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out_proj(self.body(F.silu(self.in_proj(x))))


class FlowInitNet(nn.Module):
    """Estimate degraded->clear flow from a degraded clip."""

    def __init__(self, width: int = 32, depth: int = 4, max_flow: float = 24.0):
        super().__init__()
        # Each frame is compared explicitly with the temporal reference. A raw
        # 3-channel input forced the shallow initializer to discover temporal
        # aggregation and registration simultaneously.
        self.net = ProxNet3D(15, 2, width=width, depth=depth)
        self.max_flow = float(max_flow)

    def forward(self, degraded: torch.Tensor) -> torch.Tensor:
        temporal_mean = degraded.mean(dim=1, keepdim=True).expand_as(degraded)
        temporal_median = degraded.median(dim=1, keepdim=True).values.expand_as(degraded)
        init_features = torch.cat(
            (
                degraded,
                temporal_mean,
                temporal_median,
                degraded - temporal_mean,
                degraded - temporal_median,
            ),
            dim=2,
        )
        # The head predicts flow directly in pixels. The old form
        # tanh(raw) * max_flow had derivative=max_flow at zero (24x by default),
        # which made the zero-initialized flow head extremely sensitive.
        raw_pixels = bcthw_to_btc(self.net(btc_to_bcthw(init_features)))
        # max_flow * tanh(raw/max_flow) has unit derivative at zero, unlike the
        # unstable old tanh(raw) * max_flow form whose zero-point derivative
        # was max_flow (24x by default).
        return bounded_pixel_update(raw_pixels, self.max_flow)


@dataclass
class DUNTiltConfig:
    stages: int = 6
    width: int = 32
    prox_depth: int = 4
    max_flow: float = 24.0
    max_flow_update: float = 4.0
    share_prox: bool = False
    inverse_iterations: int = 5
    inverse_relaxation: float = 0.8
    # Maximum log-deviation of the new identity-initialized unfolding scales.
    # 0.10 gives a conservative range of roughly [0.905, 1.105].
    unfolding_log_scale: float = 0.10


class DUNTilt(nn.Module):
    """Deep-unfolded restoration for degraded->clear flow supervision.

    The physical forward model matches ``MakeTiltFlowDataset.py`` exactly:

    ``degraded = warp(clear, flow_degraded_to_clear)``.

    Each stage updates the degraded->clear flow, obtains its numerical inverse,
    and uses that inverse to move residuals and degraded observations back onto
    the clear-image grid.
    """

    def __init__(self, cfg: DUNTiltConfig):
        super().__init__()
        if cfg.stages < 1:
            raise ValueError("stages must be >= 1")
        if cfg.max_flow <= 0:
            raise ValueError("max_flow must be > 0")
        if cfg.max_flow_update <= 0:
            raise ValueError("max_flow_update must be > 0")
        if cfg.inverse_iterations < 1:
            raise ValueError("inverse_iterations must be >= 1")
        if not 0.0 < cfg.inverse_relaxation <= 1.0:
            raise ValueError("inverse_relaxation must be in (0, 1]")
        if cfg.unfolding_log_scale < 0.0:
            raise ValueError("unfolding_log_scale must be >= 0")

        self.cfg = cfg
        self.flow_init = FlowInitNet(cfg.width, cfg.prox_depth, cfg.max_flow)

        # degraded, synthesized, cycle-reprojected degraded, residual (12ch),
        # sampled image gradients (2ch), degraded->clear flow (2ch), plus an
        # explicit temporal mean/median references and residuals (12ch).
        flow_in = 28
        # x_dc, previous x, inverse-warped degraded, clear-grid residual (12ch),
        # plus temporal mean and median of aligned observations (6ch).
        image_in = 18

        n_modules = 1 if cfg.share_prox else cfg.stages
        self.flow_prox = nn.ModuleList(
            [ProxNet3D(flow_in, 2, cfg.width, cfg.prox_depth) for _ in range(n_modules)]
        )
        self.image_prox = nn.ModuleList(
            [ProxNet3D(image_in, 3, cfg.width, cfg.prox_depth) for _ in range(n_modules)]
        )

        self.raw_flow_steps = nn.Parameter(torch.full((cfg.stages,), -2.25))
        self.raw_image_steps = nn.Parameter(torch.full((cfg.stages,), -0.43))

        # Conservative deep-unfolding parameters.  All are initialized at zero
        # and transformed with bounded_positive_scale(), therefore every new
        # multiplier is exactly 1.0 at initialization.  A v2 checkpoint loaded
        # into v4 consequently produces the same forward result before training.
        self.raw_flow_precond = nn.Parameter(torch.zeros(cfg.stages, 2))
        self.raw_image_precond = nn.Parameter(torch.zeros(cfg.stages, 3))
        self.raw_flow_prox_scale = nn.Parameter(torch.zeros(cfg.stages))
        self.raw_image_prox_scale = nn.Parameter(torch.zeros(cfg.stages))

    def _stage_module(self, modules: nn.ModuleList, stage: int) -> nn.Module:
        return modules[0] if self.cfg.share_prox else modules[stage]

    def _invert(self, flow: torch.Tensor) -> torch.Tensor:
        return invert_degraded_to_clear_flow(
            flow,
            iterations=self.cfg.inverse_iterations,
            relaxation=self.cfg.inverse_relaxation,
            max_flow=self.cfg.max_flow,
        )

    @torch.no_grad()
    def unfolding_statistics(self) -> Dict[str, float]:
        """Compact diagnostics for the learned unfolding scalars."""
        a = self.cfg.unfolding_log_scale
        fp = bounded_positive_scale(self.raw_flow_precond, a)
        ip = bounded_positive_scale(self.raw_image_precond, a)
        fs = bounded_positive_scale(self.raw_flow_prox_scale, a)
        ips = bounded_positive_scale(self.raw_image_prox_scale, a)
        return {
            "flow_precond_min": float(fp.min()),
            "flow_precond_max": float(fp.max()),
            "image_precond_min": float(ip.min()),
            "image_precond_max": float(ip.max()),
            "flow_prox_scale_min": float(fs.min()),
            "flow_prox_scale_max": float(fs.max()),
            "image_prox_scale_min": float(ips.min()),
            "image_prox_scale_max": float(ips.max()),
        }

    def forward(
        self,
        degraded: torch.Tensor,
        return_all: bool = True,
        image_to_flow_grad_scale: float = 1.0,
    ) -> Dict[str, torch.Tensor | List[torch.Tensor]]:
        if degraded.ndim != 5 or degraded.size(2) != 3:
            raise ValueError("degraded must have shape [B,T,3,H,W]")
        if not 0.0 <= float(image_to_flow_grad_scale) <= 1.0:
            raise ValueError("image_to_flow_grad_scale must be in [0, 1]")

        temporal_mean = degraded.mean(dim=1, keepdim=True).expand_as(degraded)
        temporal_median = degraded.median(dim=1, keepdim=True).values.expand_as(degraded)
        temporal_mean_residual = degraded - temporal_mean
        temporal_median_residual = degraded - temporal_median

        flow = self.flow_init(degraded)
        inverse_flow = self._invert(flow)

        # v5.2 gradient decoupling.  The scaled-flow branch is *exactly* equal
        # to ``flow`` numerically, so inference and all forward metrics are
        # unchanged.  Only image-side gradients sent back to flow are reduced.
        image_flow = scale_gradient(flow, image_to_flow_grad_scale)
        image_inverse_flow = self._invert(image_flow)
        x = warp_sequence(degraded, image_inverse_flow)

        x_stages: List[torch.Tensor] = []
        flow_stages: List[torch.Tensor] = []
        inverse_flow_stages: List[torch.Tensor] = []
        synth_stages: List[torch.Tensor] = []
        inverse_warped_stages: List[torch.Tensor] = []

        for k in range(self.cfg.stages):
            # Flow data consistency for y(q) = x(q + F_d2c(q)).
            y_hat = warp_sequence(x, flow)
            residual = y_hat - degraded
            inverse_warped_y_prior = warp_sequence(degraded, inverse_flow)
            cycle_y = warp_sequence(inverse_warped_y_prior, flow)
            gx, gy = spatial_gradients(x)
            gx_w = warp_sequence(gx, flow)
            gy_w = warp_sequence(gy, flow)
            grad_fx = (residual * gx_w).mean(dim=2, keepdim=True)
            grad_fy = (residual * gy_w).mean(dim=2, keepdim=True)
            grad_f = torch.cat((grad_fx, grad_fy), dim=2)

            flow_step = F.softplus(self.raw_flow_steps[k])
            flow_precond = bounded_positive_scale(
                self.raw_flow_precond[k], self.cfg.unfolding_log_scale
            ).view(1, 1, 2, 1, 1)
            flow_dc = flow - flow_step * flow_precond * grad_f
            flow_features = torch.cat(
                (
                    degraded,
                    y_hat,
                    cycle_y,
                    residual,
                    gx_w.mean(dim=2, keepdim=True),
                    gy_w.mean(dim=2, keepdim=True),
                    flow_dc,
                    temporal_mean,
                    temporal_median,
                    temporal_mean_residual,
                    temporal_median_residual,
                ),
                dim=2,
            )
            raw_delta_flow = bcthw_to_btc(
                self._stage_module(self.flow_prox, k)(btc_to_bcthw(flow_features))
            )
            flow_prox_scale = bounded_positive_scale(
                self.raw_flow_prox_scale[k], self.cfg.unfolding_log_scale
            )
            # Scale the raw proximal proposal before the smooth pixel bound so
            # max_flow_update remains a hard semantic bound. At scale=1 this is
            # bit-for-bit the same expression as the v2 baseline.
            delta_flow = bounded_pixel_update(
                raw_delta_flow * flow_prox_scale, self.cfg.max_flow_update
            )
            flow = clamp_identity_grad(
                flow_dc + delta_flow, -self.cfg.max_flow, self.cfg.max_flow
            )

            # A spatially varying flow is inverted numerically, never by -flow.
            inverse_flow = self._invert(flow)

            # Approximate image-space adjoint/data consistency on the clear grid.
            # Use a gradient-scaled copy of flow here. Forward values are
            # identical to v4; only the image->flow backward coupling changes.
            image_flow = scale_gradient(flow, image_to_flow_grad_scale)
            image_inverse_flow = self._invert(image_flow)
            image_y_hat = warp_sequence(x, image_flow)
            image_residual = image_y_hat - degraded
            adjoint_residual = warp_sequence(image_residual, image_inverse_flow)
            image_step = F.softplus(self.raw_image_steps[k])
            image_precond = bounded_positive_scale(
                self.raw_image_precond[k], self.cfg.unfolding_log_scale
            ).view(1, 1, 3, 1, 1)
            x_dc = x - image_step * image_precond * adjoint_residual

            inverse_warped_y = warp_sequence(degraded, image_inverse_flow)
            aligned_mean = inverse_warped_y.mean(dim=1, keepdim=True).expand_as(inverse_warped_y)
            aligned_median = (
                inverse_warped_y.median(dim=1, keepdim=True).values.expand_as(inverse_warped_y)
            )
            image_features = torch.cat(
                (
                    x_dc,
                    x,
                    inverse_warped_y,
                    adjoint_residual,
                    aligned_mean,
                    aligned_median,
                ),
                dim=2,
            )
            delta_x = bcthw_to_btc(
                self._stage_module(self.image_prox, k)(btc_to_bcthw(image_features))
            )
            image_prox_scale = bounded_positive_scale(
                self.raw_image_prox_scale[k], self.cfg.unfolding_log_scale
            )
            x = torch.clamp(x_dc + image_prox_scale * delta_x, 0.0, 1.0)

            if return_all:
                x_stages.append(x)
                flow_stages.append(flow)
                inverse_flow_stages.append(inverse_flow)
                synth_stages.append(warp_sequence(x, flow))
                inverse_warped_stages.append(inverse_warped_y)

        out: Dict[str, torch.Tensor | List[torch.Tensor]] = {
            "restored": x,
            "flow": flow,
            "inverse_flow": inverse_flow,
            "synthesized": warp_sequence(x, flow),
            "inverse_warped": warp_sequence(degraded, inverse_flow),
            "flow_direction": FLOW_DIRECTION,
        }
        if return_all:
            out.update(
                {
                    "restored_stages": x_stages,
                    "flow_stages": flow_stages,
                    "inverse_flow_stages": inverse_flow_stages,
                    "synth_stages": synth_stages,
                    "inverse_warped_stages": inverse_warped_stages,
                }
            )
        return out
