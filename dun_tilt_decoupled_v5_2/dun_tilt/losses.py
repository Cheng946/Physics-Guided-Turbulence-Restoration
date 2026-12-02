from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from .model import spatial_gradients, warp_sequence
except ImportError:  # Allows: python train_ddp.py
    from model import spatial_gradients, warp_sequence


def charbonnier(x: torch.Tensor, y: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    return torch.sqrt((x - y).square() + eps * eps).mean()


def masked_charbonnier(
    x: torch.Tensor,
    y: torch.Tensor,
    mask: Optional[torch.Tensor],
    eps: float = 1e-3,
) -> torch.Tensor:
    if mask is None:
        return charbonnier(x, y, eps=eps)
    if mask.ndim != x.ndim:
        raise ValueError(f"mask ndim {mask.ndim} does not match tensor ndim {x.ndim}")
    if mask.shape[:2] != x.shape[:2] or mask.shape[-2:] != x.shape[-2:]:
        raise ValueError(f"mask shape {mask.shape} incompatible with tensor shape {x.shape}")
    if mask.size(2) not in (1, x.size(2)):
        raise ValueError("mask channel dimension must be 1 or match the tensor")
    per_pixel = torch.sqrt((x - y).square() + eps * eps)
    expanded = mask.expand_as(per_pixel).to(per_pixel.dtype)
    return (per_pixel * expanded).sum() / expanded.sum().clamp_min(1.0)


def ssim(x: torch.Tensor, y: torch.Tensor, window: int = 7) -> torch.Tensor:
    """Differentiable global-average SSIM for [B,T,C,H,W]."""
    b, t, c, h, w = x.shape
    x = x.reshape(b * t, c, h, w)
    y = y.reshape(b * t, c, h, w)
    mu_x = F.avg_pool2d(x, window, stride=1, padding=window // 2)
    mu_y = F.avg_pool2d(y, window, stride=1, padding=window // 2)
    sigma_x = F.avg_pool2d(x * x, window, 1, window // 2) - mu_x.square()
    sigma_y = F.avg_pool2d(y * y, window, 1, window // 2) - mu_y.square()
    sigma_xy = F.avg_pool2d(x * y, window, 1, window // 2) - mu_x * mu_y
    c1 = 0.01**2
    c2 = 0.03**2
    score = ((2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)) / (
        (mu_x.square() + mu_y.square() + c1) * (sigma_x + sigma_y + c2) + 1e-8
    )
    return score.mean()


def endpoint_error(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return torch.sqrt((pred - target).square().sum(dim=2) + 1e-6).mean()


def edge_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    px, py = spatial_gradients(pred)
    tx, ty = spatial_gradients(target)
    return charbonnier(px, tx) + charbonnier(py, ty)


def flow_smoothness(flow: torch.Tensor, image: torch.Tensor) -> torch.Tensor:
    fx, fy = spatial_gradients(flow)
    ix, iy = spatial_gradients(image.mean(dim=2, keepdim=True))
    wx = torch.exp(-10.0 * ix.abs())
    wy = torch.exp(-10.0 * iy.abs())
    return (fx.abs() * wx).mean() + (fy.abs() * wy).mean()


class UnfoldingLoss(nn.Module):
    """Decoupled supervised loss for joint flow estimation and restoration.

    The previous implementation used ``warp(restored, predicted_flow)`` for a
    single physics loss. That objective has a trivial co-adaptation solution:
    ``restored == degraded`` and ``predicted_flow == 0``. The two branches can
    therefore reduce the physics term while learning neither the true flow nor
    the clear image.

    This version separates the gradients:

    * ``flow_photo``: ``warp(clean, predicted_flow) -> degraded``. Clean is a
      fixed training target, so this term can only improve the predicted flow.
    * ``image_physics``: ``warp(restored, ground_truth_flow) -> degraded``.
      Ground-truth flow is fixed, so this term can only improve restoration.

    The supervised endpoint error remains the primary flow objective.
    """

    def __init__(
        self,
        w_image: float = 1.0,
        w_ssim: float = 0.2,
        w_edge: float = 0.05,
        w_flow: float = 0.03,
        w_flow_photo: float = 0.2,
        w_image_physics: float = 0.02,
        w_smooth: float = 0.001,
        stage_decay: float = 0.8,
    ) -> None:
        super().__init__()
        self.w_image = w_image
        self.w_ssim = w_ssim
        self.w_edge = w_edge
        self.w_flow = w_flow
        self.w_flow_photo = w_flow_photo
        self.w_image_physics = w_image_physics
        self.w_smooth = w_smooth
        self.stage_decay = stage_decay

    def forward(
        self,
        outputs: Dict,
        clean: torch.Tensor,
        degraded: torch.Tensor,
        flow_gt_degraded_to_clear: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        restored_stages = outputs.get("restored_stages", [outputs["restored"]])
        flow_stages = outputs.get("flow_stages", [outputs["flow"]])
        if len(restored_stages) != len(flow_stages):
            raise ValueError("Stage output lengths are inconsistent")
        n = len(restored_stages)

        total_img = clean.new_tensor(0.0)
        total_ssim = clean.new_tensor(0.0)
        total_edge = clean.new_tensor(0.0)
        total_flow = clean.new_tensor(0.0)
        total_flow_photo = clean.new_tensor(0.0)
        total_image_physics = clean.new_tensor(0.0)
        weight_sum = 0.0

        for i, (x, f_d2c) in enumerate(zip(restored_stages, flow_stages)):
            w = self.stage_decay ** (n - 1 - i)
            weight_sum += w

            total_img = total_img + w * charbonnier(x, clean)
            total_ssim = total_ssim + w * (1.0 - ssim(x, clean))
            total_edge = total_edge + w * edge_loss(x, clean)
            total_flow = total_flow + w * endpoint_error(f_d2c, flow_gt_degraded_to_clear)

            # Flow-only photometric supervision: no learnable restored image can
            # absorb this error and pull the solution toward zero flow.
            degraded_from_clean = warp_sequence(clean, f_d2c)
            total_flow_photo = total_flow_photo + w * masked_charbonnier(
                degraded_from_clean, degraded, valid_mask
            )

            # Image-only physical supervision: use the known training flow so
            # the flow branch cannot lower this term by shrinking toward zero.
            degraded_from_restored = warp_sequence(x, flow_gt_degraded_to_clear.detach())
            total_image_physics = total_image_physics + w * masked_charbonnier(
                degraded_from_restored, degraded, valid_mask
            )

        total_img = total_img / weight_sum
        total_ssim = total_ssim / weight_sum
        total_edge = total_edge / weight_sum
        total_flow = total_flow / weight_sum
        total_flow_photo = total_flow_photo / weight_sum
        total_image_physics = total_image_physics / weight_sum
        smooth = flow_smoothness(outputs["flow"], degraded)

        total = (
            self.w_image * total_img
            + self.w_ssim * total_ssim
            + self.w_edge * total_edge
            + self.w_flow * total_flow
            + self.w_flow_photo * total_flow_photo
            + self.w_image_physics * total_image_physics
            + self.w_smooth * smooth
        )
        valid_ratio = (
            valid_mask.float().mean().detach() if valid_mask is not None else clean.new_tensor(1.0)
        )
        return {
            "loss": total,
            "image": total_img.detach(),
            "ssim_loss": total_ssim.detach(),
            "edge": total_edge.detach(),
            "flow_epe": total_flow.detach(),
            "flow_photo": total_flow_photo.detach(),
            "image_physics": total_image_physics.detach(),
            # Compatibility alias for older progress parsers.
            "physics": total_image_physics.detach(),
            "flow_smooth": smooth.detach(),
            "valid_ratio": valid_ratio,
        }
