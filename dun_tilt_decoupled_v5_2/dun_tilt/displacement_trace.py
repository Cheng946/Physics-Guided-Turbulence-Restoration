"""Forward copied from bundled model, with an observational callback only.
Original model and checkpoint parameter names are unchanged.
"""
from typing import Dict, List
import torch
import torch.nn.functional as F
from .model import *

class DisplacementTrace(DUNTilt):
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
            flow_before = flow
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

            if getattr(self, 'trace_callback', None) is not None:
                self.trace_callback(k + 1, x, flow_before, flow_dc,
                                    delta_flow, flow_dc + delta_flow, flow)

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
