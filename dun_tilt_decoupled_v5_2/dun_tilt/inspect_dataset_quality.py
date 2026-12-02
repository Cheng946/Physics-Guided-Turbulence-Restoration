from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

try:
    from .data import TiltSequenceDataset
    from .losses import endpoint_error
    from .model import invert_degraded_to_clear_flow, warp_sequence
except ImportError:  # Allows: python inspect_dataset_quality.py
    from data import TiltSequenceDataset
    from losses import endpoint_error
    from model import invert_degraded_to_clear_flow, warp_sequence


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser("Inspect alignment quality and attainable restoration headroom")
    # p.add_argument("--list_file", default="/media/aiofm/F/2026OnlyTiltFlow/15e-16/Input_25/train.txt")
    p.add_argument("--list_file", default="/media/aiofm/F/2026OnlyTiltFlow/15e-16/Input_25/val.txt")
    p.add_argument("--clip_len", type=int, default=5)
    p.add_argument("--crop_size", type=int, default=256)
    p.add_argument("--samples", type=int, default=64)
    p.add_argument("--path_prefix_old", default="")
    p.add_argument("--path_prefix_new", default="")
    p.add_argument("--inverse_iterations", type=int, default=10)
    p.add_argument("--inverse_relaxation", type=float, default=0.8)
    p.add_argument("--max_flow", type=float, default=24.0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--json_out", default="")
    return p.parse_args()


def psnr_per_sample(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    mse = (x.float() - y.float()).square().flatten(1).mean(1)
    return -10.0 * torch.log10(mse.clamp_min(1e-10))


def masked_mae(x: torch.Tensor, y: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    expanded = mask.expand_as(x).to(x.dtype)
    return ((x - y).abs() * expanded).sum() / expanded.sum().clamp_min(1.0)


@torch.no_grad()
def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    dataset = TiltSequenceDataset(
        args.list_file,
        clip_len=args.clip_len,
        crop_size=args.crop_size,
        training=False,
        path_prefix_old=args.path_prefix_old,
        path_prefix_new=args.path_prefix_new,
        max_samples=args.samples if args.samples > 0 else None,
        validate_metadata=True,
    )

    totals = {
        "input_psnr": 0.0,
        "oracle_inverse_psnr": 0.0,
        "gt_reprojection_mae": 0.0,
        "zero_flow_epe": 0.0,
        "flow_abs_mean": 0.0,
        "flow_global_translation_magnitude": 0.0,
        "flow_residual_epe_after_global_removal": 0.0,
        "valid_ratio": 0.0,
    }

    count = min(len(dataset), args.samples) if args.samples > 0 else len(dataset)
    for index in range(count):
        sample = dataset[index]
        clean = sample["clean"].unsqueeze(0).to(device)
        degraded = sample["degraded"].unsqueeze(0).to(device)
        flow = sample["flow"].unsqueeze(0).to(device)
        valid = sample["valid_mask"].unsqueeze(0).to(device)

        reprojection = warp_sequence(clean, flow)
        inverse = invert_degraded_to_clear_flow(
            flow,
            iterations=args.inverse_iterations,
            relaxation=args.inverse_relaxation,
            max_flow=args.max_flow,
        )
        oracle = warp_sequence(degraded, inverse)

        spatial_mean = flow.mean(dim=(-2, -1), keepdim=True)
        residual_flow = flow - spatial_mean
        global_magnitude = torch.sqrt(spatial_mean.square().sum(dim=2) + 1e-6).mean()

        totals["input_psnr"] += float(psnr_per_sample(degraded, clean).mean())
        totals["oracle_inverse_psnr"] += float(psnr_per_sample(oracle, clean).mean())
        totals["gt_reprojection_mae"] += float(masked_mae(reprojection, degraded, valid))
        totals["zero_flow_epe"] += float(endpoint_error(torch.zeros_like(flow), flow))
        totals["flow_abs_mean"] += float(flow.abs().mean())
        totals["flow_global_translation_magnitude"] += float(global_magnitude)
        totals["flow_residual_epe_after_global_removal"] += float(
            endpoint_error(torch.zeros_like(residual_flow), residual_flow)
        )
        totals["valid_ratio"] += float(valid.mean())

    result = {key: value / max(count, 1) for key, value in totals.items()}
    result["samples"] = count
    result["oracle_gain_db"] = result["oracle_inverse_psnr"] - result["input_psnr"]
    result["global_flow_fraction"] = (
        result["flow_global_translation_magnitude"] / max(result["zero_flow_epe"], 1e-8)
    )

    print(json.dumps(result, indent=2, ensure_ascii=False))
    print()
    print("Interpretation:")
    print("- gt_reprojection_mae should be near image quantization error; a large value means flow/data mismatch.")
    print("- oracle_gain_db is the approximate restoration headroom available from the stored flow and warp model.")
    print("- global_flow_fraction near 1 means much of the target is a global shift, which is hard to infer absolutely from degraded-only clips.")
    print("- compare future val_flow_epe with zero_flow_epe; a ratio near 1 means the model is still a zero-flow baseline.")

    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
