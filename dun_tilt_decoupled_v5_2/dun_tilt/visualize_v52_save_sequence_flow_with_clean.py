#!/usr/bin/env python3
"""
Visualize a test-set sample from DUN-Tilt v5.2.

The figure contains:
  1) Full degraded input with the selected ROI marked.
  2) Full restored result with the same ROI marked.
  3) Enlarged degraded ROI.
  4) Enlarged restored ROI.
  5) Estimated degraded->clear displacement flow in HSV form.
  6) Optional GT clean ROI for reference.

Flow convention of v5.2:
    clear_xy = degraded_xy + flow_xy
    flow[:,0] = dx, flow[:,1] = dy

Example:
python visualize_test_regions.py \
    --project_dir /path/to/dun_tilt_decoupled_v5_2/dun_tilt \
    --checkpoint /path/to/best.pt \
    --test_list /path/to/test.txt \
    --sample_index 10 \
    --frame 2 \
    --roi 80 60 128 128 \
    --output /path/to/test_region_vis.png \
    --weights ema \
    --device cuda
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


def load_project_modules(project_dir: str):
    """Import the v5.2 test/model modules from the supplied project directory."""
    project_dir = str(Path(project_dir).resolve())
    if project_dir not in sys.path:
        sys.path.insert(0, project_dir)

    # The repository's test script contains the deterministic test dataset.
    import dun_tilt_test_partial as test_mod
    from dun_tilt_test_partial import build_model_from_checkpoint, load_torch_checkpoint

    return test_mod, build_model_from_checkpoint, load_torch_checkpoint


def parse_args():
    p = argparse.ArgumentParser(
        description="Visualize input/restored ROI and estimated v5.2 displacement flow."
    )
    p.add_argument(
        "--project_dir",
        default="/path/to/dun_tilt_decoupled_v5_2/dun_tilt",
        help="Directory containing model.py and dun_tilt_test_partial.py",
    )
    p.add_argument("--checkpoint", default="/media/aiofm/F/2026_09_03_UnfoldingNet_Train_Test/best.pt", help="Path to best.pt/last.pt")
    p.add_argument("--test_list", default="/media/aiofm/F/2026OnlyTiltFlow/15e-16/Input_25/test.txt", help="Test txt used by v5.2")
    p.add_argument(
        "--sample_index",
        type=int,
        default=500,
        help="Original non-empty-line index in the test list",
    )
    p.add_argument(
        "--frame",
        type=int,
        default=2,
        help="Frame inside the selected clip; -1 uses the center frame",
    )
    p.add_argument(
        "--clip_len",
        type=int,
        default=5,
        help="Clip length; use the same value as testing/training",
    )
    p.add_argument(
        "--test_crop_size",
        type=int,
        default=256,
        help="Deterministic center crop before selecting the visualization ROI; 0=full",
    )
    p.add_argument(
        "--roi",
        type=int,
        nargs=4,
        metavar=("X", "Y", "W", "H"),
        default=(80, 60, 128, 128),
        help="ROI in pixels after test_crop_size: left top width height",
    )
    p.add_argument(
        "--output",
        default="/media/aiofm/F/2026_09_03_UnfoldingNet_Train_Test/test_results/visualize_results",
        help="Output PNG path",
    )
    p.add_argument(
        "--weights",
        choices=["auto", "model", "ema"],
        default="auto",
        help="Checkpoint weights; auto prefers EMA when available",
    )
    p.add_argument("--device", default="cuda", help="auto, cuda, cuda:0, or cpu")
    p.add_argument(
        "--amp",
        choices=["auto", "fp16", "bf16", "none"],
        default="none",
        help="AMP mode. none is recommended for publication figures.",
    )
    p.add_argument(
        "--list_format",
        choices=["auto", "clean_degraded", "clean_degraded_flow"],
        default="auto",
    )
    p.add_argument("--path_prefix_old", default="")
    p.add_argument("--path_prefix_new", default="")
    p.add_argument(
        "--flow_vmax",
        type=float,
        default=0.0,
        help="Fixed flow color scale in pixels; 0=use the selected ROI percentile.",
    )
    p.add_argument(
        "--show_gt",
        action="store_true",
        help="Show the ground-truth clean ROI if the test list contains it.",
    )
    p.add_argument(
        "--show_vectors",
        action="store_true",
        help="Overlay sparse displacement vectors on the flow panel.",
    )
    p.add_argument(
        "--vector_step",
        type=int,
        default=16,
        help="Spacing of flow vectors in pixels.",
    )
    return p.parse_args()


def choose_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name.startswith("cuda") and not torch.cuda.is_available():
        print("CUDA unavailable; falling back to CPU.")
        return torch.device("cpu")
    return torch.device(name)


def amp_context(device: torch.device, mode: str):
    from contextlib import nullcontext

    if mode == "none":
        return nullcontext()
    dtype = torch.float16 if mode == "fp16" else torch.bfloat16
    return torch.autocast(device_type=device.type, dtype=dtype)


def tensor_rgb(x: torch.Tensor) -> np.ndarray:
    """[3,H,W] tensor in [0,1] -> HxWx3 numpy."""
    return (
        x.detach().float().clamp(0, 1).permute(1, 2, 0).cpu().numpy()
    )



def save_rgb_image(tensor_img: torch.Tensor, path: Path):
    """Save a single RGB tensor image."""
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.imsave(path, tensor_rgb(tensor_img))


def save_all_frame_rois(degraded_clip, restored_clip, roi, output_dir: Path, sample_id):
    """
    Save ROI regions of all input frames separately.
    degraded_clip/restored_clip: [T,C,H,W]
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    for i in range(degraded_clip.shape[0]):
        degraded_roi = crop_roi(degraded_clip[i].cpu(), roi)
        restored_roi = crop_roi(restored_clip[i].cpu(), roi)

        save_rgb_image(
            degraded_roi,
            output_dir / f"sample_{sample_id}_frame_{i:02d}_degraded_roi.png"
        )
        save_rgb_image(
            restored_roi,
            output_dir / f"sample_{sample_id}_frame_{i:02d}_restored_roi.png"
        )

        print(
            f"Saved frame {i}: "
            f"{output_dir / f'sample_{sample_id}_frame_{i:02d}_degraded_roi.png'}"
        )




def save_flow_colorbar(vmax: float, path: Path):
    """Save standalone flow direction/magnitude colorbar."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(4, 4))
    draw_flow_colorwheel(ax, vmax)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_flow_sequence(flow_clip, output_dir: Path, sample_id, roi, vmax):
    """
    Save all estimated flow fields.

    flow_clip: [T,2,H,W]
    """
    flow_dir = output_dir / "flow"
    flow_dir.mkdir(parents=True, exist_ok=True)
    npy_dir = output_dir / "flow_numpy"
    npy_dir.mkdir(parents=True, exist_ok=True)

    for i in range(flow_clip.shape[0]):
        flow_roi = crop_roi(flow_clip[i].cpu(), roi)
        flow_np = flow_roi.permute(1, 2, 0).numpy()

        np.save(npy_dir / f"frame{i}.npy", flow_np)

        flow_rgb, _ = flow_to_hsv_rgb(flow_np, vmax)
        plt.imsave(flow_dir / f"flow{i}.png", flow_rgb)

    save_flow_colorbar(vmax, output_dir / "flow_colorbar.png")


def flow_to_hsv_rgb(flow: np.ndarray, vmax: float):
    """
    Visualize flow as HSV:
      hue       = direction
      saturation= 1
      value     = normalized magnitude

    v5.2 flow is degraded->clear:
      clear_xy = degraded_xy + flow_xy
    """
    dx = flow[..., 0]
    dy = flow[..., 1]
    mag = np.sqrt(dx * dx + dy * dy)

    # atan2 convention: hue follows the 2-D displacement direction.
    angle = np.arctan2(dy, dx)
    hue = (angle + np.pi) / (2.0 * np.pi)

    value = np.clip(mag / max(vmax, 1e-8), 0.0, 1.0)
    hsv = np.stack(
        [hue, np.ones_like(hue), value],
        axis=-1,
    )

    # Avoid importing colorsys pixel-by-pixel; use matplotlib's HSV colormap.
    rgb = plt.get_cmap("hsv")(hue)[..., :3]
    # Mix in magnitude as brightness.
    rgb = rgb * value[..., None]
    return rgb, mag


def draw_flow_colorwheel(ax, vmax: float):
    """Add a compact direction/magnitude legend to the flow panel."""
    n = 256
    x = np.linspace(-vmax, vmax, n)
    y = np.linspace(-vmax, vmax, n)
    xx, yy = np.meshgrid(x, y)
    flow = np.stack([xx, yy], axis=-1)
    rgb, mag = flow_to_hsv_rgb(flow, vmax)

    # Mask outside the vmax circle.
    mask = mag > vmax
    rgb[mask] = 1.0
    ax.imshow(rgb, extent=[-vmax, vmax, -vmax, vmax], origin="lower")
    ax.set_xlabel(r"$d_x$ (pixel)")
    ax.set_ylabel(r"$d_y$ (pixel)")
    ax.set_title(f"Flow direction / magnitude\nrange: ±{vmax:.2f} px")


def get_visual_sample(dataset, sample_index: int):
    # The project's dataset stores original test-list indices in dataset_indices.
    matches = [
        i for i, idx in enumerate(dataset.dataset_indices)
        if int(idx) == int(sample_index)
    ]
    if not matches:
        raise IndexError(
            f"sample_index={sample_index} not selected by dataset. "
            f"Selected range: {dataset.dataset_indices[0]}..{dataset.dataset_indices[-1]}"
        )
    return dataset[matches[0]], matches[0]


def crop_roi(x: torch.Tensor, roi):
    """Crop [C,H,W] or [H,W] using x,y,w,h."""
    left, top, width, height = [int(v) for v in roi]
    if width <= 0 or height <= 0:
        raise ValueError("ROI width and height must be positive")
    h, w = x.shape[-2:]
    if left < 0 or top < 0 or left + width > w or top + height > h:
        raise ValueError(
            f"ROI {roi} exceeds image size W={w}, H={h}"
        )
    return x[..., top:top + height, left:left + width]


def main():
    args = parse_args()

    test_mod, build_model_from_checkpoint, load_torch_checkpoint = load_project_modules(
        args.project_dir
    )

    device = choose_device(args.device)
    checkpoint = load_torch_checkpoint(args.checkpoint)
    model, model_cfg, weights_used = build_model_from_checkpoint(
        checkpoint,
        allow_legacy_checkpoint=False,
        weights=args.weights,
    )
    model = model.to(device).eval()

    checkpoint_args = checkpoint.get("args", {}) if isinstance(checkpoint, dict) else {}
    clip_len = args.clip_len if args.clip_len > 0 else int(
        checkpoint_args.get("clip_len", 5)
    )

    dataset = test_mod.TiltTestDataset(
        list_file=args.test_list,
        clip_len=clip_len,
        crop_size=args.test_crop_size,
        list_format=args.list_format,
        path_prefix_old=args.path_prefix_old,
        path_prefix_new=args.path_prefix_new,
        sample_start=0,
        max_samples=max(args.sample_index + 1, 1),
    )

    item, dataset_position = get_visual_sample(dataset, args.sample_index)

    degraded = item["degraded"].unsqueeze(0).to(device)
    frame = args.frame if args.frame >= 0 else clip_len // 2
    if not 0 <= frame < degraded.size(1):
        raise ValueError(
            f"frame={frame} outside [0,{degraded.size(1)-1}]"
        )

    with torch.inference_mode():
        with amp_context(device, args.amp):
            outputs = model(degraded, return_all=False)

    restored_all = outputs["restored"].float().clamp(0, 1)[0].cpu()

    sample_dir = Path(args.output).with_suffix("") / f"sample_{item['sample_id']}"

    # Save all degraded and restored frames separately.
    degraded_dir = sample_dir / "degraded"
    restored_dir = sample_dir / "restored"
    clean_dir = sample_dir / "clean"

    degraded_dir.mkdir(parents=True, exist_ok=True)
    restored_dir.mkdir(parents=True, exist_ok=True)

    has_clean = "clean" in item
    if has_clean:
        clean_dir.mkdir(parents=True, exist_ok=True)

    for i in range(item["degraded"].shape[0]):
        save_rgb_image(
            item["degraded"][i].cpu(),
            degraded_dir / f"frame{i}.png"
        )

        save_rgb_image(
            restored_all[i],
            restored_dir / f"frame{i}.png"
        )

        if has_clean:
            save_rgb_image(
                item["clean"][i].cpu(),
                clean_dir / f"frame{i}.png"
            )

    flow_all = outputs["flow"].float()[0].cpu()

    flow_mag_all = torch.sqrt(
        flow_all[:, 0] ** 2 + flow_all[:, 1] ** 2
    )

    if args.flow_vmax > 0:
        flow_vmax_all = float(args.flow_vmax)
    else:
        flow_vmax_all = float(torch.quantile(flow_mag_all, 0.99))
        flow_vmax_all = max(flow_vmax_all, 1e-3)

    save_flow_sequence(
        flow_all,
        sample_dir,
        item["sample_id"],
        args.roi,
        flow_vmax_all
    )

    restored = restored_all[frame]
    degraded_frame = item["degraded"][frame].cpu()
    flow_frame = flow_all[frame]

    clean_frame = None
    if args.show_gt and "clean" in item:
        clean_frame = item["clean"][frame].cpu()

    input_roi = crop_roi(degraded_frame, args.roi)
    restored_roi = crop_roi(restored, args.roi)
    flow_roi = crop_roi(flow_frame, args.roi)
    clean_roi = crop_roi(clean_frame, args.roi) if clean_frame is not None else None

    flow_np = flow_roi.permute(1, 2, 0).numpy()

    vmax = flow_vmax_all

    flow_rgb, flow_mag = flow_to_hsv_rgb(flow_np, vmax)

    # Figure layout:
    # top row: full input / full restoration
    # bottom row: input ROI / restored ROI / flow / optional GT.
    ncols = 4 if clean_roi is not None else 3
    fig = plt.figure(figsize=(5.0 * ncols, 9.0))
    gs = fig.add_gridspec(2, ncols, height_ratios=[1.0, 1.15])

    # Full images with the ROI marked.
    ax = fig.add_subplot(gs[0, 0])
    ax.imshow(tensor_rgb(degraded_frame))
    ax.add_patch(
        Rectangle(
            (args.roi[0], args.roi[1]),
            args.roi[2],
            args.roi[3],
            fill=False,
            linewidth=2.0,
        )
    )
    ax.set_title("Turbulence-degraded input")
    ax.axis("off")

    ax = fig.add_subplot(gs[0, 1])
    ax.imshow(tensor_rgb(restored))
    ax.add_patch(
        Rectangle(
            (args.roi[0], args.roi[1]),
            args.roi[2],
            args.roi[3],
            fill=False,
            linewidth=2.0,
        )
    )
    ax.set_title("Restored image")
    ax.axis("off")

    # Put the flow color wheel in the remaining top-row space.
    ax = fig.add_subplot(gs[0, 2:])
    draw_flow_colorwheel(ax, vmax)
    ax.set_aspect("equal")

    # Enlarged ROI panels.
    ax = fig.add_subplot(gs[1, 0])
    ax.imshow(tensor_rgb(input_roi))
    ax.set_title("Input ROI")
    ax.axis("off")

    ax = fig.add_subplot(gs[1, 1])
    ax.imshow(tensor_rgb(restored_roi))
    ax.set_title("Restored ROI")
    ax.axis("off")

    ax = fig.add_subplot(gs[1, 2])
    ax.imshow(flow_rgb, origin="upper")
    ax.set_title(
        "Estimated displacement flow\n"
        r"$\mathbf{F}$: degraded $\rightarrow$ clear"
    )
    ax.axis("off")

    if args.show_vectors:
        h, w = flow_np.shape[:2]
        step = max(1, int(args.vector_step))
        yy, xx = np.mgrid[
            step // 2:h:step,
            step // 2:w:step,
        ]
        u = flow_np[yy, xx, 0]
        v = flow_np[yy, xx, 1]
        ax.quiver(
            xx,
            yy,
            u,
            v,
            angles="xy",
            scale_units="xy",
            scale=1.0,
            width=0.002,
        )

    if clean_roi is not None:
        ax = fig.add_subplot(gs[1, 3])
        ax.imshow(tensor_rgb(clean_roi))
        ax.set_title("Ground-truth clean ROI")
        ax.axis("off")

    sample_id = item["sample_id"]
    mean_mag = float(flow_mag.mean())
    p95_mag = float(np.percentile(flow_mag, 95))

    fig.suptitle(
        f"DUN-Tilt v5.2 | sample={sample_id} | frame={frame} | "
        f"weights={weights_used}\n"
        f"ROI=(x={args.roi[0]}, y={args.roi[1]}, "
        f"w={args.roi[2]}, h={args.roi[3]}) | "
        f"mean |F|={mean_mag:.3f}px, P95 |F|={p95_mag:.3f}px",
        fontsize=14,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved visualization: {output_path.resolve()}")
    if "clean" in item:
        print(f"Saved ground-truth clean images: {(sample_dir / 'clean').resolve()}")
    else:
        print("No clean ground-truth images found in this test sample.")
    print(f"Sample: {sample_id}")
    print(f"Frame: {frame}")
    print(f"Flow convention: degraded -> clear")
    print(f"Flow mean magnitude: {mean_mag:.4f} px")
    print(f"Flow P95 magnitude: {p95_mag:.4f} px")
    print(f"Flow visualization vmax: {vmax:.4f} px")


if __name__ == "__main__":
    main()
