from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

try:
    from .model import FLOW_DIRECTION, DUNTilt, DUNTiltConfig, load_dun_tilt_state_dict_compatible
except ImportError:  # Allows: python infer.py
    from model import FLOW_DIRECTION, DUNTilt, DUNTiltConfig, load_dun_tilt_state_dict_compatible


EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def read_image(path: Path) -> torch.Tensor:
    with Image.open(path) as im:
        arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def save_image(x: torch.Tensor, path: Path) -> None:
    arr = (x.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255.0 + 0.5).astype(np.uint8)
    Image.fromarray(arr).save(path)


def main():
    p = argparse.ArgumentParser("DUN-Tilt inference")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--input_dir", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--clip_len", type=int, default=5)
    p.add_argument("--weights", choices=["auto", "model", "ema"], default="auto")
    p.add_argument("--device", default="cuda")
    p.add_argument("--save_flow_dir", default="", help="Optional directory for predicted degraded->clear .npy flow")
    args = p.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu")
    direction = ckpt.get("flow_direction")
    if direction != FLOW_DIRECTION:
        raise RuntimeError(
            f"Checkpoint flow_direction={direction!r}; expected {FLOW_DIRECTION!r}. "
            "Use a checkpoint trained by the modified project."
        )

    model_cfg = ckpt.get("model_config", {})
    a = ckpt.get("args", {})
    cfg = DUNTiltConfig(
        stages=int(model_cfg.get("stages", a.get("stages", 6))),
        width=int(model_cfg.get("width", a.get("width", 32))),
        prox_depth=int(model_cfg.get("prox_depth", a.get("prox_depth", 4))),
        max_flow=float(model_cfg.get("max_flow", a.get("max_flow", 24.0))),
        max_flow_update=float(model_cfg.get("max_flow_update", a.get("max_flow_update", 4.0))),
        share_prox=bool(model_cfg.get("share_prox", a.get("share_prox", False))),
        inverse_iterations=int(model_cfg.get("inverse_iterations", a.get("inverse_iterations", 5))),
        inverse_relaxation=float(model_cfg.get("inverse_relaxation", a.get("inverse_relaxation", 0.8))),
        unfolding_log_scale=float(model_cfg.get("unfolding_log_scale", a.get("unfolding_log_scale", 0.10))),
    )
    requested_device = args.device
    device = torch.device(requested_device if requested_device.startswith("cpu") or torch.cuda.is_available() else "cpu")
    model = DUNTilt(cfg).to(device)
    if args.weights == "ema":
        if ckpt.get("ema_model") is None:
            raise RuntimeError("--weights ema requested, but checkpoint has no ema_model")
        state_dict = ckpt["ema_model"]
        weights_used = "ema"
    elif args.weights == "model":
        state_dict = ckpt["model"]
        weights_used = "model"
    elif ckpt.get("ema_model") is not None:
        state_dict = ckpt["ema_model"]
        weights_used = "ema"
    else:
        state_dict = ckpt["model"]
        weights_used = "model"
    load_dun_tilt_state_dict_compatible(model, state_dict)
    print(f"weights={weights_used}")
    model.eval()

    paths = sorted([path for path in Path(args.input_dir).iterdir() if path.suffix.lower() in EXTS])
    if not paths:
        raise RuntimeError("No images found")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    flow_dir = Path(args.save_flow_dir) if args.save_flow_dir else None
    if flow_dir is not None:
        flow_dir.mkdir(parents=True, exist_ok=True)

    frames = torch.stack([read_image(path) for path in paths], dim=0)
    n = frames.size(0)
    restored = torch.zeros_like(frames)
    predicted_flow = torch.zeros(n, 2, frames.size(-2), frames.size(-1)) if flow_dir is not None else None

    with torch.inference_mode():
        for center_index in range(n):
            ids = [
                min(max(center_index + j - args.clip_len // 2, 0), n - 1)
                for j in range(args.clip_len)
            ]
            clip = frames[ids].unsqueeze(0).to(device)
            output = model(clip, return_all=False)
            center = args.clip_len // 2
            restored[center_index] = output["restored"][0, center].cpu()
            if predicted_flow is not None:
                predicted_flow[center_index] = output["flow"][0, center].cpu()

    for i, (path, image) in enumerate(zip(paths, restored)):
        save_image(image, out_dir / path.name)
        if predicted_flow is not None and flow_dir is not None:
            np.save(flow_dir / f"{path.stem}_Flow_d2c.npy", predicted_flow[i].numpy().astype(np.float32))


if __name__ == "__main__":
    main()
