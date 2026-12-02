from __future__ import annotations

import argparse
import csv
import json
import re
from contextlib import nullcontext
from itertools import islice
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
from torch.utils.data import DataLoader, Dataset

try:
    from .confidence import confidence_intervals
    from .lpips_metrics import LPIPSMetric,lpips_per_frame
    from .model import FLOW_DIRECTION, DUNTilt, DUNTiltConfig, load_dun_tilt_state_dict_compatible
except ImportError:  # Allows: python test.py
    from confidence import confidence_intervals
    from lpips_metrics import LPIPSMetric,lpips_per_frame
    from model import FLOW_DIRECTION, DUNTilt, DUNTiltConfig, load_dun_tilt_state_dict_compatible


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        "Test a trained DUN-Tilt network and calculate PSNR/SSIM"
    )
    p.add_argument("--checkpoint", default="/media/aiofm/F/2026_09_03_UnfoldingNet_Train_Test/last.pt", help="Path to best.pt or last.pt")
    p.add_argument(
        "--weights",
        choices=["auto", "model", "ema"],
        default="auto",
        help="auto prefers ema_model when present; model uses raw weights.",
    )
    p.add_argument(
        "--disable_flow_buckets",
        action="store_true",
        help="Skip GT-flow magnitude bucket metrics even when the test list contains flow files.",
    )
    p.add_argument(
        "--test_list",
        default="/media/aiofm/F/2026OnlyTiltFlow/15e-16/Input_25/test.txt",
        help=(
            "Test txt. Each line may be N clean + N degraded paths, or the training "
            "format N clean + N degraded + N flow paths."
        ),
    )
    p.add_argument("--output_dir", default="/media/aiofm/F/2026_09_03_UnfoldingNet_Train_Test/test_results")
    p.add_argument(
        "--list_format",
        choices=["auto", "clean_degraded", "clean_degraded_flow"],
        default="auto",
    )
    p.add_argument(
        "--clip_len",
        type=int,
        default=5,
        help="0 reads clip_len from checkpoint args (fallback: 5)",
    )
    p.add_argument(
        "--test_crop_size",
        type=int,
        default=256,
        help="0 evaluates the full image; otherwise use a deterministic center crop",
    )
    p.add_argument("--metric_border", type=int, default=0, help="Ignore this many border pixels")
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument(
        "--sample_start",
        type=int,
        default=0,
        help="Zero-based index of the first non-empty sample in the test list",
    )
    p.add_argument(
        "--max_samples",
        type=int,
        default=100000,
        help="Maximum number of test samples to load; <=0 loads all samples after sample_start",
    )
    p.add_argument("--path_prefix_old", default="")
    p.add_argument("--path_prefix_new", default="")
    p.add_argument("--device", default="cuda", help="auto, cuda, cuda:0, or cpu")
    p.add_argument("--amp", choices=["auto", "fp16", "bf16", "none"], default="fp16")
    p.add_argument(
        "--example_index",
        type=int,
        default=-1,
        help=(
            "Original zero-based test-list index used to create comparison.png; "
            "-1 uses the first loaded sample"
        ),
    )
    p.add_argument(
        "--example_frame",
        type=int,
        default=-1,
        help="Frame inside the selected clip; -1 uses the center frame",
    )
    p.add_argument(
        "--save_outputs",
        default="/media/aiofm/F/2026_09_03_UnfoldingNet_Train_Test/test_results",
        help="Save every restored test frame under output_dir/restored",
    )
    p.add_argument(
        "--allow_legacy_checkpoint",
        action="store_true",
        help="Allow a checkpoint without flow_direction metadata (use only after manual verification)",
    )
    p.add_argument('--lpips_space',choices=['gray','rgb'],default='rgb')
    p.add_argument('--lpips_net',choices=['alex','vgg'],default='alex')
    p.add_argument('--lpips_backbone_weights',default=''); p.add_argument('--lpips_linear_weights',default='')
    p.add_argument('--lpips_batch_size',type=int,default=1)
    p.add_argument('--skip_lpips',action='store_true')
    p.add_argument('--ci_bootstrap', type=int, default=5000, help='Sequence bootstrap repetitions (>=100)')
    p.add_argument('--ci_seed', type=int, default=3407)
    p.add_argument('--log_every',type=int,default=1,help='Print every N data batches')
    return p.parse_args()


def read_rgb(path: str) -> torch.Tensor:
    with Image.open(path) as image:
        array = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1).contiguous()


def read_flow(path: str) -> torch.Tensor:
    flow = np.load(path, allow_pickle=False).astype(np.float32, copy=False)
    if flow.ndim == 3 and flow.shape[0] == 2:
        pass
    elif flow.ndim == 3 and flow.shape[-1] == 2:
        flow = np.transpose(flow, (2, 0, 1))
    else:
        raise ValueError(f"Unsupported flow shape {flow.shape} in {path}")
    if not np.isfinite(flow).all():
        raise ValueError(f"Flow contains NaN/Inf: {path}")
    return torch.from_numpy(np.ascontiguousarray(flow)).contiguous()


class TiltTestDataset(Dataset):
    """Deterministic test reader compatible with the project's txt layout.

    Supported line formats:
      1) N clean image paths + N degraded image paths
      2) N clean image paths + N degraded image paths + N flow .npy paths

    When the list contains flow files, v5.2 also loads the selected GT flows and
    reports per-frame EPE plus flow-magnitude buckets. When a sequence is longer
    than ``clip_len``, the center clip is evaluated,
    matching the validation behavior in ``data.py``.
    """

    def __init__(
        self,
        list_file: str,
        clip_len: int,
        crop_size: int = 0,
        list_format: str = "auto",
        path_prefix_old: str = "",
        path_prefix_new: str = "",
        sample_start: int = 0,
        max_samples: int = 100,
    ) -> None:
        super().__init__()
        self.list_file = str(list_file)
        self.clip_len = int(clip_len)
        self.crop_size = int(crop_size)
        self.list_format = list_format
        self.path_prefix_old = path_prefix_old
        self.path_prefix_new = path_prefix_new

        if self.clip_len < 1:
            raise ValueError("clip_len must be >= 1")
        if self.crop_size < 0:
            raise ValueError("test_crop_size must be >= 0")
        if sample_start < 0:
            raise ValueError("sample_start must be >= 0")

        # Read only the requested portion of the list instead of materializing
        # every test entry. Indices refer to non-empty lines in the original list.
        with open(self.list_file, "r", encoding="utf-8") as f:
            non_empty_lines = (line.strip() for line in f if line.strip())
            indexed_lines = enumerate(non_empty_lines)
            stop = None if max_samples <= 0 else sample_start + max_samples
            self.samples = list(islice(indexed_lines, sample_start, stop))

        if not self.samples:
            limit_text = "all remaining" if max_samples <= 0 else str(max_samples)
            raise RuntimeError(
                f"No samples selected from {self.list_file}: "
                f"sample_start={sample_start}, max_samples={limit_text}"
            )

        self.sample_start = int(sample_start)
        self.max_samples = int(max_samples)
        self.dataset_indices = [original_index for original_index, _ in self.samples]

    def __len__(self) -> int:
        return len(self.samples)

    def _rewrite(self, path: str) -> str:
        if self.path_prefix_old:
            path = path.replace(self.path_prefix_old, self.path_prefix_new, 1)
        return path

    def _detect_format(self, tokens: Sequence[str]) -> str:
        if self.list_format != "auto":
            return self.list_format

        if len(tokens) % 3 == 0:
            n = len(tokens) // 3
            last_third = tokens[2 * n :]
            if last_third and all(Path(path).suffix.lower() == ".npy" for path in last_third):
                return "clean_degraded_flow"
        if len(tokens) % 2 == 0:
            return "clean_degraded"
        raise ValueError(
            f"Cannot infer test-list format from {len(tokens)} tokens. "
            "Set --list_format explicitly."
        )

    def _parse(self, line: str) -> Tuple[List[str], List[str], List[str] | None]:
        tokens = line.split()
        fmt = self._detect_format(tokens)
        divisor = 3 if fmt == "clean_degraded_flow" else 2
        if len(tokens) % divisor != 0:
            raise ValueError(f"Line has {len(tokens)} tokens, incompatible with {fmt}")
        n = len(tokens) // divisor
        if n < self.clip_len:
            raise ValueError(f"Sequence length {n} is shorter than clip_len={self.clip_len}")

        clean = [self._rewrite(path) for path in tokens[:n]]
        degraded = [self._rewrite(path) for path in tokens[n : 2 * n]]
        flow = (
            [self._rewrite(path) for path in tokens[2 * n : 3 * n]]
            if fmt == "clean_degraded_flow"
            else None
        )
        return clean, degraded, flow

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor | str | int]:
        original_index, line = self.samples[index]
        clean_paths, degraded_paths, flow_paths = self._parse(line)
        n = len(clean_paths)
        start = max((n - self.clip_len) // 2, 0)
        stop = start + self.clip_len

        selected_clean = clean_paths[start:stop]
        selected_degraded = degraded_paths[start:stop]
        clean = torch.stack([read_rgb(path) for path in selected_clean], dim=0)
        degraded = torch.stack([read_rgb(path) for path in selected_degraded], dim=0)
        flow = None
        if flow_paths is not None:
            selected_flow = flow_paths[start:stop]
            flow = torch.stack([read_flow(path) for path in selected_flow], dim=0)

        if clean.shape != degraded.shape:
            raise ValueError(f"Image shape mismatch: clean={clean.shape}, degraded={degraded.shape}")

        _, _, h, w = clean.shape
        if self.crop_size > 0:
            cs = self.crop_size
            if h < cs or w < cs:
                raise ValueError(f"test_crop_size={cs} exceeds image size {(h, w)}")
            top = (h - cs) // 2
            left = (w - cs) // 2
            clean = clean[..., top : top + cs, left : left + cs]
            degraded = degraded[..., top : top + cs, left : left + cs]
            if flow is not None:
                flow = flow[..., top : top + cs, left : left + cs]

        item = {
            "clean": clean.contiguous(),
            "degraded": degraded.contiguous(),
            "sample_id": f"{Path(self.list_file).stem}:{original_index}",
            "dataset_index": original_index,
        }
        if flow is not None:
            item["flow"] = flow.contiguous()
        return item


def load_torch_checkpoint(path: str) -> dict:
    # Explicitly request the full project checkpoint on new PyTorch releases,
    # while retaining compatibility with older releases lacking weights_only.
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def build_model_from_checkpoint(
    checkpoint: dict, allow_legacy_checkpoint: bool, weights: str = "auto"
) -> Tuple[DUNTilt, DUNTiltConfig, str]:
    direction = checkpoint.get("flow_direction")
    if direction != FLOW_DIRECTION:
        if not (allow_legacy_checkpoint and direction is None):
            raise RuntimeError(
                f"Checkpoint flow_direction={direction!r}; expected {FLOW_DIRECTION!r}. "
                "Use a checkpoint produced by this modified project, or pass "
                "--allow_legacy_checkpoint only after checking the convention manually."
            )

    model_cfg = checkpoint.get("model_config", {})
    train_args = checkpoint.get("args", {})
    cfg = DUNTiltConfig(
        stages=int(model_cfg.get("stages", train_args.get("stages", 6))),
        width=int(model_cfg.get("width", train_args.get("width", 32))),
        prox_depth=int(model_cfg.get("prox_depth", train_args.get("prox_depth", 4))),
        max_flow=float(model_cfg.get("max_flow", train_args.get("max_flow", 24.0))),
        max_flow_update=float(
            model_cfg.get("max_flow_update", train_args.get("max_flow_update", 4.0))
        ),
        share_prox=bool(model_cfg.get("share_prox", train_args.get("share_prox", False))),
        inverse_iterations=int(
            model_cfg.get("inverse_iterations", train_args.get("inverse_iterations", 5))
        ),
        inverse_relaxation=float(
            model_cfg.get("inverse_relaxation", train_args.get("inverse_relaxation", 0.8))
        ),
        unfolding_log_scale=float(
            model_cfg.get("unfolding_log_scale", train_args.get("unfolding_log_scale", 0.10))
        ),
    )

    model = DUNTilt(cfg)
    if weights == "ema":
        if checkpoint.get("ema_model") is None:
            raise RuntimeError("--weights ema requested, but checkpoint has no ema_model")
        state_dict = checkpoint["ema_model"]
        weights_used = "ema"
    elif weights == "model":
        state_dict = checkpoint.get("model", checkpoint)
        weights_used = "model"
    else:
        if checkpoint.get("ema_model") is not None:
            state_dict = checkpoint["ema_model"]
            weights_used = "ema"
        else:
            state_dict = checkpoint.get("model", checkpoint)
            weights_used = "model"
    missing_v4, ignored_v3 = load_dun_tilt_state_dict_compatible(model, state_dict)
    if missing_v4:
        print(f"[checkpoint compatibility] initialized compatible v4/v5 identity parameters: {missing_v4}")
    if ignored_v3:
        print(f"[checkpoint compatibility] ignored experimental v3-only parameters: {ignored_v3}")
    return model, cfg, weights_used


def choose_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested.startswith("cuda") and not torch.cuda.is_available():
        print("CUDA is unavailable; falling back to CPU.")
        return torch.device("cpu")
    return torch.device(requested)


def resolve_amp_mode(requested: str, device: torch.device) -> str:
    if requested == "auto":
        return "fp16" if device.type == "cuda" else "none"
    if requested == "fp16" and device.type != "cuda":
        print("fp16 autocast is only enabled on CUDA here; using amp=none.")
        return "none"
    return requested


def amp_context(device: torch.device, mode: str):
    if mode == "none":
        return nullcontext()
    dtype = torch.float16 if mode == "fp16" else torch.bfloat16
    return torch.autocast(device_type=device.type, dtype=dtype)


def crop_metric_border(x: torch.Tensor, border: int) -> torch.Tensor:
    if border < 0:
        raise ValueError("metric_border must be >= 0")
    if border == 0:
        return x
    h, w = x.shape[-2:]
    if 2 * border >= h or 2 * border >= w:
        raise ValueError(f"metric_border={border} is too large for image size {(h, w)}")
    return x[..., border:-border, border:-border]


def psnr_per_frame(pred: torch.Tensor, target: torch.Tensor, border: int = 0) -> torch.Tensor:
    """Return [B,T] PSNR values for tensors in [0,1]."""
    pred = crop_metric_border(pred.float().clamp(0.0, 1.0), border)
    target = crop_metric_border(target.float().clamp(0.0, 1.0), border)
    mse = (pred - target).square().mean(dim=(2, 3, 4))
    return -10.0 * torch.log10(mse.clamp_min(1e-10))


def ssim_per_frame(
    pred: torch.Tensor, target: torch.Tensor, border: int = 0, window: int = 7
) -> torch.Tensor:
    """Return [B,T] SSIM, using the same constants/window as losses.py."""
    pred = crop_metric_border(pred.float().clamp(0.0, 1.0), border)
    target = crop_metric_border(target.float().clamp(0.0, 1.0), border)
    b, t, c, h, w = pred.shape
    pred_4d = pred.reshape(b * t, c, h, w)
    target_4d = target.reshape(b * t, c, h, w)

    mu_x = F.avg_pool2d(pred_4d, window, stride=1, padding=window // 2)
    mu_y = F.avg_pool2d(target_4d, window, stride=1, padding=window // 2)
    sigma_x = F.avg_pool2d(pred_4d * pred_4d, window, 1, window // 2) - mu_x.square()
    sigma_y = F.avg_pool2d(target_4d * target_4d, window, 1, window // 2) - mu_y.square()
    sigma_xy = F.avg_pool2d(pred_4d * target_4d, window, 1, window // 2) - mu_x * mu_y

    c1 = 0.01**2
    c2 = 0.03**2
    score = ((2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)) / (
        (mu_x.square() + mu_y.square() + c1) * (sigma_x + sigma_y + c2) + 1e-8
    )
    return score.mean(dim=(1, 2, 3)).reshape(b, t)


def tensor_to_pil(image: torch.Tensor) -> Image.Image:
    array = (
        image.detach().float().clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy() * 255.0
        + 0.5
    ).astype(np.uint8)
    return Image.fromarray(array, mode="RGB")


def safe_name(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("_") or "sample"


def save_comparison(
    degraded: torch.Tensor,
    restored: torch.Tensor,
    clean: torch.Tensor,
    output_path: Path,
    output_psnr: float,
    output_ssim: float,
    input_psnr: float,
    input_ssim: float,
) -> None:
    images = [tensor_to_pil(degraded), tensor_to_pil(restored), tensor_to_pil(clean)]
    width, height = images[0].size
    panel_width = max(width, 220)
    header_height = 58
    canvas = Image.new("RGB", (panel_width * 3, height + header_height), "white")
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", size=14)
    except OSError:
        font = ImageFont.load_default()
    titles = [
        f"Input\nPSNR {input_psnr:.3f}  SSIM {input_ssim:.4f}",
        f"Output\nPSNR {output_psnr:.3f}  SSIM {output_ssim:.4f}",
        "Ground Truth",
    ]

    for i, (image, title) in enumerate(zip(images, titles)):
        x = i * panel_width
        image_x = x + (panel_width - width) // 2
        canvas.paste(image, (image_x, header_height))
        # multiline_textbbox is absent in some old Pillow builds; textbbox fallback is enough.
        try:
            bbox = draw.multiline_textbbox((0, 0), title, font=font, align="center", spacing=2)
            text_width = bbox[2] - bbox[0]
        except AttributeError:
            text_width = max(draw.textlength(line, font=font) for line in title.splitlines())
        draw.multiline_text(
            (x + (panel_width - text_width) / 2, 8),
            title,
            fill="black",
            font=font,
            align="center",
            spacing=2,
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path)


def save_restored_frames(restored: torch.Tensor, sample_ids: Sequence[str], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for batch_index, sample_id in enumerate(sample_ids):
        stem = safe_name(sample_id)
        for frame_index in range(restored.size(1)):
            path = output_dir / f"{stem}_frame_{frame_index:03d}.png"
            tensor_to_pil(restored[batch_index, frame_index]).save(path)


def flow_bucket_name(mean_magnitude: float) -> str:
    if mean_magnitude < 1.0:
        return "<1"
    if mean_magnitude < 2.0:
        return "1-2"
    if mean_magnitude < 4.0:
        return "2-4"
    return ">=4"


def main() -> None:
    args = parse_args()
    if args.log_every<1 or args.lpips_batch_size<1: raise ValueError('log_every/lpips_batch_size must be positive')
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    checkpoint = load_torch_checkpoint(args.checkpoint)
    model, model_cfg, weights_used = build_model_from_checkpoint(
        checkpoint, args.allow_legacy_checkpoint, args.weights
    )
    checkpoint_args = checkpoint.get("args", {}) if isinstance(checkpoint, dict) else {}
    clip_len = args.clip_len if args.clip_len > 0 else int(checkpoint_args.get("clip_len", 5))

    device = choose_device(args.device)
    amp_mode = resolve_amp_mode(args.amp, device)
    model = model.to(device).eval()
    with torch.random.fork_rng():
        lpips_metric=None if args.skip_lpips else LPIPSMetric(device,args.lpips_net,args.lpips_backbone_weights,args.lpips_linear_weights)

    dataset = TiltTestDataset(
        list_file=args.test_list,
        clip_len=clip_len,
        crop_size=args.test_crop_size,
        list_format=args.list_format,
        path_prefix_old=args.path_prefix_old,
        path_prefix_new=args.path_prefix_new,
        sample_start=args.sample_start,
        max_samples=args.max_samples,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        drop_last=False,
        persistent_workers=args.workers > 0,
    )

    rows: List[Dict[str, object]] = []
    sums = {
        "output_psnr": 0.0,
        "output_ssim": 0.0,
        "input_psnr": 0.0,
        "input_ssim": 0.0,
    }
    if lpips_metric is not None: sums.update(input_lpips=0.,output_lpips=0.)
    frame_count = 0
    comparison_saved = False
    flow_bucket_sums = {
        name: {"count": 0, "flow_mag": 0.0, "flow_epe": 0.0, "output_psnr": 0.0, "output_ssim": 0.0}
        for name in ("<1", "1-2", "2-4", ">=4")
    }

    selected_first = dataset.dataset_indices[0]
    selected_last = dataset.dataset_indices[-1]
    example_index = args.example_index if args.example_index >= 0 else selected_first

    print(
        f"Testing {len(dataset)} selected samples "
        f"(original indices {selected_first}..{selected_last}), "
        f"clip_len={clip_len}, device={device}, "
        f"amp={amp_mode}, crop={args.test_crop_size or 'full'}"
    )

    with torch.inference_mode():
        for batch_number, batch in enumerate(loader):
            clean = batch["clean"].to(device, non_blocking=True)
            degraded = batch["degraded"].to(device, non_blocking=True)
            sample_ids = list(batch["sample_id"])
            dataset_indices = batch["dataset_index"]
            if torch.is_tensor(dataset_indices):
                dataset_indices = dataset_indices.tolist()
            else:
                dataset_indices = list(dataset_indices)

            with amp_context(device, amp_mode):
                outputs = model(degraded, return_all=False)
                restored = outputs["restored"].float().clamp(0.0, 1.0)

            out_psnr = psnr_per_frame(restored, clean, args.metric_border)
            out_ssim = ssim_per_frame(restored, clean, args.metric_border)
            in_psnr = psnr_per_frame(degraded, clean, args.metric_border)
            in_ssim = ssim_per_frame(degraded, clean, args.metric_border)

            in_lpips=out_lpips=None
            if lpips_metric is not None:
                in_lpips=lpips_per_frame(lpips_metric,degraded,clean,args.metric_border,args.lpips_space,args.lpips_batch_size)
                out_lpips=lpips_per_frame(lpips_metric,restored,clean,args.metric_border,args.lpips_space,args.lpips_batch_size)
                sums['input_lpips']+=float(in_lpips.sum()); sums['output_lpips']+=float(out_lpips.sum())
            flow_mag = None
            flow_epe = None
            flow_bucket_labels = None
            if "flow" in batch and not args.disable_flow_buckets:
                flow_gt = batch["flow"].to(device, non_blocking=True).float()
                pred_flow = outputs["flow"].float()
                flow_mag = torch.sqrt(flow_gt.square().sum(dim=2)).mean(dim=(2, 3))
                # Match losses.endpoint_error(), including its numerical floor.
                flow_epe = torch.sqrt((pred_flow - flow_gt).square().sum(dim=2) + 1e-6).mean(dim=(2, 3))
                flow_bucket_labels = []
                for b in range(flow_mag.size(0)):
                    labels_b = []
                    for t in range(flow_mag.size(1)):
                        label = flow_bucket_name(float(flow_mag[b, t]))
                        labels_b.append(label)
                        bucket = flow_bucket_sums[label]
                        bucket["count"] += 1
                        bucket["flow_mag"] += float(flow_mag[b, t])
                        bucket["flow_epe"] += float(flow_epe[b, t])
                        bucket["output_psnr"] += float(out_psnr[b, t])
                        bucket["output_ssim"] += float(out_ssim[b, t])
                    flow_bucket_labels.append(labels_b)

            sums["output_psnr"] += float(out_psnr.sum())
            sums["output_ssim"] += float(out_ssim.sum())
            sums["input_psnr"] += float(in_psnr.sum())
            sums["input_ssim"] += float(in_ssim.sum())
            frame_count += out_psnr.numel()

            for b in range(restored.size(0)):
                for t in range(restored.size(1)):
                    rows.append(
                        {
                            "dataset_index": int(dataset_indices[b]),
                            "sample_id": sample_ids[b],
                            "frame_index": t,
                            "input_lpips": float(in_lpips[b,t]) if in_lpips is not None else None,
                            "output_lpips": float(out_lpips[b,t]) if out_lpips is not None else None,
                            "input_psnr": float(in_psnr[b, t]),
                            "input_ssim": float(in_ssim[b, t]),
                            "output_psnr": float(out_psnr[b, t]),
                            "output_ssim": float(out_ssim[b, t]),
                            "flow_mean_magnitude": (
                                float(flow_mag[b, t]) if flow_mag is not None else ""
                            ),
                            "flow_epe": (
                                float(flow_epe[b, t]) if flow_epe is not None else ""
                            ),
                            "flow_bucket": (
                                flow_bucket_labels[b][t] if flow_bucket_labels is not None else ""
                            ),
                        }
                    )

            if args.save_outputs:
                save_restored_frames(restored.cpu(), sample_ids, output_dir / "restored")

            if not comparison_saved and example_index in dataset_indices:
                b = dataset_indices.index(example_index)
                frame = args.example_frame if args.example_frame >= 0 else restored.size(1) // 2
                if not 0 <= frame < restored.size(1):
                    raise ValueError(
                        f"example_frame={frame} is outside [0, {restored.size(1) - 1}]"
                    )
                save_comparison(
                    degraded=degraded[b, frame].cpu(),
                    restored=restored[b, frame].cpu(),
                    clean=clean[b, frame].cpu(),
                    output_path=output_dir / "comparison.png",
                    output_psnr=float(out_psnr[b, frame]),
                    output_ssim=float(out_ssim[b, frame]),
                    input_psnr=float(in_psnr[b, frame]),
                    input_ssim=float(in_ssim[b, frame]),
                )
                comparison_saved = True

            running_psnr = sums["output_psnr"] / max(frame_count, 1)
            running_ssim = sums["output_ssim"] / max(frame_count, 1)
            if (batch_number+1)%args.log_every==0 or batch_number+1==len(loader):
                message=f'[{batch_number+1}/{len(loader)}] PSNR={running_psnr:.4f} SSIM={running_ssim:.6f}'
                if lpips_metric is not None: message+=f" LPIPS={sums['output_lpips']/frame_count:.6f} ({args.lpips_space})"
                print(message,flush=True)


    if frame_count == 0:
        raise RuntimeError("No frames were evaluated")
    if not comparison_saved:
        raise ValueError(
            f"example_index={example_index} was not evaluated; "
            f"selected original-index range is {selected_first}..{selected_last}"
        )

    summary = {
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "test_list": str(Path(args.test_list).resolve()),
        "num_samples": len(dataset),
        "sample_start": args.sample_start,
        "max_samples": args.max_samples,
        "selected_first_index": selected_first,
        "selected_last_index": selected_last,
        "num_frames": frame_count,
        "clip_len": clip_len,
        "test_crop_size": args.test_crop_size,
        "metric_border": args.metric_border,
        "device": str(device),
        "amp": amp_mode,
        "weights_used": weights_used,
        "model_config": vars(model_cfg),
        "input_psnr": sums["input_psnr"] / frame_count,
        "input_ssim": sums["input_ssim"] / frame_count,
        "output_psnr": sums["output_psnr"] / frame_count,
        "output_ssim": sums["output_ssim"] / frame_count,
    }
    summary["psnr_gain_db"] = summary["output_psnr"] - summary["input_psnr"]
    summary["ssim_gain"] = summary["output_ssim"] - summary["input_ssim"]

    summary['input_lpips']=sums['input_lpips']/frame_count if lpips_metric is not None else None
    summary['output_lpips']=sums['output_lpips']/frame_count if lpips_metric is not None else None
    summary['lpips_reduction']=summary['input_lpips']-summary['output_lpips'] if lpips_metric is not None else None
    summary['lpips']=dict(enabled=lpips_metric is not None,space=args.lpips_space,net=args.lpips_net,version='0.1',lower_is_better=True)
    summary['psnr_ssim_space']='rgb'
    flow_buckets = {}
    for name, values in flow_bucket_sums.items():
        count = int(values["count"])
        if count <= 0:
            continue
        flow_buckets[name] = {
            "num_frames": count,
            "mean_flow_magnitude": values["flow_mag"] / count,
            "flow_epe": values["flow_epe"] / count,
            "output_psnr": values["output_psnr"] / count,
            "output_ssim": values["output_ssim"] / count,
        }
    if flow_buckets:
        summary["flow_magnitude_buckets"] = flow_buckets

    with open(output_dir / "metrics.csv", "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    ci = confidence_intervals(rows, args.ci_bootstrap, args.ci_seed)
    summary["confidence_intervals_95"] = ci
    with open(output_dir / "confidence_intervals.csv", "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["metric", "mean", "lower_95", "upper_95", "status"])
        writer.writeheader()
        for name, stats in ci["metrics"].items():
            writer.writerow(dict(metric=name, mean=stats["mean"], lower_95=stats["lower"], upper_95=stats["upper"], status=stats["status"]))
    print("\n95% confidence intervals (sequence-cluster bootstrap):")
    for name, stats in ci["metrics"].items():
        if stats["status"] == "ok":
            print(f"  {name}: {stats['mean']:.6f} [95% CI: {stats['lower']:.6f}, {stats['upper']:.6f}]")
        else:
            print(f"  {name}: CI unavailable ({stats['status']})")

    with open(output_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\nTest complete")
    print(f"Input : PSNR={summary['input_psnr']:.4f} dB, SSIM={summary['input_ssim']:.6f}")
    print(f"Output: PSNR={summary['output_psnr']:.4f} dB, SSIM={summary['output_ssim']:.6f}")
    print(f"Gain  : PSNR={summary['psnr_gain_db']:+.4f} dB, SSIM={summary['ssim_gain']:+.6f}")
    if lpips_metric is not None: print(f"LPIPS: Input={summary['input_lpips']:.6f} Output={summary['output_lpips']:.6f}")
    print(f"Weights: {weights_used}")
    if summary.get("flow_magnitude_buckets"):
        print("Flow magnitude buckets:")
        for name, stats in summary["flow_magnitude_buckets"].items():
            print(
                f"  {name:>4s}px: n={stats['num_frames']}, "
                f"mag={stats['mean_flow_magnitude']:.3f}, EPE={stats['flow_epe']:.3f}, "
                f"PSNR={stats['output_psnr']:.3f}, SSIM={stats['output_ssim']:.5f}"
            )
    print(f"Per-frame metrics: {output_dir / 'metrics.csv'}")
    print(f"Summary:           {output_dir / 'summary.json'}")
    print(f"Comparison:        {output_dir / 'comparison.png'}")


if __name__ == "__main__":
    main()
