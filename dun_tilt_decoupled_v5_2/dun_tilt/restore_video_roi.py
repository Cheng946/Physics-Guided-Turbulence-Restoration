from __future__ import annotations
import argparse
import importlib.util
import json
import math
import sys
from contextlib import nullcontext
from pathlib import Path
from types import ModuleType
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch

try:
    import cv2
except ImportError as exc:
    raise SystemExit(
        "缺少 OpenCV。请先安装：pip install opencv-python"
    ) from exc


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Use a trained DUN-Tilt checkpoint to restore one frame/ROI from a video."
    )
    p.add_argument("--checkpoint", default="/media/aiofm/F/2026_09_03_UnfoldingNet_Train_Test/best.pt", help="训练完成的 best.pt、best_ema.pt 或 last.pt")
    p.add_argument(
        "--weights", choices=["auto", "model", "ema"], default="auto",
        help="auto 优先使用 checkpoint 中的 ema_model；model 强制 raw；ema 强制 EMA。",
    )
    p.add_argument("--video", default="/media/aiofm/F/OtherDataSet/RLR-AT-DataSet/Basketball hoop on the playground.MP4", help="输入视频路径")
    p.add_argument(
        "--project_dir",
        default=str(Path(__file__).resolve().parent),
        help="包含 model.py 的 DUN-Tilt 工程目录",
    )
    p.add_argument("--output_dir", default="/media/aiofm/F/2026_09_03_UnfoldingNet_Train_Test/OtherDataSet/RLR-AT-DataSet")

    frame_group = p.add_mutually_exclusive_group(required=False)
    frame_group.add_argument(
        "--frame_index", type=int, default=None, help="目标帧索引，从 0 开始，例如第一帧为 0"
    )
    frame_group.add_argument(
        "--frame_number", type=int, default=150, help="目标帧编号，从 1 开始，例如第一帧为 1"
    )

    p.add_argument(
        "--roi",
        type=int,
        nargs=4,
        metavar=("X", "Y", "WIDTH", "HEIGHT"),
        default=(900, 100, 256, 256),
        help="复原区域：左上角 x、左上角 y、宽、高；不传则复原整帧",
    )
    p.add_argument(
        "--roi_margin",
        type=int,
        default=-1,
        help=(
            "ROI 周围额外上下文像素；输出时会裁掉。-1 根据 checkpoint 的 max_flow 自动设置"
        ),
    )
    p.add_argument(
        "--clip_len",
        type=int,
        default=0,
        help="输入网络的相邻帧数；0 从 checkpoint 读取，读取不到时使用 5",
    )
    # 新增：帧间隔步长
    p.add_argument(
        "--frame_step",
        type=int,
        default=3,
        help="输入网络序列帧之间的帧间隔步长，默认1；例如 step=2，则取隔一帧采样",
    )
    p.add_argument("--device", default="cuda", help="auto、cuda、cuda:0 或 cpu")
    p.add_argument("--amp", choices=["auto", "fp16", "bf16", "none"], default="auto")
    p.add_argument(
        "--allow_legacy_checkpoint",
        action="store_true",
        help="允许加载没有 flow_direction 元数据的旧 checkpoint",
    )
    p.add_argument(
        "--save_flow",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="保存目标区域的预测 degraded->clear 光流 .npy",
    )
    p.add_argument(
        "--jpeg_quality", type=int, default=95, help="JPG 输出质量，范围 1~100"
    )
    return p.parse_args()


def load_project_model(project_dir: Path) -> ModuleType:
    model_path = project_dir / "model.py"
    if not model_path.is_file():
        raise FileNotFoundError(
            f"在 {project_dir} 中找不到 model.py。请通过 --project_dir 指向 dun_tilt 目录。"
        )
    spec = importlib.util.spec_from_file_location("dun_tilt_runtime_model", model_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"无法加载模型文件：{model_path}")
    module = importlib.util.module_from_spec(spec)
    # dataclass 在执行时需要模块已经位于 sys.modules 中。
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def load_torch_checkpoint(path: Path) -> dict:
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        checkpoint = torch.load(path, map_location="cpu")
    if not isinstance(checkpoint, dict):
        raise TypeError("checkpoint 必须是字典，或至少包含可加载的 state_dict")
    return checkpoint


def build_model(
    model_module: ModuleType,
    checkpoint: dict,
    allow_legacy_checkpoint: bool,
    weights: str = "auto",
) -> Tuple[torch.nn.Module, object, str]:
    expected_direction = model_module.FLOW_DIRECTION
    direction = checkpoint.get("flow_direction")
    if direction != expected_direction:
        if not (allow_legacy_checkpoint and direction is None):
            raise RuntimeError(
                f"checkpoint flow_direction={direction!r}，工程要求 {expected_direction!r}。"
                "旧 checkpoint 只有在确认方向一致后才使用 --allow_legacy_checkpoint。"
            )

    model_cfg = checkpoint.get("model_config", {})
    train_args = checkpoint.get("args", {})
    cfg = model_module.DUNTiltConfig(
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
    model = model_module.DUNTilt(cfg)
    if weights == "ema":
        if checkpoint.get("ema_model") is None:
            raise RuntimeError("--weights ema requested, but checkpoint has no ema_model")
        state_dict = checkpoint["ema_model"]
        weights_used = "ema"
    elif weights == "model":
        state_dict = checkpoint.get("model", checkpoint)
        weights_used = "model"
    elif checkpoint.get("ema_model") is not None:
        state_dict = checkpoint["ema_model"]
        weights_used = "ema"
    else:
        state_dict = checkpoint.get("model", checkpoint)
        weights_used = "model"
    model_module.load_dun_tilt_state_dict_compatible(model, state_dict)
    return model, cfg, weights_used


def choose_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested.startswith("cuda") and not torch.cuda.is_available():
        print("CUDA 不可用，自动改用 CPU。")
        return torch.device("cpu")
    return torch.device(requested)


def resolve_amp_mode(requested: str, device: torch.device) -> str:
    if requested == "auto":
        return "fp16" if device.type == "cuda" else "none"
    if requested == "fp16" and device.type != "cuda":
        print("fp16 autocast 仅在 CUDA 上启用，自动改为 amp=none。")
        return "none"
    return requested


def amp_context(device: torch.device, mode: str):
    if mode == "none":
        return nullcontext()
    dtype = torch.float16 if mode == "fp16" else torch.bfloat16
    return torch.autocast(device_type=device.type, dtype=dtype)


def get_video_info(video_path: Path) -> Dict[str, float | int]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频：{video_path}")
    info: Dict[str, float | int] = {
        "frame_count": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        "fps": float(cap.get(cv2.CAP_PROP_FPS)),
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    }
    cap.release()
    if int(info["frame_count"]) <= 0 or int(info["width"]) <= 0 or int(info["height"]) <= 0:
        raise RuntimeError(f"无法读取有效的视频参数：{video_path}")
    return info


# 修改：增加 frame_step 参数
def make_clip_indices(target_index: int, clip_len: int, frame_count: int, frame_step: int) -> List[int]:
    if clip_len < 1:
        raise ValueError("clip_len 必须 >= 1")
    if frame_step < 1:
        raise ValueError("frame_step 必须 >= 1")
    center = clip_len // 2
    indices = []
    for offset in range(clip_len):
        delta = (offset - center) * frame_step
        idx = target_index + delta
        idx_clamped = min(max(idx, 0), frame_count - 1)
        indices.append(idx_clamped)
    return indices


def read_video_frames(video_path: Path, indices: Sequence[int]) -> List[np.ndarray]:
    """Read requested BGR frames while decoding only their contiguous range."""
    unique_indices = sorted(set(int(i) for i in indices))
    if not unique_indices:
        raise ValueError("没有需要读取的帧")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频：{video_path}")

    first, last = unique_indices[0], unique_indices[-1]
    cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    requested = set(unique_indices)
    decoded: Dict[int, np.ndarray] = {}
    for frame_index in range(first, last + 1):
        ok, frame = cap.read()
        if not ok or frame is None:
            cap.release()
            raise RuntimeError(f"读取视频第 {frame_index} 帧失败")
        if frame_index in requested:
            decoded[frame_index] = frame
    cap.release()

    missing = [i for i in unique_indices if i not in decoded]
    if missing:
        raise RuntimeError(f"以下视频帧未成功解码：{missing}")
    return [decoded[int(i)].copy() for i in indices]


def validate_roi(
    roi: Sequence[int] | None, frame_width: int, frame_height: int
) -> Tuple[int, int, int, int]:
    if roi is None:
        return 0, 0, frame_width, frame_height
    x, y, width, height = map(int, roi)
    if x < 0 or y < 0 or width <= 0 or height <= 0:
        raise ValueError("ROI 要求 x>=0、y>=0、width>0、height>0")
    if x + width > frame_width or y + height > frame_height:
        raise ValueError(
            f"ROI {(x, y, width, height)} 超出视频尺寸 {(frame_width, frame_height)}"
        )
    return x, y, width, height


def expand_roi(
    roi: Tuple[int, int, int, int],
    margin: int,
    frame_width: int,
    frame_height: int,
) -> Tuple[int, int, int, int]:
    x, y, width, height = roi
    left = max(x - margin, 0)
    top = max(y - margin, 0)
    right = min(x + width + margin, frame_width)
    bottom = min(y + height + margin, frame_height)
    return left, top, right - left, bottom - top


def bgr_crop_to_tensor(frame: np.ndarray, crop: Tuple[int, int, int, int]) -> torch.Tensor:
    x, y, width, height = crop
    patch = frame[y: y + height, x: x + width]
    rgb = cv2.cvtColor(patch, cv2.COLOR_BGR2RGB)
    array = np.ascontiguousarray(rgb, dtype=np.float32) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1).contiguous()


def tensor_rgb_to_bgr(image: torch.Tensor) -> np.ndarray:
    array = (
        image.detach().float().clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy()
        * 255.0
        + 0.5
    ).astype(np.uint8)
    return cv2.cvtColor(array, cv2.COLOR_RGB2BGR)


def put_label(image: np.ndarray, text: str) -> np.ndarray:
    result = image.copy()
    cv2.rectangle(result, (0, 0), (min(result.shape[1], 260), 36), (0, 0, 0), -1)
    cv2.putText(
        result,
        text,
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return result


def save_image(path: Path, image: np.ndarray, jpeg_quality: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    params: List[int] = []
    if path.suffix.lower() in {".jpg", ".jpeg"}:
        params = [cv2.IMWRITE_JPEG_QUALITY, int(jpeg_quality)]
    if not cv2.imwrite(str(path), image, params):
        raise RuntimeError(f"保存图像失败：{path}")


def main() -> None:
    args = parse_args()
    checkpoint_path = Path(args.checkpoint).expanduser().resolve()
    video_path = Path(args.video).expanduser().resolve()
    project_dir = Path(args.project_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"找不到 checkpoint：{checkpoint_path}")
    if not video_path.is_file():
        raise FileNotFoundError(f"找不到视频：{video_path}")

    model_module = load_project_model(project_dir)
    checkpoint = load_torch_checkpoint(checkpoint_path)
    model, cfg, weights_used = build_model(
        model_module, checkpoint, args.allow_legacy_checkpoint, args.weights
    )
    print(f"使用权重: {weights_used}")

    train_args = checkpoint.get("args", {})
    clip_len = args.clip_len if args.clip_len > 0 else int(train_args.get("clip_len", 5))
    if clip_len < 1:
        raise ValueError("clip_len 必须 >= 1")
    frame_step = args.frame_step
    if frame_step < 1:
        raise ValueError("frame_step 必须 >=1")

    info = get_video_info(video_path)
    frame_count = int(info["frame_count"])
    frame_width = int(info["width"])
    frame_height = int(info["height"])
    target_index = args.frame_index if args.frame_index is not None else args.frame_number - 1
    if target_index is None or not 0 <= target_index < frame_count:
        raise ValueError(f"目标帧必须位于 0..{frame_count - 1}，当前为 {target_index}")

    core_roi = validate_roi(args.roi, frame_width, frame_height)
    if args.roi_margin < -1:
        raise ValueError("roi_margin 必须 >= -1")
    margin = (
        max(32, int(math.ceil(float(cfg.max_flow))) + 16)
        if args.roi_margin == -1
        else args.roi_margin
    )
    inference_roi = expand_roi(core_roi, margin, frame_width, frame_height)

    # 传入 frame_step
    clip_indices = make_clip_indices(target_index, clip_len, frame_count, frame_step)
    frames_bgr = read_video_frames(video_path, clip_indices)
    target_position = clip_len // 2
    target_frame = frames_bgr[target_position]

    clip = torch.stack(
        [bgr_crop_to_tensor(frame, inference_roi) for frame in frames_bgr], dim=0
    ).unsqueeze(0)

    device = choose_device(args.device)
    amp_mode = resolve_amp_mode(args.amp, device)
    model = model.to(device).eval()
    clip = clip.to(device, non_blocking=True)

    print(
        f"视频：{frame_width}x{frame_height}, {frame_count} 帧, {float(info['fps']):.3f} FPS\n"
        f"目标帧：index={target_index}（第 {target_index + 1} 帧）\n"
        f"网络帧序列：{clip_indices}\n"
        f"clip_len={clip_len}, frame_step={frame_step}\n"
        f"输出 ROI：{core_roi}\n"
        f"实际推理 ROI（含上下文）：{inference_roi}\n"
        f"device={device}, amp={amp_mode}"
    )

    try:
        with torch.inference_mode(), amp_context(device, amp_mode):
            outputs = model(clip, return_all=False)
            restored_patch = outputs["restored"][0, target_position].float().clamp(0.0, 1.0)
            predicted_flow = outputs["flow"][0, target_position].float()
    except torch.cuda.OutOfMemoryError as exc:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        raise RuntimeError(
            "CUDA 显存不足。请缩小 --roi，或减小 --clip_len，或使用 --device cpu。"
        ) from exc

    inf_x, inf_y, _, _ = inference_roi
    x, y, width, height = core_roi
    rel_x = x - inf_x
    rel_y = y - inf_y
    restored_core = restored_patch[:, rel_y: rel_y + height, rel_x: rel_x + width]
    flow_core = predicted_flow[:, rel_y: rel_y + height, rel_x: rel_x + width]

    input_core = target_frame[y: y + height, x: x + width].copy()
    restored_core_bgr = tensor_rgb_to_bgr(restored_core)
    composite = target_frame.copy()
    composite[y: y + height, x: x + width] = restored_core_bgr

    roi_preview = target_frame.copy()
    cv2.rectangle(roi_preview, (x, y), (x + width - 1, y + height - 1), (0, 255, 0), 3)
    cv2.putText(
        roi_preview,
        f"ROI x={x}, y={y}, w={width}, h={height}",
        (max(5, x), max(30, y - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )

    comparison = np.concatenate(
        [put_label(input_core, "Input ROI"), put_label(restored_core_bgr, "Restored ROI")],
        axis=1,
    )

    # ========= 修改部分：增加视频文件名前缀 =========
    video_stem = video_path.stem
    stem = f"{video_stem}_frame_{target_index:06d}_x{x}_y{y}_w{width}_h{height}"
    # =================================================

    save_image(output_dir / f"{stem}_roi_preview.jpg", roi_preview, args.jpeg_quality)
    save_image(output_dir / f"{stem}_input_roi.png", input_core, args.jpeg_quality)
    save_image(output_dir / f"{stem}_restored_roi.png", restored_core_bgr, args.jpeg_quality)
    save_image(output_dir / f"{stem}_comparison.png", comparison, args.jpeg_quality)
    save_image(output_dir / f"{stem}_composite.png", composite, args.jpeg_quality)

    flow_path = None
    if args.save_flow:
        flow_path = output_dir / f"{stem}_flow_d2c.npy"
        np.save(flow_path, flow_core.cpu().numpy().astype(np.float32))

    metadata = {
        "checkpoint": str(checkpoint_path),
        "video": str(video_path),
        "video_info": info,
        "target_frame_index_zero_based": target_index,
        "target_frame_number_one_based": target_index + 1,
        "clip_indices_zero_based": clip_indices,
        "clip_len": clip_len,
        "frame_step": frame_step,
        "core_roi_xywh": list(core_roi),
        "inference_roi_xywh": list(inference_roi),
        "roi_margin": margin,
        "device": str(device),
        "amp": amp_mode,
        "flow_direction": getattr(model_module, "FLOW_DIRECTION", "unknown"),
        "model_config": vars(cfg),
        "saved_flow": str(flow_path) if flow_path is not None else None,
    }
    metadata_path = output_dir / f"{stem}_metadata.json"
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n复原完成：")
    print(f"ROI 预览：  {output_dir / f'{stem}_roi_preview.jpg'}")
    print(f"输入 ROI：  {output_dir / f'{stem}_input_roi.png'}")
    print(f"复原 ROI：  {output_dir / f'{stem}_restored_roi.png'}")
    print(f"对比图：    {output_dir / f'{stem}_comparison.png'}")
    print(f"整帧合成：  {output_dir / f'{stem}_composite.png'}")
    print(f"运行信息：  {metadata_path}")
    if flow_path is not None:
        print(f"预测光流：  {flow_path}")


if __name__ == "__main__":
    main()
