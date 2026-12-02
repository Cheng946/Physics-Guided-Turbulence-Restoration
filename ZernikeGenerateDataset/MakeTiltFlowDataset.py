# -*- coding: utf-8 -*-
"""
生成湍流造成的像素偏移退化图像，并同时保存像素偏移光流数据。

输出结构示例：
SaveRoot/
    Train/
        Origin/
            Train_Origin_00000000.png
        Tilt/
            Train_Tilt_00000000.png
        Flow/
            Train_Flow_00000000.npy
            Train_Flow_00000000.flo
    train.txt

train.txt 每一行格式：
    25个原图路径 + 25个退化图路径 + 25个光流npy路径

flow.npy:
    shape = [2, H, W]
    flow[0] = dx, x方向像素偏移
    flow[1] = dy, y方向像素偏移

光流方向与坐标约定：
    保存的 flow 是 degraded/turbulent -> clean/original 的光流。
    对退化图像中的像素坐标 (x_d, y_d)：
        x_c = x_d + flow[0, y_d, x_d]
        y_c = y_d + flow[1, y_d, x_d]
    其中 (x_c, y_c) 是该像素在原始清晰图像中的对应坐标。

    因此 flow[0] 始终是水平方向 dx，flow[1] 始终是垂直方向 dy。
    本文件中的退化图像也严格按照上述映射由清晰图像双线性采样生成，
    避免原 motion_compensate() 内部 x/y 交换造成图像与标签不一致。

    若使用 PyTorch grid_sample / cv2.remap 从退化图像反向采样得到清晰图像，
    需要先调用 invert_degraded_to_clear_flow() 得到 clean -> degraded 采样场；
    restore_clear_from_degraded() 已封装完整复原流程。
"""

import os
import math
import json
import argparse
from multiprocessing import Pool, cpu_count
from pathlib import Path

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable=None, total=None, desc=None, **kwargs):
        return iterable

import numpy as np
from PIL import Image
from scipy import integrate
from scipy.ndimage import map_coordinates

import TurbSim_v1_main as util


IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def get_cn2_by_strength(strength: int) -> float:
    """
    与你原始 MySImTilt.py 中的强度设置保持一致：
        0: 弱湍流
        1: 中湍流
        2: 强湍流
    """
    if strength == 0:
        return 2e-16
    elif strength == 1:
        return 5e-16
    else:
        return 15e-16


def calc_r0(Cn2: float, L: float, wvl: float) -> float:
    """
    计算 Fried 参数 r0。
    与原始代码中的计算方式保持一致。
    """
    def f1(z):
        return (z / L) ** (5.0 / 3.0)

    integ, _ = integrate.quad(f1, 0, L)
    r0 = ((0.423 * (2 * math.pi / wvl) ** 2) * Cn2 * integ) ** (-3.0 / 5.0)
    return r0


def build_param_obj(
    N: int = 512,
    D: float = 0.305,
    L: float = 7000.0,
    wvl: float = 0.525e-6,
    Cn2: float = 5e-15,
):
    """
    构造湍流仿真参数对象，并预先生成 PSD。
    """
    obj_size = N * L * wvl / (2 * D)
    r0 = calc_r0(Cn2=Cn2, L=L, wvl=wvl)

    param_obj = util.p_obj(N, D, L, r0, wvl, obj_size)
    param_obj["Cn2"] = Cn2
    param_obj["r0"] = r0
    param_obj["Dr0"] = D / r0

    S = util.gen_PSD(param_obj)
    param_obj["S"] = S

    return param_obj


def backward_warp_image(
    source: np.ndarray,
    flow_target_to_source: np.ndarray,
    border_mode: str = "nearest",
) -> np.ndarray:
    """
    使用目标坐标到源坐标的光流进行双线性反向采样。

    Args:
        source:
            源图像，shape 为 [H, W] 或 [H, W, C]。
        flow_target_to_source:
            shape = [2, H, W]；对于目标像素 (x, y)，从源图像
            (x + flow[0, y, x], y + flow[1, y, x]) 处取样。
        border_mode:
            scipy.ndimage.map_coordinates 的边界模式。

    Returns:
        与目标网格同尺寸的 float32 图像。
    """
    source = np.asarray(source, dtype=np.float32)
    flow = np.asarray(flow_target_to_source, dtype=np.float32)

    if flow.ndim != 3 or flow.shape[0] != 2:
        raise ValueError(
            f"flow_target_to_source must have shape [2, H, W], got {flow.shape}"
        )

    h, w = flow.shape[1:]
    if source.shape[0] != h or source.shape[1] != w:
        raise ValueError(
            f"source shape {source.shape[:2]} does not match flow shape {(h, w)}"
        )

    yy, xx = np.meshgrid(
        np.arange(h, dtype=np.float32),
        np.arange(w, dtype=np.float32),
        indexing="ij",
    )
    sample_x = xx + flow[0]
    sample_y = yy + flow[1]
    coordinates = np.stack([sample_y, sample_x], axis=0)

    if source.ndim == 2:
        warped = map_coordinates(
            source,
            coordinates,
            order=1,
            mode=border_mode,
            prefilter=False,
        )
        return warped.astype(np.float32)

    if source.ndim != 3:
        raise ValueError(f"source must be [H, W] or [H, W, C], got {source.shape}")

    channels = [
        map_coordinates(
            source[:, :, c],
            coordinates,
            order=1,
            mode=border_mode,
            prefilter=False,
        )
        for c in range(source.shape[2])
    ]
    return np.stack(channels, axis=2).astype(np.float32)


def invert_degraded_to_clear_flow(
    flow_degraded_to_clear: np.ndarray,
    iterations: int = 30,
    relaxation: float = 0.8,
) -> np.ndarray:
    """
    将 degraded -> clean 光流数值求逆为 clean -> degraded 采样光流。

    已知退化坐标 q 与清晰坐标 p 满足：
        p = q + F_d2c(q)

    求解反向采样场 B_c2d(p)：
        q = p + B_c2d(p)

    固定点方程为：
        B_c2d(p) = -F_d2c(p + B_c2d(p))

    注意：空间变化的光流不能简单地逐点取负；逐点 -flow 只在常量平移
    或变化极小时才近似成立。
    """
    flow = np.asarray(flow_degraded_to_clear, dtype=np.float32)
    if flow.ndim != 3 or flow.shape[0] != 2:
        raise ValueError(
            f"flow_degraded_to_clear must have shape [2, H, W], got {flow.shape}"
        )
    if iterations < 1:
        raise ValueError("iterations must be >= 1")
    if not 0.0 < relaxation <= 1.0:
        raise ValueError("relaxation must be in (0, 1]")

    h, w = flow.shape[1:]
    yy, xx = np.meshgrid(
        np.arange(h, dtype=np.float32),
        np.arange(w, dtype=np.float32),
        indexing="ij",
    )

    inverse = -flow.copy()
    for _ in range(iterations):
        query_x = xx + inverse[0]
        query_y = yy + inverse[1]
        coordinates = np.stack([query_y, query_x], axis=0)

        sampled_x = map_coordinates(
            flow[0], coordinates, order=1, mode="nearest", prefilter=False
        )
        sampled_y = map_coordinates(
            flow[1], coordinates, order=1, mode="nearest", prefilter=False
        )
        fixed_point = -np.stack([sampled_x, sampled_y], axis=0)
        inverse = (
            (1.0 - relaxation) * inverse + relaxation * fixed_point
        ).astype(np.float32)

    return inverse.astype(np.float32)


def restore_clear_from_degraded(
    degraded: np.ndarray,
    flow_degraded_to_clear: np.ndarray,
    inverse_iterations: int = 30,
) -> np.ndarray:
    """
    使用保存的 degraded -> clean 光流复原清晰图像。

    该函数先数值求逆得到 clean -> degraded 的反向采样场，再从退化图像
    双线性采样。边界裁剪和退化过程中的插值会带来少量不可逆误差，但坐标
    方向、通道顺序和生成退化图像时的定义完全一致。
    """
    flow_clear_to_degraded = invert_degraded_to_clear_flow(
        flow_degraded_to_clear,
        iterations=inverse_iterations,
    )
    return backward_warp_image(degraded, flow_clear_to_degraded)


def gen_tilt_img_with_flow(img: np.ndarray, param_obj: dict):
    """
    生成湍流像素偏移退化图像，并返回 degraded -> clean 光流。

    Returns:
        img_tilt:
            shape = [H, W, 3]
        flow:
            shape = [2, H, W]
            flow[0] = dx，退化像素到清晰对应点的水平位移
            flow[1] = dy，退化像素到清晰对应点的垂直位移

    坐标关系：
        clean_x = degraded_x + flow[0]
        clean_y = degraded_y + flow[1]
    """
    if "S" not in param_obj or param_obj["S"] is None:
        param_obj["S"] = util.gen_PSD(param_obj)

    N = param_obj["N"]
    S = param_obj["S"]
    half = round(N / 2)

    # 原湍流模拟器中的 MVx 实际作用于图像 y 坐标（垂直方向）。
    MVx1 = (
        np.real(np.fft.ifft2(S * np.random.randn(2 * N, 2 * N)))
        * np.sqrt(2)
        * 2
        * N
        * (param_obj["L"] / param_obj["delta0"])
    )
    MVx = MVx1[half: half + N, 0:N]
    MVx = 1.0 / param_obj["scaling"] * MVx / 2.0

    # 原湍流模拟器中的 MVy 实际作用于图像 x 坐标（水平方向）。
    MVy1 = (
        np.real(np.fft.ifft2(S * np.random.randn(2 * N, 2 * N)))
        * np.sqrt(2)
        * 2
        * N
        * (param_obj["L"] / param_obj["delta0"])
    )
    MVy = MVy1[0:N, half: half + N]
    MVy = 1.0 / param_obj["scaling"] * MVy / 2.0

    # 去掉全局平移，只保留局部湍流扰动。
    # 这里显式转换为标准图像坐标：x=水平、y=垂直。
    flow_x = (MVy - np.mean(MVy)).astype(np.float32)
    flow_y = (MVx - np.mean(MVx)).astype(np.float32)
    flow_degraded_to_clear = np.stack([flow_x, flow_y], axis=0)

    if flow_degraded_to_clear.shape != (2, N, N):
        raise ValueError(
            "flow shape error: "
            f"{flow_degraded_to_clear.shape}, expected {(2, N, N)}"
        )
    if img.shape[0] != N or img.shape[1] != N:
        raise ValueError(f"img shape error: {img.shape}, expected [{N}, {N}, 3]")

    # 对每个退化像素，按照 degraded -> clean 光流在清晰图像中取样。
    # 因此生成图像与保存标签严格共享同一坐标映射。
    img_tilt = backward_warp_image(img, flow_degraded_to_clear)

    return img_tilt.astype(np.float32), flow_degraded_to_clear.astype(np.float32)


def write_flo(filename: str, flow_hw2: np.ndarray):
    """
    保存 Middlebury .flo 格式。
    输入 flow_hw2 shape = [H, W, 2]。
    """
    if flow_hw2.ndim != 3 or flow_hw2.shape[2] != 2:
        raise ValueError("flow_hw2 must have shape [H, W, 2].")

    h, w, _ = flow_hw2.shape

    with open(filename, "wb") as f:
        np.array([202021.25], dtype=np.float32).tofile(f)
        np.array([w], dtype=np.int32).tofile(f)
        np.array([h], dtype=np.int32).tofile(f)
        flow_hw2.astype(np.float32).tofile(f)


def list_images_in_sequence(seq_dir: Path):
    """
    获取一个序列目录下的图片，并排序。
    """
    image_paths = []
    for root, _, files in os.walk(seq_dir):
        files = sorted(files)
        for name in files:
            p = Path(root) / name
            if p.suffix.lower() in IMG_EXTS:
                image_paths.append(p)

    return sorted(image_paths)


def iter_sequence_dirs(input_roots):
    """
    参考原代码的 GOT-10K 目录组织方式：
        root/
            sequence_0001/
                00000001.jpg
                00000002.jpg
            sequence_0002/
                ...

    如果 root 下直接就是图片，也会把 root 自身作为一个序列。
    """
    for root in input_roots:
        root = Path(root)

        if not root.exists():
            print(f"[跳过] 路径不存在: {root}")
            continue

        direct_images = [
            p for p in root.iterdir()
            if p.is_file() and p.suffix.lower() in IMG_EXTS
        ]

        if len(direct_images) > 0:
            yield root
            continue

        sub_dirs = sorted([p for p in root.iterdir() if p.is_dir()])
        for d in sub_dirs:
            if len(list_images_in_sequence(d)) > 0:
                yield d


def save_one_sample(
    img_path: Path,
    idx: int,
    split: str,
    param_obj: dict,
    origin_dir: Path,
    tilt_dir: Path,
    flow_dir: Path,
    img_ext: str = ".png",
    save_flo: bool = True,
):
    """
    保存单张图像的：
        原图
        湍流像素偏移退化图
        flow.npy
        flow.flo
    """
    img = Image.open(img_path).convert("RGB")
    img = img.resize((param_obj["N"], param_obj["N"]), Image.BICUBIC)

    img_np = np.asarray(img, dtype=np.float32)

    tilt_np, flow_2hw = gen_tilt_img_with_flow(img_np, param_obj)

    tilt_uint8 = np.clip(tilt_np, 0, 255).astype(np.uint8)

    stem = f"{split}_{idx:08d}"

    origin_path = origin_dir / f"{stem}_Origin{img_ext}"
    tilt_path = tilt_dir / f"{stem}_Tilt{img_ext}"
    flow_npy_path = flow_dir / f"{stem}_Flow.npy"
    flow_flo_path = flow_dir / f"{stem}_Flow.flo"

    img.save(origin_path)
    Image.fromarray(tilt_uint8).save(tilt_path)

    np.save(flow_npy_path, flow_2hw.astype(np.float32))

    if save_flo:
        flow_hw2 = np.transpose(flow_2hw, (1, 2, 0))
        write_flo(str(flow_flo_path), flow_hw2)

    return str(origin_path), str(tilt_path), str(flow_npy_path)


def _process_one_sequence(args):
    """多进程 worker：处理一个 GOT-10K 序列"""
    (
        seq_id, seq_dir, split, frames, max_windows, start_idx,
        param_obj, origin_dir, tilt_dir, flow_dir, img_ext, save_flo
    ) = args

    img_paths = list_images_in_sequence(seq_dir)

    if len(img_paths) < frames:
        return start_idx, [], [], [], 0

    seq_origin_paths = []
    seq_tilt_paths = []
    seq_flow_paths = []

    idx = start_idx
    for img_path in img_paths:
        origin_p, tilt_p, flow_p = save_one_sample(
            img_path=img_path,
            idx=idx,
            split=split,
            param_obj=param_obj,
            origin_dir=origin_dir,
            tilt_dir=tilt_dir,
            flow_dir=flow_dir,
            img_ext=img_ext,
            save_flo=save_flo,
        )
        seq_origin_paths.append(origin_p)
        seq_tilt_paths.append(tilt_p)
        seq_flow_paths.append(flow_p)
        idx += 1

    windows = []
    start = 0
    while start + frames <= len(seq_origin_paths):
        windows.append(
            " ".join(
                seq_origin_paths[start:start + frames]
                + seq_tilt_paths[start:start + frames]
                + seq_flow_paths[start:start + frames]
            )
        )
        start += 1
        if max_windows is not None and len(windows) >= max_windows:
            break

    return idx, seq_origin_paths, seq_tilt_paths, seq_flow_paths, windows


def generate_split_dataset(
    input_roots,
    save_root,
    split="Train",
    strength=2,
    frames=25,
    max_windows=None,
    N=512,
    D=0.305,
    L=7000.0,
    wvl=0.525e-6,
    img_ext=".png",
    save_flo=True,
    workers=None,
):
    """多进程版本：每个 GOT-10K 序列由一个进程负责生成。"""

    split = split.strip()
    save_root = Path(save_root)

    split_dir = save_root / split
    origin_dir = split_dir / "Origin"
    tilt_dir = split_dir / "Tilt"
    flow_dir = split_dir / "Flow"

    origin_dir.mkdir(parents=True, exist_ok=True)
    tilt_dir.mkdir(parents=True, exist_ok=True)
    flow_dir.mkdir(parents=True, exist_ok=True)

    txt_path = save_root / f"{split.lower()}.txt"
    if txt_path.exists():
        txt_path.unlink()

    Cn2 = get_cn2_by_strength(strength)
    param_obj = build_param_obj(N=N, D=D, L=L, wvl=wvl, Cn2=Cn2)

    with open(save_root / f"{split.lower()}_meta.json", "w", encoding="utf-8") as f:
        json.dump({
            "N": N,
            "D": D,
            "L": L,
            "wvl": wvl,
            "Cn2": Cn2,
            "r0": float(param_obj["r0"]),
            "Dr0": float(param_obj["Dr0"]),
            "frames": frames,
            "flow_direction": "degraded_to_clear",
            "flow_layout": "[2,H,W]",
            "flow_channels": ["dx_horizontal", "dy_vertical"],
            "flow_definition": "clear_xy = degraded_xy + flow_xy",
            "flow_dtype": "float32",
        }, f, indent=4, ensure_ascii=False)

    seq_dirs = list(iter_sequence_dirs(input_roots))
    print(f"[{split}] 找到序列数量: {len(seq_dirs)}")

    if workers is None:
        workers = max(cpu_count() - 1, 1)

    print(f"[{split}] 使用进程数: {workers}")
    print(f"[{split}] 总序列数量: {len(seq_dirs)}")

    tasks = []
    idx = 0
    for seq_id, seq_dir in enumerate(seq_dirs):
        n_img = len(list_images_in_sequence(seq_dir))
        tasks.append((seq_id, seq_dir, split, frames, max_windows,
                      idx, param_obj, origin_dir, tilt_dir,
                      flow_dir, img_ext, save_flo))
        idx += n_img

    window_count = 0
    with open(txt_path, "a", encoding="utf-8") as txt_file:
        with Pool(workers) as pool:
            for result in tqdm(
                pool.imap_unordered(_process_one_sequence, tasks),
                total=len(tasks),
                desc=f"{split} 序列处理进度"
            ):
                _, _, _, _, windows = result
                for line in windows:
                    txt_file.write(line + "\n")
                    window_count += 1

    print(f"[{split}] 完成，窗口样本数量: {window_count}")
    print(f"[{split}] txt 保存到: {txt_path}")


def parse_args():
    parser = argparse.ArgumentParser()

    # parser.add_argument(
    #     "--input_roots",
    #     nargs="+",
    #     default=[
    #         "/media/aiofm/F/GOT-10KDataSet/full_data/train_data/GOT-10k_Train_split_04",
    #         "/media/aiofm/F/GOT-10KDataSet/full_data/train_data/GOT-10k_Train_split_11",
    #         "/media/aiofm/F/GOT-10KDataSet/full_data/train_data/GOT-10k_Train_split_15",
    #     ],
    #     help="输入数据根目录，可以传多个。例如 GOT-10K 的多个 split 路径。",
    # )

    # parser.add_argument(
    #     "--input_roots",
    #     nargs="+",
    #     default=[
    #         "/media/aiofm/F/GOT-10KDataSet/full_data/test_data/test"
    #     ],
    #     help="输入数据根目录，可以传多个。例如 GOT-10K 的多个 split 路径。",
    # )

    parser.add_argument(
        "--input_roots",
        nargs="+",
        default=[
            "/media/aiofm/F/GOT-10KDataSet/full_data/val_data/val"
        ],
        help="输入数据根目录，可以传多个。例如 GOT-10K 的多个 split 路径。",
    )

    parser.add_argument(
        "--save_root",
        type=str,
        default="/media/aiofm/F/2026OnlyTiltFlow/15e-16/Input_25",
        help="输出数据保存路径。",
    )

    parser.add_argument(
        "--split",
        type=str,
        default="Val",
        choices=["Train", "Val", "Test"],
        help="数据集划分名称。",
    )

    parser.add_argument(
        "--strength",
        type=int,
        default=2,
        choices=[0, 1, 2],
        help="湍流强度：0弱，1中，2强。",
    )

    parser.add_argument(
        "--frames",
        type=int,
        default=25,
        help="每个训练样本的连续帧数。",
    )

    parser.add_argument(
        "--max_windows",
        type=int,
        default=None,
        help="最多生成多少个滑动窗口样本。默认不限制。",
    )

    parser.add_argument("--N", type=int, default=512)
    parser.add_argument("--D", type=float, default=0.305)
    parser.add_argument("--L", type=float, default=7000.0)
    parser.add_argument("--wvl", type=float, default=0.525e-6)

    parser.add_argument(
        "--img_ext",
        type=str,
        default=".png",
        choices=[".png", ".jpg", ".JPEG", ".jpeg"],
        help="保存图像格式。建议用 .png，避免 JPEG 压缩影响像素级监督。",
    )

    parser.add_argument(
        "--no_flo",
        action="store_true",
        help="只保存 .npy，不保存 .flo。",
    )

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    generate_split_dataset(
        input_roots=args.input_roots,
        save_root=args.save_root,
        split=args.split,
        strength=args.strength,
        frames=args.frames,
        max_windows=args.max_windows,
        N=args.N,
        D=args.D,
        L=args.L,
        wvl=args.wvl,
        img_ext=args.img_ext,
        save_flo=not args.no_flo,
        workers=None,
    )