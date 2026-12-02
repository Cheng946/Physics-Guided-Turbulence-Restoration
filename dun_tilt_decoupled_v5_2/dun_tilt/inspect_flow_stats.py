from __future__ import annotations

import argparse
import math
import random
from pathlib import Path

import numpy as np


def rewrite(path: str, old: str, new: str) -> str:
    return path.replace(old, new, 1) if old else path


def main() -> None:
    parser = argparse.ArgumentParser("Inspect degraded->clear flow statistics")
    parser.add_argument("--list_file", required=True)
    parser.add_argument("--clip_len", type=int, default=5)
    parser.add_argument("--max_files", type=int, default=500)
    parser.add_argument("--pixels_per_file", type=int, default=20000)
    parser.add_argument("--path_prefix_old", default="")
    parser.add_argument("--path_prefix_new", default="")
    parser.add_argument("--seed", type=int, default=3407)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    lines = [line.strip() for line in Path(args.list_file).read_text(encoding="utf-8").splitlines() if line.strip()]
    flow_paths: list[str] = []
    for line in lines:
        tokens = line.split()
        if len(tokens) % 3:
            raise ValueError(f"Expected 3*N tokens, got {len(tokens)}")
        n = len(tokens) // 3
        flow_paths.extend(rewrite(p, args.path_prefix_old, args.path_prefix_new) for p in tokens[2 * n :])

    rng.shuffle(flow_paths)
    flow_paths = flow_paths[: max(args.max_files, 1)]
    samples = []
    component_samples = []
    file_maxima = []
    for path in flow_paths:
        flow = np.load(path, allow_pickle=False).astype(np.float32, copy=False)
        if flow.ndim == 3 and flow.shape[-1] == 2:
            flow = np.transpose(flow, (2, 0, 1))
        if flow.ndim != 3 or flow.shape[0] != 2:
            raise ValueError(f"Unsupported flow shape {flow.shape}: {path}")
        flat = flow.reshape(2, -1)
        count = min(flat.shape[1], max(args.pixels_per_file, 1))
        ids = np.asarray(rng.sample(range(flat.shape[1]), count), dtype=np.int64) if count < flat.shape[1] else np.arange(flat.shape[1])
        picked = flat[:, ids]
        mag = np.sqrt(np.square(picked).sum(axis=0))
        samples.append(mag)
        component_samples.append(np.abs(picked).reshape(-1))
        file_maxima.append(float(np.sqrt(np.square(flat).sum(axis=0)).max()))

    magnitude = np.concatenate(samples)
    component = np.concatenate(component_samples)
    qs = [50, 90, 95, 99, 99.5, 99.9, 100]
    print(f"files={len(flow_paths)}, sampled_pixels={magnitude.size}")
    print("magnitude percentiles (pixels):")
    for q, value in zip(qs, np.percentile(magnitude, qs)):
        print(f"  p{q:g}: {value:.4f}")
    print("absolute component percentiles (pixels):")
    for q, value in zip(qs, np.percentile(component, qs)):
        print(f"  p{q:g}: {value:.4f}")
    p999 = float(np.percentile(component, 99.9))
    recommended = max(2, int(math.ceil(p999 * 1.25)))
    print(f"recommended --max_flow: about {recommended} (1.25 x component p99.9)")
    print(f"largest full-file magnitude seen: {max(file_maxima):.4f}")


if __name__ == "__main__":
    main()
