"""Evaluate the RLR-AT video."""
import argparse
from dataclasses import asdict
import csv
import cv2
from tempfile import TemporaryDirectory
import json

import statistics

from pathlib import Path


import numpy as np
import torch

from PIL import Image, ImageDraw

from dun_tilt.dun_tilt_test_partial import build_model_from_checkpoint, load_torch_checkpoint
from edge_curvature import edge_curvature


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, default=Path('/media/aiofm/F/OtherDataSet/MyMeasuredData/Video_20220629110805799.avi'))
    g = p.add_mutually_exclusive_group()
    g.add_argument('--checkpoint', type=Path, default=Path('/media/aiofm/F/2026_09_03_UnfoldingNet_Train_Test/last.pt'))
    g.add_argument('--restored_dir', type=Path, default=Path('/media/aiofm/F/2026_09_03_UnfoldingNet_Train_Test/OtherDataSet/MyMeasuredData/01'))
    g.add_argument('--input_only', action='store_true')
    p.add_argument('--output_dir', type=Path, default=Path('/media/aiofm/F/2026_09_03_UnfoldingNet_Train_Test/OtherDataSet/MyMeasuredData/01'))
    p.add_argument('--device', default='auto')
    p.add_argument('--crop_size', type=int, default=512)
    p.add_argument('--weights', choices=['auto', 'model', 'ema'], default='auto')
    p.add_argument('--context', choices=['valid', 'replicate'], default='valid')
    p.add_argument('--clip_len', type=int, default=0, help='Use checkpoint clip length when zero')
    p.add_argument('--trim', type=int, default=0, help='Minimum number of frames to exclude at each end')
    p.add_argument('--log_every', type=int, default=5)
    p.add_argument('--cpu_threads', type=int, default=4)
    p.add_argument('--skip_niqe', action='store_true', help='Run curvature only when NIQE parameters are unavailable')
    p.add_argument('--niqe_backend', choices=['basicsr', 'pyiqa'], default='basicsr')
    p.add_argument('--max_frames', type=int, default=25, help='Maximum frames to read from --start_frame; 0 reads to the end')
    p.add_argument('--crop_xy', type=int, nargs=2, metavar=('X', 'Y'),  default=(1250, 550),
                   help='Top-left crop coordinates in the original frame')
    p.add_argument('--start_frame', type=int, default=1,
                   help='First source frame to read (1-based)')
    p.add_argument('--video_fps', type=float, default=None, help='Override playback FPS')
    a = p.parse_args()
    if a.checkpoint is None and a.restored_dir is None and not a.input_only:
        a.checkpoint = Path('/media/aiofm/F/2026_09_03_UnfoldingNet_Train_Test/last.pt')
    if a.video_fps is not None and (not np.isfinite(a.video_fps) or a.video_fps <= 0):
        p.error('--video_fps must be finite and positive')
    if a.start_frame < 1:
        p.error('--start_frame must be at least 1')
    if a.crop_xy is not None and (a.crop_size <= 0 or min(a.crop_xy) < 0):
        p.error('--crop_xy requires positive --crop_size and nonnegative coordinates')
    if a.crop_size < 0 or min(a.log_every, a.cpu_threads) < 1 or min(a.clip_len, a.trim) < 0:
        p.error('Require nonnegative crop, positive threads/log interval and nonnegative clip length and trim')
    device = torch.device(('cuda:0' if torch.cuda.is_available() else 'cpu') if a.device == 'auto' else a.device)
    torch.set_num_threads(a.cpu_threads)
    model = config = weights_used = None
    frames = a.clip_len or 5
    if a.checkpoint:
        checkpoint = load_torch_checkpoint(a.checkpoint)
        frames = a.clip_len or int(checkpoint.get('args', {}).get('clip_len', 5))
        model, config, weights_used = build_model_from_checkpoint(checkpoint, False, a.weights)
        model.to(device).eval()
    if frames < 1:
        p.error('Clip length must be positive')
    half = frames // 2
    right = frames - 1 - half

    if a.max_frames < 0:
        p.error('max_frames must be nonnegative')
    capture = cv2.VideoCapture(str(a.input))
    if not capture.isOpened():
        p.error(f'Cannot open video: {a.input}')
    fps = capture.get(cv2.CAP_PROP_FPS)
    cache = TemporaryDirectory(prefix='dun_board_frames_')
    images = []
    shape = None
    crop_box = None

    def read_frame(index, full=False):
        rgb = np.load(images[index], allow_pickle=False)
        if full or crop_box is None:
            return rgb
        x, y, s = crop_box
        return np.ascontiguousarray(rgb[y:y+s, x:x+s])

    try:
        for _ in range(a.start_frame - 1):
            if not capture.grab():
                p.error(f'--start_frame {a.start_frame} is beyond the end of the video')
        while not a.max_frames or len(images) < a.max_frames:
            ok, frame = capture.read()
            if not ok:
                break
            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            if shape is None:
                s = a.crop_size
                if s:
                    x, y = a.crop_xy if a.crop_xy is not None else ((w-s)//2, (h-s)//2)
                    if x < 0 or y < 0 or x+s > w or y+s > h:
                        p.error(f'Crop {(x, y, s, s)} exceeds frame bounds {(w, h)}')
                    crop_box = (x, y, s)
            elif rgb.shape != original_shape:
                p.error('Video frame dimensions changed')
            original_shape = rgb.shape
            shape = (a.crop_size, a.crop_size, 3) if a.crop_size else original_shape
            path = Path(cache.name) / f'{len(images):08d}.npy'
            np.save(path, rgb, allow_pickle=False)
            images.append(path)
    finally:
        capture.release()
    if not images:
        p.error('Video contains no decodable frames')
    numbers = list(range(a.start_frame, a.start_frame + len(images)))
    names = [f'{n:08d}.png' for n in numbers]
    if min(shape[:2]) < 192:
        p.error('Require equal frame sizes and at least 192 pixels on both sides for NIQE')
    left_trim = max(a.trim, half) if a.context == 'valid' else a.trim
    right_trim = max(a.trim, right) if a.context == 'valid' else a.trim
    targets = list(range(left_trim, len(images)-right_trim))
    if not targets:
        p.error('Too few frames for a complete window')

    niqe = None
    if not a.skip_niqe and a.niqe_backend == 'pyiqa':
        import pyiqa
        niqe = pyiqa.create_metric('niqe', device=device)
    elif not a.skip_niqe:
        from mirage_niqe import score as basic_niqe
    weights = np.array([.299,.587,.114])
    def tensor(rgb):
        return torch.from_numpy(rgb).permute(2,0,1).float().div(255)
    def scores(rgb):
        if a.skip_niqe:
            q = float('nan')
        elif niqe is not None:
            q = float(niqe(tensor(rgb)[None].to(device)).item())
        else:
            q = basic_niqe(rgb)
        c = edge_curvature((rgb.astype(np.float64)/255) @ weights)
        return (q if np.isfinite(q) else None, c)
    a.output_dir.mkdir(parents=True, exist_ok=True)
    input_dir = a.output_dir / 'input_frames'
    input_dir.mkdir(exist_ok=True)
    preview_dir = a.output_dir / 'input_frames_with_crop_box'
    if crop_box is not None:
        preview_dir.mkdir(exist_ok=True)
    if model is not None:
        (a.output_dir/'restored').mkdir(exist_ok=True)

    rows = []
    fields = ['frame', 'context_first', 'context_last', 'context_padded',
              'input_niqe', 'input_edge_curvature', 'output_niqe', 'output_edge_curvature']
    print(f'{len(images)} frames; scoring {len(targets)} target frames at {shape[:2]} on {device}', flush=True)
    with (a.output_dir/'metrics.csv').open('w', encoding='utf-8', newline='') as f, torch.inference_mode():
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for j,t in enumerate(targets, 1):
            ids = [max(0,min(len(images)-1,i)) for i in range(t-half,t+right+1)]
            input_rgb = read_frame(t)
            full_image = Image.fromarray(read_frame(t, full=True))
            full_image.save(input_dir / names[t])
            if crop_box is not None:
                x, y, s = crop_box
                ImageDraw.Draw(full_image).rectangle((x, y, x+s-1, y+s-1), outline='red', width=3)
                full_image.save(preview_dir / names[t])
            q,c = scores(input_rgb)
            row = dict(zip(fields, [Path(names[t]).name, numbers[ids[0]], numbers[ids[-1]],
                                    len(set(ids)) != frames, q, c, None, None]))
            if model is not None:
                clip = torch.stack([tensor(read_frame(i)) for i in ids])[None].to(device)
                y = model(clip, return_all=False)['restored'][0, half].float()
                if y.shape != clip.shape[2:] or not torch.isfinite(y).all():
                    raise RuntimeError(f'Invalid restored output at frame {numbers[t]}')
                rgb = (y.clamp(0, 1)*255 + .5).byte().permute(1,2,0).cpu().numpy()
                Image.fromarray(rgb).save(a.output_dir/'restored'/f'{Path(names[t]).stem}.png')
                row['output_niqe'],row['output_edge_curvature'] = scores(rgb.copy())
            elif a.restored_dir:
                with Image.open(a.restored_dir/f'{Path(names[t]).stem}.png') as im:
                    rgb = np.array(im.convert('RGB'))
                if rgb.shape != shape:
                    raise ValueError(f'Restored frame {numbers[t]} has a different size')
                row['output_niqe'],row['output_edge_curvature'] = scores(rgb)
            writer.writerow(row)
            f.flush()
            rows.append(row)
            if j == 1 or j % a.log_every == 0 or j == len(targets):
                print(f'{j}/{len(targets)}  {row}', flush=True)
    summary = dict(source_fps=fps,args=vars(a), frame_shape=list(shape), original_frame_shape=list(original_shape), crop_box_xywh=(*crop_box, crop_box[2]) if crop_box else None, model_config=asdict(config) if config else None,
                   weights_used=weights_used, clip_len=frames,
                   input_frames=len(images), scored_frames=len(rows), metrics={})
    for metric in ('niqe','edge_curvature'):
        key1,key2 = 'input_'+metric,'output_'+metric
        paired = [r for r in rows if r[key1] is not None and (a.input_only or r[key2] is not None)]
        summary['metrics'][metric] = dict(valid_frames=len(paired),
            input_mean=statistics.mean(r[key1] for r in paired) if paired else None,
            output_mean=statistics.mean(r[key2] for r in paired) if paired and not a.input_only else None)
    report = json.dumps(summary, indent=2, default=str, ensure_ascii=False)
    (a.output_dir/'summary.json').write_text(report+'\n', encoding='utf-8')
    print(report)
    try:
        if model is not None or a.restored_dir:
            video_fps = a.video_fps if a.video_fps is not None else (max(1, round(fps)) if np.isfinite(fps) and fps > 0 else 30)
            if not np.isfinite(video_fps) or video_fps <= 0:
                raise ValueError('Invalid source video FPS')
            h, w = shape[:2]
            video_path = a.output_dir / 'restored.mp4'
            writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*'mp4v'), video_fps, (w+w%2, h+h%2))
            if not writer.isOpened():
                raise RuntimeError(f'Cannot create {video_path}')
            try:
                for t in targets:
                    frame = cv2.imread(str((a.output_dir/'restored' if model is not None else a.restored_dir)/names[t]))
                    if frame is None:
                        raise RuntimeError(f'Cannot read restored frame {names[t]}')
                    writer.write(cv2.copyMakeBorder(frame, 0, h%2, 0, w%2, cv2.BORDER_REPLICATE))
            finally:
                writer.release()
    except (RuntimeError, ValueError, cv2.error) as exc:
        print(f'WARNING: Video export failed: {exc}', flush=True)
    cache.cleanup()


if __name__ == '__main__':
    main()











