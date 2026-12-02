"""Evaluate the Tower timestamped image sequence."""
import argparse
from dataclasses import asdict
import csv
import io
import json
import re
import statistics
from contextlib import ExitStack
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

from PIL import Image, ImageDraw

from dun_tilt.dun_tilt_test_partial import build_model_from_checkpoint, load_torch_checkpoint
from edge_curvature import edge_curvature


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, default=Path('/media/aiofm/F/OtherDataSet/MyMeasuredData/Towerdown'))
    g = p.add_mutually_exclusive_group()
    g.add_argument('--checkpoint', type=Path, default=Path('/media/aiofm/F/2026_09_03_UnfoldingNet_Train_Test/last.pt'))
    g.add_argument('--restored_dir', type=Path, default=Path('/media/aiofm/F/2026_09_03_UnfoldingNet_Train_Test/OtherDataSet/MyMeasuredData/Towerdown/down_02'),help='Score existing restored PNGs without rerunning inference')
    g.add_argument('--input_only', action='store_true')
    p.add_argument('--output_dir', type=Path, default=Path('/media/aiofm/F/2026_09_03_UnfoldingNet_Train_Test/OtherDataSet/MyMeasuredData/Towerdown/down_02'))
    p.add_argument('--device', default='auto')
    p.add_argument('--crop_size', type=int, default=256)
    p.add_argument('--weights', choices=['auto', 'model', 'ema'], default='auto')
    p.add_argument('--context', choices=['valid', 'replicate'], default='valid')
    p.add_argument('--clip_len', type=int, default=0, help='Use checkpoint clip length when zero')
    p.add_argument('--trim', type=int, default=0, help='Minimum number of frames to exclude at each end')
    p.add_argument('--log_every', type=int, default=5)
    p.add_argument('--cpu_threads', type=int, default=4)
    p.add_argument('--skip_niqe', action='store_true', help='Run curvature only when NIQE parameters are unavailable')
    p.add_argument('--niqe_backend', choices=['basicsr', 'pyiqa'], default='basicsr')
    # p.add_argument('--crop_xy', nargs=2, type=int, metavar=('X', 'Y'), default=(1250, 1430))
    p.add_argument('--crop_xy', nargs=2, type=int, metavar=('X', 'Y'), default=(1350, 1730))
    a = p.parse_args()
    if a.crop_xy is not None and (not a.crop_size or min(a.crop_xy) < 0):
        p.error('--crop_xy requires a positive --crop_size and nonnegative coordinates')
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

    with ExitStack() as stack:
        if a.input.is_dir():
            names = [f for f in a.input.iterdir() if f.is_file()]
            read = lambda f: f
        else:
            z = stack.enter_context(ZipFile(a.input))
            names = [n for n in z.namelist() if not n.endswith('/')]
            read = lambda f: io.BytesIO(z.read(f))
        names = [n for n in names if re.fullmatch(r'Image_\d{17}', Path(n).stem)
                 and Path(n).suffix.lower() in {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'}]
        names.sort(key=lambda n: int(Path(n).stem.rsplit('_', 1)[-1]))
        numbers = list(range(1, len(names)+1))
        if not names or len({Path(n).stem for n in names}) != len(names):
            p.error('Expected unique Image_TIMESTAMP frame names')
        images = []
        full_images = []
        crop_box = None
        for n in names:
            with Image.open(read(n)) as im:
                rgb = im.convert('RGB')
                full_images.append(rgb)
                w, h = rgb.size
                if a.crop_size:
                    s = a.crop_size
                    if s > min(h,w):
                        p.error('Crop exceeds frame size')
                    x, y = a.crop_xy if a.crop_xy is not None else ((w-s)//2, (h-s)//2)
                    if x+s > w or y+s > h:
                        p.error(f'Crop exceeds frame bounds: {n}')
                    if crop_box is not None and crop_box != (x, y, s, s):
                        p.error('Crop coordinates changed between frames')
                    crop_box = (x, y, s, s)
                    rgb = rgb.crop((x,y,x+s,y+s))
                images.append(np.array(rgb))
    if len({im.shape for im in images}) != 1 or min(images[0].shape[:2]) < 192:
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
    crop_dir = a.output_dir / 'input_crops'
    crop_dir.mkdir(exist_ok=True)
    input_dir = a.output_dir / 'input_frames'
    marked_dir = a.output_dir / 'input_frames_with_crop_box'
    input_dir.mkdir(exist_ok=True)
    marked_dir.mkdir(exist_ok=True)
    if model is not None:
        (a.output_dir/'restored').mkdir(exist_ok=True)
        video = torch.stack([tensor(im) for im in images])
    rows = []
    fields = ['frame', 'context_first', 'context_last', 'context_padded',
              'input_niqe', 'input_edge_curvature', 'output_niqe', 'output_edge_curvature']
    print(f'{len(images)} frames; scoring {len(targets)} target frames at {images[0].shape[:2]} on {device}', flush=True)
    with (a.output_dir/'metrics.csv').open('w', encoding='utf-8', newline='') as f, torch.inference_mode():
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for j,t in enumerate(targets, 1):
            ids = [max(0,min(len(images)-1,i)) for i in range(t-half,t+right+1)]
            filename = f'{Path(names[t]).stem}.png'
            full_image = full_images[t]
            full_image.save(input_dir / filename)
            marked = full_image.copy()
            x, y, w, h = crop_box or (0, 0, *full_image.size)
            ImageDraw.Draw(marked).rectangle(
                (x, y, x+w-1, y+h-1), outline='red', width=4
            )
            marked.save(marked_dir / filename)
            Image.fromarray(images[t]).save(crop_dir / (Path(names[t]).stem + ".png"))
            q,c = scores(images[t])
            row = dict(zip(fields, [Path(names[t]).name, numbers[ids[0]], numbers[ids[-1]],
                                    len(set(ids)) != frames, q, c, None, None]))
            if model is not None:
                clip = video[ids][None].to(device)
                y = model(clip, return_all=False)['restored'][0, half].float()
                if y.shape != clip.shape[2:] or not torch.isfinite(y).all():
                    raise RuntimeError(f'Invalid restored output at frame {numbers[t]}')
                rgb = (y.clamp(0, 1)*255 + .5).byte().permute(1,2,0).cpu().numpy()
                Image.fromarray(rgb).save(a.output_dir/'restored'/f'{Path(names[t]).stem}.png')
                row['output_niqe'],row['output_edge_curvature'] = scores(rgb.copy())
            elif a.restored_dir:
                with Image.open(a.restored_dir/f'{Path(names[t]).stem}.png') as im:
                    rgb = np.array(im.convert('RGB'))
                if rgb.shape != images[t].shape:
                    raise ValueError(f'Restored frame {numbers[t]} has a different size')
                row['output_niqe'],row['output_edge_curvature'] = scores(rgb)
            writer.writerow(row)
            f.flush()
            rows.append(row)
            if j == 1 or j % a.log_every == 0 or j == len(targets):
                print(f'{j}/{len(targets)}  {row}', flush=True)
    summary = dict(args=vars(a), crop_box_xywh=crop_box, frame_shape=list(images[0].shape), model_config=asdict(config) if config else None,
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


if __name__ == '__main__':
    main()






