# DUN-Tilt v5.2

Deep-unfolded restoration network for turbulence/tilt pixel displacement with degraded->clear flow supervision.

v5.2 is intentionally conservative. It keeps the proven v4 network and v4 loss, adds EMA, and reduces the gradient conflict between image restoration and flow estimation during joint training. It does **not** use the v5/v5.1 adaptive DC gates, final-stage MSE, or stage-loss curriculum.

## Main v5.2 changes

- v4 model architecture and parameter count are preserved.
- `image_to_flow_grad_scale` changes backward coupling only; forward outputs are unchanged.
- flow pretraining always uses coupling `1.0` (v4 behavior).
- joint training default coupling is `0.20`.
- EMA (`0.999` by default) is validated and checkpointed separately.
- `schedule_epochs=200` preserves the original v4 cosine schedule even when total training is extended.
- normal resume restores checkpoint optimizer state and checkpoint LR and does not jump upward.
- test/inference can select raw or EMA weights.

See `V5_2_DESIGN.md` for details and `VALIDATION_V5_2.md` for performed checks.

## Install

```bash
pip install -r requirements.txt
```

## Recommended fair training against v4

```bash
torchrun --standalone --nproc_per_node=4 train_ddp.py \
  --train_list /data/Input_25/train.txt \
  --val_list /data/Input_25/val.txt \
  --output_dir /data/runs/dun_v5_2 \
  --epochs 200 \
  --schedule_epochs 200 \
  --image_to_flow_grad_scale 0.20 \
  --ema_decay 0.999 \
  --amp bf16
```

For an exact v4-coupling control run, change only:

```bash
--image_to_flow_grad_scale 1.0
```

## Resume

```bash
torchrun --standalone --nproc_per_node=4 train_ddp.py \
  ... \
  --output_dir /data/runs/dun_v5_2 \
  --resume auto \
  --epochs 220 \
  --schedule_epochs 200
```

`resume=auto` uses `output_dir/last.pt`. By default the scheduler anchors to the saved checkpoint LR. Do not use `--restart_lr` unless a deliberate LR restart is desired.

## Fine-tune from v4

A strong v4 checkpoint is the preferred initialization for a fine-tuning experiment:

```bash
torchrun --standalone --nproc_per_node=4 train_ddp.py \
  --train_list /data/Input_25/train.txt \
  --val_list /data/Input_25/val.txt \
  --output_dir /data/runs/v5_2_from_v4 \
  --resume /data/runs/v4/last.pt \
  --epochs 220 \
  --schedule_epochs 200 \
  --image_to_flow_grad_scale 0.20 \
  --ema_decay 0.999 \
  --amp bf16
```

The model state is v4-compatible. The new behavior is training-only; there are no new trainable tensors to initialize.

## Checkpoints

- `flow_pretrained.pt`: end of flow-only pretraining.
- `best.pt`: best raw validation PSNR.
- `best_ema.pt`: best EMA validation PSNR.
- `last.pt`: latest raw + EMA weights and optimizer/LR state.

## Test

```bash
python dun_tilt_test_partial.py \
  --checkpoint /data/runs/dun_v5_2/best_ema.pt \
  --weights auto \
  --test_list /data/Input_25/test.txt \
  --output_dir /data/runs/dun_v5_2/test_results \
  --test_crop_size 256 \
  --max_samples 1000 \
  --amp fp16
```

`--weights auto` prefers `ema_model` if present. Use `--weights model` for the raw network.

## Folder contents

- `model.py`: v4 deep-unfolding model + backward-only gradient scaling.
- `losses.py`: v4 loss exactly (no final MSE/curriculum).
- `train_ddp.py`: DDP training, EMA, checkpoint-anchored LR and fixed schedule horizon.
- `data.py`: training/validation list reader.
- `dun_tilt_test_partial.py`: test metrics, optional flow-magnitude buckets, raw/EMA selection.
- `infer.py`: directory inference with raw/EMA selection.
- `restore_video_roi.py`: video/ROI restoration.
- `inspect_flow_stats.py`, `inspect_dataset_quality.py`: dataset diagnostics.
