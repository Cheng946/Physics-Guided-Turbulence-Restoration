# DUN-Tilt v5.2 design

## Goal

v5.2 intentionally returns to the v4 network/loss/training baseline and changes only two things that had positive or well-motivated evidence:

1. Exponential Moving Average (EMA) evaluation/checkpointing.
2. A controllable image-to-flow backward-gradient coupling during joint training.

The v5/v5.1 spatial DC gates, final-stage MSE, and stage-decay curriculum are not used in v5.2.

## Network

The learnable model structure is the same as v4:

- flow initializer;
- stage-wise flow data consistency;
- 3-D learned flow proximal operator;
- numerical degraded->clear flow inversion;
- stage-wise image data consistency;
- 3-D learned image proximal operator;
- identity-initialized v4 unfolding preconditioners/proximal scales.

v5.2 adds **no trainable parameter**.

## Image-to-flow gradient decoupling

The helper

```python
x_detached = x.detach()
x_scaled = x_detached + gamma * (x - x_detached)
```

has exactly the same forward value as `x`. Its backward derivative with respect to `x` is `gamma`.

During flow pretraining v5.2 uses:

```text
gamma = 1.0
```

so flow pretraining is the v4 baseline.

During joint training the default is:

```text
gamma = 0.20
```

The gradient scaling is applied only on the flow tensors consumed by the image-restoration path. The physical forward values, predicted flow, restored image and test-time output are unchanged.

CLI:

```bash
--image_to_flow_grad_scale 0.20
```

Recommended A/B values are `1.0` (exact v4 coupling), `0.5`, `0.2`, and `0.0`.

## EMA

Default:

```bash
--ema_decay 0.999
```

The training script validates both raw and EMA weights during joint training and stores:

- `best.pt`: best raw validation PSNR;
- `best_ema.pt`: best EMA validation PSNR;
- `last.pt`: raw + EMA state for resume.

Test/inference tools accept:

```bash
--weights auto
--weights model
--weights ema
```

`auto` prefers EMA when the checkpoint contains it.

## Loss and deep supervision

v5.2 restores the v4 loss exactly:

- Charbonnier image reconstruction;
- SSIM loss;
- edge loss;
- supervised flow EPE;
- flow-only photometric loss `warp(clean, predicted_flow) -> degraded`;
- image-only physics loss `warp(restored, GT_flow) -> degraded`;
- edge-aware flow smoothness;
- fixed `stage_decay = 0.8`.

There is no final-stage MSE and no stage-decay curriculum.

## LR schedule

v5.2 adds `--schedule_epochs`, default 200. This decouples the LR curve length from the number of epochs actually executed.

For a fresh run:

```text
--epochs 200 --schedule_epochs 200
```

reproduces the v4 warmup + cosine schedule.

If training is extended:

```text
--epochs 240 --schedule_epochs 200
```

the first 200 epochs keep the same v4 LR curve and epochs 201-240 stay at `min_lr`. Changing total epochs no longer changes the earlier cosine trajectory.

Normal resume still uses checkpoint-anchored LR and cannot jump upward unless `--restart_lr` is explicitly supplied.

## Recommended experiment

For a fair from-scratch comparison with v4:

```bash
torchrun --standalone --nproc_per_node=4 train_ddp.py \
  --train_list /path/train.txt \
  --val_list /path/val.txt \
  --output_dir /path/v5_2 \
  --epochs 200 \
  --schedule_epochs 200 \
  --image_to_flow_grad_scale 0.20 \
  --ema_decay 0.999 \
  --amp bf16
```

To test whether gradient decoupling itself is responsible for a gain, run the identical configuration with `--image_to_flow_grad_scale 1.0`.

For fine-tuning from a strong v4 checkpoint, use a separate output directory and `--resume /path/to/v4/checkpoint.pt`; normal resume keeps the checkpoint LR. Do not use `--restart_lr` unless deliberately restarting the optimization.
