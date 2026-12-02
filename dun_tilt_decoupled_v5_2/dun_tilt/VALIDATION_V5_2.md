# v5.2 validation

## Static checks

All project Python files pass `python -m py_compile`.

## Forward equivalence to v4

A v4 model and v5.2 model were instantiated with identical configurations and the same state dict. On the same random clip, maximum absolute differences were:

```text
restored       v4 vs v5.2(gamma=1.0): 0.0
flow           v4 vs v5.2(gamma=1.0): 0.0
inverse_flow   v4 vs v5.2(gamma=1.0): 0.0
synthesized    v4 vs v5.2(gamma=1.0): 0.0
inverse_warped v4 vs v5.2(gamma=1.0): 0.0
```

The same forward outputs also had maximum absolute difference `0.0` with `gamma=0.2`. This is expected because the gradient-scaling operator changes backward derivatives only.

## Gradient decoupling check

Using only a reconstruction loss on `restored`, the gradient norm of the `flow_init` parameters was measured:

```text
gamma = 1.0 : 0.4802685
gamma = 0.2 : 0.0922758
```

Thus the image-side backward influence on the flow initializer is strongly reduced while the forward output stays unchanged.

## CLI training smoke test

A tiny synthetic dataset was used to run:

1. flow pretraining;
2. joint training with `image_to_flow_grad_scale=0.2`;
3. raw + EMA validation;
4. `best.pt`, `best_ema.pt`, `last.pt` checkpoint creation;
5. `resume=auto` continuation.

The resumed checkpoint restored AdamW state for all optimizer parameters and restored checkpoint LRs:

```text
image      1e-6
flow       1e-6
unfolding  1e-7
```

The next epoch kept those LRs instead of increasing them.

## Test smoke test

`dun_tilt_test_partial.py --weights auto` successfully loaded `best_ema.pt`, selected the EMA state, ran the test set, and produced `metrics.csv`, `summary.json`, and `comparison.png`.

## v4 checkpoint resume compatibility

A v5.2 smoke checkpoint was converted to v4-style metadata by removing all EMA/v5.2-only fields. v5.2 then resumed it successfully:

```text
AdamW states restored: 42/42
checkpoint LR: [1e-6, 1e-6, 1e-7]
EMA: initialized from the loaded v4 model
next epoch LR: [1e-6, 1e-6, 1e-7]
```

This exercises the intended v4 -> v5.2 transition: model and optimizer state are restored, while EMA starts from the loaded v4 weights.
