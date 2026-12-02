# Physics-Guided-Turbulence-Restoration

Code for physics-guided deep unfolding for turbulence-induced geometric distortion correction.

This repository provides the implementation of **Physics-Guided Deep Unfolding Network for Interpretable Turbulence-Induced Pixel Shift Restoration**.

The method jointly estimates restored images and displacement fields from turbulence-degraded image sequences. It combines a learned initialization network with six unfolding stages, each containing a displacement update and an image update.

The repository includes dataset generation, training, evaluation, stage-wise analysis, and analytical module replacement experiments. The sections below follow the experimental order of the manuscript, starting with dataset generation.

**Authors:** Jiuming Cheng, Shuai Li, Jianyu Li, Wenqing Xu, and Wenyue Zhu.

## Dataset Generation

### Generation project

`ZernikeGenerateDataset/MakeTiltFlowDataset.py` generates paired clean images, tilt-degraded images, and ground-truth displacement fields from clean image sequences. Its turbulence-induced tilt fields are generated using the spatial correlation and spectral synthesis routines in `TurbSim_v1_main.py` and related modules.

This generation entry point simulates geometric distortion. It does not explicitly apply an additional atmospheric blur kernel.

### Physical parameters

| Argument | Meaning | Default |
|---|---|---|
| `--N` | Generated image width and height | 512 pixels |
| `--D` | Aperture diameter | 0.305 m |
| `--L` | Propagation distance | 7000 m |
| `--wvl` | Wavelength | 0.525 × 10⁻⁶ m |
| `--strength` | Turbulence strength index | 2 |
| `--frames` | Frames per generated list entry | 25 |

The strength indices correspond to:

| `--strength` | Refractive-index structure parameter, Cn² |
|---|---|
| 0 | 2 × 10⁻¹⁶ m⁻²ᐟ³ |
| 1 | 5 × 10⁻¹⁶ m⁻²ᐟ³ |
| 2 | 15 × 10⁻¹⁶ m⁻²ᐟ³ |

The generator resizes each source frame to `N × N`. The generated image size is separate from the `256 × 256` crops used for network training and evaluation.

### Generate a split

Run the following from the `ZernikeGenerateDataset` directory. All paths beginning with `/path/to/` are examples and must be replaced with local paths.

```bash
python MakeTiltFlowDataset.py \
    --input_roots /path/to/clean/train_sequences \
    --save_root /path/to/generated_dataset \
    --split Train \
    --strength 2 \
    --frames 25 \
    --N 512 \
    --D 0.305 \
    --L 7000 \
    --wvl 0.525e-6
```

Repeat with separate source sequences and `--split Val` or `--split Test` to generate validation and test data. Keep source sequences disjoint across splits. Obtain the source imagery from its original provider under the applicable terms.

The output contains:

```text
generated_dataset/
├── Train/
│   ├── Origin/
│   ├── Tilt/
│   └── Flow/
├── train.txt
└── train_meta.json
```

Each line of `train.txt` contains whitespace-separated paths in this order:

```text
clean_1 ... clean_N degraded_1 ... degraded_N flow_1.npy ... flow_N.npy
```

Here, `N` denotes the number of frames in the list entry, not the image-size argument. Avoid whitespace in data paths because the readers split each line on whitespace.

Each flow array has shape `[2, H, W]` and uses pixel units:

```text
flow[0] = horizontal displacement dx
flow[1] = vertical displacement dy
clear_x = degraded_x + dx
clear_y = degraded_y + dy
```

The displacement is defined on the degraded-image grid and points to sampling positions on the clean-image grid. The same field is used to generate the degraded image and its geometric supervision. The spatial mean of each displacement component is removed during generation.

The generator saves `.npy` flow files and, by default, additional `.flo` files. Use `--no_flo` to omit `.flo` files. The training reader uses the `.npy` files.

Generation is stochastic. Exact reproduction of a particular test set requires the original generated files and list ordering; regenerating data with the same physical parameters does not guarantee identical samples.

## Environment and Project Layout

The uploaded restoration project has the following nested structure:

```text
dun_tilt_decoupled_v5_2_LPIPS/
└── dun_tilt_decoupled_v5_2/
    ├── analyze_stages_with_initialization.py
    ├── analyze_displacement_updates.py
    ├── analyze_image_updates.py
    ├── initializer_analytic_rule.py
    ├── flow_analytic_rule.py
    ├── image_analytic_rule.py
    ├── aligned_analysis_data.py
    ├── test_tower_save_crops.py
    ├── test_BVI_roi_input.py
    ├── test_otis_fixed_roi_input.py
    ├── test_RLR_Dataset_roi_input.py
    └── dun_tilt/
        ├── model.py
        ├── data.py
        ├── losses.py
        ├── train_ddp.py
        ├── dun_tilt_test_partial.py
        └── requirements.txt
```

Unless otherwise stated, run restoration commands from the inner `dun_tilt_decoupled_v5_2` directory, which contains the analysis scripts and the `dun_tilt` package. If the folders were flattened during upload, adjust the initial working directory accordingly.

Install a compatible PyTorch/torchvision pair for your hardware, followed by the project dependencies:

```bash
pip install -r dun_tilt/requirements.txt
pip install scipy matplotlib tqdm
```

`scipy` is also required by the dataset generator and edge curvature evaluation. Install `pyiqa` separately if using the optional `pyiqa` NIQE backend.

The manuscript reports experiments with Python 3.10.10, PyTorch 1.13.1, and CUDA 11.6 on two NVIDIA A40 GPUs. The uploaded `requirements.txt` instead specifies `torch>=2.1`. These are different environment specifications; the requirements file should not be interpreted as an exact export of the manuscript environment.

Several scripts retain machine-specific default paths. Explicitly provide checkpoint, data, and output paths in the commands. The examples below use Bash line continuations and are intended for a Linux terminal.

Pretrained checkpoints and metric weights are not included in the supplied project archives. Supply a compatible trained checkpoint before evaluation. The paper evaluations use EMA model parameters; `--weights ema` selects those parameters when available in the checkpoint.

## Training Details

The network implementation is in `dun_tilt/model.py`, the data reader in `dun_tilt/data.py`, and the training objective in `dun_tilt/losses.py`.

The manuscript configuration uses five input frames, six unfolding stages, a feature width of 32, and a proximal depth of four. Training uses `256 × 256` random crops, AdamW, learning-rate warm-up followed by cosine decay, and EMA parameter averaging.

Example two-GPU training command:

```bash
torchrun --standalone --nproc_per_node=2 dun_tilt/train_ddp.py \
    --train_list /path/to/generated_dataset/train.txt \
    --val_list /path/to/generated_dataset/val.txt \
    --output_dir /path/to/experiments/training \
    --clip_len 5 --crop_size 256 --val_crop_size 256 \
    --stages 6 --width 32 --prox_depth 4 \
    --batch_size 2 --workers 6 --epochs 300 \
    --train_max_samples 350000 --val_max_samples 50000 \
    --lr 1e-4 --min_lr 1e-6 --warmup_epochs 5 \
    --flow_pretrain_epochs 12 --joint_ramp_epochs 5 \
    --amp fp16 --seed 3407 --ema_decay 0.999
```

`--batch_size` is the per-GPU batch size. Two GPUs with a batch size of two give a global batch size of four without gradient accumulation. The command explicitly sets the manuscript's sample limits because the uploaded training script defaults to smaller limits of 3,500 and 500.

Training begins with displacement-focused pretraining and then introduces the joint restoration objective. Use the saved training arguments and checkpoint configuration when reproducing a specific experiment.

## Experimental Results

### Quantitative evaluation on synthetic turbulent videos

```bash
python dun_tilt/dun_tilt_test_partial.py \
    --checkpoint /path/to/checkpoint.pt \
    --weights ema \
    --test_list /path/to/generated_dataset/test.txt \
    --output_dir /path/to/results/synthetic \
    --list_format clean_degraded_flow \
    --clip_len 5 --test_crop_size 256 \
    --sample_start 0 --max_samples 1000 \
    --device cuda:0 --amp none \
    --lpips_space rgb --lpips_net alex \
    --ci_bootstrap 5000 --ci_seed 3407
```

This example selects the first 1,000 nonempty entries. Use `--max_samples 0` to evaluate all remaining entries, or set the exact sample range used for the desired paper experiment.

The reader selects a centered temporal clip when a list entry contains more than five frames and applies a deterministic center crop. Evaluation covers the selected clip frames. Reported metrics include PSNR and SSIM (higher is better) and LPIPS (lower is better). Ground-truth flow entries additionally support displacement diagnostics.

The script writes `summary.json` under `--output_dir`. It also supports sequence-level bootstrap confidence intervals. LPIPS requires pretrained backbone and calibration weights. For offline execution, specify `--lpips_backbone_weights` and `--lpips_linear_weights`; see `LPIPS_README.md` and `dun_tilt/lpips_metrics.py`.

To relocate data paths recorded in an existing list, use `--path_prefix_old` and `--path_prefix_new` where supported.

### Visual evaluation on the synthetic dataset

The following scripts save restored sequences and displacement visualizations:

- `dun_tilt/visualize_v52_save_sequence_and_flow.py`
- `dun_tilt/visualize_v52_save_sequence_flow_with_clean.py`

Use their `--help` output to specify the checkpoint, test list, sample index, displayed frame, and output location. The visualization ROI is defined after the test crop; it is distinct from the input-cropping options of the real-data scripts.

### Cross-dataset generalization on real captured datasets

| Dataset or input | Evaluation script |
|---|---|
| Tower image sequence | `test_tower_save_crops.py` |
| BVI-CLEAR image sequence | `test_BVI_roi_input.py` |
| OTIS Fixed Backgrounds sequence | `test_otis_fixed_roi_input.py` |
| RLR-AT video | `test_RLR_Dataset_roi_input.py` |
| Locally captured AVI video | `test_lbas_avi_fixed.py` |

Example BVI-CLEAR evaluation:

```bash
python test_BVI_roi_input.py \
    --input /path/to/Mirage_sequence \
    --checkpoint /path/to/checkpoint.pt --weights ema \
    --output_dir /path/to/results/bvi \
    --roi 0 0 256 256 --crop_size 256 \
    --context valid --trim 7 --device cuda:0
```

`--roi X Y W H` specifies an input region in original-image coordinates in the BVI, OTIS, and RLR ROI-input scripts. For Tower, use `--crop_xy X Y` together with `--crop_size`. Inspect the selected region before comparing methods. Frame selection, temporal boundary handling, and trimming must also remain consistent across methods.

The real-data scripts report NIQE and edge curvature scores. NIQE is lower-is-better. A lower edge curvature score indicates less bending along the selected strong edges, but can also be affected by smoothing and scene content. Interpret these diagnostics alongside visual detail and artifact inspection.

The default local NIQE implementation requires `niqe_pris_params.npz` beside `mirage_niqe.py`; this parameter file is not present in the supplied archive. Alternatively, select `--niqe_backend pyiqa` and provide the weights required by that backend. `--skip_niqe` explicitly disables NIQE and runs the remaining diagnostics.

### Stage-wise evaluation of the unfolding network

```bash
python analyze_stages_with_initialization.py \
    --checkpoint /path/to/checkpoint.pt --weights ema \
    --test_list /path/to/generated_dataset/test.txt \
    --output_dir /path/to/results/stage_analysis \
    --clip_len 5 --crop_size 256 \
    --sample_start 0 --max_samples 1000 \
    --metric_frames all --device cuda:0
```

The analysis distinguishes the degraded input, initialization (stage 0), and unfolding stages 1–6. It reports reconstruction quality, displacement endpoint error (EPE, in pixels), and reprojection MAE with image intensities normalized to `[0,1]`, including initialization reprojection MAE.

Use the same test list, sample range, temporal clip, spatial crop, checkpoint, and evaluated frames when comparing these diagnostics with the main test results. `aligned_analysis_data.py` provides the shared analysis reader.

### Analysis of the initialization network

The initialization diagnostics include:

| Script | Purpose |
|---|---|
| `validate_initializer_hypotheses.py` | Compare responses under controlled input interventions |
| `check_initializer_bias_origin_fixed.py` | Examine displacement bias using dataset and constant-input controls |
| `validate_initializer_benefit.py` | Compare initialization with controls for displacement and resampling effects |

Run each script with `--help` to inspect its specific options. Set the checkpoint, data lists, sample limits, and output directory explicitly. These experiments distinguish input-dependent predictions, uniform displacement tendencies, and interpolation-related changes in reconstruction scores.

### Analysis of the displacement update network

```bash
python analyze_displacement_updates.py \
    --checkpoint /path/to/checkpoint.pt --weights ema \
    --test_list /path/to/generated_dataset/test.txt \
    --output_dir /path/to/results/displacement_updates \
    --clip_len 5 --crop_size 256 --max_samples 1000 \
    --metric_frames all --device cuda:0
```

The script examines all unfolding stages. It separates the physical displacement step from the learned correction, records EPE inside each update, and evaluates update direction agreement and the fraction of pixels with improved displacement estimates. The tracing implementation is in `dun_tilt/displacement_trace.py`.

### Analysis of the image update network

```bash
python analyze_image_updates.py \
    --checkpoint /path/to/checkpoint.pt --weights ema \
    --test_list /path/to/generated_dataset/test.txt \
    --output_dir /path/to/results/image_updates \
    --clip_len 5 --crop_size 256 --max_samples 1000 \
    --metric_frames all --frequency_sigma 1.0 --device cuda:0
```

The script separates the physical image step and learned image correction and examines reconstruction changes at each stage. It additionally analyzes low- and high-frequency errors using Gaussian decomposition. `--frequency_sigma` controls the decomposition scale. The tracing implementation is in `dun_tilt/image_update_trace.py`.

## Ablation Study

The analytical replacement experiments retain the trained parameters of the remaining network. They evaluate sensitivity to replacing a learned component without retraining the complete model.

Fit analytical rules on a training/calibration subset, then evaluate on a separate held-out test subset. Always provide `--data_list` explicitly: the uploaded scripts default to a test-list path even in fitting mode.

### Ablation study of the initialization network

Fit the initialization rule:

```bash
python initializer_analytic_rule.py --mode fit \
    --checkpoint /path/to/checkpoint.pt --weights ema \
    --data_list /path/to/generated_dataset/train.txt \
    --rule /path/to/rules/initializer.json \
    --output_dir /path/to/results/initializer_fit \
    --clip_len 5 --crop_size 256 --max_samples 1000
```

Evaluate the fitted rule and initialization baselines:

```bash
python initializer_analytic_rule.py --mode evaluate \
    --checkpoint /path/to/checkpoint.pt --weights ema \
    --data_list /path/to/generated_dataset/test.txt \
    --rule /path/to/rules/initializer.json \
    --output_dir /path/to/results/initializer_replacement \
    --clip_len 5 --crop_size 256 --max_samples 1000
```

The experiment compares the original initializer, zero displacement, constant displacement, and the fitted registration-based analytical rule. The original displacement inversion and image warping operations remain in use.

### Ablation study of the displacement update network

Run the same fitting and evaluation commands above with `flow_analytic_rule.py` instead of `initializer_analytic_rule.py`. Use a separate rule path, such as `/path/to/rules/displacement.json`, and separate output directories.

This experiment replaces the learned displacement correction while retaining the physical displacement update. Stage-specific rule coefficients characterize how the fitted analytical terms contribute at different stages.

### Ablation study of the image update network

Run the fitting and evaluation commands with `image_analytic_rule.py`. Use a separate rule path, such as `/path/to/rules/image.json`, and separate output directories.

This experiment replaces the learned image correction while retaining the physical image update. The fitted rule uses stage-specific coefficients for its analytical image terms.

The replacement scripts save fitted rules as JSON files. Evaluation outputs include `replacement_metrics.csv`, `replacement_summary.csv`, and `summary.json`. Preserve the rule JSON files together with the calibration subset, checkpoint, and evaluation arguments for reproducibility.

## Reproducibility Notes

- The example commands use explicit paths and sample counts; adjust them to the exact experiment being reproduced.
- Use the same checkpoint, EMA selection, input frame count, color processing, spatial crop, and metric definitions across comparable evaluations.
- Keep calibration samples separate from held-out evaluation samples in analytical replacement experiments.
- The two projects provide generation and restoration code; they do not by themselves provide the exact generated data, pretrained checkpoints, or all third-party metric weights used in the manuscript.
- Script defaults and the manuscript configuration are not identical in every case. Record the actual command and saved arguments for each experiment.

## Citation and Contact

If this implementation supports your research, please cite **Physics-Guided Deep Unfolding Network for Interpretable Turbulence-Induced Pixel Shift Restoration**, by Jiuming Cheng, Shuai Li, Jianyu Li, Wenqing Xu, and Wenyue Zhu. Formal publication details will be added when available.

For implementation questions, please open an issue in this repository.
