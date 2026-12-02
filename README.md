# Physics-Guided-Turbulence-Restoration
Code for physics-guided deep unfolding for turbulence-induced geometric distortion correction.
This repository provides the implementation of [Physics-Guided Deep Unfolding Network for Interpretable Turbulence-Induced Pixel Shift Restoration].

The method jointly estimates restored images and displacement fields from turbulence-degraded image sequences. It combines a learned initialization network with six unfolding stages, each containing a displacement update and an image update.

The repository includes training, evaluation, stage-wise analysis, and analytical module replacement experiments.

Authors: [Jiuming Cheng, Shuai Li, Jianyu Li, Wenqing Xu and Wenyue Zhu]

# 1. Repository Contents

The code supports:

Training the proposed restoration network.

Evaluating synthetic sequences using PSNR, SSIM, and LPIPS.

Inspecting initialization and intermediate unfolding outputs.

Analyzing the displacement and image updates.

Replacing learned modules with fitted analytical rules while keeping the remaining network parameters fixed.

The method primarily addresses turbulence-induced geometric distortion. The geometric observation model does not explicitly model the complete atmospheric blur process.

# 2. Requirements

The experiments were conducted using:

Component

Version

Operating system

[e.g., Ubuntu version]

Python

[Tested version]

PyTorch

[Tested version]

CUDA

[Tested version]

GPU

[GPU model and memory]

Install PyTorch with a build appropriate for your environment, and then install the remaining dependencies:

pip install -r requirements.txt

Some evaluation metrics require additional pretrained weights. See the evaluation instructions below for their download links and expected locations.

3. Pretrained Model

Download the checkpoint corresponding to the paper from:

[Checkpoint download link]

Checkpoint

Configuration

Parameter type

[Checkpoint filename]

Five input frames; six unfolding stages

EMA

The reported results use the exponential moving average (EMA) of the trained model parameters.

Use the checkpoint together with its corresponding network configuration. Changes to the architecture or preprocessing may affect compatibility and evaluation results.

4. Data Preparation

4.1 Synthetic Data

The synthetic data contain clean image sequences, turbulence-degraded sequences, and ground-truth displacement fields.

Prepare the dataset following [path to the dataset preparation instructions].

The data list format is:

[Insert an actual example from the released data list]

Specify the dataset location through command-line arguments or configuration files. Replace local absolute paths before running the code on another machine.

The training, validation, and test partitions used in the paper are provided in [directory or download link]. Any overlap between their source videos or scenes should follow the partitioning protocol described in the paper.

4.2 Real Captured Data

The real-data evaluation includes:

Our captured tower sequence.

BVI-CLEAR.

OTIS.

RLR-AT.

Dataset sources and preparation instructions are provided in [documentation path].

Third-party datasets should be obtained from their original providers and used according to their respective terms. Only data authorized for redistribution are included in this repository.

5. Quick Start

Run restoration with a pretrained checkpoint:

python [inference_script.py] \
    --checkpoint [path/to/checkpoint] \
    --input [path/to/input] \
    --output_dir results/example

Replace the script name and arguments above with the verified inference command for this repository.

The output directory contains [describe the actual saved images, videos, and result files].

6. Evaluation

6.1 Synthetic Sequences

Run:

python dun_tilt_test_partial.py \
    [insert the verified evaluation arguments]

The evaluation reports:

Metric

Preferred direction

PSNR

Higher

SSIM

Higher

LPIPS

Lower

For reproducing the paper, use the released checkpoint, sample list, temporal frame selection, spatial crops, color conversion, and metric configuration.

The evaluation protocol is:

Setting

Value

Input clip length

5

Spatial crop

256 × 256 pixels

Evaluated frames

[Specify the actual frame selection]

Metric color space

[Specify the actual setting]

LPIPS backbone

[Specify the actual backbone]

Aggregation

[Specify the actual averaging procedure]

LPIPS requires pretrained feature-extraction and calibration weights. Download instructions and offline weight locations are provided in [documentation path].

6.2 Real Captured Sequences

Use the corresponding real-data evaluation scripts:

Dataset

Script

Tower

[Actual script filename]

BVI-CLEAR

[Actual script filename]

OTIS

[Actual script filename]

RLR-AT

[Actual script filename]

Where supported, specify the input region using:

--roi X Y W H

Here, X and Y specify the top-left position, while W and H specify the region width and height in pixels. Refer to each script for the coordinate convention and whether the region is cropped before network inference.

The scripts report NIQE and edge curvature diagnostics. Lower edge curvature indicates less bending of the detected edges, but the score is also affected by image content and smoothing. It should be interpreted together with visual results and detail preservation.

[If the released code uses Edge Guard or blur-matched evaluation, describe the exact output keys and procedure here.]

7. Stage-wise Analysis

The stage-wise analysis records image and displacement estimates after initialization and successive unfolding updates.

python analyze_stages_with_initialization.py \
    [insert the verified arguments]

The analysis reports:

PSNR and SSIM.

Displacement endpoint error (EPE), in pixels.

Reprojection mean absolute error (MAE), with image intensities normalized to [0, 1].

Stage 0 denotes initialization. Stages 1–6 denote the successive unfolding outputs. The degraded input is reported separately.

EPE evaluates displacement accuracy against ground truth. Reprojection MAE evaluates consistency with the geometric observation model.

8. Module Analysis

Additional scripts examine the behavior of individual modules:

Analysis

Script

Initialization bias and spatial templates

check_initializer_bias_template.py

Competing initialization hypotheses

validate_initializer_hypotheses.py

Displacement update analysis

[Actual script filename]

Image update analysis

[Actual script filename]

The diagnostic protocols, evaluated samples, and output fields are described in [documentation path].

These experiments characterize the behavior of the trained network under the tested conditions.

9. Analytical Replacement Experiments

The replacement experiments examine the following components:

Initialization network.

Learned displacement correction.

Learned image correction.

Analytical rules are fitted on the calibration subset and evaluated on a separate test subset. The downstream network parameters remain fixed, and the replacement experiments do not involve retraining the complete model.

Experiment

Rule-fitting script

Evaluation script

Initialization replacement

[Filename]

[Filename]

Displacement correction replacement

[Filename]

[Filename]

Image correction replacement

[Filename]

[Filename]

The fitted parameters and reproduction commands are provided in [directory or documentation path].

10. Reproducing the Paper

Paper experiment

Configuration or instructions

Synthetic-data comparison

[Path]

Real-data visual evaluation

[Path]

Stage-wise evaluation

[Path]

Initialization analysis

[Path]

Displacement update analysis

[Path]

Image update analysis

[Path]

Analytical replacement experiments

[Path]

The paper-associated release is [release tag].

Reproduction requires the specified checkpoint, data partitions, and evaluation settings. Numerical results may vary slightly across software versions and hardware platforms.
