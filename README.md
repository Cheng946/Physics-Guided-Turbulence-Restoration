# Physics-Guided-Turbulence-Restoration
Code for physics-guided deep unfolding for turbulence-induced geometric distortion correction.
This repository provides the implementation of [Physics-Guided Deep Unfolding Network for Interpretable Turbulence-Induced Pixel Shift Restoration].

The method jointly estimates restored images and displacement fields from turbulence-degraded image sequences. It combines a learned initialization network with six unfolding stages, each containing a displacement update and an image update.

The repository includes training, evaluation, stage-wise analysis, and analytical module replacement experiments.

Authors: [Jiuming Cheng, Shuai Li, Jianyu Li, Wenqing Xu and Wenyue Zhu]

1. Repository Contents

The code supports:

Training the proposed restoration network.

Evaluating synthetic sequences using PSNR, SSIM, and LPIPS.

Evaluating real captured sequences using NIQE and edge curvature diagnostics.

Inspecting initialization and intermediate unfolding outputs.

Analyzing the displacement and image updates.

Replacing learned modules with fitted analytical rules while keeping the remaining network parameters fixed.

The method primarily addresses turbulence-induced geometric distortion. The geometric observation model does not explicitly model the complete atmospheric blur process.
