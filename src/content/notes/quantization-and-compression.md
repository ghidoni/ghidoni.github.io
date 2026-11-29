---
title: 'Quantization & Model Compression'
summary: 'Reducing memory footprint, bandwidth pressure, and compute cost via low-precision formats and pruning.'
tags: ['inference', 'efficiency']
created: 2026-11-28
updated: 2026-11-28
order: 110
draft: false
---

A 70B model in BF16 occupies $\sim 140\text{ GB}$ of VRAM just for its weights — requiring multiple high-end GPUs before a single KV token is allocated. Compression techniques shrink weight and cache representations to fit larger models on fewer GPUs and double or quadruple memory-bound decode speed.

## Quantization

Mapping continuous high-precision tensors (FP32 / BF16) onto discrete low-bit integers or mini-floats (FP8, INT8, INT4, FP4). In uniform affine quantization, a floating-point value $x$ is mapped to an integer $q$ via a **scale factor** $s$ and optional **zero-point** $z$:

$$
q = \text{clamp}\!\left(\text{round}\!\left(\frac{x}{s}\right) + z,\; q_{\min},\; q_{\max}\right), \qquad \hat{x} = s\,(q - z)
$$

Because one outlier value can stretch $s$ and crush the resolution of every other number in the tensor, modern LLM quantization computes scales at fine granularity — **per-channel** or **per-group** (e.g., 1 scale per 32, 64, or 128 weights, as in MXFP4 / NVFP4 / GPTQ / AWQ).

<figure class="diagram">
  <svg viewBox="0 0 640 206" role="img" aria-label="Uniform quantization mapping continuous BF16 weights onto discrete 4-bit integer bins with scale s and rounding error" data-pagefind-ignore>
    <defs>
      <marker id="qnt-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="var(--accent)" />
      </marker>
    </defs>
    <!-- Continuous BF16 line -->
    <text class="d-text-hi" x="20" y="34">Continuous (BF16)</text>
    <line class="d-axis" x1="48" y1="62" x2="592" y2="62" />
    <!-- Sample continuous weight dots -->
    <circle cx="96" cy="62" r="4.5" fill="var(--accent-2)" />
    <text class="d-text-alt" x="96" y="48" text-anchor="middle">-0.83</text>
    <circle cx="218" cy="62" r="4.5" fill="var(--accent-2)" />
    <text class="d-text-alt" x="218" y="48" text-anchor="middle">-0.27</text>
    <circle cx="348" cy="62" r="4.5" fill="var(--accent-2)" />
    <text class="d-text-alt" x="348" y="48" text-anchor="middle">+0.14</text>
    <circle cx="514" cy="62" r="4.5" fill="var(--accent-2)" />
    <text class="d-text-alt" x="514" y="48" text-anchor="middle">+0.79</text>
    <!-- Discrete INT grid line -->
    <text class="d-text-accent" x="20" y="136">Discrete Grid (e.g. INT4)</text>
    <line class="d-axis" x1="48" y1="158" x2="592" y2="158" />
    <!-- 9 tick marks spaced by 64px from 64 to 576 -->
    <g class="d-line-accent">
      <line x1="64" y1="150" x2="64" y2="166" />
      <line x1="128" y1="150" x2="128" y2="166" />
      <line x1="192" y1="150" x2="192" y2="166" />
      <line x1="256" y1="150" x2="256" y2="166" />
      <line x1="320" y1="150" x2="320" y2="166" />
      <line x1="384" y1="150" x2="384" y2="166" />
      <line x1="448" y1="150" x2="448" y2="166" />
      <line x1="512" y1="150" x2="512" y2="166" />
      <line x1="576" y1="150" x2="576" y2="166" />
    </g>
    <g class="d-text-low" text-anchor="middle">
      <text x="64" y="182">-4</text>
      <text x="128" y="182">-3</text>
      <text x="192" y="182">-2</text>
      <text x="256" y="182">-1</text>
      <text x="320" y="182">0</text>
      <text x="384" y="182">+1</text>
      <text x="448" y="182">+2</text>
      <text x="512" y="182">+3</text>
      <text x="576" y="182">+4</text>
    </g>
    <!-- Snap arrows from continuous dots to nearest grid bin -->
    <line class="d-line-accent" stroke-dasharray="4 3" x1="96" y1="68" x2="125" y2="144" marker-end="url(#qnt-arr)" />
    <line class="d-line-accent" stroke-dasharray="4 3" x1="218" y1="68" x2="194" y2="144" marker-end="url(#qnt-arr)" />
    <line class="d-line-accent" stroke-dasharray="4 3" x1="348" y1="68" x2="322" y2="144" marker-end="url(#qnt-arr)" />
    <line class="d-line-accent" stroke-dasharray="4 3" x1="514" y1="68" x2="512" y2="144" marker-end="url(#qnt-arr)" />
    <!-- Step size bracket -->
    <line class="d-line" x1="384" y1="194" x2="448" y2="194" />
    <text class="d-text-accent" x="416" y="203" text-anchor="middle">step = scale s</text>
    <text class="d-text-low" x="200" y="202" text-anchor="middle">rounding residual = |x − s·q|</text>
  </svg>
  <figcaption>Quantization snaps continuous values to the nearest discrete grid point spaced by scale s. Smaller group sizes keep s tight so quantization error stays low.</figcaption>
</figure>

## PTQ (Post-Training Quantization)

Quantizing an already-trained checkpoint in minutes to hours with no full retraining — typically running a few hundred calibration samples through the model to measure activation statistics and choose optimal scales or rounding adjustments. Major PTQ families include **GPTQ** (second-order Hessian-guided rounding), **AWQ** (Activation-Aware Weight Quantization, protecting the ~1% most salient weight channels), and **SmoothQuant**.

## QAT (Quantization-Aware Training)

Inserting simulated quantization ("fake quantize" round-and-dequantize ops using a straight-through gradient estimator) into the forward pass during training or fine-tuning. Weights actively adapt around low-precision rounding noise, recovering almost all lost quality at aggressive precisions like INT4 / FP4 or ternary/1.58-bit weights.

## Weight-Only vs. Weight-Activation Quantization (W4A16 vs. W8A8 / FP8)

The two major serving quantization regimes target different hardware bottlenecks:

- **Weight-only quantization (`W4A16` / `W8A16`)** stores weights in 4-bit or 8-bit format in VRAM and dequantizes them on the fly to BF16/FP16 inside registers right before matrix multiplication. Because small-batch decode is strictly memory-bandwidth-bound, cutting weight bytes by $4\times$ gives nearly a $3\times$–$4\times$ decode speedup with minimal accuracy loss.
- **Weight-activation quantization (`W8A8` INT8, `FP8`, or `NVFP4`)** quantizes *both* weights and live activations so matrix multiplications execute directly on low-precision Tensor Cores — accelerating **compute-bound** prefill and high-concurrency serving batches by up to $2\times$–$4\times$.

## Activation Outliers

Transformers above ~6B parameters spontaneously develop extreme magnitude spikes ($10\times$–$100\times$ larger than typical values) concentrated systematically in a tiny handful of hidden-state channels. While weights are smooth and easy to quantize, these activation outliers stretch the quantization scale $s$ and wreck naive `W8A8` quantization.

Modern remedies attack outliers structurally:

- **SmoothQuant / AWQ** apply an algebraically equivalent per-channel rescaling $X W = (X\,\text{diag}(s)^{-1})(\text{diag}(s)\,W)$, migrating scale difficulty from spiky activations into the much smoother weights.
- **Rotation-based quantization (QuaRot, SpinQuant)** multiplies activations and weights by orthogonal Hadamard rotation matrices ($Q Q^\top = I$), spreading outlier spikes uniformly across all channels before 4-bit quantization.

<figure class="diagram">
  <svg viewBox="0 0 640 218" role="img" aria-label="Activation outlier spikes across hidden channels before and after SmoothQuant rescaling" data-pagefind-ignore>
    <defs>
      <marker id="out-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="var(--accent)" />
      </marker>
    </defs>
    <!-- Left panel: Raw activations with massive outlier spike -->
    <text class="d-text-hi" x="138" y="24" text-anchor="middle">Before: Activation Outliers</text>
    <line class="d-axis" x1="30" y1="160" x2="246" y2="160" />
    <line class="d-axis" x1="30" y1="38" x2="30" y2="160" />
    <!-- Bars: 9 channels, channel 4 is massive spike -->
    <rect class="d-box" x="40" y="140" width="16" height="20" rx="2" />
    <rect class="d-box" x="62" y="136" width="16" height="24" rx="2" />
    <rect class="d-box" x="84" y="144" width="16" height="16" rx="2" />
    <rect class="d-box-alt" x="106" y="46" width="16" height="114" rx="2" />
    <rect class="d-box" x="128" y="138" width="16" height="22" rx="2" />
    <rect class="d-box" x="150" y="142" width="16" height="18" rx="2" />
    <rect class="d-box-alt" x="172" y="70" width="16" height="90" rx="2" />
    <rect class="d-box" x="194" y="139" width="16" height="21" rx="2" />
    <rect class="d-box" x="216" y="143" width="16" height="17" rx="2" />
    <text class="d-text-alt" x="114" y="40" text-anchor="middle">100× spike</text>
    <text class="d-text-low" x="138" y="178" text-anchor="middle">hidden channels →</text>
    <text class="d-text-low" x="138" y="196" text-anchor="middle">huge scale s crushes normal channels</text>
    <!-- Center transform arrow -->
    <line class="d-line-accent" x1="264" y1="106" x2="368" y2="106" marker-end="url(#out-arr)" />
    <text class="d-text-accent" x="316" y="92" text-anchor="middle">Smooth / Rotate</text>
    <text class="d-text-low" x="316" y="124" text-anchor="middle">(X·S⁻¹)(S·W)</text>
    <text class="d-text-low" x="316" y="138" text-anchor="middle">exact same output</text>
    <!-- Right panel: Smoothed activations -->
    <text class="d-text-accent" x="500" y="24" text-anchor="middle">After: Smooth &amp; Quantizable</text>
    <line class="d-axis" x1="392" y1="160" x2="608" y2="160" />
    <line class="d-axis" x1="392" y1="38" x2="392" y2="160" />
    <rect class="d-cell-hi" x="402" y="124" width="16" height="36" rx="2" />
    <rect class="d-cell-hi" x="424" y="120" width="16" height="40" rx="2" />
    <rect class="d-cell-hi" x="446" y="128" width="16" height="32" rx="2" />
    <rect class="d-cell-hi" x="468" y="114" width="16" height="46" rx="2" />
    <rect class="d-cell-hi" x="490" y="122" width="16" height="38" rx="2" />
    <rect class="d-cell-hi" x="512" y="126" width="16" height="34" rx="2" />
    <rect class="d-cell-hi" x="534" y="118" width="16" height="42" rx="2" />
    <rect class="d-cell-hi" x="556" y="123" width="16" height="37" rx="2" />
    <rect class="d-cell-hi" x="578" y="127" width="16" height="33" rx="2" />
    <line class="d-line-dashed" x1="392" y1="110" x2="608" y2="110" />
    <text class="d-text-accent" x="500" y="102" text-anchor="middle">tight dynamic range</text>
    <text class="d-text-low" x="500" y="178" text-anchor="middle">hidden channels →</text>
    <text class="d-text-low" x="500" y="196" text-anchor="middle">full INT8 / FP8 / FP4 precision preserved</text>
  </svg>
  <figcaption>A few extreme activation channels force naive quantization to stretch its grid scale. Migrating scale into weights (SmoothQuant) or applying orthogonal rotations (QuaRot) flattens peaks without changing the mathematical result.</figcaption>
</figure>

## KV Cache Quantization

Compressing cached Key and Value tensors from BF16 down to **FP8** (virtually lossless on modern GPUs) or **INT4/INT8**. Because the KV cache dominates memory at long contexts and large serving batches, halving or quartering KV precision directly multiplies the maximum concurrent requests a server can hold.

## Pruning

Removing redundant parameters to shrink model size and compute:

- **Unstructured pruning** zeroes individual weights (producing sparse matrices that are hard to accelerate without specialized 2:4 structured sparsity hardware).
- **Structured pruning** removes entire attention heads, FFN neurons, hidden channels, or transformer layers (often followed by brief distillation recovery), yielding immediate dense wall-clock speedups on standard hardware.
