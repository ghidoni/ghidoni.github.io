---
title: 'Parameter-Efficient Fine-Tuning (PEFT)'
summary: 'Adapting large pre-trained models by freezing base weights and training only a tiny fraction of parameters.'
tags: ['training', 'adaptation']
created: 2026-11-28
updated: 2026-11-28
order: 90
draft: false
---

Full fine-tuning updates every parameter in a model, requiring VRAM not just for the weights, but also for gradients, FP32 master copies, and Adam optimizer states — easily $14$–$18$ bytes per parameter. Parameter-Efficient Fine-Tuning (PEFT) freezes the pre-trained backbone and trains a tiny fraction of weights instead.

## PEFT (Parameter-Efficient Fine-Tuning)

The broad family of adaptation methods that keep $>99\%$ of base weights frozen and optimize only small added modules or selected subsets. Beyond slashing training VRAM, PEFT makes serving multiple specialized models cheap: one shared base model in GPU memory can hot-swap dozens of tiny megabyte-sized task adapters.

## LoRA (Low-Rank Adaptation)

Motivated by the empirical observation that task-specific weight updates live in a low "intrinsic dimension," LoRA freezes a pre-trained linear matrix $W \in \mathbb{R}^{d \times k}$ and parameterizes its update $\Delta W$ as the product of two skinny low-rank matrices $B \in \mathbb{R}^{d \times r}$ and $A \in \mathbb{R}^{r \times k}$ with rank $r \ll \min(d, k)$ (commonly $r = 8$ to $64$):

$$
h = W x + \frac{\alpha}{r} B A x
$$

Matrix $A$ is initialized randomly (e.g., Kaiming uniform) and $B$ is initialized to **zero**, so $\Delta W = BA = 0$ at step $0$ and training begins identically from the base checkpoint. The scaling constant $\alpha / r$ decouples update magnitude from rank choice.

Crucially, because addition is linear, once training finishes you can fold the adapter straight into the base weight:

$$
W' = W + \frac{\alpha}{r} B A
$$

producing **zero extra latency or FLOPs at inference time**. Best practice in modern transformers applies LoRA to *all* linear layers (both attention $Q, K, V, O$ and FFN gate/up/down projections), not just $Q$ and $V$.

## QLoRA

Combines **4-bit quantization** of the frozen base model with LoRA adapters trained in BF16. QLoRA introduced two key memory-saving tricks:

- **NF4 (4-bit NormalFloat)** — an information-theoretically optimal 4-bit quantization grid spaced for normally distributed neural network weights.
- **Double quantization** — quantizing the per-block quantization scale constants themselves (saving another ~0.4 bits per parameter), paired with paged optimizers to handle activation spikes.

During the forward and backward passes, 4-bit base weights are dequantized on the fly to BF16 for matrix multiplies while gradients flow strictly into the BF16 LoRA matrices $A$ and $B$. This allows fine-tuning a 70B model on a single high-VRAM GPU (or a 7B–14B model on a consumer GPU).

<figure class="diagram">
  <svg viewBox="0 0 640 242" role="img" aria-label="LoRA and QLoRA low-rank adapter architecture showing frozen base weight W alongside trainable B and A matrices and inference merging" data-pagefind-ignore>
    <defs>
      <marker id="lora-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="var(--text-mid)" />
      </marker>
      <marker id="lora-arr-acc" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="var(--accent)" />
      </marker>
    </defs>
    <!-- Left panel: Training (LoRA / QLoRA) -->
    <text class="d-text-hi" x="200" y="24" text-anchor="middle">Training: Frozen Base + Low-Rank Adapter</text>
    <!-- Input x at bottom -->
    <rect class="d-box" x="150" y="196" width="100" height="28" rx="5" />
    <text class="d-text-hi" x="200" y="214" text-anchor="middle">input x (k)</text>
    <!-- Split up -->
    <line class="d-line" x1="200" y1="196" x2="200" y2="180" />
    <circle cx="200" cy="180" r="3" fill="var(--text-mid)" />
    <path class="d-line" d="M 200,180 L 106,180 L 106,158" marker-end="url(#lora-arr)" />
    <path class="d-line-accent" d="M 200,180 L 298,180 L 298,166" marker-end="url(#lora-arr-acc)" />
    <!-- Frozen Base Matrix W -->
    <rect class="d-box-muted" x="46" y="72" width="120" height="82" rx="6" />
    <text class="d-text-hi" x="106" y="102" text-anchor="middle">Frozen W</text>
    <text class="d-text-low" x="106" y="120" text-anchor="middle">d × k (no grad)</text>
    <text class="d-text-alt" x="106" y="138" text-anchor="middle">QLoRA: NF4 → BF16</text>
    <!-- Trainable A (r x k) -->
    <rect class="d-box-accent" x="242" y="132" width="112" height="30" rx="5" />
    <text class="d-text-accent" x="298" y="151" text-anchor="middle">A (r × k) · init N</text>
    <!-- Narrow bottleneck rank r -->
    <line class="d-line-accent" x1="298" y1="132" x2="298" y2="112" marker-end="url(#lora-arr-acc)" />
    <text class="d-text-low" x="310" y="124">rank r</text>
    <!-- Trainable B (d x r) -->
    <rect class="d-box-accent" x="242" y="76" width="112" height="30" rx="5" />
    <text class="d-text-accent" x="298" y="95" text-anchor="middle">B (d × r) · init 0</text>
    <!-- Merge to Sum node -->
    <path class="d-line" d="M 106,72 L 106,52 L 182,52" marker-end="url(#lora-arr)" />
    <path class="d-line-accent" d="M 298,76 L 298,52 L 218,52" marker-end="url(#lora-arr-acc)" />
    <text class="d-text-low" x="258" y="45" text-anchor="middle">× α/r</text>
    <circle class="d-box-accent" cx="200" cy="52" r="14" /><text class="d-text-accent" x="200" y="57" text-anchor="middle" style="font-size: 15px;">+</text>
    <!-- Divider -->
    <line class="d-grid" x1="406" y1="18" x2="406" y2="230" />
    <!-- Right panel: Merged for Inference -->
    <text class="d-text-accent" x="524" y="24" text-anchor="middle">Inference: Merged</text>
    <text class="d-text-low" x="524" y="40" text-anchor="middle">zero latency overhead</text>
    <rect class="d-box-accent" x="450" y="72" width="148" height="82" rx="6" />
    <text class="d-text-hi" x="524" y="102" text-anchor="middle">W' = W + (α/r)BA</text>
    <text class="d-text-low" x="524" y="122" text-anchor="middle">single d × k matmul</text>
    <text class="d-text-accent" x="524" y="140" text-anchor="middle">exact same speed as base</text>
    <!-- Stats note -->
    <text class="d-text-low" x="524" y="184" text-anchor="middle">typical trainable params:</text>
    <text class="d-text-alt" x="524" y="202" text-anchor="middle">0.1% – 1% of base W</text>
    <text class="d-text-low" x="524" y="220" text-anchor="middle">or swap adapters per request</text>
  </svg>
  <figcaption>LoRA freezes W and learns two skinny matrices A and B with bottleneck rank r ≪ d. QLoRA stores frozen W in 4-bit NF4 and dequantizes on the fly. At deployment, BA merges cleanly into W with zero runtime overhead.</figcaption>
</figure>

## DoRA (Weight-Decomposed Low-Rank Adaptation)

Decomposes every pre-trained weight matrix into a learned per-column **magnitude** vector $m$ and a normalized **direction** matrix $V / \|V\|_c$, applying LoRA solely to the directional update while learning $m$ directly:

$$
W' = m \cdot \frac{W_0 + BA}{\|W_0 + BA\|_c}
$$

Empirical analysis showed that full fine-tuning changes weight magnitude and direction somewhat independently, whereas standard LoRA couples them tightly; decoupling them brings DoRA closer to full fine-tuning quality at low rank while remaining mergeable at inference.

## Prefix Tuning / Prompt Tuning

Freezing **all** model weights and instead optimizing a small sequence of continuous virtual embedding vectors ("soft prompts") prepended either to the input sequence (Prompt Tuning) or to the Keys and Values at every attention layer (Prefix Tuning). Ultra-compact in storage, though generally superseded by LoRA for modern LLMs because soft prompts consume context window tokens and underperform LoRA on complex tasks.
