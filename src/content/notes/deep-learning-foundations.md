---
title: 'Deep Learning Foundations'
summary: 'Core neural network building blocks shared across architectures before specializing into transformers.'
tags: ['foundations', 'deep-learning']
created: 2026-11-28
updated: 2026-11-28
order: 10
draft: false
---

Core concepts shared across neural networks before specializing into transformers. Every mechanism in a modern language model — attention, feed-forward blocks, training stability, and scaling — rests on these primitives.

## Tensor

A multi-dimensional array of numbers generalizing scalars (0D), vectors (1D), and matrices (2D) to arbitrary rank. Inputs, intermediate activations, gradients, and weights are all stored and manipulated as tensors.

In transformers, the most common activation shape is $(B, L, d_{\text{model}})$: batch size $B$, sequence length $L$, and hidden dimension $d_{\text{model}}$. Multi-head attention reshapes that last axis into $(B, H, L, d_{\text{head}})$, while linear projection weights are 2D matrices of shape $(d_{\text{in}}, d_{\text{out}})$.

## Parameters (Weights & Biases)

Learnable numerical values adjusted during training to minimize the loss function. When a model is described as "7B" or "70B", that number is its total parameter count.

Parameters govern both **capacity** and **memory footprint**: storing weights alone in BF16 takes $2$ bytes per parameter ($\approx 14\text{ GB}$ for a 7B model), while training with AdamW and FP32 master weights multiplies that by several times. Many modern transformers omit additive bias terms in linear layers to simplify kernels with no loss in quality.

## Activation Function

A non-linear function applied element-wise after linear projections. Without a non-linearity, stacking any number of matrix multiplications collapses mathematically into a single linear transformation, preventing the network from modeling complex functions.

Early deep networks standardized on **ReLU** ($\max(0, x)$), which is fast and avoids saturation for positive inputs, but outputs an exact zero gradient for all $x < 0$ ("dead neurons"). Modern transformers favor smooth, non-monotonic activations that allow a small negative signal to pass through:

- **GELU** (Gaussian Error Linear Unit) — weights inputs by their cumulative standard normal probability, $x \cdot \Phi(x)$; standard in BERT and GPT-2/3.
- **SiLU / Swish** — defined as $\text{SiLU}(x) = x \cdot \sigma(x)$; widely used inside modern SwiGLU feed-forward blocks (Llama, Qwen, DeepSeek).

<figure class="diagram">
  <svg viewBox="0 0 640 250" role="img" aria-label="Plot comparing ReLU, GELU, and SiLU activation functions" data-pagefind-ignore>
    <!-- Grid lines -->
    <g class="d-grid">
      <line x1="56" y1="26" x2="436" y2="26" />
      <line x1="56" y1="62" x2="436" y2="62" />
      <line x1="56" y1="98" x2="436" y2="98" />
      <line x1="56" y1="134" x2="436" y2="134" />
      <line x1="56" y1="206" x2="436" y2="206" />
      <line x1="56" y1="26" x2="56" y2="206" />
      <line x1="103.5" y1="26" x2="103.5" y2="206" />
      <line x1="151" y1="26" x2="151" y2="206" />
      <line x1="198.5" y1="26" x2="198.5" y2="206" />
      <line x1="293.5" y1="26" x2="293.5" y2="206" />
      <line x1="341" y1="26" x2="341" y2="206" />
      <line x1="388.5" y1="26" x2="388.5" y2="206" />
      <line x1="436" y1="26" x2="436" y2="206" />
    </g>
    <!-- Axes -->
    <g class="d-axis">
      <line x1="56" y1="170" x2="442" y2="170" />
      <line x1="246" y1="20" x2="246" y2="208" />
    </g>
    <!-- Axis ticks -->
    <g class="d-text-low" text-anchor="middle">
      <text x="56" y="224">-4</text>
      <text x="151" y="224">-2</text>
      <text x="246" y="224">0</text>
      <text x="341" y="224">2</text>
      <text x="436" y="224">4</text>
      <text x="444" y="174" text-anchor="start">x</text>
    </g>
    <g class="d-text-low" text-anchor="end">
      <text x="48" y="30">4</text>
      <text x="48" y="102">2</text>
      <text x="48" y="174">0</text>
      <text x="48" y="210">-1</text>
      <text x="238" y="22">f(x)</text>
    </g>
    <!-- ReLU -->
    <path class="d-line-dashed" d="M 56,170 L 246,170 L 436,26" />
    <!-- GELU -->
    <path class="d-line-alt" d="M 56,170 L 103.5,170.1 L 151,171.6 L 174.8,173.6 L 198.5,175.7 L 210.4,176.1 L 222.3,175.5 L 246,170 L 269.8,157.5 L 293.5,139.7 L 317.3,119.6 L 341,99.6 L 388.5,62.1 L 436,26" />
    <!-- SiLU / Swish -->
    <path class="d-line-accent" d="M 56,172.6 L 103.5,175.1 L 151,178.6 L 174.8,179.9 L 185.2,180 L 198.5,179.7 L 222.3,176.8 L 246,170 L 269.8,158.8 L 293.5,143.7 L 317.3,125.9 L 341,106.6 L 388.5,67.1 L 436,28.6" />
    <!-- Callout for negative dip -->
    <line class="d-axis" x1="185" y1="184" x2="165" y2="198" />
    <text class="d-text-low" x="62" y="201">smooth negative dip</text>
    <!-- Legend panel -->
    <rect class="d-box" x="462" y="34" width="164" height="162" rx="6" />
    <text class="d-text-hi" x="478" y="56">Activations</text>
    <line class="d-line-dashed" x1="478" y1="80" x2="504" y2="80" />
    <text class="d-text" x="514" y="84">ReLU</text>
    <text class="d-text-low" x="478" y="100">0 gradient for x &lt; 0</text>
    <line class="d-line-alt" x1="478" y1="126" x2="504" y2="126" />
    <text class="d-text-alt" x="514" y="130">GELU</text>
    <text class="d-text-low" x="478" y="146">smooth · BERT / GPT</text>
    <line class="d-line-accent" x1="478" y1="170" x2="504" y2="170" />
    <text class="d-text-accent" x="514" y="174">SiLU (Swish)</text>
    <text class="d-text-low" x="478" y="188">SwiGLU standard</text>
  </svg>
  <figcaption>ReLU clips negative inputs flat to zero, creating a sharp kink at 0. GELU and SiLU remain smooth everywhere with a slight negative dip, improving gradient flow in deep transformers.</figcaption>
</figure>

## Forward Pass

Computing predictions and the loss by routing an input tensor sequentially through every layer of the network.

During inference, intermediate activations can be discarded as soon as the next layer consumes them. During training, however, those intermediate activations must be retained in VRAM so backpropagation can compute parameter gradients — which is why long sequences and large batches quickly exhaust GPU memory.

## Loss Function (Objective)

A scalar function measuring how far model predictions are from targets. Training is framed as minimizing this scalar over the data distribution.

In language modeling, the default objective is token-level cross-entropy loss; other tasks use mean squared error (regression), contrastive objectives (embeddings), or preference/RL objectives (post-training).

## Backpropagation

Reverse-mode automatic differentiation: applying the chain rule from the scalar loss backward through the computation graph to compute the gradient $\nabla_\theta \mathcal{L}$ for every parameter in one reverse sweep.

Reverse-mode differentiation is what makes billion-parameter deep learning possible: its cost scales with the number of *outputs* (1 scalar loss), not the number of *parameters*. As a rule of thumb, the backward pass costs roughly **$2\times$ the FLOPs of the forward pass** — one matrix multiplication to propagate gradients back to the previous layer's activations, and a second to compute gradients with respect to the current layer's weights — giving the familiar $\approx 3\times$ forward FLOPs total per training step (or $\approx 4\times$ with activation checkpointing).

## Gradient Descent / SGD

Iterative optimization that nudges parameters in the opposite direction of the loss gradient:

$$
\theta_{t+1} = \theta_t - \eta \nabla_\theta \mathcal{L}(\theta_t)
$$

where $\eta$ is the learning rate. Because computing the exact gradient over billions of tokens per step is infeasible, **Stochastic Gradient Descent (SGD)** estimates it on a random mini-batch. Beyond efficiency, mini-batch gradient noise acts as an implicit regularizer that helps optimization escape sharp, poorly generalizing minima.

## Optimizer (Adam, AdamW, Muon)

The update rule that converts raw gradients into parameter steps. Plain SGD struggles in deep transformers because different layers and parameters have wildly different gradient scales and curvature.

- **Adam** maintains exponential moving averages of the gradient (first moment $m_t$, acting as momentum) and squared gradient (second moment $v_t$, rescaling each parameter's step size inversely with its typical gradient magnitude). The trade-off is memory: storing $m_t$ and $v_t$ in FP32 consumes **8 bytes per parameter**.
- **AdamW** decouples weight decay from the adaptive gradient denominator, applying shrinkage directly to the weights rather than folding it into the gradient. This seemingly minor fix is essential for transformer generalization and made AdamW the long-standing default.
- **Muon** (and related matrix-aware optimizers) goes beyond element-wise scaling by orthogonalizing the 2D momentum matrix of hidden weights (via Newton-Schulz iterations), encouraging updates to spread energy evenly across singular directions rather than collapsing onto dominant ones.

## Learning Rate & Schedule

The learning rate $\eta$ sets the step size of parameter updates and is usually the single most sensitive hyperparameter in training. Rather than holding $\eta$ constant, modern training follows a schedule:

1. **Warmup** — ramping $\eta$ linearly from $0$ to $\eta_{\max}$ over the first few hundred to few thousand steps so large initial gradients (and cold Adam second moments) do not destabilize random weights.
2. **Cosine decay** — smoothly lowering $\eta$ along a half-cosine curve to a small minimum ($\approx 0.1\,\eta_{\max}$), letting the model settle into flatter, lower-loss basins. Its drawback is that you must commit to a total step budget $T$ up front.
3. **WSD (Warmup-Stable-Decay)** — holding $\eta$ flat at a constant plateau after warmup and triggering a short, rapid cooldown (often paired with higher-quality data) whenever you decide to stop. WSD makes it easy to continue training a checkpoint indefinitely or branch off intermediate models without re-running from scratch.

<figure class="diagram">
  <svg viewBox="0 0 640 248" role="img" aria-label="Comparison of Warmup plus Cosine Decay and Warmup-Stable-Decay learning rate schedules" data-pagefind-ignore>
    <!-- Plot grid -->
    <g class="d-grid">
      <line x1="60" y1="42" x2="606" y2="42" />
      <line x1="60" y1="115" x2="606" y2="115" />
      <line x1="60" y1="172" x2="606" y2="172" />
    </g>
    <!-- Phase boundary guides -->
    <line class="d-line-dashed" x1="122" y1="28" x2="122" y2="188" />
    <line class="d-line-dashed" x1="494" y1="28" x2="494" y2="188" />
    <!-- Axes -->
    <g class="d-axis">
      <line x1="60" y1="24" x2="60" y2="188" />
      <line x1="60" y1="188" x2="612" y2="188" />
    </g>
    <!-- Phase labels along top -->
    <text class="d-text-low" x="91" y="22" text-anchor="middle">warmup</text>
    <text class="d-text-low" x="308" y="22" text-anchor="middle">main training / stable plateau</text>
    <text class="d-text-low" x="550" y="22" text-anchor="middle">cooldown</text>
    <!-- Y-axis labels -->
    <g class="d-text-low" text-anchor="end">
      <text x="52" y="46">η_max</text>
      <text x="52" y="176">η_min</text>
      <text x="52" y="192">0</text>
    </g>
    <!-- X-axis labels -->
    <g class="d-text-low" text-anchor="middle">
      <text x="60" y="205">0</text>
      <text x="333" y="205">training steps →</text>
      <text x="606" y="205">T</text>
    </g>
    <!-- Warmup + Cosine Decay -->
    <path class="d-line-alt" d="M 60,188 L 122,42 L 170.4,45.2 L 218.8,54.4 L 267.2,68.8 L 315.6,86.9 L 364,107 L 412.4,127.1 L 460.8,145.2 L 509.2,159.6 L 557.6,168.8 L 606,172" />
    <!-- WSD: Warmup-Stable-Decay -->
    <path class="d-line-accent" d="M 60,188 L 122,42 L 494,42 L 606,184" />
    <!-- Optional early-branch hint on WSD -->
    <path class="d-line-dashed" d="M 340,42 L 408,184" />
    <text class="d-text-low" x="352" y="76">branch early</text>
    <!-- Bottom legend -->
    <line class="d-line-alt" x1="110" y1="232" x2="140" y2="232" />
    <text class="d-text-alt" x="148" y="236">Warmup + Cosine</text>
    <line class="d-line-accent" x1="336" y1="232" x2="366" y2="232" />
    <text class="d-text-accent" x="374" y="236">WSD (Warmup-Stable-Decay)</text>
  </svg>
  <figcaption>Cosine decay requires fixing the total step count T before training begins. WSD holds a flat plateau so you can branch off and anneal into a final checkpoint at any token budget.</figcaption>
</figure>

## Batch Size

The number of examples — or, in LLM training, total **tokens** — processed before a single optimizer update (often 1M–8M tokens per step in frontier pre-training).

Larger batches reduce gradient variance and keep GPUs saturated, up to a problem-dependent **critical batch size**. Beyond that threshold, doubling the batch size yields diminishing convergence gains per token, so additional tokens buy parallelism rather than better sample efficiency.

## Step & Epoch

One **step** is a single optimizer update on one global batch; one **epoch** is one complete pass through the entire training dataset.

Small supervised datasets are commonly trained for multiple epochs (e.g., 2–5 epochs in SFT). Large-scale web pre-training, by contrast, is typically measured in steps or total tokens and often sees most documents only once (1 epoch), repeating only curated high-value subsets.

## Regularization (Dropout, Weight Decay)

Techniques that constrain model capacity or inject noise during training to reduce overfitting and keep dynamics well-behaved:

- **Dropout** randomly zeroes a fraction of activations on every forward pass so the network cannot rely on brittle single-feature pathways. It is useful in smaller models and fine-tuning, but is frequently set to `0` in massive single-epoch pre-training where dataset scale already prevents memorization.
- **Weight decay** multiplies weights slightly toward zero at each step, bounding weight norms and working together with normalization layers to control the effective learning rate.

## Overfitting & Underfitting

**Overfitting** occurs when a model memorizes idiosyncrasies of the training set, causing training loss to fall while validation loss stalls or rises. **Underfitting** occurs when model capacity, training duration, or optimization is insufficient to capture the underlying structure, leaving both training and validation loss high.

## Vanishing & Exploding Gradients

In a network of depth $L$, backpropagation multiplies local layer Jacobians repeatedly from output back to input. If the typical singular values of those Jacobians are slightly below $1$, gradients shrink exponentially ($0.9^{50} \approx 0.005$) and early layers stop learning (**vanishing gradients**). If they exceed $1$, gradients blow up exponentially ($1.1^{50} \approx 117$) and cause NaNs or wild parameter jumps (**exploding gradients**).

Modern transformers tame both issues using a combination of residual connections, layer/RMS normalization, variance-preserving initialization, and gradient clipping.

## Residual Connection (Skip Connection)

Adding a sub-layer's input directly to its transformed output:

$$
y = x + f(x)
$$

During backpropagation, the gradient splits into two terms:

$$
\frac{\partial \mathcal{L}}{\partial x} = \frac{\partial \mathcal{L}}{\partial y}\left(I + \frac{\partial f}{\partial x}\right)
$$

Even when $\frac{\partial f}{\partial x}$ is tiny, the identity term $I$ guarantees an unobstructed gradient highway straight back to early layers. In transformers, stacking attention and FFN residual blocks creates a shared **residual stream** that every sub-layer reads from and writes additive updates back into.

<figure class="diagram">
  <svg viewBox="0 0 640 226" role="img" aria-label="Residual connection diagram showing forward identity skip path and backward gradient highway" data-pagefind-ignore>
    <defs>
      <marker id="res-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="var(--text-mid)" />
      </marker>
      <marker id="res-arr-accent" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="var(--accent)" />
      </marker>
      <marker id="res-arr-alt" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="var(--accent-2)" />
      </marker>
      <marker id="res-arr-low" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="var(--text-low)" />
      </marker>
    </defs>
    <!-- Input node -->
    <rect class="d-box" x="16" y="106" width="54" height="36" rx="6" />
    <text class="d-text-hi" x="43" y="129" text-anchor="middle">x</text>
    <!-- Input line to junction -->
    <line class="d-line" x1="70" y1="124" x2="118" y2="124" />
    <circle cx="118" cy="124" r="3.5" fill="var(--accent)" />
    <!-- Top skip path (forward) -->
    <path class="d-line-accent" d="M 118,120 L 118,52 Q 118,44 126,44 L 466,44 Q 474,44 474,52 L 474,102" marker-end="url(#res-arr-accent)" />
    <text class="d-text-accent" x="296" y="33" text-anchor="middle">identity skip path (x)</text>
    <!-- Top backward gradient highway -->
    <line class="d-line-alt" stroke-dasharray="5 4" x1="444" y1="62" x2="152" y2="62" marker-end="url(#res-arr-alt)" />
    <text class="d-text-alt" x="296" y="79" text-anchor="middle">backward gradient passes unimpeded (× I)</text>
    <!-- Bottom sub-layer branch -->
    <line class="d-line" x1="122" y1="124" x2="194" y2="124" marker-end="url(#res-arr)" />
    <rect class="d-box" x="200" y="98" width="192" height="52" rx="6" />
    <text class="d-text-hi" x="296" y="121" text-anchor="middle">Sub-layer f(x)</text>
    <text class="d-text-low" x="296" y="138" text-anchor="middle">Attention or FFN</text>
    <line class="d-line" x1="392" y1="124" x2="450" y2="124" marker-end="url(#res-arr)" />
    <!-- Bottom backward gradient -->
    <line class="d-line-dashed" x1="392" y1="168" x2="202" y2="168" marker-end="url(#res-arr-low)" />
    <text class="d-text-low" x="296" y="184" text-anchor="middle">residual branch gradient (× ∂f/∂x)</text>
    <!-- Sum circle -->
    <circle class="d-box-accent" cx="474" cy="124" r="18" />
    <text class="d-text-accent" x="474" y="129" text-anchor="middle" style="font-size: 16px;">+</text>
    <!-- Output arrow & box -->
    <line class="d-line" x1="492" y1="124" x2="528" y2="124" marker-end="url(#res-arr)" />
    <rect class="d-box-accent" x="534" y="106" width="90" height="36" rx="6" />
    <text class="d-text-hi" x="579" y="129" text-anchor="middle">y = x + f(x)</text>
    <!-- Bottom summary formula -->
    <text class="d-text" x="320" y="214" text-anchor="middle">∂L/∂x = ∂L/∂y · (I + ∂f/∂x)</text>
  </svg>
  <figcaption>The skip path carries activations forward untouched and gives gradients an additive identity term (× I) on the backward pass, preventing exponential decay across dozens or hundreds of layers.</figcaption>
</figure>

## Normalization (LayerNorm, RMSNorm)

Rescaling activations to keep their magnitudes stable across depth and training steps. Different normalization schemes differ primarily in *which tensor axes* they aggregate statistics over:

- **BatchNorm** computes mean and variance across the batch and sequence dimensions $(B, L)$ for each feature channel. It works well in vision CNNs with large batches, but breaks down on variable-length sequences, autoregressive decoding (batch size 1), and distributed training with tiny micro-batches.
- **LayerNorm** normalizes independently across the hidden dimension $D$ for each individual token — removing any dependence on batch size or sequence length:

$$
\text{LayerNorm}(x) = \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} \odot \gamma + \beta
$$

- **RMSNorm** (Root Mean Square Normalization) drops mean-centering ($\mu$) and the bias term ($\beta$), rescaling solely by the root-mean-square norm:

$$
\text{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{d}\sum_{i=1}^{d} x_i^2 + \epsilon}} \odot \gamma
$$

Empirical work showed that re-scaling invariance matters far more than mean re-centering. RMSNorm matches LayerNorm quality while cutting normalization compute and memory traffic, making it the standard across modern LLMs.

<figure class="diagram">
  <svg viewBox="0 0 640 252" role="img" aria-label="Comparison of BatchNorm, LayerNorm, and RMSNorm over a 3D tensor of shape B by L by D" data-pagefind-ignore>
    <!-- Panel 1: BatchNorm -->
    <text class="d-text-hi" x="108" y="26" text-anchor="middle">BatchNorm</text>
    <!-- Back slice (b=2) at x=72, y=68 -->
    <g transform="translate(72,68)">
      <rect class="d-box-muted" x="0" y="0" width="96" height="54" rx="2" />
      <rect class="d-cell-hi" x="24" y="0" width="24" height="54" />
      <g class="d-grid"><line x1="24" y1="0" x2="24" y2="54" /><line x1="48" y1="0" x2="48" y2="54" /><line x1="72" y1="0" x2="72" y2="54" /><line x1="0" y1="18" x2="96" y2="18" /><line x1="0" y1="36" x2="96" y2="36" /></g>
    </g>
    <!-- Mid slice (b=1) at x=60, y=79 -->
    <g transform="translate(60,79)">
      <rect class="d-box-muted" x="0" y="0" width="96" height="54" rx="2" />
      <rect class="d-cell-hi" x="24" y="0" width="24" height="54" />
      <g class="d-grid"><line x1="24" y1="0" x2="24" y2="54" /><line x1="48" y1="0" x2="48" y2="54" /><line x1="72" y1="0" x2="72" y2="54" /><line x1="0" y1="18" x2="96" y2="18" /><line x1="0" y1="36" x2="96" y2="36" /></g>
    </g>
    <!-- Front slice (b=0) at x=48, y=90 -->
    <g transform="translate(48,90)">
      <rect class="d-box" x="0" y="0" width="96" height="54" rx="2" />
      <rect class="d-cell-hi" x="24" y="0" width="24" height="54" />
      <g class="d-grid"><line x1="24" y1="0" x2="24" y2="54" /><line x1="48" y1="0" x2="48" y2="54" /><line x1="72" y1="0" x2="72" y2="54" /><line x1="0" y1="18" x2="96" y2="18" /><line x1="0" y1="36" x2="96" y2="36" /></g>
    </g>
    <!-- Axis hints on Panel 1 -->
    <text class="d-text-low" x="96" y="160" text-anchor="middle">D (features) →</text>
    <text class="d-text-low" x="34" y="121" text-anchor="middle">L</text>
    <text class="d-text-low" x="176" y="76">B</text>
    <text class="d-text-accent" x="108" y="196" text-anchor="middle">over (B, L) per d</text>
    <text class="d-text-low" x="108" y="214" text-anchor="middle">depends on batch size</text>
    <text class="d-text-low" x="108" y="230" text-anchor="middle">uses μ and σ</text>
    <!-- Panel dividers -->
    <line class="d-grid" x1="214" y1="20" x2="214" y2="236" />
    <line class="d-grid" x1="426" y1="20" x2="426" y2="236" />
    <!-- Panel 2: LayerNorm -->
    <text class="d-text-hi" x="320" y="26" text-anchor="middle">LayerNorm</text>
    <!-- Back slice -->
    <g transform="translate(284,68)">
      <rect class="d-box-muted" x="0" y="0" width="96" height="54" rx="2" />
      <g class="d-grid"><line x1="24" y1="0" x2="24" y2="54" /><line x1="48" y1="0" x2="48" y2="54" /><line x1="72" y1="0" x2="72" y2="54" /><line x1="0" y1="18" x2="96" y2="18" /><line x1="0" y1="36" x2="96" y2="36" /></g>
    </g>
    <!-- Mid slice -->
    <g transform="translate(272,79)">
      <rect class="d-box-muted" x="0" y="0" width="96" height="54" rx="2" />
      <g class="d-grid"><line x1="24" y1="0" x2="24" y2="54" /><line x1="48" y1="0" x2="48" y2="54" /><line x1="72" y1="0" x2="72" y2="54" /><line x1="0" y1="18" x2="96" y2="18" /><line x1="0" y1="36" x2="96" y2="36" /></g>
    </g>
    <!-- Front slice -->
    <g transform="translate(260,90)">
      <rect class="d-box" x="0" y="0" width="96" height="54" rx="2" />
      <rect class="d-cell-hi" x="0" y="18" width="96" height="18" />
      <g class="d-grid"><line x1="24" y1="0" x2="24" y2="54" /><line x1="48" y1="0" x2="48" y2="54" /><line x1="72" y1="0" x2="72" y2="54" /><line x1="0" y1="18" x2="96" y2="18" /><line x1="0" y1="36" x2="96" y2="36" /></g>
    </g>
    <text class="d-text-low" x="308" y="160" text-anchor="middle">1 token vector (D)</text>
    <text class="d-text-accent" x="320" y="196" text-anchor="middle">over D per token</text>
    <text class="d-text-low" x="320" y="214" text-anchor="middle">batch-independent</text>
    <text class="d-text-low" x="320" y="230" text-anchor="middle">centers μ, scales by σ</text>
    <!-- Panel 3: RMSNorm -->
    <text class="d-text-hi" x="532" y="26" text-anchor="middle">RMSNorm</text>
    <!-- Back slice -->
    <g transform="translate(496,68)">
      <rect class="d-box-muted" x="0" y="0" width="96" height="54" rx="2" />
      <g class="d-grid"><line x1="24" y1="0" x2="24" y2="54" /><line x1="48" y1="0" x2="48" y2="54" /><line x1="72" y1="0" x2="72" y2="54" /><line x1="0" y1="18" x2="96" y2="18" /><line x1="0" y1="36" x2="96" y2="36" /></g>
    </g>
    <!-- Mid slice -->
    <g transform="translate(484,79)">
      <rect class="d-box-muted" x="0" y="0" width="96" height="54" rx="2" />
      <g class="d-grid"><line x1="24" y1="0" x2="24" y2="54" /><line x1="48" y1="0" x2="48" y2="54" /><line x1="72" y1="0" x2="72" y2="54" /><line x1="0" y1="18" x2="96" y2="18" /><line x1="0" y1="36" x2="96" y2="36" /></g>
    </g>
    <!-- Front slice -->
    <g transform="translate(472,90)">
      <rect class="d-box" x="0" y="0" width="96" height="54" rx="2" />
      <rect class="d-cell-hi" x="0" y="18" width="96" height="18" />
      <g class="d-grid"><line x1="24" y1="0" x2="24" y2="54" /><line x1="48" y1="0" x2="48" y2="54" /><line x1="72" y1="0" x2="72" y2="54" /><line x1="0" y1="18" x2="96" y2="18" /><line x1="0" y1="36" x2="96" y2="36" /></g>
    </g>
    <!-- Badge highlighting no mean subtraction -->
    <rect class="d-box-alt" x="490" y="150" width="84" height="20" rx="10" />
    <text class="d-text-alt" x="532" y="164" text-anchor="middle">no mean μ</text>
    <text class="d-text-accent" x="532" y="196" text-anchor="middle">over D per token</text>
    <text class="d-text-low" x="532" y="214" text-anchor="middle">scales by RMS only</text>
    <text class="d-text-low" x="532" y="230" text-anchor="middle">faster · LLM standard</text>
  </svg>
  <figcaption>Highlighted cells indicate which activations share normalization statistics across a (B, L, D) tensor. LayerNorm and RMSNorm normalize each token independently across its feature dimension D, avoiding any batch-size dependency.</figcaption>
</figure>

## Logits & Softmax

**Logits** are the raw, unnormalized real-valued scores $z \in \mathbb{R}^{V}$ produced by a model's output layer (one score per vocabulary token). **Softmax** converts logits into a valid probability distribution summing to $1$:

$$
\text{softmax}(z)_i = \frac{e^{z_i - m}}{\sum_{j=1}^{V} e^{z_j - m}}, \qquad m = \max_j z_j
$$

Subtracting $m = \max_j z_j$ leaves the mathematical result unchanged while preventing floating-point overflow when exponentiating large logits. Dividing $z$ by a **temperature** $\tau$ before softmax sharpens ($\tau < 1$) or flattens ($\tau > 1$) the resulting probabilities.

## Cross-Entropy & Perplexity

**Cross-entropy** measures the average negative log-probability a model assigns to the true next tokens in a sequence:

$$
H = -\frac{1}{N}\sum_{t=1}^{N} \log p_\theta(x_t \mid x_{<t})
$$

**Perplexity** is its exponential, $\text{PPL} = e^{H}$ (using natural log). Intuitively, a perplexity of $12$ means the model is, on average, as uncertain at each token as if it were choosing uniformly among $12$ equally likely candidates.

One practical caveat: perplexity depends directly on the tokenization granularity. Models with larger vocabularies merge more characters per token and can show different per-token perplexity even at identical compression quality, so perplexity is only directly comparable across models that share the **same tokenizer** (otherwise compare **bits per byte / BPB**).
