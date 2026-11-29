---
title: 'Pre-Training & Training Dynamics'
summary: 'How foundation models are trained from scratch, packed into batches, stabilized at scale, and governed by scaling laws.'
tags: ['training', 'foundations']
created: 2026-11-16
updated: 2026-11-28
order: 70
draft: false
---

How foundation models are trained from scratch, packed efficiently onto clusters, kept numerically stable across trillions of tokens, and sized via scaling laws.

## Pre-Training

Pre-training is the first and most expensive stage of building a foundation model. The model is trained on a massive, unlabelled corpus (trillions of tokens of web text, code, books, and technical literature) with a self-supervised objective: the labels come directly from the data itself, requiring no human annotation. Everything that follows — instruction tuning, alignment, reasoning RL, or task heads — starts from the representations learned here.

A pre-trained base model buys general representations, world knowledge, and strong in-context priors, but it is a next-token predictor rather than an assistant: it has no innate notion of following instructions, formatting answers, or refusing unsafe requests.

## Causal Language Modeling (CLM / Next-Token Prediction)

For a decoder-only language model, the standard pre-training objective is minimizing token-level cross-entropy over next-token prediction:

$$
\mathcal{L}(\theta) = -\frac{1}{N} \sum_{i=1}^{N} \log p_\theta\left(x_i \mid x_{<i}\right)
$$

Every token in the corpus supplies a dense supervisory signal, which is why capabilities scale smoothly with raw token volume.

## Masked Language Modeling (MLM)

Predicting a randomly masked subset of tokens (e.g., 15%–30%) using bidirectional surrounding context. Classic objective for encoder-only representation models like BERT and ModernBERT.

## Mid-Training (Continued Pre-Training / Annealing)

An intermediate phase sitting between base pre-training and post-training. While base pre-training focuses on broad web-scale coverage at a high learning rate, mid-training shifts the data mixture toward higher-signal domains (math, code, synthetic textbooks, long-context documents) — often during the final learning-rate decay ("annealing") phase and while extending RoPE context lengths from $4\text{K}$–$8\text{K}$ up to $128\text{K}+$.

## Sequence Packing

Training documents rarely share the same length. The naive fix — padding every sequence in a batch to the longest one and masking padding out of the loss — wastes substantial GPU FLOPs and memory on empty pad tokens. **Sequence packing** concatenates multiple shorter documents end-to-end into a single fixed-length block of length $L$ so nearly 100% of positions carry real tokens.

Two subtleties must be handled cleanly:

- **Attention isolation.** Tokens from document B must not attend to tokens from document A in the same packed row, enforced via a **block-diagonal causal mask** (or FlashAttention `varlen` / `cu_seqlens` kernels).
- **Position ID reset.** Positional indices (e.g., RoPE angles) restart at $0$ at each document boundary so later documents do not see artificial long-range offsets.

<figure class="diagram">
  <svg viewBox="0 0 640 240" role="img" aria-label="Comparison of naive padded batching versus sequence packing with a block-diagonal causal attention mask" data-pagefind-ignore>
    <!-- Left side: Padded vs Packed -->
    <text class="d-text-hi" x="182" y="24" text-anchor="middle">Naive Padded Batch (wasted compute)</text>
    <!-- Row 1 -->
    <rect class="d-box-accent" x="20" y="38" width="132" height="24" rx="4" /><text class="d-text-accent" x="86" y="54" text-anchor="middle">Doc A (4)</text>
    <rect class="d-box-muted" x="156" y="38" width="190" height="24" rx="4" stroke-dasharray="4 3" /><text class="d-text-low" x="251" y="54" text-anchor="middle">PAD · PAD · PAD · PAD</text>
    <!-- Row 2 -->
    <rect class="d-box-alt" x="20" y="68" width="96" height="24" rx="4" /><text class="d-text-alt" x="68" y="84" text-anchor="middle">Doc B (3)</text>
    <rect class="d-box-muted" x="120" y="68" width="226" height="24" rx="4" stroke-dasharray="4 3" /><text class="d-text-low" x="233" y="84" text-anchor="middle">PAD · PAD · PAD · PAD · PAD</text>
    <!-- Row 3 -->
    <rect class="d-box" x="20" y="98" width="64" height="24" rx="4" /><text class="d-text" x="52" y="114" text-anchor="middle">C (2)</text>
    <rect class="d-box-muted" x="88" y="98" width="258" height="24" rx="4" stroke-dasharray="4 3" /><text class="d-text-low" x="217" y="114" text-anchor="middle">PAD · PAD · PAD · PAD · PAD · PAD</text>
    <!-- Packed row -->
    <text class="d-text-accent" x="182" y="154" text-anchor="middle">Packed Sequence (~100% real tokens)</text>
    <rect class="d-box-accent" x="20" y="166" width="132" height="28" rx="4" /><text class="d-text-accent" x="86" y="184" text-anchor="middle">Doc A</text>
    <rect class="d-box-alt" x="156" y="166" width="104" height="28" rx="4" /><text class="d-text-alt" x="208" y="184" text-anchor="middle">Doc B</text>
    <rect class="d-box" x="264" y="166" width="82" height="28" rx="4" /><text class="d-text-hi" x="305" y="184" text-anchor="middle">Doc C</text>
    <!-- Position IDs reset row -->
    <text class="d-text-low" x="86" y="212" text-anchor="middle">pos: 0, 1, 2, 3</text>
    <text class="d-text-low" x="208" y="212" text-anchor="middle">pos: 0, 1, 2</text>
    <text class="d-text-low" x="305" y="212" text-anchor="middle">pos: 0, 1</text>
    <!-- Divider -->
    <line class="d-grid" x1="370" y1="16" x2="370" y2="228" />
    <!-- Right side: Block-diagonal causal mask (9x9 -> 4 + 3 + 2, cell 16px = 144px) at x=434, y=46 -->
    <text class="d-text-hi" x="506" y="24" text-anchor="middle">Block-Diagonal Mask</text>
    <text class="d-text-low" x="506" y="40" text-anchor="middle">no cross-document attention</text>
    <g transform="translate(434,50)">
      <rect class="d-box-muted" x="0" y="0" width="144" height="144" rx="3" />
      <!-- Block A: rows 0..3, cols 0..3 (lower tri) -->
      <rect class="d-cell-hi" x="1" y="1" width="14" height="14" rx="1.5" />
      <rect class="d-cell-hi" x="1" y="17" width="14" height="14" rx="1.5" /><rect class="d-cell-hi" x="17" y="17" width="14" height="14" rx="1.5" />
      <rect class="d-cell-hi" x="1" y="33" width="14" height="14" rx="1.5" /><rect class="d-cell-hi" x="17" y="33" width="14" height="14" rx="1.5" /><rect class="d-cell-hi" x="33" y="33" width="14" height="14" rx="1.5" />
      <rect class="d-cell-hi" x="1" y="49" width="14" height="14" rx="1.5" /><rect class="d-cell-hi" x="17" y="49" width="14" height="14" rx="1.5" /><rect class="d-cell-hi" x="33" y="49" width="14" height="14" rx="1.5" /><rect class="d-cell-hi" x="49" y="49" width="14" height="14" rx="1.5" />
      <!-- Block B: rows 4..6, cols 4..6 (alt) -->
      <rect class="d-cell-alt" x="65" y="65" width="14" height="14" rx="1.5" />
      <rect class="d-cell-alt" x="65" y="81" width="14" height="14" rx="1.5" /><rect class="d-cell-alt" x="81" y="81" width="14" height="14" rx="1.5" />
      <rect class="d-cell-alt" x="65" y="97" width="14" height="14" rx="1.5" /><rect class="d-cell-alt" x="81" y="97" width="14" height="14" rx="1.5" /><rect class="d-cell-alt" x="97" y="97" width="14" height="14" rx="1.5" />
      <!-- Block C: rows 7..8, cols 7..8 -->
      <rect class="d-box" x="113" y="113" width="14" height="14" rx="1.5" />
      <rect class="d-box" x="113" y="129" width="14" height="14" rx="1.5" /><rect class="d-box" x="129" y="129" width="14" height="14" rx="1.5" />
      <!-- Dashed block boundaries -->
      <line class="d-line-dashed" x1="64" y1="0" x2="64" y2="144" />
      <line class="d-line-dashed" x1="0" y1="64" x2="144" y2="64" />
      <line class="d-line-dashed" x1="112" y1="0" x2="112" y2="144" />
      <line class="d-line-dashed" x1="0" y1="112" x2="144" y2="112" />
    </g>
    <text class="d-text-low" x="506" y="214" text-anchor="middle">B &amp; C masked from seeing A</text>
  </svg>
  <figcaption>Sequence packing eliminates padding waste by concatenating documents into full-length rows. A block-diagonal causal mask and per-document position ID reset keep documents isolated.</figcaption>
</figure>

## Data Mixing & Deduplication

Curating, deduplicating (exact and fuzzy/MinHash), quality-filtering, and weighting data sources across domains (web, code, math, scientific papers, multilingual text). Deduplication reduces memorization and boosts sample efficiency, while domain proportions are often tuned via small proxy scaling runs before committing to a full training run.

## Synthetic Data

Training corpora generated, rewritten, or filtered by models — such as textbook-style rewrites of noisy web pages, step-by-step math and code traces verified by compilers/solvers, or distilled reasoning trajectories. High-signal synthetic data supplements scarce human data and plays a major role in mid-training and post-training.

## Gradient Accumulation

Splitting a large global batch into $M$ smaller micro-batches, running forward and backward passes sequentially while summing gradients in place, and stepping the optimizer once every $M$ micro-batches. Mathematically equivalent to running the full global batch at once (assuming batch-independent normalization like LayerNorm/RMSNorm), without requiring all activations in VRAM simultaneously.

## Gradient Clipping

Rescaling the global gradient vector $g$ whenever its $L_2$ norm exceeds a threshold $c$ (commonly $c = 1.0$):

$$
g \leftarrow g \cdot \min\!\left(1,\, \frac{c}{\|g\|_2}\right)
$$

This preserves the update direction while preventing occasional outlier batches or numerical spikes from throwing weights far off the optimization trajectory.

## Activation Checkpointing (Gradient Checkpointing)

During standard backpropagation, every intermediate activation across all $L$ layers must stay in VRAM from forward pass until backward pass. **Activation checkpointing** saves activations only at layer boundaries (or selective checkpoints) and discards intermediate tensors inside each block, **recomputing** them on the fly during the backward pass.

This slashes activation VRAM by roughly $5\times$–$10\times$ (from $O(L)$ down to $O(\sqrt{L})$ or $O(1)$ inside blocks) at the cost of roughly **$+33\%$ extra training FLOPs** (one extra forward pass). **Selective checkpointing** recomputes cheap memory-heavy ops (like attention softmax or RMSNorm) while keeping expensive GEMMs cached.

<figure class="diagram">
  <svg viewBox="0 0 640 202" role="img" aria-label="Comparison of standard training activation memory versus activation checkpointing with backward recomputation" data-pagefind-ignore>
    <defs>
      <marker id="ck-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="var(--text-mid)" />
      </marker>
    </defs>
    <!-- Row 1: Standard Backprop -->
    <text class="d-text-hi" x="18" y="24">Standard Backprop</text>
    <text class="d-text-low" x="622" y="24" text-anchor="end">3× forward FLOPs · high VRAM</text>
    <g transform="translate(18,38)">
      <rect class="d-box-accent" x="0" y="0" width="96" height="30" rx="4" /><text class="d-text-accent" x="48" y="19" text-anchor="middle">Layer 1 act</text>
      <rect class="d-box-accent" x="104" y="0" width="96" height="30" rx="4" /><text class="d-text-accent" x="152" y="19" text-anchor="middle">Layer 2 act</text>
      <rect class="d-box-accent" x="208" y="0" width="96" height="30" rx="4" /><text class="d-text-accent" x="256" y="19" text-anchor="middle">Layer 3 act</text>
      <rect class="d-box-accent" x="312" y="0" width="96" height="30" rx="4" /><text class="d-text-accent" x="360" y="19" text-anchor="middle">Layer 4 act</text>
      <rect class="d-box" x="430" y="0" width="174" height="30" rx="4" /><text class="d-text" x="517" y="19" text-anchor="middle">all kept in VRAM</text>
    </g>
    <!-- Divider -->
    <line class="d-grid" x1="16" y1="88" x2="624" y2="88" />
    <!-- Row 2: Activation Checkpointing -->
    <text class="d-text-accent" x="18" y="112">Activation Checkpointing</text>
    <text class="d-text-low" x="622" y="112" text-anchor="end">~4× forward FLOPs · low VRAM</text>
    <g transform="translate(18,126)">
      <rect class="d-box-accent" x="0" y="0" width="96" height="30" rx="4" /><text class="d-text-accent" x="48" y="19" text-anchor="middle">Saved ckpt</text>
      <rect class="d-box-muted" x="104" y="0" width="96" height="30" rx="4" stroke-dasharray="4 3" /><text class="d-text-low" x="152" y="19" text-anchor="middle">dropped</text>
      <rect class="d-box-accent" x="208" y="0" width="96" height="30" rx="4" /><text class="d-text-accent" x="256" y="19" text-anchor="middle">Saved ckpt</text>
      <rect class="d-box-muted" x="312" y="0" width="96" height="30" rx="4" stroke-dasharray="4 3" /><text class="d-text-low" x="360" y="19" text-anchor="middle">dropped</text>
      <rect class="d-box-alt" x="430" y="0" width="174" height="30" rx="4" /><text class="d-text-alt" x="517" y="19" text-anchor="middle">recompute in bwd</text>
    </g>
    <!-- Recompute arrows -->
    <path class="d-line-alt" stroke-dasharray="4 3" d="M 274,158 L 274,174 L 378,174 L 378,160" marker-end="url(#ck-arr)" />
    <text class="d-text-alt" x="326" y="190" text-anchor="middle">re-run forward slice during backward pass</text>
  </svg>
  <figcaption>Activation checkpointing discards intermediate activations during the forward pass and recomputes each segment from the nearest saved checkpoint during backpropagation, trading ~33% extra FLOPs for major VRAM savings.</figcaption>
</figure>

## Mixed Precision Training (FP16, BF16, FP8)

Performing forward and backward matrix multiplications in 16-bit or 8-bit formats to exploit Tensor Core throughput and halve memory bandwidth, while maintaining **FP32 master weights** and FP32 gradient accumulations so small updates do not underflow to zero.

- **FP16** (5 exponent bits, 10 mantissa bits) has high precision near 1 but overflows above $65{,}504$, requiring dynamic **loss scaling** to avoid gradient underflow/overflow.
- **BF16** (8 exponent bits, 7 mantissa bits) matches FP32's full dynamic range ($\sim 10^{\pm 38}$) by sacrificing a few mantissa bits, eliminating loss scaling and making it the default LLM training format.
- **FP8** (`E4M3` for forward weights/activations, `E5M2` for gradients) doubles Tensor Core throughput on Hopper/Blackwell GPUs using fine-grained block-wise scaling factors.

<figure class="diagram">
  <svg viewBox="0 0 640 226" role="img" aria-label="Floating-point bit layout comparison for FP32, BF16, FP16, and FP8 formats" data-pagefind-ignore>
    <!-- Legend at top -->
    <rect class="d-box" x="174" y="14" width="14" height="14" rx="2" /><text class="d-text-low" x="194" y="25">Sign (S)</text>
    <rect class="d-box-accent" x="282" y="14" width="14" height="14" rx="2" /><text class="d-text-accent" x="302" y="25">Exponent (range)</text>
    <rect class="d-box-alt" x="444" y="14" width="14" height="14" rx="2" /><text class="d-text-alt" x="464" y="25">Mantissa (precision)</text>
    <!-- Scale: 32 bits = 416px (13px per bit), start x=104 -->
    <!-- FP32: 1 + 8 + 23 -->
    <text class="d-text-hi" x="18" y="66">FP32</text>
    <text class="d-text-low" x="18" y="80">32-bit</text>
    <rect class="d-box" x="104" y="48" width="13" height="28" rx="3" /><text class="d-text-low" x="110.5" y="66" text-anchor="middle">1</text>
    <rect class="d-box-accent" x="119" y="48" width="104" height="28" rx="3" /><text class="d-text-accent" x="171" y="66" text-anchor="middle">8 exp</text>
    <rect class="d-box-alt" x="225" y="48" width="299" height="28" rx="3" /><text class="d-text-alt" x="374" y="66" text-anchor="middle">23 mantissa</text>
    <text class="d-text-low" x="534" y="66">master weights</text>
    <!-- BF16: 1 + 8 + 7 -->
    <text class="d-text-accent" x="18" y="114">BF16</text>
    <text class="d-text-low" x="18" y="128">16-bit</text>
    <rect class="d-box" x="104" y="96" width="13" height="28" rx="3" /><text class="d-text-low" x="110.5" y="114" text-anchor="middle">1</text>
    <rect class="d-box-accent" x="119" y="96" width="104" height="28" rx="3" /><text class="d-text-accent" x="171" y="114" text-anchor="middle">8 exp (=FP32)</text>
    <rect class="d-box-alt" x="225" y="96" width="91" height="28" rx="3" /><text class="d-text-alt" x="270" y="114" text-anchor="middle">7 mant</text>
    <text class="d-text-accent" x="330" y="114">LLM default · no overflow</text>
    <!-- FP16: 1 + 5 + 10 -->
    <text class="d-text-hi" x="18" y="162">FP16</text>
    <text class="d-text-low" x="18" y="176">16-bit</text>
    <rect class="d-box" x="104" y="144" width="13" height="28" rx="3" /><text class="d-text-low" x="110.5" y="162" text-anchor="middle">1</text>
    <rect class="d-box-accent" x="119" y="144" width="65" height="28" rx="3" /><text class="d-text-accent" x="151.5" y="162" text-anchor="middle">5 exp</text>
    <rect class="d-box-alt" x="186" y="144" width="130" height="28" rx="3" /><text class="d-text-alt" x="251" y="162" text-anchor="middle">10 mant</text>
    <text class="d-text-low" x="330" y="162">narrow range (needs loss scale)</text>
    <!-- FP8 E4M3: 1 + 4 + 3 -->
    <text class="d-text-hi" x="18" y="210">FP8</text>
    <text class="d-text-low" x="18" y="222">E4M3</text>
    <rect class="d-box" x="104" y="192" width="13" height="28" rx="3" /><text class="d-text-low" x="110.5" y="210" text-anchor="middle">1</text>
    <rect class="d-box-accent" x="119" y="192" width="52" height="28" rx="3" /><text class="d-text-accent" x="145" y="210" text-anchor="middle">4</text>
    <rect class="d-box-alt" x="173" y="192" width="39" height="28" rx="3" /><text class="d-text-alt" x="192.5" y="210" text-anchor="middle">3</text>
    <text class="d-text-low" x="226" y="210">2× Tensor Core throughput (block scaling)</text>
  </svg>
  <figcaption>BF16 preserves FP32's 8-bit exponent for wide dynamic range without loss scaling, while FP8 cuts memory and doubles GEMM throughput using per-block scaling factors.</figcaption>
</figure>

## Loss Spikes & Z-Loss

At large scale, training loss can suddenly jump upward due to runaway attention logits, bad data batches, or mixed-precision overflow. Beyond QK-Norm and gradient clipping, **Z-loss** adds a small auxiliary penalty proportional to $\log^2 Z$ (where $Z = \sum_j e^{z_j}$ is the softmax partition function), anchoring final logits near zero so softmax stays numerically well-conditioned.

## Chinchilla Scaling Laws

Empirical scaling laws (Hoffmann et al., 2022) relating final pre-training cross-entropy loss $L(N, D)$ to parameter count $N$ and training tokens $D$:

$$
L(N, D) = E + \frac{A}{N^\alpha} + \frac{B}{D^\beta}
$$

For a fixed **training compute budget** $C \approx 6ND$, Chinchilla showed that compute-optimal pre-training scales $N$ and $D$ roughly equally — approximately **20 tokens per parameter** (e.g., 1.4T tokens for a 70B model).

In modern practice, however, training cost is only half the story: **inference cost** scales with $N$ for every query served afterward. Consequently, teams deliberately **overtrain** smaller models far past the Chinchilla optimum (e.g., training an 8B model on 15T tokens — nearly $2000$ tokens/parameter) to pack far higher quality into a cheap-to-serve footprint.

<figure class="diagram">
  <svg viewBox="0 0 640 232" role="img" aria-label="Scaling curves comparing compute-optimal Chinchilla frontier versus inference-optimal overtraining" data-pagefind-ignore>
    <!-- Plot box x: 64..424, y: 28..184 -->
    <g class="d-grid">
      <line x1="64" y1="54" x2="424" y2="54" />
      <line x1="64" y1="98" x2="424" y2="98" />
      <line x1="64" y1="142" x2="424" y2="142" />
      <line x1="154" y1="28" x2="154" y2="184" />
      <line x1="244" y1="28" x2="244" y2="184" />
      <line x1="334" y1="28" x2="334" y2="184" />
    </g>
    <g class="d-axis">
      <line x1="64" y1="24" x2="64" y2="184" />
      <line x1="64" y1="184" x2="430" y2="184" />
    </g>
    <!-- Labels -->
    <text class="d-text-low" x="244" y="206" text-anchor="middle">Training Compute C ≈ 6ND (log scale) →</text>
    <text class="d-text-low" x="24" y="106" text-anchor="middle" transform="rotate(-90 24 106)">Validation Loss (log)</text>
    <!-- Compute-optimal Chinchilla frontier (straight line on log-log) -->
    <line class="d-line-accent" x1="82" y1="44" x2="404" y2="164" />
    <!-- Individual model size curves curving off the frontier -->
    <!-- Small model (e.g. 8B) overtrained far right -->
    <path class="d-line-alt" d="M 102,42 Q 160,82 238,104 T 396,118" />
    <!-- Medium model (70B) -->
    <path class="d-line-dashed" d="M 186,74 Q 246,112 318,132 T 412,142" />
    <!-- Points -->
    <circle cx="152" cy="70" r="4.5" fill="var(--accent)" />
    <text class="d-text-accent" x="158" y="64">Chinchilla opt (~20 tok/param)</text>
    <circle cx="378" cy="117" r="4.5" fill="var(--accent-2)" />
    <text class="d-text-alt" x="378" y="106" text-anchor="end">overtrained small model</text>
    <!-- Right explanatory card -->
    <rect class="d-box" x="446" y="34" width="180" height="150" rx="6" />
    <text class="d-text-hi" x="460" y="58">Two Optima</text>
    <line class="d-line-accent" x1="460" y1="80" x2="484" y2="80" />
    <text class="d-text-accent" x="492" y="84">Train-optimal</text>
    <text class="d-text-low" x="460" y="100">min loss per train FLOP</text>
    <text class="d-text-low" x="460" y="114">D ≈ 20 × N</text>
    <line class="d-line-alt" x1="460" y1="140" x2="484" y2="140" />
    <text class="d-text-alt" x="492" y="144">Serve-optimal</text>
    <text class="d-text-low" x="460" y="160">smaller N, huge D</text>
    <text class="d-text-low" x="460" y="174">cheaper inference</text>
  </svg>
  <figcaption>The Chinchilla envelope minimizes loss for a fixed training FLOP budget (~20 tokens/param). Modern models intentionally continue along a fixed-size curve past the frontier to maximize quality at low serving cost.</figcaption>
</figure>
