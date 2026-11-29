---
title: 'Transformer Core Architecture'
summary: 'The canonical components that make up a transformer block: attention, causal masking, FFNs, and normalization placement.'
tags: ['architecture', 'transformers']
created: 2026-11-28
updated: 2026-11-28
order: 30
draft: false
---

The canonical building blocks that define a transformer layer. Almost every modern frontier model is a stack of repeated blocks alternating a token-mixing mechanism (attention) with a per-token transformation (feed-forward network), connected by a residual stream and normalization.

## Transformer

A sequence modeling architecture built around self-attention and position-wise feed-forward blocks rather than recurrence (RNNs) or convolutions (CNNs).

Unlike RNNs — which must process tokens sequentially one step at a time during training — a transformer computes attention across all positions in parallel as dense matrix multiplications, unlocking modern GPU/TPU utilization and scaling cleanly across orders of magnitude in parameters and data.

## Encoder-Only, Decoder-Only, and Encoder-Decoder

The three classical transformer layouts:

- **Encoder-only** (e.g., BERT, ModernBERT) uses unmasked bidirectional attention so every token attends to the entire sequence. Well-suited for embeddings, classification, and retrieval reranking.
- **Decoder-only** (e.g., GPT, Llama, Claude, DeepSeek) applies a causal mask so each token attends only to itself and earlier tokens. Because next-token prediction unifies generation, in-context learning, and reasoning, decoder-only models dominate modern LLMs.
- **Encoder-decoder** (e.g., original Transformer, T5) encodes the input bidirectionally and generates the output autoregressively via cross-attention. Still common in speech recognition (Whisper) and some translation or multimodal architectures.

## Self-Attention (Scaled Dot-Product Attention)

The core token-mixing mechanism that lets every token dynamically route and aggregate information from other tokens in the sequence. Each input vector $x_i$ is projected into three vectors — a **Query** ($q_i$, "what am I looking for?"), a **Key** ($k_i$, "what do I contain?"), and a **Value** ($v_i$, "what information do I pass along?") — and combined as:

$$
\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^\top + M}{\sqrt{d_k}}\right) V
$$

where $Q, K, V \in \mathbb{R}^{L \times d_k}$ and $M$ is an optional attention mask. Scaling by $1/\sqrt{d_k}$ keeps the variance of dot products near $1$ as head dimension $d_k$ grows; without it, large dot products push softmax into flat saturation regions with near-zero gradients.

## Causal Masking (Autoregressive Mask)

In autoregressive decoders, token $t$ must not peek at future tokens $> t$ during parallel training. Causal masking adds an upper-triangular matrix $M$ filled with $0$ on and below the diagonal and $-\infty$ strictly above it before softmax, driving all future attention weights to exactly $0$.

<figure class="diagram">
  <svg viewBox="0 0 640 248" role="img" aria-label="Scaled dot-product self-attention tensor flow and upper-triangular causal attention mask" data-pagefind-ignore>
    <defs>
      <marker id="attn-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="var(--text-mid)" />
      </marker>
    </defs>
    <!-- Left side: Q K^T -> Mask/Softmax -> x V -->
    <text class="d-text-hi" x="184" y="24" text-anchor="middle">Scaled Dot-Product Flow</text>
    <!-- Q, K, V boxes -->
    <rect class="d-box-accent" x="18" y="46" width="52" height="36" rx="5" />
    <text class="d-text-accent" x="44" y="65" text-anchor="middle">Q</text>
    <text class="d-text-low" x="44" y="77" text-anchor="middle">L×d</text>
    <rect class="d-box-accent" x="18" y="96" width="52" height="36" rx="5" />
    <text class="d-text-accent" x="44" y="115" text-anchor="middle">Kᵀ</text>
    <text class="d-text-low" x="44" y="127" text-anchor="middle">d×L</text>
    <rect class="d-box-alt" x="18" y="176" width="52" height="36" rx="5" />
    <text class="d-text-alt" x="44" y="195" text-anchor="middle">V</text>
    <text class="d-text-low" x="44" y="207" text-anchor="middle">L×d</text>
    <!-- Q, K^T into MatMul -->
    <path class="d-line" d="M 70,64 L 94,64 L 94,82 L 108,82" marker-end="url(#attn-arr)" />
    <path class="d-line" d="M 70,114 L 94,114 L 94,96 L 108,96" marker-end="url(#attn-arr)" />
    <!-- Scores + Scale + Mask + Softmax -->
    <rect class="d-box" x="114" y="54" width="114" height="72" rx="6" />
    <text class="d-text-hi" x="171" y="77" text-anchor="middle">QKᵀ / √d_k</text>
    <text class="d-text-low" x="171" y="95" text-anchor="middle">+ causal mask</text>
    <text class="d-text-accent" x="171" y="113" text-anchor="middle">softmax → L×L</text>
    <!-- Into Value multiply -->
    <path class="d-line" d="M 228,90 L 258,90 L 258,154 L 274,154" marker-end="url(#attn-arr)" />
    <path class="d-line" d="M 70,194 L 258,194 L 258,172 L 274,172" marker-end="url(#attn-arr)" />
    <!-- Output -->
    <rect class="d-box-accent" x="280" y="138" width="76" height="52" rx="6" />
    <text class="d-text-hi" x="318" y="160" text-anchor="middle">Out</text>
    <text class="d-text-low" x="318" y="178" text-anchor="middle">A·V (L×d)</text>
    <!-- Divider -->
    <line class="d-grid" x1="378" y1="18" x2="378" y2="232" />
    <!-- Right side: Causal Mask Grid (4x4) -->
    <text class="d-text-hi" x="508" y="24" text-anchor="middle">Causal Attention Mask (L×L)</text>
    <text class="d-text-low" x="508" y="44" text-anchor="middle">Keys (attended to) →</text>
    <!-- Column headers -->
    <g class="d-text-low" text-anchor="middle">
      <text x="454" y="64">t₁</text>
      <text x="494" y="64">t₂</text>
      <text x="534" y="64">t₃</text>
      <text x="574" y="64">t₄</text>
    </g>
    <!-- Row headers -->
    <g class="d-text-low" text-anchor="end">
      <text x="424" y="90">t₁</text>
      <text x="424" y="124">t₂</text>
      <text x="424" y="158">t₃</text>
      <text x="424" y="192">t₄</text>
    </g>
    <text class="d-text-low" x="400" y="138" text-anchor="middle" transform="rotate(-90 400 138)">Queries</text>
    <!-- 4x4 grid at x=434, y=72, cell 40x34 -->
    <g transform="translate(434,72)">
      <!-- Row 1 -->
      <rect class="d-cell-hi" x="0" y="0" width="38" height="32" rx="3" /><text class="d-text-accent" x="19" y="20" text-anchor="middle">1.0</text>
      <rect class="d-box-muted" x="40" y="0" width="38" height="32" rx="3" /><text class="d-text-low" x="59" y="20" text-anchor="middle">-∞</text>
      <rect class="d-box-muted" x="80" y="0" width="38" height="32" rx="3" /><text class="d-text-low" x="99" y="20" text-anchor="middle">-∞</text>
      <rect class="d-box-muted" x="120" y="0" width="38" height="32" rx="3" /><text class="d-text-low" x="139" y="20" text-anchor="middle">-∞</text>
      <!-- Row 2 -->
      <rect class="d-cell-hi" x="0" y="34" width="38" height="32" rx="3" /><text class="d-text-accent" x="19" y="54" text-anchor="middle">w₂₁</text>
      <rect class="d-cell-hi" x="40" y="34" width="38" height="32" rx="3" /><text class="d-text-accent" x="59" y="54" text-anchor="middle">w₂₂</text>
      <rect class="d-box-muted" x="80" y="34" width="38" height="32" rx="3" /><text class="d-text-low" x="99" y="54" text-anchor="middle">-∞</text>
      <rect class="d-box-muted" x="120" y="34" width="38" height="32" rx="3" /><text class="d-text-low" x="139" y="54" text-anchor="middle">-∞</text>
      <!-- Row 3 -->
      <rect class="d-cell-hi" x="0" y="68" width="38" height="32" rx="3" /><text class="d-text-accent" x="19" y="88" text-anchor="middle">w₃₁</text>
      <rect class="d-cell-hi" x="40" y="68" width="38" height="32" rx="3" /><text class="d-text-accent" x="59" y="88" text-anchor="middle">w₃₂</text>
      <rect class="d-cell-hi" x="80" y="68" width="38" height="32" rx="3" /><text class="d-text-accent" x="99" y="88" text-anchor="middle">w₃₃</text>
      <rect class="d-box-muted" x="120" y="68" width="38" height="32" rx="3" /><text class="d-text-low" x="139" y="88" text-anchor="middle">-∞</text>
      <!-- Row 4 -->
      <rect class="d-cell-hi" x="0" y="102" width="38" height="32" rx="3" /><text class="d-text-accent" x="19" y="122" text-anchor="middle">w₄₁</text>
      <rect class="d-cell-hi" x="40" y="102" width="38" height="32" rx="3" /><text class="d-text-accent" x="59" y="122" text-anchor="middle">w₄₂</text>
      <rect class="d-cell-hi" x="80" y="102" width="38" height="32" rx="3" /><text class="d-text-accent" x="99" y="122" text-anchor="middle">w₄₃</text>
      <rect class="d-cell-hi" x="120" y="102" width="38" height="32" rx="3" /><text class="d-text-accent" x="139" y="122" text-anchor="middle">w₄₄</text>
    </g>
    <text class="d-text-low" x="513" y="228" text-anchor="middle">softmax(-∞) = 0 (no future leakage)</text>
  </svg>
  <figcaption>Self-attention builds an L × L score matrix between every query and key, masks future entries to −∞ in causal decoders, normalizes each row with softmax, and computes a weighted sum of values V.</figcaption>
</figure>

## Cross-Attention

Attention where Queries come from one sequence (e.g., decoder text tokens) while Keys and Values come from a different sequence (e.g., encoder hidden states, image patch tokens, or audio frames). It is the standard interface for conditioning a decoder on external context in encoder-decoder and some multimodal architectures.

## Multi-Head Attention (MHA)

Instead of running one single attention pass over all $d_{\text{model}}$ dimensions, MHA projects the input into $H$ parallel heads of smaller dimension $d_k = d_{\text{model}} / H$, computes attention independently inside each head, concatenates the outputs, and applies an output projection $W_O$:

$$
\text{MHA}(X) = \text{Concat}(\text{head}_1, \dots, \text{head}_H)\, W_O
$$

Different heads spontaneously specialize — some track local syntax, others resolve coreference, copy previous tokens (induction heads), or attend to positional offsets — at roughly the same total FLOPs as single-head attention.

<figure class="diagram">
  <svg viewBox="0 0 640 202" role="img" aria-label="Multi-Head Attention splitting hidden dimension across parallel heads and projecting back with W_O" data-pagefind-ignore>
    <defs>
      <marker id="mha-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="var(--text-mid)" />
      </marker>
    </defs>
    <!-- Input X -->
    <rect class="d-box" x="16" y="76" width="66" height="50" rx="6" />
    <text class="d-text-hi" x="49" y="99" text-anchor="middle">X</text>
    <text class="d-text-low" x="49" y="116" text-anchor="middle">L × d</text>
    <!-- Fan-out to 3 heads -->
    <path class="d-line" d="M 82,101 L 114,101 L 114,40 L 146,40" marker-end="url(#mha-arr)" />
    <path class="d-line" d="M 82,101 L 146,101" marker-end="url(#mha-arr)" />
    <path class="d-line" d="M 82,101 L 114,101 L 114,162 L 146,162" marker-end="url(#mha-arr)" />
    <!-- Head 1 -->
    <rect class="d-box-accent" x="152" y="18" width="186" height="44" rx="6" />
    <text class="d-text-accent" x="245" y="38" text-anchor="middle">Head 1 · Q₁, K₁, V₁</text>
    <text class="d-text-low" x="245" y="54" text-anchor="middle">dim d_k = d / H</text>
    <!-- Head 2 -->
    <rect class="d-box-alt" x="152" y="79" width="186" height="44" rx="6" />
    <text class="d-text-alt" x="245" y="99" text-anchor="middle">Head 2 · Q₂, K₂, V₂</text>
    <text class="d-text-low" x="245" y="115" text-anchor="middle">dim d_k = d / H</text>
    <!-- Head H -->
    <rect class="d-box" x="152" y="140" width="186" height="44" rx="6" />
    <text class="d-text-hi" x="245" y="160" text-anchor="middle">Head H · Q_H, K_H, V_H</text>
    <text class="d-text-low" x="245" y="176" text-anchor="middle">dim d_k = d / H</text>
    <!-- Fan-in to Concat -->
    <path class="d-line" d="M 338,40 L 368,40 L 368,86 L 392,86" marker-end="url(#mha-arr)" />
    <path class="d-line" d="M 338,101 L 392,101" marker-end="url(#mha-arr)" />
    <path class="d-line" d="M 338,162 L 368,162 L 368,116 L 392,116" marker-end="url(#mha-arr)" />
    <!-- Concat -->
    <rect class="d-box" x="398" y="68" width="76" height="66" rx="6" />
    <text class="d-text-hi" x="436" y="97" text-anchor="middle">Concat</text>
    <text class="d-text-low" x="436" y="115" text-anchor="middle">L × d</text>
    <!-- W_O -->
    <line class="d-line" x1="474" y1="101" x2="500" y2="101" marker-end="url(#mha-arr)" />
    <rect class="d-box-accent" x="506" y="72" width="118" height="58" rx="6" />
    <text class="d-text-accent" x="565" y="98" text-anchor="middle">Linear W_O</text>
    <text class="d-text-low" x="565" y="116" text-anchor="middle">mix heads → L×d</text>
  </svg>
  <figcaption>Multi-Head Attention splits the representation into H parallel subspaces so each head can attend to a distinct relationship before W_O mixes their outputs back into the residual stream.</figcaption>
</figure>

## Feed-Forward Network (FFN / MLP)

A position-wise non-linear network applied identically and independently to every token vector after attention. In a standard transformer, roughly **two-thirds of all parameters** live in the FFN layers, which empirical interpretability work associates with storing factual associations and learned concepts while attention routes information between positions.

## Gated Linear Units (SwiGLU, GeGLU)

Modern LLMs replaced the classical two-layer FFN ($\text{ReLU}(xW_1)W_2$, with hidden width $4\,d_{\text{model}}$) with a **gated** three-matrix block:

$$
\text{SwiGLU}(x) = \left(\text{SiLU}(x W_{\text{gate}}) \odot (x W_{\text{up}})\right) W_{\text{down}}
$$

One branch computes candidate features ($x W_{\text{up}}$) while a parallel branch computes a smooth multiplicative gate ($\text{SiLU}(x W_{\text{gate}})$). To keep total parameter count and FLOPs equal to a $4d$ two-layer MLP despite having three matrices instead of two, the intermediate width is typically set to $\frac{8}{3} d_{\text{model}}$ (rounded to a hardware-friendly multiple like 128 or 256).

<figure class="diagram">
  <svg viewBox="0 0 640 226" role="img" aria-label="Comparison of standard two-layer FFN versus SwiGLU gated feed-forward block" data-pagefind-ignore>
    <defs>
      <marker id="ffn-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="var(--text-mid)" />
      </marker>
    </defs>
    <!-- Top panel: Standard FFN -->
    <text class="d-text-low" x="18" y="24">STANDARD FFN (2 MATRICES · HIDDEN = 4d)</text>
    <rect class="d-box" x="18" y="40" width="46" height="36" rx="5" /><text class="d-text-hi" x="41" y="62" text-anchor="middle">x</text>
    <line class="d-line" x1="64" y1="58" x2="96" y2="58" marker-end="url(#ffn-arr)" />
    <rect class="d-box" x="102" y="40" width="124" height="36" rx="5" /><text class="d-text" x="164" y="62" text-anchor="middle">Linear W₁ (d→4d)</text>
    <line class="d-line" x1="226" y1="58" x2="258" y2="58" marker-end="url(#ffn-arr)" />
    <rect class="d-box-alt" x="264" y="40" width="96" height="36" rx="5" /><text class="d-text-alt" x="312" y="62" text-anchor="middle">ReLU / GELU</text>
    <line class="d-line" x1="360" y1="58" x2="392" y2="58" marker-end="url(#ffn-arr)" />
    <rect class="d-box" x="398" y="40" width="132" height="36" rx="5" /><text class="d-text" x="464" y="62" text-anchor="middle">Linear W₂ (4d→d)</text>
    <line class="d-line" x1="530" y1="58" x2="562" y2="58" marker-end="url(#ffn-arr)" />
    <rect class="d-box" x="568" y="40" width="54" height="36" rx="5" /><text class="d-text-hi" x="595" y="62" text-anchor="middle">out</text>
    <!-- Divider -->
    <line class="d-grid" x1="16" y1="96" x2="624" y2="96" />
    <!-- Bottom panel: SwiGLU -->
    <text class="d-text-accent" x="18" y="118">SWIGLU FFN (3 MATRICES · HIDDEN ≈ 8/3 d)</text>
    <rect class="d-box" x="18" y="154" width="46" height="36" rx="5" /><text class="d-text-hi" x="41" y="176" text-anchor="middle">x</text>
    <!-- Split -->
    <path class="d-line" d="M 64,172 L 84,172 L 84,146 L 100,146" marker-end="url(#ffn-arr)" />
    <path class="d-line" d="M 64,172 L 84,172 L 84,198 L 100,198" marker-end="url(#ffn-arr)" />
    <!-- Gate branch -->
    <rect class="d-box-accent" x="106" y="128" width="114" height="36" rx="5" /><text class="d-text-accent" x="163" y="150" text-anchor="middle">W_gate (d→h)</text>
    <line class="d-line" x1="220" y1="146" x2="246" y2="146" marker-end="url(#ffn-arr)" />
    <rect class="d-box-alt" x="252" y="128" width="66" height="36" rx="5" /><text class="d-text-alt" x="285" y="150" text-anchor="middle">SiLU</text>
    <!-- Up branch -->
    <rect class="d-box" x="106" y="180" width="212" height="36" rx="5" /><text class="d-text" x="212" y="202" text-anchor="middle">W_up (d→h)</text>
    <!-- Multiply circle -->
    <path class="d-line" d="M 318,146 L 368,146 L 368,154" marker-end="url(#ffn-arr)" />
    <path class="d-line" d="M 318,198 L 368,198 L 368,190" marker-end="url(#ffn-arr)" />
    <circle class="d-box-accent" cx="368" cy="172" r="15" /><text class="d-text-accent" x="368" y="177" text-anchor="middle" style="font-size: 15px;">⊙</text>
    <!-- Down projection -->
    <line class="d-line" x1="383" y1="172" x2="408" y2="172" marker-end="url(#ffn-arr)" />
    <rect class="d-box" x="414" y="154" width="118" height="36" rx="5" /><text class="d-text" x="473" y="176" text-anchor="middle">W_down (h→d)</text>
    <line class="d-line" x1="532" y1="172" x2="562" y2="172" marker-end="url(#ffn-arr)" />
    <rect class="d-box-accent" x="568" y="154" width="54" height="36" rx="5" /><text class="d-text-hi" x="595" y="176" text-anchor="middle">out</text>
  </svg>
  <figcaption>SwiGLU splits the expansion into a data projection (W_up) and a learned multiplicative gate (SiLU(x W_gate)), consistently outperforming standard two-layer MLPs at matched parameter count.</figcaption>
</figure>

## Pre-Norm vs. Post-Norm

Where normalization sits relative to the residual addition dramatically alters deep training stability:

- **Post-Norm** (original 2017 Transformer, BERT): $y = \text{Norm}(x + f(x))$. Because normalization sits *inside* the main residual path, gradients are rescaled at every layer, making deep models brittle without careful warmup and small learning rates.
- **Pre-Norm** (GPT-2/3, Llama, Qwen, DeepSeek): $y = x + f(\text{Norm}(x))$. The residual stream stays an untouched identity highway from first layer to last, enabling stable training of 100+ layer models (at the minor cost of needing a final normalization layer before the LM head).

<figure class="diagram">
  <svg viewBox="0 0 640 242" role="img" aria-label="Side-by-side comparison of Post-Norm and Pre-Norm transformer block wiring" data-pagefind-ignore>
    <defs>
      <marker id="pn-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="var(--text-mid)" />
      </marker>
      <marker id="pn-arr-acc" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="var(--accent)" />
      </marker>
    </defs>
    <!-- Left panel: Post-Norm -->
    <text class="d-text-hi" x="155" y="24" text-anchor="middle">Post-Norm (2017)</text>
    <text class="d-text-low" x="155" y="40" text-anchor="middle">y = Norm(x + f(x))</text>
    <!-- Flow bottom to top -->
    <text class="d-text-low" x="180" y="226" text-anchor="middle">input x</text>
    <line class="d-line" x1="180" y1="212" x2="180" y2="182" marker-end="url(#pn-arr)" />
    <circle cx="180" cy="196" r="3" fill="var(--text-mid)" />
    <!-- Skip around sublayer -->
    <path class="d-line" d="M 180,196 L 96,196 L 96,120 L 162,120" marker-end="url(#pn-arr)" />
    <text class="d-text-low" x="88" y="160" text-anchor="end">skip</text>
    <!-- Sublayer -->
    <rect class="d-box" x="128" y="146" width="104" height="32" rx="5" />
    <text class="d-text" x="180" y="166" text-anchor="middle">Sub-layer f</text>
    <line class="d-line" x1="180" y1="146" x2="180" y2="136" marker-end="url(#pn-arr)" />
    <!-- Plus -->
    <circle class="d-box" cx="180" cy="120" r="13" /><text class="d-text-hi" x="180" y="125" text-anchor="middle">+</text>
    <line class="d-line" x1="180" y1="107" x2="180" y2="94" marker-end="url(#pn-arr)" />
    <!-- Norm blocks main path -->
    <rect class="d-box-alt" x="128" y="60" width="104" height="30" rx="5" />
    <text class="d-text-alt" x="180" y="79" text-anchor="middle">LayerNorm</text>
    <line class="d-line" x1="180" y1="60" x2="180" y2="48" marker-end="url(#pn-arr)" />
    <text class="d-text-low" x="242" y="79">interrupts</text>
    <text class="d-text-low" x="242" y="93">residual path</text>
    <!-- Center divider -->
    <line class="d-grid" x1="320" y1="16" x2="320" y2="232" />
    <!-- Right panel: Pre-Norm -->
    <text class="d-text-accent" x="485" y="24" text-anchor="middle">Pre-Norm (Modern Standard)</text>
    <text class="d-text-low" x="485" y="40" text-anchor="middle">y = x + f(Norm(x))</text>
    <text class="d-text-low" x="430" y="226" text-anchor="middle">input x</text>
    <!-- Clean uninterrupted vertical residual stream on left of right panel -->
    <line class="d-line-accent" x1="430" y1="212" x2="430" y2="79" marker-end="url(#pn-arr-acc)" />
    <circle cx="430" cy="198" r="3.5" fill="var(--accent)" />
    <text class="d-text-accent" x="420" y="140" text-anchor="end">clean</text>
    <text class="d-text-accent" x="420" y="155" text-anchor="end">residual</text>
    <text class="d-text-accent" x="420" y="170" text-anchor="end">highway</text>
    <!-- Side branch: Norm -> Sublayer -> Plus -->
    <path class="d-line" d="M 430,198 L 538,198 L 538,186" marker-end="url(#pn-arr)" />
    <rect class="d-box-alt" x="486" y="152" width="104" height="30" rx="5" />
    <text class="d-text-alt" x="538" y="171" text-anchor="middle">RMSNorm</text>
    <line class="d-line" x1="538" y1="152" x2="538" y2="136" marker-end="url(#pn-arr)" />
    <rect class="d-box" x="486" y="100" width="104" height="32" rx="5" />
    <text class="d-text" x="538" y="120" text-anchor="middle">Sub-layer f</text>
    <path class="d-line" d="M 538,100 L 538,66 L 448,66" marker-end="url(#pn-arr)" />
    <!-- Plus -->
    <circle class="d-box-accent" cx="430" cy="66" r="13" /><text class="d-text-accent" x="430" y="71" text-anchor="middle">+</text>
    <line class="d-line-accent" x1="430" y1="53" x2="430" y2="46" />
  </svg>
  <figcaption>Post-Norm places normalization directly on the residual stream, dampening gradients through depth. Pre-Norm moves RMSNorm onto the side branch, keeping an unbroken identity highway from input to output.</figcaption>
</figure>

## QK-Norm

Applying normalization (typically RMSNorm) independently to Query and Key vectors right before computing $QK^\top$. In very large models or long training runs, attention logits can grow unboundedly until softmax collapses into one-hot spikes ("attention entropy collapse") and triggers loss spikes; QK-Norm bounds query/key norms and stabilizes training at higher learning rates.
