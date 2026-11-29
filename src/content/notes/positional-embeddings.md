---
title: 'Positional Embeddings & Context Extension'
summary: 'How transformers encode sequence order and stretch context windows beyond their pre-training length.'
tags: ['architecture', 'transformers']
created: 2026-11-28
updated: 2026-11-28
order: 40
draft: false
---

Self-attention computes pairwise dot products between tokens without any built-in notion of order: permuting the input tokens produces the exact same outputs, just permuted identically. Positional schemes break this permutation symmetry — and largely determine how well a model generalizes to contexts longer than it saw during training.

## Positional Encoding / Embedding

Any mechanism that injects token position or pairwise distance into a transformer. Positional schemes fall into three broad families based on *where* they enter the network: added to input token embeddings (absolute), applied to Queries and Keys inside attention (RoPE), or added directly as biases to attention logits (ALiBi / relative biases).

<figure class="diagram">
  <svg viewBox="0 0 640 210" role="img" aria-label="Comparison showing where Absolute, RoPE, and ALiBi inject positional information inside a transformer" data-pagefind-ignore>
    <defs>
      <marker id="pos-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="var(--text-mid)" />
      </marker>
    </defs>
    <!-- Main pipeline across middle -->
    <rect class="d-box" x="18" y="88" width="110" height="44" rx="6" />
    <text class="d-text-hi" x="73" y="108" text-anchor="middle">Token Emb</text>
    <text class="d-text-low" x="73" y="124" text-anchor="middle">x_m</text>
    <line class="d-line" x1="128" y1="110" x2="178" y2="110" marker-end="url(#pos-arr)" />
    <rect class="d-box" x="184" y="88" width="136" height="44" rx="6" />
    <text class="d-text-hi" x="252" y="108" text-anchor="middle">Q, K Projections</text>
    <text class="d-text-low" x="252" y="124" text-anchor="middle">every layer</text>
    <line class="d-line" x1="320" y1="110" x2="370" y2="110" marker-end="url(#pos-arr)" />
    <rect class="d-box" x="376" y="88" width="126" height="44" rx="6" />
    <text class="d-text-hi" x="439" y="108" text-anchor="middle">Attention Scores</text>
    <text class="d-text-low" x="439" y="124" text-anchor="middle">QKᵀ / √d_k</text>
    <line class="d-line" x1="502" y1="110" x2="540" y2="110" marker-end="url(#pos-arr)" />
    <rect class="d-box" x="546" y="88" width="76" height="44" rx="6" />
    <text class="d-text-hi" x="584" y="114" text-anchor="middle">Softmax</text>
    <!-- Injection 1: Absolute -->
    <rect class="d-box-muted" x="14" y="18" width="142" height="40" rx="6" />
    <text class="d-text" x="85" y="36" text-anchor="middle">Sinusoidal / Learned</text>
    <text class="d-text-low" x="85" y="50" text-anchor="middle">x_m + p_m (once)</text>
    <line class="d-line-dashed" x1="73" y1="58" x2="73" y2="84" marker-end="url(#pos-arr)" />
    <!-- Injection 2: RoPE -->
    <rect class="d-box-accent" x="182" y="18" width="142" height="40" rx="6" />
    <text class="d-text-accent" x="253" y="36" text-anchor="middle">RoPE (Standard)</text>
    <text class="d-text-low" x="253" y="50" text-anchor="middle">rotate Q_m, K_n</text>
    <line class="d-line-accent" x1="252" y1="58" x2="252" y2="84" marker-end="url(#pos-arr)" />
    <!-- Injection 3: ALiBi / Relative Bias -->
    <rect class="d-box-alt" x="364" y="18" width="150" height="40" rx="6" />
    <text class="d-text-alt" x="439" y="36" text-anchor="middle">ALiBi / T5 Rel. Bias</text>
    <text class="d-text-low" x="439" y="50" text-anchor="middle">add -s·|m-n| to logits</text>
    <line class="d-line-alt" x1="439" y1="58" x2="439" y2="84" marker-end="url(#pos-arr)" />
    <!-- Bottom summary row -->
    <text class="d-text-low" x="85" y="166" text-anchor="middle">weak length</text>
    <text class="d-text-low" x="85" y="180" text-anchor="middle">extrapolation</text>
    <text class="d-text-accent" x="252" y="166" text-anchor="middle">relative dot product</text>
    <text class="d-text-low" x="252" y="180" text-anchor="middle">extensible via YaRN</text>
    <text class="d-text-alt" x="439" y="166" text-anchor="middle">strong extrapolation</text>
    <text class="d-text-low" x="439" y="180" text-anchor="middle">fixed distance decay</text>
  </svg>
  <figcaption>Positional schemes differ in where they enter attention: absolute embeddings modify inputs once at layer 0, RoPE rotates Q and K at every layer, and ALiBi adds a distance penalty directly to attention scores.</figcaption>
</figure>

## Sinusoidal Positional Encoding

Fixed absolute position vectors added to input embeddings using sine and cosine waves of geometrically spaced wavelengths (introduced in the original 2017 Transformer paper):

$$
\text{PE}(m, 2i) = \sin\!\left(\frac{m}{10000^{2i/d}}\right), \qquad \text{PE}(m, 2i+1) = \cos\!\left(\frac{m}{10000^{2i/d}}\right)
$$

Low dimensions oscillate rapidly (capturing fine local offsets), while high dimensions vary slowly (capturing coarse global position).

## Learned Absolute Positional Embeddings

A trainable lookup table indexed by absolute token index $0, 1, \dots, L_{\max}-1$ (used in BERT and GPT-2). Simple to implement, but the model literally has no trained vectors beyond $L_{\max}$, making length extrapolation impossible without retraining or surgery.

## Relative Positional Encodings

Schemes that parameterize attention using the relative offset $(m - n)$ between query position $m$ and key position $n$ rather than their absolute indices. Because language structure is largely shift-invariant ("the cat sat" means the same at token 5 or token 5,000), relative encodings generalize far better across lengths.

## ALiBi (Attention with Linear Biases)

Removes positional embeddings from inputs entirely and instead subtracts a fixed, head-specific linear distance penalty directly from attention logits:

$$
\text{score}(m, n) = \frac{q_m \cdot k_n}{\sqrt{d_k}} - s_h \cdot |m - n|
$$

Different heads receive geometrically spaced slopes $s_h$, making some heads strictly local and others long-range. ALiBi extrapolates remarkably well beyond training length, though its monotonic recency bias can make retrieving distant "needles" slightly harder than RoPE-based models trained at long context.

## RoPE (Rotary Positional Embeddings)

The dominant positional scheme in modern LLMs (Llama, Qwen, Gemma, DeepSeek). Instead of adding a positional vector, RoPE splits each Query and Key vector into $d_k / 2$ consecutive 2D pairs and rotates pair $i$ at token position $m$ by angle $m\theta_i$, where $\theta_i = b^{-2i/d_k}$ (commonly with base $b = 10{,}000$ or higher, e.g., $500{,}000$–$1{,}000{,}000$ for long context):

$$
R_{\theta, m} \begin{pmatrix} x_1 \\ x_2 \end{pmatrix} = \begin{pmatrix} \cos m\theta & -\sin m\theta \\ \sin m\theta & \cos m\theta \end{pmatrix} \begin{pmatrix} x_1 \\ x_2 \end{pmatrix}
$$

Because rotations are orthogonal transformations, rotating $q_m$ by $m\theta$ and $k_n$ by $n\theta$ yields an inner product that depends **strictly on their relative distance** $(m - n)$:

$$
(R_{\theta, m} q_m)^\top (R_{\theta, n} k_n) = q_m^\top R_{\theta, n - m} k_n
$$

RoPE preserves vector norms, injects zero extra parameters, and works seamlessly with FlashAttention and KV caching (keys are cached already rotated).

<figure class="diagram">
  <svg viewBox="0 0 640 236" role="img" aria-label="RoPE 2D rotation diagram showing query rotated by m theta and key rotated by n theta leaving a relative angle of (m minus n) theta" data-pagefind-ignore>
    <defs>
      <marker id="rope-arr-acc" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="var(--accent)" />
      </marker>
      <marker id="rope-arr-alt" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="var(--accent-2)" />
      </marker>
      <marker id="rope-arr-low" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="var(--text-low)" />
      </marker>
    </defs>
    <!-- Left panel: 2D plane rotation circle centered at (164, 126), radius 76 -->
    <text class="d-text-hi" x="164" y="24" text-anchor="middle">2D Subspace (x₂ᵢ, x₂ᵢ₊₁)</text>
    <circle class="d-grid" cx="164" cy="126" r="76" stroke-dasharray="4 4" />
    <!-- Axes -->
    <line class="d-axis" x1="72" y1="126" x2="256" y2="126" />
    <line class="d-axis" x1="164" y1="36" x2="164" y2="214" />
    <text class="d-text-low" x="260" y="130">x₂ᵢ</text>
    <text class="d-text-low" x="170" y="42">x₂ᵢ₊₁</text>
    <!-- Base reference vector (dashed) at 15 deg: cos15=0.966, sin15=0.259 -> (+73, -20) -->
    <line class="d-line-dashed" x1="164" y1="126" x2="233" y2="107" marker-end="url(#rope-arr-low)" />
    <text class="d-text-low" x="240" y="105">unrotated</text>
    <!-- Key k_n rotated to 42 deg: cos42=0.743, sin42=0.669 -> (+56, -51) -> (220, 75) -->
    <line class="d-line-alt" x1="164" y1="126" x2="219" y2="76" marker-end="url(#rope-arr-alt)" />
    <text class="d-text-alt" x="225" y="72">k_n (nθ)</text>
    <!-- Query q_m rotated to 118 deg: cos118=-0.469, sin118=0.883 -> (-36, -67) -> (128, 59) -->
    <line class="d-line-accent" x1="164" y1="126" x2="129" y2="61" marker-end="url(#rope-arr-acc)" />
    <text class="d-text-accent" x="118" y="54" text-anchor="end">q_m (mθ)</text>
    <!-- Relative angle arc between 42 deg and 118 deg at radius 40 -->
    <path class="d-line-accent" stroke-width="1.5" d="M 193.7,99.2 A 40,40 0 0,0 145.2,90.7" />
    <text class="d-text-hi" x="174" y="78" text-anchor="middle">(m−n)θ</text>
    <!-- Right panel: Why it works -->
    <rect class="d-box" x="314" y="42" width="308" height="162" rx="6" />
    <text class="d-text-hi" x="332" y="68">Relative Property of RoPE</text>
    <text class="d-text" x="332" y="96">1. Pair every 2 dims of Q and K</text>
    <text class="d-text-low" x="350" y="113">d_k / 2 planes at frequencies θᵢ = b^(-2i/d_k)</text>
    <text class="d-text" x="332" y="138">2. Rotate by absolute index m or n</text>
    <text class="d-text-low" x="350" y="155">norms stay intact · zero learned params</text>
    <text class="d-text-accent" x="332" y="182">3. Dot product sees only (m − n)</text>
    <text class="d-text-low" x="350" y="196">(R_m q)ᵀ (R_n k) = qᵀ R_(n−m) k</text>
  </svg>
  <figcaption>RoPE rotates 2D pairs of Q and K by position-dependent angles. Because a dot product depends only on the angle between two vectors, attention naturally becomes a function of relative distance (m − n).</figcaption>
</figure>

## NoPE (No Positional Encoding)

Omitting explicit positional encodings altogether in a causal decoder. Because the causal attention mask creates an asymmetric dependency graph (token 1 sees 1 token, token $t$ sees $t$ tokens), attention layers can implicitly infer both absolute and relative positions. Hybrid recipes (e.g., **NoPE + RoPE** interleaving, as in Llama 4's iRoPE) use NoPE on global layers for better long-range retrieval while keeping RoPE on local layers.

## Context Extension (PI, NTK Scaling, YaRN)

A RoPE model trained at length $L_{\text{train}}$ degrades sharply when prompted beyond $L_{\text{train}}$ because low-frequency dimensions encounter unseen rotation angles. Context extension methods adjust RoPE frequencies so a target length $L' = s \cdot L_{\text{train}}$ fits inside the trained angular range, followed by short long-context continued pre-training:

- **Position Interpolation (PI)** divides *all* position indices uniformly by scale $s$ ($m \mapsto m/s$). This brings long-range angles back in-distribution, but crowds high-frequency dimensions together and blurs fine local order.
- **NTK-Aware Scaling** increases the RoPE base frequency $b$ (e.g., from $10\text{K}$ to $500\text{K}+$), stretching low-frequency (long-range) waves far more than high-frequency (local) waves.
- **YaRN (Yet another RoPE extensioN)** partitions RoPE dimensions into three bands — leaving high-frequency local dimensions untouched, linearly interpolating low-frequency global dimensions, and smoothly ramping between them — alongside a small attention temperature factor to preserve entropy.

<figure class="diagram">
  <svg viewBox="0 0 640 218" role="img" aria-label="Comparison of Position Interpolation versus YaRN frequency-band scaling across RoPE dimensions" data-pagefind-ignore>
    <!-- Axis labels -->
    <text class="d-text-hi" x="320" y="24" text-anchor="middle">How Extension Methods Scale RoPE Dimensions</text>
    <text class="d-text-low" x="36" y="48">high-freq dims (local order)</text>
    <text class="d-text-low" x="604" y="48" text-anchor="end">low-freq dims (global range)</text>
    <!-- Row 1: Position Interpolation (uniform) -->
    <text class="d-text" x="36" y="84">PI (uniform ÷ s)</text>
    <rect class="d-box-alt" x="176" y="64" width="428" height="30" rx="5" />
    <text class="d-text-alt" x="390" y="83" text-anchor="middle">all dimensions compressed by 1/s (crowds local token resolution)</text>
    <!-- Row 2: YaRN (3 bands) -->
    <text class="d-text-accent" x="36" y="144">YaRN (by band)</text>
    <!-- Band 1: untouched -->
    <rect class="d-box" x="176" y="124" width="132" height="30" rx="5" />
    <text class="d-text-hi" x="242" y="143" text-anchor="middle">no scaling (1×)</text>
    <!-- Band 2: smooth ramp -->
    <rect class="d-box-alt" x="314" y="124" width="128" height="30" rx="5" />
    <text class="d-text-alt" x="378" y="143" text-anchor="middle">smooth ramp</text>
    <!-- Band 3: full interpolation -->
    <rect class="d-box-accent" x="448" y="124" width="156" height="30" rx="5" />
    <text class="d-text-accent" x="526" y="143" text-anchor="middle">interpolate (÷ s)</text>
    <!-- Bottom annotations under YaRN bands -->
    <text class="d-text-low" x="242" y="174" text-anchor="middle">preserves exact</text>
    <text class="d-text-low" x="242" y="188" text-anchor="middle">local syntax</text>
    <text class="d-text-low" x="378" y="174" text-anchor="middle">blends transition</text>
    <text class="d-text-low" x="378" y="188" text-anchor="middle">smoothly</text>
    <text class="d-text-low" x="526" y="174" text-anchor="middle">keeps long-range angles</text>
    <text class="d-text-low" x="526" y="188" text-anchor="middle">inside trained bounds</text>
    <!-- Wavelength arrow -->
    <line class="d-axis" x1="176" y1="206" x2="604" y2="206" />
    <text class="d-text-low" x="390" y="202" text-anchor="middle">RoPE wavelength λᵢ increases →</text>
  </svg>
  <figcaption>Uniform Position Interpolation compresses every RoPE frequency equally, hurting fine local precision. YaRN selectively interpolates only low-frequency global dimensions while leaving high-frequency local dimensions intact.</figcaption>
</figure>
