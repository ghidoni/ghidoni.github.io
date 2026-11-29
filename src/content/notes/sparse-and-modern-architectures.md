---
title: 'Sparse & Modern Architectures'
summary: 'Architectural evolutions beyond standard dense transformers: MoE, state space models, diffusion LMs, and multimodal backbones.'
tags: ['architecture', 'transformers']
created: 2026-11-28
updated: 2026-11-28
order: 60
draft: false
---

As frontier models scaled past tens of billions of parameters, activating every single weight for every token became prohibitively expensive. Modern architectures decouple model capacity from per-token compute — or replace quadratic attention altogether for linear-time sequence modeling.

## Dense Model

A standard architecture where **100% of parameters** are activated on every forward pass for every token. Dense models are simple to train and serve (high arithmetic intensity, no routing overhead), but training and inference FLOPs scale linearly with total parameter count.

## Mixture of Experts (MoE)

Replaces the single dense FFN in each transformer block with $E$ parallel "expert" FFNs (from $8$ up to $256+$) paired with a lightweight learned **router** $g(x) = \text{softmax}(x W_r)$ that selects only the top-$k$ experts (commonly $k = 2$ to $8$) per token:

$$
y = \sum_{i \in \text{Top-}k(g(x))} g_i(x)\, \text{FFN}_i(x)
$$

This decouples **total parameter count** (which governs stored world knowledge and VRAM capacity) from **active parameters per token** (which governs FLOPs and latency). For example, a 600B-total / 37B-active MoE model costs roughly the FLOPs of a 37B dense model per token while retaining much of the capacity of a far larger model. The main trade-off is memory: all experts must still reside in VRAM, and multi-GPU serving requires all-to-all token routing.

## Router & Load Balancing

Left unconstrained, an MoE router suffers from **routing collapse** — a rich-get-richer feedback loop where a handful of experts receive most tokens, train faster, and starve the remaining experts while creating severe GPU stragglers.

Classically, this is mitigated by an **auxiliary load-balancing loss** penalizing uneven token counts per expert. Newer architectures (notably DeepSeek-V3) use **auxiliary-loss-free balancing**: dynamically nudging a per-expert bias term in the routing score (up for underloaded experts, down for overloaded ones) without polluting the main language-modeling gradient.

## Fine-Grained & Shared Experts

Modern MoE designs improve specialization over coarse 8-expert layouts with two refinements:

- **Fine-grained experts** split the same total FFN budget into many smaller experts (e.g., 64–256 small experts with top-6 or top-8 active), multiplying the number of possible expert combinations per token.
- **Shared experts** keep 1–2 experts always active for every token so universal linguistic patterns (syntax, punctuation, common reasoning) live in one place instead of being redundantly duplicated across routed experts.

<figure class="diagram">
  <svg viewBox="0 0 640 246" role="img" aria-label="Mixture of Experts block showing token routing to top-k sparse experts plus an always-active shared expert" data-pagefind-ignore>
    <defs>
      <marker id="moe-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="var(--text-mid)" />
      </marker>
      <marker id="moe-arr-acc" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="var(--accent)" />
      </marker>
      <marker id="moe-arr-alt" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="var(--accent-2)" />
      </marker>
    </defs>
    <!-- Input token x -->
    <rect class="d-box" x="16" y="102" width="68" height="44" rx="6" />
    <text class="d-text-hi" x="50" y="122" text-anchor="middle">Token</text>
    <text class="d-text-low" x="50" y="138" text-anchor="middle">x_t</text>
    <!-- Split to Router and Shared Expert -->
    <line class="d-line" x1="84" y1="124" x2="112" y2="124" />
    <circle cx="112" cy="124" r="3" fill="var(--text-mid)" />
    <path class="d-line" d="M 112,124 L 112,92 L 136,92" marker-end="url(#moe-arr)" />
    <path class="d-line-alt" d="M 112,124 L 112,202 L 268,202" marker-end="url(#moe-arr-alt)" />
    <!-- Router box -->
    <rect class="d-box-accent" x="142" y="64" width="96" height="56" rx="6" />
    <text class="d-text-accent" x="190" y="88" text-anchor="middle">Router</text>
    <text class="d-text-low" x="190" y="106" text-anchor="middle">top-k = 2</text>
    <!-- Routed experts (4 boxes, 2 active, 2 idle) -->
    <!-- E1 active -->
    <path class="d-line-accent" d="M 238,80 L 268,36" marker-end="url(#moe-arr-acc)" />
    <rect class="d-box-accent" x="274" y="18" width="144" height="32" rx="5" />
    <text class="d-text-accent" x="346" y="38" text-anchor="middle">Expert 1 (active)</text>
    <!-- E2 inactive -->
    <path class="d-line-dashed" d="M 238,88 L 268,74" />
    <rect class="d-box-muted" x="274" y="58" width="144" height="32" rx="5" />
    <text class="d-text-low" x="346" y="78" text-anchor="middle">Expert 2 (idle)</text>
    <!-- E3 active -->
    <path class="d-line-accent" d="M 238,98 L 268,114" marker-end="url(#moe-arr-acc)" />
    <rect class="d-box-accent" x="274" y="98" width="144" height="32" rx="5" />
    <text class="d-text-accent" x="346" y="118" text-anchor="middle">Expert 3 (active)</text>
    <!-- E4 inactive -->
    <path class="d-line-dashed" d="M 238,108 L 268,154" />
    <rect class="d-box-muted" x="274" y="138" width="144" height="32" rx="5" />
    <text class="d-text-low" x="346" y="158" text-anchor="middle">Expert N (idle)</text>
    <!-- Shared Expert -->
    <rect class="d-box-alt" x="274" y="186" width="144" height="32" rx="5" />
    <text class="d-text-alt" x="346" y="206" text-anchor="middle">Shared Expert (all)</text>
    <!-- Weighted sum node -->
    <path class="d-line-accent" d="M 418,34 L 468,34 L 494,106" marker-end="url(#moe-arr-acc)" />
    <path class="d-line-accent" d="M 418,114 L 478,120" marker-end="url(#moe-arr-acc)" />
    <path class="d-line-alt" d="M 418,202 L 468,202 L 494,142" marker-end="url(#moe-arr-alt)" />
    <text class="d-text-low" x="454" y="27">g₁</text>
    <text class="d-text-low" x="454" y="109">g₃</text>
    <circle class="d-box-accent" cx="502" cy="124" r="18" />
    <text class="d-text-accent" x="502" y="129" text-anchor="middle" style="font-size: 15px;">Σ</text>
    <!-- Output -->
    <line class="d-line" x1="520" y1="124" x2="548" y2="124" marker-end="url(#moe-arr)" />
    <rect class="d-box" x="554" y="102" width="70" height="44" rx="6" />
    <text class="d-text-hi" x="589" y="122" text-anchor="middle">Out</text>
    <text class="d-text-low" x="589" y="138" text-anchor="middle">y_t</text>
    <!-- Bottom caption line inside SVG -->
    <text class="d-text-low" x="320" y="238" text-anchor="middle">total params = capacity (VRAM) · active params = compute per token (FLOPs)</text>
  </svg>
  <figcaption>For each token, the router activates only top-k routed experts (weighted by gating scores gᵢ) and sums them with an always-on shared expert, keeping per-token FLOPs low while scaling total capacity.</figcaption>
</figure>

## State Space Models (SSM / Mamba)

Sequence architectures derived from continuous-time linear dynamical systems discretized into a recurrence:

$$
h_t = \bar{A}_t h_{t-1} + \bar{B}_t x_t, \qquad y_t = C_t h_t
$$

In **Mamba** (selective SSM), the transition matrices $(\bar{A}_t, \bar{B}_t, C_t)$ depend on the input token $x_t$, allowing the model to selectively remember or forget information into a **fixed-size recurrent state** $h_t$. This gives $O(N)$ parallelizable training (via hardware-aware parallel scans) and $O(1)$ constant memory and compute per decode token — though pure SSMs struggle slightly on exact associative recall ("copy this 10-digit code from 50K tokens ago"), motivating hybrid SSM + attention models.

<figure class="diagram">
  <svg viewBox="0 0 640 198" role="img" aria-label="Comparison of growing KV cache memory in transformers versus fixed-size recurrent state in State Space Models" data-pagefind-ignore>
    <defs>
      <marker id="ssm-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="var(--text-mid)" />
      </marker>
    </defs>
    <!-- Left panel: Transformer -->
    <text class="d-text-hi" x="155" y="24" text-anchor="middle">Transformer Attention</text>
    <text class="d-text-low" x="155" y="40" text-anchor="middle">state grows O(N) with history</text>
    <g transform="translate(32,62)">
      <rect class="d-cell-hi" x="0" y="0" width="28" height="36" rx="3" /><text class="d-text-accent" x="14" y="22" text-anchor="middle">kv₁</text>
      <rect class="d-cell-hi" x="34" y="0" width="28" height="36" rx="3" /><text class="d-text-accent" x="48" y="22" text-anchor="middle">kv₂</text>
      <rect class="d-cell-hi" x="68" y="0" width="28" height="36" rx="3" /><text class="d-text-accent" x="82" y="22" text-anchor="middle">kv₃</text>
      <rect class="d-cell-hi" x="102" y="0" width="28" height="36" rx="3" /><text class="d-text-accent" x="116" y="22" text-anchor="middle">···</text>
      <rect class="d-cell-hi" x="136" y="0" width="32" height="36" rx="3" /><text class="d-text-accent" x="152" y="22" text-anchor="middle">kv_t</text>
      <!-- Query attending to all -->
      <rect class="d-box" x="200" y="0" width="44" height="36" rx="4" /><text class="d-text-hi" x="222" y="22" text-anchor="middle">q_t</text>
      <path class="d-line" d="M 200,18 L 172,18" marker-end="url(#ssm-arr)" />
      <path class="d-line-dashed" d="M 222,36 L 222,52 L 14,52 L 14,40" />
      <path class="d-line-dashed" d="M 82,52 L 82,40" />
      <path class="d-line-dashed" d="M 152,52 L 152,40" />
    </g>
    <text class="d-text-accent" x="155" y="146" text-anchor="middle">+ lossless recall over full history</text>
    <text class="d-text-low" x="155" y="164" text-anchor="middle">− KV cache grows linearly per token</text>
    <text class="d-text-low" x="155" y="180" text-anchor="middle">− O(N) decode scan per step</text>
    <!-- Divider -->
    <line class="d-grid" x1="320" y1="16" x2="320" y2="186" />
    <!-- Right panel: SSM / Mamba -->
    <text class="d-text-alt" x="485" y="24" text-anchor="middle">SSM / Mamba / Linear Attn</text>
    <text class="d-text-low" x="485" y="40" text-anchor="middle">compressed O(1) recurrent state</text>
    <g transform="translate(350,62)">
      <rect class="d-box" x="0" y="0" width="46" height="36" rx="4" /><text class="d-text" x="23" y="22" text-anchor="middle">x_t</text>
      <line class="d-line" x1="46" y1="18" x2="78" y2="18" marker-end="url(#ssm-arr)" />
      <rect class="d-box-alt" x="84" y="-6" width="96" height="48" rx="6" />
      <text class="d-text-alt" x="132" y="14" text-anchor="middle">State h_t</text>
      <text class="d-text-low" x="132" y="30" text-anchor="middle">fixed size</text>
      <!-- Self-loop recurrence -->
      <path class="d-line-alt" d="M 156,42 L 156,56 L 108,56 L 108,45" marker-end="url(#ssm-arr)" />
      <text class="d-text-low" x="132" y="68" text-anchor="middle">h_{t-1}</text>
      <line class="d-line" x1="180" y1="18" x2="212" y2="18" marker-end="url(#ssm-arr)" />
      <rect class="d-box" x="218" y="0" width="46" height="36" rx="4" /><text class="d-text-hi" x="241" y="22" text-anchor="middle">y_t</text>
    </g>
    <text class="d-text-alt" x="485" y="146" text-anchor="middle">+ O(1) memory &amp; decode compute</text>
    <text class="d-text-low" x="485" y="164" text-anchor="middle">− lossy fixed-capacity compression</text>
    <text class="d-text-low" x="485" y="180" text-anchor="middle">→ often paired with periodic attention</text>
  </svg>
  <figcaption>Transformers keep an explicit, lossless record of every past token in the KV cache. SSMs compress history into a fixed-size state h_t, trading exact verbatim recall for constant decode cost.</figcaption>
</figure>

## Diffusion Language Models

Non-autoregressive or block-wise generative models that produce text by starting from a sequence of `[MASK]` tokens and iteratively denoising multiple tokens in parallel over $K$ refinement steps. Because they generate many tokens per forward pass and attend bidirectionally within a block, diffusion LMs promise much higher generation throughput for code editing and structured outputs while remaining an active frontier compared to autoregressive models.

## Multimodal Transformers (VLM / Native Multimodal)

Models that process and/or emit multiple modalities — text, images, audio, and video — inside a single transformer backbone.

- **Vision-Language Models (VLMs)** typically encode an image with a Vision Transformer (ViT) into a sequence of patch embeddings, pass them through a lightweight MLP projector into the LLM's hidden dimension $d_{\text{model}}$, and interleave them directly with text tokens.
- **Native / Unified Multimodal** models train end-to-end across discrete or continuous tokens for all modalities, supporting interleaved input *and* output (e.g., generating images or speech natively alongside text).
