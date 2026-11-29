---
title: 'Attention Variants & Efficiency'
summary: 'Architectural and algorithmic variants targeting quadratic compute cost and KV-cache memory bottlenecks.'
tags: ['architecture', 'efficiency']
created: 2026-11-28
updated: 2026-11-28
order: 50
draft: false
---

Standard multi-head self-attention has two well-known scaling pain points: compute and attention-matrix size grow quadratically ($O(N^2)$) with sequence length $N$, and during autoregressive decoding the KV cache grows linearly with both sequence length and batch size until memory bandwidth becomes the bottleneck. The variants below tackle one or both bottlenecks.

## Multi-Query Attention (MQA)

Shares a **single** Key head and a **single** Value head across all $H$ Query heads ($n_{\text{kv}} = 1$). This shrinks KV cache size and memory bandwidth by a factor of $H$ (e.g., $32\times$–$64\times$), dramatically speeding up long-context decoding, at the cost of a small quality drop and occasional training instability compared to full MHA.

## Grouped-Query Attention (GQA)

The practical middle ground between MHA ($n_{\text{kv}} = H$) and MQA ($n_{\text{kv}} = 1$): Query heads are partitioned into $G$ groups (commonly $4$ or $8$ query heads per group), and each group shares one Key and Value head. GQA retains nearly all of MHA's modeling quality while slashing KV cache size by $4\times$–$8\times$, making it the default in Llama, Qwen, Mistral, and Gemma.

## Multi-Head Latent Attention (MLA)

Instead of caching full per-head Key and Value vectors, MLA (introduced in DeepSeek-V2/V3) projects each token's hidden state into a **single compact low-rank latent vector** $c_t^{KV} \in \mathbb{R}^{d_c}$ (where $d_c \ll n_{\text{heads}} \cdot d_{\text{head}}$) and caches only $c_t^{KV}$ (plus a small decoupled RoPE key).

At inference time, the up-projection matrices $W^{UK}$ and $W^{UV}$ can be algebraically absorbed into the query and output projections ($W^Q$ and $W^O$), avoiding materializing full Keys and Values altogether. The result is MHA-level expressivity with a KV cache even smaller than aggressive GQA.

<figure class="diagram">
  <svg viewBox="0 0 640 256" role="img" aria-label="Comparison of MHA, GQA, MQA, and MLA showing query-to-KV head sharing and KV cache size" data-pagefind-ignore>
    <!-- Column dividers -->
    <line class="d-grid" x1="160" y1="16" x2="160" y2="244" />
    <line class="d-grid" x1="320" y1="16" x2="320" y2="244" />
    <line class="d-grid" x1="480" y1="16" x2="480" y2="244" />
    <!-- Panel 1: MHA -->
    <text class="d-text-hi" x="80" y="26" text-anchor="middle">MHA</text>
    <text class="d-text-low" x="80" y="42" text-anchor="middle">1 KV per Q head</text>
    <!-- 4 Q heads -->
    <g transform="translate(24,58)">
      <rect class="d-box" x="0" y="0" width="24" height="22" rx="3" /><text class="d-text-low" x="12" y="15" text-anchor="middle">Q₁</text>
      <rect class="d-box" x="29" y="0" width="24" height="22" rx="3" /><text class="d-text-low" x="41" y="15" text-anchor="middle">Q₂</text>
      <rect class="d-box" x="58" y="0" width="24" height="22" rx="3" /><text class="d-text-low" x="70" y="15" text-anchor="middle">Q₃</text>
      <rect class="d-box" x="87" y="0" width="24" height="22" rx="3" /><text class="d-text-low" x="99" y="15" text-anchor="middle">Q₄</text>
      <!-- Connectors -->
      <line class="d-line" x1="12" y1="22" x2="12" y2="56" />
      <line class="d-line" x1="41" y1="22" x2="41" y2="56" />
      <line class="d-line" x1="70" y1="22" x2="70" y2="56" />
      <line class="d-line" x1="99" y1="22" x2="99" y2="56" />
      <!-- 4 KV pairs -->
      <rect class="d-box-accent" x="0" y="56" width="24" height="36" rx="3" /><text class="d-text-accent" x="12" y="78" text-anchor="middle">KV</text>
      <rect class="d-box-accent" x="29" y="56" width="24" height="36" rx="3" /><text class="d-text-accent" x="41" y="78" text-anchor="middle">KV</text>
      <rect class="d-box-accent" x="58" y="56" width="24" height="36" rx="3" /><text class="d-text-accent" x="70" y="78" text-anchor="middle">KV</text>
      <rect class="d-box-accent" x="87" y="56" width="24" height="36" rx="3" /><text class="d-text-accent" x="99" y="78" text-anchor="middle">KV</text>
    </g>
    <text class="d-text-low" x="80" y="182" text-anchor="middle">KV cache: 100%</text>
    <rect class="d-box-accent" x="24" y="194" width="112" height="10" rx="2" />
    <text class="d-text-low" x="80" y="226" text-anchor="middle">highest quality</text>
    <text class="d-text-low" x="80" y="240" text-anchor="middle">heaviest memory</text>
    <!-- Panel 2: GQA -->
    <text class="d-text-hi" x="240" y="26" text-anchor="middle">GQA</text>
    <text class="d-text-low" x="240" y="42" text-anchor="middle">grouped KV heads</text>
    <g transform="translate(184,58)">
      <rect class="d-box" x="0" y="0" width="24" height="22" rx="3" /><text class="d-text-low" x="12" y="15" text-anchor="middle">Q₁</text>
      <rect class="d-box" x="29" y="0" width="24" height="22" rx="3" /><text class="d-text-low" x="41" y="15" text-anchor="middle">Q₂</text>
      <rect class="d-box" x="58" y="0" width="24" height="22" rx="3" /><text class="d-text-low" x="70" y="15" text-anchor="middle">Q₃</text>
      <rect class="d-box" x="87" y="0" width="24" height="22" rx="3" /><text class="d-text-low" x="99" y="15" text-anchor="middle">Q₄</text>
      <line class="d-line" x1="12" y1="22" x2="26" y2="56" />
      <line class="d-line" x1="41" y1="22" x2="26" y2="56" />
      <line class="d-line" x1="70" y1="22" x2="84" y2="56" />
      <line class="d-line" x1="99" y1="22" x2="84" y2="56" />
      <rect class="d-box-accent" x="12" y="56" width="28" height="36" rx="3" /><text class="d-text-accent" x="26" y="78" text-anchor="middle">KV</text>
      <rect class="d-box-accent" x="70" y="56" width="28" height="36" rx="3" /><text class="d-text-accent" x="84" y="78" text-anchor="middle">KV</text>
    </g>
    <text class="d-text-low" x="240" y="182" text-anchor="middle">KV cache: ~12–25%</text>
    <rect class="d-box-muted" x="184" y="194" width="112" height="10" rx="2" />
    <rect class="d-box-accent" x="184" y="194" width="32" height="10" rx="2" />
    <text class="d-text-accent" x="240" y="226" text-anchor="middle">modern default</text>
    <text class="d-text-low" x="240" y="240" text-anchor="middle">Llama · Qwen · Gemma</text>
    <!-- Panel 3: MQA -->
    <text class="d-text-hi" x="400" y="26" text-anchor="middle">MQA</text>
    <text class="d-text-low" x="400" y="42" text-anchor="middle">1 shared KV head</text>
    <g transform="translate(344,58)">
      <rect class="d-box" x="0" y="0" width="24" height="22" rx="3" /><text class="d-text-low" x="12" y="15" text-anchor="middle">Q₁</text>
      <rect class="d-box" x="29" y="0" width="24" height="22" rx="3" /><text class="d-text-low" x="41" y="15" text-anchor="middle">Q₂</text>
      <rect class="d-box" x="58" y="0" width="24" height="22" rx="3" /><text class="d-text-low" x="70" y="15" text-anchor="middle">Q₃</text>
      <rect class="d-box" x="87" y="0" width="24" height="22" rx="3" /><text class="d-text-low" x="99" y="15" text-anchor="middle">Q₄</text>
      <line class="d-line" x1="12" y1="22" x2="55" y2="56" />
      <line class="d-line" x1="41" y1="22" x2="55" y2="56" />
      <line class="d-line" x1="70" y1="22" x2="55" y2="56" />
      <line class="d-line" x1="99" y1="22" x2="55" y2="56" />
      <rect class="d-box-accent" x="41" y="56" width="28" height="36" rx="3" /><text class="d-text-accent" x="55" y="78" text-anchor="middle">KV</text>
    </g>
    <text class="d-text-low" x="400" y="182" text-anchor="middle">KV cache: 1/H</text>
    <rect class="d-box-muted" x="344" y="194" width="112" height="10" rx="2" />
    <rect class="d-box-accent" x="344" y="194" width="14" height="10" rx="2" />
    <text class="d-text-low" x="400" y="226" text-anchor="middle">minimal cache</text>
    <text class="d-text-low" x="400" y="240" text-anchor="middle">slight quality drop</text>
    <!-- Panel 4: MLA -->
    <text class="d-text-alt" x="560" y="26" text-anchor="middle">MLA</text>
    <text class="d-text-low" x="560" y="42" text-anchor="middle">low-rank latent KV</text>
    <g transform="translate(504,58)">
      <rect class="d-box" x="0" y="0" width="24" height="22" rx="3" /><text class="d-text-low" x="12" y="15" text-anchor="middle">Q₁</text>
      <rect class="d-box" x="29" y="0" width="24" height="22" rx="3" /><text class="d-text-low" x="41" y="15" text-anchor="middle">Q₂</text>
      <rect class="d-box" x="58" y="0" width="24" height="22" rx="3" /><text class="d-text-low" x="70" y="15" text-anchor="middle">Q₃</text>
      <rect class="d-box" x="87" y="0" width="24" height="22" rx="3" /><text class="d-text-low" x="99" y="15" text-anchor="middle">Q₄</text>
      <!-- Up-projection layer -->
      <rect class="d-box-muted" x="8" y="34" width="94" height="18" rx="3" /><text class="d-text-low" x="55" y="47" text-anchor="middle">W_UK, W_UV</text>
      <line class="d-line-alt" x1="55" y1="52" x2="55" y2="66" />
      <!-- Compressed latent c_KV -->
      <rect class="d-box-alt" x="22" y="66" width="66" height="26" rx="4" /><text class="d-text-alt" x="55" y="83" text-anchor="middle">c_KV</text>
    </g>
    <text class="d-text-low" x="560" y="182" text-anchor="middle">KV cache: ~5–10%</text>
    <rect class="d-box-muted" x="504" y="194" width="112" height="10" rx="2" />
    <rect class="d-box-alt" x="504" y="194" width="12" height="10" rx="2" />
    <text class="d-text-alt" x="560" y="226" text-anchor="middle">MHA expressivity</text>
    <text class="d-text-low" x="560" y="240" text-anchor="middle">DeepSeek-V2/V3</text>
  </svg>
  <figcaption>Colored boxes indicate what must be stored per token in the KV cache. GQA shares KV heads across query groups; MLA compresses all keys and values into a single compact latent vector c_KV.</figcaption>
</figure>

## Sliding Window Attention (Local Attention)

Restricts each token $t$ to attend only to the most recent $W$ tokens ($t - W + 1 \dots t$), capping attention compute to $O(N \cdot W)$ and KV cache memory to a rolling buffer of fixed size $W$. Stacking $L$ sliding-window layers still yields a theoretical receptive field of $L \times W$ tokens, though information must hop across layers rather than travelling in a single step.

## Hybrid Attention (Local + Global / Attention + SSM)

Interleaving cheap local sliding-window or linear-time (SSM/linear-attention) layers with periodic full global attention layers (e.g., 3–5 local layers per 1 global layer, as in Gemma 2/3, Llama 4, and Jamba). Local layers handle short-range syntax cheaply while global layers act as long-range memory highways for needle retrieval.

## Sparse Attention

Computing attention over only a structured or dynamically selected subset of token pairs instead of the dense $N \times N$ matrix — for instance combining local windows, initial "attention sink" tokens, and block-level top-$k$ retrieval (e.g., Native Sparse Attention / DeepSeek Sparse Attention) so long-context prefill and decode scale sub-quadratically without sacrificing global recall.

<figure class="diagram">
  <svg viewBox="0 0 640 206" role="img" aria-label="Comparison of Full Causal, Sliding Window, Sink plus Window, and Block-Sparse 2D attention mask patterns" data-pagefind-ignore>
    <!-- 4 panels of 6x6 grids (cell 16x16 = 96x96) at y=46 -->
    <!-- Panel 1: Full Causal at x=32 -->
    <text class="d-text-hi" x="80" y="26" text-anchor="middle">Full Causal</text>
    <text class="d-text-low" x="80" y="40" text-anchor="middle">O(N²)</text>
    <g transform="translate(32,50)">
      <rect class="d-box-muted" x="0" y="0" width="96" height="96" rx="3" />
      <!-- Lower triangle filled -->
      <rect class="d-cell-hi" x="1" y="1" width="14" height="14" rx="1.5" />
      <rect class="d-cell-hi" x="1" y="17" width="14" height="14" rx="1.5" /><rect class="d-cell-hi" x="17" y="17" width="14" height="14" rx="1.5" />
      <rect class="d-cell-hi" x="1" y="33" width="14" height="14" rx="1.5" /><rect class="d-cell-hi" x="17" y="33" width="14" height="14" rx="1.5" /><rect class="d-cell-hi" x="33" y="33" width="14" height="14" rx="1.5" />
      <rect class="d-cell-hi" x="1" y="49" width="14" height="14" rx="1.5" /><rect class="d-cell-hi" x="17" y="49" width="14" height="14" rx="1.5" /><rect class="d-cell-hi" x="33" y="49" width="14" height="14" rx="1.5" /><rect class="d-cell-hi" x="49" y="49" width="14" height="14" rx="1.5" />
      <rect class="d-cell-hi" x="1" y="65" width="14" height="14" rx="1.5" /><rect class="d-cell-hi" x="17" y="65" width="14" height="14" rx="1.5" /><rect class="d-cell-hi" x="33" y="65" width="14" height="14" rx="1.5" /><rect class="d-cell-hi" x="49" y="65" width="14" height="14" rx="1.5" /><rect class="d-cell-hi" x="65" y="65" width="14" height="14" rx="1.5" />
      <rect class="d-cell-hi" x="1" y="81" width="14" height="14" rx="1.5" /><rect class="d-cell-hi" x="17" y="81" width="14" height="14" rx="1.5" /><rect class="d-cell-hi" x="33" y="81" width="14" height="14" rx="1.5" /><rect class="d-cell-hi" x="49" y="81" width="14" height="14" rx="1.5" /><rect class="d-cell-hi" x="65" y="81" width="14" height="14" rx="1.5" /><rect class="d-cell-hi" x="81" y="81" width="14" height="14" rx="1.5" />
    </g>
    <text class="d-text-low" x="80" y="168" text-anchor="middle">every token sees</text>
    <text class="d-text-low" x="80" y="182" text-anchor="middle">all past tokens</text>
    <!-- Panel 2: Sliding Window (W=3) at x=192 -->
    <text class="d-text-hi" x="240" y="26" text-anchor="middle">Sliding Window</text>
    <text class="d-text-low" x="240" y="40" text-anchor="middle">O(N · W)</text>
    <g transform="translate(192,50)">
      <rect class="d-box-muted" x="0" y="0" width="96" height="96" rx="3" />
      <rect class="d-cell-hi" x="1" y="1" width="14" height="14" rx="1.5" />
      <rect class="d-cell-hi" x="1" y="17" width="14" height="14" rx="1.5" /><rect class="d-cell-hi" x="17" y="17" width="14" height="14" rx="1.5" />
      <rect class="d-cell-hi" x="1" y="33" width="14" height="14" rx="1.5" /><rect class="d-cell-hi" x="17" y="33" width="14" height="14" rx="1.5" /><rect class="d-cell-hi" x="33" y="33" width="14" height="14" rx="1.5" />
      <rect class="d-cell-hi" x="17" y="49" width="14" height="14" rx="1.5" /><rect class="d-cell-hi" x="33" y="49" width="14" height="14" rx="1.5" /><rect class="d-cell-hi" x="49" y="49" width="14" height="14" rx="1.5" />
      <rect class="d-cell-hi" x="33" y="65" width="14" height="14" rx="1.5" /><rect class="d-cell-hi" x="49" y="65" width="14" height="14" rx="1.5" /><rect class="d-cell-hi" x="65" y="65" width="14" height="14" rx="1.5" />
      <rect class="d-cell-hi" x="49" y="81" width="14" height="14" rx="1.5" /><rect class="d-cell-hi" x="65" y="81" width="14" height="14" rx="1.5" /><rect class="d-cell-hi" x="81" y="81" width="14" height="14" rx="1.5" />
    </g>
    <text class="d-text-low" x="240" y="168" text-anchor="middle">bounded band W</text>
    <text class="d-text-low" x="240" y="182" text-anchor="middle">rolling KV buffer</text>
    <!-- Panel 3: Sink + Window at x=352 -->
    <text class="d-text-hi" x="400" y="26" text-anchor="middle">Sink + Window</text>
    <text class="d-text-low" x="400" y="40" text-anchor="middle">streaming</text>
    <g transform="translate(352,50)">
      <rect class="d-box-muted" x="0" y="0" width="96" height="96" rx="3" />
      <!-- Col 0 always on (alt) -->
      <rect class="d-cell-alt" x="1" y="1" width="14" height="14" rx="1.5" />
      <rect class="d-cell-alt" x="1" y="17" width="14" height="14" rx="1.5" /><rect class="d-cell-hi" x="17" y="17" width="14" height="14" rx="1.5" />
      <rect class="d-cell-alt" x="1" y="33" width="14" height="14" rx="1.5" /><rect class="d-cell-hi" x="17" y="33" width="14" height="14" rx="1.5" /><rect class="d-cell-hi" x="33" y="33" width="14" height="14" rx="1.5" />
      <rect class="d-cell-alt" x="1" y="49" width="14" height="14" rx="1.5" /><rect class="d-cell-hi" x="33" y="49" width="14" height="14" rx="1.5" /><rect class="d-cell-hi" x="49" y="49" width="14" height="14" rx="1.5" />
      <rect class="d-cell-alt" x="1" y="65" width="14" height="14" rx="1.5" /><rect class="d-cell-hi" x="49" y="65" width="14" height="14" rx="1.5" /><rect class="d-cell-hi" x="65" y="65" width="14" height="14" rx="1.5" />
      <rect class="d-cell-alt" x="1" y="81" width="14" height="14" rx="1.5" /><rect class="d-cell-hi" x="65" y="81" width="14" height="14" rx="1.5" /><rect class="d-cell-hi" x="81" y="81" width="14" height="14" rx="1.5" />
    </g>
    <text class="d-text-low" x="400" y="168" text-anchor="middle">keeps initial</text>
    <text class="d-text-alt" x="400" y="182" text-anchor="middle">sink tokens + local</text>
    <!-- Panel 4: Dynamic Block-Sparse at x=512 -->
    <text class="d-text-hi" x="560" y="26" text-anchor="middle">Block-Sparse</text>
    <text class="d-text-low" x="560" y="40" text-anchor="middle">local + top-k</text>
    <g transform="translate(512,50)">
      <rect class="d-box-muted" x="0" y="0" width="96" height="96" rx="3" />
      <!-- Diagonal 2x2 blocks -->
      <rect class="d-cell-hi" x="1" y="1" width="14" height="14" rx="1.5" />
      <rect class="d-cell-hi" x="1" y="17" width="14" height="14" rx="1.5" /><rect class="d-cell-hi" x="17" y="17" width="14" height="14" rx="1.5" />
      <rect class="d-cell-hi" x="33" y="33" width="14" height="14" rx="1.5" />
      <rect class="d-cell-hi" x="33" y="49" width="14" height="14" rx="1.5" /><rect class="d-cell-hi" x="49" y="49" width="14" height="14" rx="1.5" />
      <rect class="d-cell-hi" x="65" y="65" width="14" height="14" rx="1.5" />
      <rect class="d-cell-hi" x="65" y="81" width="14" height="14" rx="1.5" /><rect class="d-cell-hi" x="81" y="81" width="14" height="14" rx="1.5" />
      <!-- Dynamically selected distant blocks (alt) -->
      <rect class="d-cell-alt" x="1" y="49" width="14" height="14" rx="1.5" /><rect class="d-cell-alt" x="17" y="49" width="14" height="14" rx="1.5" />
      <rect class="d-cell-alt" x="1" y="81" width="14" height="14" rx="1.5" /><rect class="d-cell-alt" x="17" y="81" width="14" height="14" rx="1.5" />
    </g>
    <text class="d-text-low" x="560" y="168" text-anchor="middle">local band + selected</text>
    <text class="d-text-alt" x="560" y="182" text-anchor="middle">distant KV blocks</text>
  </svg>
  <figcaption>Sparse attention patterns trade dense all-to-all visibility for linear or sub-quadratic cost while preserving local structure and key global dependencies.</figcaption>
</figure>

## Linear Attention

Reformulates attention using a kernel feature map $\phi$ or recurrent state update to swap the multiplication order from $(QK^\top)V$ ($O(N^2 d)$) to $Q(K^\top V)$ ($O(N d^2)$). Because $S_t = S_{t-1} + \phi(k_t)v_t^\top$ has fixed size $d \times d$, decoding takes constant $O(1)$ memory and compute per step. Modern gated variants (Gated DeltaNet, GLA, RetNet) add data-dependent decay gates to avoid overwriting the finite state.

## FlashAttention (v1, v2, v3)

An **IO-aware exact** attention algorithm — it computes the mathematically identical output to standard attention without any approximation, yet runs $2\times$–$4\times$ faster and uses $O(N)$ instead of $O(N^2)$ HBM memory.

Standard attention is bottlenecked by memory traffic, not FLOPs: it writes the huge $N \times N$ score matrix $S = QK^\top$ to slow HBM, reads it back for softmax, writes $P$ to HBM, and reads it back again to multiply by $V$. FlashAttention instead **tiles** $Q$, $K$, and $V$ into small blocks that fit inside ultra-fast on-chip GPU **SRAM**, fuses $QK^\top$, masking, **online softmax** (updating running row maxima and normalizers block-by-block), and $PV$ in a single kernel, and writes only the final output $O$ back to HBM. FlashAttention-2 improved warp parallelism; FlashAttention-3 exploits Hopper's asynchronous TMA and FP8 tensor cores.

<figure class="diagram">
  <svg viewBox="0 0 640 242" role="img" aria-label="FlashAttention GPU memory hierarchy showing HBM to SRAM tiling versus standard attention HBM traffic" data-pagefind-ignore>
    <defs>
      <marker id="fa-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="var(--text-mid)" />
      </marker>
      <marker id="fa-arr-acc" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="var(--accent)" />
      </marker>
    </defs>
    <!-- Left panel: Standard Attention -->
    <text class="d-text-hi" x="150" y="24" text-anchor="middle">Standard Attention</text>
    <text class="d-text-low" x="150" y="40" text-anchor="middle">materializes N × N in slow HBM</text>
    <!-- HBM box -->
    <rect class="d-box-muted" x="20" y="54" width="260" height="148" rx="6" />
    <text class="d-text-low" x="32" y="72">HBM (large, slower)</text>
    <rect class="d-box" x="32" y="82" width="60" height="30" rx="4" /><text class="d-text" x="62" y="101" text-anchor="middle">Q, K, V</text>
    <line class="d-line" x1="92" y1="97" x2="112" y2="97" marker-end="url(#fa-arr)" />
    <rect class="d-box-alt" x="118" y="78" width="148" height="40" rx="4" />
    <text class="d-text-alt" x="192" y="96" text-anchor="middle">S, P matrices (N × N)</text>
    <text class="d-text-low" x="192" y="111" text-anchor="middle">written &amp; re-read!</text>
    <line class="d-line" x1="192" y1="118" x2="192" y2="148" marker-end="url(#fa-arr)" />
    <rect class="d-box" x="140" y="154" width="104" height="32" rx="4" /><text class="d-text" x="192" y="174" text-anchor="middle">Output O</text>
    <text class="d-text-alt" x="150" y="226" text-anchor="middle">O(N²) HBM reads &amp; writes</text>
    <!-- Divider -->
    <line class="d-grid" x1="306" y1="16" x2="306" y2="232" />
    <!-- Right panel: FlashAttention -->
    <text class="d-text-accent" x="476" y="24" text-anchor="middle">FlashAttention (Exact)</text>
    <text class="d-text-low" x="476" y="40" text-anchor="middle">fused tiling + online softmax in SRAM</text>
    <!-- HBM strip on left of right panel -->
    <rect class="d-box-muted" x="328" y="54" width="96" height="148" rx="6" />
    <text class="d-text-low" x="376" y="72" text-anchor="middle">HBM</text>
    <rect class="d-box" x="342" y="84" width="68" height="34" rx="4" /><text class="d-text" x="376" y="105" text-anchor="middle">Q, K, V</text>
    <rect class="d-box-accent" x="342" y="152" width="68" height="34" rx="4" /><text class="d-text-accent" x="376" y="173" text-anchor="middle">Out O</text>
    <!-- Arrows HBM <-> SRAM -->
    <line class="d-line-accent" x1="410" y1="101" x2="454" y2="101" marker-end="url(#fa-arr-acc)" />
    <text class="d-text-low" x="434" y="93" text-anchor="middle">tiles</text>
    <line class="d-line-accent" x1="458" y1="169" x2="416" y2="169" marker-end="url(#fa-arr-acc)" />
    <text class="d-text-low" x="436" y="161" text-anchor="middle">final</text>
    <!-- SRAM box -->
    <rect class="d-box-accent" x="460" y="54" width="164" height="148" rx="6" />
    <text class="d-text-accent" x="542" y="74" text-anchor="middle">On-Chip SRAM (~10× faster)</text>
    <rect class="d-box" x="476" y="88" width="132" height="28" rx="4" /><text class="d-text-hi" x="542" y="106" text-anchor="middle">Qᵢ · Kⱼᵀ block</text>
    <rect class="d-box" x="476" y="124" width="132" height="28" rx="4" /><text class="d-text-hi" x="542" y="142" text-anchor="middle">online softmax</text>
    <rect class="d-box" x="476" y="160" width="132" height="28" rx="4" /><text class="d-text-hi" x="542" y="178" text-anchor="middle">accumulate Oᵢ</text>
    <text class="d-text-accent" x="476" y="226" text-anchor="middle">never writes N × N to HBM · O(N) memory</text>
  </svg>
  <figcaption>FlashAttention keeps intermediate attention scores strictly inside fast on-chip SRAM by tiling Q, K, and V and updating softmax statistics online — dramatically cutting HBM traffic while staying 100% exact.</figcaption>
</figure>

## Ring Attention

Extends exact attention to million-token sequences that cannot fit on a single GPU. The sequence is split into chunks across $P$ GPUs arranged in a logical ring: each GPU holds its local query block $Q_i$ and asynchronously sends/receives Key-Value blocks $(K_j, V_j)$ to its neighbor while computing local FlashAttention on the current block. When sequences are long enough, communication is completely hidden behind compute.

<figure class="diagram">
  <svg viewBox="0 0 640 202" role="img" aria-label="Ring Attention across 4 GPUs circulating KV blocks while keeping Q blocks local" data-pagefind-ignore>
    <defs>
      <marker id="ring-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="var(--accent)" />
      </marker>
    </defs>
    <!-- 4 GPU nodes in a horizontal ring -->
    <rect class="d-box" x="28" y="48" width="116" height="68" rx="6" />
    <text class="d-text-hi" x="86" y="70" text-anchor="middle">GPU 0</text>
    <text class="d-text-low" x="86" y="88" text-anchor="middle">local: Q₀</text>
    <text class="d-text-accent" x="86" y="104" text-anchor="middle">recv: KV₃</text>
    <rect class="d-box" x="184" y="48" width="116" height="68" rx="6" />
    <text class="d-text-hi" x="242" y="70" text-anchor="middle">GPU 1</text>
    <text class="d-text-low" x="242" y="88" text-anchor="middle">local: Q₁</text>
    <text class="d-text-accent" x="242" y="104" text-anchor="middle">recv: KV₀</text>
    <rect class="d-box" x="340" y="48" width="116" height="68" rx="6" />
    <text class="d-text-hi" x="398" y="70" text-anchor="middle">GPU 2</text>
    <text class="d-text-low" x="398" y="88" text-anchor="middle">local: Q₂</text>
    <text class="d-text-accent" x="398" y="104" text-anchor="middle">recv: KV₁</text>
    <rect class="d-box" x="496" y="48" width="116" height="68" rx="6" />
    <text class="d-text-hi" x="554" y="70" text-anchor="middle">GPU 3</text>
    <text class="d-text-low" x="554" y="88" text-anchor="middle">local: Q₃</text>
    <text class="d-text-accent" x="554" y="104" text-anchor="middle">recv: KV₂</text>
    <!-- Ring forward arrows -->
    <line class="d-line-accent" x1="144" y1="82" x2="178" y2="82" marker-end="url(#ring-arr)" />
    <line class="d-line-accent" x1="300" y1="82" x2="334" y2="82" marker-end="url(#ring-arr)" />
    <line class="d-line-accent" x1="456" y1="82" x2="490" y2="82" marker-end="url(#ring-arr)" />
    <!-- Wrap-around bottom arc from GPU 3 back to GPU 0 -->
    <path class="d-line-accent" d="M 554,116 L 554,148 Q 554,156 546,156 L 94,156 Q 86,156 86,148 L 86,122" marker-end="url(#ring-arr)" />
    <rect class="d-box-alt" x="210" y="143" width="220" height="24" rx="12" />
    <text class="d-text-alt" x="320" y="159" text-anchor="middle">KV blocks circulate in P steps</text>
    <!-- Top explanation -->
    <text class="d-text-low" x="320" y="26" text-anchor="middle">each GPU overlaps FlashAttention(Qᵢ, KV_curr) with sending KV_curr → neighbor</text>
    <text class="d-text-low" x="320" y="190" text-anchor="middle">memory per GPU drops by 1/P · communication hidden behind compute</text>
  </svg>
  <figcaption>Ring Attention shards long sequences across P GPUs. Every GPU keeps its local Q chunk stationary while KV blocks travel around the ring, overlapping network transfers with local FlashAttention.</figcaption>
</figure>
