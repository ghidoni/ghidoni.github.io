---
title: 'Inference, Decoding & Serving'
summary: 'How trained models generate tokens efficiently at scale: prefill vs. decode, KV caching, batching, and serving optimizations.'
tags: ['inference', 'systems']
created: 2026-11-16
updated: 2026-11-28
order: 100
draft: false
---

Serving a trained transformer efficiently is a very different systems problem from training it. Autoregressive inference splits into two phases with opposite hardware bottlenecks, and modern serving engines (vLLM, SGLang, TensorRT-LLM) revolve around managing KV cache memory and batch scheduling cleanly across both.

## Autoregressive Generation

Producing output sequentially one token at a time: given prompt tokens $x_1 \dots x_p$, the model predicts $x_{p+1}$, appends it to the context, predicts $x_{p+2}$, and repeats until an end-of-sequence (`EOS`) token or max length is reached. Because each token depends on the one just sampled, generation is inherently sequential.

## Prefill (Prompt Processing)

The initial phase of inference that processes **all $L$ input prompt tokens in parallel** in one forward pass to produce the first output token and populate the KV cache. Because all prompt tokens are known up front, weight projections become large matrix–matrix multiplications (GEMMs) with high arithmetic intensity, making prefill **compute-bound** and the dominant driver of time-to-first-token (TTFT).

## Decode (Token Generation)

The subsequent phase that generates output tokens one at a time, each step attending over all previously cached tokens. Because only a single new token per active request enters each layer, linear projections shrink to matrix–vector multiplications (GEMVs) at small batch sizes: the GPU spends most of its time streaming model weights and the KV cache from HBM rather than saturating Tensor Cores, making decode **memory-bandwidth-bound** and the driver of inter-token latency (TPOT).

## KV Cache

An in-VRAM buffer storing the Keys and Values computed for every past token across all layers so decode steps avoid recomputing attention over the entire history. Its memory footprint grows linearly with batch size $B$ and context length $L$:

$$
\text{bytes} \approx 2 \times n_{\text{layers}} \times n_{\text{kv-heads}} \times d_{\text{head}} \times L \times B \times \text{bytes per element}
$$

At long context lengths or high concurrency, the KV cache — not the model weights — becomes the primary memory bottleneck limiting throughput.

<figure class="diagram">
  <svg viewBox="0 0 640 232" role="img" aria-label="Comparison of compute-bound parallel Prefill versus memory-bandwidth-bound sequential Decode with KV Cache" data-pagefind-ignore>
    <defs>
      <marker id="inf-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="var(--text-mid)" />
      </marker>
      <marker id="inf-arr-acc" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="var(--accent)" />
      </marker>
    </defs>
    <!-- Left panel: Prefill -->
    <text class="d-text-accent" x="150" y="24" text-anchor="middle">1. Prefill (Parallel · Compute-Bound)</text>
    <!-- Prompt tokens in parallel -->
    <g transform="translate(36,42)">
      <rect class="d-box" x="0" y="0" width="44" height="24" rx="4" /><text class="d-text" x="22" y="16" text-anchor="middle">p₁</text>
      <rect class="d-box" x="50" y="0" width="44" height="24" rx="4" /><text class="d-text" x="72" y="16" text-anchor="middle">p₂</text>
      <rect class="d-box" x="100" y="0" width="44" height="24" rx="4" /><text class="d-text" x="122" y="16" text-anchor="middle">p₃</text>
      <rect class="d-box" x="150" y="0" width="44" height="24" rx="4" /><text class="d-text" x="172" y="16" text-anchor="middle">p_L</text>
    </g>
    <line class="d-line-accent" x1="133" y1="66" x2="133" y2="90" marker-end="url(#inf-arr-acc)" />
    <rect class="d-box-accent" x="36" y="96" width="194" height="44" rx="6" />
    <text class="d-text-accent" x="133" y="116" text-anchor="middle">1 Dense GEMM Pass</text>
    <text class="d-text-low" x="133" y="132" text-anchor="middle">all L tokens at once</text>
    <!-- Outputs: KV cache + first token -->
    <path class="d-line" d="M 94,140 L 94,166" marker-end="url(#inf-arr)" />
    <path class="d-line-accent" d="M 180,140 L 180,166" marker-end="url(#inf-arr-acc)" />
    <rect class="d-box-alt" x="34" y="172" width="114" height="28" rx="4" /><text class="d-text-alt" x="91" y="190" text-anchor="middle">Write KV[1..L]</text>
    <rect class="d-box-accent" x="158" y="172" width="76" height="28" rx="4" /><text class="d-text-accent" x="196" y="190" text-anchor="middle">tok y₁</text>
    <text class="d-text-low" x="150" y="220" text-anchor="middle">dominates TTFT (time to first token)</text>
    <!-- Divider -->
    <line class="d-grid" x1="296" y1="16" x2="296" y2="222" />
    <!-- Right panel: Decode -->
    <text class="d-text-alt" x="468" y="24" text-anchor="middle">2. Decode (Sequential · Memory-Bound)</text>
    <!-- Single token input -->
    <rect class="d-box-accent" x="330" y="42" width="66" height="26" rx="4" /><text class="d-text-accent" x="363" y="59" text-anchor="middle">y_t (1)</text>
    <!-- Cached KV history -->
    <rect class="d-box-alt" x="434" y="42" width="184" height="26" rx="4" /><text class="d-text-alt" x="526" y="59" text-anchor="middle">Read KV Cache [1..L+t-1]</text>
    <line class="d-line" x1="363" y1="68" x2="363" y2="92" marker-end="url(#inf-arr)" />
    <line class="d-line" x1="526" y1="68" x2="526" y2="92" marker-end="url(#inf-arr)" />
    <!-- Step block -->
    <rect class="d-box" x="330" y="96" width="288" height="44" rx="6" />
    <text class="d-text-hi" x="474" y="116" text-anchor="middle">1 Token Forward Pass (GEMV)</text>
    <text class="d-text-low" x="474" y="132" text-anchor="middle">streams ALL weights + KV from HBM</text>
    <!-- Outputs -->
    <path class="d-line" d="M 526,140 L 526,166" marker-end="url(#inf-arr)" />
    <path class="d-line-accent" d="M 380,140 L 380,166" marker-end="url(#inf-arr-acc)" />
    <rect class="d-box-accent" x="330" y="172" width="104" height="28" rx="4" /><text class="d-text-accent" x="382" y="190" text-anchor="middle">emit y_{t+1}</text>
    <rect class="d-box-alt" x="454" y="172" width="164" height="28" rx="4" /><text class="d-text-alt" x="536" y="190" text-anchor="middle">append KV[L+t]</text>
    <text class="d-text-low" x="468" y="220" text-anchor="middle">dominates TPOT / ITL (speed per token)</text>
  </svg>
  <figcaption>Prefill processes all prompt tokens simultaneously in dense compute-bound GEMMs. Decode generates one token per step, bottlenecked by streaming model weights and the growing KV cache from HBM.</figcaption>
</figure>

## TTFT, TPOT / ITL, & Throughput

The three core metrics governing LLM serving SLAs:

- **TTFT (Time to First Token)** — latency from request arrival until the first output token streams back (governed by queuing + prefill).
- **TPOT / ITL (Time Per Output Token / Inter-Token Latency)** — average delay between consecutive generated tokens (governed by decode bandwidth; e.g., $20\text{ ms} = 50\text{ tok/s}$ per user).
- **Throughput** — total tokens/second generated across all concurrent requests on a GPU (maximized by larger batches, which trades off slightly higher TPOT).

## Sampling Strategies (Greedy, Temperature, Top-k, Top-p, Min-p)

Rules for turning output logits $z$ into the next discrete token:

- **Greedy decoding** deterministically picks $\arg\max_i z_i$ (equivalent to $\tau \to 0$). Fast and reproducible, but prone to dull or repetitive text in open-ended generation.
- **Temperature ($\tau$)** divides logits before softmax: $p_i \propto \exp(z_i / \tau)$. Low $\tau$ ($< 1$) concentrates probability on top tokens; high $\tau$ ($> 1$) flattens the curve for more diversity.
- **Top-$k$** restricts sampling to the $k$ highest-probability tokens. Simple, but inflexible when the distribution is very peaked (includes junk) or very flat (cuts valid choices).
- **Top-$p$ (Nucleus sampling)** keeps the smallest set of top tokens whose cumulative probability reaches $p$ (e.g., $0.9$), adapting set size dynamically to model confidence.
- **Min-$p$** keeps every token whose probability is at least $p_{\min} \cdot p_{\max}$ (relative to the top token's probability), cleanly pruning low-probability tail noise even at higher temperatures.

<figure class="diagram">
  <svg viewBox="0 0 640 218" role="img" aria-label="Sorted next-token probability bars showing how Top-k, Top-p, and Min-p truncate the low-probability tail" data-pagefind-ignore>
    <!-- Axes -->
    <g class="d-axis">
      <line x1="56" y1="24" x2="56" y2="164" />
      <line x1="56" y1="164" x2="612" y2="164" />
    </g>
    <text class="d-text-low" x="22" y="96" text-anchor="middle" transform="rotate(-90 22 96)">P(token)</text>
    <!-- 8 sorted token bars (width 48, gap 18 -> pitch 66, start x=74) -->
    <!-- Bar 1: 0.42 -> h=118 -->
    <rect class="d-cell-hi" x="74" y="46" width="48" height="118" rx="3" />
    <text class="d-text-accent" x="98" y="40" text-anchor="middle">0.42</text>
    <text class="d-text-low" x="98" y="180" text-anchor="middle">tok₁</text>
    <!-- Bar 2: 0.28 -> h=78 -->
    <rect class="d-cell-hi" x="140" y="86" width="48" height="78" rx="3" />
    <text class="d-text-accent" x="164" y="80" text-anchor="middle">0.28</text>
    <text class="d-text-low" x="164" y="180" text-anchor="middle">tok₂</text>
    <!-- Bar 3: 0.14 -> h=39 -->
    <rect class="d-cell-hi" x="206" y="125" width="48" height="39" rx="3" />
    <text class="d-text-accent" x="230" y="119" text-anchor="middle">0.14</text>
    <text class="d-text-low" x="230" y="180" text-anchor="middle">tok₃</text>
    <!-- Bar 4: 0.08 -> h=22 -->
    <rect class="d-cell-alt" x="272" y="142" width="48" height="22" rx="3" />
    <text class="d-text-alt" x="296" y="136" text-anchor="middle">0.08</text>
    <text class="d-text-low" x="296" y="180" text-anchor="middle">tok₄</text>
    <!-- Bar 5: 0.04 -> h=11 -->
    <rect class="d-box-muted" x="338" y="153" width="48" height="11" rx="2" />
    <text class="d-text-low" x="362" y="148" text-anchor="middle">0.04</text>
    <text class="d-text-low" x="362" y="180" text-anchor="middle">tok₅</text>
    <!-- Bar 6: 0.02 -> h=6 -->
    <rect class="d-box-muted" x="404" y="158" width="48" height="6" rx="1.5" />
    <text class="d-text-low" x="428" y="152" text-anchor="middle">0.02</text>
    <text class="d-text-low" x="428" y="180" text-anchor="middle">tok₆</text>
    <!-- Bar 7: 0.01 -->
    <rect class="d-box-muted" x="470" y="160" width="48" height="4" rx="1" />
    <text class="d-text-low" x="494" y="154" text-anchor="middle">0.01</text>
    <text class="d-text-low" x="494" y="180" text-anchor="middle">tok₇</text>
    <!-- Bar 8: 0.01 -->
    <rect class="d-box-muted" x="536" y="160" width="48" height="4" rx="1" />
    <text class="d-text-low" x="560" y="154" text-anchor="middle">···</text>
    <text class="d-text-low" x="560" y="180" text-anchor="middle">tail</text>
    <!-- Top-k = 3 cutoff line -->
    <line class="d-line-accent" stroke-dasharray="4 3" x1="263" y1="26" x2="263" y2="164" />
    <text class="d-text-accent" x="263" y="20" text-anchor="middle">top-k (k=3)</text>
    <!-- Top-p = 0.90 cutoff line (0.42+0.28+0.14+0.08 = 0.92) -->
    <line class="d-line-alt" stroke-dasharray="4 3" x1="329" y1="42" x2="329" y2="164" />
    <text class="d-text-alt" x="336" y="54">top-p (p=0.90)</text>
    <!-- Min-p horizontal threshold (0.15 * 0.42 = 0.063 -> y = 164 - 18 = 146) -->
    <line class="d-line-dashed" x1="56" y1="146" x2="606" y2="146" />
    <text class="d-text-low" x="604" y="140" text-anchor="end">min-p threshold (p_min · p_max)</text>
    <!-- Bottom caption -->
    <text class="d-text-low" x="334" y="206" text-anchor="middle">remaining candidate tokens are re-normalized before sampling</text>
  </svg>
  <figcaption>Truncation samplers zero out low-probability tail tokens before re-normalizing: top-k cuts at a fixed count, top-p cuts at a cumulative probability mass, and min-p cuts relative to the top token's confidence.</figcaption>
</figure>

## Beam Search

A deterministic search that tracks the top-$B$ highest cumulative log-probability partial sequences in parallel at every step instead of sampling a single path. Valuable in constrained sequence-to-sequence tasks (machine translation, speech transcription), though rarely used for open-ended LLM chat because it amplifies repetitive high-likelihood phrasing and multiplies KV cache memory by $B$.

## PagedAttention

Naive serving engines pre-allocate a single contiguous VRAM buffer of maximum context length $L_{\max}$ for every request, wasting 60%–80% of KV memory on internal fragmentation and unused slack. **PagedAttention** (introduced by vLLM) borrows virtual memory paging from operating systems: each request's logical KV sequence is split into fixed-size **blocks** (e.g., 16 tokens per block) mapped through a block table onto non-contiguous physical GPU memory pages allocated on demand.

This drops KV memory waste to under 4% and makes **copy-on-write prefix sharing** trivial — multiple requests sharing a system prompt simply point their logical block tables to the exact same physical KV pages.

<figure class="diagram">
  <svg viewBox="0 0 640 226" role="img" aria-label="PagedAttention mapping logical KV blocks from two requests onto non-contiguous physical GPU memory blocks with shared prefix pages" data-pagefind-ignore>
    <defs>
      <marker id="pg-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="var(--text-mid)" />
      </marker>
      <marker id="pg-arr-acc" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="var(--accent)" />
      </marker>
      <marker id="pg-arr-alt" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="var(--accent-2)" />
      </marker>
    </defs>
    <!-- Left: Logical KV sequences -->
    <text class="d-text-hi" x="116" y="24" text-anchor="middle">Logical KV Blocks</text>
    <!-- Req A -->
    <text class="d-text-low" x="18" y="54">Request A</text>
    <rect class="d-box-accent" x="18" y="62" width="60" height="32" rx="4" /><text class="d-text-accent" x="48" y="82" text-anchor="middle">Sys 0</text>
    <rect class="d-box" x="84" y="62" width="60" height="32" rx="4" /><text class="d-text" x="114" y="82" text-anchor="middle">A 1</text>
    <rect class="d-box" x="150" y="62" width="60" height="32" rx="4" /><text class="d-text" x="180" y="82" text-anchor="middle">A 2</text>
    <!-- Req B -->
    <text class="d-text-low" x="18" y="138">Request B (same system prompt)</text>
    <rect class="d-box-accent" x="18" y="146" width="60" height="32" rx="4" /><text class="d-text-accent" x="48" y="166" text-anchor="middle">Sys 0</text>
    <rect class="d-box-alt" x="84" y="146" width="60" height="32" rx="4" /><text class="d-text-alt" x="114" y="166" text-anchor="middle">B 1</text>
    <!-- Center: Block Table label -->
    <rect class="d-box-muted" x="256" y="86" width="114" height="58" rx="6" />
    <text class="d-text-hi" x="313" y="110" text-anchor="middle">Block Table</text>
    <text class="d-text-low" x="313" y="128" text-anchor="middle">logical → phys</text>
    <!-- Arrows into block table -->
    <line class="d-line" x1="210" y1="78" x2="252" y2="104" marker-end="url(#pg-arr)" />
    <line class="d-line" x1="144" y1="162" x2="252" y2="128" marker-end="url(#pg-arr)" />
    <!-- Right: Physical GPU KV Pool (6 slots in 2x3 grid) -->
    <text class="d-text-hi" x="518" y="24" text-anchor="middle">Physical GPU VRAM Blocks</text>
    <rect class="d-box-muted" x="416" y="40" width="206" height="162" rx="6" />
    <!-- Slot 0: A 2 -->
    <rect class="d-box" x="430" y="54" width="84" height="36" rx="4" /><text class="d-text" x="472" y="76" text-anchor="middle">#0 · A 2</text>
    <!-- Slot 1: Shared Sys 0 -->
    <rect class="d-box-accent" x="524" y="54" width="84" height="36" rx="4" /><text class="d-text-accent" x="566" y="71" text-anchor="middle">#1 · Sys 0</text><text class="d-text-low" x="566" y="84" text-anchor="middle">ref=2</text>
    <!-- Slot 2: free -->
    <rect class="d-box-muted" x="430" y="102" width="84" height="36" rx="4" stroke-dasharray="4 3" /><text class="d-text-low" x="472" y="124" text-anchor="middle">#2 · free</text>
    <!-- Slot 3: B 1 -->
    <rect class="d-box-alt" x="524" y="102" width="84" height="36" rx="4" /><text class="d-text-alt" x="566" y="124" text-anchor="middle">#3 · B 1</text>
    <!-- Slot 4: A 1 -->
    <rect class="d-box" x="430" y="150" width="84" height="36" rx="4" /><text class="d-text" x="472" y="172" text-anchor="middle">#4 · A 1</text>
    <!-- Slot 5: free -->
    <rect class="d-box-muted" x="524" y="150" width="84" height="36" rx="4" stroke-dasharray="4 3" /><text class="d-text-low" x="566" y="172" text-anchor="middle">#5 · free</text>
    <!-- Arrows out of block table -->
    <path class="d-line-accent" d="M 370,104 L 402,104 L 402,46 L 566,46 L 566,50" marker-end="url(#pg-arr-acc)" />
    <path class="d-line" d="M 370,114 L 424,74" marker-end="url(#pg-arr)" />
    <path class="d-line-alt" d="M 370,126 L 518,120" marker-end="url(#pg-arr-alt)" />
    <text class="d-text-low" x="128" y="210" text-anchor="middle">non-contiguous allocation · zero pre-allocated slack</text>
  </svg>
  <figcaption>PagedAttention maps logical sequence blocks to arbitrary free physical pages via a block table, eliminating fragmentation and letting multiple requests share identical prefix pages with reference counting.</figcaption>
</figure>

## Continuous Batching (In-Flight Batching)

Under naive **static batching**, every request in a batch must wait for the single longest response to finish before any GPU slot is freed — leaving most slots idle. **Continuous batching** schedules at the *iteration* (single-token) level: the moment any request emits `EOS`, it exits immediately and a queued request slides into its slot on the very next forward pass, often boosting serving throughput by $5\times$–$10\times$.

## Chunked Prefill

When a new request with a massive prompt (e.g., 32K tokens) enters a continuous-batching engine, running its full prefill in one shot stalls every active decoding user for seconds (head-of-line blocking). **Chunked prefill** slices long prompts into smaller token chunks (e.g., 512–2048 tokens) and packs each chunk into the same iteration alongside active decode tokens — keeping inter-token latency smooth while boosting GPU utilization by mixing compute-bound prefill with memory-bound decode.

<figure class="diagram">
  <svg viewBox="0 0 640 218" role="img" aria-label="Timeline comparing static batching idle waste against continuous batching with chunked prefill" data-pagefind-ignore>
    <!-- Top: Static Batching -->
    <text class="d-text-hi" x="18" y="22">Static Batching (slots wait for longest sequence)</text>
    <text class="d-text-low" x="18" y="48">Req 1</text>
    <rect class="d-box-accent" x="66" y="34" width="60" height="20" rx="3" /><text class="d-text-accent" x="96" y="48" text-anchor="middle">prefill</text>
    <rect class="d-box" x="130" y="34" width="140" height="20" rx="3" /><text class="d-text" x="200" y="48" text-anchor="middle">decode</text>
    <rect class="d-box-muted" x="274" y="34" width="210" height="20" rx="3" stroke-dasharray="4 3" /><text class="d-text-low" x="379" y="48" text-anchor="middle">idle bubble (waiting)</text>
    <text class="d-text-low" x="18" y="76">Req 2</text>
    <rect class="d-box-accent" x="66" y="62" width="60" height="20" rx="3" /><text class="d-text-accent" x="96" y="76" text-anchor="middle">prefill</text>
    <rect class="d-box" x="130" y="62" width="354" height="20" rx="3" /><text class="d-text" x="307" y="76" text-anchor="middle">long decode (blocks next batch)</text>
    <!-- Batch boundary -->
    <line class="d-line-dashed" x1="488" y1="30" x2="488" y2="88" />
    <text class="d-text-low" x="556" y="64" text-anchor="middle">Req 3 starts late</text>
    <!-- Divider -->
    <line class="d-grid" x1="16" y1="102" x2="624" y2="102" />
    <!-- Bottom: Continuous Batching + Chunked Prefill -->
    <text class="d-text-accent" x="18" y="124">Continuous Batching + Chunked Prefill</text>
    <text class="d-text-low" x="18" y="152">Slot 1</text>
    <rect class="d-box-accent" x="66" y="138" width="40" height="20" rx="3" /><text class="d-text-accent" x="86" y="152" text-anchor="middle">P1</text>
    <rect class="d-box" x="110" y="138" width="136" height="20" rx="3" /><text class="d-text" x="178" y="152" text-anchor="middle">Req 1 decode</text>
    <!-- Immediately starts Req 3 with chunked prefill -->
    <rect class="d-box-alt" x="250" y="138" width="44" height="20" rx="3" /><text class="d-text-alt" x="272" y="152" text-anchor="middle">P3a</text>
    <rect class="d-box-alt" x="298" y="138" width="44" height="20" rx="3" /><text class="d-text-alt" x="320" y="152" text-anchor="middle">P3b</text>
    <rect class="d-box" x="346" y="138" width="176" height="20" rx="3" /><text class="d-text" x="434" y="152" text-anchor="middle">Req 3 decode</text>
    <rect class="d-box-accent" x="526" y="138" width="90" height="20" rx="3" /><text class="d-text-accent" x="571" y="152" text-anchor="middle">Req 4 ...</text>
    <text class="d-text-low" x="18" y="180">Slot 2</text>
    <rect class="d-box-accent" x="66" y="166" width="40" height="20" rx="3" /><text class="d-text-accent" x="86" y="180" text-anchor="middle">P2</text>
    <rect class="d-box" x="110" y="166" width="350" height="20" rx="3" /><text class="d-text" x="285" y="180" text-anchor="middle">Req 2 decode (no stall during P3a/P3b)</text>
    <rect class="d-box-alt" x="464" y="166" width="152" height="20" rx="3" /><text class="d-text-alt" x="540" y="180" text-anchor="middle">Req 5 joins immediately</text>
    <text class="d-text-low" x="320" y="208" text-anchor="middle">time → (iteration-level scheduling eliminates idle slots &amp; prefill spikes)</text>
  </svg>
  <figcaption>Continuous batching retires finished sequences immediately and fills freed slots on the next step. Chunked prefill breaks new long prompts (P3a, P3b) into small pieces piggybacked onto active decode iterations.</figcaption>
</figure>

## Prefix Caching (Prompt Caching)

Retaining computed KV cache blocks in GPU VRAM (or host RAM) indexed by token-prefix hash (e.g., SGLang's RadixAttention or vLLM automatic prefix caching). Whenever subsequent requests begin with the same system prompt, tool definitions, few-shot examples, or multi-turn conversation history, prefill skips the cached prefix completely — slashing TTFT and prefill compute costs by up to $10\times$.

## Disaggregated Prefill / Decode

Separating prefill and decode onto **dedicated GPU pools** (e.g., prefill nodes optimized for compute/tensor-parallelism and decode nodes optimized for memory bandwidth and high batch size). Once a prefill worker finishes processing a prompt, it transfers the resulting KV cache over high-speed interconnects (InfiniBand / RDMA / NVLink) to a decode worker, preventing prefill bursts from ever causing decode latency jitter.

<figure class="diagram">
  <svg viewBox="0 0 640 166" role="img" aria-label="Disaggregated serving architecture separating Prefill GPU pool from Decode GPU pool with KV cache transfer" data-pagefind-ignore>
    <defs>
      <marker id="dis-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="var(--text-mid)" />
      </marker>
      <marker id="dis-arr-alt" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="var(--accent-2)" />
      </marker>
    </defs>
    <!-- Incoming request -->
    <rect class="d-box" x="14" y="54" width="84" height="52" rx="6" />
    <text class="d-text-hi" x="56" y="76" text-anchor="middle">Prompt</text>
    <text class="d-text-low" x="56" y="94" text-anchor="middle">request</text>
    <line class="d-line" x1="98" y1="80" x2="130" y2="80" marker-end="url(#dis-arr)" />
    <!-- Prefill Pool -->
    <rect class="d-box-accent" x="136" y="28" width="154" height="104" rx="6" />
    <text class="d-text-accent" x="213" y="52" text-anchor="middle">Prefill GPU Pool</text>
    <text class="d-text-low" x="213" y="74" text-anchor="middle">compute-optimized</text>
    <text class="d-text-low" x="213" y="92" text-anchor="middle">scales for TTFT SLA</text>
    <text class="d-text-low" x="213" y="114" text-anchor="middle">emits token y₁ + KV</text>
    <!-- High-speed KV transfer -->
    <line class="d-line-alt" x1="290" y1="80" x2="366" y2="80" marker-end="url(#dis-arr-alt)" />
    <text class="d-text-alt" x="328" y="68" text-anchor="middle">KV Cache</text>
    <text class="d-text-low" x="328" y="98" text-anchor="middle">RDMA / NVLink</text>
    <!-- Decode Pool -->
    <rect class="d-box-alt" x="372" y="28" width="154" height="104" rx="6" />
    <text class="d-text-alt" x="449" y="52" text-anchor="middle">Decode GPU Pool</text>
    <text class="d-text-low" x="449" y="74" text-anchor="middle">bandwidth-optimized</text>
    <text class="d-text-low" x="449" y="92" text-anchor="middle">large batch · low TPOT</text>
    <text class="d-text-low" x="449" y="114" text-anchor="middle">zero prefill jitter</text>
    <!-- Output stream -->
    <line class="d-line" x1="526" y1="80" x2="556" y2="80" marker-end="url(#dis-arr)" />
    <rect class="d-box" x="562" y="54" width="66" height="52" rx="6" />
    <text class="d-text-hi" x="595" y="76" text-anchor="middle">Stream</text>
    <text class="d-text-low" x="595" y="94" text-anchor="middle">y₂..y_n</text>
    <text class="d-text-low" x="320" y="154" text-anchor="middle">prefill and decode pools scale independently with prompt-to-output ratio</text>
  </svg>
  <figcaption>Disaggregating prefill and decode onto separate GPU pools lets each phase pick its ideal parallelism and batch size without prefill bursts stalling active decode streams.</figcaption>
</figure>

## Speculative Decoding

Because decoding is memory-bandwidth-bound, verifying $k + 1$ tokens in parallel through a large target model costs almost the exact same wall-clock time as generating $1$ token (the GPU reads the model weights from HBM once either way).

**Speculative decoding** exploits this by using a tiny, fast **draft model** (or lightweight draft heads like **EAGLE** / **Medusa**, or n-gram prompt lookups) to propose $k$ candidate tokens sequentially, then feeding all $k$ drafts into the target model for a **single parallel verification pass**. A modified rejection sampling step accepts the longest valid prefix plus one bonus token — guaranteeing the output distribution is **mathematically identical** to the target model while delivering $2\times$–$3.5\times$ wall-clock speedups.

<figure class="diagram">
  <svg viewBox="0 0 640 218" role="img" aria-label="Speculative decoding step showing fast draft model proposing 4 tokens and large target model verifying all in one parallel pass" data-pagefind-ignore>
    <defs>
      <marker id="spec-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="var(--text-mid)" />
      </marker>
    </defs>
    <!-- Step 1: Fast Draft Model proposes 4 tokens -->
    <text class="d-text-hi" x="18" y="24">1. Fast Draft Model proposes k=4 tokens cheaply</text>
    <rect class="d-box" x="18" y="38" width="96" height="30" rx="4" /><text class="d-text-low" x="66" y="57" text-anchor="middle">context ...</text>
    <line class="d-line" x1="114" y1="53" x2="138" y2="53" marker-end="url(#spec-arr)" />
    <rect class="d-box-alt" x="144" y="38" width="84" height="30" rx="4" /><text class="d-text-alt" x="186" y="57" text-anchor="middle">d₁: "the"</text>
    <rect class="d-box-alt" x="236" y="38" width="84" height="30" rx="4" /><text class="d-text-alt" x="278" y="57" text-anchor="middle">d₂: "quick"</text>
    <rect class="d-box-alt" x="328" y="38" width="84" height="30" rx="4" /><text class="d-text-alt" x="370" y="57" text-anchor="middle">d₃: "red"</text>
    <rect class="d-box-alt" x="420" y="38" width="84" height="30" rx="4" /><text class="d-text-alt" x="462" y="57" text-anchor="middle">d₄: "fox"</text>
    <!-- Step 2: Single Target Model parallel verification -->
    <text class="d-text-accent" x="18" y="100">2. Large Target Model verifies all 4 in 1 parallel forward pass</text>
    <rect class="d-box-accent" x="144" y="112" width="360" height="34" rx="6" />
    <text class="d-text-accent" x="324" y="133" text-anchor="middle">Target Model (1 weight load from HBM → scores all positions)</text>
    <!-- Step 3: Accept / Reject outcome -->
    <text class="d-text-hi" x="18" y="176">3. Accept prefix + sample 1 correction token (lossless!)</text>
    <rect class="d-box-accent" x="144" y="186" width="84" height="24" rx="4" /><text class="d-text-accent" x="186" y="202" text-anchor="middle">✓ "the"</text>
    <rect class="d-box-accent" x="236" y="186" width="84" height="24" rx="4" /><text class="d-text-accent" x="278" y="202" text-anchor="middle">✓ "quick"</text>
    <rect class="d-box-alt" x="328" y="186" width="96" height="24" rx="4" /><text class="d-text-alt" x="376" y="202" text-anchor="middle">✗ → "brown"</text>
    <rect class="d-box-muted" x="432" y="186" width="72" height="24" rx="4" stroke-dasharray="4 3" /><text class="d-text-low" x="468" y="202" text-anchor="middle">discard</text>
    <text class="d-text-accent" x="524" y="202">3 tokens in 1 step!</text>
  </svg>
  <figcaption>Speculative decoding trades idle GPU compute during memory-bound decode to verify multiple drafted tokens simultaneously, yielding 2–3× speedups with zero change to the target model's output distribution.</figcaption>
</figure>

## Constrained Decoding (Structured Output)

Enforcing syntactic guarantees (JSON schemas, regexes, SQL grammars) at decode time by compiling the grammar into a finite-state machine or pushdown automaton and masking all grammatically invalid token logits to $-\infty$ before sampling at each step. Modern serving engines pre-compute token masks offline so grammar enforcement adds near-zero latency overhead.
