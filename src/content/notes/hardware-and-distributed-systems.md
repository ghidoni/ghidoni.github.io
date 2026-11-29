---
title: 'Hardware, Compute & Distributed Systems'
summary: 'GPU hardware fundamentals, roofline analysis, kernel fusion, and multi-GPU parallelism strategies.'
tags: ['systems', 'hardware']
created: 2026-11-28
updated: 2026-11-28
order: 120
draft: false
---

Modern LLM engineering is inseparable from hardware physics. Knowing whether a workload is limited by compute, memory bandwidth, or network communication explains nearly every architectural and serving design choice in modern transformers.

## FLOPs vs. FLOPS

- **FLOPs** (lowercase `s`) counts total floating-point operations required by an algorithm (e.g., dense transformer forward pass $\approx 2N$ FLOPs per token; full training step $\approx 6N$ FLOPs per token for a model with $N$ active parameters).
- **FLOPS** (uppercase `S`, or **FLOP/s**) measures hardware compute throughput — operations executed per second (e.g., an NVIDIA H100 delivers $\sim 989\text{ TFLOPS}$ dense BF16 and $\sim 1{,}979\text{ TFLOPS}$ dense FP8).

## Arithmetic Intensity & Roofline Model

**Arithmetic intensity** is the ratio of compute work to memory movement for a kernel:

$$
I = \frac{\text{FLOPs performed}}{\text{Bytes read/written from HBM}} \quad \left[\text{FLOPs / Byte}\right]
$$

Every accelerator has a **ridge point** equal to $\frac{\text{Peak FLOP/s}}{\text{HBM Bandwidth}}$ (e.g., $\frac{989\text{ TFLOP/s}}{3.35\text{ TB/s}} \approx 295\text{ FLOPs/Byte}$ on an H100 in BF16):

- Below the ridge point ($I < I_{\text{ridge}}$), the kernel is **memory-bandwidth-bound** — Tensor Cores sit idle waiting for bytes from HBM (classic single-batch **decode**, element-wise ops, RMSNorm).
- Above the ridge point ($I > I_{\text{ridge}}$), the kernel is **compute-bound** — performance hits the flat hardware compute ceiling (**training**, large-batch GEMMs, long **prefill**).

<figure class="diagram">
  <svg viewBox="0 0 640 242" role="img" aria-label="Roofline model log-log chart showing memory-bandwidth slope, ridge point, compute ceiling, and positions of Decode versus Prefill" data-pagefind-ignore>
    <!-- Plot box x: 64..596, y: 28..190 -->
    <g class="d-grid">
      <line x1="64" y1="62" x2="596" y2="62" />
      <line x1="64" y1="106" x2="596" y2="106" />
      <line x1="64" y1="150" x2="596" y2="150" />
      <line x1="170" y1="28" x2="170" y2="190" />
      <line x1="276" y1="28" x2="276" y2="190" />
      <line x1="382" y1="28" x2="382" y2="190" />
      <line x1="488" y1="28" x2="488" y2="190" />
    </g>
    <g class="d-axis">
      <line x1="64" y1="24" x2="64" y2="190" />
      <line x1="64" y1="190" x2="602" y2="190" />
    </g>
    <!-- Axis labels -->
    <text class="d-text-low" x="330" y="214" text-anchor="middle">Arithmetic Intensity (FLOPs / Byte, log scale) →</text>
    <text class="d-text-low" x="22" y="108" text-anchor="middle" transform="rotate(-90 22 108)">Attainable FLOP/s (log)</text>
    <!-- Roofline path: sloped bandwidth ceiling from (88,186) to ridge (334,54), then flat compute roof to (592,54) -->
    <path class="d-line-accent" d="M 88,186 L 334,54 L 592,54" />
    <!-- Ridge vertical dashed guide -->
    <line class="d-line-dashed" x1="334" y1="54" x2="334" y2="190" />
    <circle cx="334" cy="54" r="4.5" fill="var(--accent)" />
    <text class="d-text-accent" x="334" y="42" text-anchor="middle">Ridge Point (~295 FLOPs/B on H100 BF16)</text>
    <!-- Region labels -->
    <text class="d-text-alt" x="194" y="168" text-anchor="middle">Memory-Bandwidth-Bound</text>
    <text class="d-text-low" x="194" y="182" text-anchor="middle">speed limited by HBM GB/s</text>
    <text class="d-text-accent" x="468" y="168" text-anchor="middle">Compute-Bound</text>
    <text class="d-text-low" x="468" y="182" text-anchor="middle">speed limited by peak TFLOPS</text>
    <!-- Workload points -->
    <!-- Decode (B=1) -->
    <circle cx="148" cy="154" r="5" fill="var(--accent-2)" />
    <text class="d-text-alt" x="148" y="138" text-anchor="middle">Decode (B=1)</text>
    <!-- Batched Decode -->
    <circle cx="256" cy="96" r="5" fill="var(--accent-2)" />
    <text class="d-text-alt" x="234" y="84" text-anchor="end">Batched Decode</text>
    <!-- Prefill / Training -->
    <circle cx="482" cy="54" r="5" fill="var(--accent)" />
    <text class="d-text-hi" x="482" y="76" text-anchor="middle">Prefill &amp; Training GEMMs</text>
    <!-- Roof labels -->
    <text class="d-text-low" x="590" y="44" text-anchor="end">Peak Hardware TFLOPS</text>
  </svg>
  <figcaption>The roofline model separates memory-bandwidth-bound kernels (left of the ridge point, like single-batch decode) from compute-bound kernels (right, like prefill and training). Batching pushes decode rightward up the slope.</figcaption>
</figure>

## HBM vs. SRAM

GPUs feature a steep two-tier memory hierarchy:

- **HBM (High Bandwidth Memory)** is the main GPU VRAM: large capacity ($80$–$192\text{ GB}$ per chip) with multi-TB/s bandwidth ($\sim 3.3$–$8\text{ TB/s}$), yet still far slower than the compute cores.
- **SRAM (On-Chip Shared Memory / L1 / Registers)** sits directly beside the Tensor Cores: tiny ($\sim 20$–$50\text{ MB}$ total across all SMs) but roughly **$10\times$ faster** in bandwidth ($\sim 20$–$35\text{ TB/s}$) and orders of magnitude lower latency.

Nearly every modern GPU optimization (FlashAttention, kernel fusion, weight tiling) exists to maximize data reuse inside SRAM and minimize round-trips to HBM.

<figure class="diagram">
  <svg viewBox="0 0 640 166" role="img" aria-label="GPU memory hierarchy comparing Tensor Cores, fast tiny on-chip SRAM, and large slower HBM" data-pagefind-ignore>
    <defs>
      <marker id="mem-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="var(--accent)" />
      </marker>
    </defs>
    <!-- HBM -->
    <rect class="d-box" x="18" y="28" width="186" height="104" rx="6" />
    <text class="d-text-hi" x="111" y="54" text-anchor="middle">HBM (VRAM)</text>
    <text class="d-text-low" x="111" y="76" text-anchor="middle">80 – 192 GB capacity</text>
    <text class="d-text-alt" x="111" y="96" text-anchor="middle">~3 – 8 TB/s</text>
    <text class="d-text-low" x="111" y="116" text-anchor="middle">weights · KV cache · acts</text>
    <!-- Bidirectional transfer -->
    <line class="d-line-accent" x1="208" y1="80" x2="256" y2="80" marker-start="url(#mem-arr)" marker-end="url(#mem-arr)" />
    <text class="d-text-low" x="232" y="68" text-anchor="middle">bottleneck</text>
    <!-- SRAM -->
    <rect class="d-box-accent" x="262" y="42" width="144" height="76" rx="6" />
    <text class="d-text-accent" x="334" y="68" text-anchor="middle">On-Chip SRAM</text>
    <text class="d-text-low" x="334" y="88" text-anchor="middle">~20–50 MB total</text>
    <text class="d-text-accent" x="334" y="106" text-anchor="middle">~25+ TB/s (~10×)</text>
    <!-- Fast link to Tensor Cores -->
    <line class="d-line-accent" x1="410" y1="80" x2="452" y2="80" marker-start="url(#mem-arr)" marker-end="url(#mem-arr)" />
    <!-- Tensor Cores -->
    <rect class="d-box-alt" x="458" y="34" width="164" height="92" rx="6" />
    <text class="d-text-alt" x="540" y="62" text-anchor="middle">Tensor Cores</text>
    <text class="d-text-hi" x="540" y="84" text-anchor="middle">1000+ TFLOPS</text>
    <text class="d-text-low" x="540" y="106" text-anchor="middle">matrix multiply engines</text>
    <text class="d-text-low" x="320" y="152" text-anchor="middle">goal of tiling &amp; kernel fusion: keep active tiles in SRAM so Tensor Cores never starve</text>
  </svg>
  <figcaption>GPU compute throughput outstrips HBM bandwidth by hundreds of times. High-performance kernels stage tiles in fast on-chip SRAM to keep Tensor Cores fed.</figcaption>
</figure>

## MFU (Model FLOPs Utilization)

The ratio of **observed useful model FLOP/s** (computed from the theoretical $6ND$ formula divided by wall-clock step time) to the **advertised peak FLOP/s** of the GPU cluster. Unlike hardware utilization (which counts wasted recomputation and padding), MFU measures true end-to-end training efficiency; well-engineered large-scale LLM runs typically achieve **35%–55% MFU** on dense models.

## Kernel Fusion (Triton, CUDA)

Combining multiple consecutive memory-bound operations (e.g., `residual add → RMSNorm → RoPE` or `SiLU(gate) * up`) into a **single GPU kernel**. Instead of reading and writing intermediate tensors back and forth to HBM between each PyTorch op, fused kernels (authored via `torch.compile`, Triton, or CUDA) keep intermediate values in registers/SRAM — often speeding up non-GEMM layers by $3\times$–$5\times$.

## Data Parallelism (DDP)

Replicating the entire model on every GPU, feeding each GPU a distinct shard of the training batch, and averaging gradients across GPUs via `All-Reduce` before each optimizer step. Simple and fast, but only works when the entire model, gradients, and optimizer states fit on a single GPU.

## Sharded Data Parallelism (ZeRO / FSDP)

Eliminates DDP's redundant memory copies by partitioning training state across $N_{\text{dp}}$ data-parallel GPUs:

- **ZeRO-1** shards optimizer states ($4\times$ memory reduction).
- **ZeRO-2** shards optimizer states + gradients ($8\times$ reduction).
- **ZeRO-3 / FSDP (Fully Sharded Data Parallel)** shards optimizer states, gradients, *and* model weights — fetching each layer's weights via `All-Gather` right before use, discarding them afterward, and synchronizing gradients via `Reduce-Scatter`.

## Tensor Parallelism (TP)

Splitting individual weight matrices across GPUs (e.g., column-parallel first linear layer followed by row-parallel second linear layer, as in Megatron-LM) so GPUs jointly compute every single layer in parallel. Because TP requires two `All-Reduce` (or `Reduce-Scatter` + `All-Gather`) synchronizations *per transformer layer*, it is almost always restricted within a single high-bandwidth NVLink node (typically $\text{TP} \le 8$).

## Pipeline Parallelism (PP)

Partitioning transformer layers sequentially across GPUs or nodes (e.g., layers 1–20 on node 0, 21–40 on node 1) and streaming micro-batches through stages so communication only happens at stage boundaries (tiny point-to-point activation transfers). Interleaved schedules like **1F1B** (one forward, one backward) and **DualPipe** minimize idle startup/cooldown **pipeline bubbles**.

## Context Parallelism (CP) & Sequence Parallelism (SP)

- **Sequence Parallelism (SP)** pairs with Tensor Parallelism to shard the activations of LayerNorm, RMSNorm, and Dropout along the sequence axis so activation memory also shrinks by $1/\text{TP}$.
- **Context Parallelism (CP)** splits ultra-long sequences (e.g., $128\text{K}$–$1\text{M}$ tokens) across GPUs for the *entire* model including attention (commonly via Ring Attention or Ulysses All-to-All head switching).

## Expert Parallelism (EP)

Placing distinct MoE experts on different GPUs. After the router chooses top-$k$ experts per token, an **`All-to-All`** dispatch sends tokens to the GPUs hosting their assigned experts, executes expert FFNs locally, and a second `All-to-All` returns outputs to each token's originating GPU.

<figure class="diagram">
  <svg viewBox="0 0 640 250" role="img" aria-label="6-panel grid comparing what gets partitioned across GPUs in DDP, FSDP/ZeRO, Tensor, Pipeline, Context, and Expert Parallelism" data-pagefind-ignore>
    <!-- 3 cols x 2 rows of cards (196 x 106, gaps 12) -->
    <!-- Row 1: DDP, FSDP/ZeRO, TP -->
    <rect class="d-box" x="14" y="14" width="196" height="106" rx="6" />
    <text class="d-text-hi" x="112" y="34" text-anchor="middle">Data Parallel (DDP)</text>
    <text class="d-text-accent" x="112" y="54" text-anchor="middle">splits: Batch (B)</text>
    <rect class="d-cell-hi" x="32" y="66" width="72" height="22" rx="3" /><text class="d-text-low" x="68" y="81" text-anchor="middle">B₁ · full W</text>
    <rect class="d-cell-alt" x="120" y="66" width="72" height="22" rx="3" /><text class="d-text-low" x="156" y="81" text-anchor="middle">B₂ · full W</text>
    <text class="d-text-low" x="112" y="108" text-anchor="middle">comm: All-Reduce grads</text>
    <rect class="d-box" x="222" y="14" width="196" height="106" rx="6" />
    <text class="d-text-hi" x="320" y="34" text-anchor="middle">FSDP / ZeRO-3</text>
    <text class="d-text-accent" x="320" y="54" text-anchor="middle">splits: B + W + Opt</text>
    <rect class="d-cell-hi" x="240" y="66" width="72" height="22" rx="3" /><text class="d-text-low" x="276" y="81" text-anchor="middle">shard 1/N</text>
    <rect class="d-cell-alt" x="328" y="66" width="72" height="22" rx="3" /><text class="d-text-low" x="364" y="81" text-anchor="middle">shard 2/N</text>
    <text class="d-text-low" x="320" y="108" text-anchor="middle">All-Gather W · Reduce-Scat</text>
    <rect class="d-box" x="430" y="14" width="196" height="106" rx="6" />
    <text class="d-text-hi" x="528" y="34" text-anchor="middle">Tensor Parallel (TP)</text>
    <text class="d-text-accent" x="528" y="54" text-anchor="middle">splits: Hidden / Heads</text>
    <rect class="d-cell-hi" x="454" y="66" width="68" height="22" rx="3" /><text class="d-text-low" x="488" y="81" text-anchor="middle">W cols 1</text>
    <rect class="d-cell-alt" x="534" y="66" width="68" height="22" rx="3" /><text class="d-text-low" x="568" y="81" text-anchor="middle">W cols 2</text>
    <text class="d-text-low" x="528" y="108" text-anchor="middle">intra-node NVLink only</text>
    <!-- Row 2: PP, CP/SP, EP -->
    <rect class="d-box" x="14" y="132" width="196" height="106" rx="6" />
    <text class="d-text-hi" x="112" y="152" text-anchor="middle">Pipeline Parallel (PP)</text>
    <text class="d-text-accent" x="112" y="172" text-anchor="middle">splits: Layers (Depth)</text>
    <rect class="d-cell-hi" x="32" y="184" width="66" height="22" rx="3" /><text class="d-text-low" x="65" y="199" text-anchor="middle">L 1..16</text>
    <text class="d-text-low" x="112" y="199" text-anchor="middle">→</text>
    <rect class="d-cell-alt" x="126" y="184" width="66" height="22" rx="3" /><text class="d-text-low" x="159" y="199" text-anchor="middle">L 17..32</text>
    <text class="d-text-low" x="112" y="226" text-anchor="middle">P2P acts · watch bubbles</text>
    <rect class="d-box" x="222" y="132" width="196" height="106" rx="6" />
    <text class="d-text-hi" x="320" y="152" text-anchor="middle">Context Parallel (CP)</text>
    <text class="d-text-accent" x="320" y="172" text-anchor="middle">splits: Sequence (L)</text>
    <rect class="d-cell-hi" x="240" y="184" width="72" height="22" rx="3" /><text class="d-text-low" x="276" y="199" text-anchor="middle">tok 1..64K</text>
    <rect class="d-cell-alt" x="328" y="184" width="72" height="22" rx="3" /><text class="d-text-low" x="364" y="199" text-anchor="middle">64K..128K</text>
    <text class="d-text-low" x="320" y="226" text-anchor="middle">Ring Attention / Ulysses</text>
    <rect class="d-box" x="430" y="132" width="196" height="106" rx="6" />
    <text class="d-text-hi" x="528" y="152" text-anchor="middle">Expert Parallel (EP)</text>
    <text class="d-text-accent" x="528" y="172" text-anchor="middle">splits: MoE Experts</text>
    <rect class="d-cell-hi" x="448" y="184" width="72" height="22" rx="3" /><text class="d-text-low" x="484" y="199" text-anchor="middle">Exp 1..4</text>
    <rect class="d-cell-alt" x="536" y="184" width="72" height="22" rx="3" /><text class="d-text-low" x="572" y="199" text-anchor="middle">Exp 5..8</text>
    <text class="d-text-low" x="528" y="226" text-anchor="middle">comm: All-to-All routing</text>
  </svg>
  <figcaption>Large-scale training combines multiple axes ("4D/5D parallelism"): TP inside fast NVLink nodes, PP and EP across nodes, CP for ultra-long contexts, and FSDP across data-parallel replicas.</figcaption>
</figure>

## Collective Communications (All-Reduce, All-Gather, Reduce-Scatter, All-to-All)

The four multi-GPU networking primitives (executed by NCCL over NVLink, InfiniBand, or RoCE) that underpin every distributed training and serving strategy:

- **All-Reduce** sums tensors across all $P$ GPUs and writes the identical summed result back to every GPU (used in DDP and TP; implemented under the hood as `Reduce-Scatter` followed by `All-Gather`).
- **All-Gather** concatenates each GPU's local shard into the full tensor on every GPU (used by FSDP/ZeRO-3 to assemble layer weights).
- **Reduce-Scatter** sums tensors across GPUs and scatters distinct slices of the sum to each GPU (used by FSDP to sync and shard gradients in one pass).
- **All-to-All** transposes data across GPUs so GPU $i$ sends slice $j$ to GPU $j$ (the core primitive for MoE Expert Parallelism and Ulysses Context Parallelism).

<figure class="diagram">
  <svg viewBox="0 0 640 248" role="img" aria-label="4-panel diagram illustrating All-Reduce, All-Gather, Reduce-Scatter, and All-to-All across two GPUs" data-pagefind-ignore>
    <defs>
      <marker id="coll-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="var(--accent)" />
      </marker>
    </defs>
    <!-- 2x2 grid (304 x 110 each) -->
    <!-- Panel 1: All-Reduce -->
    <rect class="d-box" x="14" y="14" width="300" height="108" rx="6" />
    <text class="d-text-accent" x="164" y="34" text-anchor="middle">All-Reduce (sum → all GPUs)</text>
    <text class="d-text-low" x="28" y="64">G0</text>
    <rect class="d-box-muted" x="52" y="48" width="66" height="22" rx="3" /><text class="d-text" x="85" y="63" text-anchor="middle">[a₀, a₁]</text>
    <text class="d-text-low" x="28" y="96">G1</text>
    <rect class="d-box-muted" x="52" y="80" width="66" height="22" rx="3" /><text class="d-text" x="85" y="95" text-anchor="middle">[b₀, b₁]</text>
    <line class="d-line-accent" x1="128" y1="75" x2="170" y2="75" marker-end="url(#coll-arr)" />
    <rect class="d-cell-hi" x="180" y="48" width="118" height="22" rx="3" /><text class="d-text-accent" x="239" y="63" text-anchor="middle">[a₀+b₀, a₁+b₁]</text>
    <rect class="d-cell-hi" x="180" y="80" width="118" height="22" rx="3" /><text class="d-text-accent" x="239" y="95" text-anchor="middle">[a₀+b₀, a₁+b₁]</text>
    <!-- Panel 2: All-Gather -->
    <rect class="d-box" x="326" y="14" width="300" height="108" rx="6" />
    <text class="d-text-accent" x="476" y="34" text-anchor="middle">All-Gather (shards → full copy)</text>
    <text class="d-text-low" x="340" y="64">G0</text>
    <rect class="d-cell-hi" x="364" y="48" width="44" height="22" rx="3" /><text class="d-text-accent" x="386" y="63" text-anchor="middle">[a]</text>
    <text class="d-text-low" x="340" y="96">G1</text>
    <rect class="d-cell-alt" x="364" y="80" width="44" height="22" rx="3" /><text class="d-text-alt" x="386" y="95" text-anchor="middle">[b]</text>
    <line class="d-line-accent" x1="424" y1="75" x2="474" y2="75" marker-end="url(#coll-arr)" />
    <rect class="d-cell-hi" x="488" y="48" width="54" height="22" rx="3" /><text class="d-text-accent" x="515" y="63" text-anchor="middle">a</text>
    <rect class="d-cell-alt" x="546" y="48" width="54" height="22" rx="3" /><text class="d-text-alt" x="573" y="63" text-anchor="middle">b</text>
    <rect class="d-cell-hi" x="488" y="80" width="54" height="22" rx="3" /><text class="d-text-accent" x="515" y="95" text-anchor="middle">a</text>
    <rect class="d-cell-alt" x="546" y="80" width="54" height="22" rx="3" /><text class="d-text-alt" x="573" y="95" text-anchor="middle">b</text>
    <!-- Panel 3: Reduce-Scatter -->
    <rect class="d-box" x="14" y="132" width="300" height="108" rx="6" />
    <text class="d-text-accent" x="164" y="152" text-anchor="middle">Reduce-Scatter (sum + shard)</text>
    <text class="d-text-low" x="28" y="182">G0</text>
    <rect class="d-box-muted" x="52" y="166" width="66" height="22" rx="3" /><text class="d-text" x="85" y="181" text-anchor="middle">[a₀, a₁]</text>
    <text class="d-text-low" x="28" y="214">G1</text>
    <rect class="d-box-muted" x="52" y="198" width="66" height="22" rx="3" /><text class="d-text" x="85" y="213" text-anchor="middle">[b₀, b₁]</text>
    <line class="d-line-accent" x1="128" y1="193" x2="178" y2="193" marker-end="url(#coll-arr)" />
    <rect class="d-cell-hi" x="192" y="166" width="90" height="22" rx="3" /><text class="d-text-accent" x="237" y="181" text-anchor="middle">[a₀ + b₀]</text>
    <rect class="d-cell-alt" x="192" y="198" width="90" height="22" rx="3" /><text class="d-text-alt" x="237" y="213" text-anchor="middle">[a₁ + b₁]</text>
    <!-- Panel 4: All-to-All -->
    <rect class="d-box" x="326" y="132" width="300" height="108" rx="6" />
    <text class="d-text-alt" x="476" y="152" text-anchor="middle">All-to-All (transpose / MoE route)</text>
    <text class="d-text-low" x="340" y="182">G0</text>
    <rect class="d-cell-hi" x="364" y="166" width="38" height="22" rx="3" /><text class="d-text-accent" x="383" y="181" text-anchor="middle">a₀</text>
    <rect class="d-cell-alt" x="406" y="166" width="38" height="22" rx="3" /><text class="d-text-alt" x="425" y="181" text-anchor="middle">a₁</text>
    <text class="d-text-low" x="340" y="214">G1</text>
    <rect class="d-cell-hi" x="364" y="198" width="38" height="22" rx="3" /><text class="d-text-accent" x="383" y="213" text-anchor="middle">b₀</text>
    <rect class="d-cell-alt" x="406" y="198" width="38" height="22" rx="3" /><text class="d-text-alt" x="425" y="213" text-anchor="middle">b₁</text>
    <line class="d-line-accent" x1="454" y1="193" x2="494" y2="193" marker-end="url(#coll-arr)" />
    <rect class="d-cell-hi" x="506" y="166" width="46" height="22" rx="3" /><text class="d-text-accent" x="529" y="181" text-anchor="middle">a₀</text>
    <rect class="d-cell-hi" x="556" y="166" width="46" height="22" rx="3" /><text class="d-text-accent" x="579" y="181" text-anchor="middle">b₀</text>
    <rect class="d-cell-alt" x="506" y="198" width="46" height="22" rx="3" /><text class="d-text-alt" x="529" y="213" text-anchor="middle">a₁</text>
    <rect class="d-cell-alt" x="556" y="198" width="46" height="22" rx="3" /><text class="d-text-alt" x="579" y="213" text-anchor="middle">b₁</text>
  </svg>
  <figcaption>The four core NCCL collectives across two GPUs (G0, G1). Notice that All-Reduce is mathematically equivalent to Reduce-Scatter followed by All-Gather.</figcaption>
</figure>
