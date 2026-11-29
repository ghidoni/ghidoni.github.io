---
title: 'Hardware, compute e sistemas distribuídos'
summary: 'Fundamentos de hardware de GPU, análise de roofline, fusão de kernels e estratégias de paralelismo multi-GPU.'
tags: ['systems', 'hardware']
created: 2026-11-28
updated: 2026-11-28
order: 120
draft: false
---

A engenharia moderna de LLMs é inseparável da física do hardware. Saber se uma carga de trabalho é limitada por computação, largura de banda de memória ou comunicação de rede explica quase toda escolha de arquitetura e de design de serving nos transformers modernos.

## FLOPs vs. FLOPS

- **FLOPs** (`s` minúsculo) conta o total de operações de ponto flutuante exigidas por um algoritmo (por exemplo, um passe forward denso de transformer $\approx 2N$ FLOPs por token; um passo completo de treinamento $\approx 6N$ FLOPs por token para um modelo com $N$ parâmetros ativos).
- **FLOPS** (`S` maiúsculo, ou **FLOP/s**) mede o throughput de computação do hardware — operações executadas por segundo (por exemplo, uma NVIDIA H100 entrega $\sim 989\text{ TFLOPS}$ densos em BF16 e $\sim 1{,}979\text{ TFLOPS}$ densos em FP8).

## Intensidade aritmética e modelo roofline

**Intensidade aritmética** é a razão entre trabalho de computação e movimento de memória de um kernel:

$$
I = \frac{\text{FLOPs realizados}}{\text{Bytes lidos/escritos da HBM}} \quad \left[\text{FLOPs / Byte}\right]
$$

Todo acelerador tem um **ponto de inflexão** (ridge point) igual a $\frac{\text{FLOP/s de pico}}{\text{Largura de banda da HBM}}$ (por exemplo, $\frac{989\text{ TFLOP/s}}{3.35\text{ TB/s}} \approx 295\text{ FLOPs/Byte}$ em uma H100 em BF16):

- Abaixo do ponto de inflexão ($I < I_{\text{ridge}}$), o kernel é **limitado pela largura de banda de memória** — os Tensor Cores ficam ociosos esperando bytes da HBM (decodificação clássica com batch único, operações element-wise, RMSNorm).
- Acima do ponto de inflexão ($I > I_{\text{ridge}}$), o kernel é **limitado por computação** — o desempenho bate no teto plano de computação do hardware (**treinamento**, GEMMs com batch grande, **prefill** longo).

<figure class="diagram">
  <svg viewBox="0 0 640 242" role="img" aria-label="Gráfico log-log do modelo roofline mostrando a inclinação da largura de banda de memória, o ponto de inflexão, o teto de computação e as posições de decodificação versus prefill" data-pagefind-ignore>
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
  <figcaption>O modelo roofline separa kernels limitados pela largura de banda de memória (à esquerda do ponto de inflexão, como a decodificação com batch único) de kernels limitados por computação (à direita, como prefill e treinamento). O batching empurra a decodificação para a direita, subindo a inclinação.</figcaption>
</figure>

## HBM vs. SRAM

GPUs apresentam uma hierarquia de memória de dois níveis acentuada:

- **HBM (High Bandwidth Memory)** é a VRAM principal da GPU: grande capacidade ($80$–$192\text{ GB}$ por chip) com largura de banda de múltiplos TB/s ($\sim 3.3$–$8\text{ TB/s}$), mas ainda muito mais lenta que os núcleos de computação.
- **SRAM (memória compartilhada on-chip / L1 / registradores)** fica diretamente ao lado dos Tensor Cores: minúscula ($\sim 20$–$50\text{ MB}$ no total entre todas as SMs), mas cerca de **$10\times$ mais rápida** em largura de banda ($\sim 20$–$35\text{ TB/s}$) e com latência ordens de magnitude menor.

Quase toda otimização moderna de GPU (FlashAttention, fusão de kernels, tiling de pesos) existe para maximizar a reutilização de dados dentro da SRAM e minimizar as idas e voltas à HBM.

<figure class="diagram">
  <svg viewBox="0 0 640 166" role="img" aria-label="Hierarquia de memória de GPU comparando Tensor Cores, SRAM on-chip rápida e minúscula, e HBM grande e mais lenta" data-pagefind-ignore>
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
  <figcaption>O throughput de computação da GPU supera a largura de banda da HBM em centenas de vezes. Kernels de alto desempenho fazem o staging de tiles na SRAM on-chip rápida para manter os Tensor Cores alimentados.</figcaption>
</figure>

## MFU (Model FLOPs Utilization)

A razão entre os **FLOP/s úteis de modelo observados** (calculados a partir da fórmula teórica $6ND$ dividida pelo tempo de passo em tempo de relógio) e o **FLOP/s de pico anunciado** do cluster de GPUs. Diferentemente da utilização de hardware (que conta recomputação e padding desperdiçados), a MFU mede a verdadeira eficiência de treinamento de ponta a ponta; execuções de LLM em larga escala bem projetadas normalmente alcançam **35%–55% de MFU** em modelos densos.

## Fusão de kernels (Triton, CUDA)

Combinar múltiplas operações consecutivas limitadas por memória (por exemplo, `residual add → RMSNorm → RoPE` ou `SiLU(gate) * up`) em um **único kernel de GPU**. Em vez de ler e escrever tensores intermediários de ida e volta na HBM entre cada operação do PyTorch, kernels fundidos (escritos via `torch.compile`, Triton ou CUDA) mantêm os valores intermediários em registradores/SRAM — muitas vezes acelerando camadas não-GEMM em $3\times$–$5\times$.

## Paralelismo de dados (DDP)

Replicar o modelo inteiro em cada GPU, alimentando cada GPU com um shard distinto do batch de treinamento e calculando a média dos gradientes entre as GPUs via `All-Reduce` antes de cada passo do otimizador. Simples e rápido, mas só funciona quando o modelo inteiro, os gradientes e os estados do otimizador cabem em uma única GPU.

## Paralelismo de dados fragmentado (ZeRO / FSDP)

Elimina as cópias redundantes de memória do DDP particionando o estado de treinamento entre $N_{\text{dp}}$ GPUs de paralelismo de dados:

- **ZeRO-1** fragmenta os estados do otimizador (redução de memória de $4\times$).
- **ZeRO-2** fragmenta os estados do otimizador + gradientes (redução de $8\times$).
- **ZeRO-3 / FSDP (Fully Sharded Data Parallel)** fragmenta os estados do otimizador, os gradientes *e* os pesos do modelo — buscando os pesos de cada camada via `All-Gather` imediatamente antes do uso, descartando-os depois e sincronizando os gradientes via `Reduce-Scatter`.

## Paralelismo de tensor (TP)

Dividir matrizes de peso individuais entre GPUs (por exemplo, primeira camada linear paralela por colunas seguida de segunda camada linear paralela por linhas, como no Megatron-LM) para que as GPUs computem conjuntamente cada camada individual em paralelo. Como o TP exige duas sincronizações `All-Reduce` (ou `Reduce-Scatter` + `All-Gather`) *por camada de transformer*, ele quase sempre é restrito a um único nó NVLink de alta largura de banda (tipicamente $\text{TP} \le 8$).

## Paralelismo de pipeline (PP)

Particionar as camadas do transformer sequencialmente entre GPUs ou nós (por exemplo, camadas 1–20 no nó 0, 21–40 no nó 1) e transmitir micro-batches pelos estágios, de modo que a comunicação só ocorra nas fronteiras dos estágios (transferências minúsculas de ativações ponto a ponto). Escalonamentos intercalados como **1F1B** (um forward, um backward) e **DualPipe** minimizam as **bolhas de pipeline** ociosas de partida/encerramento.

## Paralelismo de contexto (CP) e paralelismo de sequência (SP)

- **Paralelismo de sequência (SP)** combina com o paralelismo de tensor para fragmentar as ativações de LayerNorm, RMSNorm e Dropout ao longo do eixo da sequência, de modo que a memória de ativações também encolhe por $1/\text{TP}$.
- **Paralelismo de contexto (CP)** divide sequências ultra-longas (por exemplo, $128\text{K}$–$1\text{M}$ tokens) entre GPUs para o modelo *inteiro*, incluindo a atenção (comumente via Ring Attention ou Ulysses All-to-All head switching).

## Paralelismo de especialistas (EP)

Colocar especialistas de MoE distintos em GPUs diferentes. Depois que o roteador escolhe os top-$k$ especialistas por token, um despacho **`All-to-All`** envia os tokens para as GPUs que hospedam seus especialistas atribuídos, executa as FFNs de especialistas localmente, e um segundo `All-to-All` devolve as saídas para a GPU de origem de cada token.

<figure class="diagram">
  <svg viewBox="0 0 640 250" role="img" aria-label="Grade de 6 painéis comparando o que é particionado entre GPUs em DDP, FSDP/ZeRO, Tensor, Pipeline, Contexto e Expert parallelism" data-pagefind-ignore>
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
  <figcaption>Treinamento em larga escala combina múltiplos eixos ("paralelismo 4D/5D"): TP dentro de nós NVLink rápidos, PP e EP entre nós, CP para contextos ultra-longos e FSDP entre réplicas de paralelismo de dados.</figcaption>
</figure>

## Comunicações coletivas (All-Reduce, All-Gather, Reduce-Scatter, All-to-All)

As quatro primitivas de rede multi-GPU (executadas pelo NCCL sobre NVLink, InfiniBand ou RoCE) que sustentam toda estratégia de treinamento e serving distribuído:

- **All-Reduce** soma tensores entre todas as $P$ GPUs e escreve o resultado somado idêntico de volta em cada GPU (usado em DDP e TP; implementado por baixo dos panos como `Reduce-Scatter` seguido de `All-Gather`).
- **All-Gather** concatena o shard local de cada GPU no tensor completo em cada GPU (usado pelo FSDP/ZeRO-3 para montar os pesos das camadas).
- **Reduce-Scatter** soma tensores entre GPUs e dispersa fatias distintas da soma para cada GPU (usado pelo FSDP para sincronizar e fragmentar gradientes em um único passe).
- **All-to-All** transpõe dados entre GPUs, de modo que a GPU $i$ envia a fatia $j$ para a GPU $j$ (a primitiva central para Expert Parallelism em MoE e para Context Parallelism com Ulysses).

<figure class="diagram">
  <svg viewBox="0 0 640 248" role="img" aria-label="Diagrama de 4 painéis ilustrando All-Reduce, All-Gather, Reduce-Scatter e All-to-All entre duas GPUs" data-pagefind-ignore>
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
  <figcaption>As quatro coletivas centrais do NCCL entre duas GPUs (G0, G1). Note que All-Reduce é matematicamente equivalente a Reduce-Scatter seguido de All-Gather.</figcaption>
</figure>
