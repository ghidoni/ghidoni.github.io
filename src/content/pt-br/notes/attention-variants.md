---
title: 'Variantes de atenção e eficiência'
summary: 'Variantes arquiteturais e algorítmicas que atacam o custo computacional quadrático e os gargalos de memória do KV cache.'
tags: ['architecture', 'efficiency']
created: 2026-11-28
updated: 2026-11-28
order: 50
draft: false
---

A autoatenção multi-head padrão tem dois pontos de dor de scaling bem conhecidos: o compute e o tamanho da matriz de atenção crescem quadraticamente ($O(N^2)$) com o comprimento da sequência $N$ e, durante a decodificação autorregressiva, o KV cache cresce linearmente tanto com o comprimento da sequência quanto com o batch, até que a banda de memória se torne o gargalo. As variantes abaixo atacam um ou ambos os gargalos.

## Multi-Query Attention (MQA)

Compartilha uma **única** cabeça Key e uma **única** cabeça Value entre todas as $H$ cabeças Query ($n_{\text{kv}} = 1$). Isso reduz o tamanho do KV cache e a banda de memória por um fator de $H$ (por exemplo, $32\times$–$64\times$), acelerando drasticamente a decodificação de contexto longo, ao custo de uma pequena queda de qualidade e de instabilidade ocasional no treino em comparação com o MHA completo.

## Grouped-Query Attention (GQA)

O meio-termo prático entre MHA ($n_{\text{kv}} = H$) e MQA ($n_{\text{kv}} = 1$): as cabeças Query são particionadas em $G$ grupos (comumente $4$ ou $8$ cabeças query por grupo), e cada grupo compartilha uma cabeça Key e Value. O GQA retém quase toda a qualidade de modelagem do MHA enquanto corta o tamanho do KV cache em $4\times$–$8\times$, tornando-se o padrão em Llama, Qwen, Mistral e Gemma.

## Multi-Head Latent Attention (MLA)

Em vez de armazenar em cache vetores Key e Value completos por cabeça, o MLA (introduzido no DeepSeek-V2/V3) projeta o estado oculto de cada token em um **único vetor latente compacto de baixo posto** $c_t^{KV} \in \mathbb{R}^{d_c}$ (onde $d_c \ll n_{\text{heads}} \cdot d_{\text{head}}$) e armazena apenas $c_t^{KV}$ (mais uma pequena chave RoPE desacoplada).

Em tempo de inferência, as matrizes de projeção para cima $W^{UK}$ e $W^{UV}$ podem ser absorvidas algebricamente nas projeções de query e de saída ($W^Q$ e $W^O$), evitando materializar Keys e Values completos. O resultado é uma expressividade de nível MHA com um KV cache ainda menor do que o de um GQA agressivo.

<figure class="diagram">
  <svg viewBox="0 0 640 256" role="img" aria-label="Comparação de MHA, GQA, MQA e MLA mostrando o compartilhamento de cabeças query-KV e o tamanho do KV cache" data-pagefind-ignore>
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
  <figcaption>As caixas coloridas indicam o que precisa ser armazenado por token no KV cache. O GQA compartilha cabeças KV entre grupos de query; o MLA comprime todas as chaves e valores em um único vetor latente compacto c_KV.</figcaption>
</figure>

## Atenção de janela deslizante (atenção local)

Restringe cada token $t$ a prestar atenção apenas aos $W$ tokens mais recentes ($t - W + 1 \dots t$), limitando o compute de atenção a $O(N \cdot W)$ e a memória do KV cache a um buffer rotativo de tamanho fixo $W$. Empilhar $L$ camadas de janela deslizante ainda produz um campo receptivo teórico de $L \times W$ tokens, embora a informação precise saltar entre camadas em vez de viajar em um único passo.

## Atenção híbrida (local + global / atenção + SSM)

Intercala camadas locais baratas de janela deslizante ou de tempo linear (SSM/atenção linear) com camadas periódicas de atenção global completa (por exemplo, 3–5 camadas locais para cada 1 camada global, como em Gemma 2/3, Llama 4 e Jamba). As camadas locais lidam com sintaxe de curto alcance a baixo custo, enquanto as camadas globais funcionam como rodovias de memória de longo alcance para a recuperação de informações pontuais (needle retrieval).

## Atenção esparsa

Calcular atenção apenas sobre um subconjunto estruturado ou selecionado dinamicamente de pares de tokens em vez da matriz densa $N \times N$ — por exemplo, combinando janelas locais, tokens iniciais de "attention sink" e recuperação top-$k$ em nível de bloco (como Native Sparse Attention / DeepSeek Sparse Attention), para que o prefill e a decodificação de contexto longo escalem de forma subquadrática sem sacrificar a recuperação global.

<figure class="diagram">
  <svg viewBox="0 0 640 206" role="img" aria-label="Comparação de padrões de máscara de atenção 2D causal completa, janela deslizante, sink mais janela e block-sparse" data-pagefind-ignore>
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
  <figcaption>Padrões de atenção esparsa trocam a visibilidade densa de todos para todos por um custo linear ou subquadrático, preservando a estrutura local e as dependências globais importantes.</figcaption>
</figure>

## Atenção linear

Reformula a atenção usando um mapa de features de kernel $\phi$ ou uma atualização de estado recorrente para trocar a ordem das multiplicações de $(QK^\top)V$ ($O(N^2 d)$) para $Q(K^\top V)$ ($O(N d^2)$). Como $S_t = S_{t-1} + \phi(k_t)v_t^\top$ tem tamanho fixo $d \times d$, a decodificação consome memória e compute constantes $O(1)$ por passo. Variantes modernas com portões (Gated DeltaNet, GLA, RetNet) adicionam gates de decaimento dependentes dos dados para evitar sobrescrever o estado finito.

## FlashAttention (v1, v2, v3)

Um algoritmo de atenção **exato e ciente de IO (IO-aware)** — calcula a saída matematicamente idêntica à da atenção padrão sem qualquer aproximação, mas roda $2\times$–$4\times$ mais rápido e usa memória HBM $O(N)$ em vez de $O(N^2)$.

A atenção padrão tem como gargalo o tráfego de memória, não os FLOPs: ela escreve a enorme matriz de scores $N \times N$ $S = QK^\top$ na HBM lenta, lê de volta para o softmax, escreve $P$ na HBM e lê de novo para multiplicar por $V$. O FlashAttention, em vez disso, **fragmenta em tiles** $Q$, $K$ e $V$ em pequenos blocos que cabem na **SRAM** ultra-rápida no chip da GPU, funde $QK^\top$, mascaramento, **softmax online** (atualizando máximos e normalizadores de linha bloco a bloco) e $PV$ em um único kernel, e escreve de volta na HBM apenas a saída final $O$. O FlashAttention-2 melhorou o paralelismo de warp; o FlashAttention-3 explora o TMA assíncrono e os tensor cores de FP8 do Hopper.

<figure class="diagram">
  <svg viewBox="0 0 640 242" role="img" aria-label="Hierarquia de memória da GPU no FlashAttention mostrando o tiling de HBM para SRAM em comparação com o tráfego de HBM da atenção padrão" data-pagefind-ignore>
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
  <figcaption>O FlashAttention mantém os scores de atenção intermediários estritamente dentro da SRAM rápida no chip, fragmentando Q, K e V em tiles e atualizando as estatísticas do softmax online — cortando drasticamente o tráfego de HBM e permanecendo 100% exato.</figcaption>
</figure>

## Ring Attention

Estende a atenção exata a sequências de milhões de tokens que não cabem em uma única GPU. A sequência é dividida em blocos entre $P$ GPUs organizadas em um anel lógico: cada GPU mantém seu bloco de query local $Q_i$ e envia/recebe de forma assíncrona blocos Key-Value $(K_j, V_j)$ para o vizinho enquanto calcula FlashAttention local sobre o bloco atual. Quando as sequências são longas o suficiente, a comunicação fica completamente escondida atrás do compute.

<figure class="diagram">
  <svg viewBox="0 0 640 202" role="img" aria-label="Ring Attention em 4 GPUs circulando blocos KV enquanto mantém os blocos Q locais" data-pagefind-ignore>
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
  <figcaption>O Ring Attention fatia sequências longas entre P GPUs. Cada GPU mantém seu bloco Q local estacionário enquanto os blocos KV viajam pelo anel, sobrepondo transferências de rede com FlashAttention local.</figcaption>
</figure>
