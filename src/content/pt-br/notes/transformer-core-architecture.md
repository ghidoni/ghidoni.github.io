---
title: 'Arquitetura central do transformer'
summary: 'Os componentes canônicos que formam um bloco transformer: atenção, mascaramento causal, FFNs e posicionamento da normalização.'
tags: ['architecture', 'transformers']
created: 2026-11-28
updated: 2026-11-28
order: 30
draft: false
---

Os blocos de construção canônicos que definem uma camada transformer. Quase todo modelo de fronteira moderno é uma pilha de blocos repetidos que alternam um mecanismo de mistura de tokens (atenção) com uma transformação por token (rede feed-forward), conectados por um fluxo residual e normalização.

## Transformer

Uma arquitetura de modelagem de sequências construída em torno de autoatenção e blocos feed-forward posição a posição, em vez de recorrência (RNNs) ou convoluções (CNNs).

Diferentemente das RNNs — que precisam processar os tokens sequencialmente, um passo de cada vez, durante o treino —, um transformer calcula a atenção em todas as posições em paralelo como multiplicações de matrizes densas, destravando a utilização moderna de GPU/TPU e escalando de forma limpa por ordens de magnitude em parâmetros e dados.

## Somente encoder, somente decoder e encoder-decoder

Os três layouts clássicos de transformer:

- **Encoder-only** (por exemplo, BERT, ModernBERT) usa atenção bidirecional sem máscara, de modo que cada token atende à sequência inteira. Adequado para embeddings, classificação e reranking de recuperação.
- **Decoder-only** (por exemplo, GPT, Llama, Claude, DeepSeek) aplica uma máscara causal para que cada token atenda apenas a si mesmo e aos tokens anteriores. Como a previsão do próximo token unifica geração, aprendizado em contexto e raciocínio, modelos decoder-only dominam os LLMs modernos.
- **Encoder-decoder** (por exemplo, o Transformer original, T5) codifica a entrada bidirecionalmente e gera a saída de forma autorregressiva via atenção cruzada. Ainda comum em reconhecimento de fala (Whisper) e em algumas arquiteturas de tradução ou multimodais.

## Autoatenção (atenção de produto escalar escalonado)

O mecanismo central de mistura de tokens que permite a cada token rotear e agregar dinamicamente informações de outros tokens da sequência. Cada vetor de entrada $x_i$ é projetado em três vetores — uma **Query** ($q_i$, "o que estou procurando?"), uma **Key** ($k_i$, "o que eu contenho?") e um **Value** ($v_i$, "que informação eu repasso?") — e combinados como:

$$
\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^\top + M}{\sqrt{d_k}}\right) V
$$

onde $Q, K, V \in \mathbb{R}^{L \times d_k}$ e $M$ é uma máscara de atenção opcional. O escalonamento por $1/\sqrt{d_k}$ mantém a variância dos produtos escalares próxima de $1$ à medida que a dimensão da cabeça $d_k$ cresce; sem ele, produtos escalares grandes empurram o softmax para regiões de saturação planas com gradientes próximos de zero.

## Mascaramento causal (máscara autorregressiva)

Em decoders autorregressivos, o token $t$ não pode espiar os tokens futuros $> t$ durante o treino paralelo. O mascaramento causal adiciona uma matriz triangular superior $M$ preenchida com $0$ na diagonal e abaixo dela e com $-\infty$ estritamente acima dela antes do softmax, levando todos os pesos de atenção futuros a exatamente $0$.

<figure class="diagram">
  <svg viewBox="0 0 640 248" role="img" aria-label="Fluxo tensorial da autoatenção de produto escalar escalonado e máscara de atenção causal triangular superior" data-pagefind-ignore>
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
  <figcaption>A autoatenção constrói uma matriz de escores L × L entre cada query e key, mascara as entradas futuras para −∞ em decoders causais, normaliza cada linha com softmax e calcula uma soma ponderada dos values V.</figcaption>
</figure>

## Atenção cruzada

Atenção em que as Queries vêm de uma sequência (por exemplo, tokens de texto do decoder) enquanto as Keys e os Values vêm de uma sequência diferente (por exemplo, estados ocultos do encoder, tokens de patches de imagem ou quadros de áudio). É a interface padrão para condicionar um decoder a um contexto externo em arquiteturas encoder-decoder e em algumas arquiteturas multimodais.

## Atenção multi-head (MHA)

Em vez de executar uma única passagem de atenção sobre todas as $d_{\text{model}}$ dimensões, a MHA projeta a entrada em $H$ cabeças paralelas de dimensão menor $d_k = d_{\text{model}} / H$, calcula a atenção de forma independente dentro de cada cabeça, concatena as saídas e aplica uma projeção de saída $W_O$:

$$
\text{MHA}(X) = \text{Concat}(\text{head}_1, \dots, \text{head}_H)\, W_O
$$

Cabeças diferentes se especializam espontaneamente — algumas rastreiam sintaxe local, outras resolvem correferência, copiam tokens anteriores (cabeças de indução) ou atendem a deslocamentos posicionais — com aproximadamente os mesmos FLOPs totais de uma atenção de cabeça única.

<figure class="diagram">
  <svg viewBox="0 0 640 202" role="img" aria-label="Atenção multi-head dividindo a dimensão oculta entre cabeças paralelas e projetando de volta com W_O" data-pagefind-ignore>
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
  <figcaption>A atenção multi-head divide a representação em H subespaços paralelos para que cada cabeça possa focar em uma relação distinta antes de W_O misturar suas saídas de volta ao fluxo residual.</figcaption>
</figure>

## Rede feed-forward (FFN / MLP)

Uma rede não linear posição a posição aplicada de forma idêntica e independente a cada vetor de token após a atenção. Em um transformer padrão, aproximadamente **dois terços de todos os parâmetros** ficam nas camadas FFN, que trabalhos empíricos de interpretabilidade associam ao armazenamento de associações factuais e conceitos aprendidos, enquanto a atenção roteia informações entre posições.

## Unidades lineares com portão (SwiGLU, GeGLU)

LLMs modernos substituíram a FFN clássica de duas camadas ($\text{ReLU}(xW_1)W_2$, com largura oculta $4\,d_{\text{model}}$) por um bloco **com portão** de três matrizes:

$$
\text{SwiGLU}(x) = \left(\text{SiLU}(x W_{\text{gate}}) \odot (x W_{\text{up}})\right) W_{\text{down}}
$$

Um ramo calcula características candidatas ($x W_{\text{up}}$) enquanto um ramo paralelo calcula um portão multiplicativo suave ($\text{SiLU}(x W_{\text{gate}})$). Para manter a contagem total de parâmetros e os FLOPs iguais aos de uma MLP de duas camadas com $4d$ apesar de ter três matrizes em vez de duas, a largura intermediária é normalmente definida como $\frac{8}{3} d_{\text{model}}$ (arredondada para um múltiplo amigável ao hardware, como 128 ou 256).

<figure class="diagram">
  <svg viewBox="0 0 640 226" role="img" aria-label="Comparação entre a FFN padrão de duas camadas e o bloco feed-forward com portão SwiGLU" data-pagefind-ignore>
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
  <figcaption>O SwiGLU divide a expansão em uma projeção de dados (W_up) e um portão multiplicativo aprendido (SiLU(x W_gate)), superando consistentemente MLPs padrão de duas camadas com a mesma contagem de parâmetros.</figcaption>
</figure>

## Pre-Norm vs. Post-Norm

Onde a normalização fica em relação à adição residual altera drasticamente a estabilidade do treino profundo:

- **Post-Norm** (Transformer original de 2017, BERT): $y = \text{Norm}(x + f(x))$. Como a normalização fica *dentro* do caminho residual principal, os gradientes são reescalados em cada camada, tornando modelos profundos frágeis sem warmup cuidadoso e taxas de aprendizado pequenas.
- **Pre-Norm** (GPT-2/3, Llama, Qwen, DeepSeek): $y = x + f(\text{Norm}(x))$. O fluxo residual permanece uma autoestrada identidade intocada da primeira à última camada, permitindo o treino estável de modelos com 100+ camadas (ao pequeno custo de precisar de uma camada de normalização final antes da LM head).

<figure class="diagram">
  <svg viewBox="0 0 640 242" role="img" aria-label="Comparação lado a lado da ligação de blocos transformer Post-Norm e Pre-Norm" data-pagefind-ignore>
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
  <figcaption>A Post-Norm coloca a normalização diretamente sobre o fluxo residual, amortecendo os gradientes ao longo da profundidade. A Pre-Norm move a RMSNorm para o ramo lateral, mantendo uma autoestrada identidade ininterrupta da entrada à saída.</figcaption>
</figure>

## QK-Norm

Aplicar normalização (tipicamente RMSNorm) de forma independente aos vetores Query e Key imediatamente antes de calcular $QK^\top$. Em modelos muito grandes ou execuções de treino longas, os logits de atenção podem crescer sem limite até o softmax colapsar em picos one-hot ("colapso da entropia da atenção") e disparar picos de perda; a QK-Norm limita as normas de query/key e estabiliza o treino com taxas de aprendizado mais altas.
