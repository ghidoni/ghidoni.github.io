---
title: 'Inferência, decodificação e serving'
summary: 'Como modelos treinados geram tokens com eficiência em escala: prefill vs. decode, KV cache, batching e otimizações de serving.'
tags: ['inference', 'systems']
created: 2026-11-16
updated: 2026-11-28
order: 100
draft: false
---

Servir um transformer treinado com eficiência é um problema de sistemas muito diferente de treiná-lo. A inferência autorregressiva se divide em duas fases com gargalos de hardware opostos, e os motores de serving modernos (vLLM, SGLang, TensorRT-LLM) giram em torno de gerenciar a memória do KV cache e o agendamento de batch de forma limpa nas duas.

## Geração autorregressiva

Produzir a saída sequencialmente, um token de cada vez: dados os tokens do prompt $x_1 \dots x_p$, o modelo prevê $x_{p+1}$, o anexa ao contexto, prevê $x_{p+2}$ e repete até atingir um token de fim de sequência (`EOS`) ou o comprimento máximo. Como cada token depende do que acabou de ser amostrado, a geração é inerentemente sequencial.

## Prefill (processamento do prompt)

A fase inicial da inferência que processa **todos os $L$ tokens do prompt de entrada em paralelo** em um único passe forward para produzir o primeiro token de saída e popular o KV cache. Como todos os tokens do prompt são conhecidos de antemão, as projeções de peso se tornam grandes multiplicações matriz–matriz (GEMMs) com alta intensidade aritmética, tornando o prefill **limitado por computação** e o principal determinante do time-to-first-token (TTFT).

## Decodificação (geração de tokens)

A fase seguinte, que gera os tokens de saída um de cada vez, cada passo fazendo atenção sobre todos os tokens já armazenados em cache. Como apenas um novo token por requisição ativa entra em cada camada, as projeções lineares encolhem para multiplicações matriz–vetor (GEMVs) em batch sizes pequenos: a GPU passa a maior parte do tempo transmitindo os pesos do modelo e o KV cache da HBM em vez de saturar os Tensor Cores, tornando a decodificação **limitada pela largura de banda de memória** e a determinante da latência entre tokens (TPOT).

## KV cache

Um buffer na VRAM que armazena as Keys e Values calculadas para cada token passado em todas as camadas, para que os passos de decodificação evitem recomputar a atenção sobre todo o histórico. Sua pegada de memória cresce linearmente com o batch size $B$ e o comprimento de contexto $L$:

$$
\text{bytes} \approx 2 \times n_{\text{layers}} \times n_{\text{kv-heads}} \times d_{\text{head}} \times L \times B \times \text{bytes por elemento}
$$

Em comprimentos de contexto longos ou alta concorrência, o KV cache — e não os pesos do modelo — se torna o principal gargalo de memória que limita o throughput.

<figure class="diagram">
  <svg viewBox="0 0 640 232" role="img" aria-label="Comparação entre prefill paralelo limitado por computação e decodificação sequencial limitada pela largura de banda de memória, com KV cache" data-pagefind-ignore>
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
  <figcaption>O prefill processa todos os tokens do prompt simultaneamente em GEMMs densos limitados por computação. A decodificação gera um token por passo, com gargalo na transmissão dos pesos do modelo e do KV cache crescente a partir da HBM.</figcaption>
</figure>

## TTFT, TPOT / ITL e throughput

As três métricas centrais que governam os SLAs de serving de LLM:

- **TTFT (Time to First Token)** — latência desde a chegada da requisição até o primeiro token de saída chegar de volta (governada por enfileiramento + prefill).
- **TPOT / ITL (Time Per Output Token / Inter-Token Latency)** — atraso médio entre tokens gerados consecutivos (governado pela largura de banda na decodificação; por exemplo, $20\text{ ms} = 50\text{ tok/s}$ por usuário).
- **Throughput** — total de tokens/segundo gerados em todas as requisições concorrentes em uma GPU (maximizado por batches maiores, que trocam isso por um TPOT ligeiramente maior).

## Estratégias de amostragem (greedy, temperature, top-k, top-p, min-p)

Regras para transformar os logits de saída $z$ no próximo token discreto:

- **Decodificação greedy** escolhe deterministicamente $\arg\max_i z_i$ (equivalente a $\tau \to 0$). Rápida e reprodutível, mas propensa a texto sem graça ou repetitivo em geração aberta.
- **Temperatura ($\tau$)** divide os logits antes do softmax: $p_i \propto \exp(z_i / \tau)$. $\tau$ baixo ($< 1$) concentra a probabilidade nos tokens do topo; $\tau$ alto ($> 1$) achata a curva para mais diversidade.
- **Top-$k$** restringe a amostragem aos $k$ tokens de maior probabilidade. Simples, mas inflexível quando a distribuição é muito pontiaguda (inclui lixo) ou muito achatada (corta escolhas válidas).
- **Top-$p$ (amostragem nucleus)** mantém o menor conjunto de tokens do topo cuja probabilidade acumulada atinge $p$ (por exemplo, $0.9$), adaptando o tamanho do conjunto dinamicamente à confiança do modelo.
- **Min-$p$** mantém todo token cuja probabilidade seja pelo menos $p_{\min} \cdot p_{\max}$ (em relação à probabilidade do token do topo), podando de forma limpa o ruído da cauda de baixa probabilidade mesmo em temperaturas mais altas.

<figure class="diagram">
  <svg viewBox="0 0 640 218" role="img" aria-label="Barras ordenadas de probabilidade do próximo token mostrando como top-k, top-p e min-p truncam a cauda de baixa probabilidade" data-pagefind-ignore>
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
  <figcaption>Amostradores de truncamento zeram os tokens da cauda de baixa probabilidade antes de renormalizar: o top-k corta em uma contagem fixa, o top-p corta em uma massa de probabilidade acumulada e o min-p corta em relação à confiança do token do topo.</figcaption>
</figure>

## Busca em feixe (beam search)

Uma busca determinística que acompanha, em paralelo a cada passo, as top-$B$ sequências parciais de maior log-probabilidade acumulada em vez de amostrar um único caminho. Valiosa em tarefas restritas de sequência para sequência (tradução automática, transcrição de fala), embora raramente usada em chat aberto com LLMs porque amplifica formulações repetitivas de alta verossimilhança e multiplica a memória do KV cache por $B$.

## PagedAttention

Motores de serving ingênuos pré-alocam um único buffer contíguo de VRAM do comprimento máximo de contexto $L_{\max}$ para cada requisição, desperdiçando 60%–80% da memória de KV em fragmentação interna e folga não usada. O **PagedAttention** (introduzido pelo vLLM) toma emprestada a paginação de memória virtual dos sistemas operacionais: a sequência lógica de KV de cada requisição é dividida em **blocos** de tamanho fixo (por exemplo, 16 tokens por bloco), mapeados por meio de uma tabela de blocos para páginas físicas não contíguas de memória da GPU, alocadas sob demanda.

Isso reduz o desperdício de memória de KV para menos de 4% e torna trivial o **compartilhamento de prefixo com copy-on-write** — várias requisições que compartilham um prompt de sistema simplesmente apontam suas tabelas de blocos lógicas para exatamente as mesmas páginas físicas de KV.

<figure class="diagram">
  <svg viewBox="0 0 640 226" role="img" aria-label="Mapeamento do PagedAttention de blocos lógicos de KV de duas requisições para blocos físicos não contíguos de memória da GPU, com páginas de prefixo compartilhadas" data-pagefind-ignore>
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
  <figcaption>O PagedAttention mapeia blocos lógicos de sequência para páginas físicas livres arbitrárias por meio de uma tabela de blocos, eliminando a fragmentação e permitindo que várias requisições compartilhem páginas de prefixo idênticas com contagem de referências.</figcaption>
</figure>

## Batching contínuo (in-flight batching)

No **batching estático** ingênuo, toda requisição de um batch precisa esperar a resposta mais longa terminar antes que qualquer slot da GPU seja liberado — deixando a maioria dos slots ociosa. O **batching contínuo** agenda no nível da *iteração* (token único): no momento em que qualquer requisição emite `EOS`, ela sai imediatamente e uma requisição da fila desliza para o seu slot no passe forward seguinte, muitas vezes aumentando o throughput de serving em $5\times$–$10\times$.

## Prefill em chunks (chunked prefill)

Quando uma nova requisição com um prompt enorme (por exemplo, 32K tokens) entra em um motor de batching contínuo, executar seu prefill inteiro de uma vez trava todo usuário ativo em decodificação por segundos (bloqueio de cabeça de fila). O **prefill em chunks** fatia prompts longos em chunks menores de tokens (por exemplo, 512–2048 tokens) e empacota cada chunk na mesma iteração junto com os tokens de decodificação ativos — mantendo a latência entre tokens suave enquanto aumenta a utilização da GPU ao misturar prefill limitado por computação com decodificação limitada por memória.

<figure class="diagram">
  <svg viewBox="0 0 640 218" role="img" aria-label="Linha do tempo comparando o desperdício ocioso do batching estático com o batching contínuo com prefill em chunks" data-pagefind-ignore>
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
  <figcaption>O batching contínuo aposenta sequências concluídas imediatamente e preenche os slots liberados no passo seguinte. O prefill em chunks quebra novos prompts longos (P3a, P3b) em pedaços pequenos, acoplados às iterações de decodificação ativas.</figcaption>
</figure>

## Cache de prefixo (cache de prompt)

Reter os blocos de KV cache já computados na VRAM da GPU (ou na RAM do host), indexados por hash de prefixo de tokens (por exemplo, o RadixAttention do SGLang ou o cache de prefixo automático do vLLM). Sempre que requisições subsequentes começam com o mesmo prompt de sistema, definições de ferramentas, exemplos few-shot ou histórico de conversa multi-turno, o prefill pula completamente o prefixo em cache — cortando o TTFT e os custos de compute do prefill em até $10\times$.

## Prefill e decodificação desagregados

Separar prefill e decodificação em **pools de GPU dedicados** (por exemplo, nós de prefill otimizados para computação/paralelismo de tensor e nós de decodificação otimizados para largura de banda de memória e batch size alto). Quando um worker de prefill termina de processar um prompt, ele transfere o KV cache resultante por interconexões de alta velocidade (InfiniBand / RDMA / NVLink) para um worker de decodificação, evitando que rajadas de prefill causem jitter de latência na decodificação.

<figure class="diagram">
  <svg viewBox="0 0 640 166" role="img" aria-label="Arquitetura de serving desagregado separando o pool de GPUs de prefill do pool de GPUs de decodificação com transferência de KV cache" data-pagefind-ignore>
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
  <figcaption>Desagregar prefill e decodificação em pools de GPU separados permite que cada fase escolha seu paralelismo e batch size ideais sem que rajadas de prefill travem os fluxos de decodificação ativos.</figcaption>
</figure>

## Decodificação especulativa

Como a decodificação é limitada pela largura de banda de memória, verificar $k + 1$ tokens em paralelo por meio de um modelo alvo grande custa quase exatamente o mesmo tempo de relógio que gerar $1$ token (a GPU lê os pesos do modelo da HBM uma vez, de qualquer forma).

A **decodificação especulativa** explora isso usando um **modelo draft** minúsculo e rápido (ou cabeças draft leves como **EAGLE** / **Medusa**, ou buscas n-gram no prompt) para propor $k$ tokens candidatos sequencialmente, e então alimenta todos os $k$ drafts no modelo alvo para um **único passe de verificação paralelo**. Um passo modificado de amostragem por rejeição aceita o prefixo válido mais longo mais um token bônus — garantindo que a distribuição de saída seja **matematicamente idêntica** à do modelo alvo, enquanto entrega ganhos de velocidade de $2\times$–$3.5\times$ em tempo de relógio.

<figure class="diagram">
  <svg viewBox="0 0 640 218" role="img" aria-label="Passo de decodificação especulativa mostrando o modelo draft rápido propondo 4 tokens e o modelo alvo grande verificando todos em um único passe paralelo" data-pagefind-ignore>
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
  <figcaption>A decodificação especulativa troca compute ocioso da GPU durante a decodificação limitada por memória para verificar vários tokens propostos simultaneamente, rendendo ganhos de 2–3× sem nenhuma mudança na distribuição de saída do modelo alvo.</figcaption>
</figure>

## Decodificação restrita (saída estruturada)

Impor garantias sintáticas (esquemas JSON, regexes, gramáticas SQL) no momento da decodificação, compilando a gramática em uma máquina de estados finitos ou autômato de pilha e mascarando todos os logits de tokens gramaticalmente inválidos para $-\infty$ antes da amostragem em cada passo. Os motores de serving modernos pré-computam as máscaras de tokens offline, de modo que a imposição da gramática adiciona uma sobrecarga de latência quase nula.
