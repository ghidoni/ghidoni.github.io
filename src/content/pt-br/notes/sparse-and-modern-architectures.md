---
title: 'Arquiteturas esparsas e modernas'
summary: 'Evoluções arquiteturais além dos transformers densos padrão: MoE, modelos de espaço de estados, LMs de difusão e backbones multimodais.'
tags: ['architecture', 'transformers']
created: 2026-11-28
updated: 2026-11-28
order: 60
draft: false
---

À medida que os modelos de fronteira escalaram além de dezenas de bilhões de parâmetros, ativar cada um dos pesos para cada token se tornou proibitivamente caro. As arquiteturas modernas desacoplam a capacidade do modelo do compute por token — ou substituem a atenção quadrática por completo em favor de modelagem de sequências em tempo linear.

## Modelo denso

Uma arquitetura padrão em que **100% dos parâmetros** são ativados em cada passe forward para cada token. Modelos densos são simples de treinar e servir (alta intensidade aritmética, sem overhead de roteamento), mas os FLOPs de treino e inferência escalam linearmente com a contagem total de parâmetros.

## Mixture of Experts (MoE)

Substitui a única FFN densa em cada bloco transformer por $E$ FFNs "especialistas" paralelas (de $8$ até $256+$) emparelhadas com um **roteador** leve e aprendido $g(x) = \text{softmax}(x W_r)$ que seleciona apenas os top-$k$ especialistas (comumente $k = 2$ a $8$) por token:

$$
y = \sum_{i \in \text{Top-}k(g(x))} g_i(x)\, \text{FFN}_i(x)
$$

Isso desacopla a **contagem total de parâmetros** (que governa o conhecimento de mundo armazenado e a capacidade de VRAM) dos **parâmetros ativos por token** (que governam FLOPs e latência). Por exemplo, um modelo MoE de 600B totais / 37B ativos custa aproximadamente os FLOPs de um modelo denso de 37B por token, retendo boa parte da capacidade de um modelo muito maior. O principal trade-off é a memória: todos os especialistas ainda precisam residir na VRAM, e o serving em múltiplas GPUs exige roteamento de tokens all-to-all.

## Roteador e balanceamento de carga

Sem restrições, um roteador MoE sofre de **colapso de roteamento** — um ciclo de feedback em que os ricos ficam mais ricos: um punhado de especialistas recebe a maior parte dos tokens, treina mais rápido e deixa os demais especialistas famintos, enquanto cria stragglers severos na GPU.

Classicamente, isso é mitigado por uma **loss auxiliar de balanceamento de carga** que penaliza contagens desiguais de tokens por especialista. Arquiteturas mais recentes (notadamente o DeepSeek-V3) usam **balanceamento sem loss auxiliar (auxiliary-loss-free)**: ajustando dinamicamente um termo de viés por especialista no score de roteamento (para cima nos especialistas subcarregados, para baixo nos sobrecarregados) sem poluir o gradiente principal de modelagem de linguagem.

## Especialistas de granularidade fina e compartilhados

Os designs modernos de MoE melhoram a especialização em relação a layouts grosseiros de 8 especialistas com dois refinamentos:

- **Especialistas de granularidade fina** dividem o mesmo orçamento total de FFN em muitos especialistas menores (por exemplo, 64–256 especialistas pequenos com top-6 ou top-8 ativos), multiplicando o número de combinações possíveis de especialistas por token.
- **Especialistas compartilhados** mantêm 1–2 especialistas sempre ativos para cada token, para que padrões linguísticos universais (sintaxe, pontuação, raciocínio comum) vivam em um só lugar em vez de serem duplicados redundantemente entre os especialistas roteados.

<figure class="diagram">
  <svg viewBox="0 0 640 246" role="img" aria-label="Bloco de Mixture of Experts mostrando o roteamento de tokens para especialistas esparsos top-k mais um especialista compartilhado sempre ativo" data-pagefind-ignore>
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
  <figcaption>Para cada token, o roteador ativa apenas os especialistas roteados top-k (ponderados pelos scores de gating gᵢ) e os soma a um especialista compartilhado sempre ativo, mantendo os FLOPs por token baixos enquanto escala a capacidade total.</figcaption>
</figure>

## Modelos de espaço de estados (SSM / Mamba)

Arquiteturas de sequência derivadas de sistemas dinâmicos lineares de tempo contínuo discretizados em uma recorrência:

$$
h_t = \bar{A}_t h_{t-1} + \bar{B}_t x_t, \qquad y_t = C_t h_t
$$

No **Mamba** (SSM seletivo), as matrizes de transição $(\bar{A}_t, \bar{B}_t, C_t)$ dependem do token de entrada $x_t$, permitindo que o modelo lembre ou esqueça seletivamente informações em um **estado recorrente de tamanho fixo** $h_t$. Isso proporciona treino paralelizável $O(N)$ (via varreduras paralelas cientes do hardware) e memória e compute constantes $O(1)$ por token decodificado — embora SSMs puros tenham dificuldade leve em recall associativo exato ("copie este código de 10 dígitos de 50K tokens atrás"), o que motiva modelos híbridos de SSM + atenção.

<figure class="diagram">
  <svg viewBox="0 0 640 198" role="img" aria-label="Comparação da memória crescente do KV cache em transformers versus o estado recorrente de tamanho fixo em Modelos de Espaço de Estados" data-pagefind-ignore>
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
  <figcaption>Transformers mantêm um registro explícito e sem perdas de cada token passado no KV cache. Os SSMs comprimem o histórico em um estado de tamanho fixo h_t, trocando o recall exato e literal por um custo de decodificação constante.</figcaption>
</figure>

## Modelos de linguagem por difusão

Modelos generativos não autorregressivos ou em bloco que produzem texto partindo de uma sequência de tokens `[MASK]` e removendo ruído iterativamente de vários tokens em paralelo ao longo de $K$ passos de refinamento. Como geram muitos tokens por passe forward e prestam atenção bidirecionalmente dentro de um bloco, os LMs de difusão prometem throughput de geração muito maior para edição de código e saídas estruturadas, permanecendo uma fronteira ativa em comparação com os modelos autorregressivos.

## Transformers multimodais (VLM / multimodal nativo)

Modelos que processam e/ou emitem múltiplas modalidades — texto, imagens, áudio e vídeo — dentro de um único backbone transformer.

- **Vision-Language Models (VLMs)** normalmente codificam uma imagem com um Vision Transformer (ViT) em uma sequência de patch embeddings, passam-nos por um projetor MLP leve até a dimensão oculta do LLM $d_{\text{model}}$, e os intercalam diretamente com tokens de texto.
- Modelos **nativos / multimodais unificados** treinam de ponta a ponta em tokens discretos ou contínuos para todas as modalidades, suportando entrada *e* saída intercaladas (por exemplo, gerar imagens ou fala nativamente junto com texto).
