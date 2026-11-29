---
title: 'Fine-tuning eficiente em parâmetros (PEFT)'
summary: 'Adaptando modelos pré-treinados grandes ao congelar os pesos base e treinar apenas uma fração minúscula dos parâmetros.'
tags: ['training', 'adaptation']
created: 2026-11-28
updated: 2026-11-28
order: 90
draft: false
---

O fine-tuning completo atualiza todos os parâmetros de um modelo, exigindo VRAM não só para os pesos, mas também para gradientes, cópias mestras em FP32 e estados do otimizador Adam — facilmente $14$–$18$ bytes por parâmetro. O Parameter-Efficient Fine-Tuning (PEFT) congela a espinha dorsal pré-treinada e treina apenas uma fração minúscula dos pesos.

## PEFT (fine-tuning eficiente em parâmetros)

A família ampla de métodos de adaptação que mantêm $>99\%$ dos pesos base congelados e otimizam apenas pequenos módulos adicionados ou subconjuntos selecionados. Além de reduzir drasticamente a VRAM de treino, o PEFT barateia servir vários modelos especializados: um único modelo base compartilhado na memória da GPU pode trocar em tempo real dezenas de adaptadores de tarefa minúsculos, de alguns megabytes.

## LoRA (Low-Rank Adaptation)

Motivado pela observação empírica de que as atualizações de pesos específicas de tarefa vivem em uma "dimensão intrínseca" baixa, o LoRA congela uma matriz linear pré-treinada $W \in \mathbb{R}^{d \times k}$ e parametriza sua atualização $\Delta W$ como o produto de duas matrizes esguias de baixo posto $B \in \mathbb{R}^{d \times r}$ e $A \in \mathbb{R}^{r \times k}$, com posto $r \ll \min(d, k)$ (comumente $r = 8$ a $64$):

$$
h = W x + \frac{\alpha}{r} B A x
$$

A matriz $A$ é inicializada aleatoriamente (por exemplo, Kaiming uniforme) e $B$ é inicializada com **zero**, então $\Delta W = BA = 0$ no passo $0$ e o treino começa de forma idêntica ao checkpoint base. A constante de escala $\alpha / r$ desacopla a magnitude da atualização da escolha do posto.

Crucialmente, como a adição é linear, ao fim do treino você pode incorporar o adaptador diretamente ao peso base:

$$
W' = W + \frac{\alpha}{r} B A
$$

produzindo **zero latência ou FLOPs extras na inferência**. A prática recomendada em transformers modernos aplica LoRA a *todas* as camadas lineares (tanto as projeções de atenção $Q, K, V, O$ quanto as projeções gate/up/down da FFN), não apenas a $Q$ e $V$.

## QLoRA

Combina **quantização em 4 bits** do modelo base congelado com adaptadores LoRA treinados em BF16. O QLoRA introduziu dois truques importantes para economizar memória:

- **NF4 (NormalFloat de 4 bits)** — uma grade de quantização de 4 bits otimizada do ponto de vista da teoria da informação, espaçada para pesos de redes neurais com distribuição normal.
- **Quantização dupla** — quantizar as próprias constantes de escala de quantização por bloco (economizando mais ~0,4 bits por parâmetro), junto com otimizadores paginados para lidar com picos de ativação.

Durante os passes forward e backward, os pesos base em 4 bits são desquantizados em tempo real para BF16 nas multiplicações de matrizes, enquanto os gradientes fluem estritamente para as matrizes LoRA $A$ e $B$ em BF16. Isso permite fazer fine-tuning de um modelo de 70B em uma única GPU com muita VRAM (ou de um modelo de 7B–14B em uma GPU de consumidor).

<figure class="diagram">
  <svg viewBox="0 0 640 242" role="img" aria-label="Arquitetura de adaptador de baixo posto LoRA e QLoRA, mostrando o peso base congelado W ao lado das matrizes treináveis B e A e a fusão na inferência" data-pagefind-ignore>
    <defs>
      <marker id="lora-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="var(--text-mid)" />
      </marker>
      <marker id="lora-arr-acc" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="var(--accent)" />
      </marker>
    </defs>
    <!-- Left panel: Training (LoRA / QLoRA) -->
    <text class="d-text-hi" x="200" y="24" text-anchor="middle">Training: Frozen Base + Low-Rank Adapter</text>
    <!-- Input x at bottom -->
    <rect class="d-box" x="150" y="196" width="100" height="28" rx="5" />
    <text class="d-text-hi" x="200" y="214" text-anchor="middle">input x (k)</text>
    <!-- Split up -->
    <line class="d-line" x1="200" y1="196" x2="200" y2="180" />
    <circle cx="200" cy="180" r="3" fill="var(--text-mid)" />
    <path class="d-line" d="M 200,180 L 106,180 L 106,158" marker-end="url(#lora-arr)" />
    <path class="d-line-accent" d="M 200,180 L 298,180 L 298,166" marker-end="url(#lora-arr-acc)" />
    <!-- Frozen Base Matrix W -->
    <rect class="d-box-muted" x="46" y="72" width="120" height="82" rx="6" />
    <text class="d-text-hi" x="106" y="102" text-anchor="middle">Frozen W</text>
    <text class="d-text-low" x="106" y="120" text-anchor="middle">d × k (no grad)</text>
    <text class="d-text-alt" x="106" y="138" text-anchor="middle">QLoRA: NF4 → BF16</text>
    <!-- Trainable A (r x k) -->
    <rect class="d-box-accent" x="242" y="132" width="112" height="30" rx="5" />
    <text class="d-text-accent" x="298" y="151" text-anchor="middle">A (r × k) · init N</text>
    <!-- Narrow bottleneck rank r -->
    <line class="d-line-accent" x1="298" y1="132" x2="298" y2="112" marker-end="url(#lora-arr-acc)" />
    <text class="d-text-low" x="310" y="124">rank r</text>
    <!-- Trainable B (d x r) -->
    <rect class="d-box-accent" x="242" y="76" width="112" height="30" rx="5" />
    <text class="d-text-accent" x="298" y="95" text-anchor="middle">B (d × r) · init 0</text>
    <!-- Merge to Sum node -->
    <path class="d-line" d="M 106,72 L 106,52 L 182,52" marker-end="url(#lora-arr)" />
    <path class="d-line-accent" d="M 298,76 L 298,52 L 218,52" marker-end="url(#lora-arr-acc)" />
    <text class="d-text-low" x="258" y="45" text-anchor="middle">× α/r</text>
    <circle class="d-box-accent" cx="200" cy="52" r="14" /><text class="d-text-accent" x="200" y="57" text-anchor="middle" style="font-size: 15px;">+</text>
    <!-- Divider -->
    <line class="d-grid" x1="406" y1="18" x2="406" y2="230" />
    <!-- Right panel: Merged for Inference -->
    <text class="d-text-accent" x="524" y="24" text-anchor="middle">Inference: Merged</text>
    <text class="d-text-low" x="524" y="40" text-anchor="middle">zero latency overhead</text>
    <rect class="d-box-accent" x="450" y="72" width="148" height="82" rx="6" />
    <text class="d-text-hi" x="524" y="102" text-anchor="middle">W' = W + (α/r)BA</text>
    <text class="d-text-low" x="524" y="122" text-anchor="middle">single d × k matmul</text>
    <text class="d-text-accent" x="524" y="140" text-anchor="middle">exact same speed as base</text>
    <!-- Stats note -->
    <text class="d-text-low" x="524" y="184" text-anchor="middle">typical trainable params:</text>
    <text class="d-text-alt" x="524" y="202" text-anchor="middle">0.1% – 1% of base W</text>
    <text class="d-text-low" x="524" y="220" text-anchor="middle">or swap adapters per request</text>
  </svg>
  <figcaption>O LoRA congela W e aprende duas matrizes esguias A e B com posto de gargalo r ≪ d. O QLoRA armazena W congelada em NF4 de 4 bits e desquantiza em tempo real. No deploy, BA se incorpora a W sem overhead de execução.</figcaption>
</figure>

## DoRA (Weight-Decomposed Low-Rank Adaptation)

Decompõe cada matriz de pesos pré-treinada em um vetor de **magnitude** por coluna aprendido $m$ e uma matriz de **direção** normalizada $V / \|V\|_c$, aplicando LoRA apenas à atualização direcional enquanto aprende $m$ diretamente:

$$
W' = m \cdot \frac{W_0 + BA}{\|W_0 + BA\|_c}
$$

Análises empíricas mostraram que o fine-tuning completo muda magnitude e direção dos pesos de forma um tanto independente, enquanto o LoRA padrão as acopla fortemente; desacoplá-las aproxima o DoRA da qualidade do fine-tuning completo em posto baixo, mantendo a possibilidade de fusão na inferência.

## Prefix Tuning / Prompt Tuning

Congelam **todos** os pesos do modelo e otimizam, em vez disso, uma pequena sequência de vetores de embedding virtuais contínuos ("soft prompts") prefixados à sequência de entrada (Prompt Tuning) ou às chaves e valores em cada camada de atenção (Prefix Tuning). Ultrarrápidos de armazenar, mas hoje geralmente superados pelo LoRA em LLMs modernos, porque soft prompts consomem tokens da janela de contexto e têm desempenho pior que o LoRA em tarefas complexas.
