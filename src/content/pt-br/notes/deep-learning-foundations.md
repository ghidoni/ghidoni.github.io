---
title: 'Fundamentos de aprendizado profundo'
summary: 'Blocos de construção centrais de redes neurais compartilhados entre arquiteturas antes da especialização em transformers.'
tags: ['foundations', 'deep-learning']
created: 2026-11-28
updated: 2026-11-28
order: 10
draft: false
---

Conceitos centrais compartilhados entre redes neurais antes da especialização em transformers. Todo mecanismo de um modelo de linguagem moderno — atenção, blocos feed-forward, estabilidade de treino e scaling — repousa sobre essas primitivas.

## Tensor

Um array multidimensional de números que generaliza escalares (0D), vetores (1D) e matrizes (2D) para uma ordem arbitrária. Entradas, ativações intermediárias, gradientes e pesos são todos armazenados e manipulados como tensores.

Em transformers, a forma de ativação mais comum é $(B, L, d_{\text{model}})$: tamanho do batch $B$, comprimento de sequência $L$ e dimensão oculta $d_{\text{model}}$. A atenção multi-head reorganiza esse último eixo na forma $(B, H, L, d_{\text{head}})$, enquanto os pesos de projeção linear são matrizes 2D de forma $(d_{\text{in}}, d_{\text{out}})$.

## Parâmetros (pesos e vieses)

Valores numéricos aprendíveis ajustados durante o treino para minimizar a função de perda. Quando um modelo é descrito como "7B" ou "70B", esse número é sua contagem total de parâmetros.

Os parâmetros governam tanto a **capacidade** quanto o **consumo de memória**: armazenar apenas os pesos em BF16 ocupa $2$ bytes por parâmetro ($\approx 14\text{ GB}$ para um modelo de 7B), enquanto treinar com AdamW e cópias mestras em FP32 multiplica isso várias vezes. Muitos transformers modernos omitem termos de viés aditivos nas camadas lineares para simplificar os kernels sem perda de qualidade.

## Função de ativação

Uma função não linear aplicada elemento a elemento após as projeções lineares. Sem uma não linearidade, empilhar qualquer número de multiplicações de matrizes colapsa matematicamente em uma única transformação linear, impedindo a rede de modelar funções complexas.

As primeiras redes profundas se padronizaram na **ReLU** ($\max(0, x)$), que é rápida e evita saturação para entradas positivas, mas produz gradiente exatamente zero para todo $x < 0$ ("neurônios mortos"). Transformers modernos preferem ativações suaves e não monotônicas que permitem a passagem de um pequeno sinal negativo:

- **GELU** (Gaussian Error Linear Unit) — pondera as entradas pela probabilidade normal padrão acumulada, $x \cdot \Phi(x)$; padrão em BERT e GPT-2/3.
- **SiLU / Swish** — definida como $\text{SiLU}(x) = x \cdot \sigma(x)$; amplamente usada dentro dos blocos feed-forward SwiGLU modernos (Llama, Qwen, DeepSeek).

<figure class="diagram">
  <svg viewBox="0 0 640 250" role="img" aria-label="Gráfico comparando as funções de ativação ReLU, GELU e SiLU" data-pagefind-ignore>
    <!-- Grid lines -->
    <g class="d-grid">
      <line x1="56" y1="26" x2="436" y2="26" />
      <line x1="56" y1="62" x2="436" y2="62" />
      <line x1="56" y1="98" x2="436" y2="98" />
      <line x1="56" y1="134" x2="436" y2="134" />
      <line x1="56" y1="206" x2="436" y2="206" />
      <line x1="56" y1="26" x2="56" y2="206" />
      <line x1="103.5" y1="26" x2="103.5" y2="206" />
      <line x1="151" y1="26" x2="151" y2="206" />
      <line x1="198.5" y1="26" x2="198.5" y2="206" />
      <line x1="293.5" y1="26" x2="293.5" y2="206" />
      <line x1="341" y1="26" x2="341" y2="206" />
      <line x1="388.5" y1="26" x2="388.5" y2="206" />
      <line x1="436" y1="26" x2="436" y2="206" />
    </g>
    <!-- Axes -->
    <g class="d-axis">
      <line x1="56" y1="170" x2="442" y2="170" />
      <line x1="246" y1="20" x2="246" y2="208" />
    </g>
    <!-- Axis ticks -->
    <g class="d-text-low" text-anchor="middle">
      <text x="56" y="224">-4</text>
      <text x="151" y="224">-2</text>
      <text x="246" y="224">0</text>
      <text x="341" y="224">2</text>
      <text x="436" y="224">4</text>
      <text x="444" y="174" text-anchor="start">x</text>
    </g>
    <g class="d-text-low" text-anchor="end">
      <text x="48" y="30">4</text>
      <text x="48" y="102">2</text>
      <text x="48" y="174">0</text>
      <text x="48" y="210">-1</text>
      <text x="238" y="22">f(x)</text>
    </g>
    <!-- ReLU -->
    <path class="d-line-dashed" d="M 56,170 L 246,170 L 436,26" />
    <!-- GELU -->
    <path class="d-line-alt" d="M 56,170 L 103.5,170.1 L 151,171.6 L 174.8,173.6 L 198.5,175.7 L 210.4,176.1 L 222.3,175.5 L 246,170 L 269.8,157.5 L 293.5,139.7 L 317.3,119.6 L 341,99.6 L 388.5,62.1 L 436,26" />
    <!-- SiLU / Swish -->
    <path class="d-line-accent" d="M 56,172.6 L 103.5,175.1 L 151,178.6 L 174.8,179.9 L 185.2,180 L 198.5,179.7 L 222.3,176.8 L 246,170 L 269.8,158.8 L 293.5,143.7 L 317.3,125.9 L 341,106.6 L 388.5,67.1 L 436,28.6" />
    <!-- Callout for negative dip -->
    <line class="d-axis" x1="185" y1="184" x2="165" y2="198" />
    <text class="d-text-low" x="62" y="201">smooth negative dip</text>
    <!-- Legend panel -->
    <rect class="d-box" x="462" y="34" width="164" height="162" rx="6" />
    <text class="d-text-hi" x="478" y="56">Activations</text>
    <line class="d-line-dashed" x1="478" y1="80" x2="504" y2="80" />
    <text class="d-text" x="514" y="84">ReLU</text>
    <text class="d-text-low" x="478" y="100">0 gradient for x &lt; 0</text>
    <line class="d-line-alt" x1="478" y1="126" x2="504" y2="126" />
    <text class="d-text-alt" x="514" y="130">GELU</text>
    <text class="d-text-low" x="478" y="146">smooth · BERT / GPT</text>
    <line class="d-line-accent" x1="478" y1="170" x2="504" y2="170" />
    <text class="d-text-accent" x="514" y="174">SiLU (Swish)</text>
    <text class="d-text-low" x="478" y="188">SwiGLU standard</text>
  </svg>
  <figcaption>A ReLU corta entradas negativas para zero, criando uma dobra acentuada em 0. GELU e SiLU permanecem suaves em toda a extensão, com uma leve queda negativa, melhorando o fluxo de gradiente em transformers profundos.</figcaption>
</figure>

## Passagem forward

Calcular as previsões e a perda roteando um tensor de entrada sequencialmente por todas as camadas da rede.

Durante a inferência, as ativações intermediárias podem ser descartadas assim que a camada seguinte as consome. Durante o treino, porém, essas ativações intermediárias precisam ser mantidas na VRAM para que a retropropagação calcule os gradientes dos parâmetros — é por isso que sequências longas e batches grandes esgotam rapidamente a memória da GPU.

## Função de perda (objetivo)

Uma função escalar que mede o quão longe as previsões do modelo estão dos alvos. O treino é enquadrado como a minimização desse escalar sobre a distribuição de dados.

Em modelagem de linguagem, o objetivo padrão é a perda de entropia cruzada no nível do token; outras tarefas usam erro quadrático médio (regressão), objetivos contrastivos (embeddings) ou objetivos de preferência/RL (pós-treinamento).

## Retropropagação

Diferenciação automática em modo reverso: aplicar a regra da cadeia a partir da perda escalar, de trás para frente pelo grafo de computação, para calcular o gradiente $\nabla_\theta \mathcal{L}$ de cada parâmetro em uma única varredura reversa.

A diferenciação em modo reverso é o que torna possível o aprendizado profundo com bilhões de parâmetros: seu custo escala com o número de *saídas* (1 perda escalar), não com o número de *parâmetros*. Como regra geral, a passagem backward custa aproximadamente **$2\times$ os FLOPs da passagem forward** — uma multiplicação de matrizes para propagar os gradientes de volta às ativações da camada anterior e uma segunda para calcular os gradientes em relação aos pesos da camada atual —, o que dá o familiar total de $\approx 3\times$ os FLOPs forward por passo de treino (ou $\approx 4\times$ com checkpointing de ativações).

## Descida de gradiente / SGD

Otimização iterativa que empurra os parâmetros na direção oposta ao gradiente da perda:

$$
\theta_{t+1} = \theta_t - \eta \nabla_\theta \mathcal{L}(\theta_t)
$$

onde $\eta$ é a taxa de aprendizado. Como calcular o gradiente exato sobre bilhões de tokens por passo é inviável, o **Stochastic Gradient Descent (SGD)** o estima em um mini-batch aleatório. Além da eficiência, o ruído do gradiente em mini-batch atua como um regularizador implícito que ajuda a otimização a escapar de mínimos estreitos que generalizam mal.

## Otimizador (Adam, AdamW, Muon)

A regra de atualização que converte gradientes brutos em passos dos parâmetros. O SGD puro tem dificuldade em transformers profundos porque camadas e parâmetros diferentes têm escalas de gradiente e curvatura radicalmente diferentes.

- **Adam** mantém médias móveis exponenciais do gradiente (primeiro momento $m_t$, atuando como momento) e do gradiente ao quadrado (segundo momento $v_t$, reescalando o tamanho do passo de cada parâmetro de forma inversamente proporcional à magnitude típica de seu gradiente). O trade-off é memória: armazenar $m_t$ e $v_t$ em FP32 consome **8 bytes por parâmetro**.
- **AdamW** desacopla o weight decay do denominador adaptativo do gradiente, aplicando o encolhimento diretamente aos pesos em vez de incorporá-lo ao gradiente. Essa correção aparentemente pequena é essencial para a generalização de transformers e fez do AdamW o padrão de longa data.
- **Muon** (e otimizadores relacionados que consideram matrizes) vai além do escalonamento elemento a elemento ao ortogonalizar a matriz de momento 2D dos pesos ocultos (via iterações de Newton-Schulz), incentivando que as atualizações distribuam energia uniformemente entre as direções singulares em vez de colapsar nas dominantes.

## Taxa de aprendizado e cronograma

A taxa de aprendizado $\eta$ define o tamanho do passo das atualizações dos parâmetros e costuma ser o hiperparâmetro mais sensível do treino. Em vez de manter $\eta$ constante, o treino moderno segue um cronograma:

1. **Warmup** — elevar $\eta$ linearmente de $0$ a $\eta_{\max}$ ao longo das primeiras centenas a alguns milhares de passos para que gradientes iniciais grandes (e segundos momentos frios do Adam) não desestabilizem pesos aleatórios.
2. **Cosine decay** — baixar suavemente $\eta$ ao longo de uma curva de meio cosseno até um mínimo pequeno ($\approx 0.1\,\eta_{\max}$), deixando o modelo assentar em vales mais planos e de menor perda. Sua desvantagem é que você precisa se comprometer antecipadamente com um orçamento total de passos $T$.
3. **WSD (Warmup-Stable-Decay)** — manter $\eta$ estável em um patamar constante após o warmup e disparar um resfriamento curto e rápido (muitas vezes combinado com dados de maior qualidade) sempre que você decidir parar. O WSD facilita continuar treinando um checkpoint indefinidamente ou derivar modelos intermediários sem recomeçar do zero.

<figure class="diagram">
  <svg viewBox="0 0 640 248" role="img" aria-label="Comparação entre os cronogramas de taxa de aprendizado Warmup + Cosine Decay e Warmup-Stable-Decay" data-pagefind-ignore>
    <!-- Plot grid -->
    <g class="d-grid">
      <line x1="60" y1="42" x2="606" y2="42" />
      <line x1="60" y1="115" x2="606" y2="115" />
      <line x1="60" y1="172" x2="606" y2="172" />
    </g>
    <!-- Phase boundary guides -->
    <line class="d-line-dashed" x1="122" y1="28" x2="122" y2="188" />
    <line class="d-line-dashed" x1="494" y1="28" x2="494" y2="188" />
    <!-- Axes -->
    <g class="d-axis">
      <line x1="60" y1="24" x2="60" y2="188" />
      <line x1="60" y1="188" x2="612" y2="188" />
    </g>
    <!-- Phase labels along top -->
    <text class="d-text-low" x="91" y="22" text-anchor="middle">warmup</text>
    <text class="d-text-low" x="308" y="22" text-anchor="middle">main training / stable plateau</text>
    <text class="d-text-low" x="550" y="22" text-anchor="middle">cooldown</text>
    <!-- Y-axis labels -->
    <g class="d-text-low" text-anchor="end">
      <text x="52" y="46">η_max</text>
      <text x="52" y="176">η_min</text>
      <text x="52" y="192">0</text>
    </g>
    <!-- X-axis labels -->
    <g class="d-text-low" text-anchor="middle">
      <text x="60" y="205">0</text>
      <text x="333" y="205">training steps →</text>
      <text x="606" y="205">T</text>
    </g>
    <!-- Warmup + Cosine Decay -->
    <path class="d-line-alt" d="M 60,188 L 122,42 L 170.4,45.2 L 218.8,54.4 L 267.2,68.8 L 315.6,86.9 L 364,107 L 412.4,127.1 L 460.8,145.2 L 509.2,159.6 L 557.6,168.8 L 606,172" />
    <!-- WSD: Warmup-Stable-Decay -->
    <path class="d-line-accent" d="M 60,188 L 122,42 L 494,42 L 606,184" />
    <!-- Optional early-branch hint on WSD -->
    <path class="d-line-dashed" d="M 340,42 L 408,184" />
    <text class="d-text-low" x="352" y="76">branch early</text>
    <!-- Bottom legend -->
    <line class="d-line-alt" x1="110" y1="232" x2="140" y2="232" />
    <text class="d-text-alt" x="148" y="236">Warmup + Cosine</text>
    <line class="d-line-accent" x1="336" y1="232" x2="366" y2="232" />
    <text class="d-text-accent" x="374" y="236">WSD (Warmup-Stable-Decay)</text>
  </svg>
  <figcaption>O cosine decay exige fixar a contagem total de passos T antes do início do treino. O WSD mantém um patamar estável para que você possa derivar um ramo e fazer o annealing até um checkpoint final com qualquer orçamento de tokens.</figcaption>
</figure>

## Tamanho do batch

O número de exemplos — ou, no treino de LLMs, o total de **tokens** — processados antes de uma única atualização do otimizador (frequentemente 1M–8M de tokens por passo em pré-treinamento de ponta).

Batches maiores reduzem a variância do gradiente e mantêm as GPUs saturadas, até um **tamanho de batch crítico** que depende do problema. Acima desse limiar, dobrar o tamanho do batch rende ganhos de convergência decrescentes por token, então tokens adicionais compram paralelismo em vez de melhor eficiência de amostras.

## Passo e época

Um **passo** é uma única atualização do otimizador sobre um batch global; uma **época** é uma passagem completa por todo o conjunto de dados de treino.

Conjuntos de dados supervisionados pequenos costumam ser treinados por várias épocas (por exemplo, 2–5 épocas em SFT). O pré-treinamento em escala web, em contraste, é normalmente medido em passos ou tokens totais e muitas vezes vê a maioria dos documentos apenas uma vez (1 época), repetindo somente subconjuntos curados de alto valor.

## Regularização (dropout, weight decay)

Técnicas que restringem a capacidade do modelo ou injetam ruído durante o treino para reduzir o overfitting e manter a dinâmica bem comportada:

- **Dropout** zera aleatoriamente uma fração das ativações a cada passagem forward, para que a rede não possa depender de caminhos frágeis de uma única característica. É útil em modelos menores e no fine-tuning, mas costuma ser definido como `0` em pré-treinamento massivo de uma única época, onde a escala do conjunto de dados já impede a memorização.
- **Weight decay** multiplica os pesos ligeiramente em direção a zero a cada passo, limitando as normas dos pesos e atuando em conjunto com as camadas de normalização para controlar a taxa de aprendizado efetiva.

## Overfitting e underfitting

**Overfitting** ocorre quando um modelo memoriza idiossincrasias do conjunto de treino, fazendo a perda de treino cair enquanto a perda de validação estagna ou sobe. **Underfitting** ocorre quando a capacidade do modelo, a duração do treino ou a otimização são insuficientes para capturar a estrutura subjacente, deixando tanto a perda de treino quanto a de validação altas.

## Gradientes que desaparecem e explodem

Em uma rede de profundidade $L$, a retropropagação multiplica os jacobianos locais das camadas repetidamente da saída de volta à entrada. Se os valores singulares típicos desses jacobianos estiverem ligeiramente abaixo de $1$, os gradientes encolhem exponencialmente ($0.9^{50} \approx 0.005$) e as camadas iniciais deixam de aprender (**gradientes que desaparecem**). Se excederem $1$, os gradientes explodem exponencialmente ($1.1^{50} \approx 117$) e causam NaNs ou saltos descontrolados nos parâmetros (**gradientes que explodem**).

Transformers modernos domam ambos os problemas com uma combinação de conexões residuais, normalização de camada/RMS, inicialização que preserva a variância e clipping de gradiente.

## Conexão residual (conexão de atalho)

Somar a entrada de uma subcamada diretamente à sua saída transformada:

$$
y = x + f(x)
$$

Durante a retropropagação, o gradiente se divide em dois termos:

$$
\frac{\partial \mathcal{L}}{\partial x} = \frac{\partial \mathcal{L}}{\partial y}\left(I + \frac{\partial f}{\partial x}\right)
$$

Mesmo quando $\frac{\partial f}{\partial x}$ é minúsculo, o termo identidade $I$ garante uma autoestrada de gradiente desobstruída direto de volta às camadas iniciais. Em transformers, empilhar blocos residuais de atenção e FFN cria um **fluxo residual** compartilhado do qual cada subcamada lê e no qual escreve atualizações aditivas.

<figure class="diagram">
  <svg viewBox="0 0 640 226" role="img" aria-label="Diagrama de conexão residual mostrando o caminho de atalho identidade no forward e a autoestrada de gradiente no backward" data-pagefind-ignore>
    <defs>
      <marker id="res-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="var(--text-mid)" />
      </marker>
      <marker id="res-arr-accent" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="var(--accent)" />
      </marker>
      <marker id="res-arr-alt" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="var(--accent-2)" />
      </marker>
      <marker id="res-arr-low" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="var(--text-low)" />
      </marker>
    </defs>
    <!-- Input node -->
    <rect class="d-box" x="16" y="106" width="54" height="36" rx="6" />
    <text class="d-text-hi" x="43" y="129" text-anchor="middle">x</text>
    <!-- Input line to junction -->
    <line class="d-line" x1="70" y1="124" x2="118" y2="124" />
    <circle cx="118" cy="124" r="3.5" fill="var(--accent)" />
    <!-- Top skip path (forward) -->
    <path class="d-line-accent" d="M 118,120 L 118,52 Q 118,44 126,44 L 466,44 Q 474,44 474,52 L 474,102" marker-end="url(#res-arr-accent)" />
    <text class="d-text-accent" x="296" y="33" text-anchor="middle">identity skip path (x)</text>
    <!-- Top backward gradient highway -->
    <line class="d-line-alt" stroke-dasharray="5 4" x1="444" y1="62" x2="152" y2="62" marker-end="url(#res-arr-alt)" />
    <text class="d-text-alt" x="296" y="79" text-anchor="middle">backward gradient passes unimpeded (× I)</text>
    <!-- Bottom sub-layer branch -->
    <line class="d-line" x1="122" y1="124" x2="194" y2="124" marker-end="url(#res-arr)" />
    <rect class="d-box" x="200" y="98" width="192" height="52" rx="6" />
    <text class="d-text-hi" x="296" y="121" text-anchor="middle">Sub-layer f(x)</text>
    <text class="d-text-low" x="296" y="138" text-anchor="middle">Attention or FFN</text>
    <line class="d-line" x1="392" y1="124" x2="450" y2="124" marker-end="url(#res-arr)" />
    <!-- Bottom backward gradient -->
    <line class="d-line-dashed" x1="392" y1="168" x2="202" y2="168" marker-end="url(#res-arr-low)" />
    <text class="d-text-low" x="296" y="184" text-anchor="middle">residual branch gradient (× ∂f/∂x)</text>
    <!-- Sum circle -->
    <circle class="d-box-accent" cx="474" cy="124" r="18" />
    <text class="d-text-accent" x="474" y="129" text-anchor="middle" style="font-size: 16px;">+</text>
    <!-- Output arrow & box -->
    <line class="d-line" x1="492" y1="124" x2="528" y2="124" marker-end="url(#res-arr)" />
    <rect class="d-box-accent" x="534" y="106" width="90" height="36" rx="6" />
    <text class="d-text-hi" x="579" y="129" text-anchor="middle">y = x + f(x)</text>
    <!-- Bottom summary formula -->
    <text class="d-text" x="320" y="214" text-anchor="middle">∂L/∂x = ∂L/∂y · (I + ∂f/∂x)</text>
  </svg>
  <figcaption>O caminho de atalho carrega as ativações adiante intactas e dá aos gradientes um termo identidade aditivo (× I) na passagem backward, evitando o decaimento exponencial ao longo de dezenas ou centenas de camadas.</figcaption>
</figure>

## Normalização (LayerNorm, RMSNorm)

Reescalar as ativações para manter suas magnitudes estáveis ao longo da profundidade e dos passos de treino. Diferentes esquemas de normalização diferem principalmente em *quais eixos do tensor* eles agregam estatísticas:

- **BatchNorm** calcula média e variância ao longo das dimensões de batch e sequência $(B, L)$ para cada canal de característica. Funciona bem em CNNs de visão com batches grandes, mas falha em sequências de comprimento variável, decodificação autorregressiva (tamanho de batch 1) e treinamento distribuído com micro-batches minúsculos.
- **LayerNorm** normaliza de forma independente ao longo da dimensão oculta $D$ para cada token individual — removendo qualquer dependência do tamanho do batch ou do comprimento da sequência:

$$
\text{LayerNorm}(x) = \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} \odot \gamma + \beta
$$

- **RMSNorm** (Root Mean Square Normalization) descarta a centralização na média ($\mu$) e o termo de viés ($\beta$), reescalando apenas pela norma RMS:

$$
\text{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{d}\sum_{i=1}^{d} x_i^2 + \epsilon}} \odot \gamma
$$

Trabalhos empíricos mostraram que a invariância ao reescalonamento importa muito mais do que a recentralização na média. A RMSNorm iguala a qualidade da LayerNorm enquanto corta compute e tráfego de memória na normalização, o que a tornou o padrão nos LLMs modernos.

<figure class="diagram">
  <svg viewBox="0 0 640 252" role="img" aria-label="Comparação entre BatchNorm, LayerNorm e RMSNorm sobre um tensor 3D de forma B por L por D" data-pagefind-ignore>
    <!-- Panel 1: BatchNorm -->
    <text class="d-text-hi" x="108" y="26" text-anchor="middle">BatchNorm</text>
    <!-- Back slice (b=2) at x=72, y=68 -->
    <g transform="translate(72,68)">
      <rect class="d-box-muted" x="0" y="0" width="96" height="54" rx="2" />
      <rect class="d-cell-hi" x="24" y="0" width="24" height="54" />
      <g class="d-grid"><line x1="24" y1="0" x2="24" y2="54" /><line x1="48" y1="0" x2="48" y2="54" /><line x1="72" y1="0" x2="72" y2="54" /><line x1="0" y1="18" x2="96" y2="18" /><line x1="0" y1="36" x2="96" y2="36" /></g>
    </g>
    <!-- Mid slice (b=1) at x=60, y=79 -->
    <g transform="translate(60,79)">
      <rect class="d-box-muted" x="0" y="0" width="96" height="54" rx="2" />
      <rect class="d-cell-hi" x="24" y="0" width="24" height="54" />
      <g class="d-grid"><line x1="24" y1="0" x2="24" y2="54" /><line x1="48" y1="0" x2="48" y2="54" /><line x1="72" y1="0" x2="72" y2="54" /><line x1="0" y1="18" x2="96" y2="18" /><line x1="0" y1="36" x2="96" y2="36" /></g>
    </g>
    <!-- Front slice (b=0) at x=48, y=90 -->
    <g transform="translate(48,90)">
      <rect class="d-box" x="0" y="0" width="96" height="54" rx="2" />
      <rect class="d-cell-hi" x="24" y="0" width="24" height="54" />
      <g class="d-grid"><line x1="24" y1="0" x2="24" y2="54" /><line x1="48" y1="0" x2="48" y2="54" /><line x1="72" y1="0" x2="72" y2="54" /><line x1="0" y1="18" x2="96" y2="18" /><line x1="0" y1="36" x2="96" y2="36" /></g>
    </g>
    <!-- Axis hints on Panel 1 -->
    <text class="d-text-low" x="96" y="160" text-anchor="middle">D (features) →</text>
    <text class="d-text-low" x="34" y="121" text-anchor="middle">L</text>
    <text class="d-text-low" x="176" y="76">B</text>
    <text class="d-text-accent" x="108" y="196" text-anchor="middle">over (B, L) per d</text>
    <text class="d-text-low" x="108" y="214" text-anchor="middle">depends on batch size</text>
    <text class="d-text-low" x="108" y="230" text-anchor="middle">uses μ and σ</text>
    <!-- Panel dividers -->
    <line class="d-grid" x1="214" y1="20" x2="214" y2="236" />
    <line class="d-grid" x1="426" y1="20" x2="426" y2="236" />
    <!-- Panel 2: LayerNorm -->
    <text class="d-text-hi" x="320" y="26" text-anchor="middle">LayerNorm</text>
    <!-- Back slice -->
    <g transform="translate(284,68)">
      <rect class="d-box-muted" x="0" y="0" width="96" height="54" rx="2" />
      <g class="d-grid"><line x1="24" y1="0" x2="24" y2="54" /><line x1="48" y1="0" x2="48" y2="54" /><line x1="72" y1="0" x2="72" y2="54" /><line x1="0" y1="18" x2="96" y2="18" /><line x1="0" y1="36" x2="96" y2="36" /></g>
    </g>
    <!-- Mid slice -->
    <g transform="translate(272,79)">
      <rect class="d-box-muted" x="0" y="0" width="96" height="54" rx="2" />
      <g class="d-grid"><line x1="24" y1="0" x2="24" y2="54" /><line x1="48" y1="0" x2="48" y2="54" /><line x1="72" y1="0" x2="72" y2="54" /><line x1="0" y1="18" x2="96" y2="18" /><line x1="0" y1="36" x2="96" y2="36" /></g>
    </g>
    <!-- Front slice -->
    <g transform="translate(260,90)">
      <rect class="d-box" x="0" y="0" width="96" height="54" rx="2" />
      <rect class="d-cell-hi" x="0" y="18" width="96" height="18" />
      <g class="d-grid"><line x1="24" y1="0" x2="24" y2="54" /><line x1="48" y1="0" x2="48" y2="54" /><line x1="72" y1="0" x2="72" y2="54" /><line x1="0" y1="18" x2="96" y2="18" /><line x1="0" y1="36" x2="96" y2="36" /></g>
    </g>
    <text class="d-text-low" x="308" y="160" text-anchor="middle">1 token vector (D)</text>
    <text class="d-text-accent" x="320" y="196" text-anchor="middle">over D per token</text>
    <text class="d-text-low" x="320" y="214" text-anchor="middle">batch-independent</text>
    <text class="d-text-low" x="320" y="230" text-anchor="middle">centers μ, scales by σ</text>
    <!-- Panel 3: RMSNorm -->
    <text class="d-text-hi" x="532" y="26" text-anchor="middle">RMSNorm</text>
    <!-- Back slice -->
    <g transform="translate(496,68)">
      <rect class="d-box-muted" x="0" y="0" width="96" height="54" rx="2" />
      <g class="d-grid"><line x1="24" y1="0" x2="24" y2="54" /><line x1="48" y1="0" x2="48" y2="54" /><line x1="72" y1="0" x2="72" y2="54" /><line x1="0" y1="18" x2="96" y2="18" /><line x1="0" y1="36" x2="96" y2="36" /></g>
    </g>
    <!-- Mid slice -->
    <g transform="translate(484,79)">
      <rect class="d-box-muted" x="0" y="0" width="96" height="54" rx="2" />
      <g class="d-grid"><line x1="24" y1="0" x2="24" y2="54" /><line x1="48" y1="0" x2="48" y2="54" /><line x1="72" y1="0" x2="72" y2="54" /><line x1="0" y1="18" x2="96" y2="18" /><line x1="0" y1="36" x2="96" y2="36" /></g>
    </g>
    <!-- Front slice -->
    <g transform="translate(472,90)">
      <rect class="d-box" x="0" y="0" width="96" height="54" rx="2" />
      <rect class="d-cell-hi" x="0" y="18" width="96" height="18" />
      <g class="d-grid"><line x1="24" y1="0" x2="24" y2="54" /><line x1="48" y1="0" x2="48" y2="54" /><line x1="72" y1="0" x2="72" y2="54" /><line x1="0" y1="18" x2="96" y2="18" /><line x1="0" y1="36" x2="96" y2="36" /></g>
    </g>
    <!-- Badge highlighting no mean subtraction -->
    <rect class="d-box-alt" x="490" y="150" width="84" height="20" rx="10" />
    <text class="d-text-alt" x="532" y="164" text-anchor="middle">no mean μ</text>
    <text class="d-text-accent" x="532" y="196" text-anchor="middle">over D per token</text>
    <text class="d-text-low" x="532" y="214" text-anchor="middle">scales by RMS only</text>
    <text class="d-text-low" x="532" y="230" text-anchor="middle">faster · LLM standard</text>
  </svg>
  <figcaption>As células destacadas indicam quais ativações compartilham estatísticas de normalização em um tensor (B, L, D). LayerNorm e RMSNorm normalizam cada token de forma independente ao longo de sua dimensão de características D, evitando qualquer dependência do tamanho do batch.</figcaption>
</figure>

## Logits e softmax

**Logits** são os escores brutos, não normalizados e de valor real $z \in \mathbb{R}^{V}$ produzidos pela camada de saída de um modelo (um escore por token do vocabulário). O **softmax** converte os logits em uma distribuição de probabilidade válida que soma $1$:

$$
\text{softmax}(z)_i = \frac{e^{z_i - m}}{\sum_{j=1}^{V} e^{z_j - m}}, \qquad m = \max_j z_j
$$

Subtrair $m = \max_j z_j$ deixa o resultado matemático inalterado enquanto evita overflow de ponto flutuante ao exponenciar logits grandes. Dividir $z$ por uma **temperatura** $\tau$ antes do softmax torna as probabilidades resultantes mais pontiagudas ($\tau < 1$) ou mais planas ($\tau > 1$).

## Entropia cruzada e perplexidade

A **entropia cruzada** mede a log-probabilidade negativa média que um modelo atribui aos próximos tokens verdadeiros em uma sequência:

$$
H = -\frac{1}{N}\sum_{t=1}^{N} \log p_\theta(x_t \mid x_{<t})
$$

A **perplexidade** é sua exponencial, $\text{PPL} = e^{H}$ (usando logaritmo natural). Intuitivamente, uma perplexidade de $12$ significa que o modelo é, em média, tão incerto em cada token como se estivesse escolhendo uniformemente entre $12$ candidatos igualmente prováveis.

Uma ressalva prática: a perplexidade depende diretamente da granularidade da tokenização. Modelos com vocabulários maiores fundem mais caracteres por token e podem apresentar perplexidade por token diferente mesmo com qualidade de compressão idêntica, então a perplexidade só é diretamente comparável entre modelos que compartilham o **mesmo tokenizer** (caso contrário, compare **bits por byte / BPB**).
