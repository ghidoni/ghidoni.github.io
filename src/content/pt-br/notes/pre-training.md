---
title: 'Pré-treinamento e dinâmica de treinamento'
summary: 'Como modelos de fundação são treinados do zero, empacotados em batches, estabilizados em escala e governados por leis de scaling.'
tags: ['training', 'foundations']
created: 2026-11-16
updated: 2026-11-28
order: 70
draft: false
---

Como modelos de fundação são treinados do zero, empacotados eficientemente em clusters, mantidos numericamente estáveis ao longo de trilhões de tokens e dimensionados por meio de leis de scaling.

## Pré-treinamento

O pré-treinamento é a primeira e mais cara etapa da construção de um modelo de fundação. O modelo é treinado em um corpus massivo e não rotulado (trilhões de tokens de texto da web, código, livros e literatura técnica) com um objetivo autossupervisionado: os rótulos vêm diretamente dos próprios dados, sem exigir anotação humana. Tudo o que vem depois — ajuste por instrução, alinhamento, RL de raciocínio ou cabeças de tarefa — parte das representações aprendidas aqui.

Um modelo base pré-treinado oferece representações gerais, conhecimento de mundo e fortes priors em contexto, mas é um preditor do próximo token, e não um assistente: não tem noção inata de seguir instruções, formatar respostas ou recusar pedidos inseguros.

## Modelagem de linguagem causal (CLM / predição do próximo token)

Para um modelo de linguagem decoder-only, o objetivo padrão de pré-treinamento é minimizar a entropia cruzada em nível de token na predição do próximo token:

$$
\mathcal{L}(\theta) = -\frac{1}{N} \sum_{i=1}^{N} \log p_\theta\left(x_i \mid x_{<i}\right)
$$

Cada token do corpus fornece um sinal de supervisão denso, e é por isso que as capacidades escalam suavemente com o volume bruto de tokens.

## Modelagem de linguagem mascarada (MLM)

Prever um subconjunto de tokens mascarado aleatoriamente (por exemplo, 15%–30%) usando o contexto bidirecional ao redor. Objetivo clássico para modelos de representação encoder-only como BERT e ModernBERT.

## Mid-training (pré-treinamento continuado / annealing)

Uma fase intermediária entre o pré-treinamento base e o pós-treinamento. Enquanto o pré-treinamento base foca em cobertura ampla em escala web com uma taxa de aprendizado alta, o mid-training desloca a mistura de dados para domínios de maior sinal (matemática, código, livros didáticos sintéticos, documentos de contexto longo) — muitas vezes durante a fase final de decaimento da taxa de aprendizado ("annealing") e enquanto estende os comprimentos de contexto do RoPE de $4\text{K}$–$8\text{K}$ até $128\text{K}+$.

## Empacotamento de sequências

Documentos de treinamento raramente têm o mesmo comprimento. A solução ingênua — preencher cada sequência de um batch até o comprimento da mais longa e mascarar o preenchimento fora da loss — desperdiça FLOPs e memória de GPU consideráveis em tokens de pad vazios. O **empacotamento de sequências** concatena vários documentos mais curtos de ponta a ponta em um único bloco de comprimento fixo $L$, de modo que quase 100% das posições carregam tokens reais.

Duas sutilezas precisam ser tratadas com cuidado:

- **Isolamento de atenção.** Tokens do documento B não podem prestar atenção aos tokens do documento A na mesma linha empacotada, o que é garantido por uma **máscara causal em blocos diagonais** (ou kernels `varlen` / `cu_seqlens` do FlashAttention).
- **Reset dos IDs de posição.** Os índices posicionais (por exemplo, ângulos do RoPE) reiniciam em $0$ a cada limite de documento, para que documentos posteriores não vejam deslocamentos artificiais de longa distância.

<figure class="diagram">
  <svg viewBox="0 0 640 240" role="img" aria-label="Comparação entre batches ingênuos com padding e empacotamento de sequências com máscara de atenção causal em blocos diagonais" data-pagefind-ignore>
    <!-- Left side: Padded vs Packed -->
    <text class="d-text-hi" x="182" y="24" text-anchor="middle">Naive Padded Batch (wasted compute)</text>
    <!-- Row 1 -->
    <rect class="d-box-accent" x="20" y="38" width="132" height="24" rx="4" /><text class="d-text-accent" x="86" y="54" text-anchor="middle">Doc A (4)</text>
    <rect class="d-box-muted" x="156" y="38" width="190" height="24" rx="4" stroke-dasharray="4 3" /><text class="d-text-low" x="251" y="54" text-anchor="middle">PAD · PAD · PAD · PAD</text>
    <!-- Row 2 -->
    <rect class="d-box-alt" x="20" y="68" width="96" height="24" rx="4" /><text class="d-text-alt" x="68" y="84" text-anchor="middle">Doc B (3)</text>
    <rect class="d-box-muted" x="120" y="68" width="226" height="24" rx="4" stroke-dasharray="4 3" /><text class="d-text-low" x="233" y="84" text-anchor="middle">PAD · PAD · PAD · PAD · PAD</text>
    <!-- Row 3 -->
    <rect class="d-box" x="20" y="98" width="64" height="24" rx="4" /><text class="d-text" x="52" y="114" text-anchor="middle">C (2)</text>
    <rect class="d-box-muted" x="88" y="98" width="258" height="24" rx="4" stroke-dasharray="4 3" /><text class="d-text-low" x="217" y="114" text-anchor="middle">PAD · PAD · PAD · PAD · PAD · PAD</text>
    <!-- Packed row -->
    <text class="d-text-accent" x="182" y="154" text-anchor="middle">Packed Sequence (~100% real tokens)</text>
    <rect class="d-box-accent" x="20" y="166" width="132" height="28" rx="4" /><text class="d-text-accent" x="86" y="184" text-anchor="middle">Doc A</text>
    <rect class="d-box-alt" x="156" y="166" width="104" height="28" rx="4" /><text class="d-text-alt" x="208" y="184" text-anchor="middle">Doc B</text>
    <rect class="d-box" x="264" y="166" width="82" height="28" rx="4" /><text class="d-text-hi" x="305" y="184" text-anchor="middle">Doc C</text>
    <!-- Position IDs reset row -->
    <text class="d-text-low" x="86" y="212" text-anchor="middle">pos: 0, 1, 2, 3</text>
    <text class="d-text-low" x="208" y="212" text-anchor="middle">pos: 0, 1, 2</text>
    <text class="d-text-low" x="305" y="212" text-anchor="middle">pos: 0, 1</text>
    <!-- Divider -->
    <line class="d-grid" x1="370" y1="16" x2="370" y2="228" />
    <!-- Right side: Block-diagonal causal mask (9x9 -> 4 + 3 + 2, cell 16px = 144px) at x=434, y=46 -->
    <text class="d-text-hi" x="506" y="24" text-anchor="middle">Block-Diagonal Mask</text>
    <text class="d-text-low" x="506" y="40" text-anchor="middle">no cross-document attention</text>
    <g transform="translate(434,50)">
      <rect class="d-box-muted" x="0" y="0" width="144" height="144" rx="3" />
      <!-- Block A: rows 0..3, cols 0..3 (lower tri) -->
      <rect class="d-cell-hi" x="1" y="1" width="14" height="14" rx="1.5" />
      <rect class="d-cell-hi" x="1" y="17" width="14" height="14" rx="1.5" /><rect class="d-cell-hi" x="17" y="17" width="14" height="14" rx="1.5" />
      <rect class="d-cell-hi" x="1" y="33" width="14" height="14" rx="1.5" /><rect class="d-cell-hi" x="17" y="33" width="14" height="14" rx="1.5" /><rect class="d-cell-hi" x="33" y="33" width="14" height="14" rx="1.5" />
      <rect class="d-cell-hi" x="1" y="49" width="14" height="14" rx="1.5" /><rect class="d-cell-hi" x="17" y="49" width="14" height="14" rx="1.5" /><rect class="d-cell-hi" x="33" y="49" width="14" height="14" rx="1.5" /><rect class="d-cell-hi" x="49" y="49" width="14" height="14" rx="1.5" />
      <!-- Block B: rows 4..6, cols 4..6 (alt) -->
      <rect class="d-cell-alt" x="65" y="65" width="14" height="14" rx="1.5" />
      <rect class="d-cell-alt" x="65" y="81" width="14" height="14" rx="1.5" /><rect class="d-cell-alt" x="81" y="81" width="14" height="14" rx="1.5" />
      <rect class="d-cell-alt" x="65" y="97" width="14" height="14" rx="1.5" /><rect class="d-cell-alt" x="81" y="97" width="14" height="14" rx="1.5" /><rect class="d-cell-alt" x="97" y="97" width="14" height="14" rx="1.5" />
      <!-- Block C: rows 7..8, cols 7..8 -->
      <rect class="d-box" x="113" y="113" width="14" height="14" rx="1.5" />
      <rect class="d-box" x="113" y="129" width="14" height="14" rx="1.5" /><rect class="d-box" x="129" y="129" width="14" height="14" rx="1.5" />
      <!-- Dashed block boundaries -->
      <line class="d-line-dashed" x1="64" y1="0" x2="64" y2="144" />
      <line class="d-line-dashed" x1="0" y1="64" x2="144" y2="64" />
      <line class="d-line-dashed" x1="112" y1="0" x2="112" y2="144" />
      <line class="d-line-dashed" x1="0" y1="112" x2="144" y2="112" />
    </g>
    <text class="d-text-low" x="506" y="214" text-anchor="middle">B &amp; C masked from seeing A</text>
  </svg>
  <figcaption>O empacotamento de sequências elimina o desperdício de preenchimento ao concatenar documentos em linhas de comprimento total. Uma máscara causal em blocos diagonais e o reset dos IDs de posição por documento mantêm os documentos isolados.</figcaption>
</figure>

## Mistura de dados e deduplicação

Curadoria, deduplicação (exata e aproximada/MinHash), filtragem por qualidade e ponderação de fontes de dados entre domínios (web, código, matemática, artigos científicos, texto multilíngue). A deduplicação reduz a memorização e aumenta a eficiência amostral, enquanto as proporções de domínio costumam ser ajustadas por meio de pequenas execuções de scaling proxy antes de se comprometer com uma execução completa de treinamento.

## Dados sintéticos

Corpora de treinamento gerados, reescritos ou filtrados por modelos — como reescritas em estilo de livro didático de páginas web ruidosas, traços passo a passo de matemática e código verificados por compiladores/solvers, ou trajetórias de raciocínio destiladas. Dados sintéticos de alto sinal complementam dados humanos escassos e desempenham um papel importante no mid-training e no pós-treinamento.

## Acumulação de gradientes

Dividir um grande batch global em $M$ micro-batches menores, executar passes forward e backward sequencialmente enquanto soma gradientes no lugar, e dar um passo no otimizador a cada $M$ micro-batches. Matematicamente equivalente a executar o batch global completo de uma vez (assumindo normalização independente de batch como LayerNorm/RMSNorm), sem exigir todas as ativações na VRAM simultaneamente.

## Clipping de gradiente

Reescalar o vetor de gradiente global $g$ sempre que sua norma $L_2$ ultrapassar um limite $c$ (comumente $c = 1.0$):

$$
g \leftarrow g \cdot \min\!\left(1,\, \frac{c}{\|g\|_2}\right)
$$

Isso preserva a direção da atualização e impede que batches atípicos ocasionais ou picos numéricos joguem os pesos para muito longe da trajetória de otimização.

## Checkpointing de ativações (checkpointing de gradientes)

Durante a retropropagação padrão, cada ativação intermediária ao longo de todas as $L$ camadas precisa permanecer na VRAM desde o passe forward até o passe backward. O **checkpointing de ativações** salva ativações apenas nos limites das camadas (ou em checkpoints seletivos) e descarta os tensores intermediários dentro de cada bloco, **recalculando-os** em tempo real durante o passe backward.

Isso reduz drasticamente a VRAM de ativações em cerca de $5\times$–$10\times$ (de $O(L)$ para $O(\sqrt{L})$ ou $O(1)$ dentro dos blocos), ao custo de aproximadamente **$+33\%$ de FLOPs de treinamento extras** (um passe forward adicional). O **checkpointing seletivo** recalcula operações baratas que consomem muita memória (como o softmax da atenção ou o RMSNorm) enquanto mantém GEMMs caras em cache.

<figure class="diagram">
  <svg viewBox="0 0 640 202" role="img" aria-label="Comparação entre a memória de ativações do treinamento padrão e o checkpointing de ativações com recálculo no backward" data-pagefind-ignore>
    <defs>
      <marker id="ck-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="var(--text-mid)" />
      </marker>
    </defs>
    <!-- Row 1: Standard Backprop -->
    <text class="d-text-hi" x="18" y="24">Standard Backprop</text>
    <text class="d-text-low" x="622" y="24" text-anchor="end">3× forward FLOPs · high VRAM</text>
    <g transform="translate(18,38)">
      <rect class="d-box-accent" x="0" y="0" width="96" height="30" rx="4" /><text class="d-text-accent" x="48" y="19" text-anchor="middle">Layer 1 act</text>
      <rect class="d-box-accent" x="104" y="0" width="96" height="30" rx="4" /><text class="d-text-accent" x="152" y="19" text-anchor="middle">Layer 2 act</text>
      <rect class="d-box-accent" x="208" y="0" width="96" height="30" rx="4" /><text class="d-text-accent" x="256" y="19" text-anchor="middle">Layer 3 act</text>
      <rect class="d-box-accent" x="312" y="0" width="96" height="30" rx="4" /><text class="d-text-accent" x="360" y="19" text-anchor="middle">Layer 4 act</text>
      <rect class="d-box" x="430" y="0" width="174" height="30" rx="4" /><text class="d-text" x="517" y="19" text-anchor="middle">all kept in VRAM</text>
    </g>
    <!-- Divider -->
    <line class="d-grid" x1="16" y1="88" x2="624" y2="88" />
    <!-- Row 2: Activation Checkpointing -->
    <text class="d-text-accent" x="18" y="112">Activation Checkpointing</text>
    <text class="d-text-low" x="622" y="112" text-anchor="end">~4× forward FLOPs · low VRAM</text>
    <g transform="translate(18,126)">
      <rect class="d-box-accent" x="0" y="0" width="96" height="30" rx="4" /><text class="d-text-accent" x="48" y="19" text-anchor="middle">Saved ckpt</text>
      <rect class="d-box-muted" x="104" y="0" width="96" height="30" rx="4" stroke-dasharray="4 3" /><text class="d-text-low" x="152" y="19" text-anchor="middle">dropped</text>
      <rect class="d-box-accent" x="208" y="0" width="96" height="30" rx="4" /><text class="d-text-accent" x="256" y="19" text-anchor="middle">Saved ckpt</text>
      <rect class="d-box-muted" x="312" y="0" width="96" height="30" rx="4" stroke-dasharray="4 3" /><text class="d-text-low" x="360" y="19" text-anchor="middle">dropped</text>
      <rect class="d-box-alt" x="430" y="0" width="174" height="30" rx="4" /><text class="d-text-alt" x="517" y="19" text-anchor="middle">recompute in bwd</text>
    </g>
    <!-- Recompute arrows -->
    <path class="d-line-alt" stroke-dasharray="4 3" d="M 274,158 L 274,174 L 378,174 L 378,160" marker-end="url(#ck-arr)" />
    <text class="d-text-alt" x="326" y="190" text-anchor="middle">re-run forward slice during backward pass</text>
  </svg>
  <figcaption>O checkpointing de ativações descarta as ativações intermediárias durante o passe forward e recalcula cada segmento a partir do checkpoint salvo mais próximo durante a retropropagação, trocando ~33% de FLOPs extras por economias significativas de VRAM.</figcaption>
</figure>

## Treinamento com precisão mista (FP16, BF16, FP8)

Executar multiplicações de matrizes forward e backward em formatos de 16 ou 8 bits para aproveitar o throughput dos Tensor Cores e reduzir pela metade a largura de banda de memória, mantendo **pesos mestres em FP32** e acumulações de gradiente em FP32 para que atualizações pequenas não desapareçam por underflow até zero.

- **FP16** (5 bits de expoente, 10 bits de mantissa) tem alta precisão perto de 1, mas estoura acima de $65{,}504$, exigindo **loss scaling** dinâmico para evitar underflow/overflow de gradiente.
- **BF16** (8 bits de expoente, 7 bits de mantissa) iguala a faixa dinâmica completa do FP32 ($\sim 10^{\pm 38}$) sacrificando alguns bits de mantissa, eliminando o loss scaling e tornando-se o formato padrão de treinamento de LLMs.
- **FP8** (`E4M3` para pesos/ativações forward, `E5M2` para gradientes) dobra o throughput dos Tensor Cores em GPUs Hopper/Blackwell usando fatores de escala por bloco refinados.

<figure class="diagram">
  <svg viewBox="0 0 640 226" role="img" aria-label="Comparação do layout de bits de ponto flutuante para os formatos FP32, BF16, FP16 e FP8" data-pagefind-ignore>
    <!-- Legend at top -->
    <rect class="d-box" x="174" y="14" width="14" height="14" rx="2" /><text class="d-text-low" x="194" y="25">Sign (S)</text>
    <rect class="d-box-accent" x="282" y="14" width="14" height="14" rx="2" /><text class="d-text-accent" x="302" y="25">Exponent (range)</text>
    <rect class="d-box-alt" x="444" y="14" width="14" height="14" rx="2" /><text class="d-text-alt" x="464" y="25">Mantissa (precision)</text>
    <!-- Scale: 32 bits = 416px (13px per bit), start x=104 -->
    <!-- FP32: 1 + 8 + 23 -->
    <text class="d-text-hi" x="18" y="66">FP32</text>
    <text class="d-text-low" x="18" y="80">32-bit</text>
    <rect class="d-box" x="104" y="48" width="13" height="28" rx="3" /><text class="d-text-low" x="110.5" y="66" text-anchor="middle">1</text>
    <rect class="d-box-accent" x="119" y="48" width="104" height="28" rx="3" /><text class="d-text-accent" x="171" y="66" text-anchor="middle">8 exp</text>
    <rect class="d-box-alt" x="225" y="48" width="299" height="28" rx="3" /><text class="d-text-alt" x="374" y="66" text-anchor="middle">23 mantissa</text>
    <text class="d-text-low" x="534" y="66">master weights</text>
    <!-- BF16: 1 + 8 + 7 -->
    <text class="d-text-accent" x="18" y="114">BF16</text>
    <text class="d-text-low" x="18" y="128">16-bit</text>
    <rect class="d-box" x="104" y="96" width="13" height="28" rx="3" /><text class="d-text-low" x="110.5" y="114" text-anchor="middle">1</text>
    <rect class="d-box-accent" x="119" y="96" width="104" height="28" rx="3" /><text class="d-text-accent" x="171" y="114" text-anchor="middle">8 exp (=FP32)</text>
    <rect class="d-box-alt" x="225" y="96" width="91" height="28" rx="3" /><text class="d-text-alt" x="270" y="114" text-anchor="middle">7 mant</text>
    <text class="d-text-accent" x="330" y="114">LLM default · no overflow</text>
    <!-- FP16: 1 + 5 + 10 -->
    <text class="d-text-hi" x="18" y="162">FP16</text>
    <text class="d-text-low" x="18" y="176">16-bit</text>
    <rect class="d-box" x="104" y="144" width="13" height="28" rx="3" /><text class="d-text-low" x="110.5" y="162" text-anchor="middle">1</text>
    <rect class="d-box-accent" x="119" y="144" width="65" height="28" rx="3" /><text class="d-text-accent" x="151.5" y="162" text-anchor="middle">5 exp</text>
    <rect class="d-box-alt" x="186" y="144" width="130" height="28" rx="3" /><text class="d-text-alt" x="251" y="162" text-anchor="middle">10 mant</text>
    <text class="d-text-low" x="330" y="162">narrow range (needs loss scale)</text>
    <!-- FP8 E4M3: 1 + 4 + 3 -->
    <text class="d-text-hi" x="18" y="210">FP8</text>
    <text class="d-text-low" x="18" y="222">E4M3</text>
    <rect class="d-box" x="104" y="192" width="13" height="28" rx="3" /><text class="d-text-low" x="110.5" y="210" text-anchor="middle">1</text>
    <rect class="d-box-accent" x="119" y="192" width="52" height="28" rx="3" /><text class="d-text-accent" x="145" y="210" text-anchor="middle">4</text>
    <rect class="d-box-alt" x="173" y="192" width="39" height="28" rx="3" /><text class="d-text-alt" x="192.5" y="210" text-anchor="middle">3</text>
    <text class="d-text-low" x="226" y="210">2× Tensor Core throughput (block scaling)</text>
  </svg>
  <figcaption>O BF16 preserva o expoente de 8 bits do FP32 para uma faixa dinâmica ampla sem loss scaling, enquanto o FP8 reduz a memória e dobra o throughput de GEMM usando fatores de escala por bloco.</figcaption>
</figure>

## Picos de loss e Z-loss

Em grande escala, a loss de treinamento pode subitamente disparar para cima devido a logits de atenção descontrolados, batches de dados ruins ou overflow de precisão mista. Além do QK-Norm e do clipping de gradientes, o **Z-loss** adiciona uma pequena penalidade auxiliar proporcional a $\log^2 Z$ (onde $Z = \sum_j e^{z_j}$ é a função de partição do softmax), ancorando os logits finais perto de zero para que o softmax permaneça numericamente bem condicionado.

## Leis de scaling do Chinchilla

Leis de scaling empíricas (Hoffmann et al., 2022) que relacionam a loss de entropia cruzada final do pré-treinamento $L(N, D)$ ao número de parâmetros $N$ e aos tokens de treinamento $D$:

$$
L(N, D) = E + \frac{A}{N^\alpha} + \frac{B}{D^\beta}
$$

Para um **orçamento de compute de treinamento** fixo $C \approx 6ND$, o Chinchilla mostrou que o pré-treinamento ótimo em compute escala $N$ e $D$ de forma aproximadamente igual — cerca de **20 tokens por parâmetro** (por exemplo, 1,4T de tokens para um modelo de 70B).

Na prática moderna, porém, o custo de treinamento é apenas metade da história: o **custo de inferência** escala com $N$ para cada consulta servida depois. Consequentemente, as equipes deliberadamente **sobretreinam** modelos menores muito além do ótimo do Chinchilla (por exemplo, treinar um modelo de 8B em 15T de tokens — quase $2000$ tokens/parâmetro) para concentrar uma qualidade muito maior em um footprint barato de serving.

<figure class="diagram">
  <svg viewBox="0 0 640 232" role="img" aria-label="Curvas de scaling comparando a fronteira ótima em compute do Chinchilla com o sobretreinamento ótimo para inferência" data-pagefind-ignore>
    <!-- Plot box x: 64..424, y: 28..184 -->
    <g class="d-grid">
      <line x1="64" y1="54" x2="424" y2="54" />
      <line x1="64" y1="98" x2="424" y2="98" />
      <line x1="64" y1="142" x2="424" y2="142" />
      <line x1="154" y1="28" x2="154" y2="184" />
      <line x1="244" y1="28" x2="244" y2="184" />
      <line x1="334" y1="28" x2="334" y2="184" />
    </g>
    <g class="d-axis">
      <line x1="64" y1="24" x2="64" y2="184" />
      <line x1="64" y1="184" x2="430" y2="184" />
    </g>
    <!-- Labels -->
    <text class="d-text-low" x="244" y="206" text-anchor="middle">Training Compute C ≈ 6ND (log scale) →</text>
    <text class="d-text-low" x="24" y="106" text-anchor="middle" transform="rotate(-90 24 106)">Validation Loss (log)</text>
    <!-- Compute-optimal Chinchilla frontier (straight line on log-log) -->
    <line class="d-line-accent" x1="82" y1="44" x2="404" y2="164" />
    <!-- Individual model size curves curving off the frontier -->
    <!-- Small model (e.g. 8B) overtrained far right -->
    <path class="d-line-alt" d="M 102,42 Q 160,82 238,104 T 396,118" />
    <!-- Medium model (70B) -->
    <path class="d-line-dashed" d="M 186,74 Q 246,112 318,132 T 412,142" />
    <!-- Points -->
    <circle cx="152" cy="70" r="4.5" fill="var(--accent)" />
    <text class="d-text-accent" x="158" y="64">Chinchilla opt (~20 tok/param)</text>
    <circle cx="378" cy="117" r="4.5" fill="var(--accent-2)" />
    <text class="d-text-alt" x="378" y="106" text-anchor="end">overtrained small model</text>
    <!-- Right explanatory card -->
    <rect class="d-box" x="446" y="34" width="180" height="150" rx="6" />
    <text class="d-text-hi" x="460" y="58">Two Optima</text>
    <line class="d-line-accent" x1="460" y1="80" x2="484" y2="80" />
    <text class="d-text-accent" x="492" y="84">Train-optimal</text>
    <text class="d-text-low" x="460" y="100">min loss per train FLOP</text>
    <text class="d-text-low" x="460" y="114">D ≈ 20 × N</text>
    <line class="d-line-alt" x1="460" y1="140" x2="484" y2="140" />
    <text class="d-text-alt" x="492" y="144">Serve-optimal</text>
    <text class="d-text-low" x="460" y="160">smaller N, huge D</text>
    <text class="d-text-low" x="460" y="174">cheaper inference</text>
  </svg>
  <figcaption>O envelope do Chinchilla minimiza a loss para um orçamento fixo de FLOPs de treinamento (~20 tokens/parâmetro). Modelos modernos continuam intencionalmente ao longo de uma curva de tamanho fixo além da fronteira para maximizar a qualidade com baixo custo de serving.</figcaption>
</figure>
