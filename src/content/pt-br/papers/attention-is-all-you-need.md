---
title: 'Attention Is All You Need'
authors:
  [
    'Ashish Vaswani',
    'Noam Shazeer',
    'Niki Parmar',
    'Jakob Uszkoreit',
    'Llion Jones',
    'Aidan N. Gomez',
    'Lukasz Kaiser',
    'Illia Polosukhin',
  ]
year: 2017
link: 'https://arxiv.org/abs/1706.03762'
kind: paper
date: 2026-11-29
summary: 'Seis camadas de atenção substituem a recorrência e superam ensembles do WMT com 3,3 × 10¹⁸ FLOPs; as ablações mostram que o bloco importa mais que os ajustes.'
status: read
tags: ['architecture', 'training', 'position-encoding']
draft: false
---

A tese não é que a atenção ajuda, mas que ela é suficiente: seis camadas empilhadas de atenção, sem
recorrência e sem convolução, superam todos os ensembles publicados no WMT 2014 inglês-alemão enquanto
treinam em doze horas em oito P100s. O que não era óbvio em 2017 é o trade-off. A autoatenção é
quadrática no comprimento da sequência, então a aposta era que profundidade sequencial constante e
utilização de GPU venceriam a vantagem assintótica da recorrência nos comprimentos de frase. A tabela
de ablação é a parte que vale reler: quase toda escolha arquitetural que ela testa vale menos que uma
camada a mais.

## Método

Encoder e decoder têm seis camadas idênticas cada. Toda subcamada é envolta em conexão residual e
layer normalization. A camada do encoder é autoatenção seguida de uma feed-forward position-wise com
$d_{ff}=2048$; o decoder acrescenta autoatenção mascarada e cross-attention encoder–decoder. Todas as
subcamadas e embeddings produzem $d_{model}=512$, com $h=8$ cabeças de $d_k=d_v=64$. Embeddings de
entrada, embeddings de saída e a matriz pré-softmax compartilham pesos, escalados por
$\sqrt{d_{model}}$.

A atenção é um produto escalar escalonado. O fator $1/\sqrt{d_k}$ existe porque, para $q$ e $k$ de
variância unitária, o produto escalar tem variância $d_k$ e empurra o softmax para regiões saturadas:

$$
\mathrm{Attention}(Q,K,V)=\mathrm{softmax}\!\left(\frac{QK^{\top}}{\sqrt{d_k}}\right)V
$$

Multi-head projeta queries, keys e values $h$ vezes, roda a atenção em paralelo, concatena e projeta
com $W^O$. Como cada cabeça tem largura $d_{model}/h$, o custo total equivale ao de uma cabeça de
largura cheia; o ganho é atender a subespaços diferentes em vez de tirar a média entre eles.

Posições são senoides somadas na base das duas pilhas, com comprimentos de onda em progressão
geométrica de $2\pi$ a $10000\cdot 2\pi$, escolhidas para que um deslocamento fixo seja uma função
linear da codificação. Posições aprendidas marcam 25,7 contra 25,8 de BLEU no dev, então a escolha
compra extrapolação, não acurácia.

O treinamento usa Adam com $\beta_2=0.98$, $\epsilon=10^{-9}$, warmup linear de 4.000 passos e
decaimento inverso da raiz quadrada depois dele. Dropout de 0,1 é aplicado a toda saída de subcamada e
à soma de embedding e posição; o label smoothing é 0,1, o que, segundo os autores, prejudica a
perplexidade e ajuda o BLEU. O modelo base tem 65M de parâmetros e 100K passos (12 horas); o modelo
grande tem 213M e 300K passos (3,5 dias), oito P100s nos dois casos.

O argumento arquitetural está na Tabela 1, não em um benchmark. Uma camada de autoatenção custa
$O(n^2\cdot d)$ mas precisa de um passo sequencial e conecta quaisquer duas posições em um salto. Uma
camada recorrente custa $O(n\cdot d^2)$, precisa de $n$ passos sequenciais e $n$ saltos. A autoatenção
só é mais barata quando $n<d$, o que vale para os comprimentos de frase daqui e não em geral. É toda a
aposta, e é por isso que o paper é tanto sobre paralelismo quanto sobre qualidade.

<figure class="diagram">
  <svg viewBox="0 0 640 250" role="img" aria-label="Camadas recorrentes encadeiam n passos sequenciais enquanto a autoatenção conecta todas as posições em um passo a custo quadrático" data-pagefind-ignore>
    <defs>
      <marker id="ain-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="var(--text-mid)" />
      </marker>
      <marker id="ain-arr-accent" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="var(--accent)" />
      </marker>
    </defs>
    <text class="d-text-hi" x="320" y="22" text-anchor="middle">Depth of the computation graph</text>
    <text class="d-text-hi" x="24" y="56">Recurrent</text>
    <rect class="d-box" x="60" y="70" width="52" height="32" rx="5" />
    <text class="d-text" x="86" y="90" text-anchor="middle">x₁</text>
    <line class="d-line" x1="86" y1="102" x2="86" y2="110" marker-end="url(#ain-arr)" />
    <rect class="d-box" x="60" y="112" width="52" height="32" rx="5" />
    <text class="d-text" x="86" y="132" text-anchor="middle">x₂</text>
    <line class="d-line" x1="86" y1="144" x2="86" y2="152" marker-end="url(#ain-arr)" />
    <rect class="d-box" x="60" y="154" width="52" height="32" rx="5" />
    <text class="d-text" x="86" y="174" text-anchor="middle">x₃</text>
    <line class="d-line" x1="86" y1="186" x2="86" y2="194" marker-end="url(#ain-arr)" />
    <rect class="d-box" x="60" y="196" width="52" height="32" rx="5" />
    <text class="d-text" x="86" y="216" text-anchor="middle">x₄</text>
    <text class="d-text" x="126" y="86">n steps</text>
    <text class="d-text-low" x="126" y="102">path O(n)</text>
    <text class="d-text-hi" x="330" y="56">Self-attention</text>
    <rect class="d-box-accent" x="330" y="70" width="270" height="44" rx="6" />
    <text class="d-text-accent" x="465" y="88" text-anchor="middle">all pairs at once</text>
    <text class="d-text-low" x="465" y="104" text-anchor="middle">softmax(QKᵀ/√d_k)·V</text>
    <rect class="d-box" x="350" y="158" width="40" height="30" rx="4" />
    <text class="d-text" x="370" y="177" text-anchor="middle">x₁</text>
    <rect class="d-box" x="420" y="158" width="40" height="30" rx="4" />
    <text class="d-text" x="440" y="177" text-anchor="middle">x₂</text>
    <rect class="d-box" x="490" y="158" width="40" height="30" rx="4" />
    <text class="d-text" x="510" y="177" text-anchor="middle">x₃</text>
    <rect class="d-box" x="560" y="158" width="40" height="30" rx="4" />
    <text class="d-text" x="580" y="177" text-anchor="middle">x₄</text>
    <line class="d-line-accent" x1="370" y1="156" x2="400" y2="116" marker-end="url(#ain-arr-accent)" />
    <line class="d-line-accent" x1="440" y1="156" x2="445" y2="116" marker-end="url(#ain-arr-accent)" />
    <line class="d-line-accent" x1="510" y1="156" x2="500" y2="116" marker-end="url(#ain-arr-accent)" />
    <line class="d-line-accent" x1="580" y1="156" x2="555" y2="116" marker-end="url(#ain-arr-accent)" />
    <text class="d-text" x="330" y="214">1 step · path O(1)</text>
    <text class="d-text-low" x="320" y="238" text-anchor="middle">cost O(n²·d) per layer — the price of constant depth</text>
  </svg>
  <figcaption>A recorrência compra custo linear com profundidade linear; a autoatenção paga custo quadrático para colapsar o caminho entre quaisquer duas posições em um salto e a profundidade sequencial em um passo.</figcaption>
</figure>

## Evidência

Inglês-alemão usa cerca de 4,5M de pares de frases e um vocabulário BPE compartilhado de ~37K tokens;
inglês-francês usa 36M de frases e um vocabulário word-piece de 32K. O modelo base alcança 27,3 de
BLEU em EN-DE e 38,1 em EN-FR; o modelo grande alcança 28,4 e 41,8. O 28,4 está mais de 2 BLEU acima
do melhor ensemble reportado anteriormente (ConvS2S, 26,36). A decodificação usa beam 4, penalidade de
comprimento 0,6 e média dos últimos cinco checkpoints no base e vinte no grande.

A coluna de custo da Tabela 2 é o resultado mais silencioso. O modelo base é creditado com
3,3 × 10¹⁸ FLOPs, contra 9,6 × 10¹⁸ do ConvS2S e 2,3 × 10¹⁹ do GNMT+RL, e pontua acima dos dois. O
modelo grande custa cerca de sete vezes o base para 1,1 BLEU.

<figure class="diagram">
  <svg viewBox="0 0 640 280" role="img" aria-label="Gráfico de dispersão do BLEU inglês-alemão contra FLOPs de treinamento estimados da Tabela 2, com o Transformer base na borda esquerda e a maior qualidade por compute" data-pagefind-ignore>
    <text class="d-text-hi" x="320" y="20" text-anchor="middle">Quality against estimated training compute</text>
    <text class="d-text-low" x="86" y="46">BLEU (EN-DE)</text>
    <line class="d-grid" x1="248" y1="60" x2="248" y2="210" stroke-dasharray="4 4" />
    <line class="d-grid" x1="418" y1="60" x2="418" y2="210" stroke-dasharray="4 4" />
    <line class="d-grid" x1="588" y1="60" x2="588" y2="210" stroke-dasharray="4 4" />
    <line class="d-grid" x1="78" y1="150" x2="600" y2="150" stroke-dasharray="4 4" />
    <line class="d-grid" x1="78" y1="90" x2="600" y2="90" stroke-dasharray="4 4" />
    <line class="d-axis" x1="78" y1="210" x2="600" y2="210" />
    <line class="d-axis" x1="78" y1="60" x2="78" y2="210" />
    <text class="d-text-low" x="70" y="214" text-anchor="end">24</text>
    <text class="d-text-low" x="70" y="154" text-anchor="end">26</text>
    <text class="d-text-low" x="70" y="94" text-anchor="end">28</text>
    <text class="d-text-low" x="78" y="228" text-anchor="middle">10¹⁸</text>
    <text class="d-text-low" x="248" y="228" text-anchor="middle">10¹⁹</text>
    <text class="d-text-low" x="418" y="228" text-anchor="middle">10²⁰</text>
    <text class="d-text-low" x="588" y="228" text-anchor="middle">10²¹</text>
    <text class="d-text-low" x="340" y="248" text-anchor="middle">training FLOPs, estimated from wall-clock × GPUs</text>
    <circle class="d-cell-alt" cx="245" cy="175" r="5" />
    <text class="d-text-alt" x="255" y="180">ConvS2S</text>
    <circle class="d-cell-alt" cx="310" cy="192" r="5" />
    <text class="d-text-alt" x="320" y="197">GNMT+RL</text>
    <circle class="d-cell-alt" cx="299" cy="149" r="5" />
    <text class="d-text-low" x="286" y="139" text-anchor="end">MoE</text>
    <circle class="d-cell-alt" cx="399" cy="139" r="5" />
    <text class="d-text-alt" x="409" y="134">ConvS2S ens.</text>
    <circle class="d-cell-alt" cx="461" cy="141" r="5" />
    <text class="d-text-alt" x="471" y="150">GNMT+RL ens.</text>
    <circle class="d-cell-hi" cx="166" cy="111" r="5" />
    <text class="d-text-accent" x="176" y="107">base 27.3</text>
    <circle class="d-cell-hi" cx="310" cy="78" r="5" />
    <text class="d-text-accent" x="320" y="74">big 28.4</text>
  </svg>
  <figcaption>Os números de inglês-alemão da Tabela 2 em eixo logarítmico de compute: o modelo base fica à esquerda de toda baseline com BLEU maior, e o modelo grande compra 1,1 BLEU por cerca de sete vezes o compute.</figcaption>
</figure>

A tabela de ablação é um conjunto de comparações no dev com 25,8 BLEU para a configuração base. A
largura da atenção importa pouco: uma cabeça marca 24,9, 32 cabeças 25,4, e encolher $d_k$ para 16 cai
para 25,1. Profundidade importa mais: duas camadas marcam 23,7 e quatro 25,3, enquanto oito dão 25,5 —
não melhor que seis. Capacidade além do bloco ajuda modestamente: largura 1024 chega a 26,0 e uma
feed-forward interna de 4096 chega a 26,2. Regularização sustenta o resultado: sem dropout cai para
24,6, sem label smoothing para 25,3. Trocar senoides por posições aprendidas não muda nada mensurável
(25,7).

Em parsing de constituintes do inglês, um modelo de quatro camadas com $d_{model}=1024$ alcança 91,3 de
F1 treinado no conjunto WSJ de 40K frases, contra 91,7 do melhor parser discriminativo, e 92,7 no
cenário semissupervisionado com cerca de 17M de frases, contra 93,3 de uma gramática RNN. Os autores
observam que só dropout, learning rates e tamanho do beam foram ajustados na Seção 22.

## Limites e modos de falha

Todo número é uma execução única. Não há seeds, barras de erro nem testes de significância, e as
ablações são deltas de BLEU no conjunto de desenvolvimento de 0,1–2 pontos — 25,8 contra 25,7 é ruído,
e a afirmação de que senoides são tão boas quanto posições aprendidas é, na prática, a afirmação de
que este experimento não consegue distingui-las.

O paper se contradiz no inglês-francês. O resumo e a Tabela 2 reportam 41,8 para o modelo grande; o
texto de resultados diz 41,0. A alegação de estado da arte em modelo único depende de qual está certo,
e o leitor não consegue resolver isso pelo paper. O número EN-DE, 28,4, é consistente.

O eixo de compute é estimado, não medido: tempo de parede vezes número de GPUs vezes um throughput
sustentado assumido, com valores diferentes para K80, K40, M40 e P100. As baselines são números da
literatura treinados no próprio hardware e orçamento, não reexecuções em condições pareadas. "Mais
barato" aqui significa "menos FLOPs estimados", o que é a comparação certa, mas não uma comparação
controlada.

O custo quadrático é testado apenas nos comprimentos de frase do WMT. Não há experimento de documento
longo, nem curva de scaling, e a atenção restrita é explicitamente deixada para trabalho futuro. O
resultado de parsing usa profundidade e largura diferentes das dos modelos de tradução, com pouco
ajuste, então é melhor lido como sinal de generalidade do que como vitória em benchmark.

A interpretabilidade é afirmada qualitativamente: mapas de atenção no apêndice parecem sintáticos, sem
métrica e sem ablação das cabeças que os produzem.

## O que isso muda

Modelos de sequência deveriam ser comparados por profundidade sequencial e comprimento de caminho, não
só por FLOPs. Essa reformulação é o que tornou possível treinar com mais dados e mais GPUs sem um teto
com forma de recorrência, e é a pré-condição para a era de scaling.

O bloco em si virou o padrão: residual mais layer normalization em toda subcamada, oito cabeças de 64
na largura 512, pesos compartilhados de embedding e softmax, senoides fixas. As ablações dizem que o
bloco é a contribuição — a maioria dos botões é indiferente, e profundidade é o único que não é.

Qualidade por FLOP estimado virou uma coluna padrão de relato, e este paper é o modelo disso. A
ressalva acompanha a prática: estimativas a partir de tempo de parede não são comparações com compute
pareado, e o campo ainda as reporta como se fossem.

## Minha leitura

