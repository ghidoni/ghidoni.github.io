---
title: 'Large Payments Model'
authors:
  [
    'Natraj Raman',
    'Abhenandhan Manoharan',
    'Vishwasreddy Thuniki',
    'Dhvani Kansara',
    'Anirudh Som',
    'Hassan Firouzi',
    'Kostis Gourgoulias',
    'Laukik Hoshing',
    'Sudhir Kanala',
    'Austin Reiter',
    'Ebby Abdul',
    'Shantanu Chandra',
    'Ryan Schmiedl',
    'Zack Anderson',
    'Sumitra Ganesh',
  ]
year: 2026
link: 'https://arxiv.org/abs/2611.15814'
kind: preprint
date: 2026-12-09
summary: 'Dois modelos de fundação para pagamentos que compartilham um encoder por campo: variantes por transação e por histórico superam baselines específicos em até 90% relativo, servindo abaixo de 60 ms p99.'
status: read
tags: ['transactions', 'architecture', 'training']
draft: false
---

Modelos de pagamento para fraude, resposta de autorização, retentativas e triagem de ACH leem os mesmos
campos da transação, mas costumam ser construídos e ajustados uma tarefa por vez. O LPM é um único
encoder por campo, pré-treinado em até 400B tokens de pagamento, com duas arquiteturas construídas sobre
ele: um modelo por transação para scoring com restrição de latência e um modelo de sequência que agrupa o
histórico em canais latentes. O paper reporta ganhos relativos de 5–90% sobre baselines específicos e um
serviço em produção a 60 ms de p99, mas os baselines e as métricas absolutas não são divulgados, então
os números são tamanhos de efeito.

## Método

Uma transação é uma tupla de campos de esquema fixo: valores e tempos contínuos, identificadores
categóricos e texto livre. Um encoder por campo mapeia cada campo para uma largura comum, mantendo um
identificador de campo aprendido mesmo quando o valor está mascarado, de modo que um merchant mascarado é
distinguível de um código de resposta mascarado. Campos relacionados compartilham parâmetros do encoder
de valor e carregam pequenos termos de escala e deslocamento por campo.

Campos numéricos têm três ramos após o escalonamento por quantis para $[0,1]$: o valor escalonado, uma
base de Fourier aprendida e uma interpolação linear por partes sobre centros aprendidos. O ramo de
Fourier captura a não linearidade global; o ramo por partes resolve limiares locais. Identificadores de
alta cardinalidade — cartões, merchants, contas — usam embeddings particionados não uniformes: o
vocabulário é dividido em bins que recebem larguras diferentes, então valores frequentes ganham
capacidade e a cauda não força uma tabela $V_c D$.

<figure class="diagram">
  <svg viewBox="0 0 640 270" role="img" aria-label="Comparação lado a lado das arquiteturas Independent, por transação, e Sequence, por histórico de entidade, mostrando codificação de campos, mascaramento, pooling e cabeças de predição" data-pagefind-ignore>
    <defs>
      <marker id="lpm-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="var(--text-mid)" />
      </marker>
    </defs>
    <text class="d-text-hi" x="320" y="20" text-anchor="middle">One encoder, two ways to spend context</text>
    <rect class="d-box-alt" x="16" y="36" width="290" height="212" rx="6" />
    <text class="d-text-alt" x="161" y="56" text-anchor="middle">Independent · one transaction</text>
    <rect class="d-box" x="32" y="70" width="120" height="42" rx="5" />
    <text class="d-text" x="92" y="88" text-anchor="middle">fields + aggregates</text>
    <text class="d-text-low" x="92" y="103" text-anchor="middle">≈150 / ≈300</text>
    <line class="d-line" x1="152" y1="91" x2="172" y2="91" marker-end="url(#lpm-arr)" />
    <rect class="d-box-accent" x="178" y="70" width="112" height="42" rx="5" />
    <text class="d-text-accent" x="234" y="88" text-anchor="middle">[ROW] + L blocks</text>
    <text class="d-text-low" x="234" y="103" text-anchor="middle">bidirectional</text>
    <line class="d-line" x1="234" y1="112" x2="234" y2="136" marker-end="url(#lpm-arr)" />
    <rect class="d-box" x="146" y="142" width="176" height="40" rx="5" />
    <text class="d-text" x="234" y="160" text-anchor="middle">field heads + [ROW] embed</text>
    <text class="d-text-low" x="234" y="174" text-anchor="middle">reconstruction targets</text>
    <text class="d-text-low" x="32" y="204">masks: random · logical span · lifecycle</text>
    <text class="d-text-low" x="32" y="222">cost independent of history length</text>
    <rect class="d-box-accent" x="334" y="36" width="290" height="212" rx="6" />
    <text class="d-text-accent" x="479" y="56" text-anchor="middle">Sequence · entity history</text>
    <rect class="d-box" x="350" y="70" width="110" height="42" rx="5" />
    <text class="d-text" x="405" y="88" text-anchor="middle">T × fields</text>
    <text class="d-text-low" x="405" y="103" text-anchor="middle">6 months of history</text>
    <line class="d-line" x1="460" y1="91" x2="480" y2="91" marker-end="url(#lpm-arr)" />
    <rect class="d-box" x="486" y="70" width="122" height="42" rx="5" />
    <text class="d-text" x="547" y="88" text-anchor="middle">pool → M latents</text>
    <text class="d-text-low" x="547" y="103" text-anchor="middle">M ≈ 20% of fields</text>
    <line class="d-line" x1="547" y1="112" x2="547" y2="136" marker-end="url(#lpm-arr)" />
    <rect class="d-box-accent" x="452" y="142" width="156" height="40" rx="5" />
    <text class="d-text-accent" x="530" y="160" text-anchor="middle">intra ⇄ inter × L</text>
    <text class="d-text-low" x="530" y="174" text-anchor="middle">causal through time</text>
    <text class="d-text-low" x="350" y="204">dense supervision: current and next step</text>
    <text class="d-text-low" x="350" y="222">O(M T²) temporal attention</text>
  </svg>
  <figcaption>As duas variantes compartilham o encoder por campo e diferem só em de onde vem o contexto: agregados fixos dentro de um registro, ou um histórico de entidade agrupado com atenção intra e inter-transação intercalada.</figcaption>
</figure>

O modelo Independent prepende um token `[ROW]` aprendido aos embeddings de campo e roda blocos
bidirecionais de transformer sobre eles. As máscaras vêm de três fontes: campos aleatórios, spans
lógicos que removem um grupo relacionado, como todos os campos de cartão, e máscaras de ciclo de vida
que retêm desfechos ainda não conhecidos no ponto de decisão. Só valores mascarados contribuem para a
loss, através de cabeças por campo; um gargalo opcional produz features compactas para modelos de árvore.

O modelo Sequence agrupa cada transação em $M$ canais latentes, cerca de 20% do número de campos, e então
alterna um bloco intra-transação — bidirecional entre latentes, com cross-attention para os embeddings de
campo — com um bloco inter-transação causal por canal. A supervisão é densa em cada passo elegível, com
um offset por tarefa de zero para rótulos correntes e um para o próximo. A atenção temporal custa
$O(MT^2)$, que é o motivo do agrupamento.

Downstream, cabeças pré-treinadas podem ser reutilizadas diretamente, ou uma nova cabeça, adaptadores
LoRA ou features de gargalo podem ser treinados sobre representações congeladas. A destilação para um LPM
menor ou para XGBoost é opcional.

## Evidência

Sete configurações em dois domínios, cada uma contra um baseline específico: detecção de fraude (average
precision), resposta de rede fina (~100 classes, macro-F1), uma tarefa de resposta grossa e desfecho de
retentativa (AP) em Merchant Services. Todo ganho é relativo a um baseline cuja identidade e pontuação
absoluta não são divulgadas.

O modelo Independent melhora a AP de fraude em 62,7% e o Sequence em 85,5%; o macro-F1 da resposta fina
em 80,0% e 89,5%; a resposta grossa em 4,5% e 8,4%; a AP de retentativa em 22,8% nos dois. Em Treasury
Services, o recall de fraude em ACH sobe 27,4% por volume e 63,5% por valor em um orçamento fixo de
revisão, enquanto a fraude em wire sobe 5,6% por volume e 0,0% por valor.

<figure class="diagram">
  <svg viewBox="0 0 640 240" role="img" aria-label="Gráfico de barras agrupadas do ganho relativo sobre baselines específicos para os modelos Independent e Sequence em tarefas de fraude, resposta de rede e retentativa" data-pagefind-ignore>
    <text class="d-text-hi" x="320" y="20" text-anchor="middle">Relative uplift over task-specific baselines</text>
    <line class="d-axis" x1="70" y1="196" x2="620" y2="196" />
    <line class="d-grid" x1="70" y1="158.5" x2="620" y2="158.5" stroke-dasharray="3 5" />
    <line class="d-grid" x1="70" y1="121" x2="620" y2="121" stroke-dasharray="3 5" />
    <line class="d-grid" x1="70" y1="83.5" x2="620" y2="83.5" stroke-dasharray="3 5" />
    <text class="d-text-low" x="62" y="200" text-anchor="end">0</text>
    <text class="d-text-low" x="62" y="162" text-anchor="end">25</text>
    <text class="d-text-low" x="62" y="125" text-anchor="end">50</text>
    <text class="d-text-low" x="62" y="87" text-anchor="end">75</text>
    <rect class="d-box-alt" x="96" y="101.9" width="42" height="94.1" rx="2" />
    <text class="d-text-alt" x="117" y="94" text-anchor="middle">62.7</text>
    <rect class="d-box-accent" x="142" y="67.7" width="42" height="128.3" rx="2" />
    <text class="d-text-accent" x="163" y="60" text-anchor="middle">85.5</text>
    <rect class="d-box-alt" x="248" y="76" width="42" height="120" rx="2" />
    <text class="d-text-alt" x="269" y="68" text-anchor="middle">80.0</text>
    <rect class="d-box-accent" x="294" y="61.7" width="42" height="134.3" rx="2" />
    <text class="d-text-accent" x="315" y="54" text-anchor="middle">89.5</text>
    <rect class="d-box-alt" x="400" y="189.2" width="42" height="6.8" rx="2" />
    <text class="d-text-alt" x="421" y="181" text-anchor="middle">4.5</text>
    <rect class="d-box-accent" x="446" y="183.4" width="42" height="12.6" rx="2" />
    <text class="d-text-accent" x="467" y="175" text-anchor="middle">8.4</text>
    <rect class="d-box-alt" x="540" y="161.8" width="42" height="34.2" rx="2" />
    <text class="d-text-alt" x="561" y="154" text-anchor="middle">22.8</text>
    <rect class="d-box-accent" x="586" y="161.8" width="42" height="34.2" rx="2" />
    <text class="d-text-accent" x="607" y="154" text-anchor="middle">22.8</text>
    <text class="d-text" x="117" y="216" text-anchor="middle">fraud</text>
    <text class="d-text" x="269" y="216" text-anchor="middle">response</text>
    <text class="d-text-low" x="269" y="230" text-anchor="middle">fine</text>
    <text class="d-text" x="421" y="216" text-anchor="middle">response</text>
    <text class="d-text-low" x="421" y="230" text-anchor="middle">coarse</text>
    <text class="d-text" x="584" y="216" text-anchor="middle">retry</text>
    <rect class="d-box-alt" x="96" y="34" width="10" height="10" rx="2" />
    <text class="d-text-low" x="110" y="43">Independent</text>
    <rect class="d-box-accent" x="190" y="34" width="10" height="10" rx="2" />
    <text class="d-text-low" x="204" y="43">Sequence</text>
  </svg>
  <figcaption>Tabela 1: contexto de sequência vale 23 pontos em fraude e 9,5 em resposta fina, mas quase nada em retentativa e só 4–8% na tarefa de resposta grossa.</figcaption>
</figure>

A reutilização é testada em um alvo ausente do pré-treinamento: se uma recusa retentada é aprovada
eventualmente. Uma sonda linear sobre embeddings `[ROW]` congelados, com menos de 1K parâmetros, fica
2,1% abaixo do baseline; pooling por atenção sobre embeddings de campo (cerca de 110K parâmetros) fica
1,3% abaixo; LoRA com cabeça `[ROW]` (cerca de 670K) fica 0,5% acima.

A estrutura da representação é checada no espaço de 768 dimensões, não no UMAP. Com $k=30$, o macro-F1
de $k$-NN é 0,889 para método de pagamento, 0,604 para categoria de merchant e 0,793 para resposta de
rede, contra nulos de rótulos permutados de 0,098, 0,079 e 0,163. O último é o interessante: a resposta de
rede é mascarada na extração, então a representação se organiza em torno de um desfecho que nunca vê.

Escala: na AP de fraude, o Independent ganha 95% sobre a referência de 18B tokens em 400B, enquanto o
Sequence é não monotônico com capacidade fixa e precisa de um modelo maior para chegar a cerca de 81% em
400B. Capacidade ajuda as duas tarefas; o ganho de resposta fina do Sequence vai de cerca de 3% no tier
pequeno para 35% no médio.

Destilação de um professor médio de Treasury: um aluno LPM pequeno perde 5,8% de AP, um XGBoost
destilado 16,7%, e o mesmo XGBoost com rótulos duros 24,9%. Comprimento de sequência é a ablação mais
útil: com $T=1$ o modelo de sequência mantém 58% da AP de fraude de $T=32$, 86% com $T=8$ e cerca de 94%
com $T=24$; resposta de rede mantém mais de 99% com $T=8$, e a tarefa fina 87% com $T=1$.

Operacionalmente, o serviço roda em EKS com contextos CUDA compartilhados, batching adaptativo e ONNX
Runtime: milhões de transações por dia, p99 abaixo de 60 ms, picos de 500 por segundo, abaixo de
$0,0001 por transação.

## Limites e modos de falha

Todos os resultados são relativos a baselines que não são nomeados nem pontuados absolutamente, por
razões operacionais declaradas. Esse é o maior obstáculo: um ganho de 62,7% de AP pode significar um
modelo forte em uma tarefa difícil ou um baseline fraco. O recall de Treasury é reportado em um orçamento
fixo de revisão que não é quantificado.

Não há seeds, barras de erro ou testes de significância em lugar nenhum. As tabelas reportam "o melhor
checkpoint avaliado" por par arquitetura–alvo, o que é seleção contra a avaliação; sem um protocolo
separado, isso infla o ganho por uma quantidade desconhecida.

As arquiteturas não são pareadas em parâmetros — os tiers são relativos dentro de uma arquitetura — então
o buraco de 23 pontos em fraude confunde contexto temporal com capacidade, como o próprio estudo de
capacidade mostra.

As features incluem agregados engenheirados em janelas de 7 dias, 30 dias, 365 dias e 3 anos, calculados
offline. São o que um baseline específico também usaria, e o paper concede que sua contribuição não foi
isolada. Até ser, "representation learning substitui feature engineering" não é o que esta avaliação
mostra.

Os tamanhos de modelo são tiers no texto; contagens de parâmetros ficam numa figura. O compute é contagem
de tokens (até 400B), não horas de GPU ou FLOPs. O corpus é uma janela de 5 meses com um mês de gap e
dois meses fora do tempo; a amostragem por entidade é estratificada por atividade, mas a alocação não é
especificada, então a composição do corpus não pode ser inspecionada.

A cobertura são duas franquias do JPMorgan. Fraude em wire, 5,6% por volume e 0,0% por valor, é uma falha
que o paper atribui à cobertura esparsa; o modelo entre pagamentos que testaria a tese de "camada
reutilizável" é trabalho futuro. O mascaramento por ciclo de vida, talvez a ideia mais transferível, não
tem ablação contra mascaramento uniforme.

## O que isso muda

A identidade do campo é uma decisão de modelagem que vale codificar explicitamente. Manter o token de
campo quando o valor é mascarado, compartilhar encoders de valor entre campos relacionados e dividir
vocabulários de alta cardinalidade em tiers de capacidade são escolhas baratas que um pipeline tabular ou
de texto genérico não faz.

O contexto deveria ser orçado por tarefa, não por modelo. Fraude continua melhorando com histórico e
precisa de cerca de 24 transações para chegar a 94% do placar de 32 passos; predição de resposta obtém
essencialmente todo o benefício com oito. Servir um único modelo de histórico para as duas desperdiça
latência na tarefa que não precisa, e o desenho de duas variantes do paper é um template razoável para
essa divisão.

Mascarar até a fronteira de informação do momento da decisão é o truque de autossupervisão reutilizável.
Reter desfechos pós-autorização durante o pré-treinamento é o que torna a representação utilizável na
autorização, e é a parte da receita com mais chance de transferir para outros domínios com rótulos
atrasados e dependentes de ciclo de vida.
