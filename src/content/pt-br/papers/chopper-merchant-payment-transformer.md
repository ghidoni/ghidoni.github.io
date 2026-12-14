---
title: 'Chopper: A Merchant-Level Payment Transformer for Credit Card Fraud Detection'
authors:
  [
    'Claudio Salvatore Arcidiacono',
    'Ryan C. G. Chaves',
    'Roman Y. Enzmann',
    'Georgios Kolovos',
  ]
year: 2026
link: 'https://arxiv.org/abs/2612.06476'
kind: preprint
date: 2026-12-10
summary: 'Um transformer de 6,2M de parâmetros sobre grades de pagamentos por merchant: identidades em rank tokens e pré-treinamento com patches dão +105% de PR-AUC sobre um baseline GBDT de 300 features em 5M de pagamentos fora do tempo.'
status: read
tags: ['transactions', 'architecture', 'training']
draft: false
---

Rajadas de card testing e identidades reutilizadas entre cartões não relacionados são padrões que vivem
no fluxo de pagamentos que um merchant recebe, não em um pagamento isolado. O Chopper modela esse fluxo
diretamente: um transformer de 6,2M de parâmetros sobre uma grade de até 512 pagamentos, pré-treinado
reconstruindo patches mascarados e ajustado para fraude. O movimento metodológico mais afiado do paper é
o baseline — um GBDT que recebe as mesmas sequências através de 300+ features de contexto engenheiradas
— o que faz do +105% de PR-AUC uma alegação sobre classe de modelo, não sobre ver mais dados.

## Método

Uma amostra é o fluxo de pagamentos do merchant até o pagamento pontuado, mais atributos do merchant e
um rótulo de fraude. A janela é dividida 256/256: o bloco recente guarda os últimos 256 pagamentos,
independentemente do desfecho; o bloco histórico guarda pagamentos antigos já pagos, criados mais de 60
dias antes do mês pontuado, até metade deles sendo os pagamentos com fraude conhecida mais recentes do
merchant. Rótulos e desfechos aparecem só se estavam disponíveis no momento do scoring, e o bloco
histórico é compartilhado por todos os pagamentos pontuados de um merchant no mesmo mês.

Todo atributo vira um token `attribute=value` de um vocabulário plano. Valores categóricos ganham token
acima de um piso de frequência de 0,01%; numéricos são agrupados em 100 buckets por quantil, com bordas
escolhidas à mão para campos de baixa cardinalidade e escala logarítmica para tempo decorrido.
Atributos de identidade — número de cartão, nome do portador, email — são, em vez disso,
**tokenizados por rank** dentro da sequência: valores vistos uma vez viram `unique`, valores repetidos
são ranqueados pela contagem de ocorrências (empates para o mais recente), ranks além de 32 colapsam em
`rank32`, e ausentes viram `NULL`. O vocabulário é, portanto, de 34 tokens por atributo de identidade
independentemente da cardinalidade, e `rank1` significa a mesma coisa em toda sequência.

<figure class="diagram">
  <svg viewBox="0 0 640 280" role="img" aria-label="Grade de pagamentos por tokens com atenção de features dentro de um pagamento, atenção de tempo entre pagamentos via summary tokens, e um exemplo de tokenização por rank para atributos de cartão e nome" data-pagefind-ignore>
    <text class="d-text-hi" x="320" y="20" text-anchor="middle">Two attention axes over one payment grid</text>
    <text class="d-text-low" x="16" y="46">payment 1</text>
    <rect class="d-box-accent" x="96" y="34" width="24" height="16" rx="3" />
    <text class="d-text-low" x="108" y="46" text-anchor="middle">s₁</text>
    <rect class="d-box-accent" x="126" y="34" width="24" height="16" rx="3" />
    <text class="d-text-low" x="138" y="46" text-anchor="middle">s₂</text>
    <rect class="d-box" x="156" y="34" width="24" height="16" rx="3" />
    <rect class="d-box" x="186" y="34" width="24" height="16" rx="3" />
    <rect class="d-box" x="216" y="34" width="24" height="16" rx="3" />
    <text class="d-text-low" x="234" y="46">… attributes</text>
    <text class="d-text-low" x="16" y="70">payment 2</text>
    <rect class="d-box-accent" x="96" y="58" width="24" height="16" rx="3" />
    <text class="d-text-low" x="108" y="70" text-anchor="middle">s₁</text>
    <rect class="d-box-accent" x="126" y="58" width="24" height="16" rx="3" />
    <text class="d-text-low" x="138" y="70" text-anchor="middle">s₂</text>
    <rect class="d-box" x="156" y="58" width="24" height="16" rx="3" />
    <rect class="d-box" x="186" y="58" width="24" height="16" rx="3" />
    <rect class="d-box" x="216" y="58" width="24" height="16" rx="3" />
    <text class="d-text-low" x="16" y="94">payment T</text>
    <rect class="d-box-accent" x="96" y="82" width="24" height="16" rx="3" />
    <text class="d-text-low" x="108" y="94" text-anchor="middle">s₁</text>
    <rect class="d-box-accent" x="126" y="82" width="24" height="16" rx="3" />
    <text class="d-text-low" x="138" y="94" text-anchor="middle">s₂</text>
    <rect class="d-box" x="156" y="82" width="24" height="16" rx="3" />
    <rect class="d-box" x="186" y="82" width="24" height="16" rx="3" />
    <rect class="d-box" x="216" y="82" width="24" height="16" rx="3" />
    <text class="d-text-low" x="300" y="46">feature layer: attention inside one payment</text>
    <text class="d-text-low" x="300" y="70">time layer: attention across payments,</text>
    <text class="d-text-low" x="300" y="86">summary tokens only, RoPE on elapsed time</text>
    <text class="d-text-low" x="300" y="110">attribute tokens from different payments</text>
    <text class="d-text-low" x="300" y="126">only meet through the summary tokens</text>
    <line class="d-axis" x1="16" y1="148" x2="624" y2="148" />
    <text class="d-text-hi" x="16" y="172">rank tokenisation</text>
    <text class="d-text-low" x="16" y="194">5 payments share one name, 2 share one card</text>
    <text class="d-text-accent" x="16" y="216">card A → rank1 in both blocks</text>
    <text class="d-text-low" x="16" y="238">a name seen twice → rank2 · a new card → unique</text>
    <text class="d-text-low" x="16" y="260">34 tokens per identity field, any cardinality</text>
  </svg>
  <figcaption>Summary tokens são o único canal entre pagamentos, então a repetição precisa ser carregada pelos tokens: rank1 faz um cartão que recorre nos blocos histórico e recente ser o mesmo símbolo.</figcaption>
</figure>

O encoder tem 12 blocos pre-norm alternando pelo conjunto de atenção: camadas de feature fazem
self-attention completa sobre os quatro summary tokens mais todos os atributos de um pagamento; camadas
de tempo fazem self-attention sobre os summary tokens entre pagamentos, um fluxo por summary token, com
pesos compartilhados entre fluxos. A pilha começa com uma camada de feature e termina com uma de tempo,
então a última camada atualiza só os summary tokens do pagamento pontuado, que a cabeça de fraude lê.
Camadas de tempo usam posições rotativas $\pi_t=-\phi(\delta_t)$ com $\phi(\delta)=8\ln(1+\delta/8)$,
então a atenção depende da razão logarítmica dos tempos decorridos — um minuto contra uma hora importa,
400 contra 402 dias não.

O pré-treinamento mascara patches retangulares sobre atributos × pagamentos consecutivos, em quatro
modos: célula única, span de coluna, span de grupo de atributos mutuamente deriváveis e evento inteiro.
Spans de grupo recebem metade dos patches; os quatro modos são sorteados em 0,1/0,2/0,5/0,2. Os patches
são dimensionados para mascarar 15% das células elegíveis, com correção de 1,1 para sobreposição, e a
cabeça de célula mascarada vê a célula, os summary tokens do seu pagamento e o vetor do merchant.
Células `unique`/`NULL` de identidade recebem peso 0,15 para que a loss se concentre nos poucos valores
que se repetem. O fine-tuning é uma cabeça linear sobre os summary tokens do pagamento pontuado com BCE,
full-parameter, por uma época; o treino leva cerca de 14 horas de pré-treinamento mais 3 horas de
fine-tuning em uma A100 80GB.

## Evidência

O conjunto de teste é um mês fora do tempo (julho de 2026) com cerca de 5M de pagamentos de cartão na
prevalência real, com rótulos conhecidos dois meses depois. O baseline é um LightGBM com 39 features de
pagamento/merchant mais mais de 300 features de contexto calculadas das mesmas sequências sob as mesmas
regras de visibilidade de rótulo, selecionadas e ajustadas por validação cruzada. As métricas absolutas
são retidas por sensibilidade comercial, então todo resultado é uma melhoria relativa (RI) sobre esse
baseline.

O Chopper, promediado em cinco seeds, reporta +105,2% de PR-AUC ± 8,4, +27,2% de recall a 1% de FPR ± 1,1
e +11,7% de pROC-AUC ± 0,3. O ganho de PR-AUC é o maior: o topo do ranking é onde o modelo acrescenta
mais.

<figure class="diagram">
  <svg viewBox="0 0 640 230" role="img" aria-label="Três painéis de barras mostrando a melhoria relativa sobre o baseline GBDT para PR-AUC, recall e ROC-AUC parcial, comparando o modelo padrão com mascaramento aleatório, tokenização por hash e sem bloco histórico" data-pagefind-ignore>
    <text class="d-text-hi" x="320" y="20" text-anchor="middle">Relative improvement over the GBDT baseline</text>
    <line class="d-axis" x1="16" y1="190" x2="624" y2="190" />
    <text class="d-text" x="90" y="210" text-anchor="middle">PR-AUC</text>
    <text class="d-text" x="300" y="210" text-anchor="middle">recall @1% FPR</text>
    <text class="d-text" x="510" y="210" text-anchor="middle">pROC-AUC</text>
    <rect class="d-box-accent" x="30" y="90" width="22" height="100" rx="2" />
    <rect class="d-box-alt" x="56" y="128" width="22" height="62" rx="2" />
    <rect class="d-box-muted" x="82" y="131.5" width="22" height="58.5" rx="2" />
    <rect class="d-box" x="108" y="103" width="22" height="87" rx="2" />
    <text class="d-text-accent" x="41" y="84" text-anchor="middle">105.2</text>
    <text class="d-text-low" x="67" y="122" text-anchor="middle">65.6</text>
    <text class="d-text-low" x="93" y="125" text-anchor="middle">61.6</text>
    <text class="d-text-low" x="119" y="97" text-anchor="middle">91.3</text>
    <rect class="d-box-accent" x="240" y="81.2" width="22" height="108.8" rx="2" />
    <rect class="d-box-alt" x="266" y="126.4" width="22" height="63.6" rx="2" />
    <rect class="d-box-muted" x="292" y="110.8" width="22" height="79.2" rx="2" />
    <rect class="d-box" x="318" y="104" width="22" height="86" rx="2" />
    <text class="d-text-accent" x="251" y="75" text-anchor="middle">27.2</text>
    <text class="d-text-low" x="277" y="120" text-anchor="middle">15.9</text>
    <text class="d-text-low" x="303" y="105" text-anchor="middle">19.8</text>
    <text class="d-text-low" x="329" y="98" text-anchor="middle">21.5</text>
    <rect class="d-box-accent" x="450" y="84.7" width="22" height="105.3" rx="2" />
    <rect class="d-box-alt" x="476" y="124.3" width="22" height="65.7" rx="2" />
    <rect class="d-box-muted" x="502" y="116.2" width="22" height="73.8" rx="2" />
    <rect class="d-box" x="528" y="102.7" width="22" height="87.3" rx="2" />
    <text class="d-text-accent" x="461" y="78" text-anchor="middle">11.7</text>
    <text class="d-text-low" x="487" y="118" text-anchor="middle">7.3</text>
    <text class="d-text-low" x="513" y="110" text-anchor="middle">8.2</text>
    <text class="d-text-low" x="539" y="96" text-anchor="middle">9.7</text>
    <text class="d-text-low" x="41" y="224" text-anchor="middle">default</text>
    <text class="d-text-low" x="67" y="224" text-anchor="middle">random</text>
    <text class="d-text-low" x="93" y="224" text-anchor="middle">hash</text>
    <text class="d-text-low" x="119" y="224" text-anchor="middle">no hist.</text>
  </svg>
  <figcaption>Tabela 2 mais as ablações: mascaramento por patches e tokenização por rank custam 39–44 pontos de PR-AUC quando substituídos, enquanto remover o bloco histórico custa cerca de 14; todas as variantes de ablação são execuções únicas.</figcaption>
</figure>

As ablações isolam as escolhas de design, cada uma execução única contra um padrão de cinco seeds cujo
desvio padrão é a régua. Trocar mascaramento por patches por mascaramento de células isoladas derruba a
RI para +65,6 de PR-AUC, +15,9 de recall e +7,3 de pROC — a maior perda no ponto de operação. Trocar
rank tokens por hash duplo em 8.192 embeddings compartilhados (e 1,6M parâmetros a mais) dá +61,6, +19,8
e +8,2. Remover o bloco histórico dá +91,3, +21,5 e +9,7. Restringir o bloco recente a 14 dias, em
contraste, sobe a PR-AUC para +115,0 enquanto baixa o recall para +23,8 e a pROC para +10,7, o que o
paper lê como o padrão vencendo no ponto de operação.

## Limites e modos de falha

Métricas absolutas, a pontuação do baseline e a prevalência de fraude são todas retidas, então o +105%
de PR-AUC é um tamanho de efeito sem escala. Dobrar a PR-AUC pode importar muito ou pouco dependendo de
onde se parte, e nenhum leitor consegue dizer a partir deste paper.

O baseline é uma execução única enquanto o Chopper tem cinco seeds, e as ablações são execuções únicas
comparadas a desvios padrão entre seeds. Isso é defensável para lacunas grandes — as variantes de
mascaramento e hash estão 39–44 pontos de PR-AUC abaixo — mas as diferenças de construção de sequência de
1–3 pontos no ponto de operação ficam perto do ruído, e a variante com corte de tempo na verdade supera o
padrão em PR-AUC.

A justiça da comparação com o baseline é melhor que o usual, mas não completa. O GBDT recebe as mesmas
sequências através de 300+ features de contexto, que é o controle certo; no entanto, os hiperparâmetros
do Chopper são padrões e não foram ajustados, enquanto as features e hiperparâmetros do baseline foram
validados por cross-validation. Essa assimetria em geral trabalha contra o Chopper, mas significa que
"classe de modelo vence features" está emaranhado com esforços de tuning diferentes.

Os dois componentes de manchete já estão, em termos de informação, no baseline: features de repetição de
identidade e de histórico de fraude estão entre suas features de contexto, e a própria ablação da
tokenização por rank é contra hashing, não contra um controle sem repetição. O resultado mostra que
expor repetição como tokens é melhor que expô-la como agregados ou colisões de hash, não que o modelo
descobriu informação que o baseline não tinha.

Operacionalmente, o paper reporta custo de treino (14 + 3 horas em uma A100) mas nenhuma latência de
inferência, throughput ou custo de serving, apesar de a autorização em tempo real ser o cenário. Uma
grade de 512 pagamentos com atenção por atributo em cada pagamento não é obviamente barata, e nenhum p99
é dado.

O escopo é um PSP europeu, uma definição de fraude (um relatório arquivado após o pagamento) e um mês de
dados de teste. Não há quebra por merchant, análise de calibração, estudo de threshold além de 1% de FPR,
nem evidência de que o ganho sobreviva a uma prevalência diferente ou ao tráfego de outro adquirente.

## O que isso muda

Repetição de identidade deveria ser um token, não um embedding. Ranquear valores por frequência dentro
da sequência dá vocabulário de tamanho fixo, igualdade exata e um `rank1` que significa a mesma coisa
entre merchants — e a ablação mostra que a alternativa de hash embeddings perde cerca de 40 pontos de
PR-AUC.

Mascare os atalhos, não as células. Em grades de pagamento a maioria dos valores pode ser copiada do
pagamento vizinho ou recomputada da mesma linha, então mascaramento por span e por grupo é o que força
informação a passar pelos summary tokens, que é a representação que a cabeça de fraude lê depois.

Controle o contexto, não só a classe de modelo. Dar ao baseline de árvore as mesmas sequências como 300+
agregados é o desenho de avaliação que outros papers de modelo de pagamento deveriam copiar; sem isso,
uma vitória de transformer é indistinguível de simplesmente ver mais histórico.
