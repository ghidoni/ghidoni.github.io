---
title: 'EventGPT: Next-Event Pretraining on Banking Customer Histories'
authors: ['Denis Burakov']
year: 2026
venue: 'arXiv'
link: 'https://arxiv.org/abs/2611.03302'
kind: preprint
date: 2026-11-17
summary: 'Um decoder causal hierárquico de 23M de parâmetros, treinado no MBD-mini público, pontua alvos de evento em zero-shot, mas os embeddings congelados ficam abaixo de uma tabela de contagem de tokens e só ajudam como um ranker extra.'
status: read
tags: ['transactions', 'architecture', 'training']
draft: false
---

O pré-treinamento de próximo evento promete duas coisas: escores para eventos futuros sem rótulos, e um
único embedding de cliente que muitas tarefas supervisionadas podem compartilhar. O EventGPT é um decoder
hierárquico de 22,9M de parâmetros treinado no MBD-mini público, e o paper testa as duas promessas contra
as mesmas baselines nas mesmas linhas. Os resultados negativos importam tanto quanto os positivos: o
scorer zero-shot funciona, o embedding congelado perde para uma contagem sem esquema dos 200 tokens mais
frequentes.

## Método

Um evento é uma sequência curta de tokens — `[EVT]`, nome, bucket de intervalo de tempo, campos como
tokens chave/valor — cerca de oito tokens no MBD-mini. Quatro campos que nunca mudam dentro de um cliente
são elevados para um único evento de perfil, encolhendo as transações de 13 para 9 tokens e o stream de
454M para 332M. Intervalos viram `floor(8 ln(1 + Δs/8))` limitados a 140 buckets, valores viram 21 bins de
quantil, e o vocabulário tem 12.828 tokens.

Três estágios, todos blocos transformer com pre-norm:

- **Encoder de evento**, duas camadas, bidirecional dentro de um evento, fazendo mean-pooling de seus
  tokens em $e_i$.
- **Decoder de histórico**, seis camadas causais apenas sobre os vetores de evento, um estado $h_i$ por
  evento.
- **Decoder de token**, duas camadas que preveem os tokens do evento $i$ a partir de seus embeddings, de
  uma posição dentro do evento e de $h_{i-1}$; pesos de saída amarrados ao embedding de entrada.

Só o decoder de histórico precisa de uma posição, e ele a toma do tempo decorrido em vez da ordem dos
eventos:

$$
p_i = 64 \ln\!\left(1 + \frac{\Delta t_i}{60}\right)
$$

A distância rotativa entre dois eventos é uma razão logarítmica de tempos decorridos, então um silêncio de
um ano permanece visível sem nenhum evento no meio. O embedding do cliente é o último estado do histórico,
depois de um evento sintético *agora* cujo intervalo vai até a data de referência.

O custo é o argumento: quatro de dez camadas tocam tokens, então um token passa por cerca de 4,75 camadas
em vez de 10, e a atenção sobre eventos percorre aproximadamente $n/8$ estados. O treinamento é de 20.000
passos de 16 × 2.048 tokens — 655M tokens, 1,5 hora em uma L4 a 118k tokens/s, contra 3,9 horas para um
decoder plano do mesmo tamanho. A configuração final adiciona janelas alinhadas e normalização query-key
(2,0 horas); os resultados são médias de duas seeds, salvo indicação em contrário.

## Evidência

O MBD-mini tem 100.224 clientes em cinco folds, com o fold 0 separado do pré-treinamento e do ajuste de
vocabulário. As linhas são cliente-mês, de fevereiro de 2022 a janeiro de 2023, doze por cliente, deixando
242.604 linhas pontuadas; os quatro alvos de produto têm prevalência de 0,44%, 0,05%, 0,38% e 0,26%.
ROC-AUC e PR-AUC usam erros-padrão de DeLong agrupados por cliente, com comparações pareadas nas mesmas
linhas.

O embedding congelado alcança uma média oficial de 0,787 em janelas alinhadas. O CatBoost sobre 114
features engenheiradas pontua 0,816; uma contagem sem esquema dos 200 tokens mais frequentes sobre o
histórico completo pontua 0,803, as mesmas contagens dentro de uma janela de 2.048 tokens 0,777, e um
decoder plano do mesmo tamanho 0,774 com seu último token, 0,777 com pooling de recência. A fusão tardia
de quatro campos de perfil eleva o embedding a 0,800; adicionar contagens de tokens do histórico completo
reduz a diferença para 0,006 e 0,009 nas duas seeds, nenhuma significativa.

Os resultados zero-shot são mais fortes. Lidos diretamente da distribuição de próximo evento, cinco tipos
de transação escolhidos a dedo alcançam ROC-AUC de 0,79–0,92 sem rótulos. Uma cadeia de Markov sobre tipos
de evento multiplicada pela contagem de transações em 30 dias do cliente alcança 0,79–0,88, então o
EventGPT vence por mais de dois erros-padrão em dois de cinco alvos e empata em três. O teste maior é mais
convincente: sobre todos os 74 tipos com pelo menos 50 positivos no teste, ele é maior em 48, menor em 7,
igual em 19, diferença mediana de 0,042, ROC-AUC mediana de 0,825.

Contra rótulos, o CatBoost precisa de 10.000 a 300.000 cliente-mês sorteados aleatoriamente para igualar o
escore zero-shot em quatro tipos e permanece abaixo dele em 300.000 no quinto (0,902 contra 0,918). Com
50–400 positivos rotulados, ele consegue igualar em todos os cinco. Esse é o melhor resultado do paper:
algumas centenas de rótulos de vantagem inicial.

A média de ranks do embedding com as features engenheiradas adiciona 0,014 em cada seed e 0,014–0,018 ao
longo de cinco folds (0,824 contra 0,808). O controle importa: o mesmo ensemble construído a partir de
campos de perfil e contagens de tokens sem o EventGPT adiciona 0,001–0,008, média 0,004, então a
contribuição própria do EventGPT é de cerca de 0,012. Rollouts de 16 meses amostrados superam o escore de
um passo em 0,010–0,036, mas como previsão o modelo é comum — 0,459 de sobreposição com o mês real contra
0,545 para repetir o mês anterior.

As ablações ficam no mesmo patamar. Apenas transações eleva a média oficial de 0,774 para 0,793 e o churn
de 0,934 para 0,950. O RoPE temporal pontua 0,781 contra 0,778 para posições ordinais, menos que a variação
entre seeds. Remover a perda sobre tokens de intervalo, valor e geohash não muda nada, janelas de 4.096 e
8.192 tokens não ajudam (0,780 contra 0,788), e o fine-tuning deixa a média em 0,788.

<figure class="diagram">
  <svg viewBox="0 0 640 240" role="img" aria-label="Gráfico de pontos do ROC-AUC médio oficial do EventGPT e de quatro baselines na mesma fold de teste" data-pagefind-ignore>
    <text class="d-text-hi" x="320" y="22" text-anchor="middle">Official mean, same test fold</text>
    <line class="d-axis" x1="170" y1="48" x2="170" y2="216" />
    <line class="d-grid" x1="170" y1="64" x2="590" y2="64" stroke-dasharray="3 5" />
    <line class="d-grid" x1="170" y1="100" x2="590" y2="100" stroke-dasharray="3 5" />
    <line class="d-grid" x1="170" y1="136" x2="590" y2="136" stroke-dasharray="3 5" />
    <line class="d-grid" x1="170" y1="172" x2="590" y2="172" stroke-dasharray="3 5" />
    <line class="d-grid" x1="170" y1="208" x2="590" y2="208" stroke-dasharray="3 5" />
    <line class="d-line" x1="170" y1="64" x2="495" y2="64" />
    <circle class="d-cell-hi" cx="495" cy="64" r="4" />
    <text class="d-text-accent" x="503" y="68">0.816</text>
    <line class="d-line" x1="170" y1="100" x2="458" y2="100" />
    <circle class="d-cell-hi" cx="458" cy="100" r="4" />
    <text class="d-text-accent" x="466" y="104">0.803</text>
    <line class="d-line" x1="170" y1="136" x2="414" y2="136" />
    <circle class="d-cell-hi" cx="414" cy="136" r="4" />
    <text class="d-text-accent" x="422" y="140">0.787</text>
    <line class="d-line" x1="170" y1="172" x2="386" y2="172" />
    <circle class="d-cell-hi" cx="386" cy="172" r="4" />
    <text class="d-text-accent" x="394" y="176">0.777</text>
    <line class="d-line" x1="170" y1="208" x2="386" y2="208" />
    <circle class="d-cell-hi" cx="386" cy="208" r="4" />
    <text class="d-text-accent" x="394" y="212">0.777</text>
    <text class="d-text-low" x="16" y="68">engineered features</text>
    <text class="d-text-low" x="16" y="104">token counts, full</text>
    <text class="d-text-low" x="16" y="140">EventGPT, aligned</text>
    <text class="d-text-low" x="16" y="176">token counts, window</text>
    <text class="d-text-low" x="16" y="212">flat decoder</text>
    <text class="d-text-low" x="170" y="234" text-anchor="middle">0.70</text>
    <text class="d-text-low" x="310" y="234" text-anchor="middle">0.75</text>
    <text class="d-text-low" x="450" y="234" text-anchor="middle">0.80</text>
    <text class="d-text-low" x="590" y="234" text-anchor="middle">0.85</text>
  </svg>
  <figcaption>Na mesma fold de teste, o embedding congelado vence o flat decoder e as contagens na janela, e perde para as contagens de histórico completo sem schema.</figcaption>
</figure>

## Limites e modos de falha

O escore zero-shot está entrelaçado com a atividade: seu log correla 0,39–0,49 com o log das transações
recentes, os escores caem para 0,72–0,89 sem eventos de geolocalização, e multiplicar pela contagem de
transações em 30 dias eleva todos os alvos. O modelo aprende principalmente quais clientes estão ativos e
o que eles tendem a fazer em seguida, não quando um tipo específico começa.

Os cinco alvos foram escolhidos a dedo e o script de seleção se perdeu, então a escolha não pode ser
reconstruída; dois tipos que superam dois dos selecionados não foram usados. A varredura dos 74 tipos é a
evidência que sobrevive, e é o número a citar.

O resultado do embedding contradiz o enquadramento. Se 605 features de contagem de tokens sem esquema
pontuam 0,803 onde o estado pré-treinado pontua 0,787, este conjunto de dados não mostra que aprendizado de
representação substitui engenharia de features. Ele mostra um segundo ranker com um ganho de ensemble
pequeno e repetível. O fine-tuning não corrige isso, e o embedding como feature do CatBoost pontua 0,700.

O poder estatístico é escasso onde importa. Os erros-padrão são apenas do fold de teste, excluindo a
variância de treinamento e de inicialização. Duas seeds diferem em até 0,018–0,022 entre folds, mais do que
os efeitos alegados do RoPE temporal (+0,003) e da normalização query-key ou do encoder de evento por tipo
(+0,005 cada, uma seed).

Dois artefatos merecem destaque. Janeiro de 2023 não tem transações, então 99,1% de suas linhas são churn e
um modelo pode ler o mês a partir do tempo de casa; o paper exclui o mês depois de descobrir isso. Janelas
alinhadas também codificam o tempo de casa através do primeiro token de intervalo, e portanto o tempo de
calendário da data de referência, o que o autor observa que pode não valer em produção. A sobreposição
entre os meses de pré-treinamento e de teste é testada diretamente: pré-treinar antes de fevereiro de 2022
com 54% dos tokens custa 0,004–0,006 na média oficial.

O escopo é um conjunto de dados público com basicamente um layout de transação, sem diálogos, uma seed de
fine-tuning, nenhum modelo acima de 140M de parâmetros e nenhuma execução no MBD completo. Os esquemas de
vocabulário compartilhado propostos para transferência entre bancos não são testados, e os ids de token
continuam específicos do esquema.

## O que isso muda

Baselines baratas deveriam ser obrigatórias nesta literatura. Um decoder plano e uma tabela de contagem de
tokens custam horas para ajustar e ambos apagam a maior parte do ganho alegado aqui. É por isso que este
paper é mais informativo que os relatórios de fornecedores que ele cita.

"Sem rótulo" precisa de um nulo pareado em atividade: um scorer cujo log correla 0,4–0,5 com contagens de
transações recentes parecerá bom em qualquer rótulo de ocorrência mensal, então a baseline de Markov vezes
atividade deveria acompanhar a alegação.

Pesos abertos sobre dados públicos mudam o que um paper de modelo de fundação bancário precisa provar:
vocabulários são por instituição, então o artefato reutilizável é a receita e o protocolo de avaliação, não
o checkpoint. Ambos agora são verificáveis por qualquer um.

## Minha leitura
