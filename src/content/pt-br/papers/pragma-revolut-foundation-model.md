---
title: 'PRAGMA: Revolut Foundation Model'
authors:
  [
    'Maxim Ostroukhov',
    'Ruslan Mikhailov',
    'Vladimir Iashin',
    'Artem Sokolov',
    'Andrei Akshonov',
    'Vitaly Protasov',
    'Andrey Goncharov',
    'Dmitrii Beloborodov',
    'Vince Mullin',
    'Roman Y. Enzmann',
    'Georgios Kolovos',
    'Jason Renders',
    'Pavel Nesterov',
    'Anton Repushko',
  ]
year: 2026
venue: 'arXiv'
link: 'https://arxiv.org/abs/2604.08649'
kind: preprint
date: 2026-11-17
summary: 'Um encoder estilo BERT sobre eventos bancários tokenizados como chave–valor–tempo, pré-treinado em 207B tokens; ganhos relativos em seis tarefas e uma falha de −47% em AML.'
status: read
tags: ['transactions', 'architecture', 'training']
draft: false
---

Os logs de eventos bancários são o maior corpus proprietário que a maioria das fintechs detém e o mais difícil de transferir entre tarefas, porque serializá-los como texto infla o comprimento da sequência e quebra os montantes em fragmentos de dígitos que perdem magnitude. O PRAGMA é a resposta da Revolut a esse problema: um encoder bidirecional sobre tokens tipados de chave/valor/tempo, pré-treinado com modelagem mascarada em 207B tokens extraídos de 24B eventos em 26M registros e depois adaptado com uma sonda linear ou LoRA. A parte nova não é o Transformer — é a tokenização e o segundo ramo de encoder para o estado de perfil. Todo resultado no paper é relativo, o que limita o quanto se pode concluir dele.

## Método

Um registro é um histórico ordenado de eventos mais o estado de perfil; ambos se reduzem a chaves, valores e uma coordenada temporal. As chaves cobrem um vocabulário de cerca de 60 tokens; os valores, cerca de 28k. Valores numéricos são mapeados em buckets de percentil aprendidos nos dados de treino, com um bucket dedicado ao zero; valores categóricos viram um token; valores textuais passam por um vocabulário BPE com `[UNK]` para fragmentos raros. Chaves e valores compartilham uma tabela de embedding, e os embeddings posicionais indexam valores *dentro* de um campo, e não entre campos:

$$
x = \mathrm{PosEmb}\big(E(k) + E(v)\big)
$$

O tempo é codificado duas vezes. O log-segundos até o evento de referência, $8\ln(1 + t/8)$, passa por RoPE — no encoder de perfil em relação a eventos de toda a vida, no encoder de histórico em relação ao evento mais recente. Features de calendário para hora, dia da semana e dia do mês usam períodos fixos de seno/cosseno, são projetadas por duas camadas MLP e então somadas a cada embedding de evento.

Três encoders se empilham: estado de perfil (bidirecional, RoPE no tempo), evento (cada evento codificado de forma independente, `[EVT]` preposto, eventos empacotados atendidos com um kernel de comprimento variável) e histórico (concatenando `[USR]` com os embeddings de evento, bidirecional, RoPE no tempo). Os tamanhos são 10M / 100M / 1B, com larguras 192 / 512 / 1024 e profundidade dividida em 1/5/2, 3/16/6, 9/45/18 entre os três encoders. O pré-treinamento é MLM estilo BERT: 15% de mascaramento de tokens, mais 10% no nível de evento e 10% no nível de chave. Os logits dos tokens mascarados concatenam a saída do encoder de evento, o vetor `[EVT]` do histórico e o vetor `[USR]` do histórico, são projetados de volta para a largura e comparados com a tabela de embedding.

A adaptação é uma sonda linear sobre `[USR]` congelado, o último `[EVT]`, ou ambos (padronizados, L-BFGS), ou LoRA (posto 8, projeções QKV e MLP, 2–4% dos pesos). Infra: índice LMDB, shards Parquet por contagem de eventos, batching dinâmico até um orçamento de tokens, packing com um kernel de atenção de comprimento variável. Os modelos de 10M e 100M treinaram em 16 H100s (o pequeno em cerca de dois dias), o de 1B em 32 H100s por aproximadamente duas semanas, bf16, Muon mais AdamW.

<figure class="diagram">
  <svg viewBox="0 0 640 250" role="img" aria-label="Arquitetura do PRAGMA: encoders separados de perfil e eventos alimentando um history encoder bidirecional, com RoPE sobre o tempo decorrido" data-pagefind-ignore>
    <defs>
      <marker id="prag-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="var(--text-mid)" />
      </marker>
    </defs>
    <text class="d-text-hi" x="320" y="22" text-anchor="middle">Two branches, one history encoder</text>
    <rect class="d-box" x="16" y="60" width="150" height="46" rx="6" />
    <text class="d-text-hi" x="91" y="80" text-anchor="middle">profile state</text>
    <text class="d-text-low" x="91" y="96" text-anchor="middle">plan, tenure, region</text>
    <rect class="d-box" x="16" y="150" width="150" height="46" rx="6" />
    <text class="d-text-hi" x="91" y="170" text-anchor="middle">events</text>
    <text class="d-text-low" x="91" y="186" text-anchor="middle">17 types, key = value</text>
    <rect class="d-box" x="200" y="60" width="140" height="46" rx="6" />
    <text class="d-text-hi" x="270" y="80" text-anchor="middle">profile encoder</text>
    <text class="d-text-low" x="270" y="96" text-anchor="middle">bidirectional · RoPE</text>
    <rect class="d-box" x="200" y="150" width="140" height="46" rx="6" />
    <text class="d-text-hi" x="270" y="170" text-anchor="middle">event encoder</text>
    <text class="d-text-low" x="270" y="186" text-anchor="middle">one [EVT] per event</text>
    <rect class="d-box-accent" x="376" y="95" width="130" height="60" rx="6" />
    <text class="d-text-accent" x="441" y="115" text-anchor="middle">history encoder</text>
    <text class="d-text-low" x="441" y="131" text-anchor="middle">[USR] + events</text>
    <text class="d-text-low" x="441" y="145" text-anchor="middle">RoPE on Δt</text>
    <rect class="d-box" x="540" y="95" width="84" height="60" rx="6" />
    <text class="d-text-hi" x="582" y="118" text-anchor="middle">MLM head</text>
    <text class="d-text-low" x="582" y="136" text-anchor="middle">3d → vocab</text>
    <line class="d-line" x1="166" y1="83" x2="200" y2="83" marker-end="url(#prag-arr)" />
    <line class="d-line" x1="166" y1="173" x2="200" y2="173" marker-end="url(#prag-arr)" />
    <line class="d-line" x1="340" y1="83" x2="376" y2="110" marker-end="url(#prag-arr)" />
    <line class="d-line" x1="340" y1="173" x2="376" y2="140" marker-end="url(#prag-arr)" />
    <line class="d-line" x1="506" y1="125" x2="540" y2="125" marker-end="url(#prag-arr)" />
    <text class="d-text-low" x="320" y="228" text-anchor="middle">masked-token logits read the event state, the history [EVT] and the history [USR]</text>
  </svg>
  <figcaption>O estado de perfil e os eventos são codificados separadamente, e um history encoder bidirecional mistura os dois; o tempo entra só via RoPE.</figcaption>
</figure>

## Evidência

Os dados de pré-treinamento são 26M registros de 111 países, 24B eventos, 207B tokens, restritos a uma janela de 25 meses (2023–2025). O truncamento mantém os 6.500 eventos mais recentes por registro, 24 tokens por evento, 200 tokens de perfil. Todos os números downstream são $(x/\text{baseline} - 1)\%$ contra baselines específicos de tarefa não nomeados; as métricas absolutas são omitidas.

Contra esses baselines, o modelo de 1B reporta +130,2% de PR-AUC e +12,4% de ROC-AUC em credit scoring, +79,4% / +20,4% em engajamento de comunicação, +16,7% de precisão e +64,7% de recall em fraude externa, +40,5% de mAP em recomendação de produtos, +5,6% de F1 em transações recorrentes e +1,8% / +2,6% em lifetime value. O modelo de 10M costuma ficar perto: +5,2% de F1 em transações recorrentes e PR-AUC e ROC-AUC negativos em lifetime value (−1,2%, −0,8%). A escala ajuda mais em credit scoring e menos em tarefas em que o baseline já ajusta o sinal.

O resultado mais limpo é o que mantém arquitetura e dados fixos: LoRA no backbone de 100M pré-treinado versus o mesmo modelo treinado do zero. A diferença é de +18,6% de PR-AUC em engajamento de comunicação, +13,0% em credit scoring, +10,3% de mAP em recomendação de produtos, mas apenas +0,6% de F1 em transações recorrentes e +0,4% / +0,3% em lifetime value. O pré-treinamento compensa exatamente onde o conjunto de dados downstream é pequeno.

LoRA também supera embeddings congelados, em +68,1% de mAP em recomendação de produtos e +54,1% de PR-AUC em engajamento de comunicação na escala de 1B, e por pouco em transações recorrentes (+2,3% de F1). Acrescentar o ramo de estado de perfil ao modelo de 10M rende +46,8% de precisão e +85,6% de recall em fraude e +31,8% de PR-AUC em credit scoring, mas custa 3,0% de PR-AUC em engajamento de comunicação.

Mais dois números valem ser guardados: descartar eventos dentro do percentil 99,9 de atraso de propagação do event bus move as métricas de fraude em no máximo 0,2% e as de crédito em no máximo 0,9%; e um encoder de texto congelado opcional (Nemotron-1B-v2, uma camada de projeção, MSE contra seu embedding) rende +16,1% de PR-AUC em credit scoring ao custo de −6,4% de mAP em recomendação de produtos e 18% mais tempo de treino.

## Limites e modos de falha

A convenção de reporte é a restrição vinculante. Com deltas apenas relativos, um +130% de PR-AUC e um +12,4% de ROC-AUC na mesma tarefa não podem ambos descrever uma melhora dramática — eles descrevem um baseline cuja taxa de positivos é baixa e cujo PR-AUC é pequeno. Nada no paper permite ao leitor converter esses números em um tamanho de efeito relevante para decisão, e nenhuma cifra absoluta aparece em lugar algum, inclusive para o experimento de uplift incluído (+163,7% de AUUC, +10,8% de SNIPS).

Não há seeds, intervalos de confiança ou testes de significância, e as tabelas parecem execuções únicas. Os baselines são chamados de "específicos de tarefa" sem nomear a classe de modelo, o conjunto de features, o orçamento de tuning ou os tamanhos dos conjuntos de dados downstream; as descrições das tarefas nomeiam métricas, mas não contagens de linhas. O bloco do meio da tabela de resultados principais compara LoRA com sondas cujos próprios escores são omitidos ("–"), então "LoRA supera a sonda em 68% de mAP" é compatível com a sonda sendo muito pior que o baseline. As comparações mais bem sustentadas no paper são as internamente referenciadas — do zero versus pré-treinado, completo versus apenas eventos —, não os deltas da manchete.

Mais notavelmente, a tokenização nunca é ablacionada. Buckets de percentil versus log-valores brutos, RoPE sobre log-segundos versus um embedding de tempo aprendido, o ramo de calendário e a tabela compartilhada de chave/valor são a contribuição real do paper, e nenhum deles é isolado. O estado de perfil e o encoder de texto são as únicas variáveis arquiteturais testadas.

O resultado de AML é o negativo útil: −47,1% de F0.5 contra um baseline com features de rede entre registros, atribuído ao fato de o modelo pontuar cada registro isoladamente. Isso é consistente com a arquitetura, e não com uma falha de tuning, e delimita onde essa classe de modelo se aplica. Separadamente, o teste de obsolescência cobre atraso de entrega, não deriva conceitual ao longo da janela de 25 meses. Não há código, pesos ou apêndice de hiperparâmetros, e a alegação de maior backbone de encoder publicado no varejo bancário não é algo que um leitor possa verificar.

## O que isso muda

A tokenização de registros tipados agora é a interface óbvia para logs de eventos, e o PRAGMA mostra que ela escala para 1B de parâmetros sem serialização em texto: uma única tabela de embedding compartilhada para chaves e valores, posições indexadas dentro de um campo, tempo como RoPE sobre log-segundos, calendário como features aditivas. O custo é um vocabulário de valores de ~28k, não o comprimento da sequência.

A segunda lição é onde o pré-treinamento se paga. A comparação do zero ganha +18,6% de PR-AUC na tarefa com pouquíssimos rótulos e +0,4% na tarefa com muitos, o que argumenta a favor de construir modelos de fundação contra a escassez de rótulos, e não contra times de dados que já têm escala.

A terceira é uma norma de reporte: um paper que publica apenas deltas relativos contra baselines privados não pode ser avaliado, apenas acreditado. A tabela de AML é o único resultado sobre o qual um cético pode agir, e o que os autores prefeririam não ter impresso.

## Minha leitura

