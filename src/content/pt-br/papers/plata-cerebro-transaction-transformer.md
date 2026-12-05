---
title: 'Inside Plata Cerebro: predict the next transaction, uncover credit risk'
authors: ['Victor Barbarich']
year: 2026
venue: 'Plata Tech blog'
link: 'https://plata.careers/article/inside-plata-cerebro'
kind: article
date: 2026-11-28
summary: 'Um transformer de transações em produção para limites de crédito: 8,6 pp de Gini sobre o stack de risco, +90% de uplift vindo do pré-treinamento e cinco herdeiros cross-fitted alinhados por uma loss de anel.'
status: read
tags: ['transactions', 'architecture', 'training', 'systems']
draft: false
---

O Cerebro gen0 é um transformer decoder-only sobre eventos brutos de cartão de crédito que acrescenta 8,6 pontos de Gini — 4,3 pontos de AUC — à decisão de limite de crédito da Plata, medido out-of-time sobre a população inteira. A parte notável não é o escore. É que o modelo substituiu o módulo comportamental feito à mão em vez de se somar a ele, e que a Plata obteve um embedding reutilizável e livre de vazamento a partir de cinco modelos cross-fitted, alinhando-os a um ancestral compartilhado. O post também é incomumente franco sobre o único ponto em que o próprio método poderia vazar.

## Método

Eventos são transações de cartão, transferências de entrada e saída, itens de fatura (tarifas, juros, cashback), mudanças de limite de crédito e restrições de conta, extraídos de milhões de contas e tokenizados em "bilhões" de tokens.

Valores categóricos compartilham um vocabulário de cerca de 10.000 tokens, a maioria deles definida pela tripla de origem, campo e valor, para que a mesma string em dois sistemas permaneça distinta; códigos de moeda são reutilizados entre tipos de evento. Valores raros colapsam em um token "other" e os nulos ganham o próprio. Os numéricos ocupam dois canais: 20 buckets de percentil calculados por origem, campo e tipo de evento, mais um log com sinal do valor exato, para que dois montantes no mesmo bucket continuem separáveis. Comerciantes e categorias usam embeddings fatorados de posto 32; o identificador de contraparte é hasheado em 4.096 buckets com posto 16, e apenas o bucket chega ao modelo.

Um encoder de eventos agrega até 16 vetores de atributo com uma query aprendida — o bloco de pooling do Set Transformer — em um vetor de 384 dimensões, um único mecanismo cobrindo todas as 148 combinações de origem/campo/tipo. Acima dele, oito camadas causais percorrem a sequência de eventos com RoPE sobre tempo real: dias decorridos e o logaritmo de segundos desde o evento anterior, mais features de calendário cíclicas e embeddings aprendidos de hora do dia e dia da semana. Datas absolutas ficam de fora.

O pré-treinamento é predição da próxima ação sobre seis tipos de evento que o cliente escolheu realizar. Para cada evento elegível, o modelo prediz o tipo da próxima ação (seis classes ou nenhuma), seu bucket de valor, o comerciante entre os 1.000 principais, a categoria do comerciante e o tempo até a próxima ação. Tarifas, juros e extratos permanecem na entrada, mas não carregam loss.

Como a posição vem de intervalos e não existe token âncora, um escore sem evento novo entre duas datas de scoring é idêntico. Essa invariância é o ganho no pré-treinamento — um único forward pass produz uma loss em cada ação — e o ganho no fine-tuning: o rótulo é lido dos últimos cinco estados antes do ponto de decisão, como data augmentation. É também o bug de dormência, já que uma conta silenciosa mantém o último escore.

O fine-tuning é cross-fitted em cinco folds de clientes. Todos os cinco modelos partem do LUCA, um checkpoint pré-treinado apenas nos primeiros 28 dias de cada conta, antes que qualquer alvo possa amadurecer; cada um então continua o pré-treinamento e faz fine-tuning em quatro folds com LoRA em cerca de 3% dos parâmetros. Uma loss de alinhamento em anel puxa herdeiros vizinhos para perto nos três folds que eles compartilham. A cabeça reportada é o residual, somado a um logit de aplicação congelado e calibrado que o transformer nunca vê:

$$
\mathcal{L} = \mathrm{BCE}\big(\sigma(z_{\text{app}} + r_\theta(x)),\; y\big)
$$

Uma segunda cabeça, solo, é treinada sem o score de aplicação. O serving entrega três artefatos por conta — escore solo, residual e embedding — nunca a soma.

<figure class="diagram">
  <svg viewBox="0 0 640 250" role="img" aria-label="Cinco herdeiros com cross-fitting em torno de um checkpoint LUCA compartilhado, ligados em anel por uma loss de alinhamento" data-pagefind-ignore>
    <text class="d-text-hi" x="320" y="24" text-anchor="middle">Five heirs, one ancestor, one honest score</text>
    <line class="d-line-dashed" x1="320" y1="52" x2="394" y2="106" />
    <line class="d-line-dashed" x1="394" y1="106" x2="366" y2="193" />
    <line class="d-line-dashed" x1="366" y1="193" x2="274" y2="193" />
    <line class="d-line-dashed" x1="274" y1="193" x2="246" y2="106" />
    <line class="d-line-dashed" x1="246" y1="106" x2="320" y2="52" />
    <circle class="d-box-accent" cx="320" cy="130" r="34" />
    <text class="d-text-accent" x="320" y="127" text-anchor="middle">LUCA</text>
    <text class="d-text-low" x="320" y="143" text-anchor="middle">28 days</text>
    <circle class="d-box" cx="320" cy="52" r="22" />
    <text class="d-text" x="320" y="56" text-anchor="middle">h1</text>
    <circle class="d-box" cx="394" cy="106" r="22" />
    <text class="d-text" x="394" y="110" text-anchor="middle">h2</text>
    <circle class="d-box" cx="366" cy="193" r="22" />
    <text class="d-text" x="366" y="197" text-anchor="middle">h3</text>
    <circle class="d-box" cx="274" cy="193" r="22" />
    <text class="d-text" x="274" y="197" text-anchor="middle">h4</text>
    <circle class="d-box" cx="246" cy="106" r="22" />
    <text class="d-text" x="246" y="110" text-anchor="middle">h5</text>
    <text class="d-text-low" x="16" y="236">each heir trains on 4 of 5 folds; the ring loss ties neighbours on shared folds</text>
  </svg>
  <figcaption>Cross-fitting dá scores honestos; um ancestral compartilhado e uma loss em anel mantêm os cinco espaços de embedding comparáveis.</figcaption>
</figure>

## Evidência

A avaliação é out-of-time, na primeira decisão de limite de crédito de cada conta, contra o stack de produção composto de score de aplicação mais módulo comportamental; o alvo é inadimplência a partir de 60 dias de atraso em até seis meses. A Plata reporta 8,6 pp de Gini e 4,3 pp de AUC, recalculados de forma independente sobre faturas juntadas ao log de scoring de produção, e não sobre a amostra de modelagem. Duas afirmações subsidiárias importam: só as transações ordenam o risco melhor do que qualquer um dos dois componentes do stack existente, e remover o módulo comportamental depois que o Cerebro está no lugar custa quase nada.

O pré-treinamento recebe o crédito pela maior contribuição isolada: um aumento de 90% no uplift de Gini contra a mesma arquitetura treinada diretamente para predição de inadimplência. Uma mudança nas cabeças de pré-treinamento — acrescentar comerciante, descartar contraparte e valor exato — rendeu mais 5% de uplift. A cabeça residual vale 55% mais uplift que a cabeça solo e iguala, dentro do ruído, uma variante mais pesada que alimenta as features de aplicação no transformer. O ensemble de cinco folds vence qualquer herdeiro isolado.

Não há tabela de ablação, nem intervalo de confiança, nem Gini ou AUC absolutos. A única grandeza absoluta no post é o incremento de 8,6 pp.

## Limites e modos de falha

O leitor não consegue dimensionar a manchete. Um uplift sobre um stack proprietário, medido em um número desconhecido de contas ao longo de um período não declarado, sem intervalo, é compatível com uma faixa de efeitos verdadeiros. "+90% de uplift" é pior: é uma mudança relativa em um incremento, então se o uplift supervisionado era pequeno, a contribuição do pré-treinamento também é pequena em pontos de Gini. "Dentro do ruído" aparece duas vezes sem uma estimativa de ruído.

Modelo e compute são subnotificados mesmo para um blog: nenhuma contagem de parâmetros, nenhum tamanho de corpus de treino além de "bilhões" de tokens, nenhuma contagem ou hora de GPU, nenhuma janela de pré-treinamento, nenhuma contagem de contas e nenhuma descrição do módulo comportamental substituído. Os 250.000 eventos por segundo em uma GPU são um número de forward pass com CUDA graphs, não o custo completo de serving.

A invariância de scoring merece mais escrutínio do que recebe. Ela é apresentada como uma propriedade e também é o motivo pelo qual contas dormentes ficam desatualizadas; a correção planejada — eventos de relógio sintéticos — é uma admissão de que a entrada atual não tem representação do presente. Um modelo que não consegue ver a distância entre o último evento e hoje não é plenamente consciente do tempo, apenas consciente dos eventos.

A ressalva de alinhamento é a coisa mais afiada do post. O herdeiro 3 nunca treina no fold 3, mas seus vizinhos de anel treinam, e a loss de alinhamento puxa o herdeiro 3 na direção deles; a loss é calculada apenas nos folds compartilhados, mas a informação pode, em princípio, fluir pela loss compartilhada. A Plata diz que suas verificações não encontraram evidência e que a questão diz respeito apenas aos escores out-of-fold usados para treinar modelos downstream, não aos resultados out-of-time reportados. Honesto, e corretamente delimitado. É também uma garantia não resolvida, e um revisor deveria tratar os escores de treino downstream como o artefato mais frágil do sistema.

## O que isso muda

Treine o incremento, não o escore. Manter o incumbente fora da rede, adicioná-lo na saída e tomar a loss sobre a soma produz um modelo sequencial que melhora um scorecard sem uma migração big-bang, e, como consequência, mantém a cabeça standalone honesta. É a ideia mais portável do post, e é barata de testar em qualquer stack de risco.

Cross-fitting sozinho não basta para um embedding reutilizável. Cinco folds dão cinco sistemas de coordenadas, e um modelo downstream treinado na mistura aprende o fold em vez do cliente. Um checkpoint ancestral compartilhado mais uma loss de alinhamento em anel é uma correção prática, e a questão de vazamento que isso levanta — limitar o fluxo de informação através de um objetivo compartilhado — é um problema aberto de verdade, não uma formalidade.

O serving deveria ser um feature store as-of, não um arquivo de modelo. Recalcular escores conforme os eventos chegam, armazená-los com seu tempo de decisão e expor um join as-of é o que permite que times fora do grupo de modelagem construam sem raciocinar sobre folds ou vazamento. Isso, mais do que a arquitetura, é o motivo de o modelo ter ido para produção.

## Minha leitura
