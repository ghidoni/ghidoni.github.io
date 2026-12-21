---
title: 'Foundation Modeling for Payment Intelligence'
authors:
  [
    'Yuehan Qin',
    'Yingtong Dou',
    'Chenxiao Yu',
    'Jiate Li',
    'Wei Yang',
    'Zixiang Xu',
    'Yue Zhao',
    'Yuzhong Chen',
    'Yiwei Cai',
  ]
year: 2026
link: 'https://arxiv.org/abs/2612.06555'
kind: preprint
date: 2026-12-14
summary: 'Revisão qualitativa de modelos de fundação para transações de pagamento: uma taxonomia Dados–Modelo–Tarefa de arquiteturas e sistemas industriais, sem novos experimentos nem meta-análise quantitativa.'
status: read
tags: ['transactions', 'foundations', 'architecture']
draft: false
---

Modelos de fundação para transações de pagamento (PTFMs, do inglês Payment Transaction Foundation Models) costumam ser apresentados como uma única transição de pipelines específicos de tarefa para backbones grandes pré-treinados. Esta revisão argumenta que a unidade útil é, em vez disso, o encaixe entre representação dos dados, viés indutivo do modelo e tarefa: uma transação pode ser uma linha estruturada, um evento em um histórico comportamental, um nó ou aresta em um grafo, ou um documento semântico, e cada visão expõe sinais diferentes. Sua contribuição é um mapa desse espaço e dos sistemas industriais construídos dentro dele, não novas evidências empíricas; o artigo não realiza experimentos nem faz comparação controlada.

## Método

A revisão organiza a literatura por meio de uma estrutura Dados–Modelo–Tarefa. Os dados são divididos em registros tabulares/estruturados, históricos sequenciais/temporais, evidências textuais/semânticas e estruturas de grafo/relacionais, com combinações multimodais entre eles. Os modelos abrangem Transformers nativos de transações, sistemas baseados em modelos de linguagem (LLMs) e híbridos, redes de grafo, autoencoders/VAEs, ensembles de árvores, modelos de difusão e redes recorrentes (RNNs). As tarefas são agrupadas em aprendizado de representação de transações, modelagem preditiva, personalização, geração/completamento e explicação/raciocínio.

Para Transformers nativos de transações, o artigo separa os projetos em seis dimensões: hierarquia estrutural, atenção a campos, atenção temporal, valores discretos versus contínuos, aprendizado contrastivo e integração multimodal. A divisão relevante é onde a estrutura da transação entra no codificador. Modelos no nível de evento comprimem cada registro em um vetor antes da modelagem da sequência; modelos cientes de campos aplicam atenção entre embeddings de campos dentro de uma transação antes de modelar o histórico; modelos hierárquicos separam a atenção dentro do evento, de evento para segmento e entre eventos. A tokenização adiciona outra troca: tokens de evento inteiro encurtam históricos, mas fazem o vocabulário crescer combinatorialmente; tokens no nível de campo preservam a estrutura composicional ao custo de sequências mais longas; e atributos numéricos podem ser discretizados em bins ou codificados de forma contínua.

<figure class="diagram">
  <svg viewBox="0 0 640 280" role="img" aria-label="Três caminhos de entrada de Transformers nativos de transações: MLP no nível de evento, atenção no nível de campo e codificação hierárquica de campo para evento para histórico" data-pagefind-ignore>
    <defs>
      <marker id="fmpi-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="var(--text-mid)" />
      </marker>
    </defs>
    <!-- Row A: event-level MLP -->
    <text class="d-text-hi" x="16" y="26">A · Event-level MLP</text>
    <rect class="d-box" x="16" y="36" width="118" height="44" rx="6" />
    <text class="d-text-hi" x="75" y="53" text-anchor="middle">Txn fields</text>
    <text class="d-text-low" x="75" y="69" text-anchor="middle">amount · time</text>
    <line class="d-line" x1="134" y1="58" x2="150" y2="58" marker-end="url(#fmpi-arr)" />
    <rect class="d-box" x="156" y="36" width="134" height="44" rx="6" />
    <text class="d-text-hi" x="223" y="53" text-anchor="middle">MLP per event</text>
    <text class="d-text-low" x="223" y="69" text-anchor="middle">one vector</text>
    <line class="d-line" x1="290" y1="58" x2="306" y2="58" marker-end="url(#fmpi-arr)" />
    <rect class="d-box-muted" x="312" y="36" width="108" height="44" rx="6" />
    <text class="d-text-hi" x="366" y="62" text-anchor="middle">Event vector</text>
    <line class="d-line" x1="420" y1="58" x2="436" y2="58" marker-end="url(#fmpi-arr)" />
    <rect class="d-box" x="442" y="36" width="182" height="44" rx="6" />
    <text class="d-text-hi" x="533" y="53" text-anchor="middle">Sequence Transformer</text>
    <text class="d-text-low" x="533" y="69" text-anchor="middle">across events</text>
    <!-- Row B: field-level attention -->
    <text class="d-text-hi" x="16" y="104">B · Field-level attention</text>
    <rect class="d-box" x="16" y="114" width="118" height="44" rx="6" />
    <text class="d-text-hi" x="75" y="131" text-anchor="middle">Txn fields</text>
    <text class="d-text-low" x="75" y="147" text-anchor="middle">field embeds</text>
    <line class="d-line" x1="134" y1="136" x2="150" y2="136" marker-end="url(#fmpi-arr)" />
    <rect class="d-box" x="156" y="114" width="134" height="44" rx="6" />
    <text class="d-text-hi" x="223" y="131" text-anchor="middle">Field attention</text>
    <text class="d-text-low" x="223" y="147" text-anchor="middle">within event</text>
    <line class="d-line" x1="290" y1="136" x2="306" y2="136" marker-end="url(#fmpi-arr)" />
    <rect class="d-box-muted" x="312" y="114" width="108" height="44" rx="6" />
    <text class="d-text-hi" x="366" y="140" text-anchor="middle">Event vector</text>
    <line class="d-line" x1="420" y1="136" x2="436" y2="136" marker-end="url(#fmpi-arr)" />
    <rect class="d-box" x="442" y="114" width="182" height="44" rx="6" />
    <text class="d-text-hi" x="533" y="131" text-anchor="middle">Sequence Transformer</text>
    <text class="d-text-low" x="533" y="147" text-anchor="middle">over field tokens</text>
    <!-- Row C: hierarchical encoding -->
    <text class="d-text-hi" x="16" y="182">C · Hierarchical encoding</text>
    <rect class="d-box" x="16" y="192" width="118" height="44" rx="6" />
    <text class="d-text-hi" x="75" y="209" text-anchor="middle">Txn fields</text>
    <text class="d-text-low" x="75" y="225" text-anchor="middle">field tokens</text>
    <line class="d-line" x1="134" y1="214" x2="150" y2="214" marker-end="url(#fmpi-arr)" />
    <rect class="d-box" x="156" y="192" width="134" height="44" rx="6" />
    <text class="d-text-hi" x="223" y="209" text-anchor="middle">Event encoder</text>
    <text class="d-text-low" x="223" y="225" text-anchor="middle">within event</text>
    <line class="d-line" x1="290" y1="214" x2="306" y2="214" marker-end="url(#fmpi-arr)" />
    <rect class="d-box-muted" x="312" y="192" width="108" height="44" rx="6" />
    <text class="d-text-hi" x="366" y="218" text-anchor="middle">Event vector</text>
    <line class="d-line" x1="420" y1="214" x2="436" y2="214" marker-end="url(#fmpi-arr)" />
    <rect class="d-box" x="442" y="192" width="182" height="44" rx="6" />
    <text class="d-text-hi" x="533" y="209" text-anchor="middle">History Transformer</text>
    <text class="d-text-low" x="533" y="225" text-anchor="middle">within/cross segment</text>
    <text class="d-text-low" x="320" y="260" text-anchor="middle">cost: A shortest · B longest · C segmented by event</text>

  </svg>
  <figcaption>Passar de MLPs no nível de evento para atenção no nível de campo compra interações explícitas dentro da transação ao custo de sequências de tokens mais longas; codificadores hierárquicos separam as escalas dentro do evento e entre eventos.</figcaption>
</figure>

O artigo não introduz nova arquitetura, objetivo de treinamento, contagem de parâmetros ou orçamento de compute, portanto não há método a reproduzir. Sua análise de custo é qualitativa. Atenção no nível de campo e tokenização no nível de campo aumentam o comprimento efetivo da sequência; autoatenção completa escala quadraticamente com o comprimento do histórico; construção e propagação de grafos adicionam custo de memória e atualização; serializar registros para um LLM adiciona comprimento de contexto e latência de serving; codificações contínuas preservam precisão, mas dependem de scaling e capacidade. Essas trocas são declaradas, não medidas sob orçamentos equivalentes.

O corpus abrange trabalhos publicados até novembro de 2026 e inclui artigos revisados por pares, preprints, blogs técnicos e comunicados de imprensa. Os critérios declarados enfatizam foco em inteligência de transações de pagamento ou em uma aplicação de pagamento próxima, uma contribuição metodológica para modelagem de fundação, e compreensão sobre representação, formulação de tarefa ou design de modelo. Bases de busca, termos de consulta, contagens de triagem e decisões de exclusão não são reportados.

## Evidência

A evidência da revisão é uma síntese qualitativa de sistemas citados, não um resultado experimental próprio. O artigo não reporta novos conjuntos de dados, orçamentos de compute, sementes aleatórias, barras de erro ou testes de significância, e não agrega números entre estudos; o artigo afirma que descrições de modelos e resultados reportados vêm de suas fontes citadas, e não de validação independente ou comparação em condições equivalentes. Essa ressalva importa porque os sistemas são avaliados em portfólios de dados, divisões temporais, definições de rótulo e métricas diferentes.

O que a síntese estabelece é um conjunto de padrões arquiteturais e fronteiras. A revisão trata modelos pré-treinados nativos de transações como a evidência central de PTFMs e codificadores de grafo, autoencoders, geradores de difusão, codificadores recorrentes e cabeças baseadas em árvores principalmente como componentes complementares, não como prova de que qualquer um deles seja um PTFM geral. Exemplos industriais ilustram a mesma divisão. TransactionGPT (Visa), TREASURE (Visa), PRAGMA (Revolut), PANTHER (WeChat Pay), nuFormer (Nubank), SeqLLM (WeChat Pay), LPM (JPMorgan Chase) e KumoRFM-2 (Kumo) diferem na granularidade de entrada — MLPs de evento inteiro, codificadores no nível de campo, tokens comportamentais discretos, sequências de texto/tokens ou tabelas relacionais — e no objetivo — previsão do próximo evento, reconstrução mascarada, alinhamento contrastivo ou previsão tabular em contexto. A revisão cita escalas concretas quando suas fontes as reportam: o PANTHER mantém 60 mil dos aproximadamente dois milhões de tokens comportamentais possíveis, cobrindo mais de 96% das transações históricas; o LPM é descrito como pré-treinado em até 400 bilhões de tokens; o KumoRFM-2 é avaliado em 41 tarefas relacionais.

O ponto analítico mais incisivo é que generalidade não é uma única propriedade. Um modelo pode se adaptar a várias tarefas em uma instituição, transferir para novos clientes ou períodos posteriores, aceitar um esquema desconhecido ou responder a uma nova pergunta preditiva; sucesso em um eixo não estabelece os outros. A revisão usa a avaliação bancária multitarefa do PRAGMA, o questionamento preditivo dentro e fora da distribuição do MINT e a previsão tabular em contexto do TabPFN-3 como exemplos de diferentes alegações de reutilização, não como evidências intercambiáveis de compreensão universal de transações.

## Limites e modos de falha

- **Sem protocolo de revisão sistemática.** O artigo apresenta três critérios de inclusão, mas não relata estratégia de busca, contagens de triagem, avaliação de risco de viés ou meta-análise quantitativa. Sua base de evidências mistura artigos revisados por pares, preprints, posts em blogs e comunicados de imprensa, de modo que a cobertura é intencional, e não reproduzível.
- **Sem evidência controlada para as alegações arquiteturais.** As comparações de custo e expressividade são qualitativas; a revisão não fornece uma tabela comparável de escala de dados, contagem de parâmetros, compute, latência, baselines ou incerteza entre os sistemas que discute. Os números dispersos que ela reporta são declarados pelos autores e não foram reproduzidos de forma independente.
- **Generalidade e validade temporal continuam em aberto.** Ambientes de pagamento sofrem deriva, rótulos chegam atrasados e decisões históricas censuram resultados contrafactuais. A revisão sinaliza esses problemas e os riscos de dados sintéticos, construção de grafos, tokenização e alucinação de LLMs, mas não os resolve; transferência entre instituições e avaliação temporal sem vazamento continuam em grande parte não testadas.
- **Ecossistema dos autores e artefatos.** Seis autores têm afiliação com a USC e três com a Visa Research, e o artigo inclui vários sistemas da Visa; uma declaração de escopo afirma que o artigo não é uma avaliação competitiva nem um ranking. Essa ressalva não substitui um benchmark independente. Não há novas alegações de código ou dados; um site de projeto é listado, mas a disponibilidade de artefatos entre os sistemas revisados não é reportada sistematicamente.

## O que isso muda

- **Nomeie a alegação de generalidade antes de comparar modelos.** Adaptação multitarefa dentro de uma instituição, transferência para novos esquemas ou períodos e previsão em contexto sobre uma nova tabela são alegações diferentes. Um único rótulo de "modelo de fundação" esconde qual delas foi realmente testada, e as avaliações deveriam explicitar o eixo.
- **A arquitetura decorre da representação e do orçamento de serving, não o contrário.** Codificadores no nível de evento, de campo e de grafo resolvem problemas diferentes; os projetos de produção na revisão repetidamente armazenam embeddings pré-treinados pesados offline e usam modelos de pontuação leves executados online, adaptadores ou recuperação em vez de um único modelo ponta a ponta no caminho crítico.
- **Avaliação temporal e proveniência das evidências tornam-se requisitos de primeira ordem.** Com deriva de distribuição, rótulos atrasados e resultados dependentes de políticas, a validade de um benchmark depende de divisões temporais e políticas de decisão tanto quanto da arquitetura. Dados sintéticos podem ampliar a cobertura de casos raros, mas somente se forem auditados em relação à dinâmica real das transações.
