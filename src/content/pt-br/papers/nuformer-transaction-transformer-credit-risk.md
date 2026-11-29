---
title: 'Your Spending Needs Attention: Modeling Financial Habits with Transformers'
authors:
  [
    'D. T. Braithwaite',
    'Misael Cavalcanti',
    'R. Austin McEver',
    'Hiroto Udagawa',
    'Daniel Silva',
    'Rohan Ramanath',
    'Felipe Meneses',
    'Arissa Yoshida',
    'Evan Wingert',
    'Matheus Ramos',
    'Brian Zanfelice',
    'Aman Gupta',
  ]
year: 2026
venue: 'KDD Workshop on Machine Learning in Finance'
link: 'https://arxiv.org/abs/2507.23267'
kind: preprint
date: 2026-11-17
summary: 'Um transformer causal pré-treinado em tokens compactos de transação, fundido de ponta a ponta com features tabulares, rende 1,25% de AUC relativa sobre uma baseline LightGBM em produção.'
status: read
tags: ['transactions', 'architecture', 'training']
draft: false
---

O argumento é que históricos de transação são o sinal mais rico em risco de crédito e o mais mal
utilizado: sistemas de produção comprimem meses de gastos em agregados construídos à mão para árvores com
gradient boosting. O nuFormer pré-treina um transformer decoder-only em transações tokenizadas com predição
de próximo token, e depois o ajusta fim a fim junto com a pilha tabular que ele deve complementar. O paper
reporta +1,25% de AUC relativa de teste sobre uma baseline LightGBM em um rótulo de inadimplência de seis
meses, implantado para 100% dos clientes em um mercado do NuBank.

O que o torna digno de leitura é ser um relatório de implantação e não uma entrada de leaderboard. A
tabela de ablação é pouco lisonjeira para o transformer isolado, e os autores a publicam mesmo assim.

## Como funciona

Uma transação é valor, data e descrição, e a contribuição do paper está sobretudo em como isso vira token.
Atributos estruturados ganham itens de vocabulário dedicados; só a descrição passa por BPE:

$$
\tau(t) = \big(\phi_{\text{sign}}, \phi_{\text{amt}}, \phi_{\text{month}}, \phi_{\text{day}}, \phi_{\text{weekday}}\big) \oplus \phi_{\text{BPE}}(v_{\text{desc}})
$$

Valores são agrupados em 21 buckets, datas em 12 meses, 31 dias e 7 dias da semana. O custo médio é de 14
tokens por transação, contra cerca de 55 serializados como texto. Em uma janela de 2048 tokens, isso é
cerca de 146 transações contra 37.

As sequências são concatenadas por membro com tokens separadores, e então um transformer causal é
pré-treinado em ~500B tokens sem embeddings posicionais e com FlashAttention. Para uma tarefa a jusante, o
estado oculto do último token não-padding é o embedding do usuário — a única posição que viu o histórico
completo — passado por uma MLP.

O **Joint Fusion**, em vez disso, otimiza o transformer e uma rede DCNv2 sobre 291 features tabulares em
conjunto, com LoRA nas camadas de atenção e de projeção para manter treinável o backbone de 330M de
parâmetros:

$$
\hat{y} = \mathrm{MLP}\big([\,h_{\text{txn}} \;\|\; \mathrm{proj}(\mathrm{DCNv2}(x_{\text{tab}}))\,]\big)
$$

Chegar lá exigiu uma rede neural que iguala o LightGBM apenas com features tabulares (+0,08% relativo), o
que requereu embeddings numéricos PLR e L2 nas camadas cross.

## Evidência

A tarefa principal é inadimplência de crédito: 203M de linhas de treino, 2M de linhas de teste, períodos
de tempo disjuntos, e um rótulo binário para atraso de 65+ dias seis meses após a data de escoragem. Todos
os ganhos são AUC relativa sobre o LightGBM apenas com features tabulares. A fusão tardia chega a 0,97%
(idêntica para heads LightGBM e DCNv2); o Joint Fusion chega a 1,25%.

O scaling é mostrado sobretudo em figuras: 24M de parâmetros dão 0,37% e 330M dão 0,62% sobre a mesma
baseline, com comprimento de contexto 512/1024/2048 e dados de fine-tuning 5M→100M ambos em tendência de
alta, o modelo maior ganhando mais de cada um. Nenhuma dessas curvas está tabulada.

A ablação, em 10M de linhas com contexto de 1024, é relativa ao próprio Joint Fusion. Apenas tabular fica
em −0,96% e apenas transformer em −2,83%, então nenhuma modalidade sustenta o modelo sozinha; a fusão
inicial em −0,51% é a evidência mais limpa de que o treinamento fim a fim supera a concatenação. Com
contagens de transações pareadas, as tokenizações empatam (−0,36% para o Joint Fusion com contexto de 352
contra −0,37% para texto puro com 1024). Conhecimento pré-treinado não salva o caminho de texto: o GPT-2
Medium chega a −0,91%, o Qwen3 0.6B e 4B chegam a −0,41% e −0,43% com 3,7× e 9× o tempo de treino.

A Tabela 2 estende a receita: +1,81% de AUC relativa em um segundo mercado, +2,23% em empréstimos, +7,54%
de F1 em renda e +6,85% de R² na previsão de gastos. Em produção, o modelo é creditado com um aumento de
32% em uma métrica substituta de longo prazo, cerca de 3× um upgrade padrão.

## O que requer cuidado

Os 1,25% são relativos, sobre uma baseline que já inclui escores de bureau e 291 features, sem intervalos
de confiança, variância entre seeds ou teste de significância. Em centenas de milhões de linhas, um delta
pequeno de AUC pode ser real e ainda assim ser ofuscado pelas escolhas de modelagem ao redor; o
enquadramento honesto é uma adição modesta a uma baseline forte.

A evidência de implantação é mais fraca do que o resumo sugere: os rótulos levam seis meses para
amadurecer, então não houve teste A/B, e os 32% são uma métrica substituta comparada com lançamentos
históricos em vez de um controle randomizado. A Figura 7 é a única defesa contra vazamento específico de
período, e é um gráfico. Eles de fato encontraram um bug real de vazamento — pagamentos antecipados de
Buy-Now-Pay-Later reescrevendo timestamps de transações — que vale mais para um praticante do que a tabela
de AUC.

O Apêndice A escorrega: o texto chama a fonte B de menos útil, enquanto a tabela coloca C em −111,64% e B
em −44,67% contra a baseline com todas as fontes. Percentuais desse tamanho não podem ser mudanças de AUC,
e a "redução de déficit" da legenda nunca é definida. Leia como direcional apenas: é uma história sobre
contenção de contexto, em que uma fonte ruidosa expulsa transações informativas de uma janela fixa.

Nada disso é reproduzível fora do NuBank — dados proprietários, sem código, ~500B tokens de
pré-treinamento — e a alegação de que 90% das features de transação feitas à mão podem ser descartadas sem
perda aparece uma vez, sem tabela.

## Por que isso importa para o meu trabalho

Esta é a coisa mais próxima que vi de um modelo de fundação de transações em produção, e a lição é que o
ganho vem da interface, não dos parâmetros. Catorze tokens por transação — buckets grosseiros de valor,
tokens de calendário, BPE na string do comerciante — é uma decisão de desenho que posso copiar ou
contestar. O orçamento de 2048 tokens é um orçamento sobre *comportamento*; o Apêndice A mostra o que
acontece quando você o gasta nos eventos errados.

O resultado negativo importa tanto quanto: um modelo de linguagem pré-treinado de 4B foi pior que um modelo
de 24M treinado do zero em transações, com nove vezes o custo. Qualquer conhecimento de mundo que viva em
um LLM geral não se transfere de graça para sequências de gastos.

## Relacionados

- [Pré-treinamento](/pt-br/notes/pretraining/) — treinamento de próximo token em transações em vez de texto.
- [Fine-tuning](/pt-br/notes/fine-tuning/) — LoRA mais um head de tarefa; por que o último token carrega o usuário.
- [Empacotamento de sequências](/pt-br/notes/sequence-packing/) — a economia de janela fixa por trás de 14 vs 55 tokens.
- [RoFormer](/pt-br/papers/roformer-rotary-position-embedding/) — a opção que este paper recusa ao usar NoPE.

## Minha leitura
