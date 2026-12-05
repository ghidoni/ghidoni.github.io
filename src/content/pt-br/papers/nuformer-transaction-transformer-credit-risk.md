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
summary: 'Um transformer causal pré-treinado em tokens compactos de transação, fundido de ponta a ponta com features tabulares, compra 1,25% de AUC relativo sobre um baseline LightGBM em produção.'
status: read
tags: ['transactions', 'architecture', 'training']
draft: false
---

Históricos de transação são o sinal mais rico em risco de crédito e o mais mal aproveitado: sistemas de
produção comprimem meses de gastos em agregados feitos à mão para árvores com boosting de gradiente. O
nuFormer pré-treina um transformer decoder-only em transações tokenizadas com predição do próximo
token, e depois faz fine-tuning de ponta a ponta junto com a pilha tabular que deveria complementar. O
paper reporta +1,25% de AUC de teste relativo sobre um baseline LightGBM em um rótulo de inadimplência
de seis meses, implantado para 100% dos clientes em um mercado do NuBank.

O que vale a leitura é que é um relato de implantação, não uma entrada de leaderboard. A tabela de
ablação é desfavorável ao transformer isolado, e os autores a publicam mesmo assim.

## Método

Uma transação é valor, data e descrição, e a contribuição está sobretudo em como isso vira token.
Atributos estruturados ganham itens de vocabulário dedicados; só a descrição passa por BPE:

$$
\tau(t) = \big(\phi_{\text{sign}}, \phi_{\text{amt}}, \phi_{\text{month}}, \phi_{\text{day}}, \phi_{\text{weekday}}\big) \oplus \phi_{\text{BPE}}(v_{\text{desc}})
$$

Valores são agrupados em 21 buckets, datas em 12 meses, 31 dias e 7 dias da semana. O custo médio é 14
tokens por transação contra cerca de 55 serializada como texto — a diferença entre cerca de 146
transações e 37 em uma janela de 2.048 tokens.

<figure class="diagram">
  <svg viewBox="0 0 640 236" role="img" aria-label="Uma transação codificada como cinco tokens estruturados mais texto BPE comparada a uma serialização JSON, e o número resultante de transações que cabem em uma janela de 2048 tokens" data-pagefind-ignore>
    <text class="d-text-hi" x="320" y="22" text-anchor="middle">One transaction, two token budgets</text>
    <rect class="d-box" x="16" y="40" width="300" height="80" rx="6" />
    <text class="d-text-hi" x="166" y="60" text-anchor="middle">structured</text>
    <rect class="d-box-accent" x="28" y="70" width="52" height="22" rx="4" />
    <text class="d-text-low" x="54" y="85" text-anchor="middle">SIGN</text>
    <rect class="d-box-accent" x="86" y="70" width="52" height="22" rx="4" />
    <text class="d-text-low" x="112" y="85" text-anchor="middle">AMT</text>
    <rect class="d-box-accent" x="144" y="70" width="52" height="22" rx="4" />
    <text class="d-text-low" x="170" y="85" text-anchor="middle">MON</text>
    <rect class="d-box-accent" x="202" y="70" width="52" height="22" rx="4" />
    <text class="d-text-low" x="228" y="85" text-anchor="middle">DAY</text>
    <rect class="d-box-accent" x="260" y="70" width="44" height="22" rx="4" />
    <text class="d-text-low" x="282" y="85" text-anchor="middle">WD</text>
    <text class="d-text-low" x="166" y="109" text-anchor="middle">+ BPE(descriptor)</text>
    <text class="d-text-accent" x="166" y="132" text-anchor="middle">≈14 tokens</text>
    <rect class="d-box" x="324" y="40" width="300" height="80" rx="6" />
    <text class="d-text-hi" x="474" y="60" text-anchor="middle">text serialisation</text>
    <text class="d-text-low" x="338" y="84">{"amount": 42.90, "date": ...</text>
    <text class="d-text-low" x="338" y="100">"desc": "market", ...}</text>
    <text class="d-text-alt" x="474" y="132" text-anchor="middle">≈55 tokens</text>
    <text class="d-text-low" x="16" y="160">transactions in a 2,048-token window</text>
    <text class="d-text-accent" x="140" y="182">structured</text>
    <rect class="d-box-accent" x="210" y="172" width="340" height="14" rx="3" />
    <text class="d-text-accent" x="558" y="183">≈146</text>
    <text class="d-text-alt" x="140" y="206">text</text>
    <rect class="d-box-alt" x="210" y="196" width="86" height="14" rx="3" />
    <text class="d-text-alt" x="304" y="207">≈37</text>
  </svg>
  <figcaption>Quatorze tokens por transação contra cerca de cinquenta e cinco como texto não é detalhe de formatação: decide se o contexto guarda 146 transações ou 37.</figcaption>
</figure>

Sequências são concatenadas por cliente com tokens separadores, e então um transformer causal é
pré-treinado em ~500B tokens sem embeddings posicionais e com FlashAttention. Para uma tarefa
downstream, o estado oculto do último token sem padding é o embedding do usuário — a única posição que
viu o histórico inteiro — passado por um MLP.

**Joint Fusion** em vez disso otimiza o transformer e uma rede DCNv2 sobre 291 features tabulares
juntos, com LoRA nas camadas de atenção e projeção para manter treinável o backbone de 330M de
parâmetros:

$$
\hat{y} = \mathrm{MLP}\big([\,h_{\text{txn}} \;\|\; \mathrm{proj}(\mathrm{DCNv2}(x_{\text{tab}}))\,]\big)
$$

Chegar lá exigiu uma rede neural que igualasse o LightGBM só nas features tabulares (+0,08% relativo),
o que pediu embeddings numéricos PLR e L2 nas camadas cross.

## Evidência

A tarefa principal é inadimplência de crédito: 203M de linhas de treino, 2M de teste, períodos
disjuntos, e um rótulo binário para atraso de 65+ dias seis meses após a data de score. Todos os ganhos
são AUC relativo sobre LightGBM apenas nas features tabulares. Late fusion chega a 0,97% — idêntico
para cabeças LightGBM e DCNv2 — e Joint Fusion chega a 1,25%.

<figure class="diagram">
  <svg viewBox="0 0 640 240" role="img" aria-label="Gráfico de barras do ganho de AUC relativo sobre o baseline LightGBM para duas variantes de late fusion em 0,97 por cento e joint fusion em 1,25 por cento" data-pagefind-ignore>
    <text class="d-text-hi" x="320" y="22" text-anchor="middle">Relative test AUC over the tabular baseline</text>
    <line class="d-axis" x1="80" y1="190" x2="600" y2="190" />
    <line class="d-grid" x1="80" y1="140" x2="600" y2="140" stroke-dasharray="4 4" />
    <line class="d-grid" x1="80" y1="90" x2="600" y2="90" stroke-dasharray="4 4" />
    <line class="d-grid" x1="80" y1="40" x2="600" y2="40" stroke-dasharray="4 4" />
    <text class="d-text-low" x="72" y="194" text-anchor="end">0</text>
    <text class="d-text-low" x="72" y="144" text-anchor="end">0.5</text>
    <text class="d-text-low" x="72" y="94" text-anchor="end">1.0</text>
    <text class="d-text-low" x="72" y="44" text-anchor="end">1.5</text>
    <text class="d-text-low" x="44" y="115" transform="rotate(-90 44 115)" text-anchor="middle">percent</text>
    <rect class="d-box" x="120" y="93" width="90" height="97" rx="3" />
    <text class="d-text" x="165" y="85" text-anchor="middle">0.97</text>
    <text class="d-text-low" x="165" y="210" text-anchor="middle">late fusion</text>
    <text class="d-text-low" x="165" y="223" text-anchor="middle">LightGBM</text>
    <rect class="d-box" x="250" y="93" width="90" height="97" rx="3" />
    <text class="d-text" x="295" y="85" text-anchor="middle">0.97</text>
    <text class="d-text-low" x="295" y="210" text-anchor="middle">late fusion</text>
    <text class="d-text-low" x="295" y="223" text-anchor="middle">DCNv2</text>
    <rect class="d-box-accent" x="380" y="65" width="90" height="125" rx="3" />
    <text class="d-text-accent" x="425" y="57" text-anchor="middle">1.25</text>
    <text class="d-text-accent" x="425" y="210" text-anchor="middle">joint fusion</text>
    <text class="d-text-low" x="425" y="223" text-anchor="middle">nuFormer</text>
  </svg>
  <figcaption>Tabela 1: a fusão de ponta a ponta adiciona 0,28 ponto de AUC relativo sobre os blends em dois estágios, que é toda a alegação arquitetural do paper.</figcaption>
</figure>

Escala aparece sobretudo em figuras: 24M de parâmetros dá 0,37% e 330M dá 0,62% sobre o mesmo
baseline, com comprimento de contexto 512/1024/2048 e dados de fine-tuning de 5M a 100M ambos em alta,
o modelo maior ganhando mais com cada um. Nenhuma dessas curvas é tabulada.

A ablação, em 10M de linhas com contexto 1.024, é relativa ao próprio Joint Fusion. Só tabular fica em
−0,96% e só transformer em −2,83%, então nenhuma modalidade carrega o modelo sozinha; early fusion em
−0,51% é a evidência mais limpa de que treino de ponta a ponta vence concatenação. Em contagens de
transação pareadas, as tokenizações empatam (−0,36% para Joint Fusion com contexto 352 contra −0,37%
para text-only com 1.024). Conhecimento pré-treinado não salva o caminho de texto: GPT-2 Medium chega a
−0,91%, Qwen3 0.6B e 4B chegam a −0,41% e −0,43% com 3,7× e 9× o tempo de treino.

A Tabela 2 estende a receita: +1,81% de AUC relativo em um segundo mercado, +2,23% em empréstimos,
+7,54% de F1 em renda e +6,85% de R² em predição de gasto. Online, o modelo é creditado com um aumento
de 32% em uma métrica substituta de longo prazo, cerca de 3× um upgrade padrão.

## Limites e modos de falha

O 1,25% é relativo, sobre um baseline que já inclui scores de bureau e 291 features, sem intervalos de
confiança, variância de seeds ou teste de significância. Em centenas de milhões de linhas, um delta
pequeno de AUC pode ser real e ainda assim ofuscado pelas escolhas de modelagem ao redor; o
enquadramento honesto é uma adição modesta a um baseline forte.

A evidência de implantação é mais fraca do que o resumo sugere: rótulos levam seis meses para maturar,
então não houve teste A/B, e os 32% são uma métrica substituta comparada a lançamentos históricos, não
a um controle aleatorizado. A Figura 7 é a única defesa contra vazamento específico de período, e é um
gráfico. Eles encontraram um bug real de vazamento — pré-pagamentos de Buy-Now-Pay-Later reescrevendo
timestamps de transação — que vale mais para um praticante do que a tabela de AUC.

O Apêndice A escorrega: o texto chama a fonte B de menos útil, enquanto a tabela põe C em −111,64% e B
em −44,67% contra o baseline com todas as fontes. Porcentagens desse tamanho não podem ser mudanças de
AUC, e a "shortfall reduction" da legenda nunca é definida. Leia como direcional apenas: é uma história
sobre contenção de contexto, em que uma fonte ruidosa expulsa transações informativas de uma janela
fixa.

Nada disso é reproduzível fora do NuBank — dados proprietários, sem código, ~500B tokens de
pré-treinamento — e a afirmação de que 90% das features de transação feitas à mão podem ser descartadas
sem perda aparece uma vez, sem tabela.

## O que isso muda

Treine a fusão, não só o embedding. Joint fusion vence as duas variantes de late fusion por 0,51 ponto
do AUC relativo da ablação, que é a diferença entre gradientes chegando ao transformer a partir da
cabeça tabular e um blend em dois estágios onde eles não chegam. Qualquer modelo de sequência acoplado a
uma tabela de features enfrenta a mesma escolha.

Reporte tokens por evento. Quatorze contra cinquenta e cinco parece decisão de formatação até virar a
diferença entre 146 transações e 37 em um contexto fixo. A ablação de fontes é, na prática, um estudo
desse orçamento sendo gasto nos eventos errados.

Conhecimento de mundo emprestado não transferiu. O Qwen3 4B, com nove vezes o tempo de treino, ficou
abaixo de um modelo de 24M treinado do zero; a comparação confunde o prior com a tokenização de texto,
o que é o ponto — nenhum dos dois salvou o caminho de texto.

## Minha leitura
