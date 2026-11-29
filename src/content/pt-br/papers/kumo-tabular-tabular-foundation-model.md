---
title: 'NVIDIA Kumo Tabular: Pushing the Accuracy-Efficiency Frontier for Tabular Prediction'
authors:
  [
    'Jingang Qu',
    'Valter Hudovernik',
    'Martin Jurkovič',
    'Cedric Lorenz',
    'David Holzmüller',
    'Federico Lopez',
    'Dmitry Gordeev',
    'Akihiro Nitta',
    'Ramona Bendias',
    'Ardrian Wong',
    'Vedaant Jain',
    'Vignesh Kothapalli',
    'Gilberto Titericz Junior',
    'Jure Leskovec',
    'Matthias Fey',
  ]
year: 2026
link: 'https://arxiv.org/abs/2611.23001'
kind: paper
date: 2026-11-29
summary: 'Um modelo de fundação tabular aberto, treinado só em tabelas sintéticas; primeiro por estimativa pontual em oito benchmarks, mas intervalos de Elo sobrepõem o vice nos seis leaderboards.'
status: read
tags: ['architecture', 'training', 'foundations']
draft: false
---

A manchete é familiar — um novo modelo de fundação tabular, primeiro em oito leaderboards — e o paper
é cuidadoso sobre o que isso significa. Kumo Tabular é uma família totalmente aberta de 27M, 61M e 214M
parâmetros, pré-treinada apenas em tabelas sintéticas, e seus primeiros lugares são estimativas
pontuais: nos seis leaderboards de Elo, o intervalo de 95% sobrepõe a melhor entrada fora da família
Kumo, e contra o LimiX-2 no TabArena a taxa de vitórias no confronto direto é 49%. A eficiência não
está em dúvida. A predição é de 1,7× a 36× mais rápida que o vice, para custos de pré-treinamento de
800 a 11.600 horas de GPU por checkpoint.

## Método

Um table encoder transforma cada linha em um embedding fixo, atendendo dentro de colunas e de linhas;
um transformer de ICL (aprendizado em contexto) depois permite que linhas de teste leiam as linhas de
treino rotuladas e prevejam em um único passe.

Um token de célula carrega as colunas $j$, $j{+}1$ e $j{+}3$ da sua linha, flags de ausência e, para
linhas de treino, um embedding do rótulo; valores viram features de seno e cosseno em frequências
aprendidas, projetadas por tipo de coluna. O table encoder alterna atenção de coluna e de linha quatro
vezes (pequeno) ou seis (médio e grande). A atenção de coluna passa por 128 ou 256 inducing points
aprendidos que leem apenas as células de treino da coluna, então seu custo é linear no número de
linhas; a atenção de linha percorre os tokens de célula com RoPE, e quatro readout tokens pulam a
atenção de coluna para formar o embedding da linha.

O transformer de ICL adiciona embeddings de rótulo. Linhas de treino atendem apenas umas às outras,
então suas keys e values ficam em cache. Linhas de teste leem as duas primeiras cabeças de key/value
dos modelos médio e grande — 2 de 8 e 2 de 16 — encolhendo esse cache em 4× e 8×. Um MLP de duas
camadas mapeia cada linha de teste para dez logits ou 999 quantis; mais de dez classes são divididas em
subtarefas de dez classes.

A alegação de eficiência é estrutural, e aparece na complexidade:

$$
\text{fit}: O(n^2 + n\,m^2), \qquad \text{predict}: O(n + m^2)\ \text{per test row}
$$

com $n$ linhas de treino e $m$ colunas. Quando $m \ll \sqrt{n}$ o número de colunas deixa de importar.
Em uma H100, o modelo grande cabe tabelas de até 100 mil linhas em 24 GB com 100 features, e até 200
mil linhas em 80 GB com 500 features; o modelo pequeno pode atender 280M de células, os maiores 150M.

O pré-treinamento usa o prior Kumo: um modelo causal estrutural aleatório por tabela, valores
propagados por um DAG por funções de oito famílias, e então lidos com medições ruidosas, blocos de
features correlacionadas, valores engrosseirados, códigos de alta cardinalidade, alvos de cauda pesada
e seis tipos de ausência. Um ensemble de árvores descarta tabelas cujo alvo não supera a média e
sinaliza tabelas fáceis demais. Três estágios — 1.024 linhas, 400–10.240, 200–60.000, no máximo 100
features — com Muon para a maioria dos pesos e AdamW para o resto, BF16 para classificadores e FP16
para regressores no primeiro estágio. Os tamanhos levam cerca de 800, 3.600 e 11.600 horas de GPU em 8,
32 e 64 H100s.

<figure class="diagram">
  <svg viewBox="0 0 640 232" role="img" aria-label="Fluxo de tokens de célula por um table encoder que alterna coluna e linha até linhas de treino em cache e linhas de teste lendo duas cabeças de key-value no transformer de ICL" data-pagefind-ignore>
    <defs>
      <marker id="kumo-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="var(--text-mid)" />
      </marker>
      <marker id="kumo-arr-accent" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="var(--accent)" />
      </marker>
    </defs>
    <text class="d-text-hi" x="320" y="22" text-anchor="middle">Row embedding, then in-context prediction</text>
    <rect class="d-box" x="16" y="64" width="132" height="56" rx="6" />
    <text class="d-text-hi" x="82" y="84" text-anchor="middle">cell token</text>
    <text class="d-text-low" x="82" y="100" text-anchor="middle">cols j, j+1, j+3</text>
    <text class="d-text-low" x="82" y="113" text-anchor="middle">+ missing flags + label</text>
    <line class="d-line" x1="148" y1="92" x2="172" y2="92" marker-end="url(#kumo-arr)" />
    <rect class="d-box-accent" x="178" y="64" width="152" height="56" rx="6" />
    <text class="d-text-accent" x="254" y="84" text-anchor="middle">table encoder</text>
    <text class="d-text-low" x="254" y="100" text-anchor="middle">column ⇄ row × K</text>
    <text class="d-text-low" x="254" y="113" text-anchor="middle">K = 4 (S) / 6 (M, L)</text>
    <line class="d-line" x1="330" y1="92" x2="354" y2="92" marker-end="url(#kumo-arr)" />
    <rect class="d-box" x="360" y="64" width="128" height="56" rx="6" />
    <text class="d-text-hi" x="424" y="84" text-anchor="middle">row embedding</text>
    <text class="d-text-low" x="424" y="100" text-anchor="middle">4 readout tokens</text>
    <text class="d-text-low" x="424" y="113" text-anchor="middle">skip column attn</text>
    <line class="d-line" x1="488" y1="92" x2="512" y2="92" marker-end="url(#kumo-arr)" />
    <rect class="d-box-accent" x="518" y="64" width="106" height="56" rx="6" />
    <text class="d-text-accent" x="571" y="84" text-anchor="middle">ICL attn</text>
    <text class="d-text-low" x="571" y="100" text-anchor="middle">train cached</text>
    <text class="d-text-low" x="571" y="113" text-anchor="middle">test → 2 KV</text>
    <path class="d-line-dashed" d="M 200 44 L 308 44" />
    <text class="d-text-low" x="254" y="38" text-anchor="middle">inducing points: O(rows)</text>
    <text class="d-text-low" x="16" y="160">train rows attend only to train rows, so KV is cached; test rows read 2 of 8 or 2 of 16 heads</text>
    <text class="d-text-low" x="16" y="180">output: 10 class logits or 999 quantiles · &gt;10 classes split into ten-class subtasks</text>
    <text class="d-text-low" x="320" y="216" text-anchor="middle">1.7× to 36× faster prediction than the runner-up</text>
  </svg>
  <figcaption>A maior parte do custo está em um embedding por linha; fazer linhas de treino atenderem a si mesmas e deixar linhas de teste lerem duas cabeças de key/value é o que transforma o passe de ICL em predição barata e com cache.</figcaption>
</figure>

## Evidência

Oito benchmarks são avaliados com os pesos publicados, sem ajuste por conjunto de dados, e o modelo
grande fica em primeiro em cada um. Pontuações contra cada vice: TabArena Elo 1.962 a 1.952 (LimiX-2),
TALENT 1.633 a 1.576, BeyondArena 1.426 a 1.376 (TabPFN-3.5), ScoringBench posto de CRPS 1,84 a 4,96,
STRABLE 0,8325 a 0,8190, MulTaBench 2.227 a 2.159, RamanBench 1.558 a 1.512, TabBench-Bio 1.265 a
1.198. Os modelos pequeno e médio também colocam: 5/3/1 no TabArena e 6/2/1 no TALENT.

Essas vantagens são mais finas do que o ranking sugere, e o paper diz isso. Nos seis leaderboards de
Elo, o intervalo de 95% do modelo grande sobrepõe a entrada mais forte fora da família. Testes de
sinais exatos pareados o favorecem contra essa entrada em TALENT, ScoringBench, STRABLE e
TabBench-Bio ($p<0.05$ não ajustado), com 132–95, 68–33, 95–13 e 32–9 vitórias–derrotas; o TabArena
fica em 49% entre splits, e o MulTaBench em 40–40 com $p=1.0$. Contra o TabPFN-3.5, que aparece nos
oito, o modelo grande vence mais comparações do que perde em todos os benchmarks.

<figure class="diagram">
  <svg viewBox="0 0 640 340" role="img" aria-label="Gráfico de pontos e intervalos do Kumo Tabular-L contra a entrada mais forte em seis leaderboards de Elo, mostrando intervalos de 95% sobrepostos mas pontuações maiores" data-pagefind-ignore>
    <text class="d-text-hi" x="320" y="22" text-anchor="middle">First by point estimate, overlapping intervals</text>
    <text class="d-text-low" x="320" y="40" text-anchor="middle">95% intervals · each benchmark on its own scale</text>
    <text class="d-text-hi" x="16" y="68">TabArena</text>
    <line class="d-grid" x1="150" y1="64" x2="595" y2="64" stroke-dasharray="3 5" />
    <line class="d-line-accent" x1="179.5" y1="58" x2="565.5" y2="58" />
    <circle class="d-cell-hi" cx="326.8" cy="58" r="4" />
    <line class="d-line-alt" x1="185.4" y1="70" x2="503.6" y2="70" />
    <circle class="d-cell-alt" cx="312.1" cy="70" r="4" />
    <text class="d-text-accent" x="334.8" y="62">1962</text>
    <text class="d-text-alt" x="320.1" y="80">1952</text>
    <text class="d-text-hi" x="16" y="114">TALENT</text>
    <line class="d-grid" x1="150" y1="110" x2="595" y2="110" stroke-dasharray="3 5" />
    <line class="d-line-accent" x1="317.8" y1="104" x2="546.4" y2="104" />
    <circle class="d-cell-hi" cx="434.5" cy="104" r="4" />
    <line class="d-line-alt" x1="198.6" y1="116" x2="388.3" y2="116" />
    <circle class="d-cell-alt" cx="295.9" cy="116" r="4" />
    <text class="d-text-accent" x="442.5" y="108">1633</text>
    <text class="d-text-alt" x="303.9" y="126">1576</text>
    <text class="d-text-hi" x="16" y="160">BeyondArena</text>
    <line class="d-grid" x1="150" y1="156" x2="595" y2="156" stroke-dasharray="3 5" />
    <line class="d-line-accent" x1="312.5" y1="150" x2="541.7" y2="150" />
    <circle class="d-cell-hi" cx="429.8" cy="150" r="4" />
    <line class="d-line-alt" x1="203.3" y1="162" x2="403.1" y2="162" />
    <circle class="d-cell-alt" cx="296.6" cy="162" r="4" />
    <text class="d-text-accent" x="437.8" y="154">1426</text>
    <text class="d-text-alt" x="304.6" y="172">1376</text>
    <text class="d-text-hi" x="16" y="206">MulTaBench</text>
    <line class="d-grid" x1="150" y1="202" x2="595" y2="202" stroke-dasharray="3 5" />
    <line class="d-line-accent" x1="302.1" y1="196" x2="562.6" y2="196" />
    <circle class="d-cell-hi" cx="418.6" cy="196" r="4" />
    <line class="d-line-alt" x1="182.4" y1="208" x2="454.2" y2="208" />
    <circle class="d-cell-alt" cx="308.6" cy="208" r="4" />
    <text class="d-text-accent" x="426.6" y="200">2227</text>
    <text class="d-text-alt" x="316.6" y="218">2159</text>
    <text class="d-text-hi" x="16" y="252">RamanBench</text>
    <line class="d-grid" x1="150" y1="248" x2="595" y2="248" stroke-dasharray="3 5" />
    <line class="d-line-accent" x1="311.3" y1="242" x2="543.0" y2="242" />
    <circle class="d-cell-hi" cx="425.8" cy="242" r="4" />
    <line class="d-line-alt" x1="202.0" y1="254" x2="423.2" y2="254" />
    <circle class="d-cell-alt" cx="306.1" cy="254" r="4" />
    <text class="d-text-accent" x="433.8" y="246">1558</text>
    <text class="d-text-alt" x="314.1" y="264">1512</text>
    <text class="d-text-hi" x="16" y="298">TabBench-Bio</text>
    <line class="d-grid" x1="150" y1="294" x2="595" y2="294" stroke-dasharray="3 5" />
    <line class="d-line-accent" x1="297.0" y1="288" x2="554.7" y2="288" />
    <circle class="d-cell-hi" cx="419.8" cy="288" r="4" />
    <line class="d-line-alt" x1="190.3" y1="300" x2="379.5" y2="300" />
    <circle class="d-cell-alt" cx="284.9" cy="300" r="4" />
    <text class="d-text-accent" x="427.8" y="292">1265</text>
    <text class="d-text-alt" x="292.9" y="310">1198</text>
    <circle class="d-cell-hi" cx="180" cy="328" r="4" />
    <text class="d-text-accent" x="189" y="332">Kumo Tabular-L</text>
    <circle class="d-cell-alt" cx="330" cy="328" r="4" />
    <text class="d-text-alt" x="339" y="332">strongest other entry</text>
  </svg>
  <figcaption>As pontuações de Elo da Tabela 4: as estimativas pontuais favorecem o Kumo Tabular-L em todos os benchmarks, mas em cada um os intervalos de 95% sobrepõem a entrada mais forte, e no MulTaBench a comparação pareada é 40–40.</figcaption>
</figure>

A eficiência se sustenta. A predição é cerca de 36× mais rápida que o LimiX-2 no TabArena quando ambos
são cronometrados em GPUs RTX PRO 6000, e cerca de 1,7× mais rápida que o TabPFN-3.5 no BeyondArena.
Os três tamanhos ficam na fronteira de acurácia e velocidade dos dois benchmarks, e 1.000 linhas de
teste são previstas em menos de quatro segundos em todas as formas medidas.

A ablação é um gráfico de barras; magnitudes são difíceis de citar. Normalização query-key mais SSMax
no lugar de QASSMax estabilizou o treino e reduziu uma execução de 100K passos de 6,95 para 5,08 horas;
intercalar atenção de coluna e de linha é chamado de mudança arquitetural mais significativa. A
mudança de prior é marginal (4,95 para 4,51 horas), mas importa mais com treino mais longo. O estágio 2
adiciona 65–170 pontos de Elo e o estágio 3 no máximo 23; o checkpoint do estágio 2 iguala o modelo
publicado até cerca de 10 mil linhas de treino.

## Limites e modos de falha

A distância entre o resumo e a evidência é a seção de incerteza. "Primeiro em oito benchmarks" é
verdade para estimativas pontuais, mas no TabArena o confronto direto contra o LimiX-2 é cara ou coroa e
no MulTaBench é empate. O resumo não diz que os intervalos se sobrepõem, e um leitor que para ali vai
superestimar a vantagem.

O protocolo é frágil: subconjuntos de TabArena, BeyondArena e TALENT foram usados para validação durante
o desenvolvimento, e os autores pontuaram TALENT e TabBench-Bio eles mesmos. Eles argumentam que
overfitting é improvável porque o Kumo Tabular também lidera cinco benchmarks em que não trabalharam —
razoável, mas não é um teste. O Elo é ajustado por leaderboard, então pontuações não são comparáveis
entre benchmarks, e os intervalos vêm de reamostragem bootstrap, não de treinos repetidos.

A velocidade carrega ressalvas de hardware. O 36× é pareado em RTX PRO 6000; o número de 1,7× não tem
declaração de hardware nem medições repetidas ou variância. O tempo de fit inclui processar as linhas
de treino e a predição cobre as linhas de teste — não é latência de decisão ponta a ponta.

A generalização é irregular onde o uso industrial notaria. Nos splits agrupados do BeyondArena, o modelo
grande fica em quarto, atrás de RealMLP, TabM e LightGBM ajustados; acima de 100 mil linhas de treino,
fica em nono. O pré-treinamento limita tabelas a 60 mil linhas e 100 colunas, então as vitórias em
tabelas largas no RamanBench e no TabBench-Bio vêm de um modelo que nunca viu essa forma. A cifra de
150M de células do resumo é a menor das duas: o modelo pequeno atende 280M.

Duas coisas menores: mais de dez classes são divididas em subtarefas em vez de previstas em conjunto, e
métodos nativos de densidade ainda vencem a cabeça de quantis nas regras do ScoringBench que pontuam a
densidade prevista. A memória é reportada mas não explicada: em 200 mil linhas e 100 features, o modelo
pequeno precisa de 48 GiB de memória host, o médio 26, o grande 51.

## O que isso muda

Priors sintéticos bastam para liderar benchmarks tabulares reais. O Kumo Tabular não pré-treina em dados
reais, publica pesos sob licença aberta e código sob Apache 2.0, e ainda assim fica em primeiro em oito
suítes. Se isso se sustenta, o fosso de dados em ML tabular é o prior, não o corpus.

Eficiência agora é um eixo arquitetural. Linhas de treino que atendem a si mesmas, duas cabeças de
key/value para linhas de teste e contexto em cache transformam o passe de ICL em predições baratas e
repetidas; a divisão entre fit quadrático e predição linear torna o número de colunas quase gratuito em
tabelas altas. Esse padrão se transfere para qualquer modelo de contexto que sirva muitas tabelas
pequenas.

Relate com intervalo, não com posto. A honestidade interna do paper — os seis intervalos se sobrepõem,
dois benchmarks são empates — é o padrão que o resumo deveria cumprir. Posto em leaderboard sem
intervalo é slogan.

## Minha leitura
