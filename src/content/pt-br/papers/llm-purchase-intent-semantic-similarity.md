---
title: 'LLMs Reproduce Human Purchase Intent via Semantic Similarity Elicitation of Likert Ratings'
authors:
  [
    'Benjamin F. Maier',
    'Ulf Aslak',
    'Luca Fiaschi',
    'Nina Rismal',
    'Kemble Fletcher',
    'Christian C. Luhmann',
    'Robbie Dow',
    'Kli Pappas',
    'Thomas V. Wiecki',
  ]
year: 2025
link: 'https://arxiv.org/abs/2510.08338'
kind: preprint
date: 2026-12-05
summary: 'Elicitar texto livre e mapeá-lo para Likert via embeddings de âncoras corrige as distribuições dos LLMs; o ranking chega a 90% do teste-reteste humano, mas só com personas.'
status: read
tags: ['evaluation', 'synthetic-data']
draft: false
---

A tese interessante não é que LLMs conseguem responder pesquisas, mas que suas respostas ruins são
artefato do formato da pergunta. Pedidos para dar um número de 1 a 5, GPT-4o e Gemini colapsam no 3 e
quase nunca dizem 1 ou 5; pedidos para escrever uma frase e mapeá-la de volta à escala por similaridade
de embedding com cinco afirmações-âncora, os mesmos modelos produzem histogramas com cara humana
(similaridade KS 0,88 e 0,80) e recuperam cerca de 90% da confiabilidade teste-reteste humana no
ranking de conceitos. O conserto é um truque de elicitação, e o paper é honesto sobre isso — exceto no
resumo, onde a afirmação de "KS > 0,85" vale para apenas um dos dois modelos.

## Método

Os dados são 57 pesquisas de consumo sobre conceitos de cuidados pessoais de uma empresa, com 150–400
participantes nos EUA cada, 9.300 no total, com uma pergunta de intenção de compra em cinco pontos. A
intenção de compra média real é 4,0 e estreita: 0,1 de desvio padrão entre pesquisas no texto
principal, 0,2 no apêndice — o paper reporta os dois.

Duas métricas sustentam o argumento. A similaridade distribucional é $1-\mathrm{KS}(F^x,F^y)$, o
complemento da distância de Kolmogorov–Smirnov entre as CDFs de resposta real e sintética. O ranking de
conceitos é uma correlação de Pearson da intenção de compra média entre os 57 conceitos, dividida pela
correlação que uma metade real alcança contra a outra metade em um reteste simulado (2.000 divisões
aleatórias). Esse quociente, o atingimento de correlação $\rho$, é a manchete do paper: 90% significa
que o painel sintético ordena conceitos quase tão consistentemente quanto uma segunda coorte humana
faria.

O método de elicitação, semantic similarity rating (SSR), nunca pede um número ao modelo. Um consumidor
sintético é uma persona — demografia mais o slide do conceito — instruída a responder qual a
probabilidade de comprar. A resposta é texto livre. Ele é embeddado, junto com cinco afirmações-âncora
que expressam cada ponto da escala Likert, e as similaridades viram uma distribuição:

$$
p_{c,i}(r) \propto \gamma(\sigma_{r,i}, t_c) - \min_{r'} \gamma(\sigma_{r',i}, t_c) + \epsilon\,\delta_{\ell,r},
\qquad \sum_{r=1}^{5} p_{c,i}(r) = 1
$$

com $\gamma$ a similaridade de cosseno entre a resposta $t_c$ e a âncora $\sigma_r$ no conjunto $i$, e
$\ell$ a âncora menos similar. Subtrair o mínimo importa: a distância entre "muito improvável" e "muito
provável" é pequena no espaço de embedding, e sem isso a distribuição fica quase plana. Com
$\epsilon=0$, exatamente uma nota recebe probabilidade zero, um artefato estrutural que os autores
reconhecem sem remover. Seis conjuntos de âncoras são promediados por resposta, os embeddings vêm do
text-embedding-3-small, e o expoente tipo temperatura $T$ e o offset $\epsilon$ ficam em 1 e 0 o tempo
todo.

<figure class="diagram">
  <svg viewBox="0 0 640 260" role="img" aria-label="Fluxo de persona e conceito do produto por uma resposta em texto livre e seu embedding até a similaridade de cosseno com cinco afirmações-âncora, produzindo uma distribuição de probabilidade Likert" data-pagefind-ignore>
    <defs>
      <marker id="ssr-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="var(--text-mid)" />
      </marker>
    </defs>
    <text class="d-text-hi" x="320" y="22" text-anchor="middle">From a sentence to a Likert distribution</text>
    <rect class="d-box" x="16" y="56" width="150" height="52" rx="6" />
    <text class="d-text-hi" x="91" y="76" text-anchor="middle">persona + concept</text>
    <text class="d-text-low" x="91" y="93" text-anchor="middle">demographics · slide</text>
    <line class="d-line" x1="166" y1="82" x2="190" y2="82" marker-end="url(#ssr-arr)" />
    <rect class="d-box" x="196" y="56" width="140" height="52" rx="6" />
    <text class="d-text-hi" x="266" y="76" text-anchor="middle">free-text answer</text>
    <text class="d-text-low" x="266" y="93" text-anchor="middle">"probably, price is fine"</text>
    <line class="d-line" x1="336" y1="82" x2="360" y2="82" marker-end="url(#ssr-arr)" />
    <rect class="d-box" x="366" y="56" width="120" height="52" rx="6" />
    <text class="d-text-hi" x="426" y="76" text-anchor="middle">embedding</text>
    <text class="d-text-low" x="426" y="93" text-anchor="middle">3-small</text>
    <line class="d-line" x1="486" y1="82" x2="510" y2="82" marker-end="url(#ssr-arr)" />
    <rect class="d-box-accent" x="516" y="56" width="108" height="52" rx="6" />
    <text class="d-text-accent" x="570" y="76" text-anchor="middle">cosine vs</text>
    <text class="d-text-accent" x="570" y="93" text-anchor="middle">5 anchors ×6</text>
    <line class="d-line" x1="570" y1="108" x2="570" y2="138" marker-end="url(#ssr-arr)" />
    <rect class="d-box" x="196" y="144" width="428" height="40" rx="6" />
    <text class="d-text-low" x="410" y="169" text-anchor="middle">subtract the least similar anchor · normalise · average the six sets</text>
    <line class="d-line" x1="320" y1="184" x2="320" y2="204" marker-end="url(#ssr-arr)" />
    <rect class="d-box-accent" x="230" y="222" width="30" height="8" rx="2" />
    <rect class="d-box-accent" x="276" y="206" width="30" height="24" rx="2" />
    <rect class="d-box-accent" x="322" y="194" width="30" height="36" rx="2" />
    <rect class="d-box-accent" x="368" y="200" width="30" height="30" rx="2" />
    <rect class="d-box-accent" x="414" y="212" width="30" height="18" rx="2" />
    <text class="d-text-low" x="245" y="246" text-anchor="middle">1</text>
    <text class="d-text-low" x="291" y="246" text-anchor="middle">2</text>
    <text class="d-text-low" x="337" y="246" text-anchor="middle">3</text>
    <text class="d-text-low" x="383" y="246" text-anchor="middle">4</text>
    <text class="d-text-low" x="429" y="246" text-anchor="middle">5</text>
  </svg>
  <figcaption>O modelo nunca emite uma nota: a distribuição vem de onde sua frase fica em relação a cinco âncoras, e é por isso que o histograma pode parecer humano enquanto o sinal de ranking ainda depende da persona.</figcaption>
</figure>

## Evidência

A nota direta (DLR) é o baseline e falha nas distribuições: $\rho \approx 80\%$ para os dois modelos, mas
similaridade KS 0,26 para GPT-4o e 0,39 para Gemini, com a massa parada no 3. A nota de acompanhamento
(FLR), em que o mesmo modelo lê a própria frase como "especialista em Likert", melhora os dois: 84,7% e
KS 0,72 para GPT-4o, 92,1% e KS 0,59 para Gemini. O SSR é o melhor método distribucional, com 0,88 e
0,80, e atingimento 90,2% e 90,6%; escolher o melhor conjunto de âncoras por modelo dá 91,9% com 0,82
para GPT-4o e 92,4% com 0,82 para Gemini.

<figure class="diagram">
  <svg viewBox="0 0 640 250" role="img" aria-label="Gráfico de dispersão da similaridade distribucional contra o atingimento de correlação para nota direta, nota de acompanhamento e SSR em dois modelos, com linha vertical em 0,85 de similaridade KS" data-pagefind-ignore>
    <text class="d-text-hi" x="320" y="20" text-anchor="middle">Distribution realism against concept ranking</text>
    <line class="d-axis" x1="100" y1="210" x2="600" y2="210" />
    <line class="d-axis" x1="100" y1="50" x2="100" y2="210" />
    <line class="d-grid" x1="100" y1="170" x2="600" y2="170" stroke-dasharray="3 5" />
    <line class="d-grid" x1="100" y1="130" x2="600" y2="130" stroke-dasharray="3 5" />
    <line class="d-grid" x1="100" y1="90" x2="600" y2="90" stroke-dasharray="3 5" />
    <line class="d-grid" x1="100" y1="50" x2="600" y2="50" stroke-dasharray="3 5" />
    <line class="d-line-dashed" x1="533" y1="44" x2="533" y2="210" />
    <text class="d-text-low" x="529" y="40" text-anchor="end">0.85</text>
    <text class="d-text-low" x="92" y="214" text-anchor="end">75</text>
    <text class="d-text-low" x="92" y="174" text-anchor="end">80</text>
    <text class="d-text-low" x="92" y="134" text-anchor="end">85</text>
    <text class="d-text-low" x="92" y="94" text-anchor="end">90</text>
    <text class="d-text-low" x="92" y="54" text-anchor="end">95</text>
    <text class="d-text-low" x="100" y="226" text-anchor="middle">0.2</text>
    <text class="d-text-low" x="233" y="226" text-anchor="middle">0.4</text>
    <text class="d-text-low" x="367" y="226" text-anchor="middle">0.6</text>
    <text class="d-text-low" x="500" y="226" text-anchor="middle">0.8</text>
    <text class="d-text-low" x="350" y="244" text-anchor="middle">KS similarity</text>
    <text class="d-text-low" x="44" y="130" transform="rotate(-90 44 130)" text-anchor="middle">attainment (%)</text>
    <circle class="d-cell-alt" cx="140" cy="156" r="4.5" />
    <text class="d-text-alt" x="148" y="152">4o DLR</text>
    <circle class="d-cell-alt" cx="227" cy="168" r="4.5" />
    <text class="d-text-alt" x="235" y="174">2f DLR</text>
    <circle class="d-cell-alt" cx="447" cy="132" r="4.5" />
    <text class="d-text-alt" x="455" y="128">4o FLR</text>
    <circle class="d-cell-alt" cx="360" cy="73" r="4.5" />
    <text class="d-text-alt" x="368" y="68">2f FLR</text>
    <circle class="d-cell-hi" cx="553" cy="88" r="4.5" />
    <text class="d-text-accent" x="561" y="84">4o SSR</text>
    <circle class="d-cell-hi" cx="500" cy="85" r="4.5" />
    <text class="d-text-accent" x="508" y="100">2f SSR</text>
  </svg>
  <figcaption>O SSR compra realismo distribucional: os dois modelos se movem para a direita em relação às variantes direta e de acompanhamento, mas o 0,80 do Gemini fica abaixo do 0,85 que o resumo afirma, e seu melhor ranking vem da nota de acompanhamento, não do SSR.</figcaption>
</figure>

Remover a demografia é o resultado mais afiado do paper. Sem persona, as distribuições continuam
realistas — KS 0,91 para os dois modelos — enquanto o atingimento desaba para 47,4% no GPT-4o (estímulo
de texto) e 15,5% no Gemini (estímulo de imagem), contra 92% com personas. O modelo a quem não se diz
quem ele é fica positivo sobre tudo e para de discriminar conceitos; uma validação que olhasse só as
marginais chamaria isso de sucesso.

Um LightGBM treinado em demografia e atributos do conceito, com metade das pesquisas fora da amostra,
chega a $\rho = 64.6 \pm 1.0\%$ e KS $0.797 \pm 0.002$ — abaixo do SSR zero-shot nas duas métricas. A
pergunta de relevância inverte a ordem: SSR chega a 82% de atingimento com KS 0,81, FLR a 91% com KS
0,62.

## Limites e modos de falha

O "KS > 0,85" do resumo é verdadeiro para o GPT-4o (0,88) e falso para o Gemini-2.0-flash (0,80 na média
dos conjuntos de âncoras, 0,82 no melhor conjunto). Como o resumo enuncia os números de confiabilidade e
de KS sem nomear um modelo, o leitor vai atribuir os dois ao método, não à sorte de âncoras de um modelo.

Os conjuntos de âncoras foram escritos e depois otimizados para estas 57 pesquisas, o que os autores
dizem com clareza. Isso torna a avaliação parcialmente in-sample para o mapeamento: não há conjunto de
conceitos fora da amostra, e a diferença entre o conjunto médio e o melhor (0,88 versus 0,82 de KS,
90,2 versus 91,9 de atingimento no mesmo modelo) é o tamanho do efeito de conjunto de âncoras.

Estatisticamente, $\rho$ é a razão de duas correlações ruidosas sobre 57 médias de conceito cujos valores
reais variam cerca de 0,1–0,2 de desvio padrão. Não há intervalos de confiança para o atingimento ou o KS
principais; os intervalos que aparecem são erros padrão nas estratificações demográficas e no apêndice do
LightGBM. Duas amostras por prompt, e nenhuma execução repetida reportada. Um ranking também pode parecer bom com a
distribuição errada: nota direta no estímulo de texto tem $\rho = 89.6\%$ com KS 0,36, exatamente a
falha que o paper quer corrigir e um aviso contra reportar só o atingimento.

A evidência é agregada: distribuições por pesquisa e intenção média por conceito, nunca respostas
individuais, então nada aqui diz que um respondente sintético aproxima a pessoa que ele imita. O domínio
é uma categoria de uma empresa em um mercado, e os autores amarram a validade à exposição do LLM a essa
categoria no treino — uma condição que não valerá para uma categoria nova.

Lacunas menores: o custo não é reportado, apesar da alegação de "barato"; a comparação qualitativa
("muito mais rica") é ilustrada com exemplos e sem esquema de codificação; e o mapeamento do SSR força
uma nota Likert a probabilidade zero com $\epsilon=0$, o que é artefato de modelagem, não achado.

## O que isso muda

Elicitação é parte do instrumento. O mesmo modelo, com os mesmos dados e a mesma pergunta, produz KS
0,26 ou 0,88 dependendo apenas de ser solicitado a dar um número ou uma frase; qualquer avaliação de
respondentes sintéticos que fixe um formato de prompt está medindo o formato tanto quanto o modelo.

Valide contra um teto e reporte os dois eixos. Atingimento de correlação contra um teste-reteste
simulado é um alvo melhor que correlação crua, mas precisa andar junto com a similaridade distribucional
— o paper tem configurações que ganham em um e perdem feio no outro, e é por isso que a visão de dois
eixos é o resumo honesto.

Personas são o que carrega o sinal. Sem condicionamento demográfico as marginais continuam certas e o
ranking colapsa para 15–47%; um painel sintético validado só pelo ajuste marginal seria lançado sem
nenhum poder discriminativo.

## Minha leitura

