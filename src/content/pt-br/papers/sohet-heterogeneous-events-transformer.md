---
title: 'SOHET: Sequence Of Heterogeneous Events Transformer with Self-Supervised Pre-Training'
authors: ['Kees Jan de Vries', 'Mustafa Radha', 'Mathijs de Jong']
year: 2026
venue: 'arXiv'
link: 'https://arxiv.org/abs/2606.21356'
kind: preprint
date: 2026-11-17
summary: 'Encoders tabulares por tipo de evento alimentando um único modelo de sequência; supera baselines heterogêneas causais em 5,8% de AP, mas com 7× os parâmetros delas e sem ablação arquitetural.'
status: read
tags: ['transactions', 'architecture', 'training']
draft: false
---

A arquitetura é a óbvia, e é por isso que a pergunta real do paper é se ela compensa. O SOHET codifica
cada evento com um encoder tabular específico do seu tipo, adiciona embeddings de tempo e de tipo, e roda
um único modelo de sequência sobre o resultado — bidirecional para classificação de sessão, causal para
escoragem de fraude por evento. Em uma tarefa de fraude do Booking.com com 17 tipos de evento, ele alcança
0,452 de AP supervisionado e 0,464 após pré-treinamento, contra 0,427 da baseline mais forte. O apêndice é
onde a comparação fica interessante: o SOHET tem 79M de parâmetros, e as baselines contra as quais ele é
comparado têm 5–11M.

## Método

Um evento é um timestamp $\tau_t$, um tipo $s_t$ e um vetor de features cujo esquema depende do tipo. Cada
evento se torna a soma de três codificações:

$$
\mathbf{h}_t = \mathbf{h}^{\text{time}}_t + \mathbf{h}^{\text{type}}_t + \mathbf{h}^{\text{features}}_t
$$

O tempo entra duas vezes — relativo ao evento anterior e cumulativo desde o início da sequência — como
embeddings lineares por partes concatenados, com 14 bins cujas bordas vão de um segundo a 520 semanas.
A codificação de features usa um FT-Transformer por tipo de evento, e o token `[CLS]` dele é o que mapeia
esquemas heterogêneos para um espaço compartilhado. Um único modelo de sequência então roda sobre as
codificações: um encoder ModernBERT quando a sequência inteira está disponível, um decoder ModernBERT
causal quando as previsões precisam ser atualizadas evento a evento.

O cenário de fraude é o causal. A largura oculta é 320, com quatro blocos FT-Transformer e quatro camadas
ModernBERT, 16 cabeças cada, 79M de parâmetros treináveis, sequências limitadas a 1.024 eventos, batch 128,
AdamW a $10^{-4}$ com schedule constante, early stopping após 20 épocas. Compute, tamanho do corpus e
contagens de eventos não são reportados.

Três objetivos de pré-treinamento, somados com pesos iguais, todos prevendo para frente a partir de
$\mathbf{h}'_t$: o próximo tipo de evento sobre $|\mathcal{S}|+1$ classes (a classe extra é fim de
sequência); o próximo delta de tempo, regredido em log de dias tanto para intervalos relativos quanto
cumulativos; e um objetivo contrastivo sobre a codificação tabular *latente* do próximo evento em vez de
seus campos brutos. Um head de projeção de uma camada mapeia o estado atual para uma query, e os positivos
são as codificações de features dos próximos $M=10$ eventos:

$$
\mathrm{sim}_{t,k} = \frac{\mathrm{Proj}(\mathbf{h}'_t)^\top \mathbf{h}^{\text{features}}_{t+k}}{\|\mathrm{Proj}(\mathbf{h}'_t)\|\,\|\mathbf{h}^{\text{features}}_{t+k}\|}
$$

As similaridades são escaladas por uma log-temperatura aprendida, passadas por softmax e treinadas com
entropia cruzada mirando $k=1$. Essa é a peça emprestada do JEPA, com negativos contrastivos substituindo a
arquitetura assimétrica que normalmente evita o colapso.

## Evidência

O conjunto de dados de fraude é um ano de linhas do tempo de fornecedores de acomodação, dividido por
tempo, com a porção de treino dividida 80/20 em treino e validação. Cinco seeds são reportadas, com
desvios-padrão na tabela principal. O SOHET pontua 0,452 ± 0,005 de AP supervisionado; FlexTPP 0,414 ±
0,008, NAPPT 0,427 ± 0,003, CIPPT 0,406 ± 0,004. Com pré-treinamento e fine-tuning, o SOHET chega a 0,464 ±
0,007, um ganho relativo de 2,6%, e ao AP de validação máximo 2,4× mais cedo. O FlexTPP pré-treinado chega
a 0,440.

A Tabela 1 parece uma vitória limpa, e com cinco seeds a ordenação não é ruído. Os orçamentos, porém, não
são comparáveis. SOHET: 79M de parâmetros, batch 128, taxa de aprendizado $10^{-4}$. FlexTPP: 11M, batch
32, $3\times10^{-5}$ selecionada por busca em grade. NAPPT: 10M, batch 32. CIPPT: 5M, batch 32 e quatro
blocos contra oito de todos os outros, o que os autores chamam de limitação conhecida. Profundidade e
largura foram pareadas; a capacidade não.

Dois detalhes na mesma tabela jogam contra a narrativa. O pré-treinamento rende 2,6% ao SOHET mas 6,3% ao
FlexTPP, então a vantagem da arquitetura não está obviamente no pré-treinamento. E o texto diz que o
pré-treinamento degrada tanto o NAPPT quanto o CIPPT, enquanto a tabela mostra o CIPPT melhorando de 0,406
para 0,414; o NAPPT é o único modelo que de fato cai (0,427 para 0,417). A causa declarada é divergência da
norma do gradiente nas perdas generativas, o que é uma falha de ajuste em uma baseline, não uma propriedade
do método.

O benchmark EBES sustenta uma alegação mais estreita. O SOHET iguala ou supera o melhor publicado em 6 de 8
conjuntos de dados, mas cinco desses seis são empates dentro de 0,005: Taobao +0,002, BPI17 +0,005, Retail
+0,002, Age 0,000, ElectricDevices +0,003. O resultado real é Pendulum, +0,061 absoluto (0,838 contra
0,777) — um conjunto de dados em que os autores do EBES acharam que o tempo mais importava, consistente com
as duas codificações de tempo. A perda clara é PhysioNet2012, 0,818 contra 0,846. Os números das baselines
foram reaproveitados do paper do EBES sem variância, enquanto o SOHET teve 50 trials de Optuna por conjunto
de dados e cinco seeds; 15% do treino foi separado para tuning.

<figure class="diagram">
  <svg viewBox="0 0 640 240" role="img" aria-label="Barras horizontais de contagem de parâmetros do SOHET e de seus três baselines com AP supervisionado entre parênteses" data-pagefind-ignore>
    <text class="d-text-hi" x="320" y="22" text-anchor="middle">Parameters, with supervised AP in parentheses</text>
    <line class="d-axis" x1="200" y1="40" x2="200" y2="206" />
    <line class="d-grid" x1="200" y1="70" x2="590" y2="70" stroke-dasharray="3 5" />
    <line class="d-grid" x1="200" y1="110" x2="590" y2="110" stroke-dasharray="3 5" />
    <line class="d-grid" x1="200" y1="150" x2="590" y2="150" stroke-dasharray="3 5" />
    <line class="d-grid" x1="200" y1="190" x2="590" y2="190" stroke-dasharray="3 5" />
    <rect class="d-box-accent" x="200" y="50" width="375" height="20" rx="3" />
    <text class="d-text-accent" x="583" y="65">79M</text>
    <rect class="d-box" x="200" y="90" width="52" height="20" rx="3" />
    <text class="d-text" x="260" y="105">11M</text>
    <rect class="d-box" x="200" y="130" width="48" height="20" rx="3" />
    <text class="d-text" x="256" y="145">10M</text>
    <rect class="d-box" x="200" y="170" width="24" height="20" rx="3" />
    <text class="d-text" x="232" y="185">5M</text>
    <text class="d-text-hi" x="16" y="65">SOHET (.452)</text>
    <text class="d-text-low" x="16" y="105">FlexTPP (.414)</text>
    <text class="d-text-low" x="16" y="145">NAPPT (.427)</text>
    <text class="d-text-low" x="16" y="185">CIPPT (.406)</text>
    <text class="d-text-low" x="320" y="228" text-anchor="middle">7× the parameters of the strongest baseline, and a 5.8% AP lead</text>
  </svg>
  <figcaption>O vencedor carrega 7× os parâmetros do baseline mais próximo e 16× do menor, e nenhuma ablação separa a arquitetura da capacidade.</figcaption>
</figure>

## Limites e modos de falha

Os autores dizem isso sem rodeios: nenhum estudo de ablação. Os encoders específicos por tipo de evento, a
codificação dupla de tempo, o embedding de tipo e o objetivo contrastivo nunca são isolados, então os 5,8%
sobre o NAPPT podem ser qualquer um deles, ou a contagem de parâmetros. Dada a diferença de capacidade de
7×, a hipótese padrão deveria ser a capacidade até que uma ablação diga o contrário — o próprio argumento
do paper para encoders específicos por evento se apoia em "mais expressivo", que é justamente o que precisa
ser testado.

O tamanho do conjunto de dados falta onde mais importa. Não há contagem de sequências, fornecedores, eventos
ou positivos de fraude, e o AP depende da taxa de positivos: 0,452 pode ser forte ou medíocre. A definição
do rótulo e o horizonte de previsão também são vagos — "sequências com transações rotuladas" — então a
configuração causal não pode ser reproduzida nem em linhas gerais. Nenhuma contagem de GPUs, nenhuma hora
de treino, nenhum código ou pesos.

A generalização não é testada na direção que importaria: a alegação causal heterogênea se apoia em um único
conjunto de dados proprietário, e os autores dizem que um benchmark heterogêneo público é trabalho futuro.
As tarefas do EBES são homogêneas e bidirecionais, então validam o modelo de sequência e a codificação de
tempo, não os encoders por tipo que são a contribuição principal do paper. MIMIC-III e MBD foram excluídos
do EBES por razões de acesso e compute, o que remove os dois conjuntos de dados mais próximos do cenário.

A receita de pré-treinamento tem sua própria fragilidade. Objetivos mascarados e generativos divergiram em
duas baselines nesta escala, o ganho do próprio SOHET é pequeno em relação ao do FlexTPP, e o termo
contrastivo precisa de um head de projeção, uma temperatura e $M$ positivos, nenhum dos quais é
ablacionado. A "convergência 2,4× mais rápida" reportada é medida a partir do histórico de AP de validação,
sem curva nem definição do que conta como convergência.

## O que isso muda

Modelos de eventos heterogêneos precisam de baselines com capacidade pareada. Igualar largura e profundidade
não é igualar compute, e encoders por tipo são exatamente o tipo de módulo que esconde parâmetros. Reporte
contagens de parâmetros na tabela principal, não no apêndice, e treine as baselines com o mesmo batch size e
taxa de aprendizado.

Prever a codificação latente do próximo evento, e não seus campos, é um terceiro objetivo útil quando um
esquema tem dezenas de campos heterogêneos e a reconstrução em nível de campo é instável. O enquadramento
JEPA mais negativos contrastivos sobre eventos futuros é a versão mais barata disso que vi, e vale a pena
tentar antes de um head generativo.

Tabelas de benchmark deveriam parar de contar empates como vitórias. "Iguala ou supera em 6 de 8" cobre
cinco diferenças abaixo de 0,005; a frase honesta é uma vitória clara, uma perda clara, seis empates. Isso
ainda é um bom resultado para uma única arquitetura em domínios diferentes.

## Minha leitura
