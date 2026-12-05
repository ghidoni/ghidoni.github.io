---
title: 'FATA-Trans: Field And Time-Aware Transformer for Sequential Tabular Data'
authors:
  [
    'Dongyu Zhang',
    'Liang Wang',
    'Xin Dai',
    'Shubham Jain',
    'Junpeng Wang',
    'Yujie Fan',
    'Chin-Chia Michael Yeh',
    'Yan Zheng',
    'Zhongfang Zhuang',
    'Wei Zhang',
  ]
year: 2023
venue: 'CIKM'
link: 'https://arxiv.org/abs/2310.13818'
kind: paper
date: 2026-11-28
summary: 'Move os campos estáticos para fora do encoder por registro e mistura ordem com tempo decorrido no embedding de posição; vence três benchmarks por margens pequenas, sem barras de erro.'
status: read
tags: ['architecture', 'position-encoding', 'transactions']
draft: false
---

Modelos no estilo TabBERT pagam pelos campos estáticos duas vezes: replicam um tipo de cartão ou emissor
que não muda em cada linha, e depois deixam o pré-treinamento de linguagem mascarada copiar um token
estático mascarado das linhas vizinhas em vez de aprender com o comportamento. O FATA-Trans corrige ambos
ao codificar os campos estáticos uma vez, em um transformer separado, e acrescentar um único token
estático ao início da sequência. Ele também transforma o embedding de posição em uma mistura aprendível do
índice da linha com o tempo decorrido. Os ganhos são reais, mas pequenos: 0,0007 de AUC no conjunto
sintético de transações, 0,009 em Amazon Movies, 0,011 em Electronics, sem seeds nem intervalos de
confiança.

## Método

Uma janela são dez registros consecutivos, $X = [x_0, \dots, x_{l-1}]$, cada um contendo $n_s$ campos
estáticos e $n_d$ dinâmicos. Os valores estáticos são constantes dentro da janela; $t_i$ é o tempo
decorrido desde o primeiro registro.

Dois transformers de campo rodam no primeiro nível. O transformer estático codifica $[u^{s,0}, \dots]$
uma vez por janela, produzindo $TE_S$; o transformer dinâmico roda por registro e produz $TE_{D,i}$. Ambos
tokenizam valores brutos em vocabulários por campo, quantizando os numéricos como o TabBERT faz, e ambos
são treinados com 15% de mascaramento aleatório.

O segundo nível, FATA-BERT, é uma pilha BERT-base sobre $l+1$ entradas. Cada entrada é a soma de um
embedding de registro, um embedding de tipo de campo (estático versus dinâmico, aprendido) e um embedding
de posição ciente do tempo. A posição é um escalar que mistura ordem e tempo antes da senoide:

$$
\mathrm{TPos}(i) = w_p\, i + w_t\, t_i + b, \qquad
p_{(i,j)} = \sin\!\left(\frac{\mathrm{TPos}(i)}{10000^{2j/d}}\right) \ \text{ou} \ \cos(\cdot)
$$

com $w_p$, $w_t$ e $b$ treinados. Campos estáticos usam a posição zero. A entropia cruzada de token
mascarado é calculada apenas nas posições mascaradas, sobre o token estático mais cada token dinâmico.

A jusante, um head linear lê os embeddings de sequência concatenados. O pré-treinamento é de três épocas
com as configurações do TabBERT, em uma A100; os tempos reportados são 2d12h contra 3d11h para o corpus
sintético de transações, 6h33m contra 11h para Amazon Movies e 1d3h contra 2d13h para Electronics.
Largura, profundidade e contagem de parâmetros do modelo não são reportadas, e a taxa de aprendizado do
pré-treinamento é descrita apenas como a do TabBERT.

## Evidência

Três avaliações: um conjunto sintético de transações de cartão de crédito (24,4M de transações, 2.000
usuários, 6.139 cartões, 1991–2020, com split temporal em 2018) com um rótulo de anomalia; e Amazon 5-core
Movies and TV (3,41M de avaliações) e Electronics (6,74M de avaliações), onde a tarefa é prever se a última
avaliação em uma janela de dez avaliações é alta ou baixa. As janelas são de dez registros com stride 5 no
treino e 1 no teste. Os negativos são subamostrados para 20:1 na tarefa de transações.

Contra LightGBM, uma GRU de uma camada com 256 unidades e o TabBERT, o FATA-Trans vence todas as células da
Tabela 1. O conjunto sintético fica em 0,9992 contra 0,9985 do TabBERT, 0,9866 da GRU e 0,9624 do
LightGBM. Amazon Movies fica em 0,8057 contra 0,7964, 0,7634 e 0,7593; Electronics 0,7206 contra 0,7098,
0,7040 e 0,6962. O TabBERT recebeu o intervalo de tempo como campo dinâmico, para que a comparação isole a
arquitetura em vez do acesso ao tempo.

A ablação (Tabela 3) é onde o paper mais informa. Remover o embedding de posição ciente do tempo custa
0,0010, 0,0021 e 0,0098 nos três conjuntos de dados; remover o desenho de campos estáticos custa 0,0026,
0,0019 e 0,0032. Remover o pré-treinamento custa 0,0022 no sintético, 0,0238 em Movies e 0,0134 em
Electronics. Em Movies e Electronics, em outras palavras, desligar o pré-treinamento custa mais do que toda
a mudança arquitetural traz, e a diferença para o TabBERT é menor que o efeito do pré-treinamento.

<figure class="diagram">
  <svg viewBox="0 0 640 260" role="img" aria-label="Barras agrupadas de horas de pré-treinamento em uma A100 para TabBERT e FATA-Trans em três conjuntos" data-pagefind-ignore>
    <text class="d-text-hi" x="320" y="22" text-anchor="middle">Pretraining time on one A100</text>
    <line class="d-axis" x1="80" y1="200" x2="600" y2="200" />
    <line class="d-grid" x1="80" y1="150" x2="600" y2="150" stroke-dasharray="3 5" />
    <line class="d-grid" x1="80" y1="100" x2="600" y2="100" stroke-dasharray="3 5" />
    <line class="d-grid" x1="80" y1="50" x2="600" y2="50" stroke-dasharray="3 5" />
    <text class="d-text-low" x="72" y="204" text-anchor="end">0</text>
    <text class="d-text-low" x="72" y="154" text-anchor="end">30h</text>
    <text class="d-text-low" x="72" y="104" text-anchor="end">60h</text>
    <text class="d-text-low" x="72" y="54" text-anchor="end">90h</text>
    <rect class="d-box-alt" x="90" y="62" width="36" height="138" rx="3" />
    <rect class="d-box-accent" x="130" y="100" width="36" height="100" rx="3" />
    <rect class="d-box-alt" x="270" y="182" width="36" height="18" rx="3" />
    <rect class="d-box-accent" x="310" y="189" width="36" height="11" rx="3" />
    <rect class="d-box-alt" x="450" y="98" width="36" height="102" rx="3" />
    <rect class="d-box-accent" x="490" y="155" width="36" height="45" rx="3" />
    <text class="d-text" x="128" y="230" text-anchor="middle">synthetic</text>
    <text class="d-text" x="308" y="230" text-anchor="middle">movies</text>
    <text class="d-text" x="488" y="230" text-anchor="middle">electronics</text>
    <rect class="d-box-alt" x="300" y="34" width="12" height="12" rx="2" />
    <text class="d-text-low" x="318" y="45">TabBERT</text>
    <rect class="d-box-accent" x="400" y="34" width="12" height="12" rx="2" />
    <text class="d-text-low" x="418" y="45">FATA-Trans</text>
  </svg>
  <figcaption>Remover os campos estáticos replicados corta o tempo de pré-treinamento entre 28% e 56% nos três conjuntos, o efeito medido mais claro do paper.</figcaption>
</figure>

## Limites e modos de falha

Todo número é de uma única execução. Não há seeds, nem desvios-padrão, nem intervalos de confiança, nem
testes de significância, e as diferenças alegadas são de 0,001–0,011 de AUC. O conjunto sintético está em
um teto que todas as variantes de transformer alcançam (0,9966 ou melhor, incluindo a ablação sem
pré-treinamento), então ele não consegue discriminar entre desenhos de forma alguma; é reportado como o
resultado de detecção de anomalias porque essa é a tarefa motivadora, não porque seja informativo.

AUC é a única métrica, em uma tarefa cujos positivos foram subamostrados 20:1. Para detecção de anomalias,
a grandeza que importa é a precisão em um ponto de operação, e PR-AUC não é reportada, então o leitor não
consegue dizer o que o 0,9992 significa em alertas revisados.

A ablação de campos estáticos muda três coisas de uma vez — remove o transformer estático, remove o
embedding de tipo de campo e volta a replicar os campos — então não consegue atribuir o ganho ao embedding
que o paper defende. A ablação de tempo mantém o intervalo como campo dinâmico, então mede o esquema de
codificação em vez da informação, como os autores dizem.

A codificação de posição em si tem uma falha de desenho que o paper não discute. Um único escalar
$w_p i + w_t t_i + b$ não é injetivo: dois registros podem compartilhar uma posição diferindo tanto na
ordem quanto no tempo decorrido, então uma rajada densa e um trecho esparso com a mesma mistura se tornam
indistinguíveis. Como $t_i$ é cumulativo desde o início da janela e, portanto, fortemente correlacionado
com $i$, isso raramente deve ser um problema, mas é uma linha de código evitá-lo, mantendo ordem e tempo
como termos aditivos separados.

A avaliação na Amazon também é mais frágil do que parece. As notas estão na sequência de entrada, e as
features estáticas são agregados do mesmo histórico de notas — nota média, fatia de notas baixas, fatia de
notas altas — então a tarefa é em grande parte uma continuação das notas anteriores do próprio usuário, o
que é legítimo mas favorece todos os modelos. As janelas são de dez registros, então nada aqui testa o
comportamento temporal de longo alcance em que a motivação se apoia. Dois dos três benchmarks são o mesmo
corpus em categorias diferentes, o que torna "três conjuntos de dados" um exagero.

As baselines são poucas. O LightGBM mantém os padrões exceto pela taxa de aprendizado e o número de
rodadas, e não há nenhum concorrente moderno de tabular sequencial além do TabBERT. Parâmetros, FLOPs e
configurações de pré-treinamento do FATA-Trans não são reportados, então a comparação de tempo de treino
(que é plausível — remover tokens estáticos replicados deveria ajudar) não pode ser separada do tamanho do
modelo. O código é liberado; os conjuntos de dados são públicos.

## O que isso muda

Elevar campos invariantes para fora do encoder por registro é o padrão correto para logs de eventos. Isso
encolhe a sequência, remove um atalho de MLM em que um token estático mascarado é copiado das linhas
adjacentes, e deixa um token carregar o contexto da conta. Essa parte do desenho é independente de
qualquer resultado deste paper.

Não colapse ordem e tempo em uma única posição escalar. Uma mistura linear aprendível é barata e pode
aprender a ignorar o tempo, mas admite colisões; duas codificações aditivas ou uma posição rotativa 2-D as
evitam pelo mesmo custo. Quem tomar isso emprestado deveria separar o termo.

Benchmarks perto de um teto não medem nada, e detecção de anomalias precisa de métricas que considerem a
precisão. Um ganho de 0,9985 para 0,9992 em dados sintéticos, com execuções únicas e sem PR-AUC, não é
evidência que deva mudar o padrão de um praticante.

## Minha leitura
