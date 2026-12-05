---
title: 'TREASURE: The Visa Payment Foundation Model for High-Volume Transaction Understanding'
authors:
  [
    'Chin-Chia Michael Yeh',
    'Uday Singh Saini',
    'Xin Dai',
    'Xiran Fan',
    'Shubham Jain',
    'Yujie Fan',
    'Jiarui Sun',
    'Junpeng Wang',
    'Menghai Pan',
    'Yingtong Dou',
    'Yuzhong Chen',
    'Vineeth Rakesh',
    'Liang Wang',
    'Yan Zheng',
    'Mahashweta Das',
  ]
year: 2026
venue: 'KDD'
link: 'https://arxiv.org/abs/2511.19693'
kind: paper
date: 2026-11-17
summary: 'Um decoder de 3 camadas e 256 de largura sobre 6B transações da Visa; negativos compartilhados in-batch tornam acessível a predição categórica de 100M vias, com uma razão de detecção de 2,1× alegada.'
status: read
tags: ['transactions', 'architecture', 'training']
draft: false
---

O surpreendente no TREASURE é o quão pequeno ele é. Uma rede de pagamentos com mais de 300B transações anuais treina um decoder causal de 3 camadas e 256 de largura — sem codificações posicionais, com uma janela de 512 transações — e reporta que ele supera modelos de produção de comportamento anômalo em 111%, enquanto seus embeddings elevam um recomendador de merchants em 104%. A contribuição não é a profundidade. É a interface: separar atributos estáticos de dinâmicos e predizer campos categóricos com cardinalidade de até 100M usando um pool compartilhado de negativos in-batch em vez de um softmax completo.

## Método

Uma amostra é o histórico de um cartão: um vetor de atributos estáticos e $t$ vetores dinâmicos, cada um misturando numéricos em escala log com índices categóricos. Dois módulos de entrada idênticos (três camadas cada) os codificam, com pesos compartilhados ao longo dos passos de tempo no caminho dinâmico. A representação estática é colocada primeiro no decoder causal, de modo que toda representação de transação possa atender a ela.

O decoder tem três camadas, quatro cabeças e largura 256, sem codificação posicional — a ordem vem do mascaramento causal, e as lacunas de tempo entram como atributo numérico. Duas cabeças leem cada estado oculto: uma prediz os dezesseis atributos dinâmicos da transação *seguinte*, a outra prediz dois sinais da rede de pagamentos (códigos de resposta, flags de sistema) da transação *atual*. Sinais de rede nunca aparecem como entradas, o que está correto: eles são desfechos.

As saídas numéricas são log-normais, treinadas com log-verossimilhança negativa, com $\mu$ e $\sigma$ ambos preditos. Categóricos de baixa cardinalidade (abaixo de 1.024) usam entropia cruzada. Para o resto, a camada de saída é uma projeção linear específica do atributo seguida de um produto escalar com a matriz de embedding daquele mesmo atributo. A loss é InfoNCE sobre um pool de negativos compartilhado entre todas as amostras e passos de tempo do batch:

$$
\mathcal{L}_{\text{hcat}} = -\log \frac{e^{H_a \cdot E[y]}}{\sum_{i \in I} e^{H_a \cdot E[i]}},
\qquad I = \{y\} \cup \mathcal{N}_{\text{shared}}
$$

O ponto é memória, não modelagem: com 1.024 negativos, os autores mantêm o forward pass abaixo de 3GB e o backward pass abaixo de 6GB, enquanto a amostragem independente estoura a memória acima de 64 negativos por positivo. As losses são agregadas em torno da flag de comportamento anômalo, a tarefa primária. Termos auxiliares entram sem peso quando sua loss desacoplada já está igual ou abaixo da loss da flag, e são reduzidos por $\hat{\mathcal{L}}_{\text{abnormal}} / \hat{\mathcal{L}}_i$ quando ficam atrás:

$$
\mathcal{L} = \mathcal{L}_{\text{abnormal}} + \frac{1}{|\mathbf{L}|} \sum_{\mathcal{L}_i \in \mathbf{L}} \min\left(\mathcal{L}_i,\; \mathcal{L}_i \frac{\hat{\mathcal{L}}_{\text{abnormal}}}{\hat{\mathcal{L}}_i}\right)
$$

O treino usa ~6B transações de 30M cartões, cobrindo de setembro de 2020 a novembro de 2022. Os primeiros 24 meses são treino, o mês 25 validação, o mês 26 teste. AdamW em $10^{-4}$, batch 256, 20 épocas, melhor checkpoint por validação. As sequências são limitadas a 512 transações. A contagem de parâmetros e o compute não são reportados.

## Evidência

A comparação principal é contra modelos de propósito único e agregações alternativas de loss (Tabela 1). O TREASURE alcança RI 2,1171, cerca de 111% acima do sistema implantado; um modelo só de detecção alcança 1,9606. Somar as losses dá 1,8768 e a ponderação igual colapsa para 0,1768 — muito pior que o incumbente. Na predição da próxima transação, o modelo multipropósito também vence em métricas absolutas: sMAPE 0,5786 contra 0,5850 da soma e 0,5893 da ponderação igual, e merchant Prec@1 0,1421 contra 0,1248 do baseline só de merchant, 0,1306 da soma e 0,1235 da ponderação igual.

A comparação de arquitetura (Tabela 2) é consistente: GRU RI 1,3979, LSTM 1,4427, transformer 2,1171, com merchant Prec@1 de 0,1172, 0,1103 e 0,1421. O transformer é melhor em toda medida reportada, embora seja uma execução por arquitetura.

A tabela de amostragem negativa é a que admite uma leitura alternativa (Tabela 3). Com cinco negativos independentes por positivo, merchant Prec@1 é 0,0600, cidade 0,1370, categoria 0,4324, país 0,5607. Com 1.024 negativos compartilhados, esses valores viram 0,1421, 0,1892, 0,4335 e 0,5634. Atributos de baixa cardinalidade quase não se movem, como esperado; o ganho de merchant é de 2,4×.

No estudo de caso de embeddings, um recomendador two-tower é construído para predição do próximo merchant, com uma torre a partir dos embeddings de usuário do TREASURE e outra a partir dos embeddings de merchant, contra embeddings treinados de forma supervisionada na tarefa. O ganho médio reportado é de 104% em HR@K e NDCG@K, mostrado apenas como figura. O scaling também é só figura: o scaling de dados tende a subir, com um ponto extrapolado em um trilhão de transações, o scaling de modelo satura, e ambos rodam em precisão de 16 bits.

<figure class="diagram">
  <svg viewBox="0 0 640 250" role="img" aria-label="Barras agrupadas de Prec@1 por campo categórico para amostragem de negativos independente versus compartilhada" data-pagefind-ignore>
    <text class="d-text-hi" x="320" y="22" text-anchor="middle">Negative pool size decides the high-cardinality heads</text>
    <line class="d-axis" x1="60" y1="210" x2="620" y2="210" />
    <line class="d-grid" x1="60" y1="157" x2="620" y2="157" stroke-dasharray="3 5" />
    <line class="d-grid" x1="60" y1="103" x2="620" y2="103" stroke-dasharray="3 5" />
    <line class="d-grid" x1="60" y1="50" x2="620" y2="50" stroke-dasharray="3 5" />
    <text class="d-text-low" x="52" y="214" text-anchor="end">0</text>
    <text class="d-text-low" x="52" y="161" text-anchor="end">0.2</text>
    <text class="d-text-low" x="52" y="107" text-anchor="end">0.4</text>
    <text class="d-text-low" x="52" y="54" text-anchor="end">0.6</text>
    <rect class="d-box-alt" x="90" y="194" width="30" height="16" rx="2" />
    <rect class="d-box-accent" x="124" y="172" width="30" height="38" rx="2" />
    <rect class="d-box-alt" x="230" y="174" width="30" height="36" rx="2" />
    <rect class="d-box-accent" x="264" y="160" width="30" height="50" rx="2" />
    <rect class="d-box-alt" x="370" y="95" width="30" height="115" rx="2" />
    <rect class="d-box-accent" x="404" y="94" width="30" height="116" rx="2" />
    <rect class="d-box-alt" x="510" y="60" width="30" height="150" rx="2" />
    <rect class="d-box-accent" x="544" y="60" width="30" height="150" rx="2" />
    <text class="d-text" x="130" y="230" text-anchor="middle">merchant</text>
    <text class="d-text" x="270" y="230" text-anchor="middle">city</text>
    <text class="d-text" x="410" y="230" text-anchor="middle">category</text>
    <text class="d-text" x="550" y="230" text-anchor="middle">country</text>
    <rect class="d-box-alt" x="380" y="34" width="12" height="12" rx="2" />
    <text class="d-text-low" x="398" y="45">5 negatives</text>
    <rect class="d-box-accent" x="500" y="34" width="12" height="12" rx="2" />
    <text class="d-text-low" x="518" y="45">1,024 shared</text>
  </svg>
  <figcaption>Cinco negativos independentes bastam para campos de baixa cardinalidade; acurácia de merchant e cidade só chega com o pool compartilhado de 1.024 negativos.</figcaption>
</figure>

## Limites e modos de falha

Quase nada da manchete é verificável. RI é uma razão contra um sistema implantado não nomeado, e a métrica de comportamento anômalo é interna e não divulgada, então o leitor não consegue recuperar um tamanho de efeito, uma taxa-base, nem sequer a direção da comparação se o baseline fosse retreinado. A linha de pesos iguais mostra RI em 0,1768: uma razão tão baixa só é possível porque a métrica é proprietária, e isso não é evidência sobre a qualidade do modelo em nenhum sentido absoluto. A mesma cautela vale para a cifra de 104%, que aparece como 90% na introdução e nunca como HR@K absoluto.

Não há variância em lugar algum: nenhuma seed, nenhuma barra de erro, nenhuma execução repetida, um único mês de teste. Contagem de parâmetros, FLOPs, horas de GPU e latência não são reportados, apesar da alegação de que a inferência é operacionalmente viável em tempo real. A construção dos dados é descrita em uma frase: como as 6B transações foram amostradas dos 30M cartões, o que foi filtrado e como duplicatas ou estornos foram tratados estão todos ausentes. Os nomes dos atributos são omitidos, então os dezesseis campos dinâmicos e os dois sinais de rede não podem ser identificados.

A primeira capacidade alegada — a separação da entrada em estático/dinâmico — nunca é ablacionada. Nem a ausência de codificação posicional, nem a cabeça log-normal, nem o limite de 512, nem os embeddings de saída atados. As três tabelas de ablação do paper variam a agregação de loss, RNN versus transformer e amostragem negativa. A comparação de amostragem negativa também confunde tamanho do pool com compartilhamento: 5 negativos contra 1.024, quando o mecanismo de compartilhamento só se torna necessário no pool maior, de modo que o ganho de merchant é sobretudo "mais negativos", como implica a própria figura de memória dos autores.

O estudo de caso do recomendador não está limpo em relação ao holdout. Seus dados vêm de depois de setembro de 2022, mas o pré-treinamento vai até novembro de 2022, então usuários e merchants do período de teste estavam no fluxo de pré-treinamento; só os pares específicos usuário-merchant são alegados como novos. O baseline supervisionado também é treinado apenas no split do estudo de caso, o que é um descasamento de dados e de compute, não só uma comparação de representação. E, apesar da redação do abstract, o modelo não está em produção: o texto diz que os resultados offline são um marco no caminho para o deployment completo.

Escopo: uma rede de pagamentos, cartões em vez de clientes, nenhuma modelagem de grafo ou entre cartões (deixada para trabalho futuro), nenhum código ou peso divulgado.

## O que isso muda

Predizer um categórico de 100M vias é um problema de recuperação, não um problema de softmax. Uma projeção específica do atributo mais uma matriz de embedding atada, com negativos compartilhados por todo o batch, transforma uma camada de saída intratável em um backward pass de 6GB; essa receita se transfere para qualquer campo de alta cardinalidade.

Losses auxiliares devem ser escaladas em relação à tarefa primária, não somadas. A regra aqui — uma razão desacoplada que só reduz o peso de tarefas atrasadas — é uma linha de código e venceu tanto a soma quanto a ponderação igual em toda métrica reportada, incluindo um colapso para 0,18 com pesos iguais.

O reporte apenas de razões é o gargalo. Os números mais úteis deste paper são os absolutos — merchant Prec@1 de 0,06 contra 0,14 —, porque outro time pode se comparar a eles. Uma razão de 2,1× contra um incumbente invisível, sem variância de seed, não pode ser usada para agir nem contestada.

## Minha leitura
