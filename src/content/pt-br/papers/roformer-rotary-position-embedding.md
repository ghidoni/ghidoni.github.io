---
title: 'RoFormer: Enhanced Transformer with Rotary Position Embedding'
authors:
  [
    'Jianlin Su',
    'Yu Lu',
    'Shengfeng Pan',
    'Ahmed Murtadha',
    'Bo Wen',
    'Yunfeng Liu',
  ]
year: 2021
venue: 'arXiv'
link: 'https://arxiv.org/abs/2104.09864'
kind: preprint
date: 2026-11-17
summary: 'A posição é injetada girando queries e keys, então a atenção depende apenas do deslocamento entre tokens — e não custa nada a mais na inferência.'
status: studied
tags: ['architecture', 'position-encoding']
draft: false
---

A tese é estreita e, em retrospecto, obviamente correta: você não precisa de um embedding de posição aprendido, nem precisa adicionar nada aos embeddings dos tokens. Codifique a posição girando os vetores de query e key, e o escore de atenção passa a ser uma função do deslocamento *relativo* entre duas posições.

É essa a contribuição. A melhoria sobre embeddings absolutos é real, mas modesta; o motivo de o paper importar é que ele transforma a posição de uma tabela de consulta em uma propriedade do cálculo de atenção.

## Método

Para um par de dimensões, a posição $m$ é codificada como uma rotação de ângulo $m\theta$:

$$
R_{\theta, m} =
\begin{pmatrix}
\cos m\theta & -\sin m\theta \\
\sin m\theta & \cos m\theta
\end{pmatrix}
$$

Queries e keys são rotacionadas antes do produto escalar:

$$
q_m = R_{\theta,m} W_q x_m, \qquad k_n = R_{\theta,n} W_k x_n
$$

Como rotações se compõem, o escore se torna

$$
q_m^\top k_n = x_m^\top W_q^\top R_{\theta,\,n-m} W_k x_n
$$

Só $n - m$ sobrevive, então nada no escore depende da posição absoluta. As $d$ dimensões são divididas em $d/2$ pares com frequências:

$$
\theta_i = 10000^{-2(i-1)/d}, \qquad i = 1, \dots, d/2
$$

Pares rápidos codificam a ordem local; pares lentos carregam a posição grosseira. O paper escreve a rotação sobre pares adjacentes $(x_1, x_2), (x_3, x_4), \dots$; muitas implementações posteriores usam a variante split-half, que é equivalente a menos de uma permutação fixa dos pesos.

O custo é essencialmente zero: nenhum parâmetro novo, nenhuma mudança no KV cache, e a rotação é aplicada a $q$ e $k$ por cabeça. Qualquer custo de serving é overhead de implementação, não capacidade do modelo.

## Evidência

As seções empíricas cobrem tradução automática WMT, pré-treinamento estilo BERT, fine-tuning no GLUE, uma variante do Performer e tarefas adicionais em chinês, tudo em máquinas 4×V100; o orçamento de compute além disso não é reportado. O paper relata melhorias sobre suas alternativas em cada cenário.

O que ele não roda é um estudo de scaling. Os tamanhos de modelo são no formato BERT-base, os deltas são estimativas pontuais em vez de execuções repetidas, e não há avaliação em contextos além do comprimento de treino — o regime em que o RoPE se tornaria decisivo depois, e em que o serving com KV cache pesado muda a economia. Então a evidência sustenta "sem regressão, viés indutivo melhor", não "modelo melhor".

Leia como "mesmos escores, viés indutivo melhor, nenhuma capacidade extra", não como "modelo melhor".

## Limites e modos de falha

A propriedade de decaimento de longo prazo é analítica. Ela diz que o produto escalar de dois vetores rotacionados tende a encolher com o deslocamento; não diz que um modelo treinado de fato presta atenção localmente. Trate-a como um prior útil, não como uma medição.

Ela também não entrega um contexto mais longo. Estender um modelo treinado em 4k para 32k exige mudar as frequências — interpolação, scaling NTK-aware, YaRN e companhia — e cada uma é um trade-off diferente entre precisão local e recall de longo alcance. "O RoPE suporta contexto longo" é um ponto de partida para medir, não um resultado.

Há uma armadilha de implementação: a rotação pode ser aplicada a pares adjacentes de dimensões (interleaved) ou à primeira e à segunda metade do vetor (split-half). As duas são equivalentes apenas se os pesos forem permutados de forma consistente. Carregar um checkpoint treinado sob uma convenção em código que assume a outra gera um modelo que roda, treina e tem desempenho silenciosamente pior.

## O que isso muda

- **Posição vira geometria, não tabela.** É por isso que o RoPE se compõe com variantes de atenção linear, enquanto codificações aditivas não, e por que a extensão de contexto virou um problema de escala de frequências em vez de arquitetura.
- **A migração é um risco de correção, não um custo de capacidade.** Nada muda na contagem de parâmetros ou no tamanho do KV cache, então o modo de falha ao adotá-lo é silencioso — um mismatch de layout, não OOM.
- **Contexto longo vira um problema de avaliação.** Comprimento nominal e comprimento efetivo de contexto são quantidades diferentes, e só a segunda importa em produção.

## Minha leitura

O que me convenceu não foi a tabela de benchmarks, mas o formato do argumento: se posição é uma grandeza relativa, codificá-la como um vetor absoluto força a rede a aprender a subtração. O RoPE remove esse fardo, e fazê-lo sem parâmetros extras torna a melhoria quase gratuita. Essa combinação é rara.

O que eu não confio é o salto de "relativo por construção" para "lida com contexto longo". A propriedade de decaimento é uma afirmação sobre o produto escalar, não sobre aquilo para onde o modelo aprendeu a olhar. Para sequências de transações, em que o horizonte útil é definido pelo comportamento do cliente e não pela distância entre tokens, eu esperaria um contexto efetivo mais curto que o nominal — e gostaria de medir isso em vez de assumir.

Na prática: copie a convenção, não o paper. Qualquer que seja o layout de rotação com que o checkpoint base foi treinado, é esse que se deve usar; e esse é um detalhe empírico que o paper não resolve para mim.
