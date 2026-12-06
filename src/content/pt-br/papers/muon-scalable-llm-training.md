---
title: 'Muon is Scalable for LLM Training'
authors:
  [
    'Jingyuan Liu',
    'Jianlin Su',
    'Xingcheng Yao',
    'Zhejun Jiang',
    'Guokun Lai',
    'Yulun Du',
    'Yidao Qin',
    'Weixin Xu',
    'Enzhe Lu',
    'Junjie Yan',
    'Yanru Chen',
    'Huabin Zheng',
    'Yibo Liu',
    'Shaowei Liu',
    'Bohong Yin',
    'Weiran He',
    'Han Zhu',
    'Yuzhi Wang',
    'Jianzhou Wang',
    'Mengnan Dong',
    'Zheng Zhang',
    'Yongsheng Kang',
    'Hao Zhang',
    'Xinran Xu',
    'Yutao Zhang',
    'Yuxin Wu',
    'Xinyu Zhou',
    'Zhilin Yang',
  ]
year: 2025
link: 'https://arxiv.org/abs/2502.16982'
kind: preprint
date: 2026-12-06
summary: 'Adicionar weight decay e uma correção de escala por formato deixa o Muon treinar um MoE de 16B em 5,7T tokens com cerca de metade do compute do AdamW numa lei de escala ajustada.'
status: read
tags: ['training', 'systems']
draft: false
---

O update ortogonalizado do Muon funcionava em modelos pequenos e então parava de ajudar em escala, e o
conserto não é um algoritmo novo. O RMS do update depende do formato da matriz — $1/\sqrt{\max(A,B)}$ —
então um MLP largo recebe updates minúsculos enquanto uma cabeça estreita recebe updates grandes demais,
e o otimizador original não tinha weight decay para impedir que os pesos saíssem do intervalo útil de
bf16. Escalar o update por $\sqrt{\max(A,B)}$ e adicionar decay desacoplado torna o Muon reutilizável com
a própria learning rate do AdamW, e uma lei de escala ajustada o coloca em 52% do compute do AdamW para a
mesma loss.

## Método

O Muon mantém um buffer de momentum, ortogonaliza-o com uma iteração de Newton–Schulz e aplica o
resultado como update. A ortogonalização impede que o peso ande ao longo de poucas direções singulares
dominantes; os coeficientes ($a=3.4445$, $b=-4.7750$, $c=2.0315$) são os originais, e cinco iterações
bastam porque dez compram acurácia que não aparece na loss.

Duas mudanças transformam isso em um otimizador para modelos grandes. A primeira é weight decay
desacoplado, que a implementação original omitia; sem ele, o RMS do peso e da saída de camada cresce
além do intervalo útil de bf16. A segunda é uma escala por matriz. Para uma matriz $[A,B]$ de posto
completo, o update ortogonalizado tem RMS $\sqrt{1/\max(A,B)}$, então o update é multiplicado por
$\sqrt{\max(A,B)}$ e por 0,2 para cair na faixa empírica de 0,2–0,4 de RMS do AdamW:

$$
\mathbf{W}_t = \mathbf{W}_{t-1} - \eta_t\left(0.2\,\mathbf{O}_t\sqrt{\max(A,B)} + \lambda\mathbf{W}_{t-1}\right)
$$

onde $\mathbf{O}_t$ é o momentum ortogonalizado. Com essa escala, a learning rate e o decay ajustados
para o AdamW transferem diretamente, o que torna a receita portátil em vez de um novo problema de
tuning. Parâmetros não matriciais — RMSNorm, embeddings, o LM head — permanecem no AdamW.

<figure class="diagram">
  <svg viewBox="0 0 640 250" role="img" aria-label="Fluxo do momentum do gradiente pela ortogonalização de Newton-Schulz e pelo reescalonamento dependente de formato até o update de peso, com o weight decay entrando no passo final" data-pagefind-ignore>
    <defs>
      <marker id="muon-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="var(--text-mid)" />
      </marker>
      <marker id="muon-arr-accent" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="var(--accent)" />
      </marker>
    </defs>
    <text class="d-text-hi" x="320" y="22" text-anchor="middle">Two small changes to the Muon step</text>
    <rect class="d-box" x="16" y="52" width="130" height="52" rx="6" />
    <text class="d-text-hi" x="81" y="72" text-anchor="middle">momentum</text>
    <text class="d-text-low" x="81" y="89" text-anchor="middle">μ M + ∇L</text>
    <line class="d-line" x1="146" y1="78" x2="170" y2="78" marker-end="url(#muon-arr)" />
    <rect class="d-box" x="176" y="52" width="136" height="52" rx="6" />
    <text class="d-text-hi" x="244" y="72" text-anchor="middle">Newton–Schulz</text>
    <text class="d-text-low" x="244" y="89" text-anchor="middle">5 steps · orthogonal</text>
    <line class="d-line" x1="312" y1="78" x2="336" y2="78" marker-end="url(#muon-arr)" />
    <rect class="d-box-accent" x="342" y="52" width="150" height="52" rx="6" />
    <text class="d-text-accent" x="417" y="72" text-anchor="middle">× 0.2 √max(A,B)</text>
    <text class="d-text-low" x="417" y="89" text-anchor="middle">shape correction</text>
    <line class="d-line" x1="492" y1="78" x2="516" y2="78" marker-end="url(#muon-arr)" />
    <rect class="d-box-accent" x="522" y="52" width="102" height="52" rx="6" />
    <text class="d-text-accent" x="573" y="72" text-anchor="middle">+ λW</text>
    <text class="d-text-low" x="573" y="89" text-anchor="middle">decay</text>
    <text class="d-text-low" x="16" y="140">without it: RMS ∝ 1/√max(A,B), so a [H,4H] MLP update is half the size of a [H,H] update</text>
    <text class="d-text-low" x="16" y="162">with it: Muon's update RMS ≈ 0.2, matching AdamW, so its LR and weight decay transfer unchanged</text>
    <text class="d-text-low" x="16" y="200">non-matrix parameters (RMSNorm, embedding, LM head) stay on AdamW</text>
  </svg>
  <figcaption>A norma de update dependente de formato é o bug de escala escondido: corrigi-la por √max(A,B) e adicionar decay é o que permite uma learning rate funcionar num MLP, numa cabeça KV e num router.</figcaption>
</figure>

O Muon distribuído mantém a partição ZeRO-1 do estado do otimizador e adiciona um gather no DP antes do
passo de Newton–Schulz e um all-gather depois, de modo que cada rank ortogonaliza uma matriz completa e
descarta tudo menos a sua fatia. Guarda um buffer de momentum contra os dois do AdamW, e a comunicação é
estimada em 1–1,25× a do AdamW; a latência ponta a ponta do otimizador é 1–3% de um passe
forward–backward.

O modelo é um MoE no estilo DeepSeek-V3-small: 2,24B ativados e 15,29B totais sem embeddings (3B/16B com
eles), contexto de 8K, 5,7T tokens em três estágios, weight decay 0,1 em todos. O pipeline de dados é
deferido a um relatório companheiro, e horas de GPU não são reportadas.

## Evidência

A ablação de weight decay é um modelo de 800M treinado em 100B tokens, cerca de cinco vezes o ótimo de
compute. O Muon sem decay converge mais rápido no início e depois perde para as duas alternativas
conforme os pesos crescem; com decay termina na loss mais baixa. Uma ablação de update RMS numa
arquitetura deliberadamente desajeitada (um MLP $[H,4H]$ em vez de SwiGLU) mostra a mesma ordem: loss de
validação 2,812 no baseline, 2,789 com normalização do update, 2,789 com learning rate ajustada, com a
variante ajustada escolhida por ser mais barata.

A lei de escala é a principal alegação quantitativa. Cinco modelos densos no estilo Llama, de 399M a
1,5B parâmetros, cada um treinado em contagens de tokens compute-ótimas de 8,9B a 38,9B, com learning
rate e batch do AdamW buscados em grid. Os ajustes são $2.506C^{-0.052}$ para o Muon contra
$2.608C^{-0.054}$ para o AdamW, o que o paper lê como o Muon precisando de 52% dos FLOPs para empatar —
aproximadamente o "2×" do resumo.

O Moonlight é o teste de escala. Em 1,2T tokens, contra um gêmeo AdamW com arquitetura e contagem de
tokens idênticas, o Muon fica à frente na maioria dos benchmarks, mas não em todos: MMLU 60,4 vs 60,2,
MMLU-pro 28,1 vs 26,8, HumanEval 37,2 vs 29,3, MBPP 52,9 vs 49,2, GSM8K 45,0 vs 43,8, MATH 19,8 vs 16,1,
C-Eval 59,9 vs 57,2 — e BBH 43,2 vs 45,3, onde o Muon é pior.

<figure class="diagram">
  <svg viewBox="0 0 640 260" role="img" aria-label="Gráfico de barras divergentes das diferenças de pontuação entre o Moonlight treinado com Muon e seu gêmeo AdamW em 1,2 trilhão de tokens, mostrando ganhos em código e matemática e uma perda em BBH" data-pagefind-ignore>
    <text class="d-text-hi" x="320" y="20" text-anchor="middle">Muon minus its AdamW twin, at 1.2T tokens</text>
    <text class="d-text-low" x="320" y="38" text-anchor="middle">identical architecture, data and token count; selected benchmarks, points of score</text>
    <line class="d-axis" x1="400" y1="52" x2="400" y2="236" />
    <line class="d-grid" x1="220" y1="118" x2="580" y2="118" stroke-dasharray="3 5" />
    <text class="d-text-low" x="400" y="250" text-anchor="middle">0</text>
    <text class="d-text-low" x="310" y="112" text-anchor="middle">−4</text>
    <text class="d-text-low" x="580" y="112" text-anchor="middle">+8</text>
    <rect class="d-box" x="400" y="56" width="4.5" height="10" rx="2" />
    <text class="d-text-low" x="16" y="65">MMLU</text>
    <text class="d-text-low" x="410" y="65">+0.2</text>
    <rect class="d-box" x="400" y="72" width="29.3" height="10" rx="2" />
    <text class="d-text-low" x="16" y="81">MMLU-pro</text>
    <text class="d-text-low" x="438" y="81">+1.3</text>
    <rect class="d-box-alt" x="352.7" y="88" width="47.3" height="10" rx="2" />
    <text class="d-text-low" x="16" y="97">BBH</text>
    <text class="d-text-alt" x="341" y="97" text-anchor="end">−2.1</text>
    <rect class="d-box" x="400" y="104" width="15.8" height="10" rx="2" />
    <text class="d-text-low" x="16" y="113">TriviaQA</text>
    <text class="d-text-low" x="423" y="113">+0.7</text>
    <rect class="d-box-accent" x="400" y="120" width="177.8" height="10" rx="2" />
    <text class="d-text-low" x="16" y="129">HumanEval</text>
    <text class="d-text-accent" x="603" y="129" text-anchor="end">+7.9</text>
    <rect class="d-box" x="400" y="136" width="83.3" height="10" rx="2" />
    <text class="d-text-low" x="16" y="145">MBPP</text>
    <text class="d-text-low" x="498" y="145">+3.7</text>
    <rect class="d-box" x="400" y="152" width="27" height="10" rx="2" />
    <text class="d-text-low" x="16" y="161">GSM8K</text>
    <text class="d-text-low" x="436" y="161">+1.2</text>
    <rect class="d-box" x="400" y="168" width="83.3" height="10" rx="2" />
    <text class="d-text-low" x="16" y="177">MATH</text>
    <text class="d-text-low" x="498" y="177">+3.7</text>
    <rect class="d-box" x="400" y="184" width="60.8" height="10" rx="2" />
    <text class="d-text-low" x="16" y="193">C-Eval</text>
    <text class="d-text-low" x="466" y="193">+2.7</text>
  </svg>
  <figcaption>Tabela 4, Muon contra o gêmeo AdamW: os ganhos se concentram em código e matemática, o MMLU quase não se move, e o BBH vai na direção oposta — um padrão que o paper não discute.</figcaption>
</figure>

Em 5,7T tokens o Moonlight alcança MMLU 70,0, MMLU-pro 42,4, BBH 65,2, HumanEval 48,1, MBPP 63,8,
GSM8K 77,4 e MATH 45,3. Contra o Qwen2.5-3B, treinado em 18T tokens, isso é à frente em MMLU (65,6),
MATH (42,6), HumanEval (42,1) e MBPP (57,1), mas atrás em GSM8K (79,1). Contra o Qwen2.5-7B do apêndice
fica atrás em MMLU, GSM8K, HumanEval e MATH, enquanto vence o Llama3.1-8B e o Gemma2-9B em MATH — a
alegação de Pareto é sobre desempenho por FLOP de treino, não qualidade absoluta.

Dois resultados secundários sustentam o mecanismo. A entropia SVD das matrizes de peso é maior sob o
Muon em todos os checkpoints, para mais de 90% das matrizes, com a maior diferença no router do MoE. E o
supervised fine-tuning mantém a ordem apenas quando os otimizadores de pré-treinamento e SFT coincidem:
Muon→Muon vence AdamW→AdamW em MMLU (55,7 vs 52,0), HumanEval (57,3 vs 53,1) e GSM8K (68,0 vs 64,6),
enquanto o Muon aplicado ao Qwen2.5-7B pré-treinado com AdamW fica no mesmo nível ou pior que o SFT com
Adam (GSM8K 85,8 vs 89,8).

## Limites e modos de falha

A lei de escala para em 1,5B parâmetros densos e 38,9B tokens; o MoE de 16B com 5,7T é uma extrapolação,
e os 52% são um ajuste sobre loss de LM, não um A/B medido na escala final. A comparação compute-ótima é
tão boa quanto a busca em grid do AdamW por trás dela, reportada num apêndice e não no texto principal.

Todo número de treino é uma execução única. Não há seeds, barras de erro ou testes de significância, nem
nas ablações nem nos benchmarks. Isso importa porque vários deltas de manchete são pequenos — MMLU +0,2,
GSM8K +1,2 — e um é negativo (BBH −2,1); o paper reporta o padrão, mas não o testa.

O compute é sub-reportado em relação às alegações: contagens de tokens e parâmetros são dadas, mas horas
de GPU e tamanho do cluster não são, e o eixo de FLOPs nas figuras é derivado do tamanho do modelo e da
contagem de tokens, não medido na execução. O pipeline de dados é deferido a um relatório companheiro, de
modo que filtragem e mistura não podem ser inspecionadas aqui.

A nomenclatura também é frouxa num ponto: o 3B/16B do resumo inclui embeddings, o 2,24B/15,29B das
tabelas os exclui. Os dois são verdadeiros, mas o número maior é o que o leitor vai lembrar.

"Funciona out of the box" precisa de qualificadores que o apêndice fornece: weight decay no gamma do
RMSNorm é chamado de crucial para estabilidade, e o logit máximo de atenção passa de 100 no início do
treino, onde o AdamW é descrito como mais saudável. As alegações distribuídas são estimativas: a memória
cai pela metade porque o Muon guarda um buffer de momentum, não porque a memória total do otimizador cai
pela metade, e a comunicação é um modelo de 1–1,25×, não uma curva medida.

O descompasso de SFT é o não resolvido. A ablação mostra uma assimetria — pesos pré-treinados com AdamW
fazem fine-tuning aceitável com Muon, enquanto fine-tuning com AdamW de pesos treinados com Muon perde
mais — e o paper a nomeia como trabalho futuro em vez de explicá-la.

## O que isso muda

Escalar um otimizador é um problema de geometria do update, não de learning rate. Qualquer otimizador
cujo passo depende do formato do parâmetro precisa normalizar essa dependência antes que seus
hiperparâmetros possam ser comparados ou transferidos; a correção $\sqrt{\max(A,B)}$ do Muon é uma
mudança de duas linhas com efeito grande.

Igualar o update RMS é um caminho barato de adoção. Ao colocar o Muon na faixa 0,2–0,4 do AdamW, o paper
reutiliza uma receita inteira já ajustada em vez de buscar uma nova, e é por isso que um modelo de 16B
pôde ser treinado sem uma campanha de tuning específica do otimizador.

Checkpoints agora carregam geometria específica do otimizador. O descompasso entre pré-treinamento e
fine-tuning significa que a escolha do otimizador não é uma troca livre no fim do treino, e qualquer
time que planeje mudar de otimizador deveria testar a combinação cruzada antes de se comprometer com uma
execução longa.
