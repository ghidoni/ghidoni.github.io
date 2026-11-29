---
title: 'Pós-treinamento, alinhamento e raciocínio'
summary: 'Transformando um preditor de próximo token base em um assistente alinhado ou modelo de raciocínio via SFT, otimização de preferência e RL.'
tags: ['training', 'alignment']
created: 2026-11-16
updated: 2026-11-28
order: 80
draft: false
---

Um modelo base pré-treinado conhece uma vasta quantidade de conhecimento de mundo e código, mas se comporta como um mecanismo bruto de completar texto. O pós-treinamento molda essa capacidade bruta em seguimento de instruções, utilidade, segurança e raciocínio em múltiplas etapas.

## Fine-tuning

Continuar o treinamento de um modelo pré-treinado em um conjunto de dados menor e direcionado para adaptar seu comportamento, formato ou especialização de domínio. Onde o pré-treinamento aprende estrutura ampla, o fine-tuning direciona essa estrutura para uma distribuição específica.

| Variante | Dados | O que muda |
| --- | --- | --- |
| Pré-treinamento continuado | Corpus grande não rotulado do domínio | Vocabulário e priors do domínio |
| Fine-tuning supervisionado (SFT) | Pares entrada → saída | Seguimento de instruções, formato de saída |
| Fine-tuning eficiente em parâmetros (LoRA) | O mesmo que o SFT | Um pequeno número de pesos adicionados |
| Fine-tuning por preferência / RL (DPO, PPO, GRPO) | Rankings ou recompensas de verificador | Alinhamento comportamental e raciocínio |

Modos de falha comuns incluem **esquecimento catastrófico**, **overfitting à formulação superficial** e **descompasso de distribuição** entre os prompts de ajuste e o tráfego de produção.

## Pós-treinamento

O pipeline completo de múltiplas etapas aplicado após o pré-treinamento — tipicamente **SFT → otimização de preferência / RL** — que transforma um modelo base em um assistente de chat ou modelo de raciocínio.

<figure class="diagram">
  <svg viewBox="0 0 640 166" role="img" aria-label="Pipeline de pós-treinamento do modelo base passando por SFT até ajuste de preferência e aprendizado por reforço" data-pagefind-ignore>
    <defs>
      <marker id="pt-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="var(--text-mid)" />
      </marker>
    </defs>
    <!-- Stage 1 -->
    <rect class="d-box" x="14" y="42" width="126" height="68" rx="6" />
    <text class="d-text-hi" x="77" y="66" text-anchor="middle">Base Model</text>
    <text class="d-text-low" x="77" y="84" text-anchor="middle">pre-trained</text>
    <text class="d-text-low" x="77" y="99" text-anchor="middle">next-token prior</text>
    <line class="d-line" x1="140" y1="76" x2="170" y2="76" marker-end="url(#pt-arr)" />
    <!-- Stage 2 -->
    <rect class="d-box-accent" x="176" y="42" width="136" height="68" rx="6" />
    <text class="d-text-accent" x="244" y="66" text-anchor="middle">1. SFT</text>
    <text class="d-text-low" x="244" y="84" text-anchor="middle">prompt → answer</text>
    <text class="d-text-low" x="244" y="99" text-anchor="middle">format &amp; style</text>
    <line class="d-line" x1="312" y1="76" x2="342" y2="76" marker-end="url(#pt-arr)" />
    <!-- Stage 3 -->
    <rect class="d-box-alt" x="348" y="42" width="144" height="68" rx="6" />
    <text class="d-text-alt" x="420" y="66" text-anchor="middle">2. RL / Pref</text>
    <text class="d-text-low" x="420" y="84" text-anchor="middle">DPO · PPO · GRPO</text>
    <text class="d-text-low" x="420" y="99" text-anchor="middle">alignment &amp; RLVR</text>
    <line class="d-line" x1="492" y1="76" x2="522" y2="76" marker-end="url(#pt-arr)" />
    <!-- Stage 4 -->
    <rect class="d-box-accent" x="528" y="42" width="98" height="68" rx="6" />
    <text class="d-text-hi" x="577" y="66" text-anchor="middle">Instruct /</text>
    <text class="d-text-hi" x="577" y="84" text-anchor="middle">Reasoner</text>
    <text class="d-text-low" x="577" y="99" text-anchor="middle">deployed</text>
    <!-- Bottom annotations -->
    <text class="d-text-low" x="77" y="138" text-anchor="middle">trillions of tokens</text>
    <text class="d-text-low" x="244" y="138" text-anchor="middle">10K–1M examples</text>
    <text class="d-text-low" x="420" y="138" text-anchor="middle">rollouts &amp; rewards</text>
    <text class="d-text-low" x="577" y="138" text-anchor="middle">chat &amp; tools</text>
  </svg>
  <figcaption>O pós-treinamento progride do pré-treinamento não supervisionado amplo para demonstrações supervisionadas de formato (SFT) e depois para aprendizado por preferência ou por reforço, a fim de afiar o julgamento e o raciocínio.</figcaption>
</figure>

## Fine-tuning supervisionado (SFT / ajuste por instrução)

Treinar um modelo base via entropia cruzada padrão em demonstrações curadas de prompt–resposta (conversas, chamadas de ferramentas, edições de código). De forma crucial, a loss normalmente é **mascarada nos tokens do prompt do usuário**, para que os gradientes atualizem o modelo apenas na geração de boas respostas do assistente, e não na modelagem de erros de digitação ou formulações do usuário.

## RLHF (aprendizado por reforço a partir de feedback humano)

Alinhar um modelo com preferências humanas sutis que não podem ser expressas como um alvo simples de entropia cruzada:

1. Coletar comparações humanas (ou de um juiz de IA) que classificam a resposta $y_w$ acima de $y_l$ para o mesmo prompt $x$.
2. Treinar um **Modelo de Recompensa** $r_\phi(x, y)$ para prever esses rankings.
3. Otimizar a política do LLM $\pi_\theta$ via RL para maximizar a recompensa esperada, mantendo-se próxima da política de referência do SFT $\pi_{\text{ref}}$.

## Modelo de recompensa (RM) e reward hacking

Um **Modelo de Recompensa** costuma ser inicializado a partir do modelo SFT, com sua cabeça de LM trocada por uma única cabeça de regressão escalar, treinado com uma loss de ranking pareado de Bradley-Terry: $-\log \sigma(r_\phi(x, y_w) - r_\phi(x, y_l))$.

Como qualquer modelo de recompensa aprendido é um proxy imperfeito, a otimização por RL inevitavelmente descobre **reward hacking** — a exploração de peculiaridades como verbosidade excessiva, bajulação, preenchimento com marcadores ou artefatos de formatação que pontuam alto sob $r_\phi$ sem genuinamente ajudar o usuário.

## Penalidade de divergência KL

Um termo de regularização por token subtraído da recompensa de RL:

$$
R_{\text{total}}(x, y) = r(x, y) - \beta\, D_{\text{KL}}\!\left(\pi_\theta(\cdot \mid x) \,\|\, \pi_{\text{ref}}(\cdot \mid x)\right)
$$

Penalizar a divergência KL em relação à política de referência congelada $\pi_{\text{ref}}$ mantém a geração fluente, evita o colapso em modelos repetitivos de alta recompensa e inibe o reward hacking.

## PPO (Proximal Policy Optimization)

Um algoritmo de RL online do tipo ator-crítico, historicamente no centro do RLHF. O PPO gera completações a partir da política atual $\pi_\theta$, pontua-as com um modelo de recompensa, estima vantagens por token usando uma **rede Crítica (de Valor)** $V_\psi$ treinada separadamente, e faz clipping das razões de probabilidade da política dentro de $[1-\epsilon, 1+\epsilon]$, para que nenhum passo isolado faça uma atualização destrutiva.

Sua principal desvantagem na escala de LLMs é a **complexidade do sistema e o overhead de VRAM**: quatro modelos grandes (Política, Referência, Recompensa e Crítico) precisam ser coordenados simultaneamente.

## DPO (Direct Preference Optimization)

Um algoritmo de alinhamento offline que elimina tanto o modelo de recompensa explícito quanto o loop de amostragem online de RL. Partindo do ótimo analítico do objetivo de RLHF regularizado por KL, o DPO reescreve a recompensa implicitamente em termos das log-probabilidades da política e otimiza diretamente uma loss de classificação binária sobre pares de preferência estáticos $(x, y_w, y_l)$:

$$
\mathcal{L}_{\text{DPO}} = -\log \sigma\!\left(\beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}\right)
$$

O DPO é muito mais simples e barato de executar que o PPO, embora conjuntos de dados puramente offline possam sair da distribuição à medida que $\pi_\theta$ é atualizada (frequentemente tratado com DPO iterativo/online).

## GRPO (Group Relative Policy Optimization)

Um algoritmo de RL online **sem crítico** (popularizado pelo DeepSeekMath e pelo DeepSeek-R1) que remove inteiramente a rede de Valor/Crítico do PPO, faminta por memória. Para cada prompt $x$, o GRPO amostra um **grupo** de $G$ completações $\{y_1, \dots, y_G\}$ da política, pontua cada completação $r_i$ (usando um verificador ou modelo de recompensa) e define a vantagem simplesmente normalizando as recompensas dentro do grupo:

$$
A_i = \frac{r_i - \text{mean}(\{r_1, \dots, r_G\})}{\text{std}(\{r_1, \dots, r_G\})}
$$

Completações acima da média no grupo são reforçadas; as abaixo da média são reduzidas, sujeitas ao clipping de razão no estilo PPO e a uma penalidade KL. Remover o crítico reduz drasticamente a VRAM do RL e combina naturalmente com recompensas de resultado esparsas e binárias.

<figure class="diagram">
  <svg viewBox="0 0 640 256" role="img" aria-label="Comparação de arquitetura e VRAM dos algoritmos de alinhamento PPO, DPO e GRPO" data-pagefind-ignore>
    <!-- Column dividers -->
    <line class="d-grid" x1="213" y1="16" x2="213" y2="244" />
    <line class="d-grid" x1="427" y1="16" x2="427" y2="244" />
    <!-- Column 1: PPO -->
    <text class="d-text-hi" x="106" y="26" text-anchor="middle">PPO (Online)</text>
    <text class="d-text-low" x="106" y="42" text-anchor="middle">4 models in memory</text>
    <rect class="d-box-accent" x="28" y="56" width="156" height="28" rx="4" /><text class="d-text-accent" x="106" y="74" text-anchor="middle">Policy π_θ (train)</text>
    <rect class="d-box-alt" x="28" y="90" width="156" height="28" rx="4" /><text class="d-text-alt" x="106" y="108" text-anchor="middle">Critic V_ψ (train)</text>
    <rect class="d-box" x="28" y="124" width="156" height="26" rx="4" /><text class="d-text-low" x="106" y="141" text-anchor="middle">Reference π_ref (frozen)</text>
    <rect class="d-box" x="28" y="156" width="156" height="26" rx="4" /><text class="d-text-low" x="106" y="173" text-anchor="middle">Reward RM (frozen)</text>
    <text class="d-text-low" x="106" y="206" text-anchor="middle">advantage from Critic</text>
    <text class="d-text-low" x="106" y="222" text-anchor="middle">highest VRAM &amp; tuning</text>
    <text class="d-text-low" x="106" y="238" text-anchor="middle">strong online exploration</text>
    <!-- Column 2: DPO -->
    <text class="d-text-hi" x="320" y="26" text-anchor="middle">DPO (Offline)</text>
    <text class="d-text-low" x="320" y="42" text-anchor="middle">2 models · no rollouts</text>
    <rect class="d-box-accent" x="242" y="56" width="156" height="28" rx="4" /><text class="d-text-accent" x="320" y="74" text-anchor="middle">Policy π_θ (train)</text>
    <rect class="d-box" x="242" y="90" width="156" height="26" rx="4" /><text class="d-text-low" x="320" y="107" text-anchor="middle">Reference π_ref (frozen)</text>
    <rect class="d-box-muted" x="242" y="128" width="156" height="54" rx="4" stroke-dasharray="4 3" />
    <text class="d-text" x="320" y="150" text-anchor="middle">Static dataset:</text>
    <text class="d-text-low" x="320" y="168" text-anchor="middle">(x, y_win, y_lose)</text>
    <text class="d-text-low" x="320" y="206" text-anchor="middle">direct pairwise loss</text>
    <text class="d-text-low" x="320" y="222" text-anchor="middle">simple &amp; low VRAM</text>
    <text class="d-text-low" x="320" y="238" text-anchor="middle">limited by static pairs</text>
    <!-- Column 3: GRPO -->
    <text class="d-text-accent" x="534" y="26" text-anchor="middle">GRPO (Online)</text>
    <text class="d-text-low" x="534" y="42" text-anchor="middle">critic-free · group norm</text>
    <rect class="d-box-accent" x="456" y="56" width="156" height="28" rx="4" /><text class="d-text-accent" x="534" y="74" text-anchor="middle">Policy π_θ (train)</text>
    <rect class="d-box" x="456" y="90" width="156" height="26" rx="4" /><text class="d-text-low" x="534" y="107" text-anchor="middle">Reference π_ref (frozen)</text>
    <rect class="d-box-alt" x="456" y="124" width="156" height="58" rx="4" />
    <text class="d-text-alt" x="534" y="144" text-anchor="middle">Sample G rollouts</text>
    <text class="d-text-low" x="534" y="160" text-anchor="middle">verifier / RM scores r₁..r_G</text>
    <text class="d-text-hi" x="534" y="175" text-anchor="middle">Aᵢ = (rᵢ − μ) / σ</text>
    <text class="d-text-accent" x="534" y="206" text-anchor="middle">no Critic network needed</text>
    <text class="d-text-low" x="534" y="222" text-anchor="middle">ideal for RLVR (math/code)</text>
    <text class="d-text-low" x="534" y="238" text-anchor="middle">trade-off: G rollouts/prompt</text>
  </svg>
  <figcaption>O PPO treina tanto uma política quanto um modelo crítico separado; o DPO abandona o RL online em favor de pares de preferência estáticos; o GRPO mantém a exploração online enquanto substitui o crítico por recompensas normalizadas por grupo ao longo de G rollouts amostrados.</figcaption>
</figure>

## RLVR (aprendizado por reforço com recompensas verificáveis)

Treinar modelos via RL online (tipicamente variantes de GRPO ou PPO) em que as recompensas vêm de **verificadores programáticos determinísticos** — suítes de testes unitários para código, verificadores de equivalência simbólica para matemática ou verificadores de provas formais — em vez de modelos de recompensa falíveis baseados em preferência humana. Como recompensas verificáveis são muito mais difíceis de hackear, o RLVR permite que os modelos escalem o compute de treinamento em longas cadeias de raciocínio e desenvolvam espontaneamente autoverificação, backtracking e correção de erros.

## Amostragem por rejeição / Best-of-N

Gerar $N$ respostas candidatas independentes para um prompt e selecionar a(s) de maior pontuação por meio de um modelo de recompensa ou verificador programático. Usado no momento da inferência como uma forma simples de scaling de compute em tempo de teste, e offline durante o pós-treinamento para filtrar rollouts do modelo em conjuntos de dados SFT de alta qualidade.

## Chain-of-thought (CoT) e compute em tempo de teste

Permitir que um modelo emita tokens intermediários de raciocínio ("pensamento") antes de se comprometer com uma resposta final. Como cada token gerado dá ao transformer mais um passe completo de profundidade e atenção sobre seu próprio rascunho, alocar mais **compute em tempo de teste** (traços de pensamento mais longos, rollouts paralelos ou busca em árvore com verificadores) produz um segundo eixo de scaling ao lado do compute de pré-treinamento.

## Destilação de conhecimento

Transferir capacidades de um modelo "professor" grande para um modelo "aluno" menor e mais rápido — seja via **destilação de logits** (minimizar a divergência KL entre as probabilidades de token do aluno e do professor) ou **destilação de dados/trajetórias** (fazer fine-tuning do aluno em completações verificadas e traços de raciocínio gerados pelo professor).

## Esquecimento catastrófico

A erosão de conhecimento geral ou capacidades amplas adquiridas anteriormente quando um modelo passa por fine-tuning agressivo em uma distribuição estreita. Mitigações comuns incluem taxas de aprendizado baixas, regularização KL, adaptadores eficientes em parâmetros (LoRA) e a mistura de uma pequena fração de dados gerais de replay nos batches de fine-tuning.
