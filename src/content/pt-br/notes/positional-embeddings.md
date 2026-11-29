---
title: 'Embeddings posicionais e extensão de contexto'
summary: 'Como os transformers codificam a ordem das sequências e estendem as janelas de contexto além do comprimento de pré-treinamento.'
tags: ['architecture', 'transformers']
created: 2026-11-28
updated: 2026-11-28
order: 40
draft: false
---

A autoatenção calcula produtos escalares par a par entre tokens sem qualquer noção intrínseca de ordem: permutar os tokens de entrada produz exatamente as mesmas saídas, apenas permutadas de forma idêntica. Esquemas posicionais quebram essa simetria de permutação — e determinam em grande parte quão bem um modelo generaliza para contextos mais longos do que os vistos durante o treinamento.

## Codificação / embedding posicional

Qualquer mecanismo que injeta a posição do token ou a distância par a par em um transformer. Esquemas posicionais se dividem em três grandes famílias conforme *onde* entram na rede: adicionados aos embeddings dos tokens de entrada (absoluto), aplicados às Queries e Keys dentro da atenção (RoPE), ou adicionados diretamente como vieses aos logits de atenção (ALiBi / vieses relativos).

<figure class="diagram">
  <svg viewBox="0 0 640 210" role="img" aria-label="Comparação mostrando onde Absolute, RoPE e ALiBi injetam informação posicional dentro de um transformer" data-pagefind-ignore>
    <defs>
      <marker id="pos-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="var(--text-mid)" />
      </marker>
    </defs>
    <!-- Main pipeline across middle -->
    <rect class="d-box" x="18" y="88" width="110" height="44" rx="6" />
    <text class="d-text-hi" x="73" y="108" text-anchor="middle">Token Emb</text>
    <text class="d-text-low" x="73" y="124" text-anchor="middle">x_m</text>
    <line class="d-line" x1="128" y1="110" x2="178" y2="110" marker-end="url(#pos-arr)" />
    <rect class="d-box" x="184" y="88" width="136" height="44" rx="6" />
    <text class="d-text-hi" x="252" y="108" text-anchor="middle">Q, K Projections</text>
    <text class="d-text-low" x="252" y="124" text-anchor="middle">every layer</text>
    <line class="d-line" x1="320" y1="110" x2="370" y2="110" marker-end="url(#pos-arr)" />
    <rect class="d-box" x="376" y="88" width="126" height="44" rx="6" />
    <text class="d-text-hi" x="439" y="108" text-anchor="middle">Attention Scores</text>
    <text class="d-text-low" x="439" y="124" text-anchor="middle">QKᵀ / √d_k</text>
    <line class="d-line" x1="502" y1="110" x2="540" y2="110" marker-end="url(#pos-arr)" />
    <rect class="d-box" x="546" y="88" width="76" height="44" rx="6" />
    <text class="d-text-hi" x="584" y="114" text-anchor="middle">Softmax</text>
    <!-- Injection 1: Absolute -->
    <rect class="d-box-muted" x="14" y="18" width="142" height="40" rx="6" />
    <text class="d-text" x="85" y="36" text-anchor="middle">Sinusoidal / Learned</text>
    <text class="d-text-low" x="85" y="50" text-anchor="middle">x_m + p_m (once)</text>
    <line class="d-line-dashed" x1="73" y1="58" x2="73" y2="84" marker-end="url(#pos-arr)" />
    <!-- Injection 2: RoPE -->
    <rect class="d-box-accent" x="182" y="18" width="142" height="40" rx="6" />
    <text class="d-text-accent" x="253" y="36" text-anchor="middle">RoPE (Standard)</text>
    <text class="d-text-low" x="253" y="50" text-anchor="middle">rotate Q_m, K_n</text>
    <line class="d-line-accent" x1="252" y1="58" x2="252" y2="84" marker-end="url(#pos-arr)" />
    <!-- Injection 3: ALiBi / Relative Bias -->
    <rect class="d-box-alt" x="364" y="18" width="150" height="40" rx="6" />
    <text class="d-text-alt" x="439" y="36" text-anchor="middle">ALiBi / T5 Rel. Bias</text>
    <text class="d-text-low" x="439" y="50" text-anchor="middle">add -s·|m-n| to logits</text>
    <line class="d-line-alt" x1="439" y1="58" x2="439" y2="84" marker-end="url(#pos-arr)" />
    <!-- Bottom summary row -->
    <text class="d-text-low" x="85" y="166" text-anchor="middle">weak length</text>
    <text class="d-text-low" x="85" y="180" text-anchor="middle">extrapolation</text>
    <text class="d-text-accent" x="252" y="166" text-anchor="middle">relative dot product</text>
    <text class="d-text-low" x="252" y="180" text-anchor="middle">extensible via YaRN</text>
    <text class="d-text-alt" x="439" y="166" text-anchor="middle">strong extrapolation</text>
    <text class="d-text-low" x="439" y="180" text-anchor="middle">fixed distance decay</text>
  </svg>
  <figcaption>Os esquemas posicionais diferem em onde entram na atenção: embeddings absolutos modificam as entradas uma vez na camada 0, o RoPE rotaciona Q e K em cada camada, e o ALiBi adiciona uma penalidade de distância diretamente aos escores de atenção.</figcaption>
</figure>

## Codificação posicional senoidal

Vetores de posição absoluta fixos adicionados aos embeddings de entrada usando ondas seno e cosseno de comprimentos de onda espaçados geometricamente (introduzidos no artigo original do Transformer de 2017):

$$
\text{PE}(m, 2i) = \sin\!\left(\frac{m}{10000^{2i/d}}\right), \qquad \text{PE}(m, 2i+1) = \cos\!\left(\frac{m}{10000^{2i/d}}\right)
$$

Dimensões baixas oscilam rapidamente (capturando deslocamentos locais finos), enquanto dimensões altas variam lentamente (capturando a posição global grosseira).

## Embeddings posicionais absolutos aprendidos

Uma tabela de consulta treinável indexada pelo índice absoluto do token $0, 1, \dots, L_{\max}-1$ (usada no BERT e no GPT-2). Simples de implementar, mas o modelo literalmente não tem vetores treinados além de $L_{\max}$, o que torna a extrapolação de comprimento impossível sem retreinamento ou cirurgia.

## Codificações posicionais relativas

Esquemas que parametrizam a atenção usando o deslocamento relativo $(m - n)$ entre a posição da query $m$ e a posição da key $n$, em vez de seus índices absolutos. Como a estrutura da linguagem é em grande parte invariante a deslocamento ("the cat sat" significa o mesmo no token 5 ou no token 5.000), codificações relativas generalizam muito melhor entre comprimentos.

## ALiBi (atenção com vieses lineares)

Remove completamente os embeddings posicionais das entradas e, em vez disso, subtrai uma penalidade de distância linear fixa e específica por cabeça diretamente dos logits de atenção:

$$
\text{score}(m, n) = \frac{q_m \cdot k_n}{\sqrt{d_k}} - s_h \cdot |m - n|
$$

Cabeças diferentes recebem inclinações $s_h$ espaçadas geometricamente, tornando algumas cabeças estritamente locais e outras de longo alcance. O ALiBi extrapola notavelmente bem além do comprimento de treinamento, embora seu viés monotônico de recência possa tornar a recuperação de "agulhas" distantes um pouco mais difícil do que em modelos baseados em RoPE treinados com contexto longo.

## RoPE (embeddings posicionais rotativos)

O esquema posicional dominante em LLMs modernos (Llama, Qwen, Gemma, DeepSeek). Em vez de adicionar um vetor posicional, o RoPE divide cada vetor de Query e Key em $d_k / 2$ pares 2D consecutivos e rotaciona o par $i$ na posição de token $m$ pelo ângulo $m\theta_i$, onde $\theta_i = b^{-2i/d_k}$ (comumente com base $b = 10{,}000$ ou maior, por exemplo, $500{,}000$–$1{,}000{,}000$ para contexto longo):

$$
R_{\theta, m} \begin{pmatrix} x_1 \\ x_2 \end{pmatrix} = \begin{pmatrix} \cos m\theta & -\sin m\theta \\ \sin m\theta & \cos m\theta \end{pmatrix} \begin{pmatrix} x_1 \\ x_2 \end{pmatrix}
$$

Como rotações são transformações ortogonais, rotacionar $q_m$ por $m\theta$ e $k_n$ por $n\theta$ produz um produto interno que depende **estritamente da distância relativa** entre eles $(m - n)$:

$$
(R_{\theta, m} q_m)^\top (R_{\theta, n} k_n) = q_m^\top R_{\theta, n - m} k_n
$$

O RoPE preserva as normas dos vetores, não injeta parâmetros extras e funciona perfeitamente com FlashAttention e KV caching (as keys são armazenadas em cache já rotacionadas).

<figure class="diagram">
  <svg viewBox="0 0 640 236" role="img" aria-label="Diagrama de rotação 2D do RoPE mostrando a query rotacionada por m theta e a key rotacionada por n theta, deixando um ângulo relativo de (m menos n) theta" data-pagefind-ignore>
    <defs>
      <marker id="rope-arr-acc" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="var(--accent)" />
      </marker>
      <marker id="rope-arr-alt" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="var(--accent-2)" />
      </marker>
      <marker id="rope-arr-low" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="var(--text-low)" />
      </marker>
    </defs>
    <!-- Left panel: 2D plane rotation circle centered at (164, 126), radius 76 -->
    <text class="d-text-hi" x="164" y="24" text-anchor="middle">2D Subspace (x₂ᵢ, x₂ᵢ₊₁)</text>
    <circle class="d-grid" cx="164" cy="126" r="76" stroke-dasharray="4 4" />
    <!-- Axes -->
    <line class="d-axis" x1="72" y1="126" x2="256" y2="126" />
    <line class="d-axis" x1="164" y1="36" x2="164" y2="214" />
    <text class="d-text-low" x="260" y="130">x₂ᵢ</text>
    <text class="d-text-low" x="170" y="42">x₂ᵢ₊₁</text>
    <!-- Base reference vector (dashed) at 15 deg: cos15=0.966, sin15=0.259 -> (+73, -20) -->
    <line class="d-line-dashed" x1="164" y1="126" x2="233" y2="107" marker-end="url(#rope-arr-low)" />
    <text class="d-text-low" x="240" y="105">unrotated</text>
    <!-- Key k_n rotated to 42 deg: cos42=0.743, sin42=0.669 -> (+56, -51) -> (220, 75) -->
    <line class="d-line-alt" x1="164" y1="126" x2="219" y2="76" marker-end="url(#rope-arr-alt)" />
    <text class="d-text-alt" x="225" y="72">k_n (nθ)</text>
    <!-- Query q_m rotated to 118 deg: cos118=-0.469, sin118=0.883 -> (-36, -67) -> (128, 59) -->
    <line class="d-line-accent" x1="164" y1="126" x2="129" y2="61" marker-end="url(#rope-arr-acc)" />
    <text class="d-text-accent" x="118" y="54" text-anchor="end">q_m (mθ)</text>
    <!-- Relative angle arc between 42 deg and 118 deg at radius 40 -->
    <path class="d-line-accent" stroke-width="1.5" d="M 193.7,99.2 A 40,40 0 0,0 145.2,90.7" />
    <text class="d-text-hi" x="174" y="78" text-anchor="middle">(m−n)θ</text>
    <!-- Right panel: Why it works -->
    <rect class="d-box" x="314" y="42" width="308" height="162" rx="6" />
    <text class="d-text-hi" x="332" y="68">Relative Property of RoPE</text>
    <text class="d-text" x="332" y="96">1. Pair every 2 dims of Q and K</text>
    <text class="d-text-low" x="350" y="113">d_k / 2 planes at frequencies θᵢ = b^(-2i/d_k)</text>
    <text class="d-text" x="332" y="138">2. Rotate by absolute index m or n</text>
    <text class="d-text-low" x="350" y="155">norms stay intact · zero learned params</text>
    <text class="d-text-accent" x="332" y="182">3. Dot product sees only (m − n)</text>
    <text class="d-text-low" x="350" y="196">(R_m q)ᵀ (R_n k) = qᵀ R_(n−m) k</text>
  </svg>
  <figcaption>O RoPE rotaciona pares 2D de Q e K por ângulos dependentes da posição. Como um produto escalar depende apenas do ângulo entre dois vetores, a atenção se torna naturalmente uma função da distância relativa (m − n).</figcaption>
</figure>

## NoPE (sem codificação posicional)

Omitir completamente as codificações posicionais explícitas em um decoder causal. Como a máscara de atenção causal cria um grafo de dependência assimétrico (o token 1 vê 1 token, o token $t$ vê $t$ tokens), as camadas de atenção podem inferir implicitamente tanto posições absolutas quanto relativas. Receitas híbridas (por exemplo, **NoPE + RoPE** intercalados, como no iRoPE do Llama 4) usam NoPE nas camadas globais para melhor recuperação de longo alcance, mantendo o RoPE nas camadas locais.

## Extensão de contexto (PI, NTK Scaling, YaRN)

Um modelo RoPE treinado no comprimento $L_{\text{train}}$ se degrada acentuadamente quando recebe prompts além de $L_{\text{train}}$, porque as dimensões de baixa frequência encontram ângulos de rotação não vistos. Métodos de extensão de contexto ajustam as frequências do RoPE para que um comprimento alvo $L' = s \cdot L_{\text{train}}$ caiba dentro da faixa angular treinada, seguidos por um curto pré-treinamento continuado de contexto longo:

- **Position Interpolation (PI)** divide *todos* os índices de posição uniformemente pela escala $s$ ($m \mapsto m/s$). Isso traz os ângulos de longo alcance de volta para dentro da distribuição, mas aglomera as dimensões de alta frequência e borra a ordem local fina.
- **NTK-Aware Scaling** aumenta a frequência base $b$ do RoPE (por exemplo, de $10\text{K}$ para $500\text{K}+$), esticando as ondas de baixa frequência (longo alcance) muito mais do que as ondas de alta frequência (locais).
- **YaRN (Yet another RoPE extensioN)** particiona as dimensões do RoPE em três bandas — deixando as dimensões locais de alta frequência intactas, interpolando linearmente as dimensões globais de baixa frequência e fazendo uma transição suave entre elas — junto com um pequeno fator de temperatura da atenção para preservar a entropia.

<figure class="diagram">
  <svg viewBox="0 0 640 218" role="img" aria-label="Comparação entre Position Interpolation e o scaling por bandas de frequência do YaRN ao longo das dimensões do RoPE" data-pagefind-ignore>
    <!-- Axis labels -->
    <text class="d-text-hi" x="320" y="24" text-anchor="middle">How Extension Methods Scale RoPE Dimensions</text>
    <text class="d-text-low" x="36" y="48">high-freq dims (local order)</text>
    <text class="d-text-low" x="604" y="48" text-anchor="end">low-freq dims (global range)</text>
    <!-- Row 1: Position Interpolation (uniform) -->
    <text class="d-text" x="36" y="84">PI (uniform ÷ s)</text>
    <rect class="d-box-alt" x="176" y="64" width="428" height="30" rx="5" />
    <text class="d-text-alt" x="390" y="83" text-anchor="middle">all dimensions compressed by 1/s (crowds local token resolution)</text>
    <!-- Row 2: YaRN (3 bands) -->
    <text class="d-text-accent" x="36" y="144">YaRN (by band)</text>
    <!-- Band 1: untouched -->
    <rect class="d-box" x="176" y="124" width="132" height="30" rx="5" />
    <text class="d-text-hi" x="242" y="143" text-anchor="middle">no scaling (1×)</text>
    <!-- Band 2: smooth ramp -->
    <rect class="d-box-alt" x="314" y="124" width="128" height="30" rx="5" />
    <text class="d-text-alt" x="378" y="143" text-anchor="middle">smooth ramp</text>
    <!-- Band 3: full interpolation -->
    <rect class="d-box-accent" x="448" y="124" width="156" height="30" rx="5" />
    <text class="d-text-accent" x="526" y="143" text-anchor="middle">interpolate (÷ s)</text>
    <!-- Bottom annotations under YaRN bands -->
    <text class="d-text-low" x="242" y="174" text-anchor="middle">preserves exact</text>
    <text class="d-text-low" x="242" y="188" text-anchor="middle">local syntax</text>
    <text class="d-text-low" x="378" y="174" text-anchor="middle">blends transition</text>
    <text class="d-text-low" x="378" y="188" text-anchor="middle">smoothly</text>
    <text class="d-text-low" x="526" y="174" text-anchor="middle">keeps long-range angles</text>
    <text class="d-text-low" x="526" y="188" text-anchor="middle">inside trained bounds</text>
    <!-- Wavelength arrow -->
    <line class="d-axis" x1="176" y1="206" x2="604" y2="206" />
    <text class="d-text-low" x="390" y="202" text-anchor="middle">RoPE wavelength λᵢ increases →</text>
  </svg>
  <figcaption>A Position Interpolation uniforme comprime todas as frequências do RoPE igualmente, prejudicando a precisão local fina. O YaRN interpola seletivamente apenas as dimensões globais de baixa frequência, deixando as dimensões locais de alta frequência intactas.</figcaption>
</figure>
