---
title: 'Tokenização e embeddings'
summary: 'Como texto bruto e outras entradas são transformados em IDs de token discretos e vetores contínuos para um transformer.'
tags: ['foundations', 'transformers']
created: 2026-11-28
updated: 2026-11-28
order: 20
draft: false
---

Redes neurais operam sobre tensores de ponto flutuante, não sobre caracteres ou strings. A tokenização e os embeddings formam a ponte dos símbolos discretos para o espaço vetorial contínuo — e de volta na hora da geração.

## Token

A unidade discreta atômica processada por um modelo de linguagem — tipicamente uma palavra comum, um fragmento de subword, um único sinal de pontuação ou um byte bruto.

Uma regra geral aproximada para texto em inglês é **1 token ≈ 3,5–4 caracteres** ($\approx 0,75$ palavra), embora código, escritas não latinas e strings técnicas raras costumem se fragmentar em muito mais tokens. Como tanto o compute de treino quanto a latência de inferência escalam com a contagem de tokens, a eficiência de tokens governa diretamente o custo do modelo e o comprimento efetivo de contexto.

## Tokenizer

O algoritmo determinístico e o vocabulário fixo de tamanho $V$ (comumente $32\text{K}$ a $256\text{K}$ entradas em LLMs modernos) que codifica texto bruto em IDs inteiros de token e decodifica os IDs de volta em texto.

Escolher $V$ envolve um trade-off direto: um **vocabulário maior** comprime o texto em menos tokens (sequências mais curtas, geração mais rápida, melhor fertilidade multilíngue), mas amplia a matriz de embedding de entrada e a LM head final ($V \times d_{\text{model}}$), aumentando a memória e o compute do softmax a cada passo.

## BPE (Byte-Pair Encoding)

Um algoritmo determinístico de tokenização por subwords que começa com um alfabeto base (normalmente os 256 bytes brutos de UTF-8, eliminando tokens `<unk>` fora do vocabulário) e funde iterativamente o par de símbolos adjacentes mais frequente em um corpus de treino até atingir o tamanho de vocabulário alvo $V$.

Na hora da inferência, o texto novo é dividido em bytes (após uma pré-tokenização opcional por regex, para impedir fusões através de limites de espaço em branco ou de dígitos) e as regras de fusão aprendidas são reproduzidas em ordem de prioridade. O BPE em nível de byte é o padrão nas famílias GPT, Llama, Qwen e DeepSeek.

<figure class="diagram">
  <svg viewBox="0 0 640 236" role="img" aria-label="Traço passo a passo de fusões de Byte-Pair Encoding transformando caracteres em tokens de subword" data-pagefind-ignore>
    <defs>
      <marker id="bpe-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="var(--text-low)" />
      </marker>
    </defs>
    <!-- Column headers -->
    <text class="d-text-low" x="20" y="24">STAGE</text>
    <text class="d-text-low" x="148" y="24">TOKEN SEQUENCE</text>
    <text class="d-text-low" x="492" y="24">MOST FREQUENT PAIR</text>
    <line class="d-grid" x1="16" y1="32" x2="624" y2="32" />
    <!-- Step 0: raw characters -->
    <text class="d-text-hi" x="20" y="64">0. bytes</text>
    <g transform="translate(148,46)">
      <rect class="d-box" x="0" y="0" width="26" height="26" rx="4" /><text class="d-text" x="13" y="17" text-anchor="middle">l</text>
      <rect class="d-box" x="30" y="0" width="26" height="26" rx="4" /><text class="d-text" x="43" y="17" text-anchor="middle">o</text>
      <rect class="d-box" x="60" y="0" width="26" height="26" rx="4" /><text class="d-text" x="73" y="17" text-anchor="middle">w</text>
      <rect class="d-box-accent" x="90" y="0" width="26" height="26" rx="4" /><text class="d-text-accent" x="103" y="17" text-anchor="middle">e</text>
      <rect class="d-box-accent" x="120" y="0" width="26" height="26" rx="4" /><text class="d-text-accent" x="133" y="17" text-anchor="middle">r</text>
      <rect class="d-box-muted" x="152" y="0" width="16" height="26" rx="3" /><text class="d-text-low" x="160" y="17" text-anchor="middle">·</text>
      <rect class="d-box" x="174" y="0" width="26" height="26" rx="4" /><text class="d-text" x="187" y="17" text-anchor="middle">n</text>
      <rect class="d-box" x="204" y="0" width="26" height="26" rx="4" /><text class="d-text" x="217" y="17" text-anchor="middle">e</text>
      <rect class="d-box" x="234" y="0" width="26" height="26" rx="4" /><text class="d-text" x="247" y="17" text-anchor="middle">w</text>
      <rect class="d-box-accent" x="264" y="0" width="26" height="26" rx="4" /><text class="d-text-accent" x="277" y="17" text-anchor="middle">e</text>
      <rect class="d-box-accent" x="294" y="0" width="26" height="26" rx="4" /><text class="d-text-accent" x="307" y="17" text-anchor="middle">r</text>
    </g>
    <text class="d-text-accent" x="492" y="64">merge (e, r) → er</text>
    <!-- Step 1 -->
    <text class="d-text-hi" x="20" y="114">1. merge</text>
    <g transform="translate(148,96)">
      <rect class="d-box-alt" x="0" y="0" width="26" height="26" rx="4" /><text class="d-text-alt" x="13" y="17" text-anchor="middle">l</text>
      <rect class="d-box-alt" x="30" y="0" width="26" height="26" rx="4" /><text class="d-text-alt" x="43" y="17" text-anchor="middle">o</text>
      <rect class="d-box" x="60" y="0" width="26" height="26" rx="4" /><text class="d-text" x="73" y="17" text-anchor="middle">w</text>
      <rect class="d-box-accent" x="90" y="0" width="44" height="26" rx="4" /><text class="d-text-accent" x="112" y="17" text-anchor="middle">er</text>
      <rect class="d-box-muted" x="142" y="0" width="16" height="26" rx="3" /><text class="d-text-low" x="150" y="17" text-anchor="middle">·</text>
      <rect class="d-box" x="166" y="0" width="26" height="26" rx="4" /><text class="d-text" x="179" y="17" text-anchor="middle">n</text>
      <rect class="d-box" x="196" y="0" width="26" height="26" rx="4" /><text class="d-text" x="209" y="17" text-anchor="middle">e</text>
      <rect class="d-box" x="226" y="0" width="26" height="26" rx="4" /><text class="d-text" x="239" y="17" text-anchor="middle">w</text>
      <rect class="d-box-accent" x="256" y="0" width="44" height="26" rx="4" /><text class="d-text-accent" x="278" y="17" text-anchor="middle">er</text>
    </g>
    <text class="d-text-alt" x="492" y="114">merge (l, o) → lo</text>
    <!-- Step 2 -->
    <text class="d-text-hi" x="20" y="164">2. merge</text>
    <g transform="translate(148,146)">
      <rect class="d-box-alt" x="0" y="0" width="44" height="26" rx="4" /><text class="d-text-alt" x="22" y="17" text-anchor="middle">lo</text>
      <rect class="d-box-alt" x="48" y="0" width="26" height="26" rx="4" /><text class="d-text-alt" x="61" y="17" text-anchor="middle">w</text>
      <rect class="d-box" x="78" y="0" width="44" height="26" rx="4" /><text class="d-text" x="100" y="17" text-anchor="middle">er</text>
      <rect class="d-box-muted" x="130" y="0" width="16" height="26" rx="3" /><text class="d-text-low" x="138" y="17" text-anchor="middle">·</text>
      <rect class="d-box" x="154" y="0" width="54" height="26" rx="4" /><text class="d-text" x="181" y="17" text-anchor="middle">new</text>
      <rect class="d-box" x="212" y="0" width="44" height="26" rx="4" /><text class="d-text" x="234" y="17" text-anchor="middle">er</text>
    </g>
    <text class="d-text-alt" x="492" y="164">merge (lo, w) → low</text>
    <!-- Step 3: final subwords -->
    <text class="d-text-hi" x="20" y="214">3. tokens</text>
    <g transform="translate(148,196)">
      <rect class="d-box-accent" x="0" y="0" width="60" height="26" rx="4" /><text class="d-text-accent" x="30" y="17" text-anchor="middle">low</text>
      <rect class="d-box-accent" x="66" y="0" width="44" height="26" rx="4" /><text class="d-text-accent" x="88" y="17" text-anchor="middle">er</text>
      <rect class="d-box-muted" x="118" y="0" width="16" height="26" rx="3" /><text class="d-text-low" x="126" y="17" text-anchor="middle">·</text>
      <rect class="d-box-accent" x="142" y="0" width="60" height="26" rx="4" /><text class="d-text-accent" x="172" y="17" text-anchor="middle">new</text>
      <rect class="d-box-accent" x="208" y="0" width="44" height="26" rx="4" /><text class="d-text-accent" x="230" y="17" text-anchor="middle">er</text>
    </g>
    <text class="d-text-low" x="492" y="214">IDs: [1842, 263, 791, 263]</text>
    <!-- Vertical progression arrows -->
    <line class="d-axis" x1="50" y1="74" x2="50" y2="96" marker-end="url(#bpe-arr)" />
    <line class="d-axis" x1="50" y1="124" x2="50" y2="146" marker-end="url(#bpe-arr)" />
    <line class="d-axis" x1="50" y1="174" x2="50" y2="196" marker-end="url(#bpe-arr)" />
  </svg>
  <figcaption>O BPE colapsa iterativamente pares adjacentes frequentes em subwords reutilizáveis. Morfemas compartilhados como "er" emergem naturalmente, enquanto palavras raras recorrem de forma limpa a subwords ou bytes menores.</figcaption>
</figure>

## WordPiece e Unigram (SentencePiece)

Duas alternativas principais ao BPE:

- **WordPiece** (usado no BERT) funde pares não pela contagem bruta, mas por qual fusão maximiza a verossimilhança do corpus de treino: $\frac{\text{count}(ab)}{\text{count}(a)\,\text{count}(b)}$.
- **Unigram** (implementado no SentencePiece, usado no T5 e em variantes mais antigas de Llama/Gemma) funciona de cima para baixo: começa com um vocabulário candidato enorme e poda iterativamente as subwords cuja remoção prejudica menos a verossimilhança de um modelo de linguagem unigrama, permitindo amostragem probabilística de subwords durante o treino.

## Embedding de token

Uma matriz de consulta aprendível $E \in \mathbb{R}^{V \times d_{\text{model}}}$ que mapeia cada ID inteiro discreto de token $i \in \{0, \dots, V-1\}$ ao seu $i$-ésimo vetor linha $e_i \in \mathbb{R}^{d_{\text{model}}}$.

Matematicamente, isso equivale a multiplicar um vetor one-hot por $E$, embora na prática seja implementado como uma coleta indexada rápida de linhas. Durante o treino, tokens que aparecem em contextos semelhantes derivam para regiões próximas no espaço de embeddings.

## LM head (matriz de unembedding) e weight tying

No topo de um transformer decoder, a **LM head** é uma projeção linear $W_{\text{out}} \in \mathbb{R}^{d_{\text{model}} \times V}$ que mapeia o estado oculto final de cada token $h_t \in \mathbb{R}^{d_{\text{model}}}$ de volta para logits do tamanho do vocabulário $z_t = h_t W_{\text{out}}$, que o softmax converte em probabilidades do próximo token.

O **weight tying** compartilha a mesma matriz de parâmetros entre a tabela de embedding de entrada e a LM head ($W_{\text{out}} = E^\top$). Isso economiza $V \times d_{\text{model}}$ parâmetros — substancial em modelos pequenos (por exemplo, 1B–3B parâmetros com vocabulários grandes de $128\text{K}+$), embora modelos muito grandes muitas vezes os desacoplem, porque as matrizes de entrada e saída são uma fração minúscula do total de parâmetros e desacoplá-las melhora ligeiramente a qualidade.

<figure class="diagram">
  <svg viewBox="0 0 640 218" role="img" aria-label="Pipeline de IDs de token passando por embedding de token, camadas transformer, LM head e softmax, destacando o weight tying" data-pagefind-ignore>
    <defs>
      <marker id="emb-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="var(--text-mid)" />
      </marker>
      <marker id="emb-arr-alt" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="var(--accent-2)" />
      </marker>
    </defs>
    <!-- Token IDs -->
    <rect class="d-box" x="14" y="64" width="76" height="58" rx="6" />
    <text class="d-text-hi" x="52" y="88" text-anchor="middle">Token IDs</text>
    <text class="d-text-low" x="52" y="106" text-anchor="middle">[L]</text>
    <!-- Arrow -->
    <line class="d-line" x1="90" y1="93" x2="118" y2="93" marker-end="url(#emb-arr)" />
    <!-- Embedding matrix -->
    <rect class="d-box-accent" x="124" y="54" width="110" height="78" rx="6" />
    <text class="d-text-accent" x="179" y="80" text-anchor="middle">Embedding E</text>
    <text class="d-text-low" x="179" y="98" text-anchor="middle">lookup table</text>
    <text class="d-text" x="179" y="116" text-anchor="middle">V × d</text>
    <!-- Arrow -->
    <line class="d-line" x1="234" y1="93" x2="262" y2="93" marker-end="url(#emb-arr)" />
    <!-- Transformer stack -->
    <rect class="d-box" x="268" y="48" width="112" height="90" rx="6" />
    <text class="d-text-hi" x="324" y="84" text-anchor="middle">Transformer</text>
    <text class="d-text-low" x="324" y="102" text-anchor="middle">N layers</text>
    <text class="d-text-low" x="324" y="120" text-anchor="middle">[L, d] → [L, d]</text>
    <!-- Arrow -->
    <line class="d-line" x1="380" y1="93" x2="408" y2="93" marker-end="url(#emb-arr)" />
    <!-- LM Head -->
    <rect class="d-box-accent" x="414" y="54" width="110" height="78" rx="6" />
    <text class="d-text-accent" x="469" y="80" text-anchor="middle">LM Head</text>
    <text class="d-text-low" x="469" y="98" text-anchor="middle">unembedding</text>
    <text class="d-text" x="469" y="116" text-anchor="middle">d × V</text>
    <!-- Arrow -->
    <line class="d-line" x1="524" y1="93" x2="548" y2="93" marker-end="url(#emb-arr)" />
    <!-- Logits & Softmax -->
    <rect class="d-box" x="554" y="64" width="72" height="58" rx="6" />
    <text class="d-text-hi" x="590" y="88" text-anchor="middle">Probs</text>
    <text class="d-text-low" x="590" y="106" text-anchor="middle">[L, V]</text>
    <!-- Weight tying arc -->
    <path class="d-line-alt" stroke-dasharray="5 4" d="M 179,136 L 179,174 Q 179,182 187,182 L 461,182 Q 469,182 469,174 L 469,138" marker-start="url(#emb-arr-alt)" marker-end="url(#emb-arr-alt)" />
    <rect class="d-box-alt" x="242" y="169" width="164" height="24" rx="12" />
    <text class="d-text-alt" x="324" y="185" text-anchor="middle">weight tying: W_out = Eᵀ</text>
    <!-- Top tensor shape annotations -->
    <text class="d-text-low" x="324" y="28" text-anchor="middle">hidden representations live in ℝᵈ throughout the stack</text>
  </svg>
  <figcaption>Os IDs de token entram por uma consulta de linha em E (V × d) e saem por uma projeção linear para logits do vocabulário (d × V). O weight tying reutiliza Eᵀ como LM head para economizar V × d parâmetros.</figcaption>
</figure>

## Janela de contexto (comprimento de contexto)

O número máximo de tokens aos quais um modelo pode atender conjuntamente em uma única passagem forward — abrangendo instruções de sistema, histórico de conversa, documentos recuperados e saída gerada.

Enquanto os primeiros transformers eram limitados a 512–2.048 tokens, os LLMs modernos costumam suportar de $128\text{K}$ a $1\text{M}+$ tokens. Porém, **comprimento de contexto anunciado** e **comprimento de contexto efetivo** diferem: o compute quadrático do prefill, a memória crescente do KV cache e a diluição da atenção podem degradar a precisão do raciocínio bem antes do limite nominal.
