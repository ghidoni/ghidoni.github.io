---
title: 'Tokenization & Embeddings'
summary: 'How raw text and other inputs are turned into discrete token IDs and continuous vectors for a transformer.'
tags: ['foundations', 'transformers']
created: 2026-11-28
updated: 2026-11-28
order: 20
draft: false
---

Neural networks operate on floating-point tensors, not characters or strings. Tokenization and embeddings form the bridge from discrete symbols into continuous vector space — and back out again at generation time.

## Token

The atomic discrete unit processed by a language model — typically a common word, a subword fragment, a single punctuation mark, or a raw byte.

A rough rule of thumb for English text is **1 token ≈ 3.5–4 characters** ($\approx 0.75$ words), though code, non-Latin scripts, and rare technical strings often fragment into far more tokens. Because both training compute and inference latency scale with token count, token efficiency directly governs model cost and effective context length.

## Tokenizer

The deterministic algorithm and fixed vocabulary of size $V$ (commonly $32\text{K}$ to $256\text{K}$ entries in modern LLMs) that encodes raw text into integer token IDs and decodes IDs back into text.

Choosing $V$ involves a direct trade-off: a **larger vocabulary** compresses text into fewer tokens (shorter sequences, faster generation, better multilingual fertility), while enlarging the input embedding matrix and final LM head ($V \times d_{\text{model}}$), increasing memory and softmax compute at every step.

## BPE (Byte-Pair Encoding)

A deterministic subword tokenization algorithm that begins with a base alphabet (usually the 256 raw UTF-8 bytes, eliminating out-of-vocabulary `<unk>` tokens) and iteratively merges the most frequent adjacent pair of symbols in a training corpus until the target vocabulary size $V$ is reached.

At inference time, new text is split into bytes (after optional regex pre-tokenization to prevent merges across whitespace or digit boundaries) and the learned merge rules are replayed in priority order. Byte-level BPE is the standard across GPT, Llama, Qwen, and DeepSeek families.

<figure class="diagram">
  <svg viewBox="0 0 640 236" role="img" aria-label="Step-by-step Byte-Pair Encoding merge trace turning characters into subword tokens" data-pagefind-ignore>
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
  <figcaption>BPE iteratively collapses frequent adjacent pairs into reusable subwords. Shared morphemes like "er" emerge naturally while rare words fall back cleanly to smaller subwords or bytes.</figcaption>
</figure>

## WordPiece & Unigram (SentencePiece)

Two major alternatives to BPE:

- **WordPiece** (used in BERT) merges pairs not by raw count, but by which merge maximizes the likelihood of the training corpus: $\frac{\text{count}(ab)}{\text{count}(a)\,\text{count}(b)}$.
- **Unigram** (implemented in SentencePiece, used in T5 and older Llama/Gemma variants) works top-down: it starts with a huge candidate vocabulary and iteratively prunes subwords whose removal least hurts a unigram language model's likelihood, supporting probabilistic subword sampling during training.

## Token Embedding

A learnable lookup matrix $E \in \mathbb{R}^{V \times d_{\text{model}}}$ that maps each discrete integer token ID $i \in \{0, \dots, V-1\}$ to its $i$-th row vector $e_i \in \mathbb{R}^{d_{\text{model}}}$.

Mathematically this is equivalent to multiplying a one-hot vector by $E$, though in practice it is implemented as a fast indexed row gather. During training, tokens that appear in similar contexts drift toward nearby regions in embedding space.

## LM Head (Unembedding Matrix) & Weight Tying

At the top of a decoder transformer, the **LM head** is a linear projection $W_{\text{out}} \in \mathbb{R}^{d_{\text{model}} \times V}$ that maps each token's final hidden state $h_t \in \mathbb{R}^{d_{\text{model}}}$ back into vocabulary-sized logits $z_t = h_t W_{\text{out}}$, which softmax converts into next-token probabilities.

**Weight tying** shares the same parameter matrix between the input embedding table and the LM head ($W_{\text{out}} = E^\top$). This saves $V \times d_{\text{model}}$ parameters — substantial in small models (e.g., 1B–3B parameters with large $128\text{K}+$ vocabularies), though very large models often untie them because the input and output matrices are a tiny fraction of total parameters and untying slightly improves quality.

<figure class="diagram">
  <svg viewBox="0 0 640 218" role="img" aria-label="Pipeline from token IDs through token embedding, transformer layers, LM head, and softmax, highlighting weight tying" data-pagefind-ignore>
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
  <figcaption>Token IDs enter via a row lookup in E (V × d) and exit via a linear projection into vocabulary logits (d × V). Weight tying reuses Eᵀ as the LM head to save V × d parameters.</figcaption>
</figure>

## Context Window (Context Length)

The maximum number of tokens a model can attend to jointly in a single forward pass — encompassing system instructions, conversation history, retrieved documents, and generated output.

While early transformers were capped at 512–2,048 tokens, modern LLMs routinely support $128\text{K}$ to $1\text{M}+$ tokens. However, **advertised context length** and **effective context length** differ: quadratic prefill compute, growing KV cache memory, and attention dilution can degrade reasoning accuracy well before the nominal limit.
