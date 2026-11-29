---
title: 'Attention Is All You Need'
authors:
  [
    'Ashish Vaswani',
    'Noam Shazeer',
    'Niki Parmar',
    'Jakob Uszkoreit',
    'Llion Jones',
    'Aidan N. Gomez',
    'Lukasz Kaiser',
    'Illia Polosukhin',
  ]
year: 2017
link: 'https://arxiv.org/abs/1706.03762'
kind: paper
date: 2026-11-29
summary: 'Six attention layers replace recurrence entirely, beating WMT ensembles with 3.3e18 FLOPs; the ablations show the block matters more than any knob.'
status: read
tags: ['architecture', 'training', 'position-encoding']
draft: false
---

The claim is not that attention helps but that it is sufficient: six stacked attention layers, no
recurrence and no convolution, beat every published WMT 2014 ensemble on English-to-German while
training in twelve hours on eight P100s. What was non-obvious in 2017 is the trade. Self-attention is
quadratic in sequence length, so the bet was that constant sequential depth and GPU utilisation would
beat recurrence's asymptotic advantage at sentence lengths. The ablation table is the part worth
rereading: almost every architectural choice it tests is worth less than one more layer.

## Method

Encoder and decoder are each six identical layers. Every sub-layer is wrapped in a residual connection
and layer normalisation. The encoder layer is self-attention followed by a position-wise feed-forward
network with $d_{ff}=2048$; the decoder adds masked self-attention and encoder–decoder
cross-attention. All sub-layers and embeddings produce $d_{model}=512$, with $h=8$ heads of
$d_k=d_v=64$. Input embeddings, output embeddings and the pre-softmax matrix share weights, scaled by
$\sqrt{d_{model}}$.

Attention is a scaled dot product. The $1/\sqrt{d_k}$ factor exists because, for unit-variance $q$ and
$k$, their dot product has variance $d_k$ and pushes the softmax into saturated regions:

$$
\mathrm{Attention}(Q,K,V)=\mathrm{softmax}\!\left(\frac{QK^{\top}}{\sqrt{d_k}}\right)V
$$

Multi-head projects queries, keys and values $h$ times, runs attention in parallel, concatenates and
projects with $W^O$. Since each head is $d_{model}/h$ wide, the total cost matches one full-width
head; the benefit is attending to different subspaces instead of averaging them away.

Positions are sinusoids added at the bottom of both stacks, with wavelengths in a geometric
progression from $2\pi$ to $10000\cdot 2\pi$, chosen so that a fixed offset is a linear function of
the encoding. Learned positions score 25.7 against 25.8 dev BLEU, so the choice buys extrapolation,
not accuracy.

Training is Adam with $\beta_2=0.98$, $\epsilon=10^{-9}$, linear warmup over 4,000 steps and
inverse-square-root decay after it. Dropout of 0.1 is applied to every sub-layer output and to the
embedding-plus-position sum; label smoothing is 0.1, which the authors note hurts perplexity and helps
BLEU. The base model has 65M parameters and 100K steps (12 hours); the big model has 213M and 300K
steps (3.5 days), eight P100s in both cases.

The architectural argument lives in Table 1 rather than in a benchmark. A self-attention layer costs
$O(n^2\cdot d)$ but needs one sequential step and connects any two positions in one hop. A recurrent
layer costs $O(n\cdot d^2)$, needs $n$ sequential steps and $n$ hops. Self-attention is cheaper only
when $n<d$, which holds for the sentence lengths here and not in general. That is the whole bet, and
it is why the paper is as much about parallelism as about quality.

<figure class="diagram">
  <svg viewBox="0 0 640 250" role="img" aria-label="Recurrent layers chain n sequential steps while self-attention connects all positions in one step at quadratic cost" data-pagefind-ignore>
    <defs>
      <marker id="ain-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="var(--text-mid)" />
      </marker>
      <marker id="ain-arr-accent" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="var(--accent)" />
      </marker>
    </defs>
    <text class="d-text-hi" x="320" y="22" text-anchor="middle">Depth of the computation graph</text>
    <text class="d-text-hi" x="24" y="56">Recurrent</text>
    <rect class="d-box" x="60" y="70" width="52" height="32" rx="5" />
    <text class="d-text" x="86" y="90" text-anchor="middle">x₁</text>
    <line class="d-line" x1="86" y1="102" x2="86" y2="110" marker-end="url(#ain-arr)" />
    <rect class="d-box" x="60" y="112" width="52" height="32" rx="5" />
    <text class="d-text" x="86" y="132" text-anchor="middle">x₂</text>
    <line class="d-line" x1="86" y1="144" x2="86" y2="152" marker-end="url(#ain-arr)" />
    <rect class="d-box" x="60" y="154" width="52" height="32" rx="5" />
    <text class="d-text" x="86" y="174" text-anchor="middle">x₃</text>
    <line class="d-line" x1="86" y1="186" x2="86" y2="194" marker-end="url(#ain-arr)" />
    <rect class="d-box" x="60" y="196" width="52" height="32" rx="5" />
    <text class="d-text" x="86" y="216" text-anchor="middle">x₄</text>
    <text class="d-text" x="126" y="86">n steps</text>
    <text class="d-text-low" x="126" y="102">path O(n)</text>
    <text class="d-text-hi" x="330" y="56">Self-attention</text>
    <rect class="d-box-accent" x="330" y="70" width="270" height="44" rx="6" />
    <text class="d-text-accent" x="465" y="88" text-anchor="middle">all pairs at once</text>
    <text class="d-text-low" x="465" y="104" text-anchor="middle">softmax(QKᵀ/√d_k)·V</text>
    <rect class="d-box" x="350" y="158" width="40" height="30" rx="4" />
    <text class="d-text" x="370" y="177" text-anchor="middle">x₁</text>
    <rect class="d-box" x="420" y="158" width="40" height="30" rx="4" />
    <text class="d-text" x="440" y="177" text-anchor="middle">x₂</text>
    <rect class="d-box" x="490" y="158" width="40" height="30" rx="4" />
    <text class="d-text" x="510" y="177" text-anchor="middle">x₃</text>
    <rect class="d-box" x="560" y="158" width="40" height="30" rx="4" />
    <text class="d-text" x="580" y="177" text-anchor="middle">x₄</text>
    <line class="d-line-accent" x1="370" y1="156" x2="400" y2="116" marker-end="url(#ain-arr-accent)" />
    <line class="d-line-accent" x1="440" y1="156" x2="445" y2="116" marker-end="url(#ain-arr-accent)" />
    <line class="d-line-accent" x1="510" y1="156" x2="500" y2="116" marker-end="url(#ain-arr-accent)" />
    <line class="d-line-accent" x1="580" y1="156" x2="555" y2="116" marker-end="url(#ain-arr-accent)" />
    <text class="d-text" x="330" y="214">1 step · path O(1)</text>
    <text class="d-text-low" x="320" y="238" text-anchor="middle">cost O(n²·d) per layer — the price of constant depth</text>
  </svg>
  <figcaption>Recurrence buys linear cost with linear depth; self-attention pays quadratic cost to collapse the path between any two positions to one hop and the sequential depth to one step.</figcaption>
</figure>

## Evidence

English-to-German uses about 4.5M sentence pairs and a shared byte-pair vocabulary of ~37K tokens;
English-to-French uses 36M sentences and a 32K word-piece vocabulary. The base model reaches 27.3 BLEU
on EN-DE and 38.1 on EN-FR; the big model reaches 28.4 and 41.8. The 28.4 is more than 2 BLEU above
the best previously reported ensemble (ConvS2S at 26.36).
Decoding uses beam size 4, length penalty 0.6, and averaging of the last five checkpoints for base and
twenty for big.

The cost column in Table 2 is the quieter result. The base model is credited with $3.3\times10^{18}$
FLOPs, against $9.6\times10^{18}$ for ConvS2S and $2.3\times10^{19}$ for GNMT+RL, and it scores higher
than both. The big model costs about seven times the base model for 1.1 BLEU.

<figure class="diagram">
  <svg viewBox="0 0 640 280" role="img" aria-label="Scatter plot of English-to-German BLEU against estimated training FLOPs from Table 2, with Transformer base at the left edge and highest quality per compute" data-pagefind-ignore>
    <text class="d-text-hi" x="320" y="20" text-anchor="middle">Quality against estimated training compute</text>
    <text class="d-text-low" x="86" y="46">BLEU (EN-DE)</text>
    <line class="d-grid" x1="248" y1="60" x2="248" y2="210" stroke-dasharray="4 4" />
    <line class="d-grid" x1="418" y1="60" x2="418" y2="210" stroke-dasharray="4 4" />
    <line class="d-grid" x1="588" y1="60" x2="588" y2="210" stroke-dasharray="4 4" />
    <line class="d-grid" x1="78" y1="150" x2="600" y2="150" stroke-dasharray="4 4" />
    <line class="d-grid" x1="78" y1="90" x2="600" y2="90" stroke-dasharray="4 4" />
    <line class="d-axis" x1="78" y1="210" x2="600" y2="210" />
    <line class="d-axis" x1="78" y1="60" x2="78" y2="210" />
    <text class="d-text-low" x="70" y="214" text-anchor="end">24</text>
    <text class="d-text-low" x="70" y="154" text-anchor="end">26</text>
    <text class="d-text-low" x="70" y="94" text-anchor="end">28</text>
    <text class="d-text-low" x="78" y="228" text-anchor="middle">10¹⁸</text>
    <text class="d-text-low" x="248" y="228" text-anchor="middle">10¹⁹</text>
    <text class="d-text-low" x="418" y="228" text-anchor="middle">10²⁰</text>
    <text class="d-text-low" x="588" y="228" text-anchor="middle">10²¹</text>
    <text class="d-text-low" x="340" y="248" text-anchor="middle">training FLOPs, estimated from wall-clock × GPUs</text>
    <circle class="d-cell-alt" cx="245" cy="175" r="5" />
    <text class="d-text-alt" x="255" y="180">ConvS2S</text>
    <circle class="d-cell-alt" cx="310" cy="192" r="5" />
    <text class="d-text-alt" x="320" y="197">GNMT+RL</text>
    <circle class="d-cell-alt" cx="299" cy="149" r="5" />
    <text class="d-text-low" x="286" y="139" text-anchor="end">MoE</text>
    <circle class="d-cell-alt" cx="399" cy="139" r="5" />
    <text class="d-text-alt" x="409" y="134">ConvS2S ens.</text>
    <circle class="d-cell-alt" cx="461" cy="141" r="5" />
    <text class="d-text-alt" x="471" y="150">GNMT+RL ens.</text>
    <circle class="d-cell-hi" cx="166" cy="111" r="5" />
    <text class="d-text-accent" x="176" y="107">base 27.3</text>
    <circle class="d-cell-hi" cx="310" cy="78" r="5" />
    <text class="d-text-accent" x="320" y="74">big 28.4</text>
  </svg>
  <figcaption>Table 2's English–German numbers on a log compute axis: the base model sits left of every baseline at higher BLEU, and the big model buys 1.1 BLEU for about seven times the compute.</figcaption>
</figure>

The ablation table is a set of dev-set comparisons at 25.8 BLEU for the base configuration. Attention
width matters a little: one head scores 24.9, 32 heads 25.4, and shrinking $d_k$ to 16 drops to 25.1.
Depth matters more: two layers score 23.7 and four 25.3, while eight give 25.5 — no better than six.
Capacity beyond the block helps modestly: width 1024 reaches 26.0 and an inner feed-forward of 4096
reaches 26.2. Regularisation is load-bearing: no dropout falls to 24.6, no label smoothing to 25.3.
Replacing sinusoids with learned positions changes nothing measurable (25.7).

On English constituency parsing, a four-layer model with $d_{model}=1024$ reaches 91.3 F1 trained on
the 40K-sentence WSJ set, against 91.7 for the best discriminative parser, and 92.7 in the
semi-supervised setting with about 17M sentences, against 93.3 for an RNN grammar. The authors note
that only dropout, learning rates and beam size were tuned on Section 22.

## Limits and failure modes

Every number is a single run. There are no seeds, error bars or significance tests, and the ablations
are development-set BLEU deltas of 0.1–2 points — 25.8 against 25.7 is noise, and the claim that
sinusoids are as good as learned positions is really a claim that this experiment cannot tell them
apart.

The paper contradicts itself on English-to-French. The abstract and Table 2 report 41.8 for the big
model; the results text says 41.0. The single-model state-of-the-art claim depends on which is right,
and a reader cannot resolve it from the paper. The EN-DE number, 28.4, is consistent.

The compute axis is estimated, not measured: wall-clock time times number of GPUs times an assumed
sustained throughput, with different values for K80, K40, M40 and P100. Baselines are literature
numbers trained on their own hardware and budgets, not reruns under matched conditions. "Cheaper" here
means "estimated fewer FLOPs", which is the right comparison but not a controlled one.

The quadratic cost is tested only at the sentence lengths of WMT. There is no long-document
experiment, no scaling curve, and restricted attention is explicitly left to future work. The parsing
result uses a different depth and width from the translation models, with little tuning, so it is
better read as a generality signal than as a benchmark win.

Interpretability is asserted qualitatively: attention maps in the appendix look syntactic, with no
metric and no ablation of the heads that produce them.

## What this changes

Sequence models should be compared on sequential depth and path length, not only FLOPs. That reframing
is what made it possible to train on more data and more GPUs without a recurrence-shaped ceiling, and
it is the precondition for the scaling era.

The block itself became the default: residual plus LayerNorm around every sub-layer, eight heads of 64
at width 512, shared embedding and softmax weights, fixed sinusoids. The ablations say the block is the
contribution — most knobs are flat, and depth is the one that is not.

Quality per estimated FLOP became a standard reporting column, and this paper is the template for it.
The caveat travels with the practice: estimates from wall-clock are not compute-matched comparisons,
and the field still reports them as if they were.

## My take

