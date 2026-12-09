---
title: 'Large Payments Model'
authors:
  [
    'Natraj Raman',
    'Abhenandhan Manoharan',
    'Vishwasreddy Thuniki',
    'Dhvani Kansara',
    'Anirudh Som',
    'Hassan Firouzi',
    'Kostis Gourgoulias',
    'Laukik Hoshing',
    'Sudhir Kanala',
    'Austin Reiter',
    'Ebby Abdul',
    'Shantanu Chandra',
    'Ryan Schmiedl',
    'Zack Anderson',
    'Sumitra Ganesh',
  ]
year: 2026
link: 'https://arxiv.org/abs/2611.15814'
kind: preprint
date: 2026-12-09
summary: 'Two payment foundation models sharing a field-aware encoder: a per-transaction and a history variant beat task-specific baselines by up to 90% relative, serving under 60 ms p99.'
status: read
tags: ['transactions', 'architecture', 'training']
draft: false
---

Payment models for fraud, authorization response, retries and ACH screening all read the same transaction
fields, yet they are usually built and tuned one task at a time. LPM is a single field-aware encoder
pretrained on up to 400B payment tokens, with two architectures built on it: a per-transaction model for
latency-bound scoring and a sequence model that pools history into latent channels. The paper reports
relative uplifts of 5–90% over task-specific baselines and a production service at 60 ms p99, but the
baselines and absolute metrics are withheld, so the numbers are effect sizes only.

## Method

A transaction is a fixed-schema tuple of fields: continuous amounts and times, categorical identifiers,
and free text. A field-aware encoder maps each field to a common width, keeping a learned field
identifier even when the value is masked, so a masked merchant is distinguishable from a masked
response code. Related fields share value-encoder parameters and carry small per-field scale and shift
terms.

Numerical fields get three branches after quantile scaling to $[0,1]$: the scaled value, a learned
Fourier basis, and a piecewise-linear interpolation over learned centres. The Fourier branch captures
global non-linearity; the piecewise branch resolves local thresholds. High-cardinality identifiers — cards, merchants, accounts — use
non-uniform partitioned embeddings: the vocabulary is split into bins that receive different widths, so
frequent or operationally important values get capacity and the tail does not force a $V_c D$ table.

<figure class="diagram">
  <svg viewBox="0 0 640 270" role="img" aria-label="Side-by-side architecture comparison of the per-transaction Independent model and the entity-history Sequence model, showing field encoding, masking, pooling and prediction heads" data-pagefind-ignore>
    <defs>
      <marker id="lpm-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="var(--text-mid)" />
      </marker>
    </defs>
    <text class="d-text-hi" x="320" y="20" text-anchor="middle">One encoder, two ways to spend context</text>
    <rect class="d-box-alt" x="16" y="36" width="290" height="212" rx="6" />
    <text class="d-text-alt" x="161" y="56" text-anchor="middle">Independent · one transaction</text>
    <rect class="d-box" x="32" y="70" width="120" height="42" rx="5" />
    <text class="d-text" x="92" y="88" text-anchor="middle">fields + aggregates</text>
    <text class="d-text-low" x="92" y="103" text-anchor="middle">≈150 / ≈300</text>
    <line class="d-line" x1="152" y1="91" x2="172" y2="91" marker-end="url(#lpm-arr)" />
    <rect class="d-box-accent" x="178" y="70" width="112" height="42" rx="5" />
    <text class="d-text-accent" x="234" y="88" text-anchor="middle">[ROW] + L blocks</text>
    <text class="d-text-low" x="234" y="103" text-anchor="middle">bidirectional</text>
    <line class="d-line" x1="234" y1="112" x2="234" y2="136" marker-end="url(#lpm-arr)" />
    <rect class="d-box" x="146" y="142" width="176" height="40" rx="5" />
    <text class="d-text" x="234" y="160" text-anchor="middle">field heads + [ROW] embed</text>
    <text class="d-text-low" x="234" y="174" text-anchor="middle">reconstruction targets</text>
    <text class="d-text-low" x="32" y="204">masks: random · logical span · lifecycle</text>
    <text class="d-text-low" x="32" y="222">cost independent of history length</text>
    <rect class="d-box-accent" x="334" y="36" width="290" height="212" rx="6" />
    <text class="d-text-accent" x="479" y="56" text-anchor="middle">Sequence · entity history</text>
    <rect class="d-box" x="350" y="70" width="110" height="42" rx="5" />
    <text class="d-text" x="405" y="88" text-anchor="middle">T × fields</text>
    <text class="d-text-low" x="405" y="103" text-anchor="middle">6 months of history</text>
    <line class="d-line" x1="460" y1="91" x2="480" y2="91" marker-end="url(#lpm-arr)" />
    <rect class="d-box" x="486" y="70" width="122" height="42" rx="5" />
    <text class="d-text" x="547" y="88" text-anchor="middle">pool → M latents</text>
    <text class="d-text-low" x="547" y="103" text-anchor="middle">M ≈ 20% of fields</text>
    <line class="d-line" x1="547" y1="112" x2="547" y2="136" marker-end="url(#lpm-arr)" />
    <rect class="d-box-accent" x="452" y="142" width="156" height="40" rx="5" />
    <text class="d-text-accent" x="530" y="160" text-anchor="middle">intra ⇄ inter × L</text>
    <text class="d-text-low" x="530" y="174" text-anchor="middle">causal through time</text>
    <text class="d-text-low" x="350" y="204">dense supervision: current and next step</text>
    <text class="d-text-low" x="350" y="222">O(M T²) temporal attention</text>
  </svg>
  <figcaption>The two variants share the field encoder and differ only in where context comes from: fixed aggregates inside one record, or a pooled entity history with interlaced intra- and inter-transaction attention.</figcaption>
</figure>

The Independent model prepends a learned `[ROW]` token to the field embeddings and runs bidirectional
transformer blocks over them. Masks come from three sources: random fields, logical spans that remove a
related group such as all card fields, and lifecycle masks that withhold outcomes not yet known at a
decision point. Only masked values contribute loss, through field-specific heads; an optional
bottleneck produces compact features for tree models.

The Sequence model pools each transaction into $M$ latent channels, about 20% of the field count, then
alternates an intra-transaction block — bidirectional among latents, cross-attending to the field
embeddings — with a causal inter-transaction block per channel. Supervision is dense at every eligible
step, with a per-task offset of zero for current labels and one for next. Temporal attention costs
$O(MT^2)$, which is the point of pooling.

Downstream, pretrained heads can be reused directly, or a new head, LoRA adapters or bottleneck
features trained on frozen representations. Distillation to a smaller LPM or to XGBoost is optional.

## Evidence

Seven settings across two domains, each against a task-specific baseline: fraud detection (average
precision), fine-grained network response (~100 classes, macro-F1), a coarse response task and retry
outcome (AP) in Merchant Services. Every uplift is relative to a baseline whose identity and absolute score
are not disclosed.

The Independent model improves fraud AP by 62.7% and the Sequence model by 85.5%; fine-grained response
macro-F1 by 80.0% and 89.5%; coarse response by 4.5% and 8.4%; retry AP by 22.8% on both. In Treasury
Services, ACH fraud recall rises 27.4% by volume and 63.5% by value at a fixed review budget, while wire
fraud rises 5.6% by volume and 0.0% by value.

<figure class="diagram">
  <svg viewBox="0 0 640 240" role="img" aria-label="Grouped bar chart of relative uplift over task-specific baselines for the Independent and Sequence payment models across fraud, network response and retry tasks" data-pagefind-ignore>
    <text class="d-text-hi" x="320" y="20" text-anchor="middle">Relative uplift over task-specific baselines</text>
    <line class="d-axis" x1="70" y1="196" x2="620" y2="196" />
    <line class="d-grid" x1="70" y1="158.5" x2="620" y2="158.5" stroke-dasharray="3 5" />
    <line class="d-grid" x1="70" y1="121" x2="620" y2="121" stroke-dasharray="3 5" />
    <line class="d-grid" x1="70" y1="83.5" x2="620" y2="83.5" stroke-dasharray="3 5" />
    <text class="d-text-low" x="62" y="200" text-anchor="end">0</text>
    <text class="d-text-low" x="62" y="162" text-anchor="end">25</text>
    <text class="d-text-low" x="62" y="125" text-anchor="end">50</text>
    <text class="d-text-low" x="62" y="87" text-anchor="end">75</text>
    <rect class="d-box-alt" x="96" y="101.9" width="42" height="94.1" rx="2" />
    <text class="d-text-alt" x="117" y="94" text-anchor="middle">62.7</text>
    <rect class="d-box-accent" x="142" y="67.7" width="42" height="128.3" rx="2" />
    <text class="d-text-accent" x="163" y="60" text-anchor="middle">85.5</text>
    <rect class="d-box-alt" x="248" y="76" width="42" height="120" rx="2" />
    <text class="d-text-alt" x="269" y="68" text-anchor="middle">80.0</text>
    <rect class="d-box-accent" x="294" y="61.7" width="42" height="134.3" rx="2" />
    <text class="d-text-accent" x="315" y="54" text-anchor="middle">89.5</text>
    <rect class="d-box-alt" x="400" y="189.2" width="42" height="6.8" rx="2" />
    <text class="d-text-alt" x="421" y="181" text-anchor="middle">4.5</text>
    <rect class="d-box-accent" x="446" y="183.4" width="42" height="12.6" rx="2" />
    <text class="d-text-accent" x="467" y="175" text-anchor="middle">8.4</text>
    <rect class="d-box-alt" x="540" y="161.8" width="42" height="34.2" rx="2" />
    <text class="d-text-alt" x="561" y="154" text-anchor="middle">22.8</text>
    <rect class="d-box-accent" x="586" y="161.8" width="42" height="34.2" rx="2" />
    <text class="d-text-accent" x="607" y="154" text-anchor="middle">22.8</text>
    <text class="d-text" x="117" y="216" text-anchor="middle">fraud</text>
    <text class="d-text" x="269" y="216" text-anchor="middle">response</text>
    <text class="d-text-low" x="269" y="230" text-anchor="middle">fine</text>
    <text class="d-text" x="421" y="216" text-anchor="middle">response</text>
    <text class="d-text-low" x="421" y="230" text-anchor="middle">coarse</text>
    <text class="d-text" x="584" y="216" text-anchor="middle">retry</text>
    <rect class="d-box-alt" x="96" y="34" width="10" height="10" rx="2" />
    <text class="d-text-low" x="110" y="43">Independent</text>
    <rect class="d-box-accent" x="190" y="34" width="10" height="10" rx="2" />
    <text class="d-text-low" x="204" y="43">Sequence</text>
  </svg>
  <figcaption>Table 1: sequence context is worth 23 points on fraud and 9.5 on fine response, but almost nothing on retry and only 4–8% on the coarse response task.</figcaption>
</figure>

Reuse is tested on a target absent from pretraining: whether a retried decline is eventually approved.
A linear probe on frozen `[ROW]` embeddings, under 1K parameters, lands 2.1% below the baseline;
attention pooling over field embeddings (about 110K parameters) 1.3% below; LoRA with a `[ROW]` head
(about 670K) 0.5% above.

Representation structure is checked in the 768-dimensional space, not on the UMAP. At $k=30$, $k$-NN
macro-F1 is 0.889 for payment method, 0.604 for merchant category and 0.793 for network response, against
permuted-label nulls of 0.098, 0.079 and 0.163. The last is the interesting one: network response is
masked at extraction, so the representation organises around an outcome it never sees.

Scaling: on fraud AP the Independent model gains 95% over its 18B-token reference at 400B, while the
Sequence model is non-monotonic at fixed capacity and needs a larger model to reach about 81% at 400B.
Capacity helps both tasks; sequence fine-response uplift moves from about 3% at the small tier to 35%
at medium.

Distillation from a medium Treasury teacher: a small LPM student loses 5.8% AP, a distilled XGBoost
16.7%, and the same XGBoost on hard labels 24.9%. Sequence length is the most useful ablation: at $T=1$
the sequence model keeps 58% of its $T=32$ fraud AP, 86% at $T=8$ and about 94% at $T=24$; network
response keeps over 99% at $T=8$, and the fine task 87% at $T=1$.

Operationally, the service runs on EKS with shared CUDA contexts, adaptive batching and ONNX Runtime:
millions of transactions a day, p99 under 60 ms, bursts to 500 per second, under $0.0001 per
transaction.

## Limits and failure modes

All results are relative to baselines that are neither named nor scored absolutely, for stated
operational reasons. This is the biggest obstacle: a 62.7% AP uplift could mean a
strong model on a hard task or a weak baseline. Treasury recall is reported at a fixed review budget
that is itself not quantified.

There are no seeds, error bars or significance tests anywhere. The tables report "the best evaluated
checkpoint" per architecture–target pair, which is selection against the evaluation; without a separate
protocol, that inflates the uplift by an unknown amount.

The architectures are not parameter-matched — tiers are relative within an architecture — so the
23-point fraud gap confounds temporal context with capacity, as the paper's capacity study shows.

The features include engineered aggregates over 7 days, 30 days, 365 days and 3 years, computed
offline. Those are what a task-specific baseline would also use, and the paper concedes that their
contribution has not been isolated. Until it is, "representation learning replaces feature engineering"
is not what this evaluation shows.

Model sizes are tiers in the text; parameter counts live in a figure. Compute is token counts (up to
400B), not GPU-hours or FLOPs. The corpus is a 5-month window with a one-month gap and two months out of
time; entity sampling is stratified by activity but the allocation is unspecified, so corpus
composition cannot be inspected.

Coverage is two JPMorgan franchises. Wire fraud, 5.6% by volume and 0.0% by value, is a failure the
paper attributes to sparse coverage; the cross-payments model that would test the "reusable layer" thesis
is future work. Lifecycle-aware masking, arguably the most transferable idea, has no ablation
against uniform masking.

## What this changes

Field identity is a modelling decision worth encoding explicitly. Keeping the field token when its value
is masked, sharing value encoders across related fields, and splitting high-cardinality vocabularies
into capacity tiers are all cheap choices that a generic tabular or text pipeline does not make.

Context should be budgeted per task, not per model. Fraud keeps improving with history and needs roughly
24 transactions to reach 94% of its 32-step score; response prediction gets essentially all of its
benefit from eight. Shipping one history model for both wastes latency on the task that does not need
it, and the paper's two-variant design is a reasonable template for that split.

Masking to the decision-time information boundary is the reusable self-supervision trick. Withholding
post-authorization outcomes during pretraining is what makes the representation usable at authorization,
and it is the part of the recipe most likely to transfer to other delayed-label, lifecycle-driven
domains.

