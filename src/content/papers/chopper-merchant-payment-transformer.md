---
title: 'Chopper: A Merchant-Level Payment Transformer for Credit Card Fraud Detection'
authors:
  [
    'Claudio Salvatore Arcidiacono',
    'Ryan C. G. Chaves',
    'Roman Y. Enzmann',
    'Georgios Kolovos',
  ]
year: 2026
link: 'https://arxiv.org/abs/2612.06476'
kind: preprint
date: 2026-12-10
summary: 'A 6.2M-parameter transformer over merchant payment grids: rank-tokenised identities and patch-masked pretraining give +105% PR-AUC over a 300-feature GBDT baseline on 5M out-of-time payments.'
status: read
tags: ['transactions', 'architecture', 'training']
draft: false
---

Card-testing bursts and identities reused across unrelated cards are patterns that live in the stream of
payments a merchant receives, not in any single payment. Chopper models that stream directly: a 6.2M
parameter transformer over a grid of up to 512 payments, pretrained by reconstructing masked patches and
fine-tuned for fraud. The paper's sharpest methodological move is the baseline — a GBDT given the same
sequences through 300+ engineered context features — which makes the reported +105% PR-AUC a claim about
model class rather than about seeing more data.

## Method

A sample is the merchant's payments up to and including the scored one, plus merchant attributes and a
fraud label. The window is split 256/256: the recent block holds the last 256 payments regardless of
outcome; the historical block holds older paid payments, created more than 60 days before the scored
month, up to half of them the merchant's most recent known-fraud payments. Labels and outcomes appear
only if they were available at scoring time, and the historical block is shared by all scored payments
of a merchant in the same month.

Every attribute becomes a token `attribute=value` from one flat vocabulary. Categorical values get a
token above a 0.01% frequency floor; numerics are quantile-binned into 100 buckets, with hand-picked
edges for low-cardinality fields and a logarithmic scale for elapsed time. Identity attributes — card
number, cardholder name, email — are instead **rank-tokenised** within the sequence: values seen once
become `unique`, repeated values are ranked by occurrence count (ties to the most recent), ranks beyond
32 collapse into `rank32`, and missing values get `NULL`. The vocabulary is therefore 34 tokens per
identity attribute regardless of cardinality, and `rank1` means the same thing in every sequence.

<figure class="diagram">
  <svg viewBox="0 0 640 280" role="img" aria-label="Grid of payments by tokens with feature attention inside a payment, time attention across payments through summary tokens, and an example of rank tokenisation for card and name attributes" data-pagefind-ignore>
    <text class="d-text-hi" x="320" y="20" text-anchor="middle">Two attention axes over one payment grid</text>
    <text class="d-text-low" x="16" y="46">payment 1</text>
    <rect class="d-box-accent" x="96" y="34" width="24" height="16" rx="3" />
    <text class="d-text-low" x="108" y="46" text-anchor="middle">s₁</text>
    <rect class="d-box-accent" x="126" y="34" width="24" height="16" rx="3" />
    <text class="d-text-low" x="138" y="46" text-anchor="middle">s₂</text>
    <rect class="d-box" x="156" y="34" width="24" height="16" rx="3" />
    <rect class="d-box" x="186" y="34" width="24" height="16" rx="3" />
    <rect class="d-box" x="216" y="34" width="24" height="16" rx="3" />
    <text class="d-text-low" x="234" y="46">… attributes</text>
    <text class="d-text-low" x="16" y="70">payment 2</text>
    <rect class="d-box-accent" x="96" y="58" width="24" height="16" rx="3" />
    <text class="d-text-low" x="108" y="70" text-anchor="middle">s₁</text>
    <rect class="d-box-accent" x="126" y="58" width="24" height="16" rx="3" />
    <text class="d-text-low" x="138" y="70" text-anchor="middle">s₂</text>
    <rect class="d-box" x="156" y="58" width="24" height="16" rx="3" />
    <rect class="d-box" x="186" y="58" width="24" height="16" rx="3" />
    <rect class="d-box" x="216" y="58" width="24" height="16" rx="3" />
    <text class="d-text-low" x="16" y="94">payment T</text>
    <rect class="d-box-accent" x="96" y="82" width="24" height="16" rx="3" />
    <text class="d-text-low" x="108" y="94" text-anchor="middle">s₁</text>
    <rect class="d-box-accent" x="126" y="82" width="24" height="16" rx="3" />
    <text class="d-text-low" x="138" y="94" text-anchor="middle">s₂</text>
    <rect class="d-box" x="156" y="82" width="24" height="16" rx="3" />
    <rect class="d-box" x="186" y="82" width="24" height="16" rx="3" />
    <rect class="d-box" x="216" y="82" width="24" height="16" rx="3" />
    <text class="d-text-low" x="300" y="46">feature layer: attention inside one payment</text>
    <text class="d-text-low" x="300" y="70">time layer: attention across payments,</text>
    <text class="d-text-low" x="300" y="86">summary tokens only, RoPE on elapsed time</text>
    <text class="d-text-low" x="300" y="110">attribute tokens from different payments</text>
    <text class="d-text-low" x="300" y="126">only meet through the summary tokens</text>
    <line class="d-axis" x1="16" y1="148" x2="624" y2="148" />
    <text class="d-text-hi" x="16" y="172">rank tokenisation</text>
    <text class="d-text-low" x="16" y="194">5 payments share one name, 2 share one card</text>
    <text class="d-text-accent" x="16" y="216">card A → rank1 in both blocks</text>
    <text class="d-text-low" x="16" y="238">a name seen twice → rank2 · a new card → unique</text>
    <text class="d-text-low" x="16" y="260">34 tokens per identity field, any cardinality</text>
  </svg>
  <figcaption>Summary tokens are the only channel between payments, so repetition has to be carried by the tokens: rank1 makes a card that recurs in the historical and recent blocks the same symbol.</figcaption>
</figure>

The encoder is 12 pre-norm blocks alternating by attention set: feature layers run full self-attention
over the four summary tokens plus all attributes of one payment; time layers run self-attention over the
summary tokens across payments, one stream per summary token, with weights shared across streams. The
stack starts with a feature layer and ends with a time layer, so the last layer updates only the summary
tokens of the scored payment, which the fraud head reads. Time layers use rotary positions
$\pi_t=-\phi(\delta_t)$ with $\phi(\delta)=8\ln(1+\delta/8)$, so attention depends on the log-ratio of
elapsed times — a minute versus an hour matters, 400 versus 402 days does not.

Pretraining masks rectangular patches over attributes × consecutive payments, in four modes: single
cell, column span, group span of mutually derivable attributes, and whole event. Group spans get half
the patches; the four modes are drawn at 0.1/0.2/0.5/0.2. Patches are sized to mask 15% of eligible
cells, with a 1.1 correction for overlap, and the masked-cell head sees the cell, its payment's summary
tokens and the merchant vector. Identity `unique`/`NULL` cells are down-weighted to 0.15 so the loss
concentrates on the few values that repeat. Fine-tuning is a linear head on the scored payment's summary
tokens with BCE, full-parameter, for one epoch; training takes about 14 hours of pretraining plus 3
hours of fine-tuning on one A100 80GB.

## Evidence

The test set is an out-of-time month (July 2026) of about 5M card payments at true prevalence, with
labels known two months later. The baseline is LightGBM on 39 payment/merchant features plus more than
300 context features computed from the same sequences under the same label-visibility rules, selected
and tuned by cross-validation. Absolute metrics are withheld as commercially sensitive, so every result
is a relative improvement (RI) over that baseline.

Chopper, averaged over five seeds, reports +105.2% PR-AUC ± 8.4, +27.2% recall at 1% FPR ± 1.1, and
+11.7% pROC-AUC ± 0.3. The PR-AUC gain is the largest: the top of the ranking is where the model adds
most.

<figure class="diagram">
  <svg viewBox="0 0 640 230" role="img" aria-label="Three panels of bars showing relative improvement over the GBDT baseline for PR-AUC, recall and partial ROC-AUC, comparing the default model with random masking, hash tokenisation and no historical block" data-pagefind-ignore>
    <text class="d-text-hi" x="320" y="20" text-anchor="middle">Relative improvement over the GBDT baseline</text>
    <line class="d-axis" x1="16" y1="190" x2="624" y2="190" />
    <text class="d-text" x="90" y="210" text-anchor="middle">PR-AUC</text>
    <text class="d-text" x="300" y="210" text-anchor="middle">recall @1% FPR</text>
    <text class="d-text" x="510" y="210" text-anchor="middle">pROC-AUC</text>
    <rect class="d-box-accent" x="30" y="90" width="22" height="100" rx="2" />
    <rect class="d-box-alt" x="56" y="128" width="22" height="62" rx="2" />
    <rect class="d-box-muted" x="82" y="131.5" width="22" height="58.5" rx="2" />
    <rect class="d-box" x="108" y="103" width="22" height="87" rx="2" />
    <text class="d-text-accent" x="41" y="84" text-anchor="middle">105.2</text>
    <text class="d-text-low" x="67" y="122" text-anchor="middle">65.6</text>
    <text class="d-text-low" x="93" y="125" text-anchor="middle">61.6</text>
    <text class="d-text-low" x="119" y="97" text-anchor="middle">91.3</text>
    <rect class="d-box-accent" x="240" y="81.2" width="22" height="108.8" rx="2" />
    <rect class="d-box-alt" x="266" y="126.4" width="22" height="63.6" rx="2" />
    <rect class="d-box-muted" x="292" y="110.8" width="22" height="79.2" rx="2" />
    <rect class="d-box" x="318" y="104" width="22" height="86" rx="2" />
    <text class="d-text-accent" x="251" y="75" text-anchor="middle">27.2</text>
    <text class="d-text-low" x="277" y="120" text-anchor="middle">15.9</text>
    <text class="d-text-low" x="303" y="105" text-anchor="middle">19.8</text>
    <text class="d-text-low" x="329" y="98" text-anchor="middle">21.5</text>
    <rect class="d-box-accent" x="450" y="84.7" width="22" height="105.3" rx="2" />
    <rect class="d-box-alt" x="476" y="124.3" width="22" height="65.7" rx="2" />
    <rect class="d-box-muted" x="502" y="116.2" width="22" height="73.8" rx="2" />
    <rect class="d-box" x="528" y="102.7" width="22" height="87.3" rx="2" />
    <text class="d-text-accent" x="461" y="78" text-anchor="middle">11.7</text>
    <text class="d-text-low" x="487" y="118" text-anchor="middle">7.3</text>
    <text class="d-text-low" x="513" y="110" text-anchor="middle">8.2</text>
    <text class="d-text-low" x="539" y="96" text-anchor="middle">9.7</text>
    <text class="d-text-low" x="41" y="224" text-anchor="middle">default</text>
    <text class="d-text-low" x="67" y="224" text-anchor="middle">random</text>
    <text class="d-text-low" x="93" y="224" text-anchor="middle">hash</text>
    <text class="d-text-low" x="119" y="224" text-anchor="middle">no hist.</text>
  </svg>
  <figcaption>Table 2 plus the ablations: patch masking and rank tokenisation cost 39–44 PR-AUC points when replaced, while dropping the historical block costs about 14; all ablation variants are single runs.</figcaption>
</figure>

The ablations isolate the design choices, each a single run against a five-seed default whose standard
deviation is the yardstick. Replacing patch masking with isolated-cell masking drops RI to +65.6 PR-AUC,
+15.9 recall and +7.3 pROC — the largest loss at the operating point. Replacing rank tokens with double
hashing into 8,192 shared embeddings (and 1.6M more parameters) gives +61.6, +19.8 and +8.2. Removing the
historical block gives +91.3, +21.5 and +9.7. Restricting the recent block to 14 days, by contrast,
raises PR-AUC to +115.0 while lowering recall to +23.8 and pROC to +10.7, which the paper reads as the
default winning at the operating point.

## Limits and failure modes

Absolute metrics, the baseline's score and the fraud prevalence are all withheld, so the +105% PR-AUC is
an effect size without a scale. A doubling of PR-AUC can matter a great deal or very little depending on
where it starts, and no reader can tell from this paper.

The baseline is a single run while Chopper is five seeds, and the ablations are single runs compared
against seed standard deviations. That is defensible for large gaps — the masking and hashing variants
are 39–44 PR-AUC points down — but the sequence-construction differences of 1–3 points at the operating
point sit close to the noise, and the time-capped variant actually beats the default on PR-AUC.

Fairness of the baseline comparison is better than usual but not complete. The GBDT gets the same
sequences through 300+ context features, which is the right control; however, Chopper's hyperparameters
are defaults and were not tuned, while the baseline's features and hyperparameters were cross-validated.
That asymmetry mostly works against Chopper, but it means "model class beats features" is entangled with
different tuning effort.

The two headline components are, in information terms, already in the baseline: identity-repetition and
fraud-history features are among its context features, and rank tokenization's own ablation is against
hashing, not against a no-repetition control. The result shows that exposing repetition as tokens is
better than exposing it as aggregates or hash collisions, not that the model discovered information the
baseline lacked.

Operationally, the paper reports training cost (14 + 3 hours on one A100) but no inference latency,
throughput or serving cost, despite real-time authorization being the setting. A 512-payment grid with
per-payment attribute attention is not obviously cheap, and no p99 is given.

Scope is one European PSP, one fraud definition (a report filed after the payment), and one month of
test data. There is no per-merchant breakdown, no calibration analysis, no threshold study beyond 1%
FPR, and no evidence that the gain survives a different prevalence or a different acquirer's traffic.

## What this changes

Identity repetition should be a token, not an embedding. Ranking values by frequency within the
sequence gives a fixed-size vocabulary, exact equality, and a `rank1` that means the same thing across
merchants — and the ablation shows the hash-embedding alternative loses about 40 PR-AUC points.

Mask the shortcuts, not the cells. In payment grids most values can be copied from the neighbouring
payment or recomputed from the same row, so span and group masking are what force information through
the summary tokens, which is the representation the fraud head later reads.

Control for context, not just for model class. Giving the tree baseline the same sequences as 300+
aggregates is the evaluation design other payment-model papers should copy; without it, a transformer
win is indistinguishable from simply seeing more history.

