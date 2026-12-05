---
title: 'FATA-Trans: Field And Time-Aware Transformer for Sequential Tabular Data'
authors:
  [
    'Dongyu Zhang',
    'Liang Wang',
    'Xin Dai',
    'Shubham Jain',
    'Junpeng Wang',
    'Yujie Fan',
    'Chin-Chia Michael Yeh',
    'Yan Zheng',
    'Zhongfang Zhuang',
    'Wei Zhang',
  ]
year: 2023
venue: 'CIKM'
link: 'https://arxiv.org/abs/2310.13818'
kind: paper
date: 2026-11-28
summary: 'Hoists static fields out of the per-record encoder and blends order with elapsed time in the position embedding; wins three benchmarks by small margins, without error bars.'
status: read
tags: ['architecture', 'position-encoding', 'transactions']
draft: false
---

TabBERT-style models pay for static fields twice: they replicate an unchanging card type or issuer
into every row, and then let masked-language pre-training copy a masked static token from the
neighbouring rows instead of learning from behaviour. FATA-Trans fixes both by encoding static fields
once, in a separate transformer, and prepending a single static token to the sequence. It also makes
the position embedding a learnable blend of row index and elapsed time. The gains are real but small:
0.0007 AUC on the synthetic transaction set, 0.009 on Amazon Movies, 0.011 on Electronics, with no
seeds or confidence intervals.

## Method

A window is ten consecutive records, $X = [x_0, \dots, x_{l-1}]$, each holding $n_s$ static fields and
$n_d$ dynamic ones. Static values are constant inside the window; $t_i$ is the elapsed time from the
first record.

Two field transformers run at the first level. The static transformer encodes $[u^{s,0}, \dots]$ once
per window, producing $TE_S$; the dynamic transformer runs per record and produces $TE_{D,i}$. Both
tokenise raw values into per-field vocabularies, quantising numerics the way TabBERT does, and both
are trained with 15% random masking.

The second level, FATA-BERT, is a BERT-base stack over $l+1$ inputs. Each input is the sum of a record
embedding, a field-type embedding (static versus dynamic, learned), and a time-aware position
embedding. The position is a scalar that mixes order and time before the sinusoid:

$$
\mathrm{TPos}(i) = w_p\, i + w_t\, t_i + b, \qquad
p_{(i,j)} = \sin\!\left(\frac{\mathrm{TPos}(i)}{10000^{2j/d}}\right) \ \text{or} \ \cos(\cdot)
$$

with $w_p$, $w_t$ and $b$ trained. Static fields use position zero. Masked-token cross-entropy is
computed only on masked positions, over the static token plus every dynamic token.

Downstream, a linear head reads the concatenated sequence embeddings. Pre-training is three epochs
with the TabBERT settings, on one A100; the reported times are 2d12h against 3d11h for the synthetic
transaction corpus, 6h33m against 11h for Amazon Movies, and 1d3h against 2d13h for Electronics. Model
width, depth and parameter counts are not reported, and the pre-training learning rate is only
described as TabBERT's.

## Evidence

Three evaluations: a synthetic credit-card transaction set (24.4M transactions, 2,000 users, 6,139
cards, 1991–2020, time-split at 2018) with an anomaly label; and Amazon 5-core Movies and TV (3.41M
reviews) and Electronics (6.74M reviews), where the task is to predict whether the last review in a
ten-review window is high or low. Windows are ten records with stride 5 in training and 1 in test.
Negatives are downsampled to 20:1 for the transaction task.

Against LightGBM, a one-layer 256-unit GRU and TabBERT, FATA-Trans wins every cell of Table 1. The
synthetic set is 0.9992 against 0.9985 for TabBERT, 0.9866 for the GRU and 0.9624 for LightGBM.
Amazon Movies is 0.8057 against 0.7964, 0.7634 and 0.7593; Electronics 0.7206 against 0.7098, 0.7040
and 0.6962. TabBERT was given the time interval as a dynamic field so that the comparison isolates the
architecture rather than access to time.

The ablation (Table 3) is where the paper tells you most. Removing the time-aware position embedding
costs 0.0010, 0.0021 and 0.0098 across the three datasets; removing the static-field design costs
0.0026, 0.0019 and 0.0032. Removing pre-training costs 0.0022 on synthetic, 0.0238 on Movies and
0.0134 on Electronics. On Movies and Electronics, in other words, switching pre-training off costs
more than the entire architectural change buys, and the gap to TabBERT is smaller than the
pre-training effect.

<figure class="diagram">
  <svg viewBox="0 0 640 260" role="img" aria-label="Grouped bars of pretraining hours on one A100 for TabBERT and FATA-Trans across three datasets" data-pagefind-ignore>
    <text class="d-text-hi" x="320" y="22" text-anchor="middle">Pretraining time on one A100</text>
    <line class="d-axis" x1="80" y1="200" x2="600" y2="200" />
    <line class="d-grid" x1="80" y1="150" x2="600" y2="150" stroke-dasharray="3 5" />
    <line class="d-grid" x1="80" y1="100" x2="600" y2="100" stroke-dasharray="3 5" />
    <line class="d-grid" x1="80" y1="50" x2="600" y2="50" stroke-dasharray="3 5" />
    <text class="d-text-low" x="72" y="204" text-anchor="end">0</text>
    <text class="d-text-low" x="72" y="154" text-anchor="end">30h</text>
    <text class="d-text-low" x="72" y="104" text-anchor="end">60h</text>
    <text class="d-text-low" x="72" y="54" text-anchor="end">90h</text>
    <rect class="d-box-alt" x="90" y="62" width="36" height="138" rx="3" />
    <rect class="d-box-accent" x="130" y="100" width="36" height="100" rx="3" />
    <rect class="d-box-alt" x="270" y="182" width="36" height="18" rx="3" />
    <rect class="d-box-accent" x="310" y="189" width="36" height="11" rx="3" />
    <rect class="d-box-alt" x="450" y="98" width="36" height="102" rx="3" />
    <rect class="d-box-accent" x="490" y="155" width="36" height="45" rx="3" />
    <text class="d-text" x="128" y="230" text-anchor="middle">synthetic</text>
    <text class="d-text" x="308" y="230" text-anchor="middle">movies</text>
    <text class="d-text" x="488" y="230" text-anchor="middle">electronics</text>
    <rect class="d-box-alt" x="300" y="34" width="12" height="12" rx="2" />
    <text class="d-text-low" x="318" y="45">TabBERT</text>
    <rect class="d-box-accent" x="400" y="34" width="12" height="12" rx="2" />
    <text class="d-text-low" x="418" y="45">FATA-Trans</text>
  </svg>
  <figcaption>Removing replicated static fields cuts pretraining time by 28% to 56% across the three datasets, the clearest measured effect in the paper.</figcaption>
</figure>

## Limits and failure modes

Every number is a single run. There are no seeds, no standard deviations, no confidence intervals and
no significance tests, and the differences being claimed are 0.001–0.011 AUC. The synthetic set sits
at a ceiling that all transformer variants reach (0.9966 or better, including the no-pretraining
ablation), so it cannot discriminate between designs at all; it is reported as the anomaly-detection
result because that is the motivating task, not because it is informative.

AUC is the only metric, on a task whose positives were downsampled 20:1. For anomaly detection the
quantity that matters is precision at an operating point, and PR-AUC is not reported, so the reader
cannot tell what the 0.9992 means in alerts reviewed.

The static-field ablation changes three things at once — it removes the static transformer, removes
the field-type embedding and re-replicates the fields — so it cannot attribute the gain to the
embedding the paper argues for. The time ablation keeps the interval as a dynamic field, so it
measures the encoding scheme rather than the information, which the authors say.

The position encoding itself has a design flaw the paper does not discuss. A single scalar
$w_p i + w_t t_i + b$ is not injective: two records can share a position while differing in both
order and elapsed time, so a dense burst and a sparse stretch with the same blend become
indistinguishable. Since $t_i$ is cumulative from the window start and therefore strongly correlated
with $i$, this may rarely bite, but it is one line of code to avoid by keeping order and time as
separate additive terms.

The Amazon evaluation is also softer than it looks. Ratings are in the input sequence, and the static
features are aggregates of the same rating history — average rating, share of low ratings, share of
high ratings — so the task is largely a continuation of the user's own prior ratings, which is
legitimate but flatters every model. The windows are ten records, so nothing here tests the long-range
temporal behaviour the motivation leans on. Two of the three benchmarks are the same corpus in
different categories, which makes "three datasets" a stretch.

Baselines are thin. LightGBM keeps its defaults apart from learning rate and rounds, and there is no
modern sequential-tabular competitor besides TabBERT. Parameters, FLOPs and pretraining settings for
FATA-Trans are not reported, so the training-time comparison (which is plausible — removing
replicated static tokens should help) cannot be separated from model size. Code is released; the
datasets are public.

## What this changes

Hoisting invariant fields out of the per-record encoder is the right default for event logs. It
shrinks the sequence, removes an MLM shortcut where a masked static token is copied from adjacent
rows, and lets one token carry the account context. That part of the design is independent of any
result in this paper.

Do not collapse order and time into one scalar position. A learnable linear blend is cheap and can
learn to ignore time, but it admits collisions; two additive encodings or a 2-D rotary position avoid
them for the same cost. Anyone borrowing this should split the term.

Benchmarks near a ceiling measure nothing, and anomaly detection needs precision-aware metrics.
A gain from 0.9985 to 0.9992 on synthetic data, with single runs and no PR-AUC, is not evidence that
should change a practitioner's default.

## My take

