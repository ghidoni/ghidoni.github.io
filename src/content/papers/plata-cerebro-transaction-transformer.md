---
title: 'Inside Plata Cerebro: predict the next transaction, uncover credit risk'
authors: ['Victor Barbarich']
year: 2026
venue: 'Plata Tech blog'
link: 'https://plata.careers/article/inside-plata-cerebro'
kind: article
date: 2026-11-28
summary: 'A production transaction transformer for credit lines: 8.6 pp Gini over the risk stack, +90% uplift from pretraining, and five cross-fitted heirs aligned by a ring loss.'
status: read
tags: ['transactions', 'architecture', 'training', 'systems']
draft: false
---

Cerebro gen0 is a decoder-only transformer over raw credit-card events that adds 8.6 Gini points —
4.3 AUC points — to Plata's credit-line decision, measured out-of-time over the whole population.
The notable part is not the score. It is that the model replaced the hand-engineered behavioural
module rather than adding to it, and that Plata got one reusable, leakage-safe embedding out of five
cross-fitted models by aligning them to a shared ancestor. The post is also unusually candid about
the one place where its own method could leak.

## Method

Events are card transactions, incoming and outgoing transfers, billing items (fees, interest,
cashback), credit-limit changes and account restrictions, drawn from millions of accounts and
tokenised into "billions" of tokens.

Categorical values share a vocabulary of roughly 10,000 tokens, most of them defined by the triple of
source, field and value so the same string in two systems stays distinct; currency codes are reused
across event types. Rare values collapse to an "other" token and nulls get their own. Numerics take
two channels: 20 percentile buckets computed per source, field and event kind, plus a signed log of
the exact value so two amounts in the same bucket are still separable. Merchants and categories use
factorised embeddings of rank 32; the counterparty identifier is hashed into 4,096 buckets at rank
16, and only the bucket reaches the model.

An event encoder pools up to 16 attribute vectors with a learned query — the Set Transformer pooling
block — into a 384-dimensional vector, one mechanism covering all 148 source/field/kind combinations.
Above it, eight causal layers run over the event sequence with RoPE on real time: elapsed days and
the logarithm of seconds since the previous event, plus cyclic calendar features and learned
hour-of-day and weekday embeddings. Absolute dates are excluded.

Pretraining is next-action prediction over six event types the customer chose to perform. For each
eligible event the model predicts the next action type (six classes or none), its amount bucket,
merchant among the top 1,000, merchant category, and time to the next action. Fees, interest and
statements stay in the input but carry no loss.

Because position comes from intervals and there is no anchor token, a score with no new event between
two scoring dates is identical. That invariance is the pretraining win — one forward pass yields a
loss at every action — and the fine-tuning win: the label is read from the last five states before
the decision point as augmentation. It is also the dormancy bug, since a silent account keeps its
last score.

Fine-tuning is cross-fitted over five customer folds. All five models start from LUCA, a checkpoint
pretrained only on each account's first 28 days, before any target can mature; each then continues
pretraining and fine-tunes on four folds with LoRA at about 3% of parameters. A ring alignment loss
pulls neighbouring heirs together on the three folds they share. The reported head is the residual,
added to a frozen, calibrated application logit that the transformer never sees:

$$
\mathcal{L} = \mathrm{BCE}\big(\sigma(z_{\text{app}} + r_\theta(x)),\; y\big)
$$

A second, solo head is trained without the application score at all. Serving ships three artifacts per
account — solo score, residual and embedding — never the sum.

<figure class="diagram">
  <svg viewBox="0 0 640 250" role="img" aria-label="Five cross-fitted heirs around a shared LUCA checkpoint, linked in a ring by an alignment loss" data-pagefind-ignore>
    <text class="d-text-hi" x="320" y="24" text-anchor="middle">Five heirs, one ancestor, one honest score</text>
    <line class="d-line-dashed" x1="320" y1="52" x2="394" y2="106" />
    <line class="d-line-dashed" x1="394" y1="106" x2="366" y2="193" />
    <line class="d-line-dashed" x1="366" y1="193" x2="274" y2="193" />
    <line class="d-line-dashed" x1="274" y1="193" x2="246" y2="106" />
    <line class="d-line-dashed" x1="246" y1="106" x2="320" y2="52" />
    <circle class="d-box-accent" cx="320" cy="130" r="34" />
    <text class="d-text-accent" x="320" y="127" text-anchor="middle">LUCA</text>
    <text class="d-text-low" x="320" y="143" text-anchor="middle">28 days</text>
    <circle class="d-box" cx="320" cy="52" r="22" />
    <text class="d-text" x="320" y="56" text-anchor="middle">h1</text>
    <circle class="d-box" cx="394" cy="106" r="22" />
    <text class="d-text" x="394" y="110" text-anchor="middle">h2</text>
    <circle class="d-box" cx="366" cy="193" r="22" />
    <text class="d-text" x="366" y="197" text-anchor="middle">h3</text>
    <circle class="d-box" cx="274" cy="193" r="22" />
    <text class="d-text" x="274" y="197" text-anchor="middle">h4</text>
    <circle class="d-box" cx="246" cy="106" r="22" />
    <text class="d-text" x="246" y="110" text-anchor="middle">h5</text>
    <text class="d-text-low" x="16" y="236">each heir trains on 4 of 5 folds; the ring loss ties neighbours on shared folds</text>
  </svg>
  <figcaption>Cross-fitting gives honest scores; a shared ancestor and a ring loss keep the five embedding spaces comparable.</figcaption>
</figure>

## Evidence

The evaluation is out-of-time, on the first credit-line decision for every account, against the
production stack of application score plus behavioural module; the target is default at 60+ days past
due within six months. Plata reports 8.6 pp Gini and 4.3 pp AUC, rerun independently on statements
joined to the production scoring log rather than on the modelling sample. Two subsidiary claims
matter: transactions alone rank risk better than either component of the existing stack, and removing
the behavioural module once Cerebro is in place costs almost nothing.

Pretraining is credited with the largest single contribution: a 90% increase in Gini uplift against
the same architecture trained directly on default prediction. A change of pretraining heads — adding
merchant, dropping counterparty and exact amount — bought a further 5% of uplift. The residual head is
worth 55% more uplift than the solo head and matches, within noise, a heavier variant that feeds the
application features into the transformer. Five-fold ensembling beats any single heir.

There is no ablation table, no confidence interval, and no absolute Gini or AUC. The only absolute
quantity in the post is the 8.6 pp increment.

## Limits and failure modes

The headline cannot be sized by a reader. An uplift over a proprietary stack, measured on an unknown
number of accounts over an unstated period, with no interval, is compatible with a range of true
effects. "+90% uplift" is worse: it is a relative change in an increment, so if the supervised uplift
was small, the pretraining contribution is small in Gini points too. "Within noise" appears twice
without a noise estimate.

Model and compute are under-reported even for a blog: no parameter count, no training corpus size
beyond "billions" of tokens, no GPU count or hours, no pretraining window, no account counts, and no
description of the behavioural module being replaced. The 250,000 events per second on one GPU is a
forward-pass number with CUDA graphs, not a full serving cost.

The scoring invariance deserves more scrutiny than it gets. It is presented as a property and it is
also the reason dormant accounts go stale; the planned fix — synthetic clock events — is an
admission that the current input has no representation of the present. A model that cannot see the
gap between the last event and today is not fully time-aware, only event-aware.

The alignment caveat is the sharpest thing in the post. Heir 3 never trains on fold 3, but its ring
neighbours do, and the alignment loss pulls heir 3 toward them; the loss is taken only on shared
folds, but information can in principle flow through the shared loss. Plata says its checks found no
evidence and that it concerns only out-of-fold scores used to train downstream models, not the
out-of-time results reported. Honest, and correctly scoped. It is also an unresolved
guarantee, and a reviewer should treat the downstream training scores as the weakest artifact in the
system.

## What this changes

Train the increment, not the score. Keeping the incumbent out of the network, adding it at the output
and taking the loss on the sum gives a sequence model that improves a scorecard without a big-bang
migration, and it keeps the standalone head honest as a consequence. This is the most portable idea
in the post, and it is cheap to test in any risk stack.

Cross-fitting alone is not enough for a reusable embedding. Five folds give five coordinate systems,
and a downstream model trained on the mixture learns the fold instead of the customer. A shared
ancestor checkpoint plus a ring alignment loss is a practical fix, and the leakage question it raises
— bounding information flow through a shared objective — is a real open problem, not a formality.

Serving should be an as-of feature store, not a model file. Recomputing scores as events land, storing
them with their decision time and exposing an as-of join is what lets teams outside the modelling
group build without reasoning about folds or leakage. That, more than the architecture, is why the
model shipped.

## My take
