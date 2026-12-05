---
title: 'Your Spending Needs Attention: Modeling Financial Habits with Transformers'
authors:
  [
    'D. T. Braithwaite',
    'Misael Cavalcanti',
    'R. Austin McEver',
    'Hiroto Udagawa',
    'Daniel Silva',
    'Rohan Ramanath',
    'Felipe Meneses',
    'Arissa Yoshida',
    'Evan Wingert',
    'Matheus Ramos',
    'Brian Zanfelice',
    'Aman Gupta',
  ]
year: 2026
venue: 'KDD Workshop on Machine Learning in Finance'
link: 'https://arxiv.org/abs/2507.23267'
kind: preprint
date: 2026-11-17
summary: 'A causal transformer pretrained on compact transaction tokens, fused end-to-end with tabular features, buys 1.25% relative AUC over a LightGBM baseline in production.'
status: read
tags: ['transactions', 'architecture', 'training']
draft: false
---

Transaction histories are the richest signal in credit risk and the worst-used: production systems
compress months of spending into hand-built aggregates for gradient-boosted trees. nuFormer pretrains a
decoder-only transformer on tokenised transactions with next-token prediction, then fine-tunes it
end-to-end alongside the tabular stack it is meant to complement. The paper reports +1.25% relative
test AUC over a LightGBM baseline on a six-month default label, deployed to 100% of customers in one
NuBank market.

What makes it worth reading is that it is a deployment report rather than a leaderboard entry. The
ablation table is unflattering to the transformer in isolation, and the authors print it anyway.

## Method

A transaction is amount, date and description, and the contribution is mostly in how those become
tokens. Structured attributes get dedicated vocabulary items; only the description goes through BPE:

$$
\tau(t) = \big(\phi_{\text{sign}}, \phi_{\text{amt}}, \phi_{\text{month}}, \phi_{\text{day}}, \phi_{\text{weekday}}\big) \oplus \phi_{\text{BPE}}(v_{\text{desc}})
$$

Amounts are binned into 21 buckets, dates into 12 months, 31 days and 7 weekdays. Average cost is 14
tokens per transaction against roughly 55 serialised as text — the difference between about 146
transactions and 37 in a 2,048-token window.

<figure class="diagram">
  <svg viewBox="0 0 640 236" role="img" aria-label="A transaction encoded as five structured tokens plus BPE text compared with a JSON text serialisation, and the resulting number of transactions that fit in a 2048-token window" data-pagefind-ignore>
    <text class="d-text-hi" x="320" y="22" text-anchor="middle">One transaction, two token budgets</text>
    <rect class="d-box" x="16" y="40" width="300" height="80" rx="6" />
    <text class="d-text-hi" x="166" y="60" text-anchor="middle">structured</text>
    <rect class="d-box-accent" x="28" y="70" width="52" height="22" rx="4" />
    <text class="d-text-low" x="54" y="85" text-anchor="middle">SIGN</text>
    <rect class="d-box-accent" x="86" y="70" width="52" height="22" rx="4" />
    <text class="d-text-low" x="112" y="85" text-anchor="middle">AMT</text>
    <rect class="d-box-accent" x="144" y="70" width="52" height="22" rx="4" />
    <text class="d-text-low" x="170" y="85" text-anchor="middle">MON</text>
    <rect class="d-box-accent" x="202" y="70" width="52" height="22" rx="4" />
    <text class="d-text-low" x="228" y="85" text-anchor="middle">DAY</text>
    <rect class="d-box-accent" x="260" y="70" width="44" height="22" rx="4" />
    <text class="d-text-low" x="282" y="85" text-anchor="middle">WD</text>
    <text class="d-text-low" x="166" y="109" text-anchor="middle">+ BPE(descriptor)</text>
    <text class="d-text-accent" x="166" y="132" text-anchor="middle">≈14 tokens</text>
    <rect class="d-box" x="324" y="40" width="300" height="80" rx="6" />
    <text class="d-text-hi" x="474" y="60" text-anchor="middle">text serialisation</text>
    <text class="d-text-low" x="338" y="84">{"amount": 42.90, "date": ...</text>
    <text class="d-text-low" x="338" y="100">"desc": "market", ...}</text>
    <text class="d-text-alt" x="474" y="132" text-anchor="middle">≈55 tokens</text>
    <text class="d-text-low" x="16" y="160">transactions in a 2,048-token window</text>
    <text class="d-text-accent" x="140" y="182">structured</text>
    <rect class="d-box-accent" x="210" y="172" width="340" height="14" rx="3" />
    <text class="d-text-accent" x="558" y="183">≈146</text>
    <text class="d-text-alt" x="140" y="206">text</text>
    <rect class="d-box-alt" x="210" y="196" width="86" height="14" rx="3" />
    <text class="d-text-alt" x="304" y="207">≈37</text>
  </svg>
  <figcaption>Fourteen tokens per transaction versus about fifty-five as text is not a formatting detail: it decides whether the context holds 146 transactions or 37.</figcaption>
</figure>

Sequences are concatenated per member with separator tokens, then a causal transformer is pretrained
at ~500B tokens with no positional embeddings and FlashAttention. For a downstream task the last
non-padding token's hidden state is the user embedding — the only position that has seen the full
history — fed through an MLP.

**Joint Fusion** instead optimises the transformer and a DCNv2 network over 291 tabular features
together, with LoRA on the attention and projection layers to keep the 330M-parameter backbone
trainable:

$$
\hat{y} = \mathrm{MLP}\big([\,h_{\text{txn}} \;\|\; \mathrm{proj}(\mathrm{DCNv2}(x_{\text{tab}}))\,]\big)
$$

Getting there needed a neural net that matches LightGBM on tabular features alone (+0.08% relative),
which required PLR numerical embeddings and L2 on the cross layers.

## Evidence

The primary task is credit default: 203M training rows, 2M test rows, disjoint time periods, and a
binary label for being 65+ days late six months after the score date. All gains are relative AUC over
LightGBM on tabular features only. Late fusion reaches 0.97% — identical for LightGBM and DCNv2 heads —
and Joint Fusion reaches 1.25%.

<figure class="diagram">
  <svg viewBox="0 0 640 240" role="img" aria-label="Bar chart of relative AUC improvement over the LightGBM baseline for two late-fusion variants at 0.97 percent and joint fusion at 1.25 percent" data-pagefind-ignore>
    <text class="d-text-hi" x="320" y="22" text-anchor="middle">Relative test AUC over the tabular baseline</text>
    <line class="d-axis" x1="80" y1="190" x2="600" y2="190" />
    <line class="d-grid" x1="80" y1="140" x2="600" y2="140" stroke-dasharray="4 4" />
    <line class="d-grid" x1="80" y1="90" x2="600" y2="90" stroke-dasharray="4 4" />
    <line class="d-grid" x1="80" y1="40" x2="600" y2="40" stroke-dasharray="4 4" />
    <text class="d-text-low" x="72" y="194" text-anchor="end">0</text>
    <text class="d-text-low" x="72" y="144" text-anchor="end">0.5</text>
    <text class="d-text-low" x="72" y="94" text-anchor="end">1.0</text>
    <text class="d-text-low" x="72" y="44" text-anchor="end">1.5</text>
    <text class="d-text-low" x="44" y="115" transform="rotate(-90 44 115)" text-anchor="middle">percent</text>
    <rect class="d-box" x="120" y="93" width="90" height="97" rx="3" />
    <text class="d-text" x="165" y="85" text-anchor="middle">0.97</text>
    <text class="d-text-low" x="165" y="210" text-anchor="middle">late fusion</text>
    <text class="d-text-low" x="165" y="223" text-anchor="middle">LightGBM</text>
    <rect class="d-box" x="250" y="93" width="90" height="97" rx="3" />
    <text class="d-text" x="295" y="85" text-anchor="middle">0.97</text>
    <text class="d-text-low" x="295" y="210" text-anchor="middle">late fusion</text>
    <text class="d-text-low" x="295" y="223" text-anchor="middle">DCNv2</text>
    <rect class="d-box-accent" x="380" y="65" width="90" height="125" rx="3" />
    <text class="d-text-accent" x="425" y="57" text-anchor="middle">1.25</text>
    <text class="d-text-accent" x="425" y="210" text-anchor="middle">joint fusion</text>
    <text class="d-text-low" x="425" y="223" text-anchor="middle">nuFormer</text>
  </svg>
  <figcaption>Table 1: end-to-end fusion adds 0.28 points of relative AUC over the two-stage blends, which is the whole architectural claim of the paper.</figcaption>
</figure>

Scaling is shown mostly in figures: 24M parameters gives 0.37% and 330M gives 0.62% over the same
baseline, with context length 512/1024/2048 and fine-tuning data 5M→100M both trending up, the larger
model gaining more from each. None of those curves is tabulated.

The ablation, on 10M rows with 1,024 context, is relative to Joint Fusion itself. Tabular only lands at
−0.96% and transformer only at −2.83%, so neither modality carries the model alone; early fusion at
−0.51% is the cleanest evidence that end-to-end training beats concatenation. At matched transaction
counts the tokenisations are a wash (−0.36% for Joint Fusion at 352 context versus −0.37% for text-only
at 1,024). Pretrained knowledge does not rescue the text path: GPT-2 Medium reaches −0.91%, Qwen3 0.6B
and 4B reach −0.41% and −0.43% at 3.7× and 9× the training time.

Table 2 extends the recipe: +1.81% relative AUC on a second market, +2.23% on lending, +7.54% F1 on
income and +6.85% R² on spend prediction. Online, the model is credited with a 32% increase in a
long-term surrogate metric, roughly 3× a standard upgrade.

## Limits and failure modes

The 1.25% is relative, over a baseline that already includes bureau scores and 291 features, with no
confidence intervals, seed variance or significance test. On hundreds of millions of rows a small AUC
delta can be real and still be dwarfed by the modelling choices around it; the honest framing is a
modest addition to a strong baseline.

Deployment evidence is weaker than the abstract implies: labels take six months to mature, so there was
no A/B test, and the 32% figure is a surrogate compared against historical launches rather than a
randomised control. Figure 7 is the only defence against period-specific leakage, and it is a plot.
They did find a real leakage bug — Buy-Now-Pay-Later prepayments rewriting transaction timestamps —
worth more to a practitioner than the AUC table.

Appendix A slips: the text calls source B the least useful, while the table puts C at −111.64% and B at
−44.67% against the all-sources baseline. Percentages that size cannot be AUC changes, and the caption's
"shortfall reduction" is never defined. Read it as directional only: it is a story about context
contention, where a noisy source evicts informative transactions from a fixed window.

None of it is reproducible outside NuBank — proprietary data, no code, ~500B pretraining tokens — and
the claim that 90% of hand-crafted transaction features can be dropped without loss appears once, with
no table.

## What this changes

Train the fusion, not just the embedding. Joint fusion beats both late-fusion variants by 0.51 points
of the ablation's relative AUC, which is the difference between gradients reaching the transformer from
the tabular head and a two-stage blend where they cannot. Any sequence model bolted onto a feature
table faces the same choice.

Report tokens per event. Fourteen versus fifty-five looks like a formatting decision until it becomes
the difference between 146 transactions and 37 in a fixed context. The source ablation is really a
study of that budget being spent on the wrong events.

Borrowed world knowledge did not transfer. Qwen3 4B, at nine times the training time, scored below a
24M model trained from scratch; the comparison confounds the prior with the text tokenisation, which is
the point — neither rescued the text path.

## My take
