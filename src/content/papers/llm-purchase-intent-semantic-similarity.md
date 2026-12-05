---
title: 'LLMs Reproduce Human Purchase Intent via Semantic Similarity Elicitation of Likert Ratings'
authors:
  [
    'Benjamin F. Maier',
    'Ulf Aslak',
    'Luca Fiaschi',
    'Nina Rismal',
    'Kemble Fletcher',
    'Christian C. Luhmann',
    'Robbie Dow',
    'Kli Pappas',
    'Thomas V. Wiecki',
  ]
year: 2025
link: 'https://arxiv.org/abs/2510.08338'
kind: preprint
date: 2026-12-05
summary: 'Eliciting free text and mapping it to Likert scores via anchor embeddings fixes LLM response distributions; ranking reaches 90% of human test–retest, but only with personas.'
status: read
tags: ['evaluation', 'synthetic-data']
draft: false
---

The interesting claim is not that LLMs can answer surveys but that their bad answers are an artefact of
the question format. Asked for a number from 1 to 5, GPT-4o and Gemini collapse onto 3 and almost never
say 1 or 5; asked for a sentence and mapped back onto the scale through embedding similarity to five
anchor statements, the same models produce human-looking histograms (KS similarity 0.88 and 0.80) and
recover about 90% of human test–retest reliability in ranking concepts. The fix is an elicitation trick,
and the paper is honest that it is one — except in the abstract, where a "KS > 0.85" claim holds for
only one of the two models.

## Method

The data are 57 consumer surveys on personal-care concepts from one company, 150–400 US participants
each, 9,300 in total, with a five-point purchase-intent question. Real mean purchase intent is 4.0 and
narrow: 0.1 standard deviation across surveys in the main text, 0.2 in the appendix — the paper
reports both.

Two metrics carry the argument. Distributional similarity is $1-\mathrm{KS}(F^x,F^y)$, the complement
of the Kolmogorov–Smirnov distance between real and synthetic response CDFs. Concept ranking is a
Pearson correlation of mean purchase intent across the 57 concepts, divided by the correlation a real
half-sample reaches against the other half in a simulated retest (2,000 random splits). That quotient,
correlation attainment $\rho$, is the paper's headline: 90% means the synthetic panel ranks concepts
almost as consistently as a second human cohort would.

The elicitation method, semantic similarity rating (SSR), never asks the model for a number. A synthetic
consumer is a persona — demographics plus the concept slide — prompted to answer how likely they are to
buy. The answer is free text. It is embedded, along with five anchor statements that each express a
point on the Likert scale, and the similarities become a distribution:

$$
p_{c,i}(r) \propto \gamma(\sigma_{r,i}, t_c) - \min_{r'} \gamma(\sigma_{r',i}, t_c) + \epsilon\,\delta_{\ell,r},
\qquad \sum_{r=1}^{5} p_{c,i}(r) = 1
$$

with $\gamma$ the cosine similarity between response $t_c$ and anchor $\sigma_r$ in set $i$, and $\ell$
the least similar anchor. Subtracting the minimum matters: the spread between "very unlikely" and
"very likely" is small in embedding space, so without it the distribution is nearly flat. With
$\epsilon=0$ exactly one rating receives zero probability, a structural artefact the authors
acknowledge without removing. Six anchor sets are averaged per response, embeddings come from
text-embedding-3-small, and the temperature-like exponent $T$ and offset $\epsilon$ are left at 1 and
0 throughout.

<figure class="diagram">
  <svg viewBox="0 0 640 260" role="img" aria-label="Pipeline from persona and product concept through a free-text answer and its embedding to cosine similarity against five anchor statements, producing a Likert probability distribution" data-pagefind-ignore>
    <defs>
      <marker id="ssr-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="var(--text-mid)" />
      </marker>
    </defs>
    <text class="d-text-hi" x="320" y="22" text-anchor="middle">From a sentence to a Likert distribution</text>
    <rect class="d-box" x="16" y="56" width="150" height="52" rx="6" />
    <text class="d-text-hi" x="91" y="76" text-anchor="middle">persona + concept</text>
    <text class="d-text-low" x="91" y="93" text-anchor="middle">demographics · slide</text>
    <line class="d-line" x1="166" y1="82" x2="190" y2="82" marker-end="url(#ssr-arr)" />
    <rect class="d-box" x="196" y="56" width="140" height="52" rx="6" />
    <text class="d-text-hi" x="266" y="76" text-anchor="middle">free-text answer</text>
    <text class="d-text-low" x="266" y="93" text-anchor="middle">"probably, price is fine"</text>
    <line class="d-line" x1="336" y1="82" x2="360" y2="82" marker-end="url(#ssr-arr)" />
    <rect class="d-box" x="366" y="56" width="120" height="52" rx="6" />
    <text class="d-text-hi" x="426" y="76" text-anchor="middle">embedding</text>
    <text class="d-text-low" x="426" y="93" text-anchor="middle">3-small</text>
    <line class="d-line" x1="486" y1="82" x2="510" y2="82" marker-end="url(#ssr-arr)" />
    <rect class="d-box-accent" x="516" y="56" width="108" height="52" rx="6" />
    <text class="d-text-accent" x="570" y="76" text-anchor="middle">cosine vs</text>
    <text class="d-text-accent" x="570" y="93" text-anchor="middle">5 anchors ×6</text>
    <line class="d-line" x1="570" y1="108" x2="570" y2="138" marker-end="url(#ssr-arr)" />
    <rect class="d-box" x="196" y="144" width="428" height="40" rx="6" />
    <text class="d-text-low" x="410" y="169" text-anchor="middle">subtract the least similar anchor · normalise · average the six sets</text>
    <line class="d-line" x1="320" y1="184" x2="320" y2="204" marker-end="url(#ssr-arr)" />
    <rect class="d-box-accent" x="230" y="222" width="30" height="8" rx="2" />
    <rect class="d-box-accent" x="276" y="206" width="30" height="24" rx="2" />
    <rect class="d-box-accent" x="322" y="194" width="30" height="36" rx="2" />
    <rect class="d-box-accent" x="368" y="200" width="30" height="30" rx="2" />
    <rect class="d-box-accent" x="414" y="212" width="30" height="18" rx="2" />
    <text class="d-text-low" x="245" y="246" text-anchor="middle">1</text>
    <text class="d-text-low" x="291" y="246" text-anchor="middle">2</text>
    <text class="d-text-low" x="337" y="246" text-anchor="middle">3</text>
    <text class="d-text-low" x="383" y="246" text-anchor="middle">4</text>
    <text class="d-text-low" x="429" y="246" text-anchor="middle">5</text>
  </svg>
  <figcaption>The model never emits a rating: the distribution comes from where its sentence sits relative to five anchors, which is why the histogram can look human while the ranking signal still depends on the persona.</figcaption>
</figure>

## Evidence

Direct rating (DLR) is the baseline and it fails on distributions: $\rho \approx 80\%$ for both models
but KS similarity 0.26 for GPT-4o and 0.39 for Gemini, with the mass parked on 3. Follow-up rating
(FLR), where the same model reads its own sentence as a "Likert rating expert", improves both: 84.7%
and KS 0.72 for GPT-4o, 92.1% and KS 0.59 for Gemini. SSR is the best distributional method at 0.88
and 0.80, with attainment 90.2% and 90.6%; choosing the single best anchor set per model gives 91.9%
at 0.82 for GPT-4o and 92.4% at 0.82 for Gemini.

<figure class="diagram">
  <svg viewBox="0 0 640 250" role="img" aria-label="Scatter plot of distributional similarity against correlation attainment for direct, follow-up and semantic similarity rating in two models, with a vertical line at 0.85 KS similarity" data-pagefind-ignore>
    <text class="d-text-hi" x="320" y="20" text-anchor="middle">Distribution realism against concept ranking</text>
    <line class="d-axis" x1="100" y1="210" x2="600" y2="210" />
    <line class="d-axis" x1="100" y1="50" x2="100" y2="210" />
    <line class="d-grid" x1="100" y1="170" x2="600" y2="170" stroke-dasharray="3 5" />
    <line class="d-grid" x1="100" y1="130" x2="600" y2="130" stroke-dasharray="3 5" />
    <line class="d-grid" x1="100" y1="90" x2="600" y2="90" stroke-dasharray="3 5" />
    <line class="d-grid" x1="100" y1="50" x2="600" y2="50" stroke-dasharray="3 5" />
    <line class="d-line-dashed" x1="533" y1="44" x2="533" y2="210" />
    <text class="d-text-low" x="529" y="40" text-anchor="end">0.85</text>
    <text class="d-text-low" x="92" y="214" text-anchor="end">75</text>
    <text class="d-text-low" x="92" y="174" text-anchor="end">80</text>
    <text class="d-text-low" x="92" y="134" text-anchor="end">85</text>
    <text class="d-text-low" x="92" y="94" text-anchor="end">90</text>
    <text class="d-text-low" x="92" y="54" text-anchor="end">95</text>
    <text class="d-text-low" x="100" y="226" text-anchor="middle">0.2</text>
    <text class="d-text-low" x="233" y="226" text-anchor="middle">0.4</text>
    <text class="d-text-low" x="367" y="226" text-anchor="middle">0.6</text>
    <text class="d-text-low" x="500" y="226" text-anchor="middle">0.8</text>
    <text class="d-text-low" x="350" y="244" text-anchor="middle">KS similarity</text>
    <text class="d-text-low" x="44" y="130" transform="rotate(-90 44 130)" text-anchor="middle">attainment (%)</text>
    <circle class="d-cell-alt" cx="140" cy="156" r="4.5" />
    <text class="d-text-alt" x="148" y="152">4o DLR</text>
    <circle class="d-cell-alt" cx="227" cy="168" r="4.5" />
    <text class="d-text-alt" x="235" y="174">2f DLR</text>
    <circle class="d-cell-alt" cx="447" cy="132" r="4.5" />
    <text class="d-text-alt" x="455" y="128">4o FLR</text>
    <circle class="d-cell-alt" cx="360" cy="73" r="4.5" />
    <text class="d-text-alt" x="368" y="68">2f FLR</text>
    <circle class="d-cell-hi" cx="553" cy="88" r="4.5" />
    <text class="d-text-accent" x="561" y="84">4o SSR</text>
    <circle class="d-cell-hi" cx="500" cy="85" r="4.5" />
    <text class="d-text-accent" x="508" y="100">2f SSR</text>
  </svg>
  <figcaption>SSR buys distributional realism: both models move right of their direct and follow-up variants, but Gemini's 0.80 sits below the 0.85 the abstract claims, and its best ranking comes from follow-up rating, not SSR.</figcaption>
</figure>

Removing demographics is the sharpest result in the paper. With no persona, distributions stay
realistic — KS 0.91 for both models — while attainment collapses to 47.4% for GPT-4o (text stimulus)
and 15.5% for Gemini (image stimulus), against 92% with personas. The model that is not told who it is
becomes positive about everything and stops discriminating between concepts; a validation that only
checked marginals would call that a success.

A LightGBM trained on demographics and concept attributes, with half the surveys held out, reaches
$\rho = 64.6 \pm 1.0\%$ and KS $0.797 \pm 0.002$ — below zero-shot SSR on both. The relevance question
reverses the ordering: SSR reaches 82% attainment at KS 0.81, FLR 91% at KS 0.62.

## Limits and failure modes

The abstract's "KS > 0.85" is true for GPT-4o (0.88) and false for Gemini-2.0-flash (0.80 averaged over
anchor sets, 0.82 for its best set). Since the abstract states the reliability and KS numbers without
naming a model, a reader will attribute both to the method rather than to one model's anchor luck.

The anchor sets were written and then optimised for these 57 surveys, which the authors say plainly.
That makes the evaluation partly an in-sample result for the mapping: there is no held-out concept
set, and the spread between the average set and the best set (0.88 versus 0.82 KS on the same model)
is the size of the anchor-set effect.

Statistically, $\rho$ is a ratio of two noisy correlations over 57 concept means whose real values
span about 0.1–0.2 standard deviation. No confidence intervals are reported for the main attainment
or KS figures; the intervals that do appear are standard errors in the demographic strata and in the
LightGBM appendix. Two samples per prompt, and no repeated runs reported. A ranking can also look fine while the
distribution is wrong: direct rating on the text stimulus has $\rho = 89.6\%$ with KS 0.36, which is
exactly the failure the paper sets out to fix and a warning against reporting attainment alone.

The evidence is aggregate: distributions per survey and mean intent per concept, never individual
responses, so nothing here says a synthetic respondent approximates the person it impersonates. The
domain is one category from one company in one market, and the authors tie validity to the LLM's
training exposure to that category — a condition that will not hold for a new product category.

Smaller gaps: cost is not reported despite the "inexpensive" claim; the qualitative comparison ("far
richer" feedback) is illustrated with examples and no coding scheme; and the SSR mapping forces one
Likert value to probability zero at $\epsilon=0$, which is a modelling artefact rather than a finding.

## What this changes

Elicitation is part of the instrument. The same model, same data and same question produce KS 0.26 or
0.88 depending only on whether it is asked for a number or a sentence; any evaluation of synthetic
respondents that fixes one prompt format is measuring the format as much as the model.

Validate against a ceiling and report both axes. Correlation attainment against simulated test–retest
is a better target than raw correlation, but it must travel with distributional similarity — the paper
has configurations that win on one and lose badly on the other, which is why the two-axis view is the
honest summary.

Personas are what carry the signal. Without demographic conditioning the marginals still look right and
the ranking collapses to 15–47%; a synthetic panel validated only on marginal fit would ship with no
discriminative power.

## My take

