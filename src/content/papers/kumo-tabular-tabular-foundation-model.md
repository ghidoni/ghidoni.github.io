---
title: 'NVIDIA Kumo Tabular: Pushing the Accuracy-Efficiency Frontier for Tabular Prediction'
authors:
  [
    'Jingang Qu',
    'Valter Hudovernik',
    'Martin Jurkovič',
    'Cedric Lorenz',
    'David Holzmüller',
    'Federico Lopez',
    'Dmitry Gordeev',
    'Akihiro Nitta',
    'Ramona Bendias',
    'Ardrian Wong',
    'Vedaant Jain',
    'Vignesh Kothapalli',
    'Gilberto Titericz Junior',
    'Jure Leskovec',
    'Matthias Fey',
  ]
year: 2026
link: 'https://arxiv.org/abs/2611.23001'
kind: paper
date: 2026-11-29
summary: 'An open tabular foundation model trained only on synthetic prior tables; first by point estimate on eight benchmarks, but Elo intervals overlap the runner-up on all six leaderboards.'
status: read
tags: ['architecture', 'training', 'foundations']
draft: false
---

The headline is familiar — a new tabular foundation model, first on eight leaderboards — and the paper
is careful about what that means. Kumo Tabular is a fully open family of 27M, 61M and 214M
parameters, pretrained only on synthetic tables, and its first places are point estimates: on all six
Elo leaderboards the 95% interval overlaps the best non-Kumo entry, and against LimiX-2 on TabArena the
head-to-head win rate is 49%. Efficiency is not in doubt. Prediction is 1.7× to 36× faster
than the runner-up, for per-checkpoint pretraining costs of 800 to 11,600 GPU-hours.

## Method

A table encoder turns each row into a fixed embedding by attending within columns and rows; an ICL
transformer then lets test rows read the labelled train rows and predict in one pass.

A cell token carries columns $j$, $j{+}1$ and $j{+}3$ of its row, missingness flags and, for train
rows, a label embedding; values become sine and cosine features at learned frequencies, projected by
column type. The table encoder alternates column and row attention four times (small) or six (medium
and large). Column attention goes through 128 or 256 learned inducing points that read only the
column's train cells, so its cost is linear in rows; row attention runs over cell tokens with RoPE, and
four readout tokens skip column attention to form the row embedding.

The ICL transformer adds label embeddings. Train rows attend only to one another, so their keys and
values are cached. Test rows read the first two key/value heads of the medium and large models — 2 of 8
and 2 of 16 — shrinking that cache 4× and 8×. A two-layer MLP maps each test row to ten logits or 999
quantiles; more than ten classes are split into ten-class subtasks.

The efficiency claim is structural, and it shows in the complexity:

$$
\text{fit}: O(n^2 + n\,m^2), \qquad \text{predict}: O(n + m^2)\ \text{per test row}
$$

with $n$ train rows and $m$ columns. When $m \ll \sqrt{n}$ the column count stops mattering. On one
H100 the large model fits tables of up to 100K rows in 24 GB with 100 features, and up to 200K rows in
80 GB with 500 features; the small model may attend to 280M cells, the larger ones 150M.

Pretraining uses the Kumo prior: a random structural causal model per table, values propagated through
a DAG by functions from eight families, then read out with noisy measurements, correlated feature
blocks, coarsened values, high-cardinality codes, heavy-tailed targets and six kinds of missingness. A
tree ensemble drops tables whose target cannot beat the mean and flags tables that are too easy. Three
stages — 1,024 rows, 400–10,240, 200–60,000, at most 100 features — with Muon for most weights and
AdamW for the rest, BF16 for classifiers and FP16 for regressors in stage one. The sizes take about
800, 3,600 and 11,600 GPU-hours on 8, 32 and 64 H100s.

<figure class="diagram">
  <svg viewBox="0 0 640 232" role="img" aria-label="Pipeline from cell tokens through an alternating column and row table encoder to cached train rows and test rows reading two key-value heads in the ICL transformer" data-pagefind-ignore>
    <defs>
      <marker id="kumo-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="var(--text-mid)" />
      </marker>
      <marker id="kumo-arr-accent" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="var(--accent)" />
      </marker>
    </defs>
    <text class="d-text-hi" x="320" y="22" text-anchor="middle">Row embedding, then in-context prediction</text>
    <rect class="d-box" x="16" y="64" width="132" height="56" rx="6" />
    <text class="d-text-hi" x="82" y="84" text-anchor="middle">cell token</text>
    <text class="d-text-low" x="82" y="100" text-anchor="middle">cols j, j+1, j+3</text>
    <text class="d-text-low" x="82" y="113" text-anchor="middle">+ missing flags + label</text>
    <line class="d-line" x1="148" y1="92" x2="172" y2="92" marker-end="url(#kumo-arr)" />
    <rect class="d-box-accent" x="178" y="64" width="152" height="56" rx="6" />
    <text class="d-text-accent" x="254" y="84" text-anchor="middle">table encoder</text>
    <text class="d-text-low" x="254" y="100" text-anchor="middle">column ⇄ row × K</text>
    <text class="d-text-low" x="254" y="113" text-anchor="middle">K = 4 (S) / 6 (M, L)</text>
    <line class="d-line" x1="330" y1="92" x2="354" y2="92" marker-end="url(#kumo-arr)" />
    <rect class="d-box" x="360" y="64" width="128" height="56" rx="6" />
    <text class="d-text-hi" x="424" y="84" text-anchor="middle">row embedding</text>
    <text class="d-text-low" x="424" y="100" text-anchor="middle">4 readout tokens</text>
    <text class="d-text-low" x="424" y="113" text-anchor="middle">skip column attn</text>
    <line class="d-line" x1="488" y1="92" x2="512" y2="92" marker-end="url(#kumo-arr)" />
    <rect class="d-box-accent" x="518" y="64" width="106" height="56" rx="6" />
    <text class="d-text-accent" x="571" y="84" text-anchor="middle">ICL attn</text>
    <text class="d-text-low" x="571" y="100" text-anchor="middle">train cached</text>
    <text class="d-text-low" x="571" y="113" text-anchor="middle">test → 2 KV</text>
    <path class="d-line-dashed" d="M 200 44 L 308 44" />
    <text class="d-text-low" x="254" y="38" text-anchor="middle">inducing points: O(rows)</text>
    <text class="d-text-low" x="16" y="160">train rows attend only to train rows, so KV is cached; test rows read 2 of 8 or 2 of 16 heads</text>
    <text class="d-text-low" x="16" y="180">output: 10 class logits or 999 quantiles · &gt;10 classes split into ten-class subtasks</text>
    <text class="d-text-low" x="320" y="216" text-anchor="middle">1.7× to 36× faster prediction than the runner-up</text>
  </svg>
  <figcaption>Most of the cost sits in a row embedding; making train rows self-attending and letting test rows read two key/value heads is what turns the ICL pass into a cached, cheap prediction.</figcaption>
</figure>

## Evidence

Eight benchmarks are evaluated with the released weights and no per-dataset tuning, and the large model
ranks first on each. Scores against each runner-up: TabArena Elo 1962 to 1952 (LimiX-2), TALENT 1633 to
1576, BeyondArena 1426 to 1376 (TabPFN-3.5), ScoringBench CRPS rank 1.84 to 4.96, STRABLE 0.8325 to
0.8190, MulTaBench 2227 to 2159, RamanBench 1558 to 1512, TabBench-Bio 1265 to 1198. The small and
medium models also place: 5/3/1 on TabArena and 6/2/1 on TALENT.

Those leads are thinner than the ranking suggests, and the paper says so. On all six Elo leaderboards
the 95% interval for the large model overlaps the strongest other entry. Paired exact sign tests favour
it against that entry on TALENT, ScoringBench, STRABLE and TabBench-Bio (unadjusted $p<0.05$), with 132–95,
68–33, 95–13 and 32–9 wins–losses; TabArena is 49% across splits, and MulTaBench is 40–40 with
$p=1.0$. Against TabPFN-3.5, which appears on all eight, the large model wins more comparisons than it
loses on every benchmark.

<figure class="diagram">
  <svg viewBox="0 0 640 340" role="img" aria-label="Dot and interval plot of Kumo Tabular-L against the strongest other entry on six Elo leaderboards, showing overlapping 95% intervals but higher point scores" data-pagefind-ignore>
    <text class="d-text-hi" x="320" y="22" text-anchor="middle">First by point estimate, overlapping intervals</text>
    <text class="d-text-low" x="320" y="40" text-anchor="middle">95% intervals · each benchmark on its own scale</text>
    <text class="d-text-hi" x="16" y="68">TabArena</text>
    <line class="d-grid" x1="150" y1="64" x2="595" y2="64" stroke-dasharray="3 5" />
    <line class="d-line-accent" x1="179.5" y1="58" x2="565.5" y2="58" />
    <circle class="d-cell-hi" cx="326.8" cy="58" r="4" />
    <line class="d-line-alt" x1="185.4" y1="70" x2="503.6" y2="70" />
    <circle class="d-cell-alt" cx="312.1" cy="70" r="4" />
    <text class="d-text-accent" x="334.8" y="62">1962</text>
    <text class="d-text-alt" x="320.1" y="80">1952</text>
    <text class="d-text-hi" x="16" y="114">TALENT</text>
    <line class="d-grid" x1="150" y1="110" x2="595" y2="110" stroke-dasharray="3 5" />
    <line class="d-line-accent" x1="317.8" y1="104" x2="546.4" y2="104" />
    <circle class="d-cell-hi" cx="434.5" cy="104" r="4" />
    <line class="d-line-alt" x1="198.6" y1="116" x2="388.3" y2="116" />
    <circle class="d-cell-alt" cx="295.9" cy="116" r="4" />
    <text class="d-text-accent" x="442.5" y="108">1633</text>
    <text class="d-text-alt" x="303.9" y="126">1576</text>
    <text class="d-text-hi" x="16" y="160">BeyondArena</text>
    <line class="d-grid" x1="150" y1="156" x2="595" y2="156" stroke-dasharray="3 5" />
    <line class="d-line-accent" x1="312.5" y1="150" x2="541.7" y2="150" />
    <circle class="d-cell-hi" cx="429.8" cy="150" r="4" />
    <line class="d-line-alt" x1="203.3" y1="162" x2="403.1" y2="162" />
    <circle class="d-cell-alt" cx="296.6" cy="162" r="4" />
    <text class="d-text-accent" x="437.8" y="154">1426</text>
    <text class="d-text-alt" x="304.6" y="172">1376</text>
    <text class="d-text-hi" x="16" y="206">MulTaBench</text>
    <line class="d-grid" x1="150" y1="202" x2="595" y2="202" stroke-dasharray="3 5" />
    <line class="d-line-accent" x1="302.1" y1="196" x2="562.6" y2="196" />
    <circle class="d-cell-hi" cx="418.6" cy="196" r="4" />
    <line class="d-line-alt" x1="182.4" y1="208" x2="454.2" y2="208" />
    <circle class="d-cell-alt" cx="308.6" cy="208" r="4" />
    <text class="d-text-accent" x="426.6" y="200">2227</text>
    <text class="d-text-alt" x="316.6" y="218">2159</text>
    <text class="d-text-hi" x="16" y="252">RamanBench</text>
    <line class="d-grid" x1="150" y1="248" x2="595" y2="248" stroke-dasharray="3 5" />
    <line class="d-line-accent" x1="311.3" y1="242" x2="543.0" y2="242" />
    <circle class="d-cell-hi" cx="425.8" cy="242" r="4" />
    <line class="d-line-alt" x1="202.0" y1="254" x2="423.2" y2="254" />
    <circle class="d-cell-alt" cx="306.1" cy="254" r="4" />
    <text class="d-text-accent" x="433.8" y="246">1558</text>
    <text class="d-text-alt" x="314.1" y="264">1512</text>
    <text class="d-text-hi" x="16" y="298">TabBench-Bio</text>
    <line class="d-grid" x1="150" y1="294" x2="595" y2="294" stroke-dasharray="3 5" />
    <line class="d-line-accent" x1="297.0" y1="288" x2="554.7" y2="288" />
    <circle class="d-cell-hi" cx="419.8" cy="288" r="4" />
    <line class="d-line-alt" x1="190.3" y1="300" x2="379.5" y2="300" />
    <circle class="d-cell-alt" cx="284.9" cy="300" r="4" />
    <text class="d-text-accent" x="427.8" y="292">1265</text>
    <text class="d-text-alt" x="292.9" y="310">1198</text>
    <circle class="d-cell-hi" cx="180" cy="328" r="4" />
    <text class="d-text-accent" x="189" y="332">Kumo Tabular-L</text>
    <circle class="d-cell-alt" cx="330" cy="328" r="4" />
    <text class="d-text-alt" x="339" y="332">strongest other entry</text>
  </svg>
  <figcaption>Table 4's Elo scores: the point estimates favour Kumo Tabular-L everywhere, but on every benchmark the 95% intervals overlap the strongest other entry, and on MulTaBench the paired comparison is 40–40.</figcaption>
</figure>

Efficiency holds up. Prediction is about 36× faster than LimiX-2 on TabArena
when both are timed on RTX PRO 6000 GPUs, and about 1.7× faster than TabPFN-3.5 on BeyondArena. All
three sizes sit on the accuracy–speed frontier of both benchmarks, and 1,000 test rows predict in under
four seconds at every measured shape.

The ablation is a bar chart; magnitudes are hard to quote. Query-key normalisation plus
SSMax in place of QASSMax stabilised training and cut a 100K-step run from 6.95 to 5.08 hours;
interleaving column and row attention is called the most significant architectural improvement. The
prior change is marginal (4.95 to 4.51 hours) but matters more with longer training. Stage 2 adds
65–170 Elo points and stage 3 at most 23; the stage-2 checkpoint matches the released model up to about
10K training rows.

## Limits and failure modes

The gap between the abstract and the evidence is the uncertainty section. "Ranks first on eight
benchmarks" is true of point estimates, but on TabArena the head-to-head against LimiX-2 is a coin flip
and on MulTaBench it is a tie. The abstract does not say the intervals overlap, and a reader who
stops there will overestimate the lead.

The protocol is soft: TabArena, BeyondArena and TALENT subsets were used for validation during
development, and the authors scored TALENT and TabBench-Bio themselves. They argue overfitting is
unlikely because Kumo Tabular also tops five benchmarks it did not develop on — reasonable, but not a
test. Elo is fit per leaderboard, so scores are not comparable across benchmarks, and the intervals
come from bootstrap resampling, not repeated training.

Speed carries hardware caveats. The 36× is matched on RTX PRO 6000; the 1.7× figure has no hardware
statement and no repeated timings or variance. Fit time includes processing train rows and prediction
covers test rows — not end-to-end decision latency.

Generalisation is uneven where industry use would notice. On BeyondArena's grouped splits the large
model ranks fourth, behind tuned RealMLP, TabM and LightGBM; beyond 100K training rows it ranks ninth.
Pretraining caps tables at 60K rows and 100 columns, so the wide-table wins on RamanBench and
TabBench-Bio come from a model that never saw that shape. The abstract's 150M-cell figure is the
smaller of the two: the small model handles 280M.

Two smaller things: more than ten classes are split into subtasks instead of predicted jointly, and
density-native methods still beat the quantile head on ScoringBench rules that score the predicted
density. Memory is reported but unexplained: at 200K rows and 100 features the small model needs
48 GiB of host memory, the medium 26, the large 51.

## What this changes

Synthetic priors are enough to top real tabular benchmarks. Kumo Tabular pretrains on no real data at
all, releases weights under an open licence and code under Apache 2.0, and still ranks first on eight
suites. If that holds, the data moat in tabular ML is the prior, not the corpus.

Efficiency is now an architectural axis. Self-attending train rows, two key/value heads for test rows
and a cached context turn the ICL pass into repeated cheap predictions; the split between quadratic fit
and linear predict makes the column count nearly free on tall tables. That pattern transfers to any
in-context model serving many small tables.

Report interval-first, not rank-first. The paper's internal honesty — all six intervals overlap, two
benchmarks are ties — is the standard the abstract should meet. Leaderboard rank without the interval
is a slogan.

## My take

