---
title: 'Muon is Scalable for LLM Training'
authors:
  [
    'Jingyuan Liu',
    'Jianlin Su',
    'Xingcheng Yao',
    'Zhejun Jiang',
    'Guokun Lai',
    'Yulun Du',
    'Yidao Qin',
    'Weixin Xu',
    'Enzhe Lu',
    'Junjie Yan',
    'Yanru Chen',
    'Huabin Zheng',
    'Yibo Liu',
    'Shaowei Liu',
    'Bohong Yin',
    'Weiran He',
    'Han Zhu',
    'Yuzhi Wang',
    'Jianzhou Wang',
    'Mengnan Dong',
    'Zheng Zhang',
    'Yongsheng Kang',
    'Hao Zhang',
    'Xinran Xu',
    'Yutao Zhang',
    'Yuxin Wu',
    'Xinyu Zhou',
    'Zhilin Yang',
  ]
year: 2025
link: 'https://arxiv.org/abs/2502.16982'
kind: preprint
date: 2026-12-06
summary: 'Adding weight decay and a shape-corrected update scale makes Muon train a 16B MoE on 5.7T tokens at roughly half the compute of AdamW in a fitted scaling law.'
status: read
tags: ['training', 'systems']
draft: false
---

Muon's orthogonalised update worked on small models and then quietly stopped helping at scale, and the
fix is not a new algorithm. The update's RMS depends on the matrix shape — $1/\sqrt{\max(A,B)}$ — so a
wide MLP receives vanishing updates while a narrow head receives oversized ones, and the original
optimizer had no weight decay to stop weights drifting out of bf16 range. Scaling the update by
$\sqrt{\max(A,B)}$ and adding decoupled decay makes Muon reusable with AdamW's own learning rate, and a
fitted scaling law puts it at 52% of AdamW's compute for the same loss.

## Method

Muon keeps a momentum buffer, orthogonalises it with a Newton–Schulz iteration, and applies the result
as the update. Orthogonalisation prevents the weight from moving along a few dominant singular
directions; the coefficients ($a=3.4445$, $b=-4.7750$, $c=2.0315$) are the original ones, and five
iterations are used because ten buy accuracy that does not show up in loss.

Two changes turn this into a large-model optimizer. The first is decoupled weight decay, which the
original implementation omitted; without it, the weight and layer-output RMS grow past the useful bf16
range. The second is a per-matrix scale. For a full-rank $[A,B]$ matrix the orthogonalised update has
RMS $\sqrt{1/\max(A,B)}$, so the update is multiplied by $\sqrt{\max(A,B)}$ and by 0.2 to land in
AdamW's empirical 0.2–0.4 RMS band:

$$
\mathbf{W}_t = \mathbf{W}_{t-1} - \eta_t\left(0.2\,\mathbf{O}_t\sqrt{\max(A,B)} + \lambda\mathbf{W}_{t-1}\right)
$$

where $\mathbf{O}_t$ is the orthogonalised momentum. With that scaling the learning rate and decay
tuned for AdamW transfer directly, which is what makes the recipe portable rather than a new tuning
problem. Non-matrix parameters — RMSNorm, embeddings, the LM head — remain on AdamW.

<figure class="diagram">
  <svg viewBox="0 0 640 250" role="img" aria-label="Flow from gradient momentum through Newton-Schulz orthogonalisation and the shape-dependent rescaling to the weight update, with weight decay entering at the final step" data-pagefind-ignore>
    <defs>
      <marker id="muon-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="var(--text-mid)" />
      </marker>
      <marker id="muon-arr-accent" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="var(--accent)" />
      </marker>
    </defs>
    <text class="d-text-hi" x="320" y="22" text-anchor="middle">Two small changes to the Muon step</text>
    <rect class="d-box" x="16" y="52" width="130" height="52" rx="6" />
    <text class="d-text-hi" x="81" y="72" text-anchor="middle">momentum</text>
    <text class="d-text-low" x="81" y="89" text-anchor="middle">μ M + ∇L</text>
    <line class="d-line" x1="146" y1="78" x2="170" y2="78" marker-end="url(#muon-arr)" />
    <rect class="d-box" x="176" y="52" width="136" height="52" rx="6" />
    <text class="d-text-hi" x="244" y="72" text-anchor="middle">Newton–Schulz</text>
    <text class="d-text-low" x="244" y="89" text-anchor="middle">5 steps · orthogonal</text>
    <line class="d-line" x1="312" y1="78" x2="336" y2="78" marker-end="url(#muon-arr)" />
    <rect class="d-box-accent" x="342" y="52" width="150" height="52" rx="6" />
    <text class="d-text-accent" x="417" y="72" text-anchor="middle">× 0.2 √max(A,B)</text>
    <text class="d-text-low" x="417" y="89" text-anchor="middle">shape correction</text>
    <line class="d-line" x1="492" y1="78" x2="516" y2="78" marker-end="url(#muon-arr)" />
    <rect class="d-box-accent" x="522" y="52" width="102" height="52" rx="6" />
    <text class="d-text-accent" x="573" y="72" text-anchor="middle">+ λW</text>
    <text class="d-text-low" x="573" y="89" text-anchor="middle">decay</text>
    <text class="d-text-low" x="16" y="140">without it: RMS ∝ 1/√max(A,B), so a [H,4H] MLP update is half the size of a [H,H] update</text>
    <text class="d-text-low" x="16" y="162">with it: Muon's update RMS ≈ 0.2, matching AdamW, so its LR and weight decay transfer unchanged</text>
    <text class="d-text-low" x="16" y="200">non-matrix parameters (RMSNorm, embedding, LM head) stay on AdamW</text>
  </svg>
  <figcaption>Muon's shape-dependent update norm is the hidden scaling bug: correcting it by √max(A,B) and adding decay is what lets one learning rate work across an MLP, a KV head and a router.</figcaption>
</figure>

Distributed Muon keeps the ZeRO-1 partition of optimizer state and adds a DP gather before the
Newton–Schulz step and an all-gather after it, so each rank orthogonalises a full matrix and discards
all but its slice. It stores one momentum buffer against AdamW's two, and communication is estimated
at 1–1.25× AdamW's; the optimizer's end-to-end latency is 1–3% of a forward–backward pass.

The model is a DeepSeek-V3-small-style MoE: 2.24B activated and 15.29B total parameters excluding
embeddings (3B/16B including them), 8K context, 5.7T tokens over three stages, weight decay 0.1
throughout. The data pipeline is deferred to a companion report, and GPU-hours are not reported.

## Evidence

The weight-decay ablation is an 800M model trained on 100B tokens, about five times compute-optimal.
Vanilla Muon converges faster early and then loses to both alternatives as weights grow; Muon with decay
ends lowest. An update-RMS ablation on a deliberately awkward architecture (an $[H,4H]$ MLP instead of
SwiGLU) shows the same ordering: baseline validation loss 2.812, update-norm 2.789, adjusted learning
rate 2.789, with the adjusted variant chosen because it is cheaper.

The scaling law is the paper's main quantitative claim. Five dense Llama-style models from 399M to 1.5B
parameters, each trained on compute-optimal token counts from 8.9B to 38.9B, with AdamW's learning rate
and batch size grid-searched. The fits are $2.506C^{-0.052}$ for Muon against $2.608C^{-0.054}$ for
AdamW, which the paper reads as Muon needing 52% of the FLOPs to match — roughly the "2×" in the
abstract.

Moonlight is the scale test. At 1.2T tokens, against an AdamW twin with identical architecture and
token count, Muon is ahead on most benchmarks but not all: MMLU 60.4 vs 60.2, MMLU-pro 28.1 vs 26.8,
HumanEval 37.2 vs 29.3, MBPP 52.9 vs 49.2, GSM8K 45.0 vs 43.8, MATH 19.8 vs 16.1, C-Eval 59.9 vs 57.2
— and BBH 43.2 vs 45.3, where Muon is worse.

<figure class="diagram">
  <svg viewBox="0 0 640 260" role="img" aria-label="Diverging bar chart of benchmark score differences between the Muon-trained Moonlight and its AdamW twin at 1.2 trillion tokens, showing gains in code and maths and a loss on BBH" data-pagefind-ignore>
    <text class="d-text-hi" x="320" y="20" text-anchor="middle">Muon minus its AdamW twin, at 1.2T tokens</text>
    <text class="d-text-low" x="320" y="38" text-anchor="middle">identical architecture, data and token count; selected benchmarks, points of score</text>
    <line class="d-axis" x1="400" y1="52" x2="400" y2="236" />
    <line class="d-grid" x1="220" y1="118" x2="580" y2="118" stroke-dasharray="3 5" />
    <text class="d-text-low" x="400" y="250" text-anchor="middle">0</text>
    <text class="d-text-low" x="310" y="112" text-anchor="middle">−4</text>
    <text class="d-text-low" x="580" y="112" text-anchor="middle">+8</text>
    <rect class="d-box" x="400" y="56" width="4.5" height="10" rx="2" />
    <text class="d-text-low" x="16" y="65">MMLU</text>
    <text class="d-text-low" x="410" y="65">+0.2</text>
    <rect class="d-box" x="400" y="72" width="29.3" height="10" rx="2" />
    <text class="d-text-low" x="16" y="81">MMLU-pro</text>
    <text class="d-text-low" x="438" y="81">+1.3</text>
    <rect class="d-box-alt" x="352.7" y="88" width="47.3" height="10" rx="2" />
    <text class="d-text-low" x="16" y="97">BBH</text>
    <text class="d-text-alt" x="341" y="97" text-anchor="end">−2.1</text>
    <rect class="d-box" x="400" y="104" width="15.8" height="10" rx="2" />
    <text class="d-text-low" x="16" y="113">TriviaQA</text>
    <text class="d-text-low" x="423" y="113">+0.7</text>
    <rect class="d-box-accent" x="400" y="120" width="177.8" height="10" rx="2" />
    <text class="d-text-low" x="16" y="129">HumanEval</text>
    <text class="d-text-accent" x="603" y="129" text-anchor="end">+7.9</text>
    <rect class="d-box" x="400" y="136" width="83.3" height="10" rx="2" />
    <text class="d-text-low" x="16" y="145">MBPP</text>
    <text class="d-text-low" x="498" y="145">+3.7</text>
    <rect class="d-box" x="400" y="152" width="27" height="10" rx="2" />
    <text class="d-text-low" x="16" y="161">GSM8K</text>
    <text class="d-text-low" x="436" y="161">+1.2</text>
    <rect class="d-box" x="400" y="168" width="83.3" height="10" rx="2" />
    <text class="d-text-low" x="16" y="177">MATH</text>
    <text class="d-text-low" x="498" y="177">+3.7</text>
    <rect class="d-box" x="400" y="184" width="60.8" height="10" rx="2" />
    <text class="d-text-low" x="16" y="193">C-Eval</text>
    <text class="d-text-low" x="466" y="193">+2.7</text>
  </svg>
  <figcaption>Table 4, Muon against the AdamW twin: gains concentrate in code and maths, MMLU barely moves, and BBH goes the other way — a pattern the paper does not discuss.</figcaption>
</figure>

At 5.7T tokens Moonlight reaches MMLU 70.0, MMLU-pro 42.4, BBH 65.2, HumanEval 48.1, MBPP 63.8,
GSM8K 77.4 and MATH 45.3. Against Qwen2.5-3B, trained on 18T tokens, that is ahead on MMLU (65.6),
MATH (42.6), HumanEval (42.1) and MBPP (57.1) but behind on GSM8K (79.1). Against the 7B Qwen2.5 in the
appendix it trails on MMLU, GSM8K, HumanEval and MATH, while beating Llama3.1-8B and Gemma2-9B on
MATH — the Pareto claim is about performance per training FLOP, not absolute quality.

Two secondary results support the mechanism. SVD entropy of the weight matrices is higher under Muon at
every checkpoint, for over 90% of matrices, with the largest gap on the MoE router. And supervised
fine-tuning keeps the ordering only when pretraining and SFT optimizers match: Muon→Muon beats
AdamW→AdamW on MMLU (55.7 vs 52.0), HumanEval (57.3 vs 53.1) and GSM8K (68.0 vs 64.6), while Muon
applied to the AdamW-pretrained Qwen2.5-7B is on par or worse than Adam SFT (GSM8K 85.8 vs 89.8).

## Limits and failure modes

The scaling law stops at 1.5B dense parameters and 38.9B tokens; the 16B MoE at 5.7T is an
extrapolation, and the 52% figure is a fit to LM loss, not a measured A/B at final scale. The
compute-optimal comparison is only as good as the AdamW grid search behind it, which is reported in an
appendix rather than in the main text.

Every training number is a single run. There are no seeds, error bars or significance tests, on either
the ablations or the benchmarks. That matters because several headline deltas are small — MMLU +0.2,
GSM8K +1.2 — and one is negative (BBH −2.1); the paper reports the pattern but does not test it.

Compute is under-reported relative to the claims: token counts and parameter counts are given, but
GPU-hours and cluster size are not, and the FLOPs axis in the figures is derived from model size and
token count rather than measured from the run. The data pipeline is deferred to a companion
report, so filtering and mixture cannot be inspected here.

The naming is also loose in one place: the abstract's 3B/16B includes embeddings, the tables' 2.24B/
15.29B exclude them. Both are true, but the larger number is the one a reader will remember.

"Works out of the box" needs qualifiers the appendix supplies: weight decay on the RMSNorm gamma is
called crucial for stability, and the maximum attention logit spikes above 100 early in training, where
AdamW is described as healthier. The distributed claims are estimates: memory halves because Muon keeps
one momentum buffer, not because total optimizer memory halves, and communication is a modelled
1–1.25× rather than a measured curve.

The SFT mismatch is the unresolved one. The ablation shows an asymmetry — AdamW-pretrained weights
fine-tune acceptably with Muon, while AdamW fine-tuning of Muon-pretrained weights loses more — and the
paper names it as future work rather than explaining it.

## What this changes

Optimizer scaling is an update-geometry problem, not a learning-rate problem. Any optimizer whose step
size depends on parameter shape needs that dependence normalised before its hyperparameters can be
compared or transferred; Muon's $\sqrt{\max(A,B)}$ correction is a two-line fix with a large effect.

Matching update RMS is a cheap adoption path. By putting Muon in AdamW's 0.2–0.4 band, the paper
reuses an entire tuned recipe instead of searching a new one, which is why a 16B model could be trained
without an optimizer-specific tuning campaign.

Checkpoints now carry optimizer-specific geometry. The pretraining–finetuning mismatch means an
optimizer choice is not a free swap at the end of training, and any team planning to change optimizers
should test the cross-combination before committing to a long run.

