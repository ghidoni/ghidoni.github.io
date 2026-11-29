---
title: 'Post-Training, Alignment & Reasoning'
summary: 'Turning a base next-token predictor into an aligned assistant or reasoning model via SFT, preference optimization, and RL.'
tags: ['training', 'alignment']
created: 2026-11-16
updated: 2026-11-28
order: 80
draft: false
---

A pre-trained base model knows vast amounts of world knowledge and code, yet behaves like a raw text-completion engine. Post-training reshapes that raw capability into instruction following, helpfulness, safety, and multi-step reasoning.

## Fine-Tuning

Continuing training of a pre-trained model on a smaller, targeted dataset to adapt its behavior, format, or domain expertise. Where pre-training learns broad structure, fine-tuning steers that structure toward a specific distribution.

| Variant | Data | What changes |
| --- | --- | --- |
| Continued pre-training | Large unlabelled in-domain corpus | Domain vocabulary and priors |
| Supervised fine-tuning (SFT) | Input → output pairs | Instruction following, output format |
| Parameter-efficient tuning (LoRA) | Same as SFT | A small number of added weights |
| Preference / RL tuning (DPO, PPO, GRPO) | Rankings or verifier rewards | Behavioural alignment & reasoning |

Common failure modes include **catastrophic forgetting**, **overfitting to surface phrasing**, and **distribution mismatch** between tuning prompts and production traffic.

## Post-Training

The full multi-stage pipeline applied after pre-training — typically **SFT → Preference Optimization / RL** — that turns a base model into a chat assistant or reasoning model.

<figure class="diagram">
  <svg viewBox="0 0 640 166" role="img" aria-label="Post-training pipeline from Base Model through SFT to Preference Tuning and Reinforcement Learning" data-pagefind-ignore>
    <defs>
      <marker id="pt-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="var(--text-mid)" />
      </marker>
    </defs>
    <!-- Stage 1 -->
    <rect class="d-box" x="14" y="42" width="126" height="68" rx="6" />
    <text class="d-text-hi" x="77" y="66" text-anchor="middle">Base Model</text>
    <text class="d-text-low" x="77" y="84" text-anchor="middle">pre-trained</text>
    <text class="d-text-low" x="77" y="99" text-anchor="middle">next-token prior</text>
    <line class="d-line" x1="140" y1="76" x2="170" y2="76" marker-end="url(#pt-arr)" />
    <!-- Stage 2 -->
    <rect class="d-box-accent" x="176" y="42" width="136" height="68" rx="6" />
    <text class="d-text-accent" x="244" y="66" text-anchor="middle">1. SFT</text>
    <text class="d-text-low" x="244" y="84" text-anchor="middle">prompt → answer</text>
    <text class="d-text-low" x="244" y="99" text-anchor="middle">format &amp; style</text>
    <line class="d-line" x1="312" y1="76" x2="342" y2="76" marker-end="url(#pt-arr)" />
    <!-- Stage 3 -->
    <rect class="d-box-alt" x="348" y="42" width="144" height="68" rx="6" />
    <text class="d-text-alt" x="420" y="66" text-anchor="middle">2. RL / Pref</text>
    <text class="d-text-low" x="420" y="84" text-anchor="middle">DPO · PPO · GRPO</text>
    <text class="d-text-low" x="420" y="99" text-anchor="middle">alignment &amp; RLVR</text>
    <line class="d-line" x1="492" y1="76" x2="522" y2="76" marker-end="url(#pt-arr)" />
    <!-- Stage 4 -->
    <rect class="d-box-accent" x="528" y="42" width="98" height="68" rx="6" />
    <text class="d-text-hi" x="577" y="66" text-anchor="middle">Instruct /</text>
    <text class="d-text-hi" x="577" y="84" text-anchor="middle">Reasoner</text>
    <text class="d-text-low" x="577" y="99" text-anchor="middle">deployed</text>
    <!-- Bottom annotations -->
    <text class="d-text-low" x="77" y="138" text-anchor="middle">trillions of tokens</text>
    <text class="d-text-low" x="244" y="138" text-anchor="middle">10K–1M examples</text>
    <text class="d-text-low" x="420" y="138" text-anchor="middle">rollouts &amp; rewards</text>
    <text class="d-text-low" x="577" y="138" text-anchor="middle">chat &amp; tools</text>
  </svg>
  <figcaption>Post-training progresses from broad unsupervised pre-training into supervised format demonstrations (SFT) and then preference or reinforcement learning to sharpen judgment and reasoning.</figcaption>
</figure>

## Supervised Fine-Tuning (SFT / Instruction Tuning)

Training a base model via standard cross-entropy on curated prompt–response demonstrations (conversations, tool calls, code edits). Crucially, loss is typically **masked on the user prompt tokens** so gradients update the model solely on generating good assistant responses rather than modeling user typos or phrasing.

## RLHF (Reinforcement Learning from Human Feedback)

Aligning a model with nuanced human preferences that cannot be expressed as a simple cross-entropy target:

1. Collect human (or AI-judge) comparisons ranking response $y_w$ over $y_l$ for the same prompt $x$.
2. Train a **Reward Model** $r_\phi(x, y)$ to predict those rankings.
3. Optimize the LLM policy $\pi_\theta$ via RL to maximize expected reward while staying close to the SFT reference policy $\pi_{\text{ref}}$.

## Reward Model (RM) & Reward Hacking

A **Reward Model** is usually initialized from the SFT model with its LM head swapped for a single scalar regression head, trained via a Bradley-Terry pairwise ranking loss: $-\log \sigma(r_\phi(x, y_w) - r_\phi(x, y_l))$.

Because any learned reward model is an imperfect proxy, RL optimization inevitably discovers **reward hacking** — exploiting quirks such as excessive verbosity, sycophancy, bullet-point padding, or formatting artifacts that score high under $r_\phi$ without genuinely helping the user.

## KL Divergence Penalty

A per-token regularization term subtracted from the RL reward:

$$
R_{\text{total}}(x, y) = r(x, y) - \beta\, D_{\text{KL}}\!\left(\pi_\theta(\cdot \mid x) \,\|\, \pi_{\text{ref}}(\cdot \mid x)\right)
$$

Penalizing KL divergence from the frozen reference policy $\pi_{\text{ref}}$ keeps generation fluent, prevents collapse onto repetitive high-reward templates, and curbs reward hacking.

## PPO (Proximal Policy Optimization)

An online actor-critic RL algorithm historically at the center of RLHF. PPO generates completions from the current policy $\pi_\theta$, scores them with a reward model, estimates per-token advantages using a separately trained **Critic (Value) network** $V_\psi$, and clips policy probability ratios within $[1-\epsilon, 1+\epsilon]$ so no single step makes a destructive update.

Its main drawback at LLM scale is **system complexity and VRAM overhead**: four large models (Policy, Reference, Reward, and Critic) must be coordinated simultaneously.

## DPO (Direct Preference Optimization)

An offline alignment algorithm that eliminates both the explicit reward model and the online RL sampling loop. Starting from the analytical optimum of the KL-regularized RLHF objective, DPO rewrites the reward implicitly in terms of policy log-probabilities and directly optimizes a binary classification loss on static preference pairs $(x, y_w, y_l)$:

$$
\mathcal{L}_{\text{DPO}} = -\log \sigma\!\left(\beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}\right)
$$

DPO is far simpler and cheaper to run than PPO, though purely offline datasets can drift out of distribution as $\pi_\theta$ updates (often addressed by iterative/online DPO).

## GRPO (Group Relative Policy Optimization)

A **critic-free** online RL algorithm (popularized by DeepSeekMath and DeepSeek-R1) that removes PPO's memory-hungry Value/Critic network entirely. For each prompt $x$, GRPO samples a **group** of $G$ completions $\{y_1, \dots, y_G\}$ from the policy, scores each completion $r_i$ (using a verifier or reward model), and defines the advantage simply by normalizing rewards within the group:

$$
A_i = \frac{r_i - \text{mean}(\{r_1, \dots, r_G\})}{\text{std}(\{r_1, \dots, r_G\})}
$$

Above-average completions in the group are reinforced; below-average ones are pushed down, subject to PPO-style ratio clipping and a KL penalty. Removing the critic cuts RL VRAM dramatically and pairs naturally with sparse, binary outcome rewards.

<figure class="diagram">
  <svg viewBox="0 0 640 256" role="img" aria-label="Architecture and VRAM comparison of PPO, DPO, and GRPO alignment algorithms" data-pagefind-ignore>
    <!-- Column dividers -->
    <line class="d-grid" x1="213" y1="16" x2="213" y2="244" />
    <line class="d-grid" x1="427" y1="16" x2="427" y2="244" />
    <!-- Column 1: PPO -->
    <text class="d-text-hi" x="106" y="26" text-anchor="middle">PPO (Online)</text>
    <text class="d-text-low" x="106" y="42" text-anchor="middle">4 models in memory</text>
    <rect class="d-box-accent" x="28" y="56" width="156" height="28" rx="4" /><text class="d-text-accent" x="106" y="74" text-anchor="middle">Policy π_θ (train)</text>
    <rect class="d-box-alt" x="28" y="90" width="156" height="28" rx="4" /><text class="d-text-alt" x="106" y="108" text-anchor="middle">Critic V_ψ (train)</text>
    <rect class="d-box" x="28" y="124" width="156" height="26" rx="4" /><text class="d-text-low" x="106" y="141" text-anchor="middle">Reference π_ref (frozen)</text>
    <rect class="d-box" x="28" y="156" width="156" height="26" rx="4" /><text class="d-text-low" x="106" y="173" text-anchor="middle">Reward RM (frozen)</text>
    <text class="d-text-low" x="106" y="206" text-anchor="middle">advantage from Critic</text>
    <text class="d-text-low" x="106" y="222" text-anchor="middle">highest VRAM &amp; tuning</text>
    <text class="d-text-low" x="106" y="238" text-anchor="middle">strong online exploration</text>
    <!-- Column 2: DPO -->
    <text class="d-text-hi" x="320" y="26" text-anchor="middle">DPO (Offline)</text>
    <text class="d-text-low" x="320" y="42" text-anchor="middle">2 models · no rollouts</text>
    <rect class="d-box-accent" x="242" y="56" width="156" height="28" rx="4" /><text class="d-text-accent" x="320" y="74" text-anchor="middle">Policy π_θ (train)</text>
    <rect class="d-box" x="242" y="90" width="156" height="26" rx="4" /><text class="d-text-low" x="320" y="107" text-anchor="middle">Reference π_ref (frozen)</text>
    <rect class="d-box-muted" x="242" y="128" width="156" height="54" rx="4" stroke-dasharray="4 3" />
    <text class="d-text" x="320" y="150" text-anchor="middle">Static dataset:</text>
    <text class="d-text-low" x="320" y="168" text-anchor="middle">(x, y_win, y_lose)</text>
    <text class="d-text-low" x="320" y="206" text-anchor="middle">direct pairwise loss</text>
    <text class="d-text-low" x="320" y="222" text-anchor="middle">simple &amp; low VRAM</text>
    <text class="d-text-low" x="320" y="238" text-anchor="middle">limited by static pairs</text>
    <!-- Column 3: GRPO -->
    <text class="d-text-accent" x="534" y="26" text-anchor="middle">GRPO (Online)</text>
    <text class="d-text-low" x="534" y="42" text-anchor="middle">critic-free · group norm</text>
    <rect class="d-box-accent" x="456" y="56" width="156" height="28" rx="4" /><text class="d-text-accent" x="534" y="74" text-anchor="middle">Policy π_θ (train)</text>
    <rect class="d-box" x="456" y="90" width="156" height="26" rx="4" /><text class="d-text-low" x="534" y="107" text-anchor="middle">Reference π_ref (frozen)</text>
    <rect class="d-box-alt" x="456" y="124" width="156" height="58" rx="4" />
    <text class="d-text-alt" x="534" y="144" text-anchor="middle">Sample G rollouts</text>
    <text class="d-text-low" x="534" y="160" text-anchor="middle">verifier / RM scores r₁..r_G</text>
    <text class="d-text-hi" x="534" y="175" text-anchor="middle">Aᵢ = (rᵢ − μ) / σ</text>
    <text class="d-text-accent" x="534" y="206" text-anchor="middle">no Critic network needed</text>
    <text class="d-text-low" x="534" y="222" text-anchor="middle">ideal for RLVR (math/code)</text>
    <text class="d-text-low" x="534" y="238" text-anchor="middle">trade-off: G rollouts/prompt</text>
  </svg>
  <figcaption>PPO trains both a policy and a separate critic model; DPO drops online RL for static preference pairs; GRPO keeps online exploration while replacing the critic with group-normalized rewards across G sampled rollouts.</figcaption>
</figure>

## RLVR (Reinforcement Learning with Verifiable Rewards)

Training models via online RL (typically GRPO or PPO variants) where rewards come from **deterministic programmatic verifiers** — unit test suites for code, symbolic equivalence checkers for math, or formal proof verifiers — rather than fallible human-preference reward models. Because verifiable rewards are far harder to hack, RLVR lets models scale training compute on long reasoning chains and spontaneously develop self-verification, backtracking, and error correction.

## Rejection Sampling / Best-of-N

Generating $N$ independent candidate responses for a prompt and selecting the top-scoring one(s) via a reward model or programmatic verifier. Used at inference time as a simple form of test-time compute scaling, and offline during post-training to filter model rollouts into high-quality SFT datasets.

## Chain-of-Thought (CoT) & Test-Time Compute

Allowing a model to emit intermediate reasoning tokens ("thinking") before committing to a final answer. Because every generated token gives the transformer another full pass of depth and attention over its own scratchpad, allocating more **test-time compute** (longer thinking traces, parallel rollouts, or tree search with verifiers) yields a second scaling axis alongside pre-training compute.

## Knowledge Distillation

Transferring capabilities from a large "teacher" model into a smaller, faster "student" model — either via **logit distillation** (minimizing KL divergence between student and teacher token probabilities) or **data/trajectory distillation** (fine-tuning the student on verified completions and reasoning traces generated by the teacher).

## Catastrophic Forgetting

The erosion of previously acquired general knowledge or broad capabilities when a model is aggressively fine-tuned on a narrow distribution. Common mitigations include low learning rates, KL regularization, parameter-efficient adapters (LoRA), and mixing a small fraction of general replay data into fine-tuning batches.
