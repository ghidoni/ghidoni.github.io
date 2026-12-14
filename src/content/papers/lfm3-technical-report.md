---
title: 'LFM3 Technical Report'
authors:
  [
    'Mayank Agarwal',
    'Rouzbeh Amin Tafreshi',
    'Alexander Amini',
    'Ishwarya Ananthabhotla',
    'Farris Atif',
    'Mihir Bafna',
    'David Berrios',
    'Samuel J. Broughton',
    'Jonathan Buchanan',
    'Aldo Gael Carranza',
    'Tanush Chopra',
    'Tarek Dakhran',
    'Song Duong',
    'Alfred Eng',
    'Fernando Fernandes Neto',
    'Sinoué Gad',
    'Akhilesh Deepak Gotmare',
    'Marc Härkönen',
    'Ramin Hasani',
    'Brandon Huang',
    'Saniya Karwa',
    'Calder Katyal',
    'Yuri Khrustalev',
    'Yongmin Kim',
    'Maxime Labonne',
    'Aurélien Lac',
    'Mathias Lechner',
    'Simon Sanghyuk Lee',
    'Zetian Li',
    'Jens Lücke',
    'Karthik Macherla',
    'Anthony Maltsev',
    'Piotr Mazurek',
    'Leonie Monigatti',
    'Edoardo Mosca',
    'Tyler Murray',
    'Khoi Nguyen',
    'Paul Pak',
    'Rom N. Parnichkun',
    'Anna Piunova',
    'Nathan Ranchin',
    'Bettina Schlager',
    'Sina J. Semnani',
    'Tim Seyde',
    'Alay Shah',
    'Ryan Shubert',
    'Satyen Singh',
    'Jimmy T.H. Smith',
    'Samuel Stevens',
    'Aditya Tadimeti',
    'Masao Taketani',
    'Sergei Tilga',
    'Liren Tu',
    'Raahul Vignesh',
    'Jiahui Wang',
    'Kyle Bruce Wheeler',
    'Paul Willot',
    'Changyi Yang',
    'Tianshu Yu',
    'Alex Yuan',
    'Hongkuan Zhang',
  ]
year: 2026
link: 'https://arxiv.org/abs/2612.00514'
kind: preprint
date: 2026-12-10
summary: 'Six 2B-class edge models on one backbone: 13 of 24 layers are gated convolutions, only six keep a growing KV cache, and the text model averages 49.4 over 29 benchmarks against 47.2 for Qwen3.5-9B.'
status: read
tags: ['architecture', 'inference', 'systems']
draft: false
---

The interesting number in LFM3 is not the benchmark average but the cache. Of the 24 backbone layers, 13
are gated short convolutions, five are sliding-window attention over 256 tokens, and only six are global
attention, so a 128K-token context costs 1.6 GB of KV cache — against 4.3 GB for Qwen3.5-4B and 5.6 GB
for MiniCPM5-2B, by the paper's config-based arithmetic. Everything else follows from that budget: one
1.7B backbone and six 2B-class models for text, vision, audio, omni and pipeline decisions, all released
as weights.

## Method

Each layer is a sequence operator followed by a SwiGLU FFN, both wrapped in RMSNorm before and after
with a residual connection. The convolution block projects to $3d$, gates a causal depthwise convolution
over $k=7$ positions and projects back; decoding caches six inputs. Both attention types are GQA with 16
query heads, four KV heads and head dimension 128, QK-normalised, with a per-head sigmoid gate on the
output. Global layers apply RoPE to half of each head at base $10^6$ and leave the other half unrotated;
sliding-window layers use full RoPE at $10^4$. Convolutions sit in the first two slots and every second
slot after, so no two attention layers are adjacent, and the attention layers alternate global and
sliding-window.

<figure class="diagram">
  <svg viewBox="0 0 640 250" role="img" aria-label="Bar showing the 24-layer composition of thirteen gated convolutions, five sliding-window and six global attention layers, and bars comparing 128K-token KV cache sizes for LFM3 and two baselines" data-pagefind-ignore>
    <text class="d-text-hi" x="320" y="20" text-anchor="middle">Where the cache comes from</text>
    <text class="d-text-low" x="16" y="52">LFM3-1.7B</text>
    <text class="d-text-low" x="16" y="68">24 layers</text>
    <rect class="d-box" x="150" y="42" width="260" height="26" rx="3" />
    <text class="d-text" x="280" y="59" text-anchor="middle">13 gated conv (k=7)</text>
    <rect class="d-box-alt" x="410" y="42" width="100" height="26" rx="3" />
    <text class="d-text-alt" x="460" y="59" text-anchor="middle">5 SWA</text>
    <rect class="d-box-accent" x="510" y="42" width="120" height="26" rx="3" />
    <text class="d-text-accent" x="570" y="59" text-anchor="middle">6 global</text>
    <text class="d-text-low" x="16" y="100">KV cache at 128K tokens (GB)</text>
    <text class="d-text-low" x="16" y="132">LFM3-1.7B</text>
    <rect class="d-box-accent" x="150" y="120" width="128" height="16" rx="3" />
    <text class="d-text-accent" x="286" y="133">1.6</text>
    <text class="d-text-low" x="16" y="162">Qwen3.5-4B</text>
    <rect class="d-box" x="150" y="150" width="344" height="16" rx="3" />
    <text class="d-text" x="502" y="163">4.3</text>
    <text class="d-text-low" x="16" y="192">MiniCPM5-2B</text>
    <rect class="d-box" x="150" y="180" width="448" height="16" rx="3" />
    <text class="d-text" x="606" y="193" text-anchor="end">5.6</text>
    <text class="d-text-low" x="16" y="226">only the six global layers grow with context · 12 KiB per token at 16-bit</text>
  </svg>
  <figcaption>The architectural claim in one picture: convolution and sliding-window layers keep bounded state, so the context-dependent cache is a quarter of the stack, which is what makes 128K fit on a phone.</figcaption>
</figure>

Pre-training is about 22T tokens: 15T of web and synthetic data at 4K, 3T of code, maths and science at
4K, then 3T of curated agentic data at 32K, 500B at 128K and 50B at 256K. The vocabulary is 128K and
covers 16 text languages; the RoPE base is unchanged during context extension because global layers
rotate only half of each head.

The multimodal components share the same hardware-in-the-loop search. The vision encoder is 164M
parameters, 14 layers of alternating gated 2D convolutions and bidirectional GQA with axial 2D RoPE and
frame-pair embedding, and its projector turns each $2\times2$ patch block into one token per
$32\times32$ pixels. The causal audio encoder runs log-mel through three stride-2 convolutions and 17
layers, emits one token per 80 ms and prefills while the user is still speaking, with time to first token
as low as 50 ms. Speech output uses LiquidCodec, 74M parameters, 12 GFSQ codebooks at 12.5 Hz, whose
decoder runs at 87× real time on one CPU thread; a three-layer depth decoder fills a frame's 12 codes in
three parallel passes.

Post-training differs by model. Text gets SFT, mixed multi-domain RL, on-policy distillation from six
specialist teachers, then agentic RL in real harnesses. Vision and audio mid-train from the base, then
SFT and RL; omni continues from the audio checkpoint and adds vision. The d1 models answer typed
questions from one prefill, reading probabilities at fixed positions without generating tokens.

## Evidence

All evaluations were run by Liquid AI, with every model served the same way. On 29 text scores,
LFM3-1.7B averages 49.37 against 47.24 for Qwen3.5-9B, 39.27 for Qwen3.5-4B and 31.55 for its LFM2.5-2.6B
predecessor. The lead is concentrated: 44.4 versus 37.9 on seven agent benchmarks, best on all four
instruction-following scores and two of four tool-use benchmarks. It loses where knowledge and long
context dominate: GPQA Diamond 63.37 against 80.40, MCP-Atlas 32.57 against 42.67, agentic coding 26.4
against 34.7 on average, RULER at 128K 65.56 against 84.63 and 87.11. On AA-Omniscience it has the lowest
accuracy (7.07) but the only positive index (+0.50): its non-hallucination rate is 92.93, because it
declines instead of guessing.

The vision-language model averages 71.4 over 62 benchmarks — above Qwen3.5-2B (64.0) and Gemini 3.5 Flash
Lite (70.0), within 0.3 points of Gemma 4 12B — and is best in visual grounding, embodied reasoning and
GUI understanding. Turning thinking off costs 9.3 points on average: most of the post-training gain
arrives through the reasoning trace, with the no-think model at 62.1.

<figure class="diagram">
  <svg viewBox="0 0 640 250" role="img" aria-label="Diverging bar chart of LFM3-VL-2B category scores minus GPT-5.6 Luna, showing gains in grounding, embodied reasoning, GUI and multilingual, and losses in video and agentic tool use" data-pagefind-ignore>
    <text class="d-text-hi" x="320" y="20" text-anchor="middle">LFM3-VL-2B minus GPT-5.6 Luna, by category</text>
    <line class="d-axis" x1="400" y1="40" x2="400" y2="232" />
    <text class="d-text-low" x="400" y="244" text-anchor="middle">0</text>
    <text class="d-text-low" x="16" y="58">general</text>
    <rect class="d-box-alt" x="283.8" y="50" width="116.2" height="10" rx="2" />
    <text class="d-text-alt" x="277" y="59" text-anchor="end">−6.2</text>
    <text class="d-text-low" x="16" y="76">perception</text>
    <rect class="d-box-accent" x="400" y="68" width="86.3" height="10" rx="2" />
    <text class="d-text-accent" x="492" y="77">+4.6</text>
    <text class="d-text-low" x="16" y="94">document / OCR</text>
    <rect class="d-box-alt" x="390.6" y="86" width="9.4" height="10" rx="2" />
    <text class="d-text-alt" x="384" y="95" text-anchor="end">−0.5</text>
    <text class="d-text-low" x="16" y="112">math / logic</text>
    <rect class="d-box-alt" x="240.6" y="104" width="159.4" height="10" rx="2" />
    <text class="d-text-alt" x="234" y="113" text-anchor="end">−8.5</text>
    <text class="d-text-low" x="16" y="130">grounding</text>
    <rect class="d-box-accent" x="400" y="122" width="86.3" height="10" rx="2" />
    <text class="d-text-accent" x="492" y="131">+4.6</text>
    <text class="d-text-low" x="16" y="148">embodied</text>
    <rect class="d-box-accent" x="400" y="140" width="54.4" height="10" rx="2" />
    <text class="d-text-accent" x="460" y="149">+2.9</text>
    <text class="d-text-low" x="16" y="166">GUI</text>
    <rect class="d-box-accent" x="400" y="158" width="11.3" height="10" rx="2" />
    <text class="d-text-accent" x="417" y="167">+0.6</text>
    <text class="d-text-low" x="16" y="184">video</text>
    <rect class="d-box-alt" x="182.5" y="176" width="217.5" height="10" rx="2" />
    <text class="d-text-alt" x="176" y="185" text-anchor="end">−11.6</text>
    <text class="d-text-low" x="16" y="202">multilingual</text>
    <rect class="d-box-accent" x="400" y="194" width="43.1" height="10" rx="2" />
    <text class="d-text-accent" x="449" y="203">+2.3</text>
    <text class="d-text-low" x="16" y="220">agentic</text>
    <rect class="d-box-alt" x="145" y="212" width="255" height="10" rx="2" />
    <text class="d-text-alt" x="139" y="221" text-anchor="end">−13.6</text>
  </svg>
  <figcaption>Table 14: a 2B model beats a proprietary model on grounding, embodied reasoning, GUI and multilingual, and loses video and agentic tool use by double digits — the two categories that need the most frames and the most turns.</figcaption>
</figure>

Audio reports 6.23 average WER on eight English ASR sets and 6.03 on FLEURS across nine languages — the
lowest among models evaluated on all nine — and the best UTMOSv2 (3.83) among models evaluated on speech
synthesis. The omni model scores 70.09 on Daily-Omni against 61.32 for Qwen2.5-Omni-7B and leads 6 of 10
cross-modal scores, while losing OmniBench overall and general spoken visual QA. The decision models
reach 70.2 on 25 public decision benchmarks against 65.4 for d1-3B, at 5.7 ms per question on an H100.

Edge and serving numbers are the strongest operational evidence: 43.7 decode tokens/s on an iPhone 17 Pro
against 15.8 for the best baseline, 230.5 on an M5 Max, 41,710 output tokens/s at 1,024 concurrent
requests on one B300. At 128K the iPhone app survives to 262K tokens at 5.24 GB while all four baselines
are killed.

## Limits and failure modes

The evaluations are self-run, and the averages are unweighted means over benchmark sets the authors
chose: 29 text scores, 62 vision scores, 25 decision benchmarks. That makes 49.37 versus 47.24 a statement
about this portfolio, not a general capability ordering. Several benchmarks are recent or internal
(LiveClaw, Claw-Eval, EnterpriseOps-Gym, an internal decision board), and no contamination analysis is
reported for any of them.

Baseline configurations are author-chosen: Gemini at minimal reasoning effort, GPT-5.6 Luna at medium,
InternVL3.5-4B scored as the better of its reasoning and non-reasoning runs per benchmark, and models
without native video given sampled frames. Such settings can move a category average by more than the
0.3-point gap to Gemma 4 12B.

There are no seeds or confidence intervals for the benchmark tables; the codec measurements carry standard
deviations, the language-model scores do not. Single runs at temperature 0.6 cannot resolve the one- or
two-point differences several category comparisons rely on.

Training compute is not reported — no GPU-hours, no cluster size, no data-mixture proportions beyond
stage-level token counts. The hardware search is described by its outcome, not its budget, and no
individual backbone change (partial RoPE, head gates, sandwich norm, kernel size) is ablated, so the
search's selection is the only evidence that they help.

The 2.2× vision-encoder claim pairs each encoder with the same 230M language model and averages 13
benchmarks; both encoders land on 55.9 and per-benchmark differences are not tested. KV-cache comparisons
are computed from public configurations rather than measured, and the multilingual claim is conditional
on the nine-language intersection of the compared models. Open weights here means the LFM Open License
v1.0, not an OSI-approved licence. Omni is non-reasoning at 32K context, audio does live transcription in
English only, and d1 degrades past roughly 64K-token states.

## What this changes

The KV cache is an architecture budget, not an inference detail. Restricting context-dependent state to
6 of 24 layers is what lets a 1.7B model hold 128K tokens in 1.6 GB and survive on a phone, and it is a
more useful design target than parameter count for edge deployment.

Co-design the encoders with the device. The vision encoder's 2.2× compute advantage at equal measured
quality and the audio encoder's 50 ms time-to-first-token come from searching each component against the
same hardware budget as the backbone.

Decisions do not need generation. d1's typed answers — probabilities read at fixed positions from one
prefill — give 5.7 ms latency and 70.2 average on decision benchmarks, a serving pattern that fits
pipeline steps better than asking a chat model for JSON.
