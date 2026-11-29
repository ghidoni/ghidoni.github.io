---
title: 'Evaluation & Applied Systems'
summary: 'Evaluating transformer capabilities, diagnosing failure modes, and grounding models with retrieval and tools.'
tags: ['evaluation', 'systems']
created: 2026-11-28
updated: 2026-11-28
order: 130
draft: false
---

Training loss and perplexity track modeling quality smoothly, yet downstream usefulness depends on real-world reasoning, factual grounding, long-context recall, and interacting cleanly with external tools.

## Benchmarks & Data Contamination

Standardized evaluation suites measuring capabilities across domains — knowledge (MMLU-Pro), graduate-level science (GPQA), real-world software engineering (SWE-bench), and competition math (AIME).

Two pitfalls make benchmark leaderboards easy to misread:

- **Data contamination** occurs when evaluation questions (or near-paraphrases) leak into web pre-training or synthetic post-training corpora, letting models score high via memorization rather than generalization.
- **Benchmark saturation** happens once frontier models climb above 90%, leaving little room to separate genuine capability gains from formatting noise — driving a shift toward live, regularly refreshed, or private held-out evaluations.

## Hallucination

The tendency of language models to generate fluent, confident statements that are factually false or unsupported by the provided context. Because next-token pre-training rewards plausible continuation and standard multiple-choice/QA benchmarks penalize abstention ("I don't know") less than guessing, uncalibrated models default to fabricating citations, APIs, or figures when uncertain.

## Needle-in-a-Haystack (NIAH)

A diagnostic stress test for long-context models: a specific fact ("needle") is inserted at varying **depths** (0%–100% from start to end) inside a long distractor document ("haystack") across increasing **context lengths** (e.g., 8K to 1M tokens), and the model is asked to retrieve it.

Classic transformer failure modes show up vividly on NIAH heatmaps — especially **"lost in the middle"** degradation, where models recall facts near the very start and very end of a long prompt far more reliably than facts buried in the middle. Harder multi-needle and reasoning variants (like RULER) go beyond verbatim lookup to test aggregation and multi-hop synthesis across long contexts.

<figure class="diagram">
  <svg viewBox="0 0 640 218" role="img" aria-label="Needle-in-a-Haystack evaluation heatmap illustrating lost-in-the-middle recall degradation at very long context lengths" data-pagefind-ignore>
    <!-- Y-axis label -->
    <text class="d-text-low" x="22" y="106" text-anchor="middle" transform="rotate(-90 22 106)">Needle Depth (%)</text>
    <g class="d-text-low" text-anchor="end">
      <text x="64" y="48">0%</text>
      <text x="64" y="80">25%</text>
      <text x="64" y="112">50%</text>
      <text x="64" y="144">75%</text>
      <text x="64" y="176">100%</text>
    </g>
    <!-- 6 columns (4K, 16K, 32K, 64K, 128K, 256K) x 5 rows, cell 56x28 + gap 4, start x=74, y=30 -->
    <g transform="translate(74,30)">
      <!-- Row 0 (0% - start of context: strong recall) -->
      <rect class="d-cell-hi" x="0" y="0" width="54" height="26" rx="3" /><rect class="d-cell-hi" x="60" y="0" width="54" height="26" rx="3" /><rect class="d-cell-hi" x="120" y="0" width="54" height="26" rx="3" /><rect class="d-cell-hi" x="180" y="0" width="54" height="26" rx="3" /><rect class="d-cell-hi" x="240" y="0" width="54" height="26" rx="3" /><rect class="d-cell-hi" x="300" y="0" width="54" height="26" rx="3" />
      <!-- Row 1 (25%) -->
      <rect class="d-cell-hi" x="0" y="30" width="54" height="26" rx="3" /><rect class="d-cell-hi" x="60" y="30" width="54" height="26" rx="3" /><rect class="d-cell-hi" x="120" y="30" width="54" height="26" rx="3" /><rect class="d-cell-hi" x="180" y="30" width="54" height="26" rx="3" /><rect class="d-cell-alt" x="240" y="30" width="54" height="26" rx="3" /><rect class="d-box-muted" x="300" y="30" width="54" height="26" rx="3" />
      <!-- Row 2 (50% - middle degrades earliest) -->
      <rect class="d-cell-hi" x="0" y="60" width="54" height="26" rx="3" /><rect class="d-cell-hi" x="60" y="60" width="54" height="26" rx="3" /><rect class="d-cell-hi" x="120" y="60" width="54" height="26" rx="3" /><rect class="d-cell-alt" x="180" y="60" width="54" height="26" rx="3" /><rect class="d-box-muted" x="240" y="60" width="54" height="26" rx="3" /><rect class="d-box-muted" x="300" y="60" width="54" height="26" rx="3" />
      <!-- Row 3 (75%) -->
      <rect class="d-cell-hi" x="0" y="90" width="54" height="26" rx="3" /><rect class="d-cell-hi" x="60" y="90" width="54" height="26" rx="3" /><rect class="d-cell-hi" x="120" y="90" width="54" height="26" rx="3" /><rect class="d-cell-hi" x="180" y="90" width="54" height="26" rx="3" /><rect class="d-cell-alt" x="240" y="90" width="54" height="26" rx="3" /><rect class="d-box-muted" x="300" y="90" width="54" height="26" rx="3" />
      <!-- Row 4 (100% - recency keeps strong recall) -->
      <rect class="d-cell-hi" x="0" y="120" width="54" height="26" rx="3" /><rect class="d-cell-hi" x="60" y="120" width="54" height="26" rx="3" /><rect class="d-cell-hi" x="120" y="120" width="54" height="26" rx="3" /><rect class="d-cell-hi" x="180" y="120" width="54" height="26" rx="3" /><rect class="d-cell-hi" x="240" y="120" width="54" height="26" rx="3" /><rect class="d-cell-hi" x="300" y="120" width="54" height="26" rx="3" />
      <!-- Callout text inside missed middle -->
      <text class="d-text-low" x="297" y="77" text-anchor="middle">lost in middle</text>
    </g>
    <!-- X-axis labels -->
    <g class="d-text-low" text-anchor="middle">
      <text x="101" y="194">4K</text>
      <text x="161" y="194">16K</text>
      <text x="221" y="194">32K</text>
      <text x="281" y="194">64K</text>
      <text x="341" y="194">128K</text>
      <text x="401" y="194">256K</text>
      <text x="251" y="212">Context Length (tokens) →</text>
    </g>
    <!-- Right Legend -->
    <rect class="d-box" x="452" y="34" width="172" height="142" rx="6" />
    <text class="d-text-hi" x="468" y="58">Recall Score</text>
    <rect class="d-cell-hi" x="468" y="72" width="18" height="14" rx="2" /><text class="d-text-accent" x="494" y="83">100% (exact)</text>
    <rect class="d-cell-alt" x="468" y="98" width="18" height="14" rx="2" /><text class="d-text-alt" x="494" y="109">partial recall</text>
    <rect class="d-box-muted" x="468" y="124" width="18" height="14" rx="2" /><text class="d-text-low" x="494" y="135">missed</text>
    <text class="d-text-low" x="468" y="162">effective &lt; nominal L</text>
  </svg>
  <figcaption>A typical NIAH heatmap showing how long-context recall often stays sharp near the start (0%) and end (100%) of a prompt while degrading first in the middle past the model's effective context length.</figcaption>
</figure>

## RAG (Retrieval-Augmented Generation)

Decoupling a model's reasoning engine from static parametric memory by retrieving relevant external documents at inference time — typically combining dense vector similarity search, lexical search (BM25), and a cross-encoder reranker — and injecting the top passages into the prompt context. RAG keeps answers grounded in fresh, private, or auditable sources without retraining weights.

## Tool Use / Function Calling

Training models (via SFT and RL) to emit structured invocations to external tools — web search, SQL databases, Python sandboxes, file systems, or APIs — pause generation while the host executes the call, append the tool's output back into the context window, and continue reasoning in a multi-step loop. Tool use turns a static text generator into an **agent** capable of verifying facts, executing code, and taking real-world actions.

<figure class="diagram">
  <svg viewBox="0 0 640 206" role="img" aria-label="Side-by-side comparison of single-shot RAG retrieval pipeline versus multi-step agentic Tool Use loop" data-pagefind-ignore>
    <defs>
      <marker id="rag-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="var(--text-mid)" />
      </marker>
      <marker id="rag-arr-acc" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="var(--accent)" />
      </marker>
      <marker id="rag-arr-alt" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="var(--accent-2)" />
      </marker>
    </defs>
    <!-- Top: Classic RAG (single-shot) -->
    <text class="d-text-hi" x="18" y="24">RAG (Fixed Single-Pass Retrieval)</text>
    <rect class="d-box" x="18" y="38" width="76" height="36" rx="5" /><text class="d-text" x="56" y="60" text-anchor="middle">Query</text>
    <line class="d-line" x1="94" y1="56" x2="124" y2="56" marker-end="url(#rag-arr)" />
    <rect class="d-box-alt" x="130" y="38" width="138" height="36" rx="5" /><text class="d-text-alt" x="199" y="60" text-anchor="middle">Retrieve + Rerank</text>
    <line class="d-line" x1="268" y1="56" x2="298" y2="56" marker-end="url(#rag-arr)" />
    <rect class="d-box" x="304" y="38" width="124" height="36" rx="5" /><text class="d-text" x="366" y="60" text-anchor="middle">Prompt + Docs</text>
    <line class="d-line" x1="428" y1="56" x2="458" y2="56" marker-end="url(#rag-arr)" />
    <rect class="d-box-accent" x="464" y="38" width="66" height="36" rx="5" /><text class="d-text-accent" x="497" y="60" text-anchor="middle">LLM</text>
    <line class="d-line" x1="530" y1="56" x2="554" y2="56" marker-end="url(#rag-arr)" />
    <rect class="d-box" x="560" y="38" width="66" height="36" rx="5" /><text class="d-text-hi" x="593" y="60" text-anchor="middle">Answer</text>
    <!-- Divider -->
    <line class="d-grid" x1="16" y1="92" x2="624" y2="92" />
    <!-- Bottom: Tool Use / Agentic Loop -->
    <text class="d-text-accent" x="18" y="114">Tool Use / Agent Loop (Iterative, Model-Driven)</text>
    <rect class="d-box" x="18" y="132" width="76" height="38" rx="5" /><text class="d-text" x="56" y="155" text-anchor="middle">Task</text>
    <line class="d-line" x1="94" y1="151" x2="132" y2="151" marker-end="url(#rag-arr)" />
    <!-- LLM Core -->
    <rect class="d-box-accent" x="138" y="126" width="136" height="50" rx="6" />
    <text class="d-text-accent" x="206" y="148" text-anchor="middle">LLM Policy</text>
    <text class="d-text-low" x="206" y="165" text-anchor="middle">plan &amp; emit call</text>
    <!-- Loop to Tools -->
    <path class="d-line-accent" d="M 274,140 L 348,140" marker-end="url(#rag-arr-acc)" />
    <text class="d-text-accent" x="311" y="132" text-anchor="middle">tool call</text>
    <rect class="d-box-alt" x="354" y="126" width="144" height="50" rx="6" />
    <text class="d-text-alt" x="426" y="148" text-anchor="middle">External Tools</text>
    <text class="d-text-low" x="426" y="165" text-anchor="middle">code · search · APIs</text>
    <path class="d-line-alt" d="M 354,164 L 280,164" marker-end="url(#rag-arr-alt)" />
    <text class="d-text-alt" x="315" y="182" text-anchor="middle">observation</text>
    <!-- Exit to final answer -->
    <line class="d-line" x1="498" y1="151" x2="546" y2="151" marker-end="url(#rag-arr)" />
    <rect class="d-box" x="552" y="132" width="74" height="38" rx="5" /><text class="d-text-hi" x="589" y="155" text-anchor="middle">Answer</text>
    <text class="d-text-low" x="316" y="198" text-anchor="middle">repeats until verified or complete</text>
  </svg>
  <figcaption>Classic RAG retrieves context once up front before generation. Tool use places the LLM in control of an iterative loop — issuing calls, inspecting observations, and self-correcting before answering.</figcaption>
</figure>
