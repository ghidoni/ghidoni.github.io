---
title: 'Interpretable Context Methodology: Folder Structure as Agentic Architecture'
authors: ['Jake Van Clief', 'David McDermott']
year: 2026
link: 'https://arxiv.org/abs/2603.16021'
kind: preprint
date: 2026-12-05
summary: 'A design paper arguing that numbered folders and markdown contracts can replace agent frameworks for sequential, human-reviewed workflows — with field reports but no controlled comparison.'
status: read
tags: ['systems', 'architecture']
draft: false
---

The proposal is almost aggressively simple: for workflows that run in sequence and stop for human review
at every step, you do not need an agent framework. Numbered folders are the stages, markdown files are
the prompts and the contracts, and one agent reads whatever is in the current folder. The contribution
is to take that idea seriously enough to specify the convention and run it in production — not to show
that it produces better output, which the paper explicitly does not attempt.

## Method

A workspace is a folder. Inside it, context is arranged in five layers with a budget attached to each:
an identity file at the root (~800 tokens), a routing file that maps user intent to stage (~300), a
per-stage contract (200–500), reference material such as voice guides and design systems (500–2,000),
and the working artifacts of this particular run (variable). The first three are structural — where am
I, where do I go, what do I do — and the last two are content, split between the rules that persist
across runs and the inputs that change every time.

<figure class="diagram">
  <svg viewBox="0 0 640 250" role="img" aria-label="Five context layers stacked from identity and routing through stage contract to reference material and working artifacts, with token budgets and a structural versus content split" data-pagefind-ignore>
    <text class="d-text-hi" x="320" y="22" text-anchor="middle">Five layers, two kinds of context</text>
    <text class="d-text-low" x="16" y="56">L0 identity</text>
    <rect class="d-box" x="130" y="42" width="470" height="26" rx="4" />
    <text class="d-text-low" x="590" y="59" text-anchor="end">~800 tok</text>
    <text class="d-text-low" x="16" y="90">L1 routing</text>
    <rect class="d-box" x="130" y="76" width="470" height="26" rx="4" />
    <text class="d-text-low" x="590" y="93" text-anchor="end">~300 tok</text>
    <text class="d-text-low" x="16" y="124">L2 stage</text>
    <rect class="d-box" x="130" y="110" width="470" height="26" rx="4" />
    <text class="d-text-low" x="590" y="127" text-anchor="end">200–500 tok</text>
    <text class="d-text-low" x="16" y="158">L3 reference</text>
    <rect class="d-box-alt" x="130" y="144" width="470" height="26" rx="4" />
    <text class="d-text-low" x="590" y="161" text-anchor="end">500–2,000 tok</text>
    <text class="d-text-low" x="16" y="192">L4 working</text>
    <rect class="d-box-accent" x="130" y="178" width="470" height="26" rx="4" />
    <text class="d-text-low" x="590" y="195" text-anchor="end">varies</text>
    <text class="d-text-low" x="16" y="222">structural: ~1,300–1,600 tok</text>
    <text class="d-text-accent" x="320" y="222" text-anchor="middle">content: rules vs inputs</text>
    <text class="d-text-low" x="624" y="222" text-anchor="end">2,000–8,000 per stage</text>
  </svg>
  <figcaption>The split that matters is not size but kind: the first three layers tell the agent what to do, layer 3 tells it the rules, and layer 4 is the input to transform.</figcaption>
</figure>

Each stage's contract is a markdown file with an Inputs table, a Process section and an Outputs
section. The Inputs table names the files — and the sections within them — that the stage loads, which
makes context selection explicit and editable rather than left to the model's judgement. Folder
numbering encodes execution order; a stage's output directory is the next stage's input directory; the
gap between them is the review gate. Deterministic work (fetching, formatting, rendering, sending)
lives in local scripts, not in the model.

The arithmetic is the argument. Layers 0–2 cost roughly 1,300–1,600 tokens, layer 3 adds 500–2,000, and
layer 4 rarely exceeds a few thousand when the previous stage has condensed its output, for 2,000–8,000
tokens per stage. The paper contrasts this with a monolithic prompt that loads every stage's
instructions, all reference material and all prior outputs: 30,000–50,000 tokens, most of it irrelevant
at the current step. The reported per-stage totals in the example workspace are 5.6k, 5.5k and 4.9k
against 42k for the monolithic version.

Scope is stated as plainly as the design: sequential, reviewable, repeatable workflows. Real-time
multi-agent collaboration, high concurrency and automated branching between stages are out of scope,
and the paper says so in the discussion rather than hiding it in limitations. Testing used one model
family — Claude Code with Opus 4.6 as orchestrator and Sonnet 4.6 sub-agents — although the protocol
itself is model-agnostic in the sense that it specifies files, not API calls.

## Evidence

Three workspaces are described: a script-to-animation pipeline in three stages (research, script,
production with Remotion code), a five-stage course-deck pipeline ending in PowerPoint, and a
workspace-builder whose output is another workspace. The protocol and workspaces are on GitHub under an
MIT licence.

The human data are field reports, not a study. An invite-only community of 52 practitioners surrounds
the project; 33 of them have used multi-stage workspaces; 30 of those 33 report the same editing
pattern. Practitioners edit heavily at stage 1, lightly in the middle, and heavily again at the final
stage — 92%, 30% and 78% approximate frequency in the paper's figure — with the early edits described
as direction-setting and the late ones as alignment checking against earlier decisions.

<figure class="diagram">
  <svg viewBox="0 0 640 240" role="img" aria-label="Bar chart of reported human edit frequency at three stage boundaries, approximately 92 percent at stage one, 30 percent at stage two, and 78 percent at stage three" data-pagefind-ignore>
    <text class="d-text-hi" x="320" y="22" text-anchor="middle">Where humans intervene, by stage</text>
    <line class="d-axis" x1="100" y1="190" x2="600" y2="190" />
    <line class="d-grid" x1="100" y1="152" x2="600" y2="152" stroke-dasharray="3 5" />
    <line class="d-grid" x1="100" y1="115" x2="600" y2="115" stroke-dasharray="3 5" />
    <line class="d-grid" x1="100" y1="77" x2="600" y2="77" stroke-dasharray="3 5" />
    <line class="d-grid" x1="100" y1="40" x2="600" y2="40" stroke-dasharray="3 5" />
    <text class="d-text-low" x="92" y="194" text-anchor="end">0</text>
    <text class="d-text-low" x="92" y="156" text-anchor="end">25</text>
    <text class="d-text-low" x="92" y="119" text-anchor="end">50</text>
    <text class="d-text-low" x="92" y="81" text-anchor="end">75</text>
    <text class="d-text-low" x="92" y="44" text-anchor="end">100</text>
    <rect class="d-box-accent" x="170" y="52" width="80" height="138" rx="3" />
    <text class="d-text-accent" x="210" y="44" text-anchor="middle">92%</text>
    <rect class="d-box" x="300" y="145" width="80" height="45" rx="3" />
    <text class="d-text" x="340" y="137" text-anchor="middle">30%</text>
    <rect class="d-box-accent" x="430" y="73" width="80" height="117" rx="3" />
    <text class="d-text-accent" x="470" y="65" text-anchor="middle">78%</text>
    <text class="d-text" x="210" y="210" text-anchor="middle">stage 1</text>
    <text class="d-text-low" x="210" y="224" text-anchor="middle">direction</text>
    <text class="d-text" x="340" y="210" text-anchor="middle">stage 2</text>
    <text class="d-text-low" x="340" y="224" text-anchor="middle">execution</text>
    <text class="d-text" x="470" y="210" text-anchor="middle">stage 3</text>
    <text class="d-text-low" x="470" y="224" text-anchor="middle">alignment</text>
  </svg>
  <figcaption>Self-reported by 30 of 33 practitioners, approximate and not instrumented: the U-shape says the middle stages are constrained enough to trust, and the final stage is debugging against earlier decisions.</figcaption>
</figure>

Two other reports are worth noting. Non-technical users edited stage behaviour by editing markdown —
tone, constraints, emphasis — which in a framework would mean changing code. And three community
members with no coding experience used the builder to produce ten-minute animated videos. External
adoption is asserted rather than shown: the University of Edinburgh's Neuropolitics Lab, ICR Research
and the Academy of International Affairs in Bonn are named, with details withheld under NDAs.

What is absent is any measurement of the thing the paper promises. There is no controlled comparison
between staged and monolithic context, no rating of output quality, no wall-clock or dollar cost per
run, and no test on a second model family. The authors say this outright in their threats-to-validity
section.

## Limits and failure modes

The evidence is a self-selected, invite-only community of 33 users, reporting their own behaviour in
conversations. That admits selection and enthusiasm bias, and the paper names both. The 92/30/78
percentages are approximations from those conversations, not logged events; the U-shape may reflect
where review gates were placed as much as any property of the method.

The monolithic baseline is constructed, not run: it is what you get if you concatenate every
instruction, reference and prior output. A framework would not necessarily do that — scoping context
per agent is exactly what a well-built orchestration layer does — so the 42k versus 2–8k comparison is
staged prompting versus unstaged prompting, not ICM versus LangChain.

The framing overstates the architecture in two places. The "one agent" that reads the folder turns out
to delegate to Sonnet sub-agents, so the method is not free of multi-agent orchestration; it relocates
it into the model's own delegation. And "model-agnostic" is a property of the file format, untested on
any model but one family.

The efficiency claim is in tokens, which are not the cost anyone budgets. There is no per-run price,
latency or human time; and the workspace itself is an artifact that needs maintenance — stale
references, drifting contracts, duplicated folders. Git helps, but nothing here measures whether the
maintenance burden is lower than the framework it replaces.

Finally, the capability gaps are real: manual retries, no concurrent users, no automated branching. The
paper accepts them, but the size of the "large and common class" of workflows it claims is never
estimated, so the trade-off is asserted rather than bounded.

## What this changes

For sequential, human-reviewed work, context is a layout, not an API. The orchestrator's job —
sequencing, scoping, state — can be done by numbering, folders and contracts, and doing it that way
leaves an artifact a non-developer can edit. That is the transferable idea, and it survives the
paper's weak evidence because it is a design argument, not an empirical one.

Observability should be a consequence of the architecture. If every handoff is a file, audit trails and
edit surfaces come for free; if it is a message between agents, they have to be added. Systems that
coordinate through artifacts are easier to inspect than systems that coordinate through calls.

Review attention follows the U-shape: spend human judgement on direction and on alignment with earlier
decisions, and let the constrained middle run. The corollary is the paper's best future direction —
recurring output edits are bug reports about the source, and should be pushed back into the contract or
the reference files rather than reapplied every run.

## My take
