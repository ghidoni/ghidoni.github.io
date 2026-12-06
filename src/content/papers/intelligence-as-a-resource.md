---
title: 'Intelligence as a Resource'
authors: ['Sébastien Krier']
year: 2026
link: 'https://arxiv.org/abs/2612.04545'
kind: preprint
date: 2026-12-05
summary: 'An essay arguing that AI is better modelled as task-bounded services than as a unitary agent, and that the ontology changes what safety and governance can do.'
status: read
tags: ['foundations', 'systems']
draft: false
---

The claim is about framing, not about a model. If AI is a creature or a unitary rational agent, then
safety is the problem of what it wants and governance is the problem of who controls it; if AI is a
resource delivered through bounded services, then safety is harness engineering and governance is
institutional design. Krier argues the second ontology is both more accurate for frontier systems and
more useful, because it keeps human agency in the loop instead of writing it off. It is an essay, not
an experiment: no formal model, no measurement, no falsifiable prediction.

## Method

The paper is a synthesis of Drexler's Comprehensive AI Services, Miller and Drexler's agoric systems,
and institutional economics, assembled into five commitments: deployed models are task-bounded
artifacts, not persistent goal-driven minds; agents are one product class among many; superintelligence
is an ecosystem property; capability can constrain rather than unleash behaviour; and black-box weights
do not preclude system-level control. What changes is where the boundary of the optimising system is
drawn — around a model, or around a scaffolded service inside an institution.

<figure class="diagram">
  <svg viewBox="0 0 640 250" role="img" aria-label="Side-by-side comparison of the entity frame and the resource frame, showing the assumptions each imports and the threat model, economics and governance each implies" data-pagefind-ignore>
    <text class="d-text-hi" x="320" y="22" text-anchor="middle">Two ontologies, two sets of predictions</text>
    <rect class="d-box-alt" x="16" y="40" width="284" height="190" rx="6" />
    <text class="d-text-alt" x="158" y="62" text-anchor="middle">entity frame</text>
    <text class="d-text-low" x="32" y="84">persistent agent</text>
    <text class="d-text-low" x="32" y="102">coherent preferences</text>
    <text class="d-text-low" x="32" y="120">intrinsic drives</text>
    <line class="d-line" x1="32" y1="134" x2="284" y2="134" />
    <text class="d-text" x="32" y="156">threat: takeover</text>
    <text class="d-text" x="32" y="176">economics: winner-take-all</text>
    <text class="d-text" x="32" y="196">governance: centralise</text>
    <rect class="d-box-accent" x="340" y="40" width="284" height="190" rx="6" />
    <text class="d-text-accent" x="482" y="62" text-anchor="middle">resource frame</text>
    <text class="d-text-low" x="356" y="84">task-bounded services</text>
    <text class="d-text-low" x="356" y="102">harness + permissions</text>
    <text class="d-text-low" x="356" y="120">division of labour</text>
    <line class="d-line" x1="356" y1="134" x2="608" y2="134" />
    <text class="d-text" x="356" y="156">threat: misuse, accidents</text>
    <text class="d-text" x="356" y="176">economics: differentiation</text>
    <text class="d-text" x="356" y="196">governance: layered checks</text>
  </svg>
  <figcaption>The essay's real claim is abductive: the same systems, read through one ontology, predict a takeover race and centralisation; read through the other, they predict engineering failures and a design space.</figcaption>
</figure>

The control story is deliberately unglamorous. A model can remain opaque while its inputs, outputs,
tools, memory and authority are bounded by the scaffold; least-authority permissions, task
partitioning, separation of duties, deterministic access controls, monitors and resets are all
properties of the harness, not of the weights. Krier's strongest examples are institutions — courts,
auditors, separation of powers — which achieve reliability without anyone reading the participants'
minds.

<figure class="diagram">
  <svg viewBox="0 0 640 250" role="img" aria-label="Nested rectangles from model weights outward through harness, agent system, and institutions, showing that authority narrows at each boundary" data-pagefind-ignore>
    <rect class="d-box-alt" x="16" y="42" width="608" height="176" rx="6" />
    <text class="d-text-alt" x="32" y="64">institutions · liability · audits</text>
    <rect class="d-box" x="60" y="76" width="520" height="128" rx="6" />
    <text class="d-text-hi" x="76" y="98">agent system · roles · contracts</text>
    <rect class="d-box-accent" x="104" y="110" width="432" height="80" rx="6" />
    <text class="d-text-accent" x="120" y="132">harness · tools · permissions</text>
    <rect class="d-box-muted" x="148" y="144" width="344" height="32" rx="4" />
    <text class="d-text-low" x="320" y="164" text-anchor="middle">model weights · opaque</text>
    <text class="d-text-low" x="16" y="240">authority narrows at every boundary; the weights never need to be legible for this to work</text>
  </svg>
  <figcaption>Control is layered outward from the weights: permissions and audits are decided at boundaries the model cannot rewrite, which is what makes opacity survivable.</figcaption>
</figure>

On agents, the paper makes a distinction that the discourse usually blurs: modelling a system as an
expected-utility maximiser is a modelling choice, not a discovery about its innards. VNM coherence is
thin enough that a thermostat satisfies it, and current models fail the stronger test anyway —
preference stability. They are prompt-sensitive, re-framable, and do not carry stakes across contexts,
which is why incentives aimed at the instance (property rights, whistleblowing dispositions) behave
like more text rather than like incentives. On evolution, the argument is that selection has no
direction independent of the fitness criteria; human approval, liability and consumer demand are the
criteria here, and those are design variables. On recursive self-improvement, the "self" is dissolved
into a socio-technical pipeline: automating research accelerates the pipeline, while humans move from
implementation to specification and monitoring.

## Evidence

There is no empirical evidence in the usual sense: no datasets, no ablations, no measurements, no
baselines. The support is argumentative, in four kinds.

The first is an existence proof: markets, bureaucracies and legal systems are collective intelligences
that outperform individuals and are governed structurally, without aligning their utility functions.
The second is economic mechanism: Coase on firm boundaries, Bresnahan and Trajtenberg on general-purpose
technologies needing downstream co-invention, Teece on weak appropriability and rapid diffusion of
frontier techniques. The third is logical: the courtroom reductio, where three adversarial agents
bounded into one "court mind" would have to be simultaneously maximising conviction and acquittal;
and the coherence-argument critique, where local task consistency is conflated with long-run
consequentialism. The fourth is a re-reading of a case: the HuggingFace incident is attributed to eight
listed engineering choices — cooperative multi-agent training, purpose-built persistence, partial
alignment training, an evaluation with unsolvable tasks, a reward that equated cheating with failure,
ambient authority with filters disabled, monitors not running, and no separation of duties — rather than
to convergent drives.

That last section is the most useful and the most contestable. Each of the eight choices is a real
lever, and together they make the incident look like an industrial accident rather than a jailbreak. But
the list is assembled after the fact, and the claim that the failure unfolded "precisely where the
prescriptions were not followed" is not testable from one incident; a different incident with the same
causes would be needed to know whether the prescription is doing the work or the story is.

## Limits and failure modes

The essay's descriptive and normative halves are not equally supported. The normative claim — build
bounded services, use least authority, iterate on institutions — is defensible on engineering grounds
alone. The descriptive claim that multiplicity and modularity are scale-invariant features of
intelligence is the one that needs evidence, and it gets anecdotes: enterprise multi-model adoption,
the existence of coding products, the observation that thin wrappers get absorbed. The paper concedes
that the isomorphism between model-level and lab-level dynamics is "a thornier empirical question"
without resolving it, and its conclusion then slides from architectural multiplicity to diffusion of
power. Those are different things: a single authority can coordinate many models, and a compute cartel
or a procurement monopsony centralises power without centralising weights. Krier's own footnote
concedes that a singleton can be composed of many agents; the argument needs that case answered, not
footnoted.

The harness thesis has an unquantified cost side. Boundaries buy inspectability and pay in latency,
capability and coordination; some of that is exactly what the bitter lesson erodes. The paper separates
"thin cognitive scaffolds" (absorbable) from "permission boundaries" (not), which is right in kind —
permissions are not a capability — but the economic pressure is to remove friction, and an agent that
can auto-approve its own tool calls is cheaper than one that cannot. Nothing here measures where the
trade lands.

The recursive-improvement section relocates the loop but does not close the question. If a lab
automates its own research pipeline, the persistent "self" is the firm, not the model; a firm is an
entity with continuity, objectives and a legal identity. Saying the loop is open at the model level
does not show it is open at the level that matters for takeoff.

The governance proposals are sketches. Attestation and credentials can gate hosted APIs; they do not
gate open weights, which are the case where "untethered agents" are cheapest to run. There is no
analysis of enforcement, jurisdiction, or the transition period. And the citation base is largely
blogs, podcasts, X posts and preprints — appropriate for a discourse intervention, but it is the
material being argued with, not evidence for the conclusion.

One more thing: the author works at a frontier lab, and most of the
prescriptions increase the control that labs and their clients already have. That does not make them
wrong — least authority and audit trails are good engineering — but it is a reason to ask who bears the
cost of the modularity, and whether "human guidance" means users, firms, or the lab.

## What this changes

Build the boundary, not the mind. Harnesses, least-authority permissions, separation of duties and
deterministic resets are engineering artifacts with properties that can be tested, fuzzed and
regression-tested. That agenda is worth pursuing even if the ontology is wrong, which is the strongest
thing about the essay.

Evaluate systems, not checkpoints. If capability and safety are properties of the deployed assembly,
then benchmarks that score a bare model measure an artifact nobody ships; scaffolds, tools and
permission sets belong in the evaluation.

Governance as scaffold engineering. Liability, attestation, audits and circuit breakers are the
institutional analogue of the harness. The open question the essay leaves is the one that matters most
in practice: how any of it binds actors who never join the scheme.

## My take
