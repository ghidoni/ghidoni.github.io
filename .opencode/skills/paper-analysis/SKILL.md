---
name: Paper Analysis
description: Turn a paper or article (URL, arXiv id, or local PDF) into a cited bilingual /papers entry — an English analysis plus its pt-BR translation, with original SVG diagrams where they earn their place and a reserved "My take" section left for the author to write.
---

# Paper analysis

Use this when the user supplies a link, arXiv id, or PDF and wants a page under `/papers`.

You produce **two markdown files** — the English analysis and its pt-BR translation — plus, optionally,
figure assets under `public/papers/<slug>/`. The site derives the page, index row, tag pages, RSS item
and search record from each file.

## Audience and bar

The author is a staff-level data scientist. Write for someone who already knows transformers,
backpropagation, and distributed training. Do not explain fundamentals, do not define
cross-entropy, and do not pad with background the reader already has.

The value you add is precision:

- what exactly was done (architecture, objective, data, compute);
- what exactly was measured (datasets, baselines, ablations, variance);
- what does **not** follow from it.

Every quantitative sentence must be checkable against the source. Every qualitative sentence should
be something a sceptical reviewer would accept.

## Hard rules

1. **Never invent metadata or numbers.** Title, authors, year, venue and link come from the source.
   Quote a result only if it appears in the paper. If a field cannot be confirmed, omit it.
2. **Never write the "My take" section.** That section belongs to the site's author. Create the
   heading and the placeholder marker exactly as templated, in both languages, then stop.
3. **Say what is missing.** If the paper does not report compute, seeds, data filtering, or an
   ablation, write "not reported" and treat that as a finding — it is often the most useful line on
   the page.
4. **Two files, one run.** Create `src/content/papers/<slug>.md` and
   `src/content/pt-br/papers/<slug>.md` with the same slug. Do not edit notes, tags, navigation,
   config, or other papers unless the user explicitly asks.
5. **Always carry the source URL when one exists.** If the input is a URL or arXiv id, set `link` to
   the canonical landing page (the `abs` page, not the PDF). If a PDF is passed and its arXiv id or
   DOI is legible on the first page, use that. If no canonical page can be confirmed, omit `link`
   and say so in your report — do not invent one.
6. **No Related section.** Keep the page about this paper. Link a concept inline only when the
   sentence needs it; never add a link list at the end.
7. If the source is paywalled, unreadable, or extraction fails, stop and say so. Do not summarise
   from the abstract alone and present it as a full analysis.
8. **Do not reproduce the paper.** Quote at most one sentence, and only when the exact wording
   matters, and reuse at most one of its figures, only when the licence allows redistribution. This
   keeps the repo free of copyrighted text and images.
9. **A figure must carry information the prose does not.** Never invent a plot, never chart numbers
   the paper does not report, and never use Markdown image syntax (it trips the translation gate).
   Follow `references/figures.md`.
10. **The translation is a mirror, not a rewrite.** Same headings, equations, figures, list items and
    take marker; translate prose only, per `references/translation.md`.

## 1. Get the source

| Input | What to do |
| --- | --- |
| arXiv URL or bare id (`2104.09864`) | Metadata from `https://arxiv.org/abs/<id>`; PDF from `https://arxiv.org/pdf/<id>` |
| Local `.pdf` path | Read it directly with the `read` tool |
| Other URL | Fetch the page. If it is a PDF, download it first with `curl -L -o` |
| Title only | Search for it and confirm the match with the user **before** writing |

Download PDFs to `/tmp/opencode/papers/` (create the directory). Read the first 12–15 pages, then
jump to the results tables, ablations, and limitations. Skip related work. For long papers read in
chunks rather than all at once.

While you are on the source page, note its **licence** — you need it only if you plan to reuse a
figure.

## 2. Extraction protocol

Work through this checklist before writing a single sentence. Take notes on each item; you will not
put all of it in the page.

**Setup**
- Data: source, size, domain, filtering, deduplication, tokenizer, sequence length.
- Model: parameter count, depth/width, attention variant, context length.
- Training: objective, optimizer, LR schedule, batch size, precision, hardware, compute budget.
- Missing anything? Write "not reported" and note it.

**Method**
- The actual change relative to the baseline, and where it enters the computation.
- Equations with symbols defined once. One display equation is usually enough.
- Cost of the change: parameters, FLOPs, memory, latency.

**Evidence**
- Datasets, splits, and whether baselines were compute-matched and tuned.
- Ablations: which component carries the gain, and how much.
- Variance: seeds, error bars, significance. A single-run win is weak evidence.
- Validity: contamination, test-set tuning, metric selection, cherry-picked settings.
- Numbers with units, and the effect size that would matter in practice.

**Limits**
- Regimes not tested, scale not reached, assumptions required for the result to hold.
- Reproduction artifacts: code, data, hyperparameters.
- Gap between what the abstract claims and what the experiments support.

## 3. Plan the visuals

Do this before drafting, while the mechanism is still fresh. Decide:

- **Where a picture replaces a paragraph.** The change's location in the computation, the data flow,
  the baseline/proposal contrast, or the shape of a reported scaling curve. If nothing qualifies,
  publish without figures — that is allowed and often right.
- **SVG or paper figure.** Default to an original SVG. A borrowed figure is justified only when the
  paper's own drawing is the evidence and its licence permits redistribution. Otherwise link the
  figure.
- **One to three figures.** More than three means the prose is not doing its job.

Read `references/figures.md` before drawing. It has the class vocabulary, layout budgets, the
skeleton, the licence gate and the checklist.

## 4. Write the English page

Copy `references/template.md` from this skill and fill it in. The section order is fixed:

1. **Opening paragraph** (no heading) — the claim and why it is non-obvious, 2–4 sentences.
2. **Method** — mechanism, equations, and cost. Assume fluency; skip the tutorial.
3. **Evidence** — experimental design and results. Attribute numbers; separate result from
   interpretation.
4. **Limits and failure modes** — assumptions, untested regimes, reproduction gaps, anything the
   abstract oversells.
5. **What this changes** — consequences if the paper is right, for foundation models and deep
   learning generally: training, serving, evaluation, tooling. Not tied to any one project. At most
   three points; if the paper is narrow enough that nothing generalises, say so and keep it short
   rather than manufacturing relevance.
6. **My take** — heading plus the `<!-- take:pending -->` marker and placeholder blockquote, always
   last.

Place each figure directly after the paragraph it explains; the caption states the takeaway, not the
content. Target 700–1200 words. Numbers over narrative; conditions over adjectives. Avoid marketing
language ("powerful", "revolutionary", "groundbreaking") and filler openings ("In this paper, the
authors…").

Match the voice of `src/content/papers/roformer-rotary-position-embedding.md`, and the diagram style
of `src/content/notes/positional-embeddings.md`.

## 5. Translate to pt-BR

Create `src/content/pt-br/papers/<slug>.md` from the finished English page. Read
`references/translation.md` — it is short and lists every invariant the build checks:

- frontmatter: copy everything except `summary`, which you translate; **`title` is the source's
  title and stays verbatim**;
- headings: `Método`, `Evidência`, `Limites e modos de falha`, `O que isso muda`, `Minha leitura`;
- math copied byte-for-byte; figures copied with only `alt`, `aria-label`, `<title>` and
  `<figcaption>` translated;
- internal links prefixed with `/pt-br/`; asset paths under `/papers/` unchanged;
- the `take:pending` marker kept in both files.

Translate the full body — never summarise, omit, reorder or add content. Use the glossary and voice in
`docs/translation-guide.md` (Brazilian Portuguese, "você", never "tu", preserve hedging).

## 6. Name the files

`src/content/papers/<slug>.md` and `src/content/pt-br/papers/<slug>.md`, lowercase, hyphenated, 4–8
words, dropping the subtitle after a colon unless it is the recognisable name:

- "RoFormer: Enhanced Transformer with Rotary Position Embedding" →
  `roformer-rotary-position-embedding`
- "TabFormer: Tabular Transformers for Modeling Multivariate Time-Series" →
  `tabformer-tabular-transformers`

Check `ls src/content/papers/` first and never reuse a slug. The slug is never translated.

If the analysis already exists (the user asked you to redo or extend it), update **both** files in
place rather than creating a second entry with a variant slug. Keep the existing slug — it is the
page's permanent URL — and keep any "My take" text the author already wrote, unless they asked you to
change it.

## 7. Choose tags

Prefer tags already in use:

```sh
grep -h '^tags:' src/content/papers/*.md src/content/notes/*.md
```

Use 2–4 tags, identical in both files. A new tag is fine when nothing existing fits, but do not invent
near-duplicates (`inference` vs `inferencing`).

## 8. Validate

```sh
npm run i18n:status
npm run check
npm run build
```

`i18n:status` must list the new pair as translated and report no structural problems. `npm run build`
prints a warning when a non-draft paper still contains `take:pending`. That warning is **expected** for a
freshly generated page — the CI build sets `STRICT_TAKES=1` and fails the deploy instead, so a page
cannot go live without the author's take.

Confirm both routes exist, and that any figure landed in the build:

```sh
ls dist/papers/<slug>/index.html dist/pt-br/papers/<slug>/index.html
ls dist/papers/<slug>/figure-* 2>/dev/null   # only when you shipped a paper figure
```

## 9. Report back

Tell the user, briefly:

- the English file and the pt-BR file you created, and the URLs they will live at
  (`/papers/<slug>/` and `/pt-br/papers/<slug>/`);
- the source link you recorded, so the user can confirm it points at the right paper;
- the figures you added: what each one shows, and for borrowed figures the licence and attribution;
- which metadata was confirmed and which was omitted or marked "not reported";
- the one or two claims you were least able to verify from the source;
- that the "My take" section is theirs to write **in both languages**, and that `take:pending` must be
  removed from both files before the page can deploy.
