# Translation guide (pt-BR)

English lives at the site root and Portuguese under `/pt-br/`. This file is the contract for
translating content; read it before touching a page.

## Scope

- Translate the **full body**. Never summarize, omit, reorder, or add content.
- One file maps to one file: `src/content/<collection>/<slug>.md` →
  `src/content/pt-br/<collection>/<slug>.md`. **The slug is never translated.**
- Do not edit the English source. UI strings are not here; they live in `src/i18n/ui.ts`.

## Voice

- Brazilian Portuguese. Direct, technical, impersonal in notes; use "você" when the source
  addresses the reader. Never "tu".
- Prefer the active voice and keep sentences short. Preserve the author's hedging ("in principle",
  "should", "I would expect") instead of strengthening a claim.
- Paper analyses are opinions: translate them faithfully, including `## My take` →
  `## Minha leitura`.

## Glossary

Use these consistently.

| English | pt-BR |
| --- | --- |
| attention / self-attention | atenção / autoatenção |
| layer | camada |
| head (attention) | cabeça |
| rank (LoRA) | posto |
| adapter | adaptador |
| quantization | quantização |
| distillation | destilação |
| pruning | poda |
| sparsity | esparsidade |
| inference | inferência |
| latency | latência |
| batch | batch |
| dataset | conjunto de dados |
| pre-training | pré-treinamento |
| post-training | pós-treinamento |
| fine-tuning | fine-tuning |
| alignment | alinhamento |
| foundation model | modelo de fundação |
| credit risk | risco de crédito |
| transaction | transação |
| event | evento |
| customer | cliente |
| default (credit) | inadimplência |
| mixture of experts | mixture of experts (MoE) on first use, then MoE |

Keep in English: *transformer, token, embedding, backbone, serving, throughput, benchmark, scaling,
compute, GPU, VRAM, FLOPs, KV cache, LoRA, QLoRA, DoRA, RLHF, SFT, DPO, PEFT, logits, softmax*. Expand
an acronym and keep it in parentheses on first use.

## Formatting invariants

- Preserve every heading, list item, table row, blockquote, HTML tag, comment, and blank-line
  structure. The number of headings, `$$` blocks, `<figure>` and `<svg>` elements must match the
  source.
- Math: never change symbols, operators or layout. Translate only prose inside `\text{}`. Keep
  `$$` fences intact.
- Frontmatter: translate `title` and `summary` only. Keep `tags`, dates, `order`, `status`, `kind`,
  `authors`, `venue`, `year`, and `link` exactly as they are. Exception: in `papers/`, `title` is the
  source's title, so it stays verbatim; translate only `summary`.
- Internal links must get the locale prefix: `[notes](/notes/pre-training/)` →
  `[notas](/pt-br/notes/pre-training/)`. Leave `http(s)://`, `mailto:` and `#anchor` links alone.
- SVG/diagram blocks: preserve all markup. Keep on-canvas `<text>` labels in English (technical
  shorthand, and translating them breaks the layout); translate `aria-label`, `<title>`, `alt` and
  `<figcaption>`.
- Do not translate code identifiers, file names, URLs, paper titles, or author names.
- Numbers: decimal comma in prose (`0,4 bits`); leave math notation as written.
