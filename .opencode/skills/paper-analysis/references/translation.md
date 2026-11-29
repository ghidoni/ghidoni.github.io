# pt-BR translation of a paper analysis

Every analysis ships as a pair:

```
src/content/papers/<slug>.md
src/content/pt-br/papers/<slug>.md
```

The slug, filename and URL are identical; only the directory changes. Translate the **finished English
page**, never an earlier draft — any later edit to the English body has to be mirrored in the Portuguese
page in the same run.

The repository-wide contract lives in `docs/translation-guide.md` (voice, glossary, formatting
invariants). This file only records what is specific to papers.

## Frontmatter

| Field | Action |
| --- | --- |
| `title` | **Copy verbatim.** It is the source's title, not our headline. |
| `summary` | Translate. Keep it one sentence and under ~30 words; Portuguese runs longer, so tighten rather than expand. |
| `authors`, `venue`, `year`, `link`, `kind`, `date`, `status`, `tags`, `draft` | Copy exactly. Tags stay canonical English slugs. |

## Section headings

| English | pt-BR |
| --- | --- |
| `## Method` | `## Método` |
| `## Evidence` | `## Evidência` |
| `## Limits and failure modes` | `## Limites e modos de falha` |
| `## What this changes` | `## O que isso muda` |
| `## My take` | `## Minha leitura` |

The heading count must match the source; `scripts/check-translations.mjs` enforces it. Do not add a
Portuguese-only heading (a "Contexto" or "Resumo" section is a structural failure).

## Take marker

Copy `<!-- take:pending -->` and translate the placeholder blockquote around it. Both files must contain
the marker or neither: the structural check compares it, and `scripts/check-papers.mjs` blocks the deploy
for either language.

```md
## Minha leitura

<!-- take:pending -->

> _Ainda não escrita. Substitua este bloco pela sua opinião — o que te convenceu, o que você duvida,
> e se isso muda como você constrói._
```

Never write the take itself, in either language.

## What stays literal

- Paper titles, author names, venue names, URLs, DOIs and arXiv ids.
- Code identifiers, metric names, dataset names, file names, hyperparameter names (`batch size`, `LR`,
  `d_model` stays `d_model`).
- Math: every `$…$` and `$$…$$` block is copied byte-for-byte, including symbols and spacing. The only
  text you may translate is prose inside `\text{}` — and often you should not, since a symbol in a figure
  or equation is usually clearer untranslated.
- The English quote, if the page quotes the paper (at most one sentence): leave the sentence verbatim and
  gloss it in Portuguese around it.

## Figures

The markup is identical: same `<figure>` and `<svg>` elements, same geometry, same class names, same
`data-pagefind-ignore` attribute, same asset paths (`/papers/<slug>/…`).

Translate only:

- `aria-label` on the `<svg>` and `<img>`'s `alt`;
- `<title>` elements inside the SVG;
- `<figcaption>` text (including the credit line, but not the paper title inside it);
- the visible `<figcaption>`; keep on-canvas `<text>` labels in English.

## Links and numbers

- Internal links get the prefix: `[notas](/notes/pre-training/)` → `[notas](/pt-br/notes/pre-training/)`.
  External `https://`, `mailto:` and `#anchor` links are untouched.
- Asset paths under `/papers/` are not page links; they stay as they are.
- Prose numbers use the decimal comma (`0,4 bits`, `12,8 mil tokens`); numbers inside math and table
  cells stay as written. Do not convert units or magnitudes.
- Tables: keep the same number of rows and columns, translate headers and prose cells, leave numeric
  cells alone.

## Voice

Brazilian Portuguese, direct and technical. "Você", never "tu". Preserve the author's hedging — "in
principle", "should", "I would expect" become "em princípio", "deveria", "eu esperaria", not stronger
claims. Paper analyses are opinions: translate the judgement as written, including the author's "I".

Use the glossary in `docs/translation-guide.md` for recurring terms (attention → atenção, layer → camada,
quantization → quantização, foundation model → modelo de fundação, …). Keep *transformer, token,
embedding, backbone, serving, throughput, benchmark, scaling, compute, GPU, FLOPs, KV cache, LoRA, RLHF,
SFT, DPO, logits, softmax* in English.

## Checklist before reporting

```sh
npm run i18n:status   # the pair must appear as translated, with no structural problems
npm run check
npm run build
```

Then confirm both routes exist:

```sh
ls dist/papers/<slug>/index.html dist/pt-br/papers/<slug>/index.html
```
