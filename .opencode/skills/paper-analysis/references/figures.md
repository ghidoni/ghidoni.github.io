# Figures for paper analyses

A figure earns its place only when it shows something the prose would take a paragraph to explain: where
the change enters the computation, how the proposed pipeline differs from the baseline, what the data
stream looks like, or the shape of a measured curve. Decorative diagrams make a page look generated; skip
them.

Default to **one to three original SVG diagrams** per analysis. A borrowed figure from the paper is an
exception, not the norm (see [Paper figures](#paper-figures)).

## Rules

1. **Never invent data.** A chart may only plot exact numbers that appear in the paper, with the source
   table or figure cited in the caption. Do not interpolate, extrapolate, or "re-plot from memory". When
   the numbers are approximate or only described qualitatively, draw a schematic instead.
2. **One idea per figure.** If a diagram needs two captions, it is two diagrams.
3. **Placement.** Put the figure immediately after the paragraph that first needs it — usually inside
   Method or Evidence. Figures never go in the opening, in Limits, or after "My take".
4. **No new headings.** The section order is fixed; a figure does not introduce a section.
5. **Never use Markdown image syntax.** `![alt](/papers/…)` is read by `scripts/check-translations.mjs`
   as an internal page link without `/pt-br/` and fails the gate. Use the HTML `<figure>` block below.
6. **Both languages carry the identical figure markup**, with only `alt`, `aria-label`, `<title>` and
   `<figcaption>` translated. The structural check compares `<svg>` and `<figure>` counts.

## Original SVG diagrams

Use the site's diagram kit: a `<figure class="diagram">` wrapper whose `<svg>` uses the `d-*` classes
defined in `src/styles/global.css`. The classes read theme tokens, so the diagram follows the dark and
light themes automatically. Do not hard-code colours, fonts or backgrounds.

### Skeleton

```html
<figure class="diagram">
  <svg viewBox="0 0 640 220" role="img" aria-label="One sentence stating what the diagram shows" data-pagefind-ignore>
    <defs>
      <marker id="slug-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="var(--text-mid)" />
      </marker>
      <marker id="slug-arr-accent" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="var(--accent)" />
      </marker>
    </defs>
    <text class="d-text-hi" x="320" y="24" text-anchor="middle">Baseline vs. proposed path</text>
    <rect class="d-box" x="24" y="58" width="140" height="44" rx="6" />
    <text class="d-text-hi" x="94" y="78" text-anchor="middle">Input</text>
    <text class="d-text-low" x="94" y="94" text-anchor="middle">x_t</text>
    <line class="d-line" x1="164" y1="80" x2="214" y2="80" marker-end="url(#slug-arr)" />
    <rect class="d-box-accent" x="220" y="58" width="180" height="44" rx="6" />
    <text class="d-text-accent" x="310" y="78" text-anchor="middle">Proposed block</text>
    <text class="d-text-low" x="310" y="94" text-anchor="middle">change enters here</text>
  </svg>
  <figcaption>What the reader should see, in one sentence — not "diagram of the method".</figcaption>
</figure>
```

### Class vocabulary

| Class | Use for |
| --- | --- |
| `d-box` | Neutral process box |
| `d-box-accent` | The proposed change / the highlighted path |
| `d-box-alt` | The comparison, baseline, or second competing idea |
| `d-box-muted` | Context the reader needs but that is not the point |
| `d-cell-hi`, `d-cell-alt` | Highlighted cells in a matrix or grid |
| `d-line`, `d-line-accent`, `d-line-alt`, `d-line-dashed` | Connectors; dashed for implicit/optional paths |
| `d-grid`, `d-axis` | Circle guides, axes, timelines |
| `d-text` | Body text inside the canvas |
| `d-text-hi` | Titles and labels that must read first |
| `d-text-low` | Units, subscripts, secondary annotations |
| `d-text-accent`, `d-text-alt` | Labels belonging to the accent / alt element |

Arrow markers must point at a token colour (`var(--text-mid)`, `var(--accent)`, `var(--accent-2)`), matching
the line class it belongs to.

### Layout constraints

- `viewBox="0 0 640 H"`, no `width`/`height` attributes; CSS scales it to the column width. Keep content
  inside the viewBox: the CSS sets `overflow: visible`, but do not rely on it.
- 16 px minimum margin; 24 px between rows.
- Text is monospace at 10.5–12 px, so budget roughly 18 characters per 110 px. Wrap to two lines rather
  than shrinking below 10 px — on mobile the canvas scales down and 9 px labels become unreadable.
- ASCII or Unicode technical shorthand (`d/2`, `QKᵀ`, `k_n`, `x₂ᵢ₊₁`) is fine. On-canvas labels stay in
  English on both language versions; the translation guide treats them as technical shorthand.
- IDs (markers, gradients) must be unique per page and prefixed with the slug — every analysis shares one
  HTML document only with itself, but duplicate IDs break markers across figures on the same page.
- No `<style>` blocks, scripts, `foreignObject`, external fonts or external images. They fail in some
  renderers, leak styles across the page, or break print.
- Use `<title>` only in addition to `aria-label`, never instead of it.

### Quality check

Render the page (`npm run dev`) and confirm:

- the diagram is legible at 360 px wide;
- every arrow points at something and every box is referenced by the prose or the caption;
- in light theme, the accent and alt elements are still distinguishable (the hues swap);
- no label is clipped, overlapping, or outside the viewBox;
- the caption states the takeaway, not the content ("Position enters as a rotation at every layer, so
  the score depends only on the offset", not "Figure 1: RoPE").

## Paper figures

Sometimes the paper's own figure is the evidence — an architecture drawing, a training pipeline, a
confusion matrix. Borrow at most **one** per analysis, and only when it is integral to the argument.

### Licence gate

Redistribution is a copyright question, not a convenience question.

- Check the source page for an explicit licence. `CC BY 4.0`, `CC BY-SA`, `CC0` and public-domain works
  can be hosted with attribution. arXiv's **"arXiv.org perpetual, non-exclusive license"** is *not* a
  redistribution licence — do not copy the figure.
- If the licence is unclear, absent, or non-redistributable, link the figure instead of copying it:
  `[Figure 3 of the paper](https://arxiv.org/abs/2501.00000#S4.F3)` for HTML versions, or
  `[Figure 3](https://arxiv.org/pdf/2501.00000#page=7)` for PDF-only papers. A link always works and gives
  the reader the exact panel.
- When unsure whether the paper's licence covers reuse, ask the author before downloading.

### If the licence allows it

- Save under `public/papers/<slug>/figure-<n>-<short-name>.<ext>`; the absolute path `/papers/<slug>/…`
  resolves the same way from `/papers/<slug>/` and `/pt-br/papers/<slug>/`, so never use a relative path.
- Crop only surrounding whitespace. Do not retouch, recolour, stitch panels, or upscale. Keep the
  resolution at least twice the rendered width and the file under ~400 KB (WebP for photos, PNG for line
  art).
- Put the provenance in an HTML comment directly above the figure so it survives the translation:

```html
<!-- Source: <authors>, <title> (<year>), Figure <n>. Licence: CC BY 4.0. Retrieved <YYYY-MM-DD>. Cropped to remove whitespace. -->
<figure class="diagram figure-plate">
  <img src="/papers/<slug>/figure-2-training-pipeline.webp" alt="English description of what the figure shows" width="1280" height="720" loading="lazy" decoding="async" />
  <figcaption>Figure 2 of the paper: what to look at. <a href="https://…">Source</a> · CC BY 4.0</figcaption>
</figure>
```

`figure-plate` keeps the paper's white background in both themes; `diagram` gives it the site frame.

If you borrow a figure, the prose must still do the analysis: point at the panel, say what it shows that
the text does not, and flag what it hides (axis ranges, omitted baselines, missing error bars). A figure
dropped in without commentary is decoration.
