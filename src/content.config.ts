import { defineCollection } from 'astro:content';
import { z } from 'astro/zod';
import { glob } from 'astro/loaders';

/**
 * Translations live beside their originals under `src/content/pt-br/`.
 * Slugs are never translated: a page's path is the same in both languages,
 * which keeps the language toggle a simple prefix swap.
 *
 * Each pair of collections shares one schema so the rendered entry has the
 * same shape in either language.
 */

/** Dated, time-ordered devlogs and essays. */
const writingSchema = z.object({
  title: z.string(),
  date: z.coerce.date(),
  summary: z.string(),
  tags: z.array(z.string()).default([]),
  draft: z.boolean().default(false),
});

/** Evergreen reference pages. Slugs are permanent: never rename these files. */
const notesSchema = z.object({
  title: z.string(),
  summary: z.string(),
  tags: z.array(z.string()).default([]),
  /** When the page was started. */
  created: z.coerce.date().optional(),
  /** Shown as "last reviewed" so readers can judge freshness. */
  updated: z.coerce.date().optional(),
  /** Pinned ordering in the notes index; lower comes first. */
  order: z.number().default(100),
  draft: z.boolean().default(false),
});

/**
 * Close readings of papers and articles. The subject is external, so the
 * frontmatter carries citation data rather than just a title.
 */
const papersSchema = z.object({
  /** The source's title, not your own headline. */
  title: z.string(),
  authors: z.array(z.string()).default([]),
  year: z.number().int().optional(),
  venue: z.string().optional(),
  /** Canonical link to the paper or article. */
  link: z.url().optional(),
  kind: z.enum(['paper', 'preprint', 'article', 'book', 'talk']).default('paper'),
  /** When the analysis was written. */
  date: z.coerce.date(),
  /** The one-line takeaway. */
  summary: z.string(),
  status: z.enum(['skimmed', 'read', 'studied']).default('read'),
  tags: z.array(z.string()).default([]),
  draft: z.boolean().default(false),
});

const collection = <S extends z.ZodType>(base: string, schema: S) =>
  defineCollection({ loader: glob({ pattern: '**/*.md', base }), schema });

export const collections = {
  writing: collection('./src/content/writing', writingSchema),
  notes: collection('./src/content/notes', notesSchema),
  papers: collection('./src/content/papers', papersSchema),
  writingPt: collection('./src/content/pt-br/writing', writingSchema),
  notesPt: collection('./src/content/pt-br/notes', notesSchema),
  papersPt: collection('./src/content/pt-br/papers', papersSchema),
};
