import { getCollection, type CollectionEntry } from 'astro:content';
import type { Lang } from '../i18n';
import { slugifyTag } from './utils';

/**
 * Language-aware access to the content collections.
 *
 * English is the source of truth: every slug exists there first. For `/pt-br/`
 * a translation is overlaid when present; otherwise the English entry is
 * returned with `inLanguage: false` so pages can show a fallback banner,
 * drop their hreflang links, and stay out of the search index.
 */

export type WritingEntry = CollectionEntry<'writing'>;
export type NotesEntry = CollectionEntry<'notes'>;
export type PapersEntry = CollectionEntry<'papers'>;

export type LocalizedEntry<E> = E & {
  /** The entry body is in the language of the page. */
  inLanguage: boolean;
  /** A translation exists in the other language, so hreflang is safe. */
  hasTranslation: boolean;
};

const isPublished = ({ data }: { data: { draft: boolean } }) => !data.draft;

function merge<E extends { id: string }>(
  originals: E[],
  translations: E[],
  lang: Lang,
): LocalizedEntry<E>[] {
  const translatedBySlug = new Map(translations.map((entry) => [entry.id, entry]));
  const merged: LocalizedEntry<E>[] = originals.map((original) => {
    const translation = translatedBySlug.get(original.id);
    translatedBySlug.delete(original.id);

    if (lang === 'en') {
      return { ...original, inLanguage: true, hasTranslation: Boolean(translation) };
    }
    if (translation) {
      return { ...translation, id: original.id, inLanguage: true, hasTranslation: true };
    }
    return { ...original, inLanguage: false, hasTranslation: false };
  });

  // A translation without an English original still gets published in pt-BR.
  if (lang !== 'en') {
    for (const translation of translatedBySlug.values()) {
      merged.push({ ...translation, inLanguage: true, hasTranslation: true });
    }
  }

  return merged;
}

export async function getWriting(lang: Lang): Promise<LocalizedEntry<WritingEntry>[]> {
  const [originals, translations] = await Promise.all([
    getCollection('writing', isPublished),
    getCollection('writingPt', isPublished),
  ]);
  // The pt-BR collection shares this schema; only the collection name differs.
  return merge(originals, translations as unknown as WritingEntry[], lang);
}

export async function getNotes(lang: Lang): Promise<LocalizedEntry<NotesEntry>[]> {
  const [originals, translations] = await Promise.all([
    getCollection('notes', isPublished),
    getCollection('notesPt', isPublished),
  ]);
  return merge(originals, translations as unknown as NotesEntry[], lang);
}

export async function getPapers(lang: Lang): Promise<LocalizedEntry<PapersEntry>[]> {
  const [originals, translations] = await Promise.all([
    getCollection('papers', isPublished),
    getCollection('papersPt', isPublished),
  ]);
  return merge(originals, translations as unknown as PapersEntry[], lang);
}

export interface TagBucket {
  slug: string;
  label: string;
  posts: LocalizedEntry<WritingEntry>[];
  notes: LocalizedEntry<NotesEntry>[];
  papers: LocalizedEntry<PapersEntry>[];
}

/** Every tag in a language, with the entries that carry it. */
export async function getTagBuckets(lang: Lang): Promise<Map<string, TagBucket>> {
  const [posts, notes, papers] = await Promise.all([
    getWriting(lang),
    getNotes(lang),
    getPapers(lang),
  ]);

  const buckets = new Map<string, TagBucket>();
  const bucket = (tag: string) => {
    const slug = slugifyTag(tag);
    const existing = buckets.get(slug);
    if (existing) return existing;
    const created: TagBucket = { slug, label: tag, posts: [], notes: [], papers: [] };
    buckets.set(slug, created);
    return created;
  };

  for (const post of posts) {
    for (const tag of post.data.tags) bucket(tag).posts.push(post);
  }
  for (const note of notes) {
    for (const tag of note.data.tags) bucket(tag).notes.push(note);
  }
  for (const paper of papers) {
    for (const tag of paper.data.tags) bucket(tag).papers.push(paper);
  }

  return buckets;
}
