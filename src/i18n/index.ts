/**
 * Localization primitives shared by every page and component.
 *
 * English is served from the site root and Portuguese from `/pt-br/`.
 * URLs, not cookies, decide which language a page is in: that keeps
 * shared links, crawlers and the language toggle predictable.
 */
export const LOCALES = ['en', 'pt-br'] as const;
export type Lang = (typeof LOCALES)[number];

export const DEFAULT_LOCALE: Lang = 'en';

/** BCP 47 tag used in `<html lang>` and `hreflang`. */
export const HTML_LANG: Record<Lang, string> = {
  en: 'en',
  'pt-br': 'pt-BR',
};

/** OG locale codes, e.g. `en_US`. */
export const OG_LOCALE: Record<Lang, string> = {
  en: 'en_US',
  'pt-br': 'pt_BR',
};

/** Short label shown on the language toggle (the language it links to). */
export const LOCALE_LABEL: Record<Lang, string> = {
  en: 'en',
  'pt-br': 'pt',
};

export function otherLocale(lang: Lang): Lang {
  return lang === 'en' ? 'pt-br' : 'en';
}

/** Remove the `/pt-br` prefix from a pathname, if present. */
export function stripLocale(pathname: string): string {
  if (pathname === '/pt-br' || pathname === '/pt-br/') return '/';
  if (pathname.startsWith('/pt-br/')) return pathname.slice('/pt-br'.length);
  return pathname;
}

/** Add the locale prefix to a site-relative path. */
export function localePath(lang: Lang, path: string): string {
  const clean = path.startsWith('/') ? path : `/${path}`;
  if (lang === DEFAULT_LOCALE) return clean;
  return clean === '/' ? '/pt-br/' : `/pt-br${clean}`;
}

/** The same page in the other locale. */
export function alternatePath(lang: Lang, pathname: string): string {
  return localePath(otherLocale(lang), stripLocale(pathname));
}

/**
 * Minimal inline-link renderer for UI copy. Dictionaries store routes as
 * `[label](/path/)`, which lets translations reorder the links freely while
 * keeping the hrefs locale-aware.
 */
export function linkify(text: string, lang: Lang): string {
  const escaped = text.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
  return escaped.replace(
    /\[([^\]]+)\]\(([^)]+)\)/g,
    (_, label: string, href: string) =>
      `<a href="${localePath(lang, href)}">${label}</a>`,
  );
}
