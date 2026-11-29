import rss from '@astrojs/rss';
import { SITE } from '../consts';
import { HTML_LANG, localePath, type Lang } from '../i18n';
import { ui } from '../i18n/ui';
import { getPapers, getWriting } from './content';

/**
 * One feed per language. The Portuguese feed only carries entries that are
 * actually translated: English fallbacks would be a confusing read.
 */
export async function buildFeed(lang: Lang, site: URL | undefined) {
  const t = ui[lang];
  const [posts, papers] = await Promise.all([getWriting(lang), getPapers(lang)]);

  const items = [
    ...posts
      .filter((post) => post.inLanguage)
      .map((post) => ({
        title: post.data.title,
        pubDate: post.data.date,
        description: post.data.summary,
        link: localePath(lang, `/writing/${post.id}/`),
        categories: post.data.tags,
      })),
    ...papers
      .filter((paper) => paper.inLanguage)
      .map((paper) => ({
        title: paper.data.title,
        pubDate: paper.data.date,
        description: paper.data.summary,
        link: localePath(lang, `/papers/${paper.id}/`),
        categories: paper.data.tags,
      })),
  ].sort((a, b) => b.pubDate.valueOf() - a.pubDate.valueOf());

  return rss({
    title: `${SITE.title}${t.rssSuffix}`,
    description: t.site.description,
    site: site ?? SITE.url,
    items,
    customData: `<language>${HTML_LANG[lang]}</language>`,
  });
}
