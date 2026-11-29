import { defineConfig } from 'astro/config';
import sitemap from '@astrojs/sitemap';
import { unified } from '@astrojs/markdown-remark';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';

// TODO: replace with your real domain. Used for canonical URLs, sitemap and RSS.
export default defineConfig({
  site: 'https://ghidoni.github.io',
  i18n: {
    // English stays at the root; Portuguese lives under /pt-br/.
    defaultLocale: 'en',
    locales: ['en', 'pt-br'],
    routing: { prefixDefaultLocale: false },
  },
  integrations: [
    sitemap({
      i18n: {
        defaultLocale: 'en',
        locales: { en: 'en', 'pt-br': 'pt-BR' },
      },
      // The plugin pairs every /pt-br/ mirror, including English fallbacks.
      // Those pages are noindex with a canonical to the English original, so
      // search engines ignore the pairing until a translation lands.
    }),
  ],
  markdown: {
    // Astro 7 defaults to the Sätteri processor; KaTeX needs the unified pipeline.
    processor: unified({
      remarkPlugins: [remarkMath],
      rehypePlugins: [rehypeKatex],
    }),
    shikiConfig: {
      theme: 'github-dark-default',
      wrap: true,
    },
  },
});
