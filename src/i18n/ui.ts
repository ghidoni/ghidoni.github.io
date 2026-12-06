import type { Lang } from './index';

/**
 * Every string the site chrome needs. Add a key here first, then translate it
 * in `ptBR`; the annotation below makes TypeScript fail if a key is missing.
 *
 * Routes inside prose stay as `[label](/path/)` so `linkify()` can localize
 * them. Never put user-generated content here.
 */
const en = {
  site: {
    description:
      'My thoughts, notes, readings, and other things I find interesting and useful about data science, machine learning, and software engineering.',
    now: 'Staff data scientist at Itaú Unibanco. Working on credit risk modeling.',
  },
  nav: {
    label: 'Main',
    home: 'Home',
    writing: 'writing',
    papers: 'papers',
    notes: 'notes',
    search: 'search',
  },
  skip: 'Skip to content',
  themeToggle: 'Toggle color theme',
  languageSwitch: 'Read this page in Portuguese',
  rss: 'rss',
  source: 'source',
  home: {
    greeting: 'Hi, I am',
    tail: 'and this is my website.',
    all: 'all →',
    socials: '~/socials',
    socialsLabel: 'Elsewhere',
    noWriting: 'No posts yet.',
    noPapers: 'No analyses yet.',
    noNotes: 'No notes yet.',
    noteLabel: 'note',
  },
  writing: {
    title: 'Writing',
    description: 'Dated posts, project logs and essays.',
    heading: 'Writing',
    lede: 'Project logs and essays, newest first. For evergreen reference pages, see [notes](/notes/).',
    count: (n: number) => `${n} ${n === 1 ? 'post' : 'posts'}`,
    empty: 'Nothing published yet.',
  },
  papers: {
    title: 'Papers',
    description: 'Close readings of papers and articles, with the source cited and a dated takeaway.',
    heading: 'Papers',
    lede: "Close readings of papers and articles I'm working through. Each page cites the source, states the takeaway up front, then argues with it. For my own project logs, see [writing](/writing/); for definitions, see [notes](/notes/).",
    count: (n: number) => `${n} ${n === 1 ? 'analysis' : 'analyses'}`,
    empty: 'No analyses yet.',
  },
  notes: {
    title: 'Notes',
    description: 'An evergreen library of concepts, techniques and references.',
    heading: 'Library',
    lede: 'Evergreen reference pages grouped by topic, revised over time rather than dated. For chronological project logs, see [writing](/writing/).',
    count: (n: number) => `${n} ${n === 1 ? 'page' : 'pages'}`,
    tagCount: (n: number) => `${n} ${n === 1 ? 'tag' : 'tags'}`,
    allPages: 'all pages',
    foundations: 'foundations → systems',
    empty: 'No notes yet.',
  },
  tags: {
    title: 'Tags',
    description: 'All tags used across writing, papers and notes.',
    heading: 'Tags',
    lede: 'Everything on the site, grouped by topic.',
    pageTitle: (label: string) => `Tagged: ${label}`,
    pageDescription: (label: string) => `Everything tagged ${label}.`,
    count: (n: number) => `${n} ${n === 1 ? 'entry' : 'entries'}`,
    back: 'all tags →',
  },
  entry: {
    lastReviewed: (date: string) => `last reviewed ${date}`,
    analysis: (date: string) => `analysis ${date}`,
    source: 'source',
    fallback: 'This page has not been translated yet, so the original English is shown.',
    fallbackLink: 'Read in English',
    status: {
      skimmed: 'skimmed',
      read: 'read',
      studied: 'studied',
    },
    kind: {
      paper: 'paper',
      preprint: 'preprint',
      article: 'article',
      book: 'book',
      talk: 'talk',
    },
  },
  search: {
    title: 'Search',
    description: 'Search across writing, papers and notes.',
    heading: 'Search',
    lede: 'Full-text search across writing, papers and notes, indexed at build time.',
    loading: 'Loading index…',
    missing:
      'The search index is generated during `npm run build`, so it does not exist in dev mode. Run `npm run build && npm run preview` to try it.',
  },
  rssSuffix: '',
};

export type Dictionary = typeof en;

const ptBR: Dictionary = {
  site: {
    description:
      'Meus pensamentos, notas, leituras e outras coisas que acho interessantes e úteis sobre ciência de dados, aprendizado de máquina e engenharia de software.',
    now: 'Cientista de dados especialista no Itaú Unibanco. Trabalhando com modelagem de risco de crédito.',
  },
  nav: {
    label: 'Principal',
    home: 'Início',
    writing: 'escrita',
    papers: 'artigos',
    notes: 'notas',
    search: 'busca',
  },
  skip: 'Pular para o conteúdo',
  themeToggle: 'Alternar tema de cores',
  languageSwitch: 'Ler esta página em inglês',
  rss: 'rss',
  source: 'código',
  home: {
    greeting: 'Oi, eu sou',
    tail: 'e este é o meu site.',
    all: 'todos →',
    socials: '~/redes',
    socialsLabel: 'Em outros lugares',
    noWriting: 'Nenhum post ainda.',
    noPapers: 'Nenhuma análise ainda.',
    noNotes: 'Nenhuma nota ainda.',
    noteLabel: 'nota',
  },
  writing: {
    title: 'Escrita',
    description: 'Posts datados, registros de projeto e ensaios.',
    heading: 'Escrita',
    lede: 'Registros de projeto e ensaios, mais recentes primeiro. Para páginas de referência permanentes, veja [notas](/notes/).',
    count: (n: number) => `${n} ${n === 1 ? 'post' : 'posts'}`,
    empty: 'Nada publicado ainda.',
  },
  papers: {
    title: 'Artigos',
    description:
      'Leituras atentas de artigos e papers, com a fonte citada e uma conclusão datada.',
    heading: 'Artigos',
    lede: 'Leituras atentas de artigos e papers que estou estudando. Cada página cita a fonte, enuncia a conclusão logo de início e depois dialoga com ela. Para meus registros de projeto, veja [escrita](/writing/); para definições, veja [notas](/notes/).',
    count: (n: number) => `${n} ${n === 1 ? 'análise' : 'análises'}`,
    empty: 'Nenhuma análise ainda.',
  },
  notes: {
    title: 'Notas',
    description: 'Uma biblioteca permanente de conceitos, técnicas e referências.',
    heading: 'Biblioteca',
    lede: 'Páginas de referência permanentes agrupadas por tema, revisadas ao longo do tempo em vez de datadas. Para registros cronológicos de projeto, veja [escrita](/writing/).',
    count: (n: number) => `${n} ${n === 1 ? 'página' : 'páginas'}`,
    tagCount: (n: number) => `${n} ${n === 1 ? 'tag' : 'tags'}`,
    allPages: 'todas as páginas',
    foundations: 'fundamentos → sistemas',
    empty: 'Nenhuma nota ainda.',
  },
  tags: {
    title: 'Tags',
    description: 'Todas as tags usadas em escrita, artigos e notas.',
    heading: 'Tags',
    lede: 'Tudo no site, agrupado por tema.',
    pageTitle: (label: string) => `Marcado com: ${label}`,
    pageDescription: (label: string) => `Tudo marcado com ${label}.`,
    count: (n: number) => `${n} ${n === 1 ? 'entrada' : 'entradas'}`,
    back: 'todas as tags →',
  },
  entry: {
    lastReviewed: (date: string) => `revisado em ${date}`,
    analysis: (date: string) => `análise ${date}`,
    source: 'fonte',
    fallback:
      'Esta página ainda não foi traduzida; por isso, mostramos o original em inglês.',
    fallbackLink: 'Ler em inglês',
    status: {
      skimmed: 'folheado',
      read: 'lido',
      studied: 'estudado',
    },
    kind: {
      paper: 'paper',
      preprint: 'preprint',
      article: 'artigo',
      book: 'livro',
      talk: 'palestra',
    },
  },
  search: {
    title: 'Busca',
    description: 'Busque em escrita, artigos e notas.',
    heading: 'Busca',
    lede: 'Busca em texto completo em escrita, artigos e notas, indexada no build. Apenas páginas traduzidas para o português aparecem aqui.',
    loading: 'Carregando índice…',
    missing:
      'O índice de busca é gerado durante o `npm run build`, então ele não existe em modo de desenvolvimento. Rode `npm run build && npm run preview` para testar.',
  },
  rssSuffix: ' (em português)',
};

export const ui: Record<Lang, Dictionary> = {
  en,
  'pt-br': ptBR,
};
