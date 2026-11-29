#!/usr/bin/env node
/**
 * Reports translation coverage and checks that existing pt-BR files still
 * mirror their English source structurally.
 *
 * Missing translations only warn (set STRICT_TRANSLATIONS=1 to fail), because
 * the site is designed to fall back to English. Structural mismatches always
 * fail: they mean a translation dropped a section, changed the math, or kept a
 * link pointing at the English tree.
 */
import { readdir, readFile } from 'node:fs/promises';
import path from 'node:path';

const root = 'src/content';
const collections = ['writing', 'notes', 'papers'];
const strict = process.env.STRICT_TRANSLATIONS === '1';

async function listMarkdown(dir) {
  let entries;
  try {
    entries = await readdir(dir, { withFileTypes: true });
  } catch {
    return [];
  }
  const files = [];
  for (const entry of entries) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) files.push(...(await listMarkdown(full)));
    else if (entry.name.endsWith('.md')) files.push(full);
  }
  return files;
}

const read = (file) => readFile(file, 'utf8');
const count = (re, text) => (text.match(re) ?? []).length;

function split(raw) {
  const match = raw.match(/^---\n([\s\S]*?)\n---\n?([\s\S]*)$/);
  return { frontmatter: match?.[1] ?? '', body: match?.[2] ?? raw };
}

function frontmatterKeys(frontmatter) {
  return [...frontmatter.matchAll(/^([a-zA-Z_][\w-]*):/gm)].map((m) => m[1]).sort();
}

function tagList(frontmatter) {
  const inline = frontmatter.match(/^tags:\s*\[([\s\S]*?)\]/m);
  if (inline) {
    return [...inline[1].matchAll(/'([^']+)'|"([^"]+)"/g)].map((m) => m[1] ?? m[2]).sort();
  }
  const block = frontmatter.match(/^tags:\s*\n((?:[ \t]+-[^\n]*\n?)*)/m);
  if (block) {
    return [...block[1].matchAll(/-[ \t]*['"]?([^'"\n]+)['"]?/g)]
      .map((m) => m[1].trim())
      .sort();
  }
  return [];
}

function markdownLinks(body) {
  return [...body.matchAll(/\]\((\/[^)\s#]+)/g)].map((m) => m[1]);
}

function compare(sourceRaw, translationRaw) {
  const source = split(sourceRaw);
  const translation = split(translationRaw);
  const problems = [];

  const sourceKeys = frontmatterKeys(source.frontmatter);
  const translationKeys = frontmatterKeys(translation.frontmatter);
  if (sourceKeys.join(',') !== translationKeys.join(',')) {
    problems.push(`frontmatter keys ${sourceKeys.join(',')} → ${translationKeys.join(',')}`);
  }

  const sourceTags = tagList(source.frontmatter);
  const translationTags = tagList(translation.frontmatter);
  if (sourceTags.join(',') !== translationTags.join(',')) {
    problems.push(`tags [${sourceTags.join(', ')}] → [${translationTags.join(', ')}]`);
  }

  const sourceHeadings = count(/^#{1,6}\s/gm, source.body);
  const translationHeadings = count(/^#{1,6}\s/gm, translation.body);
  if (sourceHeadings !== translationHeadings) {
    problems.push(`headings ${sourceHeadings} → ${translationHeadings}`);
  }

  const sourceMath = count(/^\$\$\s*$/gm, source.body);
  const translationMath = count(/^\$\$\s*$/gm, translation.body);
  if (sourceMath !== translationMath) {
    problems.push(`$$ blocks ${sourceMath} → ${translationMath}`);
  }

  const sourceSvg = count(/<svg\b/g, source.body);
  const translationSvg = count(/<svg\b/g, translation.body);
  if (sourceSvg !== translationSvg) {
    problems.push(`svg ${sourceSvg} → ${translationSvg}`);
  }

  const sourceFigure = count(/<figure\b/g, source.body);
  const translationFigure = count(/<figure\b/g, translation.body);
  if (sourceFigure !== translationFigure) {
    problems.push(`figures ${sourceFigure} → ${translationFigure}`);
  }

  if (source.body.includes('<!-- take:pending -->') !== translation.body.includes('<!-- take:pending -->')) {
    problems.push('take:pending marker');
  }

  const unlocalized = markdownLinks(translation.body).filter((href) => !href.startsWith('/pt-br/'));
  if (unlocalized.length > 0) {
    problems.push(`links without /pt-br: ${unlocalized.join(', ')}`);
  }

  return problems;
}

const missing = [];
let translated = 0;
let total = 0;
const structural = [];

for (const collection of collections) {
  const sourceDir = path.join(root, collection);
  const translationDir = path.join(root, 'pt-br', collection);

  for (const file of await listMarkdown(sourceDir)) {
    total += 1;
    const relative = path.relative(sourceDir, file);
    const translationFile = path.join(translationDir, relative);

    let translationRaw;
    try {
      translationRaw = await read(translationFile);
    } catch {
      missing.push(path.join(collection, relative));
      continue;
    }

    translated += 1;
    const problems = compare(await read(file), translationRaw);
    if (problems.length > 0) structural.push({ file: translationFile, problems });
  }
}

const percent = total === 0 ? 100 : Math.round((translated / total) * 100);
console.log(`\nTranslation coverage: ${translated}/${total} (${percent}%)\n`);

for (const collection of collections) {
  const missingCount = missing.filter((file) => file.startsWith(`${collection}/`)).length;
  const sourceCount = (await listMarkdown(path.join(root, collection))).length;
  console.log(`  ${collection.padEnd(8)} ${sourceCount - missingCount}/${sourceCount}`);
}

if (missing.length > 0) {
  console.log('\nMissing translations:\n');
  for (const file of missing) console.log(`  ${file}`);
}

if (structural.length > 0) {
  console.error('\n✗ Structural problems:\n');
  for (const { file, problems } of structural) {
    console.error(`  ${file}`);
    for (const problem of problems) console.error(`    - ${problem}`);
  }
}

if (missing.length === 0 && structural.length === 0) {
  console.log('\n✓ All translations present and structurally aligned.');
  process.exit(0);
}

if (structural.length > 0) process.exit(1);
if (strict && missing.length > 0) {
  console.error('\nSTRICT_TRANSLATIONS=1: missing translations are an error.');
  process.exit(1);
}
process.exit(0);
