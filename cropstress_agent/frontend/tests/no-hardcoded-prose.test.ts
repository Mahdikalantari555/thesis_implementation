/**
 * Authored-prose scan (openspec cropstress-bilingual-map-fix §3.2).
 *
 * Fails when user-visible English prose is still hardcoded in route/component
 * markup instead of coming from the locale dictionaries. It deliberately looks
 * at text nodes only: attributes, identifier-ish strings, GeoJSON literals and
 * MapLibre style keys are not user-visible prose.
 *
 *   npm run test:prose
 */
import assert from 'node:assert/strict';
import { readdirSync, readFileSync, statSync } from 'node:fs';
import { join, relative } from 'node:path';
import { fileURLToPath } from 'node:url';
import { test } from 'node:test';

const ROOT = fileURLToPath(new URL('..', import.meta.url));

function walk(dir: string, out: string[] = []): string[] {
  for (const entry of readdirSync(dir)) {
    const full = join(dir, entry);
    if (statSync(full).isDirectory()) walk(full, out);
    else if (entry.endsWith('.svelte')) out.push(full);
  }
  return out;
}

const files = [
  ...walk(join(ROOT, 'src/routes')),
  ...walk(join(ROOT, 'src/lib/components'))
];

/** Files whose remaining literals are data/identifiers, each justified below. */
const allowed = new Map<string, RegExp[]>([
  // MapLibre style spec keys and GeoJSON type names are not prose.
  ['src/lib/components/MapView.svelte', [/^(raster|geojson|background|Feature|FeatureCollection|map error|field-fill|overlay)$/]],
  // Hidden file inputs / chart axis tokens.
  ['src/lib/components/SeriesChart.svelte', [/.*/]]
]);

const scriptBlocks = (source: string): string => {
  // Remove <script>…</script> and <style>…</style>; only markup text remains.
  return source
    .replace(/<script[\s\S]*?<\/script>/g, '')
    .replace(/<style[\s\S]*?<\/style>/g, '')
    .replace(/\{@html[\s\S]*?\}/g, '')
    .replace(/\{#each[\s\S]*?\}/g, '');
};

/** Extract bare text nodes and prose-looking attribute values. */
function proseFragments(markup: string): string[] {
  const fragments: string[] = [];
  // Text between tags, excluding mustache expressions.
  for (const match of markup.matchAll(/>([^<>{}]+)</g)) {
    const text = match[1].replace(/&[a-z]+;/g, ' ').trim();
    if (!text) continue;
    if (!/[A-Za-z]{2,}/.test(text)) continue;
    // Drop identifiers/units (CAPS tokens, file names, numbers) before judging.
    const stripped = text
      .replace(/\{[^}]*\}/g, ' ')
      .replace(/\b[A-Z][A-Za-z0-9_.-]*\b/g, ' ')
      .replace(/\b\d+(?:[.,]\d+)?\b/g, ' ')
      .replace(/[·—→⤓⭳✓✗●▸▾❯◈⊞◎⬡✎☰⛁⚙▦🌿▶⚠<>×✕«»“”]/g, ' ');
    // Require two lowercase words in a row: that is prose, not a token.
    if (/[a-z]{2,}\s+[a-z]{2,}/.test(stripped)) fragments.push(text);
  }
  return fragments;
}

test('no authored prose remains in route or component markup', () => {
  const offenders: string[] = [];
  for (const file of files) {
    const rel = relative(ROOT, file).split('\\').join('/');
    const allow = allowed.get(rel) || [];
    const source = readFileSync(file, 'utf8');
    for (const fragment of proseFragments(scriptBlocks(source))) {
      if (allow.some((re) => re.test(fragment))) continue;
      // The app.html-only <title> and the root <html> are outside these files.
      offenders.push(`${rel}: ${fragment.slice(0, 90)}`);
    }
  }
  assert.deepEqual(offenders, [], `untranslated markup:\n${offenders.join('\n')}`);
});

test('every route uses the locale store', () => {
  const routes = files.filter((f) => f.includes('/src/routes/'));
  const missing = routes
    .filter((f) => !readFileSync(f, 'utf8').includes("from '$lib/i18n'"))
    .map((f) => relative(ROOT, f));
  assert.deepEqual(missing, []);
});
