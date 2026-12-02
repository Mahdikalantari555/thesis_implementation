/**
 * Locale dictionary parity and scientific-meaning checks
 * (openspec cropstress-bilingual-map-fix §3.1/§3.4).
 *
 * Runs with Node's built-in test runner and Vite's TypeScript transform:
 *
 *   npm run test:i18n
 *
 * It fails when:
 *  - a key exists in one locale and not the other, or is empty;
 *  - the two locales disagree on interpolation placeholders;
 *  - Persian strings contain Arabic ي/ك, ASCII digits in prose, or a space
 *    where Persian orthography requires a ZWNJ;
 *  - provenance/uncertainty wording (synthetic, real, anomaly ≠ diagnosis,
 *    reanalysis, not-interpolated) is missing from either locale.
 */
import assert from 'node:assert/strict';
import { test } from 'node:test';

import en from '../src/lib/i18n/en.ts';
import fa from '../src/lib/i18n/fa.ts';

/** @typedef {Record<string, unknown>} Dict */

function flatten(node: unknown, prefix = '', out: Record<string, string> = {}): Record<string, string> {
  assert.ok(node && typeof node === 'object', `expected object at "${prefix || '<root>'}"`);
  for (const [key, value] of Object.entries(node as Dict)) {
    const path = prefix ? `${prefix}.${key}` : key;
    if (value && typeof value === 'object') flatten(value, path, out);
    else {
      assert.equal(typeof value, 'string', `non-string leaf at ${path}`);
      out[path] = value as string;
    }
  }
  return out;
}

const EN = flatten(en);
const FA = flatten(fa);

const placeholders = (value: string) =>
  [...value.matchAll(/\{(\w+)\}/g)].map((m) => m[1]).sort();

test('en and fa expose the identical key set', () => {
  const enKeys = Object.keys(EN).sort();
  const faKeys = Object.keys(FA).sort();
  const missingInFa = enKeys.filter((k) => !(k in FA));
  const extraInFa = faKeys.filter((k) => !(k in EN));
  assert.deepEqual(missingInFa, [], 'keys missing from fa');
  assert.deepEqual(extraInFa, [], 'keys not present in en');
  assert.ok(enKeys.length > 400, `expected a full dictionary, got ${enKeys.length} keys`);
});

test('no locale entry is empty or a bare placeholder', () => {
  for (const [key, value] of [...Object.entries(EN), ...Object.entries(FA)]) {
    assert.ok(value.trim().length > 0, `${key} is empty`);
    assert.notEqual(value.trim(), key, `${key} falls back to its own key`);
  }
});

test('interpolation placeholders agree between locales', () => {
  for (const key of Object.keys(EN)) {
    assert.deepEqual(placeholders(FA[key]), placeholders(EN[key]), `placeholder mismatch at ${key}`);
  }
});

test('Persian strings use Persian letters, digits and ZWNJ', () => {
  const problems: string[] = [];
  for (const [key, value] of Object.entries(FA)) {
    if (/[\u064A\u0643]/.test(value)) problems.push(`${key}: Arabic ي/ك`);
    // Placeholders (`{count}`) and verbatim Latin identifiers/constants
    // (WGS84, Landsat C2, field IDs R12-06, factors 2.75e-5) are not prose.
    const prose = value
      .replace(/\{\w+\}/g, ' ')
      .replace(/[A-Za-z][A-Za-z0-9._\-/=]*/g, ' ')
      .replace(/[0-9][0-9.eE+\-]*/g, ' ');
    if (/[0-9]/.test(prose) && /[\u0600-\u06FF]/.test(prose)) {
      problems.push(`${key}: ASCII digits in Persian prose`);
    }
    if (/ (می|ها|های|تر|ترین|شده|نمی) /.test(value)) problems.push(`${key}: missing ZWNJ`);
  }
  assert.deepEqual(problems, []);
});

test('provenance and uncertainty wording survives translation', () => {
  // Each claim must exist in both locales with the same meaning.
  const claims: Array<[string, RegExp, RegExp]> = [
    ['provenance.syntheticBadge', /synthetic/i, /مصنوعی/],
    ['provenance.realBadge', /real/i, /واقعی/],
    ['provenance.syntheticSuffix', /not real crop stress/i, /مشاهدات واقعی/],
    ['provenance.realSuffix', /not verified stress labels/i, /نه برچسب تأییدشدهٔ تنش/],
    ['provenance.anomalyDisclaimer', /not verified stress labels/i, /نه برچسب تأییدشدهٔ تنش/],
    ['provenance.notDiagnosis', /never verified stress/i, /هرگز تشخیص/],
    ['expert.reanalysis', /not field measurements/i, /نه اندازه‌گیری میدانی/],
    ['expert.partialWindow', /never padded or interpolated/i, /هرگز پر یا درون‌یابی/],
    ['expert.anomalyWarning', /NOT verified stress labels/i, /نه برچسب تأییدشدهٔ تنش/],
    ['expert.labelsNote', /never causal diagnoses/i, /هرگز تشخیص علّی/],
    ['validation.honesty', /never verified labels/i, /هرگز برچسب تأییدشده/],
    ['workspace.unsupervisedNote', /not diagnosed causes/i, /نه علت‌های تشخیص‌داده‌شده/],
    ['map.clickPrompt', /not verified stress labels/i, /نه برچسب تأییدشدهٔ تنش/],
    ['common.syntheticData', /synthetic/i, /مصنوعی/],
    ['common.realData', /real/i, /واقعی/]
  ];
  for (const [key, enRe, faRe] of claims) {
    assert.match(EN[key], enRe, `English wording drifted at ${key}`);
    assert.match(FA[key], faRe, `Persian wording drifted at ${key}`);
  }
});

test('units and CRS tokens are never translated away', () => {
  // Scientific identifiers stay verbatim in both locales.
  for (const key of ['layers.ndvi']) {
    assert.equal(FA[key], EN[key], `${key} must keep the index name verbatim`);
  }
  // Index acronyms stay verbatim; descriptive parentheticals are translated.
  for (const key of ['layers.ndmi', 'layers.ndwi', 'layers.savi']) {
    assert.match(FA[key], /^(NDMI|NDWI|SAVI)/, `${key} must start with its index name`);
  }
  // SAVI keeps the acronym and the L factor; only the digits are localized.
  assert.match(FA['layers.savi'], /^SAVI/);
  assert.match(FA['layers.savi'], /[۰-۹]/);
  assert.match(EN['map.provenance'], /\{crs\}/);
  assert.match(FA['map.provenance'], /\{crs\}/);
  assert.match(EN['map.provenanceWgs84'], /WGS84/);
  assert.match(FA['map.provenanceWgs84'], /WGS84/);
});
