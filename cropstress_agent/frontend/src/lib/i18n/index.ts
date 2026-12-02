/**
 * Locale store and typed translation helper.
 *
 * - `en` is the source of truth for the key set; `fa` is declared as `Messages`
 *   so a missing or extra Persian key is a type error at `npm run check`.
 * - The chosen locale is persisted in `localStorage` and re-applied on reload.
 * - `lang`/`dir` are set reactively by `+layout.svelte`; `app.html` contains a
 *   tiny pre-paint script so a stored Persian locale never flashes LTR.
 *
 * API numeric values are interpolated verbatim: the UI never rounds, replaces or
 * digit-converts a scientific value for presentation.
 */
import { derived, get, writable } from 'svelte/store';
import en, { type Messages } from './en';
import fa from './fa';

export type { Messages };
export type Locale = 'en' | 'fa';
export type MessageVars = Record<string, string | number>;

export const LOCALES: readonly Locale[] = ['en', 'fa'] as const;
export const DEFAULT_LOCALE: Locale = 'en';
export const LOCALE_STORAGE_KEY = 'cropstress.locale';

export const dictionaries: Record<Locale, Messages> = { en, fa };

type Primitive = string;
type DotKeys<T> = {
  [K in keyof T & string]: T[K] extends Primitive ? K : `${K}.${DotKeys<T[K]>}`;
}[keyof T & string];

/** Every message key, e.g. `'map.clickPrompt'` or `'nav.expert'`. */
export type MessageKey = DotKeys<Messages>;

export function isLocale(value: unknown): value is Locale {
  return typeof value === 'string' && (LOCALES as readonly string[]).includes(value);
}

export function dirFor(loc: Locale): 'ltr' | 'rtl' {
  return loc === 'fa' ? 'rtl' : 'ltr';
}

function readStoredLocale(): Locale | null {
  if (typeof window === 'undefined') return null;
  try {
    const raw = window.localStorage.getItem(LOCALE_STORAGE_KEY);
    return isLocale(raw) ? raw : null;
  } catch {
    return null; // private mode / storage disabled → English default
  }
}

function persistLocale(loc: Locale): void {
  if (typeof window === 'undefined') return;
  try {
    window.localStorage.setItem(LOCALE_STORAGE_KEY, loc);
  } catch {
    /* storage unavailable: the in-memory store still drives the UI */
  }
}

function lookup(loc: Locale, key: MessageKey): string {
  const parts = key.split('.');
  let node: unknown = dictionaries[loc];
  for (const part of parts) {
    if (typeof node !== 'object' || node === null) return key;
    node = (node as Record<string, unknown>)[part];
  }
  return typeof node === 'string' ? node : key;
}

const PLACEHOLDER = /\{(\w+)\}/g;

export function interpolate(template: string, vars?: MessageVars): string {
  if (!vars) return template;
  return template.replace(PLACEHOLDER, (match, name: string) => {
    const value = vars[name];
    return value === undefined ? match : String(value);
  });
}

/**
 * Translate with the CURRENT locale (non-reactive). Use inside event handlers
 * and other script code; markup should use `$t(...)` so labels re-render when
 * the locale changes.
 */
export function msg(key: MessageKey, vars?: MessageVars): string {
  return translate(get(locale), key, vars);
}

/** Narrow a dynamically built key (e.g. `types.${value}`) to `MessageKey`. */
export function dynamicKey(key: string): MessageKey {
  return key as MessageKey;
}

/** Pure translation: `translate('fa', 'nav.map')`. */
export function translate(loc: Locale, key: MessageKey, vars?: MessageVars): string {
  return interpolate(lookup(loc, key), vars);
}

/** Owned mutable locale store (defaults to English, hydrated from storage). */
export const locale = writable<Locale>(DEFAULT_LOCALE);

export function setLocale(next: Locale): void {
  locale.set(next);
  persistLocale(next);
}

export function toggleLocale(): Locale {
  const next: Locale = get(locale) === 'en' ? 'fa' : 'en';
  setLocale(next);
  return next;
}

/** Apply the stored locale (call once, browser only, before first render). */
export function hydrateLocale(): Locale {
  const stored = readStoredLocale();
  if (stored) locale.set(stored);
  return get(locale);
}

export const direction = derived(locale, ($locale) => dirFor($locale));

/** `$t('nav.map', { n: 3 })` — reactive translation function. */
export const t = derived(locale, ($locale) => (key: MessageKey, vars?: MessageVars) =>
  translate($locale, key, vars)
);

/** Convenience derived for `lang`/`dir`/`isRtl` in the layout. */
export const localeInfo = derived(locale, ($locale) => ({
  locale: $locale,
  lang: $locale,
  dir: dirFor($locale),
  isRtl: $locale === 'fa'
}));
