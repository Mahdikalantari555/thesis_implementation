<script lang="ts">
  import '../app.css';
  import { onMount } from 'svelte';
  import { page } from '$app/stores';
  import {
    locale,
    localeInfo,
    t,
    setLocale,
    hydrateLocale,
    type Locale
  } from '$lib/i18n';
  import { health, providerProvenance, refreshHealth } from '$lib/provider';

  // Main navigation (source-request §11): Expert Inspection is the primary
  // workspace; secondary items preserve existing functionality. Labels are
  // locale keys — never authored literals.
  const nav: Array<{ href: string; key: any; icon: string; primary?: boolean }> = [
    { href: '/', key: 'nav.overview', icon: '◈' },
    { href: '/map', key: 'nav.map', icon: '⊞' },
    { href: '/expert', key: 'nav.expert', icon: '◎', primary: true },
    { href: '/workspace', key: 'nav.workspace', icon: '⬡' },
    { href: '/annotations', key: 'nav.annotations', icon: '✎' },
    { href: '/history', key: 'nav.history', icon: '☰' },
    { href: '/data-sources', key: 'nav.dataSources', icon: '⛁' },
    { href: '/validation', key: 'nav.validation', icon: '✓' }
  ];
  const secondaryNav: Array<{ href: string; key: any; icon: string }> = [
    { href: '/console', key: 'nav.console', icon: '❯' },
    { href: '/memory', key: 'nav.memory', icon: '▦' },
    { href: '/settings', key: 'nav.settings', icon: '⚙' }
  ];

  let mounted = false;

  onMount(() => {
    // app.html already applied the stored locale before first paint; this
    // rehydrates the Svelte store and keeps lang/dir reactive afterwards.
    hydrateLocale();
    mounted = true;
    refreshHealth();
    const interval = setInterval(refreshHealth, 30000);
    return () => clearInterval(interval);
  });

  // <html lang dir> follows the store; SSR/first paint keeps the English
  // default from app.html, and this runs before the browser paints changes.
  $: if (typeof document !== 'undefined' && mounted) {
    document.documentElement.lang = $localeInfo.lang;
    document.documentElement.dir = $localeInfo.dir;
  }

  function onLocaleChange(e: Event) {
    setLocale((e.currentTarget as HTMLSelectElement).value as Locale);
  }

  // Honest provenance: every route follows the same runtime health response;
  // missing or malformed provider metadata remains explicitly unknown.
  $: synthetic = $providerProvenance === 'synthetic'
    ? true
    : $providerProvenance === 'real'
      ? false
      : undefined;
</script>

<div class="min-h-screen flex flex-col">
  <!-- top bar -->
  <header class="sticky top-0 z-40 border-b border-border bg-bg/95 backdrop-blur">
    <div class="flex items-center justify-between gap-4 px-4 h-14">
      <div class="flex items-center gap-3 min-w-0">
        <span class="text-xl" aria-hidden="true">🌿</span>
        <div class="min-w-0">
          <div class="font-semibold tracking-tight leading-none truncate">{$t('app.name')}</div>
          <div class="text-[10px] uppercase tracking-[0.18em] text-dim leading-none mt-1 truncate">
            {$t('app.tagline')}
          </div>
        </div>
        {#if $providerProvenance === 'unconfigured'}
          <span class="chip bg-panel2 text-dim border border-border ms-2">{$t('provenance.unconfiguredBadge')}</span>
        {:else if synthetic === true}
          <span class="chip bg-warn/10 text-warn border border-warn/30 ms-2">{$t('provenance.syntheticBadge')}</span>
        {:else if synthetic === false}
          <span class="chip bg-accent/10 text-accent border border-accent/30 ms-2">{$t('provenance.realBadge')}</span>
        {/if}
      </div>
      <div class="flex items-center gap-3 text-xs text-dim font-mono">
        {#if $health}
          <span class="hidden lg:flex items-center gap-1.5">
            <span class="inline-block w-2 h-2 rounded-full {$health.status === 'ok' ? 'bg-accent' : $health.status === 'unconfigured' ? 'bg-dim' : 'bg-warn'}"></span>
            {$health.status === 'ok' || $health.status === 'unconfigured' ? $t('health.ok') : $t('health.offline')}
          </span>
          <span class="hidden xl:inline">{$t('health.provider', { name: $health.provider?.name || '—' })}</span>
          {#if $health.qa_filter_mode}
            <span class="hidden xl:inline">{$health.qa_filter_mode}</span>
          {/if}
          <span class="hidden xl:inline">
            {$health.llm?.configured
              ? $t('health.llm', { model: $health.llm.model || '—' })
              : $t('health.llmOffline')}
          </span>
          <span class="hidden 2xl:inline">
            {$t('health.vision', { state: $health.vision_enabled ? $t('health.visionOn') : $t('health.visionFallback') })}
          </span>
        {/if}
        <label class="flex items-center gap-1.5">
          <span class="sr-only">{$t('locale.label')}</span>
          <select
            class="bg-bg border border-border rounded px-1.5 py-1 text-[11px] text-txt"
            aria-label={$t('locale.switchTo')}
            title={$t('locale.switchTo')}
            value={$locale}
            on:change={onLocaleChange}
          >
            <option value="en">{$t('locale.en')}</option>
            <option value="fa">{$t('locale.fa')}</option>
          </select>
        </label>
      </div>
    </div>
    <nav class="flex items-center gap-1 px-3 pb-2 overflow-x-auto" aria-label={$t('app.name')}>
      {#each nav as n}
        <a
          href={n.href}
          class="flex items-center gap-2 px-3 py-1.5 rounded-md text-sm whitespace-nowrap transition-colors
            {$page.url.pathname === n.href
              ? 'bg-accent/15 text-accent border border-accent/40'
              : 'text-dim hover:text-txt hover:bg-panel border border-transparent'}
            {n.primary ? 'font-semibold' : ''}"
        >
          <span class="text-xs opacity-70" aria-hidden="true">{n.icon}</span>
          {$t(n.key)}
        </a>
      {/each}
      <span class="flex-1"></span>
      {#each secondaryNav as n}
        <a
          href={n.href}
          class="flex items-center gap-1.5 px-2.5 py-1.5 rounded-md text-xs whitespace-nowrap transition-colors
            {$page.url.pathname === n.href
              ? 'bg-panel text-txt border border-border'
              : 'text-dim hover:text-txt hover:bg-panel border border-transparent'}"
        >
          <span class="text-[10px] opacity-70" aria-hidden="true">{n.icon}</span>
          {$t(n.key)}
        </a>
      {/each}
    </nav>
  </header>

  <main class="flex-1">
    <slot />
  </main>

  <footer class="border-t border-border px-4 py-2.5 text-[11px] text-dim flex flex-wrap gap-x-6 gap-y-1 justify-between">
    {#if $providerProvenance === 'unconfigured'}
      <span>{$t('provenance.unconfiguredFooter')}</span>
    {:else if synthetic === true}
      <span>
        {$t('provenance.syntheticPrefix')}
        <span class="text-warn">{$t('provenance.syntheticEmphasis')}</span>
        {$t('provenance.syntheticSuffix')}
      </span>
    {:else if synthetic === false}
      <span>
        {$t('provenance.realPrefix')}
        <span class="text-accent">{$t('provenance.realEmphasis')}</span>{$t('provenance.realSuffix')}
      </span>
    {:else}
      <span>{$t('provenance.unknown')}</span>
    {/if}
    <span class="font-mono">{$t('provenance.localFirst')}</span>
  </footer>
</div>
