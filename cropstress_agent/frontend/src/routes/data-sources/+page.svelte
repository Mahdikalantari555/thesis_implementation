<script lang="ts">
  /** Data Sources — provenance overview: what every number is derived from. */
  import { onMount } from 'svelte';
  import { api } from '$lib/api';
  import { t } from '$lib/i18n';

  let ds: any = null;
  let error = '';
  let showAllQa = false;

  onMount(async () => {
    try { ds = await api.dataSources(); }
    catch (e: any) { error = e.message; }
  });

  function indexDefs(): Array<[string, any]> {
    return Object.entries(ds?.indices?.definitions || {});
  }
  function qaScenes(): Array<[string, any]> {
    return Object.entries(ds?.qa?.convention_by_scene || {});
  }
</script>

<div class="p-4 space-y-3 max-w-[1200px] mx-auto">
  <div>
    <h1 class="text-lg font-semibold">{$t('dataSources.title')}</h1>
    <p class="text-xs text-dim mt-0.5">{$t('dataSources.subtitle')}</p>
  </div>
  {#if error}<div class="panel p-2 text-xs text-warn">{error}</div>{/if}

  {#if ds}
    {#if ds.configured === false}
      <div class="panel p-3 text-xs text-dim flex items-center justify-between gap-3 flex-wrap">
        <span>{$t('dataSources.unconfiguredNotice')}</span>
        <a class="btn-primary text-xs" href="/settings">{$t('overview.openSettings')}</a>
      </div>
    {/if}
    <div class="grid md:grid-cols-2 gap-3">
      <!-- provider -->
      <div class="panel p-3">
        <div class="text-[10px] uppercase tracking-wider text-dim mb-1.5">{$t('dataSources.rasterProvider')}</div>
        <div class="text-sm font-semibold">
          {ds.provider?.name}
          {#if ds.configured === false}
            <span class="chip bg-panel2 text-dim border border-border ms-1">{$t('provenance.unconfiguredBadge')}</span>
          {:else if ds.synthetic}
            <span class="chip bg-warn/10 text-warn border border-warn/30 ms-1">{$t('dataSources.synthetic')}</span>
          {:else}
            <span class="chip bg-accent/10 text-accent border border-accent/30 ms-1">{$t('dataSources.real')}</span>
          {/if}
        </div>
        <div class="text-[11px] font-mono text-dim mt-1 space-y-0.5">
          <div>{$t('dataSources.scenes', { count: ds.provider?.scene_count ?? 0 })} · {$t('dataSources.fields', { count: ds.provider?.field_count ?? 0 })}</div>
          {#if ds.provider?.root_name || ds.provider?.root}<div>{$t('dataSources.root', { value: ds.provider.root_name || ds.provider.root })}</div>{/if}
          {#if ds.provider?.product}<div>{$t('dataSources.product', { value: ds.provider.product })}</div>{/if}
          <div>{$t('dataSources.datasetVersion', { value: ds.dataset_version })}</div>
          <div>{$t('dataSources.featureVersion', { value: ds.feature_version })}</div>
        </div>
      </div>

      <!-- QA -->
      <div class="panel p-3">
        <div class="text-[10px] uppercase tracking-wider text-dim mb-1.5">{$t('dataSources.qaConventions')}</div>
        <div class="text-[11px] font-mono text-dim mb-1" dir="ltr">
          {$t('dataSources.qaFilterModeLabel', { mode: ds.qa_filter_mode || 'flags_only' })}
        </div>
        <div class="text-[11px] font-mono text-dim mb-1" dir="ltr">
          {$t('dataSources.known', {
            list: (Array.isArray(ds.qa?.known_conventions)
              ? ds.qa.known_conventions
              : Object.keys(ds.qa?.known_conventions || {})).join(', ') || '—'
          })}
        </div>
        {@const allQa = qaScenes()}
        {@const visibleQa = showAllQa ? allQa : allQa.slice(-10)}
        <div class="max-h-48 overflow-y-auto text-[11px] font-mono">
          {#each visibleQa as [date, conv]}
            <div class="flex justify-between border-t border-border/40 py-0.5">
              <span>{date}</span><span class="text-txt">{conv}</span>
            </div>
          {/each}
        </div>
        {#if allQa.length > 10}
          <button class="btn-ghost !px-2 !py-0.5 text-[10px] mt-1" on:click={() => (showAllQa = !showAllQa)}>
            {showAllQa ? $t('common.showRecent') : $t('common.showAllCount', { count: allQa.length })}
          </button>
        {/if}
        <div class="text-[10px] text-dim mt-1">{$t('dataSources.qaNote')}</div>
      </div>

      <!-- indices -->
      <div class="panel p-3">
        <div class="text-[10px] uppercase tracking-wider text-dim mb-1.5">
          {$t('dataSources.indexRegistry', { version: ds.indices?.registry_version })}
        </div>
        <table class="w-full text-[11px] font-mono">
          <thead><tr class="text-dim text-start"><th>{$t('dataSources.index')}</th><th>{$t('dataSources.version')}</th><th>{$t('dataSources.formula')}</th></tr></thead>
          <tbody>
            {#each indexDefs() as [name, def]}
              <tr class="border-t border-border/40">
                <td class="py-0.5 pr-2 uppercase">{name}</td>
                <td class="py-0.5 pr-2 text-dim">{def.version}</td>
                <td class="py-0.5 text-dim">{def.formula}</td>
              </tr>
            {/each}
          </tbody>
        </table>
        <div class="text-[10px] text-dim mt-1">{$t('dataSources.indicesNote')}</div>
      </div>

      <!-- detection -->
      <div class="panel p-3">
        <div class="text-[10px] uppercase tracking-wider text-dim mb-1.5">{$t('dataSources.anomalyDetection')}</div>
        <div class="text-[11px] font-mono text-dim mb-1">{ds.detection?.engine}</div>
        <div class="flex flex-wrap gap-1 mb-1.5">
          {#each ds.detection?.methods || [] as m}
            <span class="chip border border-border text-dim">{m.replace(/_/g, ' ')}</span>
          {/each}
        </div>
        <div class="text-[11px] text-warn/90">
          {$t('dataSources.clusteringUsed', { value: String(ds.detection?.clustering_used) })} — {ds.detection?.note}
        </div>
      </div>

      <!-- weather -->
      <div class="panel p-3">
        <div class="text-[10px] uppercase tracking-wider text-dim mb-1.5">{$t('dataSources.weatherOverlay')}</div>
        {#if ds.weather?.enabled === false}
          <div class="text-[11px] text-dim">{$t('dataSources.weatherDisabled')}</div>
        {:else}
          <div class="text-sm font-semibold">{ds.weather?.name}</div>
          <div class="text-[11px] font-mono text-dim mt-0.5">
            {ds.weather?.archive_url || ''}<br />
            {$t('dataSources.kind', { value: ds.weather?.source_kind || $t('dataSources.reanalysis') })} ·
            {$t('dataSources.cache', { value: ds.weather?.cache || '—' })}
          </div>
          <div class="text-[11px] text-warn/90 mt-1">{ds.weather?.disclaimer || ''}</div>
        {/if}
      </div>

      <!-- annotations -->
      <div class="panel p-3">
        <div class="text-[10px] uppercase tracking-wider text-dim mb-1.5">{$t('dataSources.annotationTaxonomy')}</div>
        <div class="flex flex-wrap gap-1 mb-1.5">
          {#each ds.annotations?.labels || [] as l}
            <span class="chip border border-border text-txt">{l.replace(/_/g, ' ')}</span>
          {/each}
        </div>
        <div class="text-[11px] font-mono text-dim">
          {$t('dataSources.causesOptional', { list: (ds.annotations?.causes || []).map((c) => c.replace(/_/g, ' ')).join(', ') || '—' })}
        </div>
        <div class="text-[10px] text-dim mt-1">{ds.annotations?.note || ''}</div>
      </div>
    </div>
  {:else if !error}
    <div class="text-xs text-dim animate-pulse">{$t('dataSources.loading')}</div>
  {/if}
</div>
