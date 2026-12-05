<script lang="ts">
  import { onMount } from 'svelte';
  import PaginationBar from '$lib/components/PaginationBar.svelte';
  import { api, TYPE_COLORS, fmt, typeKey } from '$lib/api';
  import { t, dynamicKey } from '$lib/i18n';
  import { paginateSlice } from '$lib/expertUtils';

  let items: any[] = [];
  let selected: any = null;
  let loading = true;
  let error = '';
  let tab: 'overview' | 'trace' | 'report' = 'overview';
  let confirmDeleteId: string | null = null;
  let listPage = 1;
  let regionPage = 1;
  function setTab(id: string) { tab = id as typeof tab; }

  onMount(load);
  async function load() {
    loading = true;
    try {
      const res = await api.investigations(100);
      items = res.investigations;
      if (items.length && !selected) open(items[0].id);
    } catch (e: any) { error = e.message; }
    finally { loading = false; }
  }

  async function open(id: string) {
    try {
      selected = await api.investigation(id);
      tab = 'overview';
      regionPage = 1;
      confirmDeleteId = null;
    } catch (e: any) { error = e.message; }
  }

  async function remove(id: string) {
    try {
      await api.deleteInvestigation(id);
      if (selected?.id === id) selected = null;
      confirmDeleteId = null;
      items = items.filter((i) => i.id !== id);
    } catch (e: any) { error = e.message; }
  }

  $: pagedItems = paginateSlice(items, listPage, 10);
  $: pagedRegions = paginateSlice(selected?.report?.regions || [], regionPage, 10);
</script>

<div class="p-4 md:p-6 max-w-[1500px] mx-auto space-y-4">
  <div class="flex items-end justify-between flex-wrap gap-3">
    <div>
      <h1 class="text-xl font-semibold tracking-tight">{$t('history.title')}</h1>
      <p class="text-sm text-dim mt-1">{$t('history.subtitle')}</p>
    </div>
    <div class="text-xs font-mono text-dim">{$t('history.count', { count: items.length })}</div>
  </div>

  <div class="grid lg:grid-cols-[340px_1fr] gap-4 items-start">
    <!-- list -->
    <div class="panel">
      <div class="divide-y divide-border">
        {#if loading}
          <div class="p-4 text-sm text-dim animate-pulse">{$t('history.loading')}</div>
        {:else if error}
          <div class="p-4 text-sm text-danger">{error}</div>
        {:else}
          {#each pagedItems.rows as inv}
            <button
              class="w-full text-start p-3 hover:bg-panel2 transition-colors {selected?.id === inv.id ? 'bg-accent/8 border-s-2 border-accent' : 'border-s-2 border-transparent'}"
              on:click={() => open(inv.id)}
            >
              <div class="flex items-center justify-between gap-2">
                <span class="font-mono text-xs">{inv.id}</span>
                <span class="chip {inv.status === 'completed' ? 'bg-accent/10 text-accent' : 'bg-danger/10 text-danger'} border border-current/30">{inv.status}</span>
              </div>
              <div class="text-xs text-txt/85 mt-1 line-clamp-2">{inv.request}</div>
              <div class="text-[11px] text-dim mt-1 flex justify-between font-mono">
                <span>{inv.intent || '—'}</span>
                <span>{$t('history.regionsCount', { count: inv.n_regions, duration: inv.duration_ms })}</span>
              </div>
            </button>
          {:else}
            <div class="p-4 text-sm text-dim">{$t('history.empty')}</div>
          {/each}
        {/if}
      </div>
      {#if !loading && !error && pagedItems.total > 0}
        <div class="p-2 border-t border-border">
          <PaginationBar
            page={pagedItems.page}
            totalPages={pagedItems.totalPages}
            startIdx={pagedItems.startIdx}
            endIdx={pagedItems.endIdx}
            total={pagedItems.total}
            on:change={(e) => (listPage = e.detail)}
          />
        </div>
      {/if}
    </div>

    <!-- detail -->
    <div class="space-y-4 min-w-0">
      {#if selected}
        {@const report = selected.report || {}}
        <div class="panel p-4">
          <div class="flex items-start justify-between gap-3 flex-wrap">
            <div>
              <h2 class="font-mono text-sm">{selected.id}</h2>
              <p class="text-sm text-txt/90 mt-1">{selected.request}</p>
              <div class="text-[11px] text-dim font-mono mt-1">
                {selected.created_at} · {selected.intent} · {selected.provider_used} · {selected.duration_ms} ms ·
                {$t('history.status', { status: selected.status })}
              </div>
            </div>
            <div class="flex gap-2 items-center flex-wrap">
              <a class="btn-ghost !text-xs" href={api.exportUrl(selected.id, 'json')} target="_blank">⤓ JSON</a>
              <a class="btn-ghost !text-xs" href={api.exportUrl(selected.id, 'md')} target="_blank">⤓ MD</a>
              {#if confirmDeleteId === selected.id}
                <button class="btn-ghost !text-xs !text-danger !border-danger/60 bg-danger/10" on:click={() => remove(selected.id)}>{$t('common.confirmDelete')}</button>
                <button class="btn-ghost !text-xs" on:click={() => (confirmDeleteId = null)}>{$t('common.cancel')}</button>
              {:else}
                <button class="btn-ghost !text-xs !text-danger !border-danger/40" on:click={() => (confirmDeleteId = selected.id)}>{$t('history.delete')}</button>
              {/if}
            </div>
          </div>
          <div class="flex gap-1 mt-3 border-b border-border -mb-3">
            {#each [['overview', 'history.overview'], ['trace', 'history.trace'], ['report', 'history.report']] as [id, label]}
              <button
                class="px-3 py-1.5 text-xs -mb-px border-b-2 {tab === id ? 'border-accent text-accent' : 'border-transparent text-dim hover:text-txt'}"
                on:click={() => setTab(id)}
              >{$t(dynamicKey(label))}</button>
            {/each}
          </div>
        </div>

        {#if tab === 'overview'}
          <div class="grid md:grid-cols-3 gap-3">
            <div class="panel p-4">
              <div class="label">{$t('history.plan')}</div>
              <div class="text-sm">{selected.plan?.summary || '—'}</div>
              <div class="text-[11px] text-dim mt-1 font-mono">{$t('history.planner', { name: selected.plan?.planner || '—' })}</div>
            </div>
            <div class="panel p-4">
              <div class="label">{$t('history.evidenceEvaluation')}</div>
              <div class="text-sm">{selected.evidence?.verdict || '—'}</div>
              <div class="text-[11px] text-dim mt-1">{$t('history.confidence', { value: fmt(selected.evidence?.confidence, 2) })}</div>
            </div>
            <div class="panel p-4">
              <div class="label">{$t('history.regions')}</div>
              <div class="text-2xl font-mono text-warn">{(report.regions || []).length}</div>
              <div class="text-[11px] text-dim">{(report.fields || []).join(', ') || '—'}</div>
            </div>
          </div>
          {#if (report.regions || []).length}
            <div class="panel p-4 overflow-x-auto">
              <div class="label mb-2">{$t('history.regionTable')}</div>
              <table class="w-full text-xs font-mono">
                <thead class="text-dim text-start"><tr class="border-b border-border">
                  <th class="py-1">{$t('history.id')}</th><th>{$t('history.date')}</th><th>{$t('history.field')}</th>
                  <th>{$t('history.type')}</th><th class="text-end">{$t('history.score')}</th><th class="text-end">{$t('history.conf')}</th>
                </tr></thead>
                <tbody>
                  {#each pagedRegions.rows as r}
                    <tr class="border-b border-border/50">
                      <td class="py-1.5">{r.id}</td><td>{r.date}</td><td>{r.field_id || '—'}</td>
                      <td style="color:{TYPE_COLORS[r.anomaly_type]}">{$t(dynamicKey(typeKey(r.anomaly_type)))}</td>
                      <td class="text-end">{fmt(r.score, 3)}</td><td class="text-end">{fmt(r.confidence, 2)}</td>
                    </tr>
                  {/each}
                </tbody>
              </table>
              <PaginationBar
                page={pagedRegions.page}
                totalPages={pagedRegions.totalPages}
                startIdx={pagedRegions.startIdx}
                endIdx={pagedRegions.endIdx}
                total={pagedRegions.total}
                on:change={(e) => (regionPage = e.detail)}
              />
            </div>
          {/if}
          {#if (report.visual_evidence || []).length}
            <div class="panel p-4">
              <div class="label mb-2">{$t('history.evidenceBundles')}</div>
              <div class="grid grid-cols-2 md:grid-cols-4 gap-2">
                {#each report.visual_evidence as b}
                  {#each (b.panels || []).slice(0, 4) as p}
                    <img src={api.evidenceFile(b.bundle_id, p)} alt={p} class="rounded border border-border w-full" loading="lazy" />
                  {/each}
                {/each}
              </div>
            </div>
          {/if}

        {:else if tab === 'trace'}
          <div class="panel divide-y divide-border max-h-[65vh] overflow-y-auto">
            {#each selected.trace || [] as step}
              <div class="p-3 text-xs flex gap-3">
                <span class="text-dim w-16 shrink-0 font-mono">{step.kind}</span>
                <div class="flex-1">
                  {#if step.kind === 'tool'}
                    <span class="font-mono {step.ok ? 'text-accent' : 'text-danger'}">[{step.step}] {step.tool}</span>
                    <span class="text-dim ms-2">{step.duration_ms} ms</span>
                    <div class="mt-1 text-txt/85">{step.reasoning_summary}</div>
                    {#if !step.ok}<div class="text-danger mt-0.5 font-mono">{step.error}</div>{/if}
                  {:else}
                    <div>{step.reasoning_summary || step.error || ''}</div>
                  {/if}
                </div>
              </div>
            {/each}
          </div>

        {:else}
          {#if selected.report_md}
            <div class="panel p-5 text-sm leading-relaxed whitespace-pre-wrap overflow-x-auto max-h-[70vh] overflow-y-auto font-mono text-[12px]">{selected.report_md}</div>
          {:else}
            <div class="panel p-5 text-sm text-dim">{$t('history.noReport')}</div>
          {/if}
        {/if}
      {:else}
        <div class="panel p-8 text-sm text-dim">{$t('history.selectInvestigation')}</div>
      {/if}
    </div>
  </div>
</div>
