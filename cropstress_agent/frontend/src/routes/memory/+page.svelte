<script lang="ts">
  import { onMount } from 'svelte';
  import PaginationBar from '$lib/components/PaginationBar.svelte';
  import { api, TYPE_COLORS, fmt, typeKey } from '$lib/api';
  import { t, dynamicKey } from '$lib/i18n';
  import { paginateSlice } from '$lib/expertUtils';

  let records: any[] = [];
  let fields: string[] = [];
  let fieldFilter = '';
  let typeFilter = '';
  let error = '';
  let loading = true;
  let feedbackId = 0;
  let feedbackText = '';
  let page = 1;

  const TYPES = ['spectral_anomaly', 'ndvi_trend_deviation', 'spatial_anomaly', 'persistent_anomaly', 'uncertain_observation'];

  onMount(load);
  async function load() {
    loading = true;
    try {
      const [mem, fl] = await Promise.all([
        api.memory({ limit: 200 }),
        api.fields()
      ]);
      records = mem.records;
      fields = fl.fields.map((f: any) => f.id);
    } catch (e: any) {
      error = e.message;
    } finally {
      loading = false;
    }
  }

  async function applyFilters() {
    loading = true;
    try {
      const res = await api.memory({
        field_id: fieldFilter || undefined,
        anomaly_type: typeFilter || undefined,
        limit: 200
      });
      records = res.records;
      page = 1;
    } catch (e: any) {
      error = e.message;
    } finally {
      loading = false;
    }
  }

  async function sendFeedback(id: number) {
    if (!feedbackText.trim()) return;
    try {
      await api.feedback(id, feedbackText.trim());
      const r = records.find((x) => x.id === id);
      if (r) r.user_feedback = feedbackText.trim();
      feedbackText = ''; feedbackId = 0;
    } catch (e: any) {
      error = e.message;
    }
  }

  $: pagedRecords = paginateSlice(records, page, 15);
</script>

<div class="p-4 md:p-6 max-w-[1500px] mx-auto space-y-4">
  <div class="flex items-end justify-between flex-wrap gap-3">
    <div>
      <h1 class="text-xl font-semibold tracking-tight">{$t('memory.title')}</h1>
      <p class="text-sm text-dim mt-1">{$t('memory.subtitle')}</p>
    </div>
    <div class="text-xs font-mono text-dim">{$t('memory.records', { count: records.length })}</div>
  </div>

  <div class="panel p-3 flex gap-3 flex-wrap items-end">
    <div>
      <label class="label" for="memory-field">{$t('memory.field')}</label>
      <select id="memory-field" class="input font-mono text-xs" bind:value={fieldFilter} on:change={applyFilters}>
        <option value="">{$t('memory.allFields')}</option>
        {#each fields as f}<option value={f}>{f}</option>{/each}
      </select>
    </div>
    <div>
      <label class="label" for="memory-type">{$t('memory.anomalyType')}</label>
      <select id="memory-type" class="input text-xs" bind:value={typeFilter} on:change={applyFilters}>
        <option value="">{$t('memory.allTypes')}</option>
        {#each TYPES as ty}<option value={ty}>{$t(dynamicKey(typeKey(ty)))}</option>{/each}
      </select>
    </div>
    <button class="btn-ghost" on:click={() => { fieldFilter = ''; typeFilter = ''; applyFilters(); }}>{$t('memory.reset')}</button>
    <div class="ms-auto text-[11px] text-dim max-w-md leading-snug">{$t('memory.description')}</div>
  </div>

  {#if error}
    <div class="panel p-4 text-danger text-sm">{error}</div>
  {:else if loading}
    <div class="panel p-6 text-dim text-sm animate-pulse">{$t('memory.querying')}</div>
  {:else}
    <div class="panel overflow-x-auto">
      <table class="w-full text-xs">
        <thead class="text-dim text-start bg-panel2">
          <tr>
            <th class="px-3 py-2.5">{$t('memory.id')}</th><th>{$t('memory.date')}</th><th>{$t('memory.field')}</th><th>{$t('memory.type')}</th>
            <th class="text-end">{$t('memory.score')}</th><th class="text-end">{$t('memory.conf')}</th><th class="text-end">{$t('memory.persist')}</th>
            <th>{$t('memory.investigation')}</th><th>{$t('memory.feedback')}</th><th></th>
          </tr>
        </thead>
        <tbody class="font-mono">
          {#each pagedRecords.rows as r}
            <tr class="border-t border-border/60 hover:bg-panel2/60">
              <td class="px-3 py-2 text-dim">{r.region_id || `#${r.id}`}</td>
              <td>{r.observation_date}</td>
              <td class="text-accent">{r.field_id || '—'}</td>
              <td style="color:{TYPE_COLORS[r.anomaly_type]}">{$t(dynamicKey(typeKey(r.anomaly_type)))}</td>
              <td class="text-end">{fmt(r.score, 3)}</td>
              <td class="text-end">{fmt(r.confidence, 2)}</td>
              <td class="text-end text-dim">{fmt(r.persistence, 2)}</td>
              <td class="text-dim">{r.investigation_id || '—'}</td>
              <td>
                {#if r.user_feedback}
                  <span class="chip bg-accent/10 text-accent border border-accent/30">{r.user_feedback}</span>
                {:else if feedbackId === r.id}
                  <span class="flex gap-1">
                    <input class="input !px-2 !py-1 !text-[11px] w-28" placeholder={$t('memory.notePlaceholder')} bind:value={feedbackText} />
                    <button class="btn-primary !px-2 !py-1 !text-[11px]" on:click={() => sendFeedback(r.id)}>✓</button>
                    <button class="btn-ghost !px-2 !py-1 !text-[11px]" on:click={() => (feedbackId = 0)}>✕</button>
                  </span>
                {:else}
                  <button class="text-dim hover:text-accent text-[11px]" on:click={() => { feedbackId = r.id; feedbackText = ''; }}>{$t('memory.addFeedback')}</button>
                {/if}
              </td>
              <td class="pe-3 text-dim max-w-[260px] truncate" title={r.evidence_summary}>{r.evidence_summary}</td>
            </tr>
          {:else}
            <tr><td colspan="10" class="px-3 py-6 text-center text-dim font-sans">{$t('memory.empty')}</td></tr>
          {/each}
        </tbody>
      </table>
      <div class="px-3 pb-2 border-t border-border/50">
        <PaginationBar
          page={pagedRecords.page}
          totalPages={pagedRecords.totalPages}
          startIdx={pagedRecords.startIdx}
          endIdx={pagedRecords.endIdx}
          total={pagedRecords.total}
          on:change={(e) => (page = e.detail)}
        />
      </div>
    </div>
  {/if}
</div>
