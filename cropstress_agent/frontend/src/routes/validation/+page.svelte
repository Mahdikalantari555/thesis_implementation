<script lang="ts">
  /**
   * Validation & Reports — dataset validation status (from
   * scripts/validate_real_dataset.py), agent investigation reports, and the
   * software-vs-science honesty boundary.
   */
  import { onMount } from 'svelte';
  import { marked } from 'marked';
  import { api } from '$lib/api';
  import { t } from '$lib/i18n';

  let val: any = null;
  let investigations: any[] = [];
  let error = '';
  let selected: any = null;

  onMount(async () => {
    try {
      const [v, inv] = await Promise.all([api.validation(), api.investigations(20)]);
      val = v;
      investigations = inv.investigations || [];
    } catch (e: any) { error = e.message; }
  });

  async function open(id: string) {
    try { selected = await api.investigation(id); }
    catch (e: any) { error = e.message; }
  }

  $: report = val?.report;
  $: statusColor = report?.status === 'pass' ? 'text-accent'
    : report?.status === 'fail' ? 'text-warn' : 'text-dim';
</script>

<div class="p-4 space-y-3 max-w-[1200px] mx-auto">
  <div>
    <h1 class="text-lg font-semibold">{$t('validation.title')}</h1>
    <p class="text-xs text-dim mt-0.5">{$t('validation.subtitle')}</p>
  </div>
  {#if error}<div class="panel p-2 text-xs text-warn">{error}</div>{/if}

  <!-- validation report -->
  <div class="panel p-3">
    <div class="flex items-center justify-between flex-wrap gap-2">
      <div class="text-[10px] uppercase tracking-wider text-dim">{$t('validation.reportTitle')}</div>
      {#if val?.available}
        <div class="text-xs font-mono {statusColor}">
          {$t('validation.counts', {
            status: String(report.status || '').toUpperCase(),
            pass: report.counts?.pass,
            warn: report.counts?.warn,
            fail: report.counts?.fail
          })}
        </div>
      {/if}
    </div>

    {#if val?.available}
      <div class="text-[11px] font-mono text-dim mt-1.5 space-y-0.5">
        <div>{$t('validation.dataset', { root: report.dataset?.root, id: report.dataset?.dataset_id || '—' })} ·
          {$t('validation.kind')} <b class={report.dataset_kind === 'real' ? 'text-accent' : 'text-warn'}>{report.dataset_kind}</b></div>
        <div>{$t('validation.datesChecked', { checked: report.n_dates_checked, available: report.n_dates_available ?? '?' })} ·
          {$t('validation.generated', { date: report.generated_at, version: report.tool_version })}</div>
        <div>{$t('validation.performance', {
            seconds: report.performance?.total_seconds,
            ram: report.performance?.peak_ram_mb,
            python: report.performance?.python
          })}</div>
      </div>

      {#if report.failures_verbatim?.length}
        <div class="mt-2">
          <div class="text-[10px] uppercase tracking-wider text-warn mb-1">{$t('validation.failures')}</div>
          <pre class="text-[10px] font-mono text-warn/90 bg-bg rounded-md p-2 overflow-x-auto whitespace-pre-wrap">{report.failures_verbatim.join('\n')}</pre>
        </div>
      {/if}

      <details class="mt-2">
        <summary class="text-[11px] text-dim cursor-pointer">{$t('validation.stageTimings', { count: report.counts?.checks })}</summary>
        <table class="w-full text-[10px] font-mono mt-1">
          <thead><tr class="text-dim text-start"><th class="pe-2">{$t('validation.stage')}</th><th>{$t('validation.seconds')}</th></tr></thead>
          <tbody>
            {#each Object.entries(report.performance?.stage_seconds || {}) as [s, t]}
              <tr class="border-t border-border/40"><td class="pe-2 py-0.5">{s}</td><td>{t}</td></tr>
            {/each}
          </tbody>
        </table>
        <div class="max-h-64 overflow-y-auto mt-2">
          <table class="w-full text-[10px] font-mono">
            <thead><tr class="text-dim text-start"><th class="pe-2">{$t('validation.check')}</th><th class="pe-2">{$t('validation.status')}</th><th class="pe-2">{$t('validation.date')}</th><th>{$t('validation.detail')}</th></tr></thead>
            <tbody>
              {#each report.checks || [] as c}
                <tr class="border-t border-border/40 align-top">
                  <td class="pe-2 py-0.5">{c.id}</td>
                  <td class="pe-2 py-0.5 {c.status === 'fail' ? 'text-warn' : c.status === 'warn' ? 'text-warn/70' : 'text-accent'}">{c.status}</td>
                  <td class="pe-2 py-0.5 text-dim">{c.date || ''}</td>
                  <td class="py-0.5 text-dim break-all">{typeof c.detail === 'string' ? c.detail : JSON.stringify(c.detail)}</td>
                </tr>
              {/each}
            </tbody>
          </table>
        </div>
      </details>

      {#if val.summary_markdown}
        <details class="mt-2">
          <summary class="text-[11px] text-dim cursor-pointer">{$t('validation.summaryMarkdown')}</summary>
          <div class="md text-[11px] mt-1 max-h-72 overflow-y-auto">
            {@html marked.parse(val.summary_markdown)}
          </div>
        </details>
      {/if}

      <div class="text-[10px] text-warn/90 mt-2">{val.note}</div>
    {:else}
      <div class="text-[11px] text-dim mt-1.5">
        {$t('validation.noReport')}{val?.reason ? ` (${val.reason})` : ''}.<br />
        <span class="font-mono text-[10px]">{val?.hint || ''}</span>
      </div>
    {/if}
  </div>

  <!-- investigation reports -->
  <div class="panel p-3">
    <div class="text-[10px] uppercase tracking-wider text-dim mb-1.5">
      {$t('validation.investigationReports', { count: investigations.length })}
    </div>
    <div class="grid md:grid-cols-[280px_1fr] gap-3">
      <div class="space-y-1 max-h-80 overflow-y-auto">
        {#each investigations as inv}
          <button class="w-full text-start panel p-2 hover:border-accent/40" on:click={() => open(inv.id)}>
            <div class="text-[11px] truncate">{inv.request || inv.id}</div>
            <div class="text-[10px] text-dim font-mono">
              {(inv.created_at || '').slice(0, 16).replace('T', ' ')} · {inv.status}
              · {inv.synthetic ? $t('validation.synthetic') : $t('validation.realData')}
            </div>
          </button>
        {:else}
          <div class="text-[11px] text-dim">{$t('validation.noInvestigations')}</div>
        {/each}
      </div>
      <div class="min-w-0">
        {#if selected?.report_md}
          <div class="text-[10px] font-mono text-dim mb-1">
            {selected.report?.dataset?.provider || ''} · synthetic: {String(selected.report?.synthetic)} ·
            <a class="text-accent" href={api.exportUrl(selected.id, 'md')}>{$t('validation.downloadMd')}</a>
            <a class="text-accent ms-2" href={api.exportUrl(selected.id, 'json')}>{$t('validation.downloadJson')}</a>
          </div>
          <div class="md text-xs max-h-[28rem] overflow-y-auto">
            {@html marked.parse(selected.report_md)}
          </div>
        {:else}
          <div class="text-[11px] text-dim">{$t('validation.selectReport')}</div>
        {/if}
      </div>
    </div>
  </div>

  <div class="text-[11px] text-dim">
    {$t('validation.honesty')}
  </div>
</div>
