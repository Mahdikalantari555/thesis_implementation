<script lang="ts">
  import { onMount, onDestroy } from 'svelte';
  import { api, TYPE_COLORS, fmt, typeKey } from '$lib/api';
  import { t, msg, dynamicKey } from '$lib/i18n';
  import { marked } from 'marked';

  // `text` is what the agent receives (English tool contract, sent verbatim);
  // `label`/`key` are display strings from the locale dictionary.
  const EXAMPLES = [
    { key: 'console.example1', text: 'Investigate field R12-06 growth' },
    { key: 'console.example2', text: 'Find persistent anomalies across all fields' },
    { key: 'console.example3', text: 'Compare east and west fields for differences' },
    { key: 'console.example4', text: 'Explain the flagged region in field R12-09' },
    { key: 'console.example5', text: 'Review previous anomalies and memory' }
  ] as const;

  let request = '';
  let job: any = null;
  let jobId = '';
  let polling: any = null;
  let result: any = null;
  let busy = false;
  let error = '';
  let tab: 'trace' | 'report' | 'evidence' = 'trace';
  function setTab(id: string) { tab = id as typeof tab; }
  let tools: any[] = [];

  onMount(async () => {
    try { tools = (await api.tools()).tools; } catch { /* optional */ }
  });
  onDestroy(() => polling && clearInterval(polling));

  async function submit(text?: string) {
    const req = (text ?? request).trim();
    if (req.length < 3 || busy) return;
    busy = true; error = ''; result = null; job = null; tab = 'trace';
    try {
      const res = await api.investigate(req, true);
      jobId = res.job_id;
      polling = setInterval(poll, 1200);
    } catch (e: any) {
      error = e.message; busy = false;
    }
  }

  async function poll() {
    try {
      job = await api.job(jobId);
      if (job.status === 'completed' && job.investigation_id) {
        clearInterval(polling);
        result = await api.investigation(job.investigation_id);
        busy = false;
      } else if (job.status === 'failed') {
        clearInterval(polling);
        error = job.error || 'investigation failed';
        busy = false;
      }
    } catch (e: any) {
      error = e.message; busy = false; clearInterval(polling);
    }
  }

  function kindIcon(kind: string) {
    return kind === 'plan' ? '◇' : kind === 'evaluation' ? '◎' : kind === 'memory' ? '▦' : kind === 'limit' ? '⚠' : '▸';
  }
</script>

<div class="p-4 md:p-6 max-w-[1500px] mx-auto space-y-4">
  <div class="flex items-end justify-between flex-wrap gap-3">
    <div>
      <h1 class="text-xl font-semibold tracking-tight">{$t('console.title')}</h1>
      <p class="text-sm text-dim mt-1">{$t('console.subtitle')}</p>
    </div>
    <div class="text-[11px] font-mono text-dim">
      {$t('console.planner', {
        name: result?.plan?.planner || (job?.intent ? $t('console.offlinePlanner') : '—')
      })} ·
      {$t('console.toolsRegistered', { count: tools.length })}
    </div>
  </div>

  <!-- input -->
  <div class="panel p-4">
    <div class="flex gap-2">
      <input
        class="input flex-1"
        placeholder={$t('console.placeholder')}
        bind:value={request}
        on:keydown={(e) => e.key === 'Enter' && submit()}
        disabled={busy}
      />
      <button class="btn-primary" on:click={() => submit()} disabled={busy || request.trim().length < 3}>
        {busy ? $t('console.running') : $t('console.investigate')}
      </button>
    </div>
    <div class="flex flex-wrap gap-1.5 mt-3">
      <span class="text-[11px] text-dim me-1 self-center">{$t('console.examples')}</span>
      {#each EXAMPLES as ex}
        <button class="btn-ghost !py-1 !text-xs" disabled={busy} on:click={() => { request = $t(ex.key); submit(ex.text); }}>
          {$t(ex.key)}
        </button>
      {/each}
    </div>
    {#if error}
      <div class="mt-3 text-xs text-danger border border-danger/40 bg-danger/5 rounded px-3 py-2">{error}</div>
    {/if}
  </div>

  <!-- live job -->
  {#if busy && job}
    <div class="panel p-4 flex items-center gap-4">
      <div class="w-5 h-5 border-2 border-accent/30 border-t-accent rounded-full animate-spin"></div>
      <div class="text-sm">
        <span class="font-mono text-xs text-dim">{jobId}</span> — {job.status}
        <span class="text-dim ms-2">{$t('console.executing')}</span>
      </div>
      <div class="flex-1 h-1.5 bg-bg rounded overflow-hidden max-w-xs ms-auto">
        <div class="h-full bg-accent transition-all" style="width:{Math.round((job.progress || 0) * 100)}%"></div>
      </div>
    </div>
  {/if}

  <!-- results -->
  {#if result}
    {@const report = result.report?.report || result.report || {}}
    {@const trace = result.trace || []}

    <!-- conclusion cards -->
    <div class="grid md:grid-cols-4 gap-3">
      <div class="panel p-3">
        <div class="text-[10px] uppercase tracking-wider text-dim">{$t('console.status')}</div>
        <div class="text-lg font-semibold {result.status === 'completed' ? 'text-accent' : 'text-danger'}">{result.status}</div>
        <div class="text-[11px] text-dim font-mono">{result.duration_ms} ms · {result.provider_used}</div>
      </div>
      <div class="panel p-3">
        <div class="text-[10px] uppercase tracking-wider text-dim">{$t('console.intent')}</div>
        <div class="text-lg font-semibold">{result.intent}</div>
        <div class="text-[11px] text-dim">{result.plan?.reasoning_summary || ''}</div>
      </div>
      <div class="panel p-3">
        <div class="text-[10px] uppercase tracking-wider text-dim">{$t('console.evidence')}</div>
        <div class="text-lg font-semibold">{result.evidence?.verdict?.replaceAll('_', ' ') || '—'}</div>
        <div class="text-[11px] text-dim">{$t('console.traceCompleteness', {
            completeness: fmt((result.evidence?.trace_completeness || 0) * 100, 0),
            sources: (result.evidence?.independent_evidence_sources || []).length
          })}</div>
      </div>
      <div class="panel p-3">
        <div class="text-[10px] uppercase tracking-wider text-dim">{$t('console.regionsFound')}</div>
        <div class="text-lg font-semibold text-warn">{(report.regions || []).length}</div>
        <div class="text-[11px] text-dim">{(report.fields || []).join(', ') || $t('console.sceneWide')} ·
          {$t('console.datesCount', { count: (report.dates || []).length })}</div>
      </div>
    </div>

    <!-- tabs -->
    <div class="flex gap-1 border-b border-border">
      {#each [['trace', 'console.executionTrace'], ['report', 'console.report'], ['evidence', 'console.visualEvidence']] as [id, label]}
        <button
          class="px-4 py-2 text-sm -mb-px border-b-2 transition-colors
            {tab === id ? 'border-accent text-accent' : 'border-transparent text-dim hover:text-txt'}"
          on:click={() => setTab(id)}
        >
          {$t(dynamicKey(label))}
        </button>
      {/each}
    </div>

    {#if tab === 'trace'}
      <div class="panel divide-y divide-border">
        {#each trace as step}
          <div class="p-3 flex gap-3 items-start">
            <span class="text-dim text-sm w-5 text-center shrink-0">{kindIcon(step.kind)}</span>
            <div class="flex-1 min-w-0">
              {#if step.kind === 'tool'}
                <div class="flex items-center gap-2 flex-wrap">
                  <span class="font-mono text-xs {step.ok ? 'text-accent' : 'text-danger'}">
                    [{step.step}] {step.tool}
                  </span>
                  <span class="text-[10px] text-dim font-mono">{step.duration_ms} ms</span>
                  {#if !step.ok}
                    <span class="chip bg-danger/10 text-danger border border-danger/40">{$t('console.failed')}</span>
                  {/if}
                </div>
                <div class="text-sm mt-1 text-txt/90">{step.reasoning_summary}</div>
                {#if !step.ok && step.error}
                  <div class="text-[11px] text-danger mt-1 font-mono">{step.error}</div>
                {/if}
                {#if step.args && Object.keys(step.args).length}
                  <div class="text-[11px] text-dim font-mono mt-1">{$t('console.args', { value: JSON.stringify(step.args) })}</div>
                {/if}
              {:else if step.kind === 'plan'}
                <div class="text-sm text-accent font-medium">{$t('console.planSteps', { count: step.steps })}</div>
                <div class="text-sm mt-1">{step.reasoning_summary}</div>
                {#each step.notes || [] as n}
                  <div class="text-[11px] text-dim mt-0.5">• {n}</div>
                {/each}
              {:else if step.kind === 'evaluation'}
                <div class="text-sm font-medium">{$t('console.evidenceEvaluation', { verdict: step.evaluation.verdict })}</div>
                <div class="text-sm mt-1">{step.reasoning_summary}</div>
                {#if step.evaluation.independence_gap}
                  <div class="text-[11px] text-warn mt-1">{step.evaluation.independence_gap}</div>
                {/if}
                <div class="flex gap-1.5 mt-1.5 flex-wrap">
                  {#each step.evaluation.covered as c}
                    <span class="chip bg-accent/10 text-accent border border-accent/30">{c}</span>
                  {/each}
                  {#each step.evaluation.missing as m}
                    <span class="chip bg-danger/10 text-danger border border-danger/30">{$t('console.missing', { item: m })}</span>
                  {/each}
                </div>
              {:else}
                <div class="text-sm text-dim">{step.reasoning_summary || step.error || step.kind}</div>
              {/if}
            </div>
          </div>
        {/each}
      </div>

    {:else if tab === 'report'}
      <div class="flex gap-2 flex-wrap">
        <a class="btn-ghost" href={api.exportUrl(result.investigation_id, 'json')} target="_blank">⤓ JSON</a>
        <a class="btn-ghost" href={api.exportUrl(result.investigation_id, 'md')} target="_blank">⤓ Markdown</a>
        <a class="btn-ghost" href="/history">{$t('history.title')} →</a>
      </div>
      <div class="grid lg:grid-cols-3 gap-4">
        <div class="panel p-4 lg:col-span-2 text-sm leading-relaxed space-y-3">
          {#if report.disclaimer}
            <div class="text-[11px] text-warn border border-warn/30 bg-warn/5 rounded px-3 py-2">{report.disclaimer}</div>
          {/if}
          {#if report.narrative}
            <p class="text-txt/90">{report.narrative}</p>
          {/if}
          <div>
            <h3 class="text-xs uppercase tracking-wider text-dim mb-1.5">{$t('overview.anomalyRegions')}</h3>
            <table class="w-full text-xs">
              <thead class="text-dim text-start">
                <tr class="border-b border-border">
                  <th class="py-1">{$t('history.id')}</th><th>{$t('history.date')}</th><th>{$t('history.field')}</th>
                  <th>{$t('history.type')}</th><th class="text-end">{$t('history.score')}</th><th class="text-end">{$t('history.conf')}</th>
                </tr>
              </thead>
              <tbody class="font-mono">
                {#each report.regions || [] as r}
                  <tr class="border-b border-border/50">
                    <td class="py-1.5">{r.id}</td>
                    <td>{r.date}</td>
                    <td>{r.field_id || '—'}</td>
                    <td style="color:{TYPE_COLORS[r.anomaly_type]}">{$t(dynamicKey(typeKey(r.anomaly_type)))}</td>
                    <td class="text-end">{fmt(r.score, 3)}</td>
                    <td class="text-end">{fmt(r.confidence, 2)}</td>
                  </tr>
                {/each}
              </tbody>
            </table>
          </div>
          <div>
            <h3 class="text-xs uppercase tracking-wider text-dim mb-1.5">{$t('console.possibleExplanations')}</h3>
            <ul class="space-y-1.5">
              {#each report.possible_explanations || [] as h}
                <li class="text-xs bg-bg border border-border rounded px-3 py-2">
                  <span class="text-txt">{h.hypothesis}</span>
                  <span class="text-dim"> — {$t('history.confidence', { value: h.confidence })}</span>
                </li>
              {/each}
            </ul>
          </div>
        </div>
        <div class="space-y-4">
          <div class="panel p-4">
            <h3 class="text-xs uppercase tracking-wider text-dim mb-2">{$t('console.uncertainty')}</h3>
            <ul class="text-xs text-dim space-y-1.5 list-disc ps-4 leading-relaxed">
              {#each report.uncertainty || [] as u}<li>{u}</li>{/each}
            </ul>
          </div>
          <div class="panel p-4">
            <h3 class="text-xs uppercase tracking-wider text-dim mb-2">{$t('console.recommendations')}</h3>
            <ul class="text-xs space-y-1.5 list-disc ps-4 leading-relaxed text-txt/85">
              {#each report.recommendations || [] as r}<li>{r}</li>{/each}
            </ul>
          </div>
          {#if (report.memory_comparison || []).length}
            <div class="panel p-4">
              <h3 class="text-xs uppercase tracking-wider text-dim mb-2">{$t('console.memoryComparison')}</h3>
              {#each report.memory_comparison as c}
                <div class="text-xs text-dim leading-relaxed">
                  <span class="text-txt font-mono">{c.field_id}</span> — {c.interpretation}
                </div>
              {/each}
            </div>
          {/if}
        </div>
      </div>

    {:else}
      {@const bundles = report.visual_evidence || []}
      {#if bundles.length === 0}
        <div class="panel p-6 text-sm text-dim">{$t('console.noEvidence')}</div>
      {/if}
      {#each bundles as b}
        <div class="panel p-4">
          <div class="flex items-center justify-between mb-3">
            <div>
              <span class="font-mono text-sm">{b.bundle_id}</span>
              <span class="text-dim text-xs ms-2">{b.date} · {b.field_id || $t('common.none')}</span>
            </div>
            {#if b.synthetic === true}
              <span class="chip bg-warn/10 text-warn border border-warn/30">{$t('common.synthetic')}</span>
            {:else if b.synthetic === false}
              <span class="chip bg-accent/10 text-accent border border-accent/30">{$t('common.real')}</span>
            {:else}
              <span class="chip bg-panel2 text-dim border border-border">{$t('common.unknown')}</span>
            {/if}
          </div>
          <div class="grid grid-cols-2 md:grid-cols-4 gap-2">
            {#each b.panels || [] as p}
              <figure class="bg-bg border border-border rounded overflow-hidden">
                <img src={api.evidenceFile(b.bundle_id, p)} alt={p} class="w-full" loading="lazy" />
                <figcaption class="text-[10px] text-dim px-2 py-1 font-mono border-t border-border">{p}</figcaption>
              </figure>
            {/each}
          </div>
        </div>
      {/each}
      {#each report.vision_observations || [] as o}
        <div class="panel p-4">
          <div class="flex items-center gap-2 mb-2">
            <h3 class="text-sm font-medium">{$t('console.visionObservation')}</h3>
            <span class="chip bg-accent/10 text-accent border border-accent/30">{o.source || $t('common.unknown')}</span>
            <span class="text-[11px] text-dim">{$t('history.confidence', { value: fmt(o.confidence, 2) })}</span>
          </div>
          <div class="grid md:grid-cols-2 gap-3 text-xs">
            <div>
              <div class="label">{$t('console.patterns')}</div>
              <ul class="text-dim space-y-1">{#each o.patterns || [] as p}<li>• {p}</li>{/each}</ul>
            </div>
            <div>
              <div class="label">{$t('console.evidence')}</div>
              <ul class="text-dim space-y-1">{#each o.evidence || [] as p}<li>• {p}</li>{/each}</ul>
            </div>
            <div class="md:col-span-2">
              <div class="label">{$t('console.limitations')}</div>
              <ul class="text-warn/80 space-y-1">{#each o.limitations || [] as p}<li>• {p}</li>{/each}</ul>
            </div>
          </div>
          {#if o.hypothesis}
            <div class="mt-2 text-[11px] text-dim italic border-t border-border pt-2">{o.hypothesis}</div>
          {/if}
        </div>
      {/each}
    {/if}
  {:else if !busy}
    <!-- empty state: tool list -->
    <div class="panel p-5">
      <h2 class="text-sm font-medium mb-3">{$t('console.registeredTools')}</h2>
      <div class="grid md:grid-cols-2 lg:grid-cols-3 gap-1.5">
        {#each tools as t, i}
          <div class="bg-bg border border-border rounded px-2.5 py-2 text-xs flex items-start gap-2">
            <span class="text-accent font-mono">{String(i + 1).padStart(2, '0')}</span>
            <div>
              <div class="font-mono text-txt">{t.name}</div>
              <div class="text-dim leading-snug mt-0.5">{t.description.slice(0, 110)}{t.description.length > 110 ? '…' : ''}</div>
            </div>
          </div>
        {/each}
      </div>
      <div class="mt-4 text-[11px] text-dim leading-relaxed border-t border-border pt-3">
        {$t('console.toolsNote')}
      </div>
    </div>
  {/if}
</div>
