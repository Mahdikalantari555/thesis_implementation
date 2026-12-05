<script lang="ts">
  /**
   * Annotation Management (design D8): filters, review/status workflow,
   * revision history, CSV + GeoJSON exports. Labels are expert observational
   * interpretations — never causal diagnoses, never algorithm-generated.
   */
  import { onMount } from 'svelte';
  import PaginationBar from '$lib/components/PaginationBar.svelte';
  import { api, fmt, LABEL_COLORS, STATUS_COLORS, labelKey, statusKey } from '$lib/api';
  import { t, msg as tr, dynamicKey } from '$lib/i18n';
  import { paginateSlice } from '$lib/expertUtils';

  let taxonomy: any = { labels: [], causes: [] };
  let fields: any[] = [];
  let rows: any[] = [];
  let count = 0;
  let loading = false;
  let error = '';
  let page = 1;

  let filters = {
    label: '', status: '', entity_type: '', annotator: '', field_id: '',
    date_from: '', date_to: '', limit: 200
  };

  let expanded: Record<string, any> = {};   // annotation id -> detail w/ revisions
  let reviewFor: string | null = null;
  let review = { status: 'reviewed', editor: 'reviewer-1', comment: '' };
  let reviseFor: string | null = null;
  let revise = { editor: 'expert-1', label: '', cause: '', confidence: 0.7, notes: '', comment: '' };
  let notice = '';

  onMount(async () => {
    try {
      const [tax, fl] = await Promise.all([api.annotationTaxonomy(), api.fields()]);
      taxonomy = tax;
      fields = fl.fields;
    } catch (e: any) { error = e.message; }
    await load();
  });

  async function load() {
    loading = true; error = '';
    try {
      const res = await api.annotations({ ...filters, limit: filters.limit });
      rows = res.annotations || [];
      count = res.count ?? rows.length;
      page = 1;
    } catch (e: any) {
      error = e.message;
    } finally { loading = false; }
  }

  $: pagedRows = paginateSlice(rows, page, 15);

  async function toggleDetail(id: string) {
    if (expanded[id]) { delete expanded[id]; expanded = { ...expanded }; return; }
    try {
      expanded = { ...expanded, [id]: await api.annotation(id, true) };
    } catch (e: any) { notice = tr('annotations.failedRevisions', { error: e.message }); }
  }

  async function submitReview(id: string) {
    notice = '';
    try {
      await api.reviewAnnotation(id, { ...review, status: review.status });
      reviewFor = null;
      await Promise.all([load(), refreshDetail(id)]);
      notice = tr('annotations.reviewSaved', { id: id.slice(0, 8), status: review.status });
    } catch (e: any) { notice = tr('annotations.reviewFailed', { error: e.message }); }
  }

  async function submitRevision(id: string) {
    notice = '';
    const payload: Record<string, any> = {
      editor: revise.editor || 'anonymous',
      comment: revise.comment || undefined,
      label: revise.label || undefined,
      confidence: revise.confidence
    };
    if (revise.cause) payload.cause = revise.cause;
    if (revise.notes) payload.notes = revise.notes;
    try {
      await api.reviseAnnotation(id, payload);
      reviseFor = null;
      await Promise.all([load(), refreshDetail(id)]);
      notice = tr('annotations.revisionAppended', { id: id.slice(0, 8) });
    } catch (e: any) { notice = tr('annotations.revisionFailed', { error: e.message }); }
  }

  async function refreshDetail(id: string) {
    if (expanded[id]) expanded = { ...expanded, [id]: await api.annotation(id, true) };
  }

  function openRevise(a: any) {
    reviseFor = a.id;
    revise = {
      editor: a.annotator || 'expert-1', label: a.label, cause: a.cause || '',
      confidence: a.confidence ?? 0.7, notes: a.notes || '', comment: ''
    };
  }

  function scopeText(a: any): string {
    if (!a.date_start && !a.date_end) return tr('annotations.scopeFull');
    if (a.date_start === a.date_end) return a.date_start || '—';
    return `${a.date_start || '…'} → ${a.date_end || '…'}`;
  }

  function exportParams(): Record<string, any> {
    const p: Record<string, any> = {};
    for (const [k, v] of Object.entries(filters)) if (v !== '' && k !== 'limit') p[k] = v;
    return p;
  }
</script>

<div class="p-4 space-y-3 max-w-[1400px] mx-auto">
  <div class="flex items-end justify-between gap-3 flex-wrap">
    <div>
      <h1 class="text-lg font-semibold">{$t('annotations.title')}</h1>
      <p class="text-xs text-dim mt-0.5">{$t('annotations.subtitle')}</p>
    </div>
    <div class="flex gap-2">
      <a class="btn-ghost text-xs" href={api.annotationsCsvUrl(exportParams())}>⭳ CSV</a>
      <a class="btn-ghost text-xs" href={api.annotationsGeoJsonUrl(exportParams())}>⭳ GeoJSON</a>
    </div>
  </div>

  {#if notice}<div class="panel p-2 text-xs text-accent">{notice}</div>{/if}
  {#if error}<div class="panel p-2 text-xs text-warn">{error}</div>{/if}

  <!-- filters -->
  <div class="panel p-2.5 flex flex-wrap gap-2 items-center">
    <select class="input text-xs py-1.5" bind:value={filters.label} on:change={load}>
      <option value="">{$t('annotations.allLabels')}</option>
      {#each taxonomy.labels as l}<option value={l}>{$t(dynamicKey(labelKey(l)))}</option>{/each}
    </select>
    <select class="input text-xs py-1.5" bind:value={filters.status} on:change={load}>
      <option value="">{$t('annotations.allStatuses')}</option>
      {#each ['draft', 'submitted', 'reviewed', 'revoked'] as st}<option value={st}>{$t(dynamicKey(statusKey(st)))}</option>{/each}
    </select>
    <select class="input text-xs py-1.5" bind:value={filters.entity_type} on:change={load}>
      <option value="">{$t('annotations.pixelField')}</option>
      <option value="pixel">{$t('annotations.pixel')}</option>
      <option value="field">{$t('annotations.field')}</option>
    </select>
    <select class="input text-xs py-1.5" bind:value={filters.field_id} on:change={load}>
      <option value="">{$t('annotations.allFields')}</option>
      {#each fields as f}<option value={f.id}>{f.id}</option>{/each}
    </select>
    <input class="input text-xs py-1.5 w-32" placeholder={$t('annotations.annotator')} bind:value={filters.annotator} on:change={load} />
    <label class="text-[11px] text-dim flex items-center gap-1">{$t('annotations.scopeFrom')}
      <input type="date" class="input text-xs py-1" bind:value={filters.date_from} on:change={load} /></label>
    <label class="text-[11px] text-dim flex items-center gap-1">{$t('annotations.to')}
      <input type="date" class="input text-xs py-1" bind:value={filters.date_to} on:change={load} /></label>
    <span class="text-[11px] text-dim ms-auto">{$t('annotations.count', { count })}{loading ? $t('annotations.loadingSuffix') : ''}</span>
  </div>

  <!-- table -->
  <div class="panel overflow-x-auto">
    <table class="w-full text-[11px]">
      <thead>
        <tr class="text-dim text-start border-b border-border font-mono">
          <th class="p-2">{$t('annotations.label')}</th><th class="p-2">{$t('annotations.entity')}</th><th class="p-2">{$t('annotations.scope')}</th>
          <th class="p-2">{$t('annotations.cause')}</th><th class="p-2">{$t('annotations.conf')}</th><th class="p-2">{$t('annotations.status')}</th>
          <th class="p-2">{$t('annotations.annotator')}</th><th class="p-2">{$t('annotations.updated')}</th><th class="p-2">{$t('annotations.rev')}</th>
          <th class="p-2">{$t('common.actions')}</th>
        </tr>
      </thead>
      <tbody class="font-mono">
        {#each pagedRows.rows as a (a.id)}
          <tr class="border-b border-border/50 align-top">
            <td class="p-2">
              <span class="chip" style="background:{LABEL_COLORS[a.label] || '#475569'}22; color:{LABEL_COLORS[a.label] || '#94a3b8'}; border-color:{LABEL_COLORS[a.label] || '#475569'}55">
                {$t(dynamicKey(labelKey(a.label)))}
              </span>
              {#if a.observed_status || a.agronomic_interpretation || a.blind_review}
                <div class="text-[10px] text-dim mt-1 space-y-0.5">
                  {#if a.observed_status}<div>{$t('annotations.observedStatus')}: {a.observed_status.replace(/_/g, ' ')}</div>{/if}
                  {#if a.agronomic_interpretation}<div>{$t('annotations.agronomicInterp')}: {a.agronomic_interpretation.replace(/_/g, ' ')}</div>{/if}
                  {#if a.evidence_source}<div>{$t('annotations.evidenceSource')}: {a.evidence_source.replace(/_/g, ' ')}</div>{/if}
                  {#if a.blind_review}<span class="chip border border-accent/40 text-accent text-[9px]">{$t('annotations.blindReview')}</span>{/if}
                </div>
              {/if}
            </td>
            <td class="p-2">
              {a.entity_type === 'field' ? $t('annotations.field') : $t('annotations.pixel')}{#if a.field_id} · {a.field_id}{/if}
              {#if a.pixel_row != null}<br />{$t('annotations.px', { row: a.pixel_row, col: a.pixel_col })}{/if}
              {#if a.lon != null}<br /><span class="text-dim">{a.lon.toFixed(4)}, {a.lat.toFixed(4)}</span>{/if}
            </td>
            <td class="p-2">{scopeText(a)}</td>
            <td class="p-2">{a.cause ? a.cause.replace(/_/g, ' ') : '—'}</td>
            <td class="p-2">{fmt(a.confidence, 2)}</td>
            <td class="p-2" style="color:{STATUS_COLORS[a.status] || '#94a3b8'}">● {$t(dynamicKey(statusKey(a.status)))}</td>
            <td class="p-2">{a.annotator}</td>
            <td class="p-2 text-dim">{(a.updated_at || '').slice(0, 16).replace('T', ' ')}</td>
            <td class="p-2">{a.current_revision}</td>
            <td class="p-2 whitespace-nowrap">
              <button class="btn-ghost !px-2 !py-0.5 text-[10px]" on:click={() => toggleDetail(a.id)}>{$t('annotations.history')}</button>
              <button class="btn-ghost !px-2 !py-0.5 text-[10px]" on:click={() => openRevise(a)}>{$t('annotations.revise')}</button>
              <button class="btn-ghost !px-2 !py-0.5 text-[10px]"
                      on:click={() => { reviewFor = a.id; review = { status: a.status === 'reviewed' ? 'revoked' : 'reviewed', editor: 'reviewer-1', comment: '' }; }}>
                {$t('annotations.review')}
              </button>
            </td>
          </tr>
          {#if a.notes}
            <tr class="border-b border-border/50"><td colspan="10" class="px-2 pb-1.5 text-dim">“{a.notes}”</td></tr>
          {/if}
          {#if expanded[a.id]}
            <tr class="border-b border-border/50">
              <td colspan="10" class="p-2 bg-bg/60">
                <div class="text-[10px] uppercase tracking-wider text-dim mb-1">
                  {$t('annotations.revisionHistory')}
                </div>
                {#each expanded[a.id].revisions || [] as rev}
                  <div class="text-[10px] text-dim py-0.5 border-t border-border/40 first:border-0">
                    {$t('annotations.revisionLine', { revision: rev.revision, date: rev.created_at?.slice(0, 19).replace('T', ' '), editor: rev.editor })}
                    · {$t('annotations.labelInline')} <span class="text-txt">{rev.payload?.label}</span>
                    {#if rev.payload?.cause}· {$t('annotations.causeInline', { cause: rev.payload.cause })}{/if}
                    {#if rev.payload?.confidence != null}· {$t('annotations.confInline', { value: rev.payload.confidence })}{/if}
                    · {$t('annotations.statusInline', { status: rev.payload?.status ?? '—' })}
                    {#if rev.comment}· «{rev.comment}»{/if}
                  </div>
                {/each}
                <div class="text-[10px] text-dim mt-1">
                  {$t('annotations.datasetFeatures', { dataset: expanded[a.id].dataset_version, features: expanded[a.id].feature_version })}
                  {#if expanded[a.id].reviewer}· {$t('annotations.reviewer', { name: expanded[a.id].reviewer })}{/if}
                </div>
              </td>
            </tr>
          {/if}
          {#if reviewFor === a.id}
            <tr class="border-b border-border/50">
              <td colspan="10" class="p-2 bg-bg/60">
                <div class="flex flex-wrap gap-2 items-center">
                  <select class="input text-xs py-1" bind:value={review.status}>
                    {#each ['draft', 'submitted', 'reviewed', 'revoked'] as st}<option value={st}>{$t(dynamicKey(statusKey(st)))}</option>{/each}
                  </select>
                  <input class="input text-xs py-1 w-32" placeholder={$t('annotations.reviewerId')} bind:value={review.editor} />
                  <input class="input text-xs py-1 flex-1 min-w-[160px]" placeholder={$t('annotations.reviewComment')} bind:value={review.comment} />
                  <button class="btn-primary text-xs" on:click={() => submitReview(a.id)}>{$t('annotations.saveStatus')}</button>
                  <button class="btn-ghost text-xs" on:click={() => (reviewFor = null)}>{$t('common.cancel')}</button>
                </div>
              </td>
            </tr>
          {/if}
          {#if reviseFor === a.id}
            <tr class="border-b border-border/50">
              <td colspan="10" class="p-2 bg-bg/60">
                <div class="flex flex-wrap gap-2 items-center">
                  <select class="input text-xs py-1" bind:value={revise.label}>
                    {#each taxonomy.labels as l}<option value={l}>{$t(dynamicKey(labelKey(l)))}</option>{/each}
                  </select>
                  <select class="input text-xs py-1" bind:value={revise.cause}>
                    <option value="">{$t('annotations.causeOptional')}</option>
                    {#each taxonomy.causes as c}<option value={c}>{c.replace(/_/g, ' ')}</option>{/each}
                  </select>
                  <label class="text-[11px] text-dim">{$t('annotations.conf')}
                    <input type="number" min="0" max="1" step="0.05" class="input w-16 text-xs py-1 ms-1" bind:value={revise.confidence} /></label>
                  <input class="input text-xs py-1 w-28" placeholder={$t('annotations.editorId')} bind:value={revise.editor} />
                  <input class="input text-xs py-1 flex-1 min-w-[140px]" placeholder={$t('annotations.revisionComment')} bind:value={revise.comment} />
                  <button class="btn-primary text-xs" on:click={() => submitRevision(a.id)}>{$t('annotations.appendRevision')}</button>
                  <button class="btn-ghost text-xs" on:click={() => (reviseFor = null)}>{$t('common.cancel')}</button>
                </div>
                <textarea class="input text-xs w-full mt-2" rows="1.5" placeholder={$t('annotations.notesOptional')} bind:value={revise.notes}></textarea>
              </td>
            </tr>
          {/if}
        {:else}
          <tr><td colspan="10" class="p-4 text-center text-dim text-xs">
            {loading ? $t('common.loadingShort') : $t('annotations.noMatches')}
          </td></tr>
        {/each}
      </tbody>
    </table>
    <div class="px-3 pb-2 border-t border-border/50">
      <PaginationBar
        page={pagedRows.page}
        totalPages={pagedRows.totalPages}
        startIdx={pagedRows.startIdx}
        endIdx={pagedRows.endIdx}
        total={pagedRows.total}
        on:change={(e) => (page = e.detail)}
      />
    </div>
  </div>

  <div class="text-[11px] text-dim">
    {$t('annotations.statusFlow')}
  </div>
</div>
