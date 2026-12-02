<script lang="ts">
  /**
   * Annotation Management (design D8): filters, review/status workflow,
   * revision history, CSV + GeoJSON exports. Labels are expert observational
   * interpretations — never causal diagnoses, never algorithm-generated.
   */
  import { onMount } from 'svelte';
  import { api, fmt, LABEL_COLORS, LABEL_TEXT, STATUS_COLORS } from '$lib/api';

  let taxonomy: any = { labels: [], causes: [] };
  let fields: any[] = [];
  let rows: any[] = [];
  let count = 0;
  let loading = false;
  let error = '';

  let filters = {
    label: '', status: '', entity_type: '', annotator: '', field_id: '',
    date_from: '', date_to: '', limit: 200
  };

  let expanded: Record<string, any> = {};   // annotation id -> detail w/ revisions
  let reviewFor: string | null = null;
  let review = { status: 'reviewed', editor: 'reviewer-1', comment: '' };
  let reviseFor: string | null = null;
  let revise = { editor: 'expert-1', label: '', cause: '', confidence: 0.7, notes: '', comment: '' };
  let msg = '';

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
    } catch (e: any) {
      error = e.message;
    } finally { loading = false; }
  }

  async function toggleDetail(id: string) {
    if (expanded[id]) { delete expanded[id]; expanded = { ...expanded }; return; }
    try {
      expanded = { ...expanded, [id]: await api.annotation(id, true) };
    } catch (e: any) { msg = `Failed to load revisions: ${e.message}`; }
  }

  async function submitReview(id: string) {
    msg = '';
    try {
      await api.reviewAnnotation(id, { ...review, status: review.status });
      reviewFor = null;
      await Promise.all([load(), refreshDetail(id)]);
      msg = `Annotation ${id.slice(0, 8)} → ${review.status}.`;
    } catch (e: any) { msg = `Review failed: ${e.message}`; }
  }

  async function submitRevision(id: string) {
    msg = '';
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
      msg = `Revision appended for ${id.slice(0, 8)} (history preserved).`;
    } catch (e: any) { msg = `Revision failed: ${e.message}`; }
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
    if (!a.date_start && !a.date_end) return 'full history';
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
      <h1 class="text-lg font-semibold">Annotation Management</h1>
      <p class="text-xs text-dim mt-0.5">
        Expert observational labels — the ONLY source of ground-truth classes.
        Causes are optional and stored separately; field annotations never propagate to pixels.
      </p>
    </div>
    <div class="flex gap-2">
      <a class="btn-ghost text-xs" href={api.annotationsCsvUrl(exportParams())}>⭳ CSV</a>
      <a class="btn-ghost text-xs" href={api.annotationsGeoJsonUrl(exportParams())}>⭳ GeoJSON</a>
    </div>
  </div>

  {#if msg}<div class="panel p-2 text-xs text-accent">{msg}</div>{/if}
  {#if error}<div class="panel p-2 text-xs text-warn">{error}</div>{/if}

  <!-- filters -->
  <div class="panel p-2.5 flex flex-wrap gap-2 items-center">
    <select class="input text-xs py-1.5" bind:value={filters.label} on:change={load}>
      <option value="">all labels</option>
      {#each taxonomy.labels as l}<option value={l}>{LABEL_TEXT[l] || l}</option>{/each}
    </select>
    <select class="input text-xs py-1.5" bind:value={filters.status} on:change={load}>
      <option value="">all statuses</option>
      {#each ['draft', 'submitted', 'reviewed', 'revoked'] as s}<option value={s}>{s}</option>{/each}
    </select>
    <select class="input text-xs py-1.5" bind:value={filters.entity_type} on:change={load}>
      <option value="">pixel + field</option>
      <option value="pixel">pixel</option>
      <option value="field">field</option>
    </select>
    <select class="input text-xs py-1.5" bind:value={filters.field_id} on:change={load}>
      <option value="">all fields</option>
      {#each fields as f}<option value={f.id}>{f.id}</option>{/each}
    </select>
    <input class="input text-xs py-1.5 w-32" placeholder="annotator" bind:value={filters.annotator} on:change={load} />
    <label class="text-[11px] text-dim flex items-center gap-1">scope from
      <input type="date" class="input text-xs py-1" bind:value={filters.date_from} on:change={load} /></label>
    <label class="text-[11px] text-dim flex items-center gap-1">to
      <input type="date" class="input text-xs py-1" bind:value={filters.date_to} on:change={load} /></label>
    <span class="text-[11px] text-dim ml-auto">{count} annotation(s){loading ? ' · loading…' : ''}</span>
  </div>

  <!-- table -->
  <div class="panel overflow-x-auto">
    <table class="w-full text-[11px]">
      <thead>
        <tr class="text-dim text-left border-b border-border font-mono">
          <th class="p-2">label</th><th class="p-2">entity</th><th class="p-2">scope</th>
          <th class="p-2">cause</th><th class="p-2">conf</th><th class="p-2">status</th>
          <th class="p-2">annotator</th><th class="p-2">updated</th><th class="p-2">rev</th>
          <th class="p-2">actions</th>
        </tr>
      </thead>
      <tbody class="font-mono">
        {#each rows as a (a.id)}
          <tr class="border-b border-border/50 align-top">
            <td class="p-2">
              <span class="chip" style="background:{LABEL_COLORS[a.label] || '#475569'}22; color:{LABEL_COLORS[a.label] || '#94a3b8'}; border-color:{LABEL_COLORS[a.label] || '#475569'}55">
                {LABEL_TEXT[a.label] || a.label}
              </span>
            </td>
            <td class="p-2">
              {a.entity_type}{#if a.field_id} · {a.field_id}{/if}
              {#if a.pixel_row != null}<br />px {a.pixel_row}/{a.pixel_col}{/if}
              {#if a.lon != null}<br /><span class="text-dim">{a.lon.toFixed(4)}, {a.lat.toFixed(4)}</span>{/if}
            </td>
            <td class="p-2">{scopeText(a)}</td>
            <td class="p-2">{a.cause ? a.cause.replace(/_/g, ' ') : '—'}</td>
            <td class="p-2">{fmt(a.confidence, 2)}</td>
            <td class="p-2" style="color:{STATUS_COLORS[a.status] || '#94a3b8'}">● {a.status}</td>
            <td class="p-2">{a.annotator}</td>
            <td class="p-2 text-dim">{(a.updated_at || '').slice(0, 16).replace('T', ' ')}</td>
            <td class="p-2">{a.current_revision}</td>
            <td class="p-2 whitespace-nowrap">
              <button class="btn-ghost !px-2 !py-0.5 text-[10px]" on:click={() => toggleDetail(a.id)}>history</button>
              <button class="btn-ghost !px-2 !py-0.5 text-[10px]" on:click={() => openRevise(a)}>revise</button>
              <button class="btn-ghost !px-2 !py-0.5 text-[10px]"
                      on:click={() => { reviewFor = a.id; review = { status: a.status === 'reviewed' ? 'revoked' : 'reviewed', editor: 'reviewer-1', comment: '' }; }}>
                review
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
                  revision history (append-only — nothing overwritten)
                </div>
                {#each expanded[a.id].revisions || [] as rev}
                  <div class="text-[10px] text-dim py-0.5 border-t border-border/40 first:border-0">
                    rev {rev.revision} · {rev.created_at?.slice(0, 19).replace('T', ' ')} · by {rev.editor}
                    · label <span class="text-txt">{rev.payload?.label}</span>
                    {#if rev.payload?.cause}· cause {rev.payload.cause}{/if}
                    {#if rev.payload?.confidence != null}· conf {rev.payload.confidence}{/if}
                    · status {rev.payload?.status}
                    {#if rev.comment}· “{rev.comment}”{/if}
                  </div>
                {/each}
                <div class="text-[10px] text-dim mt-1">
                  dataset {expanded[a.id].dataset_version} · features {expanded[a.id].feature_version}
                  {#if expanded[a.id].reviewer}· reviewer {expanded[a.id].reviewer}{/if}
                </div>
              </td>
            </tr>
          {/if}
          {#if reviewFor === a.id}
            <tr class="border-b border-border/50">
              <td colspan="10" class="p-2 bg-bg/60">
                <div class="flex flex-wrap gap-2 items-center">
                  <select class="input text-xs py-1" bind:value={review.status}>
                    {#each ['draft', 'submitted', 'reviewed', 'revoked'] as s}<option value={s}>{s}</option>{/each}
                  </select>
                  <input class="input text-xs py-1 w-32" placeholder="reviewer id" bind:value={review.editor} />
                  <input class="input text-xs py-1 flex-1 min-w-[160px]" placeholder="review comment" bind:value={review.comment} />
                  <button class="btn-primary text-xs" on:click={() => submitReview(a.id)}>save status</button>
                  <button class="btn-ghost text-xs" on:click={() => (reviewFor = null)}>cancel</button>
                </div>
              </td>
            </tr>
          {/if}
          {#if reviseFor === a.id}
            <tr class="border-b border-border/50">
              <td colspan="10" class="p-2 bg-bg/60">
                <div class="flex flex-wrap gap-2 items-center">
                  <select class="input text-xs py-1" bind:value={revise.label}>
                    {#each taxonomy.labels as l}<option value={l}>{LABEL_TEXT[l] || l}</option>{/each}
                  </select>
                  <select class="input text-xs py-1" bind:value={revise.cause}>
                    <option value="">cause (optional)</option>
                    {#each taxonomy.causes as c}<option value={c}>{c.replace(/_/g, ' ')}</option>{/each}
                  </select>
                  <label class="text-[11px] text-dim">conf
                    <input type="number" min="0" max="1" step="0.05" class="input w-16 text-xs py-1 ml-1" bind:value={revise.confidence} /></label>
                  <input class="input text-xs py-1 w-28" placeholder="editor id" bind:value={revise.editor} />
                  <input class="input text-xs py-1 flex-1 min-w-[140px]" placeholder="revision comment" bind:value={revise.comment} />
                  <button class="btn-primary text-xs" on:click={() => submitRevision(a.id)}>append revision</button>
                  <button class="btn-ghost text-xs" on:click={() => (reviseFor = null)}>cancel</button>
                </div>
                <textarea class="input text-xs w-full mt-2" rows="1.5" placeholder="notes (optional)" bind:value={revise.notes}></textarea>
              </td>
            </tr>
          {/if}
        {:else}
          <tr><td colspan="10" class="p-4 text-center text-dim text-xs">
            {loading ? 'loading…' : 'No annotations match these filters. Create annotations from the Expert Inspection workspace.'}
          </td></tr>
        {/each}
      </tbody>
    </table>
  </div>

  <div class="text-[11px] text-dim">
    Status flow: draft → submitted → reviewed (or revoked). Every change appends a revision row —
    the original annotation is never overwritten. Exports preserve entity, scope, label, cause,
    confidence, annotator, status and dataset/feature versions (CSV) plus point/polygon geometry (GeoJSON).
  </div>
</div>
