<script lang="ts">
  import { createEventDispatcher } from 'svelte';
  import { t } from '$lib/i18n';

  export let page = 1;
  export let totalPages = 1;
  export let startIdx = 0;
  export let endIdx = 0;
  export let total = 0;

  const dispatch = createEventDispatcher<{ change: number }>();

  function go(next: number) {
    const clamped = Math.min(Math.max(1, next), Math.max(1, totalPages));
    if (clamped !== page) dispatch('change', clamped);
  }
</script>

{#if total > 0}
  <div class="flex items-center justify-between gap-2 pt-2 text-[11px] font-mono text-dim flex-wrap">
    <span>{$t('common.showingRange', { start: startIdx, end: endIdx, total })}</span>
    {#if totalPages > 1}
      <div class="flex items-center gap-1.5">
        <button
          class="btn-ghost !px-2 !py-0.5 text-[11px]"
          disabled={page <= 1}
          on:click={() => go(page - 1)}
        >{$t('common.prev')}</button>
        <span>{$t('common.pageOf', { page, total: totalPages })}</span>
        <button
          class="btn-ghost !px-2 !py-0.5 text-[11px]"
          disabled={page >= totalPages}
          on:click={() => go(page + 1)}
        >{$t('common.next')}</button>
      </div>
    {/if}
  </div>
{/if}
