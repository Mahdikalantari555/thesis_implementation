<script lang="ts">
  /**
   * Dependency-free SVG time-series chart (design D8).
   *
   * Honesty rules:
   *  - null values render as an explicit gap marker (×) — never interpolated;
   *  - QA-invalid observations render as warning dots, excluded from the line;
   *  - the line only connects consecutive VALID observations.
   */
  import { createEventDispatcher } from 'svelte';
  const dispatch = createEventDispatcher();

  export let points: Array<{
    date: string;
    value: number | null;
    valid?: boolean;
    flags?: string[];
    extra?: string;
  }> = [];
  export let color = '#35d0a5';
  export let unit = '';
  export let label = '';
  export let height = 118;
  export let currentDate = '';

  const W = 560;
  const padL = 44;
  const padR = 10;
  const padT = 12;
  const padB = 20;

  let hoveredPoint: {
    date: string;
    value: number | null;
    valid?: boolean;
  } | null = null;

  $: if (points) hoveredPoint = null;
  $: n = points.length;
  $: pointRadius = n > 120 ? 1.4 : n > 50 ? 1.8 : 2.4;
  $: vals = points.filter((p) => p.value !== null && p.value !== undefined).map((p) => p.value as number);
  $: vMin = vals.length ? Math.min(...vals) : 0;
  $: vMax = vals.length ? Math.max(...vals) : 1;
  $: span = vMax - vMin || Math.abs(vMax) || 1;
  $: lo = vMin - span * 0.12;
  $: hi = vMax + span * 0.12;
  $: currIdx = currentDate ? points.findIndex((p) => p.date === currentDate) : -1;
  $: midIdx = n >= 10 ? Math.floor((n - 1) / 2) : -1;

  function x(i: number): number {
    if (n <= 1) return padL + (W - padL - padR) / 2;
    return padL + (i * (W - padL - padR)) / (n - 1);
  }
  function y(v: number): number {
    return padT + (1 - (v - lo) / (hi - lo)) * (height - padT - padB);
  }
  $: linePath = (() => {
    // connect only consecutive valid points; break the line elsewhere
    let d = '';
    let pen = false;
    points.forEach((p, i) => {
      const usable = p.value !== null && p.value !== undefined && p.valid !== false;
      if (usable) {
        d += `${pen ? 'L' : 'M'}${x(i).toFixed(1)},${y(p.value as number).toFixed(1)}`;
        pen = true;
      } else {
        pen = false;
      }
    });
    return d;
  })();

  $: zeroY = lo < 0 && hi > 0 ? y(0) : null;

  function tip(p: { date: string; value: number | null; valid?: boolean; flags?: string[]; extra?: string }): string {
    const parts = [p.date, p.value === null || p.value === undefined ? 'no observation (null — not interpolated)' : `${p.value.toFixed(4)} ${unit}`.trim()];
    if (p.valid === false) parts.push('QA-invalid (excluded from aggregates)');
    if (p.flags?.length) parts.push(`flags: ${p.flags.join(', ')}`);
    if (p.extra) parts.push(p.extra);
    return parts.join(' · ');
  }

  function fmtTick(v: number): string {
    const a = Math.abs(v);
    if (a >= 100) return v.toFixed(0);
    if (a >= 1) return v.toFixed(2);
    return v.toFixed(3);
  }
</script>

<div class="chart">
  <div class="head">
    <span class="dot" style="background:{color}"></span>
    <span class="name truncate">{label}</span>
    {#if unit}<span class="unit">{unit}</span>{/if}
    {#if hoveredPoint}
      <span class="ms-auto text-[10px] text-txt font-mono shrink-0" dir="ltr">
        {hoveredPoint.date}: {hoveredPoint.value == null ? '—' : hoveredPoint.value.toFixed(3)}{unit ? ` ${unit}` : ''}
      </span>
    {:else if currentDate && currIdx >= 0}
      <span class="ms-auto text-[10px] text-accent font-mono shrink-0" dir="ltr">📅 {currentDate}</span>
    {/if}
  </div>
  {#if n === 0}
    <div class="empty">—</div>
  {:else}
    <svg viewBox="0 0 {W} {height}" preserveAspectRatio="none" class="svg">
      <!-- y grid -->
      <line x1={padL} x2={W - padR} y1={y(hi - span * 0.12)} y2={y(hi - span * 0.12)} class="grid" />
      {#if zeroY !== null}
        <line x1={padL} x2={W - padR} y1={zeroY} y2={zeroY} class="zero" />
      {/if}

      <!-- active date vertical marker line -->
      {#if currIdx >= 0}
        <line
          x1={x(currIdx)}
          x2={x(currIdx)}
          y1={padT}
          y2={height - padB}
          stroke="#38bdf8"
          stroke-width="1.5"
          stroke-dasharray="3 3"
          opacity="0.85"
        />
      {/if}

      <path d={linePath} fill="none" stroke={color} stroke-width="1.6" />
      {#each points as p, i}
        {#if p.value !== null && p.value !== undefined}
          <circle
            cx={x(i)} cy={y(p.value)} r={p.valid === false ? pointRadius + 0.7 : (i === currIdx ? Math.max(3.6, pointRadius + 1.2) : pointRadius)}
            fill={p.valid === false ? 'transparent' : color}
            stroke={p.valid === false ? '#fbbf24' : (i === currIdx ? '#ffffff' : 'none')}
            stroke-width={i === currIdx ? 1.8 : 1.3}
            class="point-circle cursor-pointer"
            role="button"
            tabindex="0"
            on:mouseenter={() => (hoveredPoint = p)}
            on:mouseleave={() => (hoveredPoint = null)}
            on:focus={() => (hoveredPoint = p)}
            on:blur={() => (hoveredPoint = null)}
            on:click={() => dispatch('selectDate', p.date)}
            on:keydown={(e) => { if (e.key === 'Enter') dispatch('selectDate', p.date); }}
          >
            <title>{tip(p)} (click to inspect scene date)</title>
          </circle>
          {#if i === currIdx}
            <circle
              cx={x(i)}
              cy={y(p.value)}
              r={6.2}
              fill="none"
              stroke="#38bdf8"
              stroke-width="1.8"
            />
          {/if}
        {:else}
          <!-- explicit missing-observation marker: never interpolated -->
          <g
            class="missing cursor-pointer"
            role="button"
            tabindex="0"
            on:mouseenter={() => (hoveredPoint = p)}
            on:mouseleave={() => (hoveredPoint = null)}
            on:focus={() => (hoveredPoint = p)}
            on:blur={() => (hoveredPoint = null)}
            on:click={() => dispatch('selectDate', p.date)}
            on:keydown={(e) => { if (e.key === 'Enter') dispatch('selectDate', p.date); }}
          >
            <line x1={x(i) - 2.5} x2={x(i) + 2.5} y1={height - padB - 4} y2={height - padB - 9} />
            <line x1={x(i) - 2.5} x2={x(i) + 2.5} y1={height - padB - 9} y2={height - padB - 4} />
            <title>{tip(p)} (click to inspect scene date)</title>
          </g>
        {/if}
      {/each}
      <text x={4} y={padT + 8} class="tick">{fmtTick(hi - span * 0.12)}</text>
      <text x={4} y={height - padB} class="tick">{fmtTick(lo + span * 0.12)}</text>
      <text x={padL} y={height - 6} class="tick">{points[0]?.date}</text>
      {#if midIdx > 0 && midIdx < n - 1}
        <text x={x(midIdx)} y={height - 6} class="tick" text-anchor="middle">{points[midIdx]?.date}</text>
      {/if}
      <text x={W - padR} y={height - 6} class="tick" text-anchor="end">{points[n - 1]?.date}</text>
    </svg>
  {/if}
</div>

<style>
  .chart { background: #0d141b; border: 1px solid #1c2a36; border-radius: 8px; padding: 6px 8px 4px; }
  .head { display: flex; align-items: center; gap: 6px; font-size: 11px; margin-bottom: 2px; min-width: 0; }
  .dot { width: 8px; height: 8px; border-radius: 2px; display: inline-block; flex-shrink: 0; }
  .name { color: #dbe7f0; font-weight: 600; }
  .unit { color: #6b8199; font-size: 10px; font-family: ui-monospace, monospace; flex-shrink: 0; }
  .svg { width: 100%; height: auto; display: block; }
  .grid { stroke: #16212b; stroke-width: 1; }
  .zero { stroke: #2a3d4d; stroke-width: 1; stroke-dasharray: 3 3; }
  .missing line { stroke: #47596b; stroke-width: 1.4; }
  .tick { fill: #6b8199; font-size: 9px; font-family: ui-monospace, monospace; }
  .empty { color: #47596b; font-size: 11px; padding: 18px 0; text-align: center; }
</style>
