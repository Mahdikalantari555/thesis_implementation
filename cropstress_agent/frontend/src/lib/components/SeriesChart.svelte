<script lang="ts">
  /**
   * Dependency-free SVG time-series chart (design D8).
   *
   * Honesty rules:
   *  - null values render as an explicit gap marker (×) — never interpolated;
   *  - QA-invalid observations render as warning dots, excluded from the line;
   *  - the line only connects consecutive VALID observations.
   */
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

  const W = 560;
  const padL = 44;
  const padR = 10;
  const padT = 10;
  const padB = 20;

  $: n = points.length;
  $: vals = points.filter((p) => p.value !== null && p.value !== undefined).map((p) => p.value as number);
  $: vMin = vals.length ? Math.min(...vals) : 0;
  $: vMax = vals.length ? Math.max(...vals) : 1;
  $: span = vMax - vMin || Math.abs(vMax) || 1;
  $: lo = vMin - span * 0.12;
  $: hi = vMax + span * 0.12;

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
    <span class="name">{label}</span>
    {#if unit}<span class="unit">{unit}</span>{/if}
  </div>
  {#if n === 0}
    <div class="empty">no dates</div>
  {:else}
    <svg viewBox="0 0 {W} {height}" preserveAspectRatio="none" class="svg">
      <!-- y grid -->
      <line x1={padL} x2={W - padR} y1={y(hi - span * 0.12)} y2={y(hi - span * 0.12)} class="grid" />
      {#if zeroY !== null}
        <line x1={padL} x2={W - padR} y1={zeroY} y2={zeroY} class="zero" />
      {/if}
      <path d={linePath} fill="none" stroke={color} stroke-width="1.6" />
      {#each points as p, i}
        {#if p.value !== null && p.value !== undefined}
          <circle
            cx={x(i)} cy={y(p.value)} r={p.valid === false ? 3.2 : 2.4}
            fill={p.valid === false ? 'transparent' : color}
            stroke={p.valid === false ? '#fbbf24' : 'none'}
            stroke-width="1.4"
          >
            <title>{tip(p)}</title>
          </circle>
        {:else}
          <!-- explicit missing-observation marker: never interpolated -->
          <g class="missing">
            <line x1={x(i) - 3} x2={x(i) + 3} y1={height - padB - 4} y2={height - padB - 10} />
            <line x1={x(i) - 3} x2={x(i) + 3} y1={height - padB - 10} y2={height - padB - 4} />
            <title>{tip(p)}</title>
          </g>
        {/if}
      {/each}
      <text x={4} y={padT + 8} class="tick">{fmtTick(hi - span * 0.12)}</text>
      <text x={4} y={height - padB} class="tick">{fmtTick(lo + span * 0.12)}</text>
      <text x={padL} y={height - 6} class="tick">{points[0]?.date}</text>
      <text x={W - padR} y={height - 6} class="tick" text-anchor="end">{points[n - 1]?.date}</text>
    </svg>
  {/if}
</div>

<style>
  .chart { background: #0d141b; border: 1px solid #1c2a36; border-radius: 8px; padding: 6px 8px 4px; }
  .head { display: flex; align-items: center; gap: 6px; font-size: 11px; margin-bottom: 2px; }
  .dot { width: 8px; height: 8px; border-radius: 2px; display: inline-block; }
  .name { color: #dbe7f0; font-weight: 600; }
  .unit { color: #6b8199; font-size: 10px; font-family: ui-monospace, monospace; }
  .svg { width: 100%; height: auto; display: block; }
  .grid { stroke: #16212b; stroke-width: 1; }
  .zero { stroke: #2a3d4d; stroke-width: 1; stroke-dasharray: 3 3; }
  .missing line { stroke: #47596b; stroke-width: 1.4; }
  .tick { fill: #6b8199; font-size: 9px; font-family: ui-monospace, monospace; }
  .empty { color: #47596b; font-size: 11px; padding: 18px 0; text-align: center; }
</style>
