<script lang="ts">
  import { onMount } from 'svelte';
  import { api } from '$lib/api';

  let settings: any = null;
  let runtimeKeys: string[] = [];
  let draft: Record<string, any> = {};
  let msg = '';
  let err = '';
  let testing = false;
  let testResult: any = null;

  onMount(async () => {
    try {
      const res = await api.settings();
      settings = res.settings;
      runtimeKeys = res.runtime_keys || [];
      draft = {};
      for (const k of runtimeKeys) draft[k] = settings[k];
    } catch (e: any) { err = e.message; }
  });

  const BOOL_KEYS = new Set(['vision_enabled']);
  const LABELS: Record<string, string> = {
    data_provider: 'Data provider',
    geo_data_engine_root: 'GeoDataEngine root (path)',
    llm_provider: 'LLM provider',
    llm_base_url: 'LLM base URL',
    llm_api_key: 'LLM API key',
    llm_model: 'LLM model',
    vision_enabled: 'Vision enabled',
    vision_provider: 'Vision provider',
    vision_base_url: 'Vision base URL',
    vision_api_key: 'Vision API key',
    vision_model: 'Vision model',
    max_agent_steps: 'Max agent steps',
    log_level: 'Log level'
  };

  async function save() {
    msg = ''; err = '';
    try {
      const values: Record<string, any> = {};
      for (const [k, v] of Object.entries(draft)) {
        values[k] = BOOL_KEYS.has(k) ? !!v : k === 'max_agent_steps' ? Number(v) : v;
      }
      const res = await api.saveSettings(values);
      msg = `Saved: ${res.applied.join(', ') || 'nothing'}${res.rejected.length ? ` · rejected: ${res.rejected.join(', ')}` : ''} — restart backend to rebuild providers.`;
    } catch (e: any) { err = e.message; }
  }

  async function testLlm() {
    testing = true; testResult = null;
    try { testResult = await api.testLlm(); }
    catch (e: any) { testResult = { ok: false, error: e.message }; }
    finally { testing = false; }
  }
</script>

<div class="p-4 md:p-6 max-w-3xl mx-auto space-y-4">
  <div>
    <h1 class="text-xl font-semibold tracking-tight">Settings</h1>
    <p class="text-sm text-dim mt-1">
      Runtime configuration stored in SQLite · credentials never live in source code ·
      the demo runs with zero keys.
    </p>
  </div>

  {#if err}<div class="panel p-3 text-danger text-sm">{err}</div>{/if}
  {#if msg}<div class="panel p-3 text-accent text-sm">{msg}</div>{/if}

  {#if settings}
    <div class="panel p-4 space-y-4">
      <h2 class="text-sm font-medium border-b border-border pb-2">Runtime keys</h2>
      {#each runtimeKeys as key}
        <div>
          <label class="label">{LABELS[key] || key}</label>
          {#if key.includes('api_key')}
            <input class="input w-full font-mono text-xs" type="password" placeholder="•••••••• (leave empty to keep)" bind:value={draft[key]} />
          {:else if BOOL_KEYS.has(key)}
            <label class="flex items-center gap-2 text-sm text-dim">
              <input type="checkbox" bind:checked={draft[key]} class="accent-accent" />
              {draft[key] ? 'enabled' : 'disabled (local heuristic fallback)'}
            </label>
          {:else if key === 'max_agent_steps'}
            <input class="input w-32 font-mono text-xs" type="number" min="4" max="30" bind:value={draft[key]} />
          {:else}
            <input class="input w-full font-mono text-xs" bind:value={draft[key]} placeholder={String(settings[key] ?? '')} />
          {/if}
        </div>
      {/each}
      <div class="flex gap-2 pt-2 border-t border-border">
        <button class="btn-primary" on:click={save}>Save settings</button>
        <button class="btn-ghost" on:click={testLlm} disabled={testing}>
          {testing ? 'Testing…' : 'Test LLM connection'}
        </button>
      </div>
      {#if testResult}
        <div class="text-xs font-mono rounded border px-3 py-2
          {testResult.ok ? 'border-accent/40 bg-accent/5 text-accent' : 'border-warn/40 bg-warn/5 text-warn'}">
          {testResult.ok
            ? `✓ ${testResult.provider}/${testResult.model}: “${testResult.reply}”`
            : `✗ ${testResult.error || testResult.message}`}
        </div>
      {/if}
    </div>

    <div class="panel p-4 text-xs text-dim leading-relaxed space-y-2">
      <h2 class="text-sm font-medium text-txt">Configuration notes</h2>
      <p>
        <span class="font-mono text-txt">DATA_PROVIDER=mock</span> uses the deterministic synthetic demo
        dataset (seeded, regenerable with <span class="font-mono">scripts/generate_demo.sh</span>).
        Switch to <span class="font-mono">geodataengine</span> + a root path to activate the real adapter
        later — no redesign required.
      </p>
      <p>
        <span class="font-mono text-txt">LLM_PROVIDER=none</span> (default) runs the offline keyword
        planner: investigations, reports and evidence all work without any API key or network.
      </p>
      <p>
        The LLM is used only for planning/tool selection/report polish. It never receives raster data
        and can never invent tool results, scores or dates — arguments are validated against real
        scenes and fields before execution.
      </p>
      <p>
        Current effective config: provider <span class="font-mono text-accent">{settings.data_provider}</span>,
        llm <span class="font-mono text-accent">{settings.llm_provider}</span> ({settings.llm_model || 'no model'}),
        vision {settings.vision_enabled ? 'on' : 'off'}, max steps {settings.max_agent_steps}.
      </p>
    </div>
  {:else}
    <div class="panel p-6 text-sm text-dim animate-pulse">Loading settings…</div>
  {/if}
</div>
