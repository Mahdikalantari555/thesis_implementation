<script lang="ts">
  import { onMount } from 'svelte';
  import { api } from '$lib/api';
  import { refreshHealth } from '$lib/provider';
  import { t, msg as tr, locale, setLocale, dynamicKey, type Locale } from '$lib/i18n';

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

  const BOOL_KEYS = new Set(['vision_enabled', 'weather_enabled']);
  const NUM_KEYS = new Set(['io_max_workers', 'max_agent_steps', 'weather_timeout_s', 'weather_max_age_days']);
  // Runtime key → locale key. Keys are backend identifiers and stay verbatim.
  const LABELS: Record<string, string> = {
    data_provider: 'settings.dataProvider',
    geo_data_engine_root: 'settings.geoRoot',
    fields_geojson: 'settings.fieldsGeojson',
    qa_convention: 'settings.qaConvention',
    qa_filter_mode: 'settings.qaFilterMode',
    data_product: 'settings.dataProduct',
    io_max_workers: 'settings.ioMaxWorkers',
    weather_enabled: 'settings.weatherEnabled',
    weather_timeout_s: 'settings.weatherTimeout',
    weather_max_age_days: 'settings.weatherMaxAge',
    llm_provider: 'settings.llmProvider',
    llm_base_url: 'settings.llmBaseUrl',
    llm_api_key: 'settings.llmApiKey',
    llm_model: 'settings.llmModel',
    vision_enabled: 'settings.visionEnabled',
    vision_provider: 'settings.visionProvider',
    vision_base_url: 'settings.visionBaseUrl',
    vision_api_key: 'settings.visionApiKey',
    vision_model: 'settings.visionModel',
    max_agent_steps: 'settings.maxSteps',
    log_level: 'settings.logLevel'
  };

  async function save() {
    msg = ''; err = '';
    try {
      const values: Record<string, any> = {};
      for (const [k, v] of Object.entries(draft)) {
        values[k] = BOOL_KEYS.has(k) ? !!v : NUM_KEYS.has(k) ? Number(v) : v;
      }
      const res = await api.saveSettings(values);
      const appliedList = Array.isArray(res.applied)
        ? res.applied
        : Object.keys(res.applied || {});
      msg =
        tr('settings.saved', { applied: appliedList.join(', ') || tr('settings.savedNothing') }) +
        (res.rejected?.length ? ` · ${tr('settings.rejected', { keys: res.rejected.join(', ') })}` : '');
      const refreshed = await api.settings();
      settings = refreshed.settings;
      await refreshHealth();
    } catch (e: any) { err = e.message; }
  }

  function onLocaleChange(e: Event) {
    setLocale((e.currentTarget as HTMLSelectElement).value as Locale);
  }

  async function testLlm() {
    testing = true; testResult = null;
    try {
      // Send the values currently on screen — the user has not necessarily
      // clicked Save first, and the test must exercise the typed URL/key.
      const values: Record<string, any> = {};
      for (const [k, v] of Object.entries(draft)) {
        values[k] = BOOL_KEYS.has(k) ? !!v : NUM_KEYS.has(k) ? Number(v) : v;
      }
      testResult = await api.testLlm(values);
    }
    catch (e: any) { testResult = { ok: false, error: e.message }; }
    finally { testing = false; }
  }
</script>

<div class="p-4 md:p-6 max-w-3xl mx-auto space-y-4">
  <div>
    <h1 class="text-xl font-semibold tracking-tight">{$t('settings.title')}</h1>
    <p class="text-sm text-dim mt-1">{$t('settings.subtitle')}</p>
  </div>

  {#if err}<div class="panel p-3 text-danger text-sm">{err}</div>{/if}
  {#if msg}<div class="panel p-3 text-accent text-sm">{msg}</div>{/if}

  <div class="panel p-4 space-y-2">
    <h2 class="text-sm font-medium">{$t('settings.language')}</h2>
    <div class="flex items-center gap-2">
      <label class="label !mb-0" for="settings-locale">{$t('locale.label')}</label>
      <select
        id="settings-locale"
        class="input text-xs py-1"
        value={$locale}
        on:change={onLocaleChange}
      >
        <option value="en">{$t('locale.en')}</option>
        <option value="fa">{$t('locale.fa')}</option>
      </select>
    </div>
    <p class="text-[11px] text-dim">{$t('settings.languageNote')}</p>
  </div>

  {#if settings}
    <div class="panel p-4 space-y-4">
      <h2 class="text-sm font-medium border-b border-border pb-2">{$t('settings.runtimeKeys')}</h2>
      {#each runtimeKeys as key}
        <div>
          <label class="label" for="setting-{key}">{LABELS[key] ? $t(dynamicKey(LABELS[key])) : key}</label>
          {#if key.includes('api_key')}
            <input id="setting-{key}" class="input w-full font-mono text-xs" type="password" placeholder={$t('settings.apiKeyPlaceholder')} bind:value={draft[key]} />
          {:else if BOOL_KEYS.has(key)}
            <label class="flex items-center gap-2 text-sm text-dim" for="setting-{key}">
              <input id="setting-{key}" type="checkbox" bind:checked={draft[key]} class="accent-accent" />
              {draft[key] ? $t('settings.enabled') : $t('settings.disabledFallback')}
            </label>
          {:else if key === 'data_provider'}
            <select id="setting-{key}" class="input w-full font-mono text-xs" bind:value={draft[key]}>
              <option value="geodataengine">{$t('settings.providerGeodataengine')}</option>
              <option value="mock">{$t('settings.providerMock')}</option>
            </select>
          {:else if key === 'qa_filter_mode'}
            <select id="setting-{key}" class="input w-full font-mono text-xs" bind:value={draft[key]}>
              <option value="flags_only">{$t('qaModes.flags_only')}</option>
              <option value="strict_cloud">{$t('qaModes.strict_cloud')}</option>
              <option value="spatial_outlier_cloud">{$t('qaModes.spatial_outlier_cloud')}</option>
            </select>
            <p class="text-[11px] text-dim mt-1">{$t('settings.qaNote')}</p>
          {:else if NUM_KEYS.has(key)}
            <input
              id="setting-{key}"
              class="input w-32 font-mono text-xs"
              type="number"
              min={key === 'io_max_workers' ? 0 : 1}
              max={key === 'io_max_workers' ? 16 : 365}
              bind:value={draft[key]}
            />
            {#if key === 'io_max_workers'}
              <p class="text-[11px] text-dim mt-1">{$t('settings.ioMaxWorkersNote')}</p>
            {/if}
          {:else}
            <input id="setting-{key}" class="input w-full font-mono text-xs" bind:value={draft[key]} placeholder={String(settings[key] ?? '')} />
          {/if}
        </div>
      {/each}
      <div class="flex gap-2 pt-2 border-t border-border">
        <button class="btn-primary" on:click={save}>{$t('settings.save')}</button>
        <button class="btn-ghost" on:click={testLlm} disabled={testing}>
          {testing ? $t('settings.testing') : $t('settings.testConnection')}
        </button>
      </div>
      {#if testResult}
        <div class="text-xs font-mono rounded border px-3 py-2
          {testResult.ok ? 'border-accent/40 bg-accent/5 text-accent' : 'border-warn/40 bg-warn/5 text-warn'}">
          {testResult.ok
            ? $t('settings.testOk', { provider: testResult.provider, model: testResult.model, reply: testResult.reply })
            : $t('settings.testFail', { error: testResult.error || testResult.message })}
        </div>
      {/if}
    </div>

    <div class="panel p-4 text-xs text-dim leading-relaxed space-y-2">
      <h2 class="text-sm font-medium text-txt">{$t('settings.configNotes')}</h2>
      <p>
        <span class="font-mono text-txt">DATA_PROVIDER=mock</span> {$t('settings.note1Middle')}
        <span class="font-mono">scripts/generate_demo.sh</span>{$t('settings.note1Suffix')}
      </p>
      <p>
        <span class="font-mono text-txt">LLM_PROVIDER=none</span> {$t('settings.note2Middle')}
      </p>
      <p>{$t('settings.note3')}</p>
      <p>
        {$t('settings.currentConfig')} <span class="font-mono text-accent">{settings.data_provider}</span>,
        {$t('settings.llmInline')} <span class="font-mono text-accent">{settings.llm_provider}</span>
        ({settings.llm_model || $t('settings.noModel')}),
        {$t('settings.visionInline')} {settings.vision_enabled ? $t('common.on') : $t('common.off')},
        {$t('settings.maxStepsInline')} {settings.max_agent_steps}.
      </p>
    </div>
  {:else}
    <div class="panel p-6 text-sm text-dim animate-pulse">{$t('settings.loading')}</div>
  {/if}
</div>
