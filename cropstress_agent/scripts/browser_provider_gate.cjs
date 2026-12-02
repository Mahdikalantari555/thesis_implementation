#!/usr/bin/env node
/**
 * Browser gate for provider-dependent provenance copy and core routes.
 *
 * Requires a Chromium-compatible executable and puppeteer-core. Example:
 *   NODE_PATH=/path/to/node_modules CHROMIUM_EXECUTABLE=/path/to/chromium \
 *   node scripts/browser_provider_gate.cjs \
 *     --mock-url http://127.0.0.1:8011 \
 *     --real-url http://127.0.0.1:8012 \
 *     --out reports/cropstress-agent/provider-provenance
 *
 * The GeoDataEngine URL tests the provider-metadata branch. If it points at a
 * fixture rather than an observation archive, record that fact outside this
 * script; this gate validates browser behavior, not scientific data validity.
 */

'use strict';

const fs = require('node:fs');
const path = require('node:path');
const process = require('node:process');
const puppeteer = require('puppeteer-core');

function parseArgs(argv) {
  const out = {};
  for (let i = 0; i < argv.length; i += 1) {
    const key = argv[i];
    if (!key.startsWith('--') || i + 1 >= argv.length) {
      throw new Error(`invalid argument sequence near ${key}`);
    }
    out[key.slice(2)] = argv[++i];
  }
  for (const required of ['mock-url', 'real-url', 'out']) {
    if (!out[required]) throw new Error(`missing --${required}`);
  }
  return out;
}

const TRANSPARENT_PNG = Buffer.from(
  'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M/wHwAF/gL+XwW4WQAAAABJRU5ErkJggg==',
  'base64'
);

function isExternalBasemap(url) {
  return url.startsWith('https://tile.openstreetmap.org/');
}

async function inspectPage(browser, config, route, outDir) {
  const page = await browser.newPage();
  await page.setViewport({ width: 1440, height: 900, deviceScaleFactor: 1 });
  page.setDefaultTimeout(90000);

  const consoleMessages = [];
  const pageErrors = [];
  const failedRequests = [];
  const badResponses = [];

  page.on('console', (message) => {
    if (message.type() === 'error' || message.type() === 'warning') {
      consoleMessages.push({ type: message.type(), text: message.text() });
    }
  });
  page.on('pageerror', (error) => pageErrors.push(String(error)));
  page.on('requestfailed', (request) => {
    const failure = request.failure();
    failedRequests.push({ url: request.url(), reason: failure?.errorText || 'unknown' });
  });
  page.on('response', (response) => {
    const url = response.url();
    if (url.startsWith(config.baseUrl) && response.status() >= 400) {
      badResponses.push({ url, status: response.status() });
    }
  });

  await page.setRequestInterception(true);
  page.on('request', async (request) => {
    try {
      if (isExternalBasemap(request.url())) {
        await request.respond({
          status: 200,
          contentType: 'image/png',
          headers: { 'Access-Control-Allow-Origin': '*', 'Cache-Control': 'public, max-age=3600' },
          body: TRANSPARENT_PNG
        });
      } else if (config.healthOverride && request.url() === `${config.baseUrl}/api/health`) {
        await request.respond({
          status: 200,
          contentType: 'application/json',
          body: JSON.stringify(config.healthOverride)
        });
      } else {
        await request.continue();
      }
    } catch (error) {
      // A navigation can close while a request is being handled; the browser's
      // requestfailed/pageerror events remain the authoritative gate evidence.
    }
  });

  const target = `${config.baseUrl}${route}`;
  let navigationError = null;
  try {
    await page.goto(target, { waitUntil: 'networkidle2', timeout: 90000 });
    await page.waitForFunction(
      (needle) => document.body.innerText.toLowerCase().includes(needle),
      { timeout: 90000 },
      config.expectedPhrase
    );
    if (route === '/workspace' || route === '/map') {
      await page.waitForSelector('.maplibregl-canvas', { timeout: 90000 });
    }
    await new Promise((resolve) => setTimeout(resolve, 1500));
  } catch (error) {
    navigationError = String(error);
  }

  const probe = await page.evaluate(async () => {
    const health = await fetch('/api/health').then(async (response) => ({
      status: response.status,
      body: await response.json()
    }));
    return {
      title: document.querySelector('h1')?.textContent?.trim() || null,
      bodyText: document.body.innerText,
      health,
      htmlLang: document.documentElement.lang,
      htmlDir: document.documentElement.dir,
      mapCanvas: Boolean(document.querySelector('.maplibregl-canvas'))
    };
  });

  const bodyLower = probe.bodyText.toLowerCase();
  const forbiddenMatches = config.forbiddenPhrases.filter((phrase) => bodyLower.includes(phrase));
  const expectedFound = bodyLower.includes(config.expectedPhrase);
  const actualSynthetic = probe.health.body?.provider?.synthetic;
  const syntheticMatches = config.expectedSynthetic === null
    ? actualSynthetic === undefined
    : actualSynthetic === config.expectedSynthetic;
  const errors = [];
  if (navigationError) errors.push(`navigation: ${navigationError}`);
  if (!expectedFound) errors.push(`expected phrase not found: ${config.expectedPhrase}`);
  if (forbiddenMatches.length) errors.push(`forbidden phrase(s): ${forbiddenMatches.join(', ')}`);
  if (!syntheticMatches) {
    errors.push(
      `health provider.synthetic mismatch: expected ${String(config.expectedSynthetic)}, got ${String(actualSynthetic)}`
    );
  }
  if ((route === '/workspace' || route === '/map') && !probe.mapCanvas) {
    errors.push('MapLibre canvas missing');
  }
  errors.push(...pageErrors.map((value) => `pageerror: ${value}`));
  errors.push(
    ...consoleMessages
      .filter((entry) => entry.type === 'error')
      .map((entry) => `console.error: ${entry.text}`)
  );
  errors.push(
    ...failedRequests
      .filter((entry) => !isExternalBasemap(entry.url) && !entry.reason.includes('ERR_ABORTED'))
      .map((entry) => `requestfailed: ${entry.url} (${entry.reason})`)
  );
  errors.push(...badResponses.map((entry) => `http ${entry.status}: ${entry.url}`));

  const safeRoute = route === '/' ? 'overview' : route.slice(1).replaceAll('/', '-');
  const screenshot = `${config.name}-${safeRoute}.png`;
  await page.screenshot({ path: path.join(outDir, screenshot), fullPage: false });
  await page.close();

  return {
    provider_case: config.name,
    route,
    url: target,
    expected_synthetic: config.expectedSynthetic,
    health_provider: probe.health.body?.provider || null,
    expected_phrase: config.expectedPhrase,
    expected_phrase_found: expectedFound,
    forbidden_phrases_found: forbiddenMatches,
    title: probe.title,
    html_lang: probe.htmlLang,
    html_dir: probe.htmlDir,
    map_canvas: probe.mapCanvas,
    console: consoleMessages,
    page_errors: pageErrors,
    failed_requests: failedRequests,
    bad_responses: badResponses,
    screenshot,
    errors
  };
}

async function main() {
  const args = parseArgs(process.argv.slice(2));
  const executablePath = process.env.CHROMIUM_EXECUTABLE;
  if (!executablePath) throw new Error('CHROMIUM_EXECUTABLE is required');
  const outDir = path.resolve(args.out);
  fs.mkdirSync(outDir, { recursive: true });

  const browser = await puppeteer.launch({
    executablePath,
    headless: true,
    args: ['--no-sandbox', '--disable-dev-shm-usage', '--use-gl=swiftshader']
  });
  const browserVersion = await browser.version();

  const mock = {
    name: 'mock',
    baseUrl: args['mock-url'].replace(/\/$/, ''),
    expectedSynthetic: true,
    expectedPhrase: 'synthetic demo data',
    forbiddenPhrases: ['real observation data']
  };
  const real = {
    name: 'geodataengine',
    baseUrl: args['real-url'].replace(/\/$/, ''),
    expectedSynthetic: false,
    expectedPhrase: 'real observation data',
    forbiddenPhrases: ['synthetic demo data', 'synthetic demonstration data', 'demo provider']
  };
  const unknown = {
    name: 'unknown',
    baseUrl: mock.baseUrl,
    expectedSynthetic: null,
    expectedPhrase: 'dataset provenance is currently unknown',
    forbiddenPhrases: ['synthetic demo data', 'synthetic demonstration data', 'real observation data'],
    healthOverride: {
      status: 'ok',
      provider: { name: 'provider-without-provenance' },
      llm: { configured: false, provider: 'none', model: '' },
      vision_enabled: false
    }
  };

  const runs = [];
  try {
    for (const config of [mock, real]) {
      for (const route of ['/', '/workspace', '/map']) {
        runs.push(await inspectPage(browser, config, route, outDir));
      }
    }
    runs.push(await inspectPage(browser, unknown, '/', outDir));
  } finally {
    await browser.close();
  }

  const failures = runs.flatMap((run) => run.errors.map((error) => `${run.provider_case}${run.route}: ${error}`));
  const actionableFailedRequests = runs.reduce(
    (count, run) => count + run.failed_requests.filter(
      (entry) => !isExternalBasemap(entry.url) && !entry.reason.includes('ERR_ABORTED')
    ).length,
    0
  );
  const abortedRequests = runs.reduce(
    (count, run) => count + run.failed_requests.filter((entry) => entry.reason.includes('ERR_ABORTED')).length,
    0
  );
  const report = {
    generated_at: new Date().toISOString(),
    browser: browserVersion,
    argv: process.argv,
    fixture_disclosure: (
      'The geodataengine process used the deterministic raster fixture to exercise provider.synthetic=false. ' +
      'This is a UI branch/runtime check only, not evidence from or validation of the real observation archive.'
    ),
    routes_checked: ['/', '/workspace', '/map'],
    runs,
    summary: {
      runs: runs.length,
      console_errors: runs.reduce(
        (count, run) => count + run.console.filter((entry) => entry.type === 'error').length,
        0
      ),
      page_errors: runs.reduce((count, run) => count + run.page_errors.length, 0),
      failed_requests: actionableFailedRequests,
      aborted_requests_on_page_close: abortedRequests,
      bad_responses: runs.reduce((count, run) => count + run.bad_responses.length, 0),
      failures: failures.length,
      ok: failures.length === 0
    },
    failures
  };
  fs.writeFileSync(path.join(outDir, 'browser-report.json'), `${JSON.stringify(report, null, 2)}\n`);
  console.log(JSON.stringify(report.summary));
  if (failures.length) {
    for (const failure of failures) console.error(failure);
    process.exitCode = 1;
  }
}

main().catch((error) => {
  console.error(error);
  process.exit(1);
});
