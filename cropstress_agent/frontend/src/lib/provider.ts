import { derived, writable } from 'svelte/store';

export type ProviderProvenance = 'synthetic' | 'real' | 'unknown';

export interface HealthState {
  status?: string;
  provider?: {
    name?: string;
    synthetic?: boolean;
    [key: string]: unknown;
  };
  llm?: {
    configured?: boolean;
    model?: string;
    [key: string]: unknown;
  };
  vision_enabled?: boolean;
  [key: string]: unknown;
}

/**
 * Single runtime source for provider provenance across every route.
 *
 * `null`, a failed health request, and a response without a boolean
 * `provider.synthetic` all deliberately resolve to `unknown`; the UI never
 * guesses synthetic or real from a provider name or build-time setting.
 */
export const health = writable<HealthState | null>(null);

export const providerProvenance = derived<typeof health, ProviderProvenance>(
  health,
  ($health) => {
    if ($health?.provider?.synthetic === true) return 'synthetic';
    if ($health?.provider?.synthetic === false) return 'real';
    return 'unknown';
  }
);

let inFlight: Promise<HealthState> | null = null;

/** Load `/api/health`, coalescing concurrent layout/route callers. */
export function refreshHealth(fetcher: typeof fetch = fetch): Promise<HealthState> {
  if (inFlight) return inFlight;

  inFlight = (async () => {
    try {
      const response = await fetcher('/api/health');
      if (!response.ok) throw new Error(`health request failed: ${response.status}`);
      const next = (await response.json()) as HealthState;
      health.set(next);
      return next;
    } catch {
      const offline: HealthState = { status: 'offline' };
      health.set(offline);
      return offline;
    } finally {
      inFlight = null;
    }
  })();

  return inFlight;
}
