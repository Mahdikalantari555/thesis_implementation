import { writable } from 'svelte/store';

/** Field-boundary visibility shared by mounted maps for this browser session. */
export const fieldBoundariesVisible = writable(true);
