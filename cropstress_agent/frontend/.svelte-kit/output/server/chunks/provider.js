import { d as derived, w as writable } from "./index.js";
const health = writable(null);
const providerProvenance = derived(
  health,
  ($health) => {
    if ($health?.provider?.configured === false) return "unconfigured";
    if ($health?.provider?.synthetic === true) return "synthetic";
    if ($health?.provider?.synthetic === false) return "real";
    return "unknown";
  }
);
derived(
  health,
  ($health) => $health?.provider?.configured !== false
);
export {
  health as h,
  providerProvenance as p
};
