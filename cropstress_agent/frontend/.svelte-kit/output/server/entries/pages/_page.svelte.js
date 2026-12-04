import { c as create_ssr_component, v as validate_store, s as subscribe, e as escape } from "../../chunks/ssr.js";
import { t } from "../../chunks/index2.js";
import { p as providerProvenance, h as health } from "../../chunks/provider.js";
const Page = create_ssr_component(($$result, $$props, $$bindings, slots) => {
  let $t, $$unsubscribe_t;
  let $providerProvenance, $$unsubscribe_providerProvenance;
  let $$unsubscribe_health;
  validate_store(t, "t");
  $$unsubscribe_t = subscribe(t, (value) => $t = value);
  validate_store(providerProvenance, "providerProvenance");
  $$unsubscribe_providerProvenance = subscribe(providerProvenance, (value) => $providerProvenance = value);
  validate_store(health, "health");
  $$unsubscribe_health = subscribe(health, (value) => value);
  $$unsubscribe_t();
  $$unsubscribe_providerProvenance();
  $$unsubscribe_health();
  return `<div class="p-4 md:p-6 space-y-5 max-w-[1500px] mx-auto"><div class="flex items-end justify-between gap-4 flex-wrap"><div><h1 class="text-xl font-semibold tracking-tight">${escape($t("overview.title"))}</h1> <p class="text-sm text-dim mt-1">${$providerProvenance === "synthetic" ? `${escape($t("overview.subtitleSynthetic"))}` : `${$providerProvenance === "real" ? `${escape($t("overview.subtitleReal"))}` : `${escape($t("overview.subtitleUnknown"))}`}`}</p></div> ${``}</div> ${`<div class="panel p-8 text-dim text-sm animate-pulse">${escape($t("overview.loading"))}</div>`}</div>`;
});
export {
  Page as default
};
