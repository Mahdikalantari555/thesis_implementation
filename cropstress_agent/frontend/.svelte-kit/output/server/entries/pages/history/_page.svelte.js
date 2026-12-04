import { c as create_ssr_component, v as validate_store, s as subscribe, e as escape } from "../../../chunks/ssr.js";
import { t } from "../../../chunks/index2.js";
const Page = create_ssr_component(($$result, $$props, $$bindings, slots) => {
  let $t, $$unsubscribe_t;
  validate_store(t, "t");
  $$unsubscribe_t = subscribe(t, (value) => $t = value);
  let items = [];
  $$unsubscribe_t();
  return `<div class="p-4 md:p-6 max-w-[1500px] mx-auto space-y-4"><div class="flex items-end justify-between flex-wrap gap-3"><div><h1 class="text-xl font-semibold tracking-tight">${escape($t("history.title"))}</h1> <p class="text-sm text-dim mt-1">${escape($t("history.subtitle"))}</p></div> <div class="text-xs font-mono text-dim">${escape($t("history.count", { count: items.length }))}</div></div> <div class="grid lg:grid-cols-[340px_1fr] gap-4 items-start"> <div class="panel divide-y divide-border max-h-[70vh] overflow-y-auto">${`<div class="p-4 text-sm text-dim animate-pulse">${escape($t("history.loading"))}</div>`}</div>  <div class="space-y-4 min-w-0">${`<div class="panel p-8 text-sm text-dim">${escape($t("history.selectInvestigation"))}</div>`}</div></div></div>`;
});
export {
  Page as default
};
