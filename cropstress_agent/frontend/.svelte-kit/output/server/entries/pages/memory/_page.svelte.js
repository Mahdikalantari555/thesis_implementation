import { c as create_ssr_component, v as validate_store, s as subscribe, e as escape, f as each, d as add_attribute } from "../../../chunks/ssr.js";
import { t as typeKey } from "../../../chunks/api.js";
import { t, d as dynamicKey } from "../../../chunks/index2.js";
const Page = create_ssr_component(($$result, $$props, $$bindings, slots) => {
  let $t, $$unsubscribe_t;
  validate_store(t, "t");
  $$unsubscribe_t = subscribe(t, (value) => $t = value);
  let records = [];
  let fields = [];
  const TYPES = [
    "spectral_anomaly",
    "ndvi_trend_deviation",
    "spatial_anomaly",
    "persistent_anomaly",
    "uncertain_observation"
  ];
  $$unsubscribe_t();
  return `<div class="p-4 md:p-6 max-w-[1500px] mx-auto space-y-4"><div class="flex items-end justify-between flex-wrap gap-3"><div><h1 class="text-xl font-semibold tracking-tight">${escape($t("memory.title"))}</h1> <p class="text-sm text-dim mt-1">${escape($t("memory.subtitle"))}</p></div> <div class="text-xs font-mono text-dim">${escape($t("memory.records", { count: records.length }))}</div></div> <div class="panel p-3 flex gap-3 flex-wrap items-end"><div><label class="label" for="memory-field">${escape($t("memory.field"))}</label> <select id="memory-field" class="input font-mono text-xs"><option value="">${escape($t("memory.allFields"))}</option>${each(fields, (f) => {
    return `<option${add_attribute("value", f, 0)}>${escape(f)}</option>`;
  })}</select></div> <div><label class="label" for="memory-type">${escape($t("memory.anomalyType"))}</label> <select id="memory-type" class="input text-xs"><option value="">${escape($t("memory.allTypes"))}</option>${each(TYPES, (ty) => {
    return `<option${add_attribute("value", ty, 0)}>${escape($t(dynamicKey(typeKey(ty))))}</option>`;
  })}</select></div> <button class="btn-ghost">${escape($t("memory.reset"))}</button> <div class="ms-auto text-[11px] text-dim max-w-md leading-snug">${escape($t("memory.description"))}</div></div> ${`${`<div class="panel p-6 text-dim text-sm animate-pulse">${escape($t("memory.querying"))}</div>`}`}</div>`;
});
export {
  Page as default
};
