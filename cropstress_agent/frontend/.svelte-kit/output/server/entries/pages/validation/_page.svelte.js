import { c as create_ssr_component, v as validate_store, s as subscribe, e as escape, f as each } from "../../../chunks/ssr.js";
import "marked";
import { t } from "../../../chunks/index2.js";
const Page = create_ssr_component(($$result, $$props, $$bindings, slots) => {
  let report;
  let $t, $$unsubscribe_t;
  validate_store(t, "t");
  $$unsubscribe_t = subscribe(t, (value) => $t = value);
  let val = null;
  let investigations = [];
  report = val?.report;
  report?.status === "pass" ? "text-accent" : report?.status === "fail" ? "text-warn" : "text-dim";
  $$unsubscribe_t();
  return `<div class="p-4 space-y-3 max-w-[1200px] mx-auto"><div><h1 class="text-lg font-semibold">${escape($t("validation.title"))}</h1> <p class="text-xs text-dim mt-0.5">${escape($t("validation.subtitle"))}</p></div> ${``}  <div class="panel p-3"><div class="flex items-center justify-between flex-wrap gap-2"><div class="text-[10px] uppercase tracking-wider text-dim">${escape($t("validation.reportTitle"))}</div> ${``}</div> ${`<div class="text-[11px] text-dim mt-1.5">${escape($t("validation.noReport"))}${escape("")}.<br> <span class="font-mono text-[10px]">${escape("")}</span></div>`}</div>  <div class="panel p-3"><div class="text-[10px] uppercase tracking-wider text-dim mb-1.5">${escape($t("validation.investigationReports", { count: investigations.length }))}</div> <div class="grid md:grid-cols-[280px_1fr] gap-3"><div class="space-y-1 max-h-80 overflow-y-auto">${investigations.length ? each(investigations, (inv) => {
    return `<button class="w-full text-start panel p-2 hover:border-accent/40"><div class="text-[11px] truncate">${escape(inv.request || inv.id)}</div> <div class="text-[10px] text-dim font-mono">${escape((inv.created_at || "").slice(0, 16).replace("T", " "))} · ${escape(inv.status)}
              · ${escape(inv.synthetic ? $t("validation.synthetic") : $t("validation.realData"))}</div> </button>`;
  }) : `<div class="text-[11px] text-dim">${escape($t("validation.noInvestigations"))}</div>`}</div> <div class="min-w-0">${`<div class="text-[11px] text-dim">${escape($t("validation.selectReport"))}</div>`}</div></div></div> <div class="text-[11px] text-dim">${escape($t("validation.honesty"))}</div></div>`;
});
export {
  Page as default
};
