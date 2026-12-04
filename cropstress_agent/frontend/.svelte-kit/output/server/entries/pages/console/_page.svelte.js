import { c as create_ssr_component, v as validate_store, s as subscribe, o as onDestroy, e as escape, d as add_attribute, f as each } from "../../../chunks/ssr.js";
import { t } from "../../../chunks/index2.js";
import "marked";
const Page = create_ssr_component(($$result, $$props, $$bindings, slots) => {
  let $t, $$unsubscribe_t;
  validate_store(t, "t");
  $$unsubscribe_t = subscribe(t, (value) => $t = value);
  const EXAMPLES = [
    {
      key: "console.example1",
      text: "Investigate field R12-06 growth"
    },
    {
      key: "console.example2",
      text: "Find persistent anomalies across all fields"
    },
    {
      key: "console.example3",
      text: "Compare east and west fields for differences"
    },
    {
      key: "console.example4",
      text: "Explain the flagged region in field R12-09"
    },
    {
      key: "console.example5",
      text: "Review previous anomalies and memory"
    }
  ];
  let request = "";
  let polling = null;
  let tools = [];
  onDestroy(() => polling);
  $$unsubscribe_t();
  return `<div class="p-4 md:p-6 max-w-[1500px] mx-auto space-y-4"><div class="flex items-end justify-between flex-wrap gap-3"><div><h1 class="text-xl font-semibold tracking-tight">${escape($t("console.title"))}</h1> <p class="text-sm text-dim mt-1">${escape($t("console.subtitle"))}</p></div> <div class="text-[11px] font-mono text-dim">${escape($t("console.planner", {
    name: "—"
  }))} ·
      ${escape($t("console.toolsRegistered", { count: tools.length }))}</div></div>  <div class="panel p-4"><div class="flex gap-2"><input class="input flex-1"${add_attribute("placeholder", $t("console.placeholder"), 0)} ${""}${add_attribute("value", request, 0)}> <button class="btn-primary" ${request.trim().length < 3 ? "disabled" : ""}>${escape($t("console.investigate"))}</button></div> <div class="flex flex-wrap gap-1.5 mt-3"><span class="text-[11px] text-dim me-1 self-center">${escape($t("console.examples"))}</span> ${each(EXAMPLES, (ex) => {
    return `<button class="btn-ghost !py-1 !text-xs" ${""}>${escape($t(ex.key))} </button>`;
  })}</div> ${``}</div>  ${``}  ${`${` <div class="panel p-5"><h2 class="text-sm font-medium mb-3">${escape($t("console.registeredTools"))}</h2> <div class="grid md:grid-cols-2 lg:grid-cols-3 gap-1.5">${each(tools, (t2, i) => {
    return `<div class="bg-bg border border-border rounded px-2.5 py-2 text-xs flex items-start gap-2"><span class="text-accent font-mono">${escape(String(i + 1).padStart(2, "0"))}</span> <div><div class="font-mono text-txt">${escape(t2.name)}</div> <div class="text-dim leading-snug mt-0.5">${escape(t2.description.slice(0, 110))}${escape(t2.description.length > 110 ? "…" : "")}</div></div> </div>`;
  })}</div> <div class="mt-4 text-[11px] text-dim leading-relaxed border-t border-border pt-3">${escape($t("console.toolsNote"))}</div></div>`}`}</div>`;
});
export {
  Page as default
};
