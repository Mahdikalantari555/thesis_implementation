import { c as create_ssr_component, v as validate_store, s as subscribe, e as escape } from "../../../chunks/ssr.js";
import { t } from "../../../chunks/index2.js";
const Page = create_ssr_component(($$result, $$props, $$bindings, slots) => {
  let $t, $$unsubscribe_t;
  validate_store(t, "t");
  $$unsubscribe_t = subscribe(t, (value) => $t = value);
  $$unsubscribe_t();
  return `<div class="p-4 space-y-3 max-w-[1200px] mx-auto"><div><h1 class="text-lg font-semibold">${escape($t("dataSources.title"))}</h1> <p class="text-xs text-dim mt-0.5">${escape($t("dataSources.subtitle"))}</p></div> ${``} ${`${`<div class="text-xs text-dim animate-pulse">${escape($t("dataSources.loading"))}</div>`}`}</div>`;
});
export {
  Page as default
};
