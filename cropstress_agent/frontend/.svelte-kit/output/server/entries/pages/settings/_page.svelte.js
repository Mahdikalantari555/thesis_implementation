import { c as create_ssr_component, v as validate_store, s as subscribe, e as escape, d as add_attribute } from "../../../chunks/ssr.js";
import "../../../chunks/provider.js";
import { t, a as locale } from "../../../chunks/index2.js";
const Page = create_ssr_component(($$result, $$props, $$bindings, slots) => {
  let $t, $$unsubscribe_t;
  let $locale, $$unsubscribe_locale;
  validate_store(t, "t");
  $$unsubscribe_t = subscribe(t, (value) => $t = value);
  validate_store(locale, "locale");
  $$unsubscribe_locale = subscribe(locale, (value) => $locale = value);
  $$unsubscribe_t();
  $$unsubscribe_locale();
  return `<div class="p-4 md:p-6 max-w-3xl mx-auto space-y-4"><div><h1 class="text-xl font-semibold tracking-tight">${escape($t("settings.title"))}</h1> <p class="text-sm text-dim mt-1">${escape($t("settings.subtitle"))}</p></div> ${``} ${``} <div class="panel p-4 space-y-2"><h2 class="text-sm font-medium">${escape($t("settings.language"))}</h2> <div class="flex items-center gap-2"><label class="label !mb-0" for="settings-locale">${escape($t("locale.label"))}</label> <select id="settings-locale" class="input text-xs py-1"${add_attribute("value", $locale, 0)}><option value="en">${escape($t("locale.en"))}</option><option value="fa">${escape($t("locale.fa"))}</option></select></div> <p class="text-[11px] text-dim">${escape($t("settings.languageNote"))}</p></div> ${`<div class="panel p-6 text-sm text-dim animate-pulse">${escape($t("settings.loading"))}</div>`}</div>`;
});
export {
  Page as default
};
