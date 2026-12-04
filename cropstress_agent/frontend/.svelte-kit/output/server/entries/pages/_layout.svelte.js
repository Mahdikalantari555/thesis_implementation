import { c as create_ssr_component, v as validate_store, s as subscribe, e as escape, d as add_attribute, f as each } from "../../chunks/ssr.js";
import { p as page } from "../../chunks/stores.js";
import { l as localeInfo, t, a as locale } from "../../chunks/index2.js";
import { p as providerProvenance, h as health } from "../../chunks/provider.js";
const Layout = create_ssr_component(($$result, $$props, $$bindings, slots) => {
  let synthetic;
  let $providerProvenance, $$unsubscribe_providerProvenance;
  let $$unsubscribe_localeInfo;
  let $t, $$unsubscribe_t;
  let $health, $$unsubscribe_health;
  let $locale, $$unsubscribe_locale;
  let $page, $$unsubscribe_page;
  validate_store(providerProvenance, "providerProvenance");
  $$unsubscribe_providerProvenance = subscribe(providerProvenance, (value) => $providerProvenance = value);
  validate_store(localeInfo, "localeInfo");
  $$unsubscribe_localeInfo = subscribe(localeInfo, (value) => value);
  validate_store(t, "t");
  $$unsubscribe_t = subscribe(t, (value) => $t = value);
  validate_store(health, "health");
  $$unsubscribe_health = subscribe(health, (value) => $health = value);
  validate_store(locale, "locale");
  $$unsubscribe_locale = subscribe(locale, (value) => $locale = value);
  validate_store(page, "page");
  $$unsubscribe_page = subscribe(page, (value) => $page = value);
  const nav = [
    {
      href: "/",
      key: "nav.overview",
      icon: "◈"
    },
    {
      href: "/map",
      key: "nav.map",
      icon: "⊞"
    },
    {
      href: "/expert",
      key: "nav.expert",
      icon: "◎",
      primary: true
    },
    {
      href: "/workspace",
      key: "nav.workspace",
      icon: "⬡"
    },
    {
      href: "/annotations",
      key: "nav.annotations",
      icon: "✎"
    },
    {
      href: "/history",
      key: "nav.history",
      icon: "☰"
    },
    {
      href: "/data-sources",
      key: "nav.dataSources",
      icon: "⛁"
    },
    {
      href: "/validation",
      key: "nav.validation",
      icon: "✓"
    }
  ];
  const secondaryNav = [
    {
      href: "/console",
      key: "nav.console",
      icon: "❯"
    },
    {
      href: "/memory",
      key: "nav.memory",
      icon: "▦"
    },
    {
      href: "/settings",
      key: "nav.settings",
      icon: "⚙"
    }
  ];
  synthetic = $providerProvenance === "synthetic" ? true : $providerProvenance === "real" ? false : void 0;
  $$unsubscribe_providerProvenance();
  $$unsubscribe_localeInfo();
  $$unsubscribe_t();
  $$unsubscribe_health();
  $$unsubscribe_locale();
  $$unsubscribe_page();
  return `<div class="min-h-screen flex flex-col"> <header class="sticky top-0 z-40 border-b border-border bg-bg/95 backdrop-blur"><div class="flex items-center justify-between gap-4 px-4 h-14"><div class="flex items-center gap-3 min-w-0"><span class="text-xl" aria-hidden="true" data-svelte-h="svelte-g2zqin">🌿</span> <div class="min-w-0"><div class="font-semibold tracking-tight leading-none truncate">${escape($t("app.name"))}</div> <div class="text-[10px] uppercase tracking-[0.18em] text-dim leading-none mt-1 truncate">${escape($t("app.tagline"))}</div></div> ${$providerProvenance === "unconfigured" ? `<span class="chip bg-panel2 text-dim border border-border ms-2">${escape($t("provenance.unconfiguredBadge"))}</span>` : `${synthetic === true ? `<span class="chip bg-warn/10 text-warn border border-warn/30 ms-2">${escape($t("provenance.syntheticBadge"))}</span>` : `${synthetic === false ? `<span class="chip bg-accent/10 text-accent border border-accent/30 ms-2">${escape($t("provenance.realBadge"))}</span>` : ``}`}`}</div> <div class="flex items-center gap-3 text-xs text-dim font-mono">${$health ? `<span class="hidden lg:flex items-center gap-1.5"><span class="${"inline-block w-2 h-2 rounded-full " + escape(
    $health.status === "ok" ? "bg-accent" : $health.status === "unconfigured" ? "bg-dim" : "bg-warn",
    true
  )}"></span> ${escape($health.status === "ok" || $health.status === "unconfigured" ? $t("health.ok") : $t("health.offline"))}</span> <span class="hidden xl:inline">${escape($t("health.provider", { name: $health.provider?.name || "—" }))}</span> ${$health.qa_filter_mode ? `<span class="hidden xl:inline">${escape($health.qa_filter_mode)}</span>` : ``} <span class="hidden xl:inline">${escape($health.llm?.configured ? $t("health.llm", { model: $health.llm.model || "—" }) : $t("health.llmOffline"))}</span> <span class="hidden 2xl:inline">${escape($t("health.vision", {
    state: $health.vision_enabled ? $t("health.visionOn") : $t("health.visionFallback")
  }))}</span>` : ``} <label class="flex items-center gap-1.5"><span class="sr-only">${escape($t("locale.label"))}</span> <select class="bg-bg border border-border rounded px-1.5 py-1 text-[11px] text-txt"${add_attribute("aria-label", $t("locale.switchTo"), 0)}${add_attribute("title", $t("locale.switchTo"), 0)}${add_attribute("value", $locale, 0)}><option value="en">${escape($t("locale.en"))}</option><option value="fa">${escape($t("locale.fa"))}</option></select></label></div></div> <nav class="flex items-center gap-1 px-3 pb-2 overflow-x-auto"${add_attribute("aria-label", $t("app.name"), 0)}>${each(nav, (n) => {
    return `<a${add_attribute("href", n.href, 0)} class="${"flex items-center gap-2 px-3 py-1.5 rounded-md text-sm whitespace-nowrap transition-colors " + escape(
      $page.url.pathname === n.href ? "bg-accent/15 text-accent border border-accent/40" : "text-dim hover:text-txt hover:bg-panel border border-transparent",
      true
    ) + " " + escape(n.primary ? "font-semibold" : "", true)}"><span class="text-xs opacity-70" aria-hidden="true">${escape(n.icon)}</span> ${escape($t(n.key))} </a>`;
  })} <span class="flex-1"></span> ${each(secondaryNav, (n) => {
    return `<a${add_attribute("href", n.href, 0)} class="${"flex items-center gap-1.5 px-2.5 py-1.5 rounded-md text-xs whitespace-nowrap transition-colors " + escape(
      $page.url.pathname === n.href ? "bg-panel text-txt border border-border" : "text-dim hover:text-txt hover:bg-panel border border-transparent",
      true
    )}"><span class="text-[10px] opacity-70" aria-hidden="true">${escape(n.icon)}</span> ${escape($t(n.key))} </a>`;
  })}</nav></header> <main class="flex-1">${slots.default ? slots.default({}) : ``}</main> <footer class="border-t border-border px-4 py-2.5 text-[11px] text-dim flex flex-wrap gap-x-6 gap-y-1 justify-between">${$providerProvenance === "unconfigured" ? `<span>${escape($t("provenance.unconfiguredFooter"))}</span>` : `${synthetic === true ? `<span>${escape($t("provenance.syntheticPrefix"))} <span class="text-warn">${escape($t("provenance.syntheticEmphasis"))}</span> ${escape($t("provenance.syntheticSuffix"))}</span>` : `${synthetic === false ? `<span>${escape($t("provenance.realPrefix"))} <span class="text-accent">${escape($t("provenance.realEmphasis"))}</span>${escape($t("provenance.realSuffix"))}</span>` : `<span>${escape($t("provenance.unknown"))}</span>`}`}`} <span class="font-mono">${escape($t("provenance.localFirst"))}</span></footer></div>`;
});
export {
  Layout as default
};
