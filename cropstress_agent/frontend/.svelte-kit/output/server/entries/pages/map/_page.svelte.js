import { c as create_ssr_component, v as validate_store, s as subscribe, e as escape, d as add_attribute, f as each, b as validate_component } from "../../../chunks/ssr.js";
import { M as MapView } from "../../../chunks/MapView.js";
import { a as locale, t, m as msg } from "../../../chunks/index2.js";
const Page = create_ssr_component(($$result, $$props, $$bindings, slots) => {
  let mapLocale;
  let $locale, $$unsubscribe_locale;
  let $t, $$unsubscribe_t;
  validate_store(locale, "locale");
  $$unsubscribe_locale = subscribe(locale, (value) => $locale = value);
  validate_store(t, "t");
  $$unsubscribe_t = subscribe(t, (value) => $t = value);
  const LAYERS = [
    { id: "rgb", key: "layers.rgb" },
    {
      id: "false_color",
      key: "layers.falseColor"
    },
    { id: "ndvi", key: "layers.ndvi" },
    { id: "savi", key: "layers.savi" },
    { id: "ndmi", key: "layers.ndmi" },
    { id: "ndwi", key: "layers.ndwi" },
    { id: "ndre", key: "layers.ndre" },
    { id: "lst", key: "layers.lst" },
    { id: "fmask", key: "layers.fmask" },
    { id: "vv", key: "layers.vv" },
    { id: "vh", key: "layers.vh" },
    { id: "vh_vv", key: "layers.vhVv" },
    { id: "s1_rgb", key: "layers.s1Rgb" },
    { id: "anomaly", key: "layers.anomaly" }
  ];
  const QA_MODES = ["flags_only", "strict_cloud", "spatial_outlier_cloud"];
  let scenes = [];
  let fieldsGeo = null;
  let anomaliesGeo = null;
  let date = "";
  let layer = "ndvi";
  let qaMode = "flags_only";
  let selectedField = null;
  let sceneBounds = null;
  let boundsNotice = "";
  {
    if ($locale) boundsNotice = msg("map.boundsUnavailable");
  }
  mapLocale = $locale === "fa" ? {
    "NavigationControl.ZoomIn": "بزرگ‌نمایی",
    "NavigationControl.ZoomOut": "کوچک‌نمایی",
    "NavigationControl.ResetBearing": "بازنشانی جهت",
    "ScaleControl.Meters": "متر",
    "ScaleControl.Kilometers": "کیلومتر",
    "AttributionControl.ToggleAttribution": "نمایش یا پنهان‌کردن ارجاع",
    "Map.Title": "نقشهٔ تعاملی CropStress"
  } : {
    "NavigationControl.ZoomIn": "Zoom in",
    "NavigationControl.ZoomOut": "Zoom out",
    "NavigationControl.ResetBearing": "Reset bearing",
    "ScaleControl.Meters": "m",
    "ScaleControl.Kilometers": "km",
    "AttributionControl.ToggleAttribution": "Toggle attribution",
    "Map.Title": "CropStress interactive map"
  };
  $$unsubscribe_locale();
  $$unsubscribe_t();
  return `<div class="min-h-[calc(100vh_-_7.5rem)] lg:h-[calc(100vh_-_7.5rem)] flex flex-col"><div class="flex items-center gap-3 px-3 py-2 border-b border-border flex-wrap"><label class="flex items-center gap-1.5"><span class="sr-only">${escape($t("map.layersLabel"))}</span> <select class="input text-xs py-1.5"${add_attribute("aria-label", $t("map.layersLabel"), 0)}>${each(LAYERS, (l) => {
    return `<option${add_attribute("value", l.id, 0)}>${escape($t(l.key))}</option>`;
  })}</select></label> <label class="flex items-center gap-1.5"><span class="sr-only">${escape($t("workspace.acquisitionDate"))}</span> <select class="input text-xs py-1.5 font-mono"${add_attribute("aria-label", $t("workspace.acquisitionDate"), 0)}>${each(scenes, (s) => {
    return `<option${add_attribute("value", s.date, 0)}>${escape(s.date)}${escape(s.sensor ? ` [${s.sensor}]` : "")}${escape(s.quality?.flag && s.quality.flag !== "good" && s.quality.flag !== "clear" ? ` ⚠ ${s.quality.flag}` : "")} </option>`;
  })}</select></label> <label class="flex items-center gap-1.5"><span class="text-[11px] text-dim">${escape($t("map.qaModeLabel"))}</span> <select class="input text-xs py-1.5 font-mono"${add_attribute("aria-label", $t("map.qaModeLabel"), 0)}>${each(QA_MODES, (qm) => {
    return `<option${add_attribute("value", qm, 0)}>${escape($t(`qaModes.${qm}`))}</option>`;
  })}</select></label> <span class="text-[11px] text-dim">${escape($t("map.clickHint"))} <a class="text-accent" href="/expert">${escape($t("map.expertLink"))}</a></span> ${``} ${``}</div> ${``} <div class="flex-1 flex flex-col lg:flex-row min-h-0"> <div class="relative p-2 min-w-0 flex-1 min-h-[340px] lg:min-h-0">${validate_component(MapView, "MapView").$$render(
    $$result,
    {
      date,
      layer,
      qaMode,
      fieldsGeo,
      anomaliesGeo,
      sceneBounds,
      mapLocale,
      selectedField
    },
    {},
    {}
  )}</div> <aside class="w-full lg:w-[320px] shrink-0 overflow-y-auto p-3 border-t lg:border-t-0 lg:border-s border-border space-y-2">${boundsNotice ? `<div class="panel p-2 text-[11px] text-warn">${escape(boundsNotice)}</div>` : ``} ${``} ${``} ${``} ${`${`<div class="panel p-2.5 text-[11px] text-dim">${escape($t("map.clickPrompt"))}</div>`}`}</aside></div></div>`;
});
export {
  Page as default
};
