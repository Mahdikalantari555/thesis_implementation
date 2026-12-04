import { c as create_ssr_component, v as validate_store, s as subscribe, e as escape, f as each, d as add_attribute, b as validate_component } from "../../../chunks/ssr.js";
import { M as MapView } from "../../../chunks/MapView.js";
import { T as TYPE_COLORS, t as typeKey, f as fmt } from "../../../chunks/api.js";
import { a as locale, t, m as msg, d as dynamicKey } from "../../../chunks/index2.js";
import { p as providerProvenance } from "../../../chunks/provider.js";
const Page = create_ssr_component(($$result, $$props, $$bindings, slots) => {
  let fieldAnomalies;
  let layerLabel;
  let mapLocale;
  let $locale, $$unsubscribe_locale;
  let $t, $$unsubscribe_t;
  let $providerProvenance, $$unsubscribe_providerProvenance;
  validate_store(locale, "locale");
  $$unsubscribe_locale = subscribe(locale, (value) => $locale = value);
  validate_store(t, "t");
  $$unsubscribe_t = subscribe(t, (value) => $t = value);
  validate_store(providerProvenance, "providerProvenance");
  $$unsubscribe_providerProvenance = subscribe(providerProvenance, (value) => $providerProvenance = value);
  const LAYERS = [
    { id: "rgb", key: "layers.rgb" },
    {
      id: "false_color",
      key: "layers.falseColor"
    },
    { id: "ndvi", key: "layers.ndvi" },
    { id: "ndmi", key: "layers.ndmi" },
    { id: "ndre", key: "layers.ndre" },
    { id: "lst", key: "layers.lstShort" },
    { id: "fmask", key: "layers.fmask" },
    { id: "vv", key: "layers.vv" },
    { id: "vh", key: "layers.vh" },
    { id: "vh_vv", key: "layers.vhVv" },
    { id: "s1_rgb", key: "layers.s1Rgb" },
    {
      id: "anomaly",
      key: "layers.anomalyShort"
    }
  ];
  const TYPES = [
    "spectral_anomaly",
    "ndvi_trend_deviation",
    "spatial_anomaly",
    "persistent_anomaly",
    "uncertain_observation"
  ];
  let scenes = [];
  let fieldsGeo = null;
  let anomaliesGeo = null;
  let date = "";
  let layer = "ndvi";
  let selectedField = null;
  let anomalies = [];
  let allAnomalies = [];
  let selectedAnomaly = null;
  let sceneBounds = null;
  let boundsNotice = "";
  let showCompare = false;
  {
    if ($locale) boundsNotice = msg("map.boundsUnavailable");
  }
  fieldAnomalies = anomalies.filter((a) => !selectedField);
  scenes.map((scene) => ({
    date: scene.date,
    regions: allAnomalies.filter((region) => region.date === scene.date)
  }));
  layerLabel = msg(LAYERS.find((l) => l.id === layer)?.key || "layers.ndvi");
  mapLocale = $locale === "fa" ? {
    "NavigationControl.ZoomIn": "بزرگ‌نمایی",
    "NavigationControl.ZoomOut": "کوچک‌نمایی",
    "ScaleControl.Meters": "متر",
    "ScaleControl.Kilometers": "کیلومتر"
  } : {
    "NavigationControl.ZoomIn": "Zoom in",
    "NavigationControl.ZoomOut": "Zoom out",
    "ScaleControl.Meters": "m",
    "ScaleControl.Kilometers": "km"
  };
  $$unsubscribe_locale();
  $$unsubscribe_t();
  $$unsubscribe_providerProvenance();
  return `<div class="h-[calc(100vh_-_7.5rem)] flex flex-col"><div class="flex-1 flex min-h-0"> <aside class="w-56 shrink-0 border-e border-border bg-panel/60 p-3 space-y-4 overflow-y-auto"><div><div class="label">${escape($t("workspace.acquisitionDate"))}</div> <select class="input w-full font-mono text-xs">${each(scenes, (s) => {
    return `<option${add_attribute("value", s.date, 0)}>${escape(s.date)}${escape(s.sensor ? ` [${s.sensor}]` : "")}${escape(s.quality?.flag && s.quality.flag !== "good" && s.quality.flag !== "clear" ? ` ⚠ ${s.quality.flag}` : "")} </option>`;
  })}</select></div> <div><div class="label">${escape($t("workspace.layers"))}</div> <div class="space-y-1">${each(LAYERS, (l) => {
    return `<label class="${"flex items-center gap-2 px-2 py-1.5 rounded text-xs cursor-pointer " + escape(
      layer === l.id ? "bg-accent/12 text-accent" : "text-dim hover:bg-panel2",
      true
    )}"><input type="radio" name="layer"${add_attribute("value", l.id, 0)} class="accent-accent"${l.id === layer ? add_attribute("checked", true, 1) : ""}> ${escape($t(l.key))} </label>`;
  })}</div></div> <div><div class="label">${escape($t("workspace.anomalyLegend"))}</div> <div class="space-y-1.5">${each(TYPES, (k) => {
    return `<div class="flex items-center gap-2 text-[11px] text-dim"><span class="w-3 h-3 rounded-sm border" style="${"background:" + escape(TYPE_COLORS[k], true) + "55; border-color:" + escape(TYPE_COLORS[k], true)}"></span> ${escape($t(dynamicKey(typeKey(k))))} </div>`;
  })}</div></div> <div class="border-t border-border pt-3 space-y-2"><div class="label">${escape($t("workspace.compare"))}</div> <label class="flex items-center gap-2 text-xs text-dim cursor-pointer"><input type="checkbox" class="accent-accent"${add_attribute("checked", showCompare, 1)}> ${escape($t("workspace.beforeAfter"))}</label> ${``}</div> <div class="border-t border-border pt-3"><div class="label">${escape($t("workspace.crossDateRegions"))}</div> <div class="text-[10px] text-dim mb-2">${escape($t("workspace.crossDateHint"))}</div> ${`<div class="text-[11px] text-dim animate-pulse">${escape($t("workspace.crossDateLoading"))}</div>`}</div> <div class="border-t border-border pt-3"><div class="label">${escape($t("workspace.regionsOnDate"))}</div> <div class="space-y-1">${fieldAnomalies.slice(0, 8).length ? each(fieldAnomalies.slice(0, 8), (a) => {
    return `<button class="${"w-full text-start px-2 py-1.5 rounded text-[11px] border transition-colors " + escape(
      selectedAnomaly?.id === a.id ? "border-accent bg-accent/10" : "border-border hover:border-dim/50",
      true
    )}"><span class="inline-block w-2 h-2 rounded-sm me-1.5" style="${"background:" + escape(TYPE_COLORS[a.anomaly_type], true)}"></span> <span class="font-mono">${escape(a.id)}</span> <span class="text-dim">· ${escape(a.field_id || "—")}</span> </button>`;
  }) : `<div class="text-[11px] text-dim">${escape($t("workspace.noRegionsDate"))}</div>`}</div></div></aside>  <div class="flex-1 relative min-w-0">${`${validate_component(MapView, "MapView").$$render(
    $$result,
    {
      date,
      layer,
      fieldsGeo,
      anomaliesGeo,
      sceneBounds,
      selectedField,
      mapLocale,
      baselineDate: ""
    },
    {},
    {}
  )}`} ${``} ${boundsNotice ? `<div class="absolute bottom-3 start-3 panel px-3 py-2 text-[11px] text-warn bg-bg/85 backdrop-blur max-w-xs">${escape(boundsNotice)}</div>` : ``}  <div class="absolute top-3 start-3 panel px-3 py-2 text-[11px] font-mono bg-bg/85 backdrop-blur" dir="ltr">${escape($t("workspace.statusLine", {
    date,
    layer: layerLabel,
    count: anomalies.length
  }))}</div>  ${``}</div>  <aside class="w-80 shrink-0 border-s border-border bg-panel/60 overflow-y-auto">${``} ${``} <div class="p-4 border-b border-border"><h3 class="font-semibold text-sm mb-1">${escape($t("workspace.pixelInspector"))}</h3> <p class="text-[11px] text-dim mb-2">${escape($t("workspace.clickAnywhere"))}</p> ${`${``}`}</div> <div class="p-4"><h3 class="font-semibold text-sm mb-2">${escape($t("workspace.sceneSummary"))}</h3> <div class="space-y-1.5 text-[11px]">${anomalies.slice(0, 6).length ? each(anomalies.slice(0, 6), (a) => {
    return `<div class="flex items-center justify-between bg-bg border border-border rounded px-2 py-1.5"><span class="flex items-center gap-1.5"><span class="w-2 h-2 rounded-sm" style="${"background:" + escape(TYPE_COLORS[a.anomaly_type], true)}"></span> <span class="font-mono">${escape(a.field_id || "—")}</span></span> <span class="text-dim font-mono">${escape(fmt(a.score, 3))}</span> </div>`;
  }) : `<div class="text-dim">${escape($t("workspace.noFlagged"))}</div>`}</div> <div class="text-[10px] text-dim mt-3 leading-relaxed border-t border-border pt-2">${$providerProvenance === "synthetic" ? `${escape($t("workspace.syntheticDataNote"))}` : `${$providerProvenance === "real" ? `${escape($t("workspace.realDataNote"))}` : `${escape($t("workspace.unknownDataNote"))}`}`} ${escape($t("workspace.unsupervisedNote"))}</div></div></aside></div></div>`;
});
export {
  Page as default
};
