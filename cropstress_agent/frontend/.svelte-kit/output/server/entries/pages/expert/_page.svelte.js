import { c as create_ssr_component, v as validate_store, s as subscribe, e as escape, f as each, d as add_attribute, b as validate_component } from "../../../chunks/ssr.js";
import { p as page } from "../../../chunks/stores.js";
import { M as MapView } from "../../../chunks/MapView.js";
import { f as fmt } from "../../../chunks/api.js";
import { a as locale, t, m as msg } from "../../../chunks/index2.js";
const Page = create_ssr_component(($$result, $$props, $$bindings, slots) => {
  let wx;
  let mapLocale;
  let $locale, $$unsubscribe_locale;
  let $$unsubscribe_page;
  let $t, $$unsubscribe_t;
  validate_store(locale, "locale");
  $$unsubscribe_locale = subscribe(locale, (value) => $locale = value);
  validate_store(page, "page");
  $$unsubscribe_page = subscribe(page, (value) => value);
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
  const QA_MODES = ["flags_only", "strict_cloud", "spatial_outlier_cloud"];
  const WX_VARS = [
    "temperature_2m_mean",
    "precipitation_sum",
    "relative_humidity_2m_mean",
    "vpd_kpa",
    "et0_fao_evapotranspiration",
    "wind_speed_10m_max"
  ];
  let scenes = [];
  let fieldsGeo = null;
  let date = "";
  let layer = "ndvi";
  let qaMode = "flags_only";
  let blind = false;
  let sceneBounds = null;
  let boundsNotice = "";
  let selectedField = null;
  let hist = null;
  let wxWindow = "7";
  let includeWeather = true;
  let includeDetection = true;
  function cloudPercent(scene) {
    const fraction = scene?.quality?.cloud_fraction;
    return fraction == null || !Number.isFinite(Number(fraction)) ? msg("expert.crossDateGap") : `${fmt(Number(fraction) * 100, 1)}%`;
  }
  wx = hist?.weather;
  wx?.available ? Object.entries(wx.aggregates_by_date || {}).map(([d, agg]) => ({
    date: d,
    cells: WX_VARS.map((v) => agg?.windows?.[wxWindow]?.aggregates?.[v] || null)
  })) : [];
  {
    if ($locale) boundsNotice = msg("map.boundsUnavailable");
  }
  msg("expert.pixelWord");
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
  $$unsubscribe_page();
  $$unsubscribe_t();
  return `<div class="h-[calc(100vh_-_7.5rem)] flex flex-col"> <div class="flex items-center gap-3 px-3 py-2 border-b border-border flex-wrap"><div class="flex rounded-md overflow-hidden border border-border"><button class="${"px-3 py-1.5 text-xs " + escape(
    "bg-accent/20 text-accent",
    true
  )}">${escape($t("expert.pixelMode"))}</button> <button class="${"px-3 py-1.5 text-xs " + escape(
    "bg-panel text-dim",
    true
  )}">${escape($t("expert.fieldMode"))}</button></div> <select class="input text-xs py-1.5">${each(LAYERS, (l) => {
    return `<option${add_attribute("value", l.id, 0)}>${escape($t(l.key))}</option>`;
  })}</select> <select class="input text-xs py-1.5 font-mono">${each(scenes, (s) => {
    return `<option${add_attribute("value", s.date, 0)}>${escape(s.date)}${escape(s.sensor ? ` [${s.sensor}]` : "")}</option>`;
  })}</select> <select class="input text-xs py-1.5 font-mono"${add_attribute("aria-label", $t("expert.qaModeLabel"), 0)}>${each(QA_MODES, (qm) => {
    return `<option${add_attribute("value", qm, 0)}>${escape($t(`qaModes.${qm}`))}</option>`;
  })}</select> <label class="${"text-xs flex items-center gap-1 " + escape("text-dim", true)}"><input type="checkbox"${add_attribute("checked", blind, 1)}> ${escape($t("expert.blindMode"))}</label> <label class="text-xs text-dim flex items-center gap-1"><input type="checkbox"${add_attribute("checked", includeWeather, 1)}> ${escape($t("expert.weather"))}</label> ${`<label class="text-xs text-dim flex items-center gap-1"><input type="checkbox"${add_attribute("checked", includeDetection, 1)}> ${escape($t("expert.detectionEvidence"))}</label>`} <span class="text-[11px] text-dim">${escape(
    $t("expert.pixelHint")
  )}</span></div> ${``} <div class="flex-1 flex min-h-0"> <div class="w-[46%] min-w-[340px] relative p-2">${validate_component(MapView, "MapView").$$render(
    $$result,
    {
      date,
      layer,
      qaMode,
      fieldsGeo,
      sceneBounds,
      mapLocale,
      selectedField
    },
    {},
    {}
  )} ${boundsNotice ? `<div class="absolute top-3 start-3 chip bg-bg/90 border border-warn/40 text-warn text-[10px]">${escape($t("map.boundsUnavailable"))}</div>` : ``} ${``}</div>  <div class="flex-1 overflow-y-auto p-3 space-y-3 min-w-0">${``} ${``} <section class="panel p-3" aria-labelledby="cross-date-review-title"><div class="flex items-start justify-between gap-3 flex-wrap"><div><h2 id="cross-date-review-title" class="font-semibold text-sm">${escape($t("expert.crossDateTitle"))}</h2> <p class="text-[11px] text-dim mt-1">${escape($t("expert.crossDateGuidance"))}</p></div> ${`<span class="text-[11px] text-dim animate-pulse">${escape($t("expert.crossDateLoading"))}</span>`}</div> <div class="overflow-x-auto mt-3"><table class="w-full text-[11px] text-start"><thead class="text-dim border-b border-border"><tr><th class="text-start py-1 pe-3">${escape($t("expert.date"))}</th> <th class="text-start py-1 pe-3">${escape($t("expert.crossDateQa"))}</th> <th class="text-start py-1 pe-3">${escape($t("expert.crossDateCloud"))}</th> ${`<th class="text-start py-1">${escape($t("expert.crossDateRegions"))}</th>`}</tr></thead> <tbody>${scenes.length ? each(scenes, (s) => {
    return `<tr class="border-b border-border/60 last:border-0"><td class="py-1.5 pe-3"><button class="font-mono text-accent hover:underline"${add_attribute("aria-label", $t("expert.crossDateSelect", { date: s.date }), 0)}>${escape(s.date)}</button> ${s.sensor ? `<span class="text-[10px] text-dim ms-1 font-mono">${escape(s.sensor)}</span>` : ``}</td> <td class="py-1.5 pe-3 font-mono">${escape(s.quality?.flag || "—")}</td> <td class="py-1.5 pe-3 font-mono">${escape(cloudPercent(s))}</td> ${`<td class="py-1.5 font-mono">${escape($t("expert.crossDateGap"))} </td>`} </tr>`;
  }) : `<tr><td${add_attribute("colspan", 4, 0)} class="py-2 text-dim">${escape($t("expert.crossDateGap"))}</td></tr>`}</tbody></table></div></section> ${``} ${`<div class="panel p-4 text-sm text-dim"><div class="font-semibold text-txt mb-1">${escape($t("expert.title"))}</div> ${escape($t("expert.intro"))}</div>`}</div></div></div>`;
});
export {
  Page as default
};
