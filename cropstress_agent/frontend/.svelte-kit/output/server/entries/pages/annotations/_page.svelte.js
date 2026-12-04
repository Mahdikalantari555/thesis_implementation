import { c as create_ssr_component, v as validate_store, s as subscribe, e as escape, d as add_attribute, f as each } from "../../../chunks/ssr.js";
import { a as api, L as LABEL_COLORS, l as labelKey, f as fmt, S as STATUS_COLORS, s as statusKey } from "../../../chunks/api.js";
import { t, d as dynamicKey, m as msg } from "../../../chunks/index2.js";
const Page = create_ssr_component(($$result, $$props, $$bindings, slots) => {
  let $t, $$unsubscribe_t;
  validate_store(t, "t");
  $$unsubscribe_t = subscribe(t, (value) => $t = value);
  let taxonomy = { labels: [], causes: [] };
  let fields = [];
  let rows = [];
  let count = 0;
  let filters = {
    label: "",
    status: "",
    entity_type: "",
    annotator: "",
    field_id: "",
    date_from: "",
    date_to: "",
    limit: 200
  };
  let expanded = {};
  let reviewFor = null;
  let review = {
    editor: "reviewer-1",
    comment: ""
  };
  let reviseFor = null;
  let revise = {
    editor: "expert-1",
    confidence: 0.7,
    comment: ""
  };
  function scopeText(a) {
    if (!a.date_start && !a.date_end) return msg("annotations.scopeFull");
    if (a.date_start === a.date_end) return a.date_start || "—";
    return `${a.date_start || "…"} → ${a.date_end || "…"}`;
  }
  function exportParams() {
    const p = {};
    for (const [k, v] of Object.entries(filters)) if (v !== "" && k !== "limit") p[k] = v;
    return p;
  }
  $$unsubscribe_t();
  return `<div class="p-4 space-y-3 max-w-[1400px] mx-auto"><div class="flex items-end justify-between gap-3 flex-wrap"><div><h1 class="text-lg font-semibold">${escape($t("annotations.title"))}</h1> <p class="text-xs text-dim mt-0.5">${escape($t("annotations.subtitle"))}</p></div> <div class="flex gap-2"><a class="btn-ghost text-xs"${add_attribute("href", api.annotationsCsvUrl(exportParams()), 0)}>⭳ CSV</a> <a class="btn-ghost text-xs"${add_attribute("href", api.annotationsGeoJsonUrl(exportParams()), 0)}>⭳ GeoJSON</a></div></div> ${``} ${``}  <div class="panel p-2.5 flex flex-wrap gap-2 items-center"><select class="input text-xs py-1.5"><option value="">${escape($t("annotations.allLabels"))}</option>${each(taxonomy.labels, (l) => {
    return `<option${add_attribute("value", l, 0)}>${escape($t(dynamicKey(labelKey(l))))}</option>`;
  })}</select> <select class="input text-xs py-1.5"><option value="">${escape($t("annotations.allStatuses"))}</option>${each(["draft", "submitted", "reviewed", "revoked"], (st) => {
    return `<option${add_attribute("value", st, 0)}>${escape($t(dynamicKey(statusKey(st))))}</option>`;
  })}</select> <select class="input text-xs py-1.5"><option value="">${escape($t("annotations.pixelField"))}</option><option value="pixel">${escape($t("annotations.pixel"))}</option><option value="field">${escape($t("annotations.field"))}</option></select> <select class="input text-xs py-1.5"><option value="">${escape($t("annotations.allFields"))}</option>${each(fields, (f) => {
    return `<option${add_attribute("value", f.id, 0)}>${escape(f.id)}</option>`;
  })}</select> <input class="input text-xs py-1.5 w-32"${add_attribute("placeholder", $t("annotations.annotator"), 0)}${add_attribute("value", filters.annotator, 0)}> <label class="text-[11px] text-dim flex items-center gap-1">${escape($t("annotations.scopeFrom"))} <input type="date" class="input text-xs py-1"${add_attribute("value", filters.date_from, 0)}></label> <label class="text-[11px] text-dim flex items-center gap-1">${escape($t("annotations.to"))} <input type="date" class="input text-xs py-1"${add_attribute("value", filters.date_to, 0)}></label> <span class="text-[11px] text-dim ms-auto">${escape($t("annotations.count", { count }))}${escape("")}</span></div>  <div class="panel overflow-x-auto"><table class="w-full text-[11px]"><thead><tr class="text-dim text-start border-b border-border font-mono"><th class="p-2">${escape($t("annotations.label"))}</th><th class="p-2">${escape($t("annotations.entity"))}</th><th class="p-2">${escape($t("annotations.scope"))}</th> <th class="p-2">${escape($t("annotations.cause"))}</th><th class="p-2">${escape($t("annotations.conf"))}</th><th class="p-2">${escape($t("annotations.status"))}</th> <th class="p-2">${escape($t("annotations.annotator"))}</th><th class="p-2">${escape($t("annotations.updated"))}</th><th class="p-2">${escape($t("annotations.rev"))}</th> <th class="p-2">${escape($t("common.actions"))}</th></tr></thead> <tbody class="font-mono">${rows.length ? each(rows, (a) => {
    return `<tr class="border-b border-border/50 align-top"><td class="p-2"><span class="chip" style="${"background:" + escape(LABEL_COLORS[a.label] || "#475569", true) + "22; color:" + escape(LABEL_COLORS[a.label] || "#94a3b8", true) + "; border-color:" + escape(LABEL_COLORS[a.label] || "#475569", true) + "55"}">${escape($t(dynamicKey(labelKey(a.label))))}</span> ${a.observed_status || a.agronomic_interpretation || a.blind_review ? `<div class="text-[10px] text-dim mt-1 space-y-0.5">${a.observed_status ? `<div>${escape($t("annotations.observedStatus"))}: ${escape(a.observed_status.replace(/_/g, " "))}</div>` : ``} ${a.agronomic_interpretation ? `<div>${escape($t("annotations.agronomicInterp"))}: ${escape(a.agronomic_interpretation.replace(/_/g, " "))}</div>` : ``} ${a.evidence_source ? `<div>${escape($t("annotations.evidenceSource"))}: ${escape(a.evidence_source.replace(/_/g, " "))}</div>` : ``} ${a.blind_review ? `<span class="chip border border-accent/40 text-accent text-[9px]">${escape($t("annotations.blindReview"))}</span>` : ``} </div>` : ``}</td> <td class="p-2">${escape(a.entity_type === "field" ? $t("annotations.field") : $t("annotations.pixel"))}${a.field_id ? ` · ${escape(a.field_id)}` : ``} ${a.pixel_row != null ? `<br>${escape($t("annotations.px", { row: a.pixel_row, col: a.pixel_col }))}` : ``} ${a.lon != null ? `<br><span class="text-dim">${escape(a.lon.toFixed(4))}, ${escape(a.lat.toFixed(4))}</span>` : ``}</td> <td class="p-2">${escape(scopeText(a))}</td> <td class="p-2">${escape(a.cause ? a.cause.replace(/_/g, " ") : "—")}</td> <td class="p-2">${escape(fmt(a.confidence, 2))}</td> <td class="p-2" style="${"color:" + escape(STATUS_COLORS[a.status] || "#94a3b8", true)}">● ${escape($t(dynamicKey(statusKey(a.status))))}</td> <td class="p-2">${escape(a.annotator)}</td> <td class="p-2 text-dim">${escape((a.updated_at || "").slice(0, 16).replace("T", " "))}</td> <td class="p-2">${escape(a.current_revision)}</td> <td class="p-2 whitespace-nowrap"><button class="btn-ghost !px-2 !py-0.5 text-[10px]">${escape($t("annotations.history"))}</button> <button class="btn-ghost !px-2 !py-0.5 text-[10px]">${escape($t("annotations.revise"))}</button> <button class="btn-ghost !px-2 !py-0.5 text-[10px]">${escape($t("annotations.review"))}</button> </td></tr> ${a.notes ? `<tr class="border-b border-border/50"><td colspan="10" class="px-2 pb-1.5 text-dim">“${escape(a.notes)}”</td></tr>` : ``} ${expanded[a.id] ? `<tr class="border-b border-border/50"><td colspan="10" class="p-2 bg-bg/60"><div class="text-[10px] uppercase tracking-wider text-dim mb-1">${escape($t("annotations.revisionHistory"))}</div> ${each(expanded[a.id].revisions || [], (rev) => {
      return `<div class="text-[10px] text-dim py-0.5 border-t border-border/40 first:border-0">${escape($t("annotations.revisionLine", {
        revision: rev.revision,
        date: rev.created_at?.slice(0, 19).replace("T", " "),
        editor: rev.editor
      }))}
                    · ${escape($t("annotations.labelInline"))} <span class="text-txt">${escape(rev.payload?.label)}</span> ${rev.payload?.cause ? `· ${escape($t("annotations.causeInline", { cause: rev.payload.cause }))}` : ``} ${rev.payload?.confidence != null ? `· ${escape($t("annotations.confInline", { value: rev.payload.confidence }))}` : ``}
                    · ${escape($t("annotations.statusInline", { status: rev.payload?.status ?? "—" }))} ${rev.comment ? `· «${escape(rev.comment)}»` : ``} </div>`;
    })} <div class="text-[10px] text-dim mt-1">${escape($t("annotations.datasetFeatures", {
      dataset: expanded[a.id].dataset_version,
      features: expanded[a.id].feature_version
    }))} ${expanded[a.id].reviewer ? `· ${escape($t("annotations.reviewer", { name: expanded[a.id].reviewer }))}` : ``} </div></td> </tr>` : ``} ${reviewFor === a.id ? `<tr class="border-b border-border/50"><td colspan="10" class="p-2 bg-bg/60"><div class="flex flex-wrap gap-2 items-center"><select class="input text-xs py-1">${each(["draft", "submitted", "reviewed", "revoked"], (st) => {
      return `<option${add_attribute("value", st, 0)}>${escape($t(dynamicKey(statusKey(st))))}</option>`;
    })}</select> <input class="input text-xs py-1 w-32"${add_attribute("placeholder", $t("annotations.reviewerId"), 0)}${add_attribute("value", review.editor, 0)}> <input class="input text-xs py-1 flex-1 min-w-[160px]"${add_attribute("placeholder", $t("annotations.reviewComment"), 0)}${add_attribute("value", review.comment, 0)}> <button class="btn-primary text-xs">${escape($t("annotations.saveStatus"))}</button> <button class="btn-ghost text-xs">${escape($t("common.cancel"))}</button> </div></td> </tr>` : ``} ${reviseFor === a.id ? `<tr class="border-b border-border/50"><td colspan="10" class="p-2 bg-bg/60"><div class="flex flex-wrap gap-2 items-center"><select class="input text-xs py-1">${each(taxonomy.labels, (l) => {
      return `<option${add_attribute("value", l, 0)}>${escape($t(dynamicKey(labelKey(l))))}</option>`;
    })}</select> <select class="input text-xs py-1"><option value="">${escape($t("annotations.causeOptional"))}</option>${each(taxonomy.causes, (c) => {
      return `<option${add_attribute("value", c, 0)}>${escape(c.replace(/_/g, " "))}</option>`;
    })}</select> <label class="text-[11px] text-dim">${escape($t("annotations.conf"))} <input type="number" min="0" max="1" step="0.05" class="input w-16 text-xs py-1 ms-1"${add_attribute("value", revise.confidence, 0)}></label> <input class="input text-xs py-1 w-28"${add_attribute("placeholder", $t("annotations.editorId"), 0)}${add_attribute("value", revise.editor, 0)}> <input class="input text-xs py-1 flex-1 min-w-[140px]"${add_attribute("placeholder", $t("annotations.revisionComment"), 0)}${add_attribute("value", revise.comment, 0)}> <button class="btn-primary text-xs">${escape($t("annotations.appendRevision"))}</button> <button class="btn-ghost text-xs">${escape($t("common.cancel"))}</button></div> <textarea class="input text-xs w-full mt-2" rows="1.5"${add_attribute("placeholder", $t("annotations.notesOptional"), 0)}>${escape("")}</textarea></td> </tr>` : ``}`;
  }) : `<tr><td colspan="10" class="p-4 text-center text-dim text-xs">${escape($t("annotations.noMatches"))} </td></tr>`}</tbody></table></div> <div class="text-[11px] text-dim">${escape($t("annotations.statusFlow"))}</div></div>`;
});
export {
  Page as default
};
