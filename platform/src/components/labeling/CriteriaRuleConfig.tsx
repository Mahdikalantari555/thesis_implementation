// CriteriaRuleConfig — Configurable, version-controlled labeling rule presets
import { useState } from "react";
import {
  CRITERIA_RULES,
  type CriteriaRule,
} from "../../utils/labelingTypes";
import { useT } from "../../i18n";
import { Sliders, FileCheck } from "lucide-react";

interface CriteriaRuleConfigProps {
  activeRule: CriteriaRule;
  onSelectRule: (rule: CriteriaRule) => void;
  customThresholds: CriteriaRule["thresholds"];
  onUpdateCustomThresholds: (thresholds: CriteriaRule["thresholds"]) => void;
}

export default function CriteriaRuleConfig({
  activeRule,
  onSelectRule,
  customThresholds,
  onUpdateCustomThresholds,
}: CriteriaRuleConfigProps) {
  const t = useT();
  const [expanded, setExpanded] = useState(false);

  return (
    <div className="border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 rounded-xl overflow-hidden shadow-sm text-[12px]">
      <div className="flex items-center justify-between px-3 py-2 border-b border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-800/60">
        <div className="flex items-center gap-1.5 font-medium text-slate-800 dark:text-slate-200">
          <Sliders size={13} className="text-teal-600 dark:text-teal-400" />
          <span>{t("labeling.criteria.title")}</span>
        </div>
        <button
          type="button"
          onClick={() => setExpanded(v => !v)}
          className="text-[11px] text-teal-700 dark:text-teal-400 hover:underline"
        >
          {expanded ? t("ui.collapse") : t("ui.expand")}
        </button>
      </div>

      <div className="p-3 space-y-2.5">
        {/* Preset Selector */}
        <div>
          <label className="block text-[11px] font-medium text-slate-700 dark:text-slate-300 mb-1">
            {t("labeling.criteria.presetSelect")}
          </label>
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-1.5">
            {CRITERIA_RULES.map(rule => {
              const isSelected = activeRule.id === rule.id;
              return (
                <button
                  key={rule.id}
                  type="button"
                  onClick={() => onSelectRule(rule)}
                  className={`text-start p-2 rounded-lg border text-[11px] transition-colors ${
                    isSelected
                      ? "border-teal-600 bg-teal-50 dark:bg-teal-950/40 text-teal-900 dark:text-teal-200 font-medium"
                      : "border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-800/40 text-slate-600 dark:text-slate-400 hover:bg-slate-50"
                  }`}
                >
                  <div className="flex items-center justify-between gap-1">
                    <span className="font-semibold">{t(rule.nameKey)}</span>
                    <span className="text-[10px] font-mono text-slate-400">v{rule.version}</span>
                  </div>
                  <div className="text-[10px] text-slate-500 mt-0.5 line-clamp-2">
                    {t(rule.descriptionKey)}
                  </div>
                </button>
              );
            })}
          </div>
        </div>

        {/* Thresholds Display / Custom Controls */}
        <div className="pt-2 border-t border-slate-100 dark:border-slate-800">
          <div className="text-[11px] text-slate-500 mb-2 flex items-center justify-between">
            <span>{t("labeling.criteria.activeThresholds")}:</span>
            <span className="font-mono text-[10px] text-teal-700 dark:text-teal-400 font-semibold">
              {activeRule.id} (v{activeRule.version})
            </span>
          </div>

          <div className="grid grid-cols-2 gap-2 text-[11px]">
            {/* NDVI Drop */}
            <div className="p-2 border border-slate-100 dark:border-slate-800 bg-slate-50/50 dark:bg-slate-800/30 rounded-lg">
              <div className="text-slate-500 text-[10px]">{t("labeling.criteria.ndviDrop")}</div>
              {activeRule.id === "rule_v1.0_custom" ? (
                <input
                  type="number"
                  step="0.01"
                  min="-0.50"
                  max="0.00"
                  value={customThresholds.ndviDropVsBaseline}
                  onChange={e =>
                    onUpdateCustomThresholds({
                      ...customThresholds,
                      ndviDropVsBaseline: parseFloat(e.target.value) || -0.12,
                    })
                  }
                  className="w-full mt-1 px-1.5 py-0.5 text-[11px] font-mono border rounded bg-white dark:bg-slate-900"
                />
              ) : (
                <div className="font-mono font-semibold text-rose-600 dark:text-rose-400 mt-0.5">
                  ≤ {activeRule.thresholds.ndviDropVsBaseline}
                </div>
              )}
              <div className="text-[9px] text-slate-400 mt-0.5">{t("labeling.criteria.vsBaseline")}</div>
            </div>

            {/* NDMI Floor */}
            <div className="p-2 border border-slate-100 dark:border-slate-800 bg-slate-50/50 dark:bg-slate-800/30 rounded-lg">
              <div className="text-slate-500 text-[10px]">{t("labeling.criteria.ndmiFloor")}</div>
              {activeRule.id === "rule_v1.0_custom" ? (
                <input
                  type="number"
                  step="0.01"
                  min="0.00"
                  max="0.60"
                  value={customThresholds.ndmiDeficitFloor}
                  onChange={e =>
                    onUpdateCustomThresholds({
                      ...customThresholds,
                      ndmiDeficitFloor: parseFloat(e.target.value) || 0.18,
                    })
                  }
                  className="w-full mt-1 px-1.5 py-0.5 text-[11px] font-mono border rounded bg-white dark:bg-slate-900"
                />
              ) : (
                <div className="font-mono font-semibold text-sky-600 dark:text-sky-400 mt-0.5">
                  ≤ {activeRule.thresholds.ndmiDeficitFloor}
                </div>
              )}
              <div className="text-[9px] text-slate-400 mt-0.5">{t("labeling.criteria.moistureDeficit")}</div>
            </div>

            {/* SAVI Drop */}
            <div className="p-2 border border-slate-100 dark:border-slate-800 bg-slate-50/50 dark:bg-slate-800/30 rounded-lg">
              <div className="text-slate-500 text-[10px]">{t("labeling.criteria.saviDrop")}</div>
              {activeRule.id === "rule_v1.0_custom" ? (
                <input
                  type="number"
                  step="0.01"
                  min="-0.40"
                  max="0.00"
                  value={customThresholds.saviDropVsBaseline}
                  onChange={e =>
                    onUpdateCustomThresholds({
                      ...customThresholds,
                      saviDropVsBaseline: parseFloat(e.target.value) || -0.10,
                    })
                  }
                  className="w-full mt-1 px-1.5 py-0.5 text-[11px] font-mono border rounded bg-white dark:bg-slate-900"
                />
              ) : (
                <div className="font-mono font-semibold text-amber-600 dark:text-amber-400 mt-0.5">
                  ≤ {activeRule.thresholds.saviDropVsBaseline}
                </div>
              )}
              <div className="text-[9px] text-slate-400 mt-0.5">{t("labeling.criteria.soilAdjusted")}</div>
            </div>

            {/* LST Elevation */}
            <div className="p-2 border border-slate-100 dark:border-slate-800 bg-slate-50/50 dark:bg-slate-800/30 rounded-lg">
              <div className="text-slate-500 text-[10px]">{t("labeling.criteria.lstElev")}</div>
              {activeRule.id === "rule_v1.0_custom" ? (
                <input
                  type="number"
                  step="0.5"
                  min="0.0"
                  max="15.0"
                  value={customThresholds.lstElevationDegC}
                  onChange={e =>
                    onUpdateCustomThresholds({
                      ...customThresholds,
                      lstElevationDegC: parseFloat(e.target.value) || 3.5,
                    })
                  }
                  className="w-full mt-1 px-1.5 py-0.5 text-[11px] font-mono border rounded bg-white dark:bg-slate-900"
                />
              ) : (
                <div className="font-mono font-semibold text-rose-600 dark:text-rose-400 mt-0.5">
                  ≥ +{activeRule.thresholds.lstElevationDegC} °C
                </div>
              )}
              <div className="text-[9px] text-slate-400 mt-0.5">{t("labeling.criteria.thermalAnomaly")}</div>
            </div>
          </div>
        </div>

        {/* Reproducibility Guarantee Notice */}
        <div className="p-2 bg-slate-50 dark:bg-slate-800/40 border border-slate-200 dark:border-slate-800 rounded-lg text-[10px] text-slate-500 flex items-start gap-1.5">
          <FileCheck size={13} className="text-teal-600 dark:text-teal-400 shrink-0 mt-0.5" />
          <span>{t("labeling.criteria.reproducibilityNotice")}</span>
        </div>
      </div>
    </div>
  );
}
