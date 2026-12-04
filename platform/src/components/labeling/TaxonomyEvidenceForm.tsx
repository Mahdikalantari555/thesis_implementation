// TaxonomyEvidenceForm — 6-class observable taxonomy, evidence tags, two-axis status & blind review guard
import { useState } from "react";
import {
  PRIMARY_LABELS,
  EVIDENCE_TAGS,
  type PrimaryLabel,
  type ObservedStatus,
  type AgronomicInterp,
  type CriteriaRule,
} from "../../utils/labelingTypes";
import { evaluateCriteriaRule } from "../../utils/labelingStorage";
import { useT } from "../../i18n";
import {
  ShieldCheck,
  ShieldAlert,
  Tag,
  CheckCircle2,
  Sparkles,
  Info,
  HelpCircle,
} from "lucide-react";

interface TaxonomyEvidenceFormProps {
  selectedLabel: PrimaryLabel;
  onSelectLabel: (label: PrimaryLabel) => void;
  selectedTags: string[];
  onToggleTag: (tagId: string) => void;
  observedStatus: ObservedStatus | null;
  onSelectObservedStatus: (status: ObservedStatus | null) => void;
  agronomicInterp: AgronomicInterp | null;
  onSelectAgronomicInterp: (interp: AgronomicInterp | null) => void;
  confidence: number;
  onChangeConfidence: (conf: number) => void;
  annotator: string;
  onChangeAnnotator: (ann: string) => void;
  notes: string;
  onChangeNotes: (notes: string) => void;
  blindReview: boolean;
  onToggleBlindReview: () => void;
  modelScores?: Record<string, number | null>;
  indicatorValues: Record<string, number | null>;
  baselineValues: Record<string, number | null>;
  activeRule: CriteriaRule;
  patchPixelCount: number;
  onSubmit: () => void;
  submitting?: boolean;
}

export default function TaxonomyEvidenceForm({
  selectedLabel,
  onSelectLabel,
  selectedTags,
  onToggleTag,
  observedStatus,
  onSelectObservedStatus,
  agronomicInterp,
  onSelectAgronomicInterp,
  confidence,
  onChangeConfidence,
  annotator,
  onChangeAnnotator,
  notes,
  onChangeNotes,
  blindReview,
  onToggleBlindReview,
  modelScores = {},
  indicatorValues,
  baselineValues,
  activeRule,
  patchPixelCount,
  onSubmit,
  submitting = false,
}: TaxonomyEvidenceFormProps) {
  const t = useT();
  const [suggestionMessage, setSuggestionMessage] = useState<string | null>(null);

  // Auto-suggest from active criteria rule
  const handleAutoSuggest = () => {
    const res = evaluateCriteriaRule(indicatorValues, baselineValues, activeRule);
    onSelectLabel(res.recommendedLabel);
    // Merge triggered tags
    res.triggeredTags.forEach(tag => {
      if (!selectedTags.includes(tag)) {
        onToggleTag(tag);
      }
    });
    setSuggestionMessage(res.rationale);
  };

  return (
    <div className="flex flex-col border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 rounded-xl overflow-hidden shadow-sm text-[12px] space-y-3 p-3.5">
      {/* 1. Blind Labeling Mode Guard */}
      <div
        className={`p-2.5 rounded-lg border text-[11px] flex items-center justify-between gap-3 ${
          blindReview
            ? "bg-teal-50 dark:bg-teal-950/40 border-teal-300 dark:border-teal-800 text-teal-900 dark:text-teal-200"
            : "bg-amber-50 dark:bg-amber-950/40 border-amber-300 dark:border-amber-800 text-amber-900 dark:text-amber-200"
        }`}
      >
        <div className="flex items-center gap-2">
          {blindReview ? (
            <ShieldCheck size={16} className="text-teal-700 dark:text-teal-400 shrink-0" />
          ) : (
            <ShieldAlert size={16} className="text-amber-600 dark:text-amber-400 shrink-0" />
          )}
          <div>
            <div className="font-semibold">
              {blindReview ? t("labeling.blind.activeTitle") : t("labeling.blind.unblindTitle")}
            </div>
            <div className="text-[10px] opacity-90">
              {blindReview ? t("labeling.blind.activeDesc") : t("labeling.blind.unblindWarning")}
            </div>
          </div>
        </div>

        <button
          type="button"
          onClick={onToggleBlindReview}
          className={`px-2 py-1 rounded text-[10px] font-medium border transition-colors whitespace-nowrap ${
            blindReview
              ? "bg-white dark:bg-slate-900 border-teal-600 text-teal-800 dark:text-teal-300 hover:bg-teal-100"
              : "bg-white dark:bg-slate-900 border-amber-600 text-amber-800 dark:text-amber-300 hover:bg-amber-100"
          }`}
        >
          {blindReview ? t("labeling.blind.unblindBtn") : t("labeling.blind.restoreBlindBtn")}
        </button>
      </div>

      {/* Unblinded Model Scores Display (Visible ONLY when unblinded) */}
      {!blindReview && (
        <div className="p-2 border border-dashed border-amber-300 dark:border-amber-800 bg-amber-50/50 dark:bg-amber-950/30 rounded-lg text-[11px] space-y-1">
          <div className="text-[10px] font-semibold text-amber-800 dark:text-amber-300 flex items-center gap-1">
            <Info size={11} />
            <span>{t("labeling.blind.modelContextHeading")}</span>
          </div>
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-1 text-[10px] font-mono">
            {Object.entries(modelScores).map(([m, score]) => (
              <div key={m} className="p-1 bg-white dark:bg-slate-900 rounded border border-slate-200 dark:border-slate-800">
                <span className="text-slate-500 truncate block">{m}:</span>
                <span className="font-bold text-slate-800 dark:text-slate-200">
                  {score != null ? score.toFixed(3) : "—"}
                </span>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* 2. Primary Label Taxonomy Selection (6 classes) */}
      <div className="space-y-1.5">
        <div className="flex items-center justify-between">
          <label className="text-[11px] font-semibold text-slate-800 dark:text-slate-200 flex items-center gap-1">
            <Tag size={12} className="text-teal-600" />
            <span>{t("labeling.taxonomy.title")}</span>
          </label>
          <button
            type="button"
            onClick={handleAutoSuggest}
            className="text-[10px] text-teal-700 dark:text-teal-400 hover:underline flex items-center gap-1"
            title="Evaluate active rule thresholds against current indicators"
          >
            <Sparkles size={11} />
            <span>{t("labeling.taxonomy.autoSuggestBtn")}</span>
          </button>
        </div>

        {suggestionMessage && (
          <div className="text-[10px] text-teal-800 dark:text-teal-300 bg-teal-50/60 dark:bg-teal-950/30 p-1.5 rounded border border-teal-200 dark:border-teal-800 flex items-start gap-1">
            <Info size={11} className="shrink-0 mt-0.5" />
            <span>{suggestionMessage}</span>
          </div>
        )}

        <div className="grid grid-cols-1 sm:grid-cols-2 gap-1.5">
          {PRIMARY_LABELS.map(item => {
            const isSelected = selectedLabel === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => onSelectLabel(item.id)}
                className={`flex items-start gap-2 p-2 rounded-lg border text-start transition-all ${
                  isSelected
                    ? `${item.badgeBg} ${item.badgeBorder} ring-1 ring-offset-0 ring-teal-600 shadow-sm`
                    : "border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 hover:bg-slate-50 dark:hover:bg-slate-800/50"
                }`}
              >
                <span
                  className="w-2.5 h-2.5 rounded-full shrink-0 mt-1"
                  style={{ backgroundColor: item.color }}
                />
                <div className="min-w-0 flex-1">
                  <div className={`text-[11px] font-semibold ${isSelected ? item.badgeText : "text-slate-800 dark:text-slate-200"}`}>
                    {t(item.nameKey)}
                  </div>
                  <div className="text-[10px] text-slate-500 leading-snug mt-0.5">
                    {t(item.descKey)}
                  </div>
                </div>
                {isSelected && <CheckCircle2 size={13} className="text-teal-600 shrink-0 mt-0.5" />}
              </button>
            );
          })}
        </div>
      </div>

      {/* 3. Supporting Evidence Tags */}
      <div className="space-y-1.5 pt-1 border-t border-slate-100 dark:border-slate-800">
        <label className="text-[11px] font-semibold text-slate-800 dark:text-slate-200 flex items-center justify-between">
          <span>{t("labeling.tags.title")}</span>
          <span className="text-[10px] font-normal text-slate-400">
            {selectedTags.length} {t("labeling.tags.selected")}
          </span>
        </label>
        <div className="flex flex-wrap gap-1">
          {EVIDENCE_TAGS.map(tag => {
            const isChecked = selectedTags.includes(tag.id);
            return (
              <button
                key={tag.id}
                type="button"
                onClick={() => onToggleTag(tag.id)}
                className={`px-2 py-0.5 rounded-full border text-[10px] transition-colors ${
                  isChecked
                    ? "bg-teal-700 text-white border-teal-700 font-medium"
                    : "bg-slate-50 dark:bg-slate-800/50 border-slate-200 dark:border-slate-700 text-slate-600 dark:text-slate-400 hover:bg-slate-100"
                }`}
              >
                {t(tag.nameKey)}
              </button>
            );
          })}
        </div>
      </div>

      {/* 4. Two-Axis Trajectory Status & Agronomic Interpretation */}
      <div className="grid grid-cols-1 sm:grid-cols-2 gap-2 pt-1 border-t border-slate-100 dark:border-slate-800 text-[11px]">
        <div>
          <label className="block text-[10px] font-medium text-slate-600 dark:text-slate-400 mb-0.5">
            {t("labeling.twoAxis.observedStatus")}:
          </label>
          <select
            value={observedStatus || ""}
            onChange={e => onSelectObservedStatus((e.target.value as ObservedStatus) || null)}
            className="w-full px-2 py-1 text-[11px] rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 text-slate-800 dark:text-slate-200"
          >
            <option value="">{t("labeling.twoAxis.statusPlaceholder")}</option>
            <option value="normal_trajectory">{t("labeling.twoAxis.status.normal")}</option>
            <option value="gradual_decline">{t("labeling.twoAxis.status.gradualDecline")}</option>
            <option value="abrupt_drop">{t("labeling.twoAxis.status.abruptDrop")}</option>
            <option value="delayed_emergence">{t("labeling.twoAxis.status.delayedEmergence")}</option>
            <option value="harvest_or_cutoff">{t("labeling.twoAxis.status.harvestOrCutoff")}</option>
            <option value="noisy_or_artefact">{t("labeling.twoAxis.status.noisyOrArtefact")}</option>
            <option value="not_assessable">{t("labeling.twoAxis.status.notAssessable")}</option>
          </select>
        </div>

        <div>
          <label className="block text-[10px] font-medium text-slate-600 dark:text-slate-400 mb-0.5">
            {t("labeling.twoAxis.agronomicInterp")}:
          </label>
          <select
            value={agronomicInterp || ""}
            onChange={e => onSelectAgronomicInterp((e.target.value as AgronomicInterp) || null)}
            className="w-full px-2 py-1 text-[11px] rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 text-slate-800 dark:text-slate-200"
          >
            <option value="">{t("labeling.twoAxis.interpPlaceholder")}</option>
            <option value="possible_water_deficit">{t("labeling.twoAxis.interp.waterDeficit")}</option>
            <option value="possible_salinity_effect">{t("labeling.twoAxis.interp.salinityEffect")}</option>
            <option value="lodging_or_canopy_damage">{t("labeling.twoAxis.interp.lodgingDamage")}</option>
            <option value="harvest_or_management">{t("labeling.twoAxis.interp.management")}</option>
            <option value="soil_or_cloud_artefact">{t("labeling.twoAxis.interp.soilCloudArtefact")}</option>
            <option value="unknown">{t("labeling.twoAxis.interp.unknown")}</option>
          </select>
        </div>
      </div>

      {/* Non-causal observable notice */}
      <div className="text-[10px] text-slate-500 bg-slate-50 dark:bg-slate-800/40 p-2 rounded flex items-start gap-1.5 border border-slate-200 dark:border-slate-800">
        <HelpCircle size={12} className="text-slate-400 shrink-0 mt-0.5" />
        <span>{t("labeling.nonCausalNotice")}</span>
      </div>

      {/* 5. Metadata: Confidence, Annotator, Notes */}
      <div className="space-y-2 pt-1 border-t border-slate-100 dark:border-slate-800 text-[11px]">
        <div className="flex items-center justify-between gap-2">
          <label className="text-[10px] font-medium text-slate-600 dark:text-slate-400">
            {t("labeling.confidence")}: <span className="font-mono font-bold text-teal-700 dark:text-teal-400">{(confidence * 100).toFixed(0)}%</span>
          </label>
          <input
            type="range"
            min="0.2"
            max="1.0"
            step="0.05"
            value={confidence}
            onChange={e => onChangeConfidence(parseFloat(e.target.value))}
            className="w-32 h-1.5 bg-slate-200 dark:bg-slate-700 rounded-lg cursor-pointer accent-teal-600"
          />
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-3 gap-2">
          <div>
            <label className="block text-[10px] font-medium text-slate-600 dark:text-slate-400 mb-0.5">
              {t("labeling.annotator")}:
            </label>
            <input
              type="text"
              value={annotator}
              onChange={e => onChangeAnnotator(e.target.value)}
              className="w-full px-2 py-1 text-[11px] rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 text-slate-800 dark:text-slate-200 font-mono"
            />
          </div>
          <div className="sm:col-span-2">
            <label className="block text-[10px] font-medium text-slate-600 dark:text-slate-400 mb-0.5">
              {t("labeling.notes")}:
            </label>
            <input
              type="text"
              value={notes}
              onChange={e => onChangeNotes(e.target.value)}
              placeholder={t("labeling.notesPlaceholder")}
              className="w-full px-2 py-1 text-[11px] rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 text-slate-800 dark:text-slate-200"
            />
          </div>
        </div>
      </div>

      {/* 6. Submit Button */}
      <button
        type="button"
        disabled={submitting}
        onClick={onSubmit}
        className="w-full h-9 rounded-lg bg-teal-700 hover:bg-teal-800 text-white font-medium text-[12px] flex items-center justify-center gap-2 shadow-sm transition-colors disabled:opacity-50"
      >
        <CheckCircle2 size={14} />
        <span>
          {patchPixelCount > 1
            ? t("labeling.submitBatchBtn", { count: patchPixelCount })
            : t("labeling.submitSingleBtn")}
        </span>
      </button>
    </div>
  );
}
