// TemporalEvidenceInspector — Multi-indicator time series + seasonal baseline & phenology
import { useMemo } from "react";
import {
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  ReferenceLine,
  ComposedChart,
} from "recharts";
import { useT } from "../../i18n";
import { Activity, Clock, TrendingDown, HelpCircle } from "lucide-react";

export interface TemporalPoint {
  date: string;
  value: number | null;
  baseline: number | null;
  baselineLo: number | null;
  baselineHi: number | null;
  fieldMean: number | null;
  dsh?: number | null;
  tau?: number | null;
}

interface TemporalEvidenceInspectorProps {
  indicatorLabel: string;
  points: TemporalPoint[];
  currentDate: string;
  onSelectDate?: (date: string) => void;
  phenoStage?: { dsh: number | null; tau: number | null; stageName: string };
}

export default function TemporalEvidenceInspector({
  indicatorLabel,
  points,
  currentDate,
  onSelectDate,
  phenoStage,
}: TemporalEvidenceInspectorProps) {
  const t = useT();

  const currentPoint = useMemo(
    () => points.find(p => p.date === currentDate) || points[points.length - 1],
    [points, currentDate]
  );

  const currentValue = currentPoint?.value;
  const baselineValue = currentPoint?.baseline;
  const delta =
    currentValue != null && baselineValue != null ? currentValue - baselineValue : null;

  const chartData = useMemo(() => {
    return points.map(p => ({
      date: p.date,
      value: p.value != null ? Number(p.value.toFixed(3)) : null,
      baseline: p.baseline != null ? Number(p.baseline.toFixed(3)) : null,
      baselineRange:
        p.baselineLo != null && p.baselineHi != null
          ? [Number(p.baselineLo.toFixed(3)), Number(p.baselineHi.toFixed(3))]
          : null,
      fieldMean: p.fieldMean != null ? Number(p.fieldMean.toFixed(3)) : null,
    }));
  }, [points]);

  return (
    <div className="flex flex-col border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 rounded-xl overflow-hidden shadow-sm text-[12px]">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-2 px-3 py-2 border-b border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-800/60">
        <div className="flex items-center gap-1.5 font-medium text-slate-800 dark:text-slate-200">
          <Activity size={14} className="text-teal-600 dark:text-teal-400" />
          <span>{t("labeling.temporal.title", { indicator: indicatorLabel })}</span>
        </div>
        <div className="flex items-center gap-2 text-[11px] text-slate-500">
          <span className="flex items-center gap-1">
            <span className="inline-block w-2.5 h-0.5 bg-teal-600" />
            <span>{t("labeling.temporal.pixelVal")}</span>
          </span>
          <span className="flex items-center gap-1">
            <span className="inline-block w-2.5 h-0.5 bg-slate-400 border-t border-dashed" />
            <span>{t("labeling.temporal.seasonalBaseline")}</span>
          </span>
          <span className="flex items-center gap-1">
            <span className="inline-block w-2.5 h-0.5 bg-amber-500" />
            <span>{t("labeling.temporal.fieldMean")}</span>
          </span>
        </div>
      </div>

      {/* Quantitative Stats Grid */}
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 p-3 bg-slate-50/50 dark:bg-slate-800/20 border-b border-slate-200 dark:border-slate-800 text-[11px]">
        {/* Value at Date */}
        <div className="p-2 border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 rounded-lg">
          <div className="text-slate-500 text-[10px]">{t("labeling.temporal.currentAtDate")}</div>
          <div className="font-mono text-[13px] font-semibold mt-0.5 text-slate-900 dark:text-slate-100">
            {currentValue != null ? currentValue.toFixed(3) : <span className="text-slate-400 font-sans italic">{t("labeling.absent")}</span>}
          </div>
          <div className="text-[10px] text-slate-400 font-mono mt-0.5">{currentDate}</div>
        </div>

        {/* Historical Seasonal Baseline */}
        <div className="p-2 border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 rounded-lg">
          <div className="text-slate-500 text-[10px]">{t("labeling.temporal.baselineExpected")}</div>
          <div className="font-mono text-[13px] font-semibold mt-0.5 text-slate-700 dark:text-slate-300">
            {baselineValue != null ? baselineValue.toFixed(3) : "—"}
          </div>
          <div className="text-[10px] text-slate-400 mt-0.5">{t("labeling.temporal.fieldHistoricalMedian")}</div>
        </div>

        {/* Temporal Deviation Delta */}
        <div className="p-2 border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 rounded-lg">
          <div className="text-slate-500 text-[10px]">{t("labeling.temporal.deviationDelta")}</div>
          <div
            className={`font-mono text-[13px] font-semibold mt-0.5 ${
              delta == null
                ? "text-slate-400"
                : delta <= -0.12
                ? "text-rose-600 dark:text-rose-400"
                : delta >= 0.05
                ? "text-emerald-600 dark:text-emerald-400"
                : "text-slate-700 dark:text-slate-300"
            }`}
          >
            {delta != null ? (delta > 0 ? `+${delta.toFixed(3)}` : delta.toFixed(3)) : "—"}
          </div>
          <div className="text-[10px] text-slate-400 flex items-center gap-0.5 mt-0.5">
            {delta != null && delta <= -0.12 && <TrendingDown size={10} className="text-rose-500" />}
            <span>{delta != null && delta <= -0.12 ? t("labeling.temporal.belowBaseline") : t("labeling.temporal.relativeDiff")}</span>
          </div>
        </div>

        {/* Phenological Stage */}
        <div className="p-2 border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 rounded-lg">
          <div className="text-slate-500 text-[10px] flex items-center gap-1">
            <Clock size={10} />
            <span>{t("labeling.temporal.phenoStage")}</span>
          </div>
          <div className="text-[12px] font-medium text-teal-800 dark:text-teal-300 mt-0.5 truncate">
            {phenoStage?.stageName || t("labeling.temporal.activeRegrowth")}
          </div>
          <div className="text-[10px] text-slate-400 font-mono mt-0.5">
            {phenoStage?.dsh != null ? `DSH ${phenoStage.dsh} · τ ${phenoStage.tau?.toFixed(2) ?? "—"}` : "DSH — · τ —"}
          </div>
        </div>
      </div>

      {/* Chart Area */}
      <div className="p-3 w-full h-[180px]">
        {chartData.length > 0 ? (
          <ResponsiveContainer width="100%" height="100%">
            <ComposedChart
              data={chartData}
              onClick={e => {
                if (e && e.activeLabel && onSelectDate) {
                  onSelectDate(String(e.activeLabel));
                }
              }}
              margin={{ top: 8, right: 12, left: -16, bottom: 0 }}
            >
              <CartesianGrid strokeDasharray="3 3" opacity={0.15} />
              <XAxis dataKey="date" tick={{ fontSize: 9 }} tickFormatter={v => String(v).slice(2, 7)} />
              <YAxis tick={{ fontSize: 9 }} domain={["auto", "auto"]} />
              <Tooltip
                content={({ active, payload, label }) => {
                  if (!active || !payload?.length) return null;
                  return (
                    <div className="border border-slate-200 dark:border-slate-800 bg-white/95 dark:bg-slate-900/95 p-2 rounded shadow-md text-[11px] space-y-0.5 font-mono">
                      <div className="font-semibold text-slate-800 dark:text-slate-200 font-sans">{label}</div>
                      {payload.map((item, idx) => (
                        <div key={idx} className="flex justify-between gap-3 text-slate-600 dark:text-slate-400">
                          <span>{item.name}:</span>
                          <span className="font-bold text-slate-900 dark:text-slate-100">
                            {item.value != null ? Number(item.value).toFixed(3) : "absent"}
                          </span>
                        </div>
                      ))}
                    </div>
                  );
                }}
              />
              {/* Field mean */}
              <Line
                type="monotone"
                dataKey="fieldMean"
                name={t("labeling.temporal.fieldMean")}
                stroke="#f59e0b"
                strokeWidth={1}
                dot={false}
                isAnimationActive={false}
              />
              {/* Historical baseline */}
              <Line
                type="monotone"
                dataKey="baseline"
                name={t("labeling.temporal.seasonalBaseline")}
                stroke="#64748b"
                strokeDasharray="4 4"
                strokeWidth={1.5}
                dot={false}
                isAnimationActive={false}
              />
              {/* Pixel value */}
              <Line
                type="monotone"
                dataKey="value"
                name={t("labeling.temporal.pixelVal")}
                stroke="#0d9488"
                strokeWidth={2}
                dot={{ r: 2 }}
                activeDot={{ r: 4, stroke: "#0f766e" }}
                isAnimationActive={false}
                connectNulls={false}
              />
              {/* Reference line for current inspection date */}
              <ReferenceLine x={currentDate} stroke="#e11d48" strokeWidth={1.5} strokeDasharray="3 3" />
            </ComposedChart>
          </ResponsiveContainer>
        ) : (
          <div className="flex items-center justify-center h-full text-slate-400 text-[11px]">
            {t("ui.noData")}
          </div>
        )}
      </div>

      {/* Honesty note */}
      <div className="px-3 py-1.5 border-t border-slate-100 dark:border-slate-800 text-[10px] text-slate-500 bg-slate-50/50 dark:bg-slate-800/30 flex items-center justify-between">
        <span className="flex items-center gap-1">
          <HelpCircle size={10} className="text-slate-400" />
          <span>{t("labeling.temporal.missingHonestyNote")}</span>
        </span>
        <span className="font-mono text-[9px] text-slate-400">
          {points.length} {t("overview.stat.observations")}
        </span>
      </div>
    </div>
  );
}
