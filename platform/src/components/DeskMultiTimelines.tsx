// DeskMultiTimelines — 3 synchronized timelines for AnomalyDesk:
//   1. Multi-Sensor Phenology & Stage Envelope (NDVI, Floor/Median, NDMI, CWSI)
//   2. Multi-Method Phenology-Aware Anomaly (M1..M4 + Cumulative Persistent Hazard)
//   3. Weather & QA Provenance Strip (Precipitation, Air Temp, Stage Progress tau)
//
// Missing channels or uncomputed models remain `null` (never zero-filled).
import {
  Bar,
  CartesianGrid,
  ComposedChart,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { useT } from "../i18n";
import { MULTI_TIMELINE_METHODS, type SynchronizedTimelinePoint } from "../utils/deskBenchmark";

export function DeskMultiTimelines({
  rows,
  onPickDate,
}: {
  rows: SynchronizedTimelinePoint[];
  onPickDate?: (date: string) => void;
}) {
  const t = useT();

  if (!rows.length) {
    return (
      <div className="rounded-2xl border border-[var(--desk-line)] bg-[var(--desk-card)] p-4 text-xs text-[var(--desk-muted)]">
        {t("ui.noData")}
      </div>
    );
  }

  const absentMethods = MULTI_TIMELINE_METHODS.filter(m =>
    rows.every(r => r[m.key] == null),
  ).map(m => m.label);

  const handleClick = (state: unknown) => {
    const label = (state as { activeLabel?: string } | null)?.activeLabel;
    if (label && onPickDate) onPickDate(label);
  };

  return (
    <section
      className="flex flex-col gap-4 rounded-2xl border border-[var(--desk-line)] bg-[var(--desk-card)] p-3 lg:p-4"
      data-desk-multi-timelines
    >
      <header className="flex flex-wrap items-baseline justify-between gap-2">
        <div>
          <h2 className="desk-serif text-lg text-[var(--desk-ink)]">{t("desk.timelines.title")}</h2>
          <p className="text-xs text-[var(--desk-muted)]">{t("desk.timelines.subtitle")}</p>
        </div>
        {absentMethods.length > 0 && (
          <span className="border border-[var(--desk-line)] bg-[var(--desk-paper)] px-2.5 py-1 text-[11px] text-[var(--desk-muted)]">
            {t("desk.timelines.absentMethods", { list: absentMethods.join(" · ") })}
          </span>
        )}
      </header>

      {/* Timeline 1: Phenology & Multi-Sensor */}
      <div className="border-t border-[var(--desk-line)] pt-3">
        <div className="mb-1 flex items-baseline justify-between gap-2">
          <span className="text-xs font-medium text-[var(--desk-ink)]">{t("desk.timelines.t1Title")}</span>
          <span className="text-[11px] text-[var(--desk-muted)]">{t("desk.timelines.t1Sub")}</span>
        </div>
        <div dir="ltr" className="h-44">
          <ResponsiveContainer width="100%" height="100%">
            <ComposedChart data={rows} syncId="desk-multi-timelines" onClick={handleClick} margin={{ top: 6, right: 12, left: -12, bottom: 0 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" vertical={false} />
              <XAxis dataKey="date" tick={{ fontSize: 10 }} minTickGap={22} />
              <YAxis domain={[-0.2, 1]} tick={{ fontSize: 10 }} />
              <Tooltip contentStyle={{ fontSize: 11 }} />
              <Legend wrapperStyle={{ fontSize: 10 }} />
              <Line type="monotone" dataKey="ndvi" name="NDVI" stroke="#16a34a" strokeWidth={2} dot={{ r: 2 }} connectNulls={false} />
              <Line type="monotone" dataKey="envelopeMedian" name={t("desk.median")} stroke="#64748b" strokeDasharray="4 3" strokeWidth={1.2} dot={false} connectNulls={false} />
              <Line type="monotone" dataKey="envelopeFloor" name={t("desk.timelines.legendFloor")} stroke="#2f6b45" strokeDasharray="2 2" strokeWidth={1.2} dot={false} connectNulls={false} />
              <Line type="monotone" dataKey="ndmi" name="NDMI" stroke="#0891b2" strokeWidth={1.3} dot={false} connectNulls={false} />
              <Line type="monotone" dataKey="cwsi" name="CWSI" stroke="#ea580c" strokeWidth={1.3} strokeDasharray="3 2" dot={false} connectNulls={false} />
            </ComposedChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Timeline 2: Multi-Method Anomaly (M1..M4) & Persistent Hazard */}
      <div className="border-t border-[var(--desk-line)] pt-3">
        <div className="mb-1 flex items-baseline justify-between gap-2">
          <span className="text-xs font-medium text-[var(--desk-ink)]">{t("desk.timelines.t2Title")}</span>
          <span className="text-[11px] text-[var(--desk-muted)]">{t("desk.timelines.t2Sub")}</span>
        </div>
        <div dir="ltr" className="h-44">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={rows} syncId="desk-multi-timelines" onClick={handleClick} margin={{ top: 6, right: 12, left: -12, bottom: 0 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" vertical={false} />
              <XAxis dataKey="date" tick={{ fontSize: 10 }} minTickGap={22} />
              <YAxis domain={[0, 1]} tick={{ fontSize: 10 }} />
              <Tooltip contentStyle={{ fontSize: 11 }} />
              <Legend wrapperStyle={{ fontSize: 10 }} />
              <ReferenceLine y={0.75} stroke="#be123c" strokeDasharray="3 3" />
              {MULTI_TIMELINE_METHODS.map(m => (
                <Line
                  key={m.key}
                  type="monotone"
                  dataKey={m.key}
                  name={m.label}
                  stroke={m.color}
                  strokeWidth={1.8}
                  dot={false}
                  connectNulls={false}
                />
              ))}
              <Line
                type="monotone"
                dataKey="cumulativeHazardRate"
                name={t("desk.timelines.legendHazard")}
                stroke="#be123c"
                strokeWidth={1.6}
                strokeDasharray="5 3"
                dot={false}
                connectNulls={false}
              />
            </LineChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Timeline 3: Weather & Stage Progress Strip */}
      <div className="border-t border-[var(--desk-line)] pt-3">
        <div className="mb-1 flex items-baseline justify-between gap-2">
          <span className="text-xs font-medium text-[var(--desk-ink)]">{t("desk.timelines.t3Title")}</span>
          <span className="text-[11px] text-[var(--desk-muted)]">{t("desk.timelines.t3Sub")}</span>
        </div>
        <div dir="ltr" className="h-40">
          <ResponsiveContainer width="100%" height="100%">
            <ComposedChart data={rows} syncId="desk-multi-timelines" onClick={handleClick} margin={{ top: 6, right: 12, left: -12, bottom: 0 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" vertical={false} />
              <XAxis dataKey="date" tick={{ fontSize: 10 }} minTickGap={22} />
              <YAxis yAxisId="wx" tick={{ fontSize: 10 }} />
              <YAxis yAxisId="tau" orientation="right" domain={[0, 1]} tick={{ fontSize: 10 }} />
              <Tooltip contentStyle={{ fontSize: 11 }} />
              <Legend wrapperStyle={{ fontSize: 10 }} />
              <Bar yAxisId="wx" dataKey="precip" name="Precip (mm)" fill="#38bdf8" fillOpacity={0.6} />
              <Line yAxisId="wx" type="monotone" dataKey="temp" name="Temp (°C)" stroke="#b45309" strokeWidth={1.5} dot={false} connectNulls={false} />
              <Line yAxisId="tau" type="monotone" dataKey="tau" name="Stage τ" stroke="#64748b" strokeWidth={1.3} dot={false} connectNulls={false} />
            </ComposedChart>
          </ResponsiveContainer>
        </div>
      </div>
    </section>
  );
}
