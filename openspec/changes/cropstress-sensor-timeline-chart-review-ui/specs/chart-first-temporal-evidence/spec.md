# Specification: chart-first-temporal-evidence

## Capability: Time series are shown as charts first

### REQ-CTE-01: Charts before tables
1. On `/expert`, the time-series charts SHALL be rendered directly after the entity header and date readout, above every table.
2. The cross-date list, the per-date observation table, the weather table and the detection table SHALL be collapsed by default and openable on demand.
3. No list on `/expert` SHALL render one row per scene for the whole archive by default (996 rows on the 32-field MPC archive).

### REQ-CTE-02: The time axis is to scale
1. `SeriesChart` SHALL place a point by its acquisition time, not by its index in the array.
2. Axis ticks SHALL fall on year or month boundaries and be labelled with dates.

### REQ-CTE-03: One series per data type
1. A chart SHALL plot a variable only on the scenes of the data type that observe it; an optical index SHALL NOT be drawn as "missing" on SAR dates, nor a SAR band on optical dates.
2. A missing-observation marker SHALL be shown only where the data type observed on that date and the value is null.
3. QA-invalid observations SHALL stay excluded from the line and marked separately.

### REQ-CTE-04: Gaps are never interpolated
1. The line SHALL connect only consecutive valid observations of the same series.
2. A gap longer than the series' typical revisit interval SHALL be visible as a break in the line.

### REQ-CTE-05: Anomaly discovery and map show charts
1. `/workspace` and `/map` SHALL render the same `SeriesChart` set for a selected pixel or field, using `/api/inspect/pixel/history` and `/api/inspect/field/history`.
2. Numeric values SHALL remain available on hover and in the collapsed tables.
