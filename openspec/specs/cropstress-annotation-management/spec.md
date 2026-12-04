# cropstress-annotation-management Specification

## Purpose

TBD - created by archiving change scientific-validation-expert-review. Update Purpose after archive.

## Requirements

### Requirement: Dedicated annotation database

Expert annotations SHALL live in a dedicated store independent from
automatically generated detection outputs. Each annotation SHALL record:
unique id, entity type (pixel or field), field ID when applicable, pixel
row/column when applicable, spatial coordinates, start date, end date,
label, optional cause, confidence, notes, evidence references, annotator id,
created/updated timestamps, dataset and feature version, and status.
The store SHALL support annotation history, reviewer comments, revision,
filtering by label/annotator/date/field, quality-control status transitions,
and export to CSV and GeoJSON preserving spatial and temporal metadata.

#### Scenario: Revision preserves history

- **WHEN** an annotation's label is changed from `uncertain` to
  `growth anomaly`
- **THEN** a new revision row snapshots the full payload, the annotation's
  `current_revision` advances, and the original values remain retrievable

#### Scenario: GeoJSON export keeps scope

- **WHEN** annotations are exported as GeoJSON
- **THEN** each feature carries point (pixel) or polygon (field) geometry,
  the date scope, label, confidence, annotator, and annotation id in its
  properties

### Requirement: Observational taxonomy, cause separation, no forced diagnosis

Annotation labels SHALL be configurable observational interpretations
(default: normal, growth anomaly, possible vegetation stress, severe growth
anomaly, uncertain, not assessable) — not causal diagnoses. The optional
evidence-based cause field (water/salinity/nutrient/disease/pest/mechanical/
unknown) SHALL remain a separate attribute and SHALL never be mandatory.

#### Scenario: Label without cause

- **WHEN** an expert submits a label with no cause
- **THEN** the annotation is stored with `cause = null` and no validation
  error

### Requirement: Explicit temporal scope, no cross-propagation

Annotations SHALL explicitly record their spatial and temporal scope (single
acquisition date, interval, or entire pixel/field history). A field-level
annotation SHALL NOT be copied to its pixels as ground truth, and a
pixel-level annotation SHALL NOT become a field-level label; consumers that
encounter a broader-scope annotation while resolving a narrower entity SHALL
see its scope declared (e.g. `label_source = expert_field`).

#### Scenario: Pixel export beside a field annotation

- **WHEN** pixels of an annotated field are exported
- **THEN** pixel rows may cite the field annotation with
  `label_source = expert_field`, but pixel-scope annotation queries for
  training data can filter to `expert_pixel` only

### Requirement: Multiple annotations without overwrite

The system SHALL support multiple annotations per entity (different dates,
annotators, or revisions) and SHALL NOT overwrite historical records;
conflicting interpretations coexist with their provenance and status.

#### Scenario: Two annotators disagree

- **WHEN** two experts annotate the same pixel-date with different labels
- **THEN** both annotations exist with distinct ids, annotators, and
  timestamps, and both are returned by entity queries
