# ARC Pulse — Dataset C (`dataset final/`)

Unified, production-shaped synthetic dataset combining:
- **Dataset A's scale & continuous distributions**: 12 stores, ~44.7k leads, ~7.7k deals (lead-converted + walk-ins), ~46.5k unified customers, ~6.4k vehicles with multi-year RO histories, and ~6.6k used-car listings.
- **Dataset B's relational schema & anti-leakage rules**: strict foreign keys, `CHECK` constraints, `store_day` capacity/festivals, `marketing_consent`, product-level F&I `eligibility` + `disclosure_recorded`, cross-store attribution, weekly `listing_snapshot`s with endogenous remediation, `case_catalog`, `decision_log`, and right-censoring SQL views (`AS_OF = 2026-11-30`).
- **Realistic DGP (no step-function clones)**: continuous store and advisor random effects, ~7–12% missing CRM response timestamps, ~45% service survey non-response (~10–12% at Store 12), unobserved buyer/condition variance, and out-of-time maturity guards.

## Files

- `generate.py` — Deterministic generator (`SEED = 20261207`); builds `arc_pulse.sqlite`, verifies `PRAGMA foreign_key_check`, `PRAGMA integrity_check`, and `checks.sql`, and exports CSVs.
- `schema.sql` — 20 normalized tables + 4 anti-leakage views (`service_outcome`, `lead_outcome`, `listing_outcome`, `fi_cohort`).
- `arc_pulse.sqlite` — Populated relational SQLite database.
- `csv/*.csv` — CSV exports of all 20 tables and 4 views.
- `cases.psv` — Canonical 20-case checklist (`S01–S05`, `B01–B03`, `I01–I03`, `F01–F03`, `A01–A06`).
- `checks.sql` — 9 temporal, consent, censoring, and referential integrity assertions (each must return `0`).
- `examples.sql` — Read-only analytical SQL queries respecting censoring and peer cohorts.
- `ground_truth.json` — Planted acceptance-test references.

## Regenerate

```bash
python3 "dataset final/generate.py"
```

## Anti-Leakage Rules

1. **Do not use `fixture_truth` as model features** — it is strictly for scenario acceptance testing.
2. **Respect censoring views**: ignore `NULL` outcomes in `service_outcome` (`followup_end > '2026-11-30'`) and `lead_outcome` (`created_on + 30d > '2026-11-30'`), and handle `censored = 1` in `listing_outcome`.
3. **Avoid remediation leakage in Days-to-Sell**: train using initial/early `listing_snapshot`s (not final snapshots after reactive price cuts or photo uploads).
4. **Enforce consent & group joins**: filter proactive outreach by `customer.marketing_consent = 1`, and join service/sales across all group `store_id`s (`S05`, `A06`).
