# ARC Pulse — Project Overview

> **Unified Dealership Intelligence, Causal Retention, Used-Car Survival Pricing, and Conduct-Audited F&I Platform**  
> **Snapshot Date (`AS_OF`)**: `2026-11-30` · **Group**: 12-Store Multi-Brand Dealership Group (Rajasthan & NCR) · **Dataset**: Unified Dataset C (`dataset final/`) · **Validated Contract**: `PulseReport` (Pydantic v2)

---

## 1. Executive Summary

**ARC Pulse** is a decision-intelligence companion platform built to sit read-only alongside Tekion ARC for automotive dealership groups. Instead of overwhelming dealership principals and managers with vanity averages, unadjusted false alarms, target/remediation leakage, or blended ROI totals, ARC Pulse enforces:

1. **Strict Lift vs Rupee & Unit Separation**: Proven behavioral **lift** (`+19.2 pts`, `95% CI: +5.4 to +31.1 pts`) is strictly separated from **net ₹ value** (`+₹4,382` 1-visit / `+₹34,226` KM-decayed, whose `95% CI` crosses `₹0`). Flows (`₹/month`), one-time active lot exposure (`₹ one-time`), and regulatory risk exposure (`₹/month exposure`) sit on distinct lines with no blended grand total.
2. **Targeted vs Blanket Offer Discipline**: A blanket `₹604` voucher across all `410/mo` customers loses **`−₹1,79,095/month`** (`1-visit`) / **`−₹1,45,592/month`** (`KM-decayed`) subsidizing loyal *Sure Things*. Targeting only the `101` persuadables turns a large net loss into break-even/positive—setting up a natural next pilot testing a cheaper voucher.
3. **Right-Censored Survival & Monotone Counterfactuals**: Retains unsold vehicles in `XGBoost survival:aft`, scores conditional remaining days given days already on the lot (calibrated `48.2%` empirical coverage on `[P25, P75]`), and enforces monotone merchandising constraints.
4. **Two-Axis F&I Auditing**: Separates high performers with clean paperwork (`FA-01-2`) from conduct failures backed by missing disclosures and early cancellations (`FA-03-1`, `FA-08-2`).

### Module Value & Risk Ledger (Evaluated on Dataset C, No Blended Grand Total)

| Module | Line & Unit | Central Impact (Range / Comparison) | Proof Tier | Analytical Mechanism |
| :--- | :--- | :--- | :--- | :--- |
| **2.1 Churn & Win-Back** | Service retention net (`₹ / month`) | **Targeted**: **`+₹34,226 / mo`** KM-decayed `2.13` visits (`95% CI: −₹6,137 to ₹69,168`); strict 1-visit **`+₹4,382 / mo`** (`CI: −₹14,568 to ₹20,787`). **Blanket (`410/mo`)**: **`−₹1,45,592 / mo`** KM (`−₹1,79,095` 1-visit) | **`Lift: Proven · ₹: Estimate`** | Untreated-cycle `XGBClassifier` (`AUC 0.711`) + Pilot Interaction Logit with 1,000-boot CI + Qini (`AUUC +0.46 vs 0.00 random`) + Cox PH |
| **2.2 Benchmarking** | Store performance recovery (`₹ / month`) | **₹1,74,742 / mo** (Store 4 `₹1,44,816` + Store 12 `₹29,914` + promise retention) | **`Estimate`** | Leave-one-out de-noised EB spread + native unit floors + BH FDR (`q < 0.05` across `119` tested cells) + `insufficient_data` guard |
| **2.3 Days-to-Sell** | Overdue lot holding exposure (`₹ one-time on today's lot`) | **₹3,84,467** one-time (`100` overdue cars × `7.3` excess rem. d × avg `₹482/d`, instantaneous lot drag `₹48,152/d`). Incoming monthly flow: **₹2,96,888 / mo** (`484 listings/mo × 17.4% overdue × 7.3d × ₹482/d`) | **`Estimate`** | `XGBoost survival:aft` (`C-index 0.674`, uncensored `MAE 12.3d vs 14.1d`) + conditional remaining days + monotone constraints |
| **2.4 F&I Fairness** | Regulatory / chargeback exposure (`₹ / month exposure`) | **₹34,290 / mo** *(exposure, not profit)* | **`Exposure`** | Deal-clustered Binomial GLM (`14,766` offers) + Two-Axis Conduct Verdict (`z-scale`) + Holm vulnerable-group fairness |

> [!NOTE]
> Un-decayed 3-year constant-retention value (**₹9,243 / customer**) is strictly footnoted as an upside scenario and excluded from headline numbers.

---

## 2. Architecture, Holdout Scope & Security Disclosure

```mermaid
flowchart TD
    subgraph DATA["1. Data Layer (dataset final/)"]
        GEN["generate.py (Multi-Seed + Null Mode)"] --> SQLITE[("arc_pulse.sqlite (32 MB, 20 Tables, 4 Views)")]
        SQL["schema.sql + checks.sql (9 Invariants)"] --> SQLITE
    end

    subgraph PIPE["2. Validated ML Pipeline (pipeline/)"]
        COMMON["common.py (BH FDR, Holm, UUID Feedback Fold, Grounded Costs)"]
        M1["churn.py (Untreated XGB, Uplift CI, Blanket vs Target, Qini, Timing)"]
        M2["benchmark.py (10 KPIs, LOO Denoised EB, BH FDR q<0.05, Insufficient Guard)"]
        M3["days_to_sell.py (survival:aft, Demand Context, Monotone Export)"]
        M4["fni.py (Clustered GLM, 2-Axis Conduct Verdict, Holm Fairness)"]
        ORCH["run_all.py + contracts.py (Pydantic v2 + Provenance)"]
        COMMON --> M1 & M2 & M3 & M4
        M1 & M2 & M3 & M4 --> ORCH
    end

    subgraph ART["3. Versioned Artifacts (artifacts/)"]
        PJ["pulse.json (run_id, git_sha, dataset_sha256)"]
        TM["dts_model.json (240 AFT Monotone Trees)"]
        SV["seed_validation.json (20-Seed + Null + Power Curve)"]
        FB["feedback.jsonl + card_lifecycle.jsonl + outcomes.json"]
    end

    subgraph SERVE["4. Authenticated API & Single-File UI"]
        API["api/main.py (FastAPI, Role/Key Guard, Background Lock, /pulse.json)"]
        WEB["web/dist/index.html (235 KB Pure Vite + Inter Tabular UI, 7 Tabs)"]
        API <--> WEB
    end

    SQLITE --> COMMON
    ORCH --> PJ & TM
    FB -->|"Folded UUID actions & 60d outcomes"| M1
    ORCH --> API
```

### Decoupled Build, Holdout Governance & Security Boundaries
- **Pipeline ↔ Build Decoupling**: `pipeline/run_all.py` writes strictly to `artifacts/`. `web/dist/index.html` builds cleanly via pure `vite build` (`web/dist/` never holds pipeline artifacts); `api/main.py` serves `/pulse.json` and `/dts_model.json` straight from `artifacts/`.
- **Ethical Holdout Scope**: Built-in `20%` card holdouts apply strictly to **high-N unit-level modules (`churn` customers & `dts` cars)**. **F&I conduct reviews (`fni`) are NEVER held out** (unethical to ignore potential IRDAI mis-selling), and **12-store cards (`benchmark`) are excluded** (`N=12` rooftops lack holdout power).
- **Authentication Disclosure**: In local demo mode, write routes (`POST /api/feedback`, `POST /api/cards/{id}/transition`, `POST /api/refresh`) enforce the `X-Pulse-Role` header (`401` if absent) with zero secrets baked into frontend JS. A live dealership pilot replaces header checks with server-side Tekion OAuth/session cookies behind a locked background refresh worker and atomic `_state` swap.

---

## 3. Dataset Knowledge (Unified Dataset C)

- **Location**: [dataset final/](file:///Users/somyaupadhyay/Downloads/chatur/dataset%20final) (`SEED = 20261207`, `START = 2025-12-01`, `AS_OF = 2026-11-30`).
- **Multi-Seed & Null Mode**: [generate.py](file:///Users/somyaupadhyay/Downloads/chatur/dataset%20final/generate.py) accepts `--seed`, `--out-dir`, `--null` (zero planted anomalies), and `--no-csv`.
- **Scale**: `12` dealerships (`6` Metro, `6` Tier-2/3), `28` advisors, `46,503` unified customers, `6,397` service vehicles, `44,706` leads (`7.6%` missing `first_response_min`), `7,721` deals, `15,442` F&I offers, `17,031` repair orders, `7,349` surveys (`~8%` quarterly capture at Store 12), `6,744` used-car listings (`8.5%` censored unsold), and `39,144` weekly snapshots.
- **Anti-Leakage Checks**: `4` views (`service_outcome`, `lead_outcome`, `listing_outcome`, `fi_cohort`) guarded by `9` SQL checks in [checks.sql](file:///Users/somyaupadhyay/Downloads/chatur/dataset%20final/checks.sql) (`0` violations).

---

## 4. Analytical Methodology Summary

### 4.1 Service Churn, Uplift & Exact Cohort Reconciliation ([churn.py](file:///Users/somyaupadhyay/Downloads/chatur/pipeline/churn.py))
- **Risk Model**: `XGBClassifier` trained strictly on untreated cycles (`offer_sent == 0`, `1,944` train / `714` out-of-time test) → **`AUC = 0.711`**.
- **Uplift, Blanket Loss & Qini**: Top-30% segment lift = **`+19.2 pts`** (`95% CI: +5.4 to +31.1 pts`, 1,000 resamples) vs **`+2.1 pts`** rest; **Qini `AUUC = +0.46` excess above random targeting (`0.00`)**. Blanket offers lose **`−₹1,79,095/mo`** (`1-visit`) / **`−₹1,45,592/mo`** (`KM`).
- **Exact Cohort Reconciliation (`819` due in 60d)**:
  1. **Compliance Suppressed (`180` owners)**: `112` no consent only + `55` open complaint only + `13` both (`125` total no consent, `68` total open complaint).
  2. **Uplift-Eligible (`639` owners)**: `441` `Sure thing`, `101` `Persuadable` (`50/mo`), `89` `No measurable effect` (CI spans 0), and **`8` `Do not disturb`** (strictly negative 95% uplift CI). **`180 + 639 = 819`**.

### 4.2 Benchmarking, De-Noised EB Spread & Store 4 Framing ([benchmark.py](file:///Users/somyaupadhyay/Downloads/chatur/pipeline/benchmark.py))
- **10 KPIs**: Includes `unlogged_response_pct` (`7.6%` overall) with an unlogged-slow sensitivity counterfactual.
- **Leave-One-Out De-Noised EB Spread**: Subtracts median peer sampling variance ($\tau_p = \sqrt{\max(\text{MAD}^2 - \text{median}(\text{SE}^2), 0)}$) excluding the evaluated store so outlier stores never inflate their own yardstick and quarterly SE is never double-counted; mixes 65% peer-tier + 35% group-other bounded by native unit floors (`KPI_FLOORS`).
- **BH FDR (`q < 0.05` across `119` tested cells)** + **`insufficient_data` Guard**: **`Store 4 · lead_response_min`** (`47.4 vs 21.6 min`, `q = 0.00003`) is the consistent confirmed outlier (85% of seeds); Store 4 `close_rate` (`5.45% vs 9.46%`) points the same direction (`q = 0.038` on demo seed, `15%` across 20 seeds) and serves as the counterfactual recovery estimate (`₹1,44,816/mo`) to prove via staggered SLA rollout. **Store 12 `service_csi`** (`8%` capture, `3` surveys) is marked hatched *Insufficient data*.

### 4.3 Used-Car Survival AFT, Coverage & Snapshot Policy ([days_to_sell.py](file:///Users/somyaupadhyay/Downloads/chatur/pipeline/days_to_sell.py))
- **Model & Performance**: `XGBoost survival:aft` (`normal`, `sigma = 0.45`) on ALL `6,744` initial day-0 snapshots (`8.5%` censored unsold retained) + demand context (`condition_grade`, `km_per_year`, `seg_popularity_60d`, `local_same_seg_supply`, `store_typical_ptm`). Out-of-time **`C-index = 0.674`**, uncensored **`MAE = 12.3d` vs naive `14.1d`** (`+12.8%`), **`[P25, P75]` empirical coverage = `48.2%`** (target `50%`).
- **Exact Clarifications**:
  - **Overdue definition**: `days_on_lot > best_practice_total` **AND** `conditional_remaining_excess >= 3.0 days` (`100` cars flagged; **Store 10** ranks #1 at **`₹2,787/car`**, ~3× #2 Store 1 at `₹976/car`).
  - **Train/Serve Snapshots**: Trained on day-0 snapshots to eliminate post-day-21 remediation leakage; on-lot cars score today's latest snapshot conditioned on `days_on_lot` in the AFT integral (acknowledged day-21+ covariate shift mitigated by conditioning on elapsed days).
  - **One-Time vs Flow Reconciliation**: Instantaneous daily burn across `100` currently overdue cars = `₹48,152/day` (clearing their average `7.3` remaining excess days saves **`₹3,84,467`** *once*). Steady-state incoming flow = `484` listings/mo × `17.4%` overdue × `7.3` excess d × `₹482/d` = **`₹2,96,888 / mo`**.

### 4.4 F&I Two-Axis Audit, Score Scale & Holm Fairness ([fni.py](file:///Users/somyaupadhyay/Downloads/chatur/pipeline/fni.py))
- **Two-Axis Conduct Verdict Matrix**: **`FA-03-1`** (`17.13 z`, `46.7%` missing disc, `16.3%` cancel) & **`FA-08-2`** (`7.26 z`, hidden in raw `z_raw = -1.20 -> z_ctrl = 6.02`) trigger **`Conduct review`**. **`FA-01-2`** (`2.49 z`, clean `7.8%` missing disc < `8.7%` baseline) is **`High performer: light check`**. **`FA-03-2`** is mix-cleared.
- **Composite Conduct Scale**: Weighted peer z-score units (`0.25 z_attach⁺ + 0.45 z_disc⁺ + 0.30 z_cancel⁺`; `0.0` = peer baseline, `>= 2.5 z` review threshold; normal peers sit at `0.0–0.7 z`).
- **Holm Vulnerable-Group Fairness (IRDAI Frame)**: `Rural customers` (`OR 1.12`, raw `p = 0.022`) adjusts to **`p_adj = 0.0659` (`significant: false`)**.

---

## 5. Multi-Seed Rates, Power Curve & Automated Verification

Reported strictly as empirical rates rather than single-seed passes ([validate_seeds.py](file:///Users/somyaupadhyay/Downloads/chatur/pipeline/validate_seeds.py)):

1. **Clean Null Dataset (`seed = 999999`)**: **`0 / 120`** benchmark false flags (vs `5.4` expected unadjusted) and **`0 / 28`** F&I conduct false flags.
2. **20 Independent Seeds (`20261201..20261220`)** (`avg_unplanted_fni = 0.0`, `avg_unplanted_bm = 0.95/120`, `mean Churn AUC = 0.710`, `mean DTS C-index = 0.682`):
   - `FA-03-1`, hidden `FA-08-2`, `FA-01-2` clean protection, `FA-03-2` mix clearance, `Store 12` CSI guard: **`100.0%` (`20/20`)**
   - `Store 4` lead-response SLA outlier (`q < 0.05`): **`85.0%`** (vs `close_rate` alone: **`15.0%`**)
   - `Store 10` top overdue share (`50.0%`) / top per-car exposure (`30.0%`)
   - `Uplift` top-30% beats blanket (`N = 617` test slice): **`60.0%`**
   - `Store 9` promise-time flag (`N ~ 55` quarterly ROs): **`10.0%`**
3. **Measured Power Curve (Store 9 size `N = 55` ROs, `10%` baseline promise miss)**:
   - `+5 pct-pt` gap (`15% vs 10%`): **`0.0%`** BH `q<0.05` (`0.2%` w/ persistence)
   - `+10 pct-pt` gap (`20% vs 10%`): **`1.2%`** BH `q<0.05` (`2.2%` w/ persistence) — explains Store 9's modest ~11-pt planted shift
   - `+20 pct-pt` gap (`30% vs 10%`): **`30.5%`** BH `q<0.05` (**`48.5%`** w/ persistence)
   - `+30 pct-pt` gap (`40% vs 10%`): **`80.5%`** BH `q<0.05` (**`95.0%`** w/ persistence)
4. **End-to-End Test & Pipeline Suite**:
   - **`.venv/bin/python pipeline/run_all.py`**: **`9/9` PASS**, **`9/9` SQL invariants (`0` violations)**, validated `PulseReport` (`9.4s`).
   - **`.venv/bin/python -m unittest discover -s tests -v`**: **`5/5` OK** (`11.7s`), including generating a fresh seed (`20261299`), running all 4 modules + Pydantic schema validation, and exercising FastAPI routes (`/api/health`, `/api/trust`, `/api/benchmark`, `/api/ask`, `/api/dts/whatif`, `401` auth rejection on `/api/refresh`) over ASGI wire calls.
   - **`cd web && npm run build`**: **`234.93 kB`** standalone `web/dist/index.html` (`285ms`).

---

## 6. Run Commands & Demo Script

See [DEMO_SCRIPT.md](file:///Users/somyaupadhyay/Downloads/chatur/DEMO_SCRIPT.md) for the aligned 5-minute walkthrough.
```bash
.venv/bin/python "dataset final/generate.py"          # build Dataset C + 9 SQL checks
.venv/bin/python pipeline/validate_seeds.py --seeds 20 # run 20-seed + null + power curve
.venv/bin/python pipeline/run_all.py                   # run 4 modules + validate PulseReport
.venv/bin/python -m unittest discover -s tests -v      # run unit, parity, contract & ASGI E2E tests
cd web && npm run build                                # pure Vite build (web/dist/index.html)
.venv/bin/uvicorn api.main:app --host 127.0.0.1 --port 8000
```
