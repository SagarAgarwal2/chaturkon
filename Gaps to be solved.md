# Gaps to be solved

**ARC Pulse · review of the Project Overview (Dataset C, `AS_OF` 2026-11-30)** · 7 Dec 2026

This review is based on the Project Overview document. Items marked *verify in code* are inferred from the document and need a quick check in the repo.

**Priority:** **P0** = fix before the demo (a sharp judge will catch it) · **P1** = fix before final submission · **P2** = needed for a real pilot.

---

## Summary

| # | Gap | Area | Priority | Effort |
|---|---|---|---|---|
| G1 | "Total monthly ₹6,25,686" adds a one-time lot figure to monthly flows and mixes proof tiers | Value | P0 | 1 h |
| G2 | Estimates are labelled "Verified Monthly Impact" | Value | P0 | 15 min |
| G3 | Churn value is gross: no voucher cost, and one-visit lift is treated as 3 years of retention | 2.1 | P0 | 2 h |
| G4 | No confidence interval on the "holdout-proven" lift | 2.1 | P0 | 1 h |
| G5 | 23% of customers labelled "Do not disturb" on a noisy point estimate | 2.1 | P1 | 1 h |
| G6 | "Individual uplift" is really 4-segment uplift; call reasons explain risk, not persuadability | 2.1 | P1 | 3 h |
| G7 | Risk-model training window overlaps the offer pilot | 2.1 | P1 | 1 h |
| G8 | "Right moment" from the brief is not modelled (no contact timing) | 2.1 | P1 | 2 h |
| G9 | Feedback records "called", never the outcome | 2.1 | P2 | 4 h |
| G10 | 108 store × KPI tests with no multiple-testing control | 2.2 | P1 | 2 h |
| G11 | Peer spread estimated from 5 stores; floor unit unclear | 2.2 | P1 | 2 h |
| G12 | Unlogged lead responses (7–12%) silently dropped | 2.2 | P1 | 1 h |
| G13 | Store 12 shown as "cleared" when it is really "not enough data" | 2.2 | P1 | 1 h |
| G14 | Response-time counterfactual is observational | 2.2 | P2 | label now, pilot later |
| G15 | Days-to-sell ignores censoring and days already on the lot | 2.3 | P0 | 4–6 h |
| G16 | Days-to-sell model barely beats a flat median (MAE 14.2 vs 15.4) | 2.3 | P0 | 3 h |
| G17 | What-if can go non-monotone; price effect is confounded | 2.3 | P1 | 2 h |
| G18 | Holding cost 0.08%/day is an unsourced assumption | 2.3 | P2 | 30 min |
| G19 | High attach with clean conduct is flagged as "pusher" (FA-01-2) | 2.4 | P0 | 2 h |
| G20 | Fairness p-values not corrected; "protected segments" wording | 2.4 | P1 | 1 h |
| G21 | Disclosure and cancellation signals sit outside the verdict | 2.4 | P2 | 3 h |
| G22 | Ground-truth checks are self-graded on one seed | Engineering | P0 | 3 h |
| G23 | No unit tests, schema contracts or CI | Engineering | P1 | 4 h |
| G24 | Refresh and feedback endpoints have no auth, locking or idempotency | Engineering | P1 | 3 h |
| G25 | Artifacts carry no model version, data hash or run id | Engineering | P1 | 1 h |
| G26 | Pipeline writes into the frontend build folder | Engineering | P2 | 1 h |
| G27 | No card lifecycle or built-in holdout | Product | P2 | 1 day |
| G28 | Four typefaces, including Times New Roman for numbers | UI | P1 | 2 h |
| G29 | Statistics (z, Holm, GLM) shown directly to managers | UI | P1 | 3 h |
| G30 | No preview of the card as it would appear in T1 | UI | P1 | 3 h |
| G31 | No trust / data-quality screen | UI | P1 | 3 h |
| G32 | "Ask Pulse" regex fails badly on off-script questions | UI | P2 | 1 h |
| G33 | No fixed demo script or screen order | Demo | P0 | 1 h |

---

## Value and claims

### G1 · The grand total adds a stock to flows (P0)
**Problem.** ₹6,25,686/month = ₹86,955 + ₹1,73,768 + ₹3,64,963. The days-to-sell figure is the **remaining excess holding cost on today's 576-car lot**: a one-time amount, not a monthly flow. The same section also says flagged cars cost ₹32,601/day, which would be ~₹9.8 L a month, so the two figures already disagree. The total also adds holdout-proven value to estimates.
**Why it matters.** "Proved against a holdout" is your headline. A total that breaks it is the first thing a finance-minded judge will attack.
**Fix.** Remove the grand total. Show four lines, each with its unit and proof tier:
- 2.1: ₹/month, holdout-proven, with a range
- 2.2: ₹/month, estimate
- 2.3: either ₹ one-time on today's lot, or a true monthly figure = cars listed per month × expected excess days × cost per day
- 2.4: ₹/month exposure, not profit

**Done when.** No number on any screen or slide adds different tiers or units together.

### G2 · "Verified" on estimates (P0)
**Fix.** Rename the column "Monthly impact (proof tier)". Use exactly three tiers everywhere: *Proven (holdout)*, *Estimate*, *Exposure*.

### G3 · Churn value is gross and over-extended (P0)
**Problem.** ₹86,955 = 49 persuadables × 19.2% lift × ₹9,243. The ₹9,243 assumes a won-back customer stays for 3 years at 2 visits a year. The pilot only proves they came back **once**. The voucher cost (free check + 15% off labour), paid by every treated customer including the ones who would have come anyway, is not subtracted.
**Fix.**
```
net value = N_targeted × lift × value_per_return  −  N_targeted × redemption_rate × voucher_cost
```
- `value_per_return` = one visit's gross (₹1,540), or a retention value decayed by your own Kaplan–Meier curve.
- Put the 3-year figure in a footnote as an upside scenario.

### G4 · No confidence interval on the proven lift (P0)
**Problem.** The +19.2 pts top-30% lift comes from ~185 held-out customers (~92 per arm). The rough 95% CI is ±13 pts, i.e. about +6 to +33 pts, so the "proven" ₹ could sit anywhere from roughly a third of to ~1.7× the headline.
**Fix.** Bootstrap the held-out pilot slice (1,000 resamples). Report the lift and ₹ as a range, e.g. "₹27k–₹1.5L/month, central ₹87k". Saying this unprompted earns trust.

---

## Module 2.1 · Churn and win-back

### G5 · "Do not disturb" is probably noise (P1)
**Problem.** 188 of 819 customers (23%) get negative predicted uplift. The model is a logit with only `offer × (post_warranty, near, post_warranty:near)`, so a negative cell can be pure sampling noise.
**Fix.** Label a customer "Do not disturb" only when the **upper** bound of their segment's uplift CI is below 0. Otherwise use "No measurable effect". Expect this segment to shrink to near zero.

### G6 · Segment uplift presented as individual uplift; reasons explain the wrong thing (P1)
**Problem.**
- With three interaction terms, the "ITE" takes about 4 distinct values. It is segment uplift.
- The call list ranks by uplift but shows **SHAP risk reasons** ("lives 31 km away"). That explains why a customer might leave, not why the offer will work.

**Fix.**
- Call it "segment uplift", or move to a T-learner / X-learner / causal forest and show a **Qini curve** on the held-out pilot.
- On each call card show two lines: *Why at risk* (SHAP) and *Why the offer should work* (e.g. "post-warranty and within 25 km: offer lifted returns 15 pts in the pilot").

### G7 · Training window overlaps the pilot (P1, verify in code)
**Problem.** The pilot ran 1 May – 15 Sep; the risk model trains on cycles due up to 1 Aug. Treated customers return more often. If `offer_sent` is not a feature, and treated customers are not excluded, baseline risk is biased downward for pilot-like customers.
**Fix.** Add `offer_sent` as a feature and score with `offer_sent = 0`, or train only on holdout + non-pilot cycles.

### G8 · "At the right moment" is missing (P1)
**Problem.** The Tekion brief asks for offers "at the right moment". The system says *who*, not *when*.
**Fix.**
- Minimum: a contact-by date on each card (e.g. due date − 14 days for post-warranty customers), with the reason.
- Better: use the survival curve by days-since-due to show when return probability starts falling, and trigger before that.

### G9 · Feedback captures the action, not the outcome (P2)
**Fix.** After `due_on + 60 days`, join `repair_order` to each called customer to record returned / redeemed / not returned. Write that label to an outcomes table. That is the real feedback loop your architecture diagram promises.

---

## Module 2.2 · Benchmarking

### G10 · Multiple testing (P1)
**Problem.** 12 stores × 9 KPIs = 108 tests at |z| ≥ 2 (two-sided p ≈ 0.046). If every store were perfectly normal, you would still expect ~5 red cells. F&I uses Holm; benchmarking uses nothing.
**Fix.** Apply Benjamini–Hochberg FDR across the 108 cells, or require persistence (flagged in 2 of the last 3 months). Show "expected false flags" in the evidence drawer.

### G11 · Unstable peer spread (P1)
**Problem.** Each store is compared with the 5 other stores in its tier. A MAD over 5 numbers swings a lot. The "relative floor 0.04" has no unit (0.04 percentage points? 4%?).
**Fix.**
- Estimate spread from store-month observations (5 peers × 3 months = 15 points), or shrink toward the tier with empirical Bayes.
- Write each KPI's floor in its own unit (e.g. "1.0 pt for rates, 2 min for response time").

### G12 · Unlogged responses dropped (P1)
**Problem.** 7–12% of `first_response_min` values are null and excluded from the median. A store that never logs its slow calls looks fast.
**Fix.** Add a 10th KPI, "% leads with no logged response". Run a sensitivity check that treats nulls as slower than the SLA.

### G13 · "Cleared" should be "not enough data" (P1)
**Problem.** Store 12's service CSI (76.3) has only ~12% survey response. The SE-adjustment correctly avoids a false alarm, but the right message is not "fine". It is "we can't tell, and low response is itself a problem".
**Fix.** Add a third cell state, **Insufficient data** (hatched), with the action "raise survey response to 30%".

### G14 · Counterfactual is observational (P2)
**Problem.** Slow responses may coincide with busy days and weaker leads.
**Fix.** Add day-of-week and daily lead-volume controls. Keep the "Estimate" label. In the pilot, prove the SLA effect with a staggered rollout.

---

## Module 2.3 · Days-to-sell

### G15 · Censoring and train/serve skew (P0)
**Problems.**
1. Training uses **sold cars only** (listed ≤ 15 Sep). Cars from that window that were still unsold at `AS_OF` (the slowest ones) are excluded, so forecasts run short.
2. Training uses the **day-0 snapshot**; scoring uses the **latest snapshot** of cars that have already sat for weeks. The model predicts total days from listing and ignores the days already spent on the lot.

**Fix.**
- Train a survival model on **all** listings with a censoring flag: `XGBRegressor(objective="survival:aft")` or a Cox model.
- For a car on the lot, predict **expected remaining days given it has already sat `d` days**.
- Then "ageing beyond its predicted days" means exactly what the brief says.

### G16 · Weak model (P0)
**Problem.** MAE 14.2 days vs 15.4 for a flat median is only 8% better. Per-car "+11 days because of interior photos" claims rest on a model that barely beats guessing.
**Fix.**
- Show the baseline on screen, and give a prediction interval.
- Add demand features: model/variant popularity, local supply of the same model, km-for-age, price-to-market vs that store's typical spread.
- Evaluate with concordance (C-index) once G15 is done.
- If the model stays weak, reframe it as a **risk ranking** ("top 10% most likely to age") rather than exact days.

### G17 · What-if behaviour (P1)
**Problem.** Trees can produce "more photos → slower" in sparse regions. Price-to-market is confounded: dealers price desirable cars higher.
**Fix.**
- Set `monotone_constraints`: photos, interior shots, completeness and quality must never increase days; price above market must never decrease days.
- Clamp sliders to the observed range and show an "outside historical data" state.

### G18 · Holding cost assumption (P2)
**Fix.** Replace 0.08%/day with floor-plan interest + depreciation from a real dealer or a cited source. Show the formula on the Value screen.

---

## Module 2.4 · F&I fairness

### G19 · High performer vs conduct risk (P0)
**Problem.** FA-01-2 is listed as an "obvious pusher" (controlled z = +8.65), but their conduct is clean: missing disclosures 7.8% vs 8.7% baseline, 30-day cancels 7.8% vs 6.4%. High attach with full disclosure and normal cancellations may simply be a good, compliant seller. Calling that misconduct is the kind of false accusation that kills adoption.
**Fix.** Use a two-axis verdict:

| | Conduct signals normal | Conduct signals bad (disclosures missing, cancels high) |
|---|---|---|
| **Excess attach** | *High performer: light check* | **Conduct review** |
| **Normal attach** | No action | *Process issue: disclosure training* |

FA-03-1 and FA-08-2 land in "Conduct review"; FA-01-2 in "High performer". Update the ground-truth check names to match.

### G20 · Fairness statistics and wording (P1)
**Problem.** Rural OR 1.12, p = 0.022 is "significant" only before correction. Holm across 3 traits gives p ≈ 0.066. Also, rural, first-time and age 60+ are not legally protected classes in India; the regulatory frame is IRDAI mis-selling / fair practice.
**Fix.** Apply Holm to the trait tests. Rename "protected segments" to "**vulnerable customer groups**". Cite IRDAI mis-selling guidance.

### G21 · Composite conduct score (P2)
**Fix.** Combine controlled excess attach, missing-disclosure rate and cancellation rate, each as a peer z-score, with explicit weights. Show all three bars on the advisor card.

---

## Engineering

### G22 · Self-graded on one seed (P0)
**Problem.** The same team wrote the data generator, the planted problems and the checks, and runs on a single seed. A judge can say "you planted it, of course you found it".
**Fix.**
1. Run the full pipeline on **20 seeds**. Report detection rate per planted problem and the average count of unplanted flags.
2. Run a **null dataset** (same generator, nothing planted). Expect close to zero flags.
3. Put both results on the Value / Trust screen.

### G23 · Tests and contracts (P1)
**Fix.**
- `pytest` per module (KPI definitions, Holm, tree-export parity, suppression rules).
- Pydantic models for `pulse.json` so the API and UI can't drift.
- FastAPI `TestClient` tests for all endpoints.
- A GitHub Actions workflow that runs the dataset checks, the pipeline and the tests.

### G24 · API safety (P1)
**Problems.** `/api/refresh` and `/api/feedback` are unauthenticated. Refresh runs a subprocess on the request thread and swaps `_state` in place. Feedback lines have no event id, so undo and double-clicks are ambiguous.
**Fix.**
- An API key or role header.
- Refresh as a background task with a lock, then an atomic swap of `_state`.
- Each feedback event gets a UUID; undo is its own event that references the original; the reader folds events into current state.

### G25 · Artifact versioning (P1)
**Fix.** Add `run_id`, `git_sha`, `dataset_sha256`, `model_versions`, `generated_at` and package versions to `pulse.json`. Show them in the evidence drawer.

### G26 · Pipeline writes into `web/dist` (P2)
**Fix.** The pipeline writes only to `artifacts/`. The API serves `/pulse.json` from there; the build never depends on pipeline output.

### G27 · Card lifecycle and built-in holdout (P2, biggest product upgrade)
**Fix.** Add a `card` table: `new → sent → acknowledged → done → outcome measured → closed`. For each card type, randomly withhold ~20% (e.g. flagged cars that get no card). The Value screen then proves itself every month without a separate experiment.

---

## UI / UX

### G28 · Typography (P1)
**Problem.** Four families (Playfair Display, Fraunces, Nunito, Times New Roman). Editorial serifs read as a magazine, not an operations tool, and Times New Roman for numbers looks like a missing font.
**Fix.** One sans family for everything (e.g. Inter, IBM Plex Sans or Red Hat Text), using its tabular figures for numbers. At most one display face for page titles.

### G29 · Statistics in the manager view (P1)
**Fix.** Every card shows four plain lines: *what's wrong · why · ₹ · who acts*. A collapsed **Evidence** drawer holds z-scores, CIs, model, sample size, baseline and data freshness.

### G30 · T1 card preview (P1)
**Fix.** A phone-width preview of exactly what lands in T1 for each persona, with Send / Done / Not useful buttons. This is the most Tekion-specific moment in the demo.

### G31 · Trust screen (P1)
**Fix.** One screen showing:
- data freshness and row counts
- null rates (e.g. response time 7–12%)
- survey response by store
- each model's metric vs its baseline (AUC 0.714; MAE 14.2 vs 15.4)
- the 20-seed and null-dataset results from G22
- the nine SQL anti-leakage checks

### G32 · Ask Pulse fallback (P2)
**Fix.** When no intent matches, answer "I can answer these four questions" with clickable chips. Never return a half-matched module.

---

## Demo

### G33 · Fixed 5-minute script (P0)

| Time | Screen | The one point to land |
|---|---|---|
| 0:00–0:30 | Today | "Three moves this week, each with an owner and a rupee value." |
| 0:30–1:30 | Stores | Toggle flat → peer: the false alarm disappears and Store 4's real gap appears; driver tree; 47 vs 22 min. |
| 1:30–2:30 | Customers | Pilot proof with its range; persuadable vs sure thing; consent suppression; mark called. |
| 2:30–3:15 | Used cars | One flagged car; why it is slow; move a slider; days and ₹ change live. |
| 3:15–4:15 | F&I | Raw vs controlled: the hidden advisor appears, the mix-explained one clears; disclosure evidence. |
| 4:15–5:00 | Value / Trust | Proof tiers kept separate, 20-seed results, null dataset, "here is what is not proven yet". |

---

## Checklist before the demo (P0 only)

- [ ] G1 Remove the grand total; label 2.3 as one-time or convert it properly
- [ ] G2 Rename "Verified" to proof tiers
- [ ] G3 Net churn value of voucher cost; 1-visit value as the headline
- [ ] G4 Bootstrap CI on pilot lift and ₹
- [ ] G15 Survival model + conditional remaining days for cars on the lot
- [ ] G16 Show MAE vs baseline and prediction intervals on the cars screen
- [ ] G19 Two-axis F&I verdict; FA-01-2 becomes "high performer, light check"
- [ ] G22 20-seed detection rates + null dataset
- [ ] G33 Rehearse the 5-minute script twice
