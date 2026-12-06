# ARC Pulse: prototype

**Team SS (चतुष्कोण) · BIT Mesra · Tek Qubit, Theme 2: Data Analytics**

ARC Pulse sits beside Tekion ARC. It predicts trouble early, explains the real drivers in plain words and sends the next move into T1. One engine (expected vs actual → why it moved → ₹ value → who should act) runs four modules:

| Module | Model | What it answers in T1 |
|---|---|---|
| 2.1 Churn & win-back | XGBoost risk model + SHAP, uplift model trained on a randomised offer pilot, Kaplan-Meier + Cox PH | "Who should we call this week?" |
| 2.2 Benchmarking (the hub) | Governed KPIs at store-day grain, peer cohorts, noise-adjusted robust z, close-rate driver tree, response-time counterfactual | "Why is Store 4 below its peers?" |
| 2.3 Days-to-sell | XGBoost forecast per car, best-practice forecast, SHAP in days, what-if | "Which cars need attention today?" |
| 2.4 F&I fairness | Logistic GLM with advisor fixed effects vs same-tier peers, Holm-adjusted; segment breakdown; time to detect | "Which advisors need a review?" |

## Run it

```bash
pip install -r requirements.txt
python data/generate.py          # synthetic ARC-shaped data → data/raw/*.csv (~4 s)
python pipeline/run_all.py       # nightly batch: all four modules → artifacts/ (~10 s)

cd web && npm install && npm run build && cd ..
uvicorn api.main:app --port 8000 # API + app on http://localhost:8000
```

For front-end development: `cd web && npm run dev` (proxies `/api` to port 8000).

`run_all.py` ends by grading itself against the planted problems:

```
PASS Store 4 close-rate flag
PASS Store 9 promise-time flag
PASS Store 10 top ageing store
PASS Obvious F&I pusher found
PASS Hidden F&I pusher found
PASS Hidden pusher missed by raw view
PASS Mix-explained advisor not flagged
PASS Uplift targeting beats blanket offer
```

## Layout

```
data/generate.py        12 stores, 5,000 service customers, 12 months (Dec 2025 – Nov 2026)
                        → stores, leads, deals, fni_advisors, customers, repair_orders, used_inventory
                        + ground_truth.json (the planted problems)
pipeline/common.py      loading, ₹ assumptions, robust stats, Holm correction
pipeline/benchmark.py   2.2
pipeline/churn.py       2.1
pipeline/days_to_sell.py 2.3 (also exports the model as JSON trees for the browser what-if)
pipeline/fni.py         2.4
pipeline/run_all.py     writes artifacts/pulse.json and runs the ground-truth checks
api/main.py             FastAPI: read-only endpoints, live what-if, T1 questions, feedback, refresh
web/                    React (Vite) T1-style app, single-file build
```

## Planted problems (so the models can be graded)

1. **Store 4 (Jaipur Sitapura)** calls leads back in ~100 min vs ~20 for metro peers → fewer appointments → close rate 7.9% vs 12.9%.
2. **Store 9 (Sikar)** misses promised delivery times on ~35% of repair orders → low service CSI → more customers lapse.
3. **Tier-2/3 stores** have naturally lower close rates. A flat "vs group average" view flags them; the peer view does not.
4. **Store 10 (Alwar)** uploads few photos and rarely interior shots; ~15% of used cars group-wide are overpriced.
5. **F&I:** FA-03-1 pushes add-ons on everyone (obvious). FA-08-2 pushes on first-time and rural buyers and looks normal in a raw report because their buyers are mostly cash, used-car customers. FA-03-2 has a high raw rate fully explained by customer mix, so the raw view wrongly flags them.
6. **Win-back pilot** (May–Sep 2026) was randomised 50/50, so the offer's true lift is measurable.

## API

| Method | Path | |
|---|---|---|
| GET | `/api/health` | as-of date + ground-truth checks |
| GET | `/api/summary` | ranked next moves + value by module |
| GET | `/api/benchmark?view=peer\|flat` | heatmap cells, root causes, trends |
| GET | `/api/benchmark/root-cause/{store_id}` | root-cause cards for a store |
| GET | `/api/churn`, `/api/churn/call-list?limit=25&store_id=` | pilot result, survival, call list with SHAP reasons |
| GET | `/api/dts`, `/api/dts/car/{vehicle_id}` | attention list, per-car explanation |
| POST | `/api/dts/whatif` | `{"vehicle_id": "V003518", "changes": {"price_to_market_pct": 0, "has_interior_photos": 1}}` |
| GET | `/api/fni`, `/api/fni/advisor/{id}` | raw vs controlled verdicts, review cards |
| GET | `/api/ask?q=` | routes the four T1 questions |
| POST | `/api/feedback` | logs what happened next (offer taken, car sold, flag cleared) for retraining |
| POST | `/api/refresh` | re-runs the nightly batch |

Interactive docs at `/docs`.

## Honest limits

- All data is synthetic. Real ARC data would come through read-only APC Open APIs; field mapping is not built.
- Days-to-sell trains on sold cars only (no survival correction for cars still on the lot).
- Only the churn module's value is holdout-proven (randomised pilot). Benchmarking and days-to-sell values are estimates until a staggered store rollout or car-level holdout runs; the F&I figure is chargeback exposure, not profit.
- ₹ assumptions live in `pipeline/common.py` (`ASSUMPTIONS`); change them and re-run the batch.
