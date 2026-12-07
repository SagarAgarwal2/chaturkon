# ARC Pulse — End-to-End Model Architecture & UI/UX Screen Specification

**Prepared for:** ARC Pulse (Dataset C Edition · `dataset final/arc_pulse.sqlite` → `pipeline/*.py` → `api/main.py` → `web/`)  
**Target Users:** Non-technical dealership leaders and floor staff (Group GM, Sales Manager, Service Advisor, Used-Car Manager, F&I Compliance Lead)  
**Design Principle:** *One screen = one plain-English headline, one clear picture, and one big yellow button to act.*

---

## 1. End-to-End Model Architecture & Workflow (Dataset C)

ARC Pulse runs beside Tekion ARC as a **read-only intelligence layer**. It never mutates core DMS tables; instead, it reads normalized dealership data in a nightly batch, separates real operational problems from customer-mix noise or small-sample luck, explains every flag in plain words, prices the gap in Indian Rupees (`₹`), and logs human actions back for future model updates.

### 1.1 System Flow Diagram

```mermaid
flowchart TD
    subgraph Data ["1. Source Data Layer (dataset final/arc_pulse.sqlite)"]
        D1["store + store_day (12 stores, 365 days, festivals, bays)"]
        D2["lead + lead_outcome (44,706 leads, 30d maturity censoring)"]
        D3["deal + fi_product (7,721 deals, 14,766 eligible F&I offers, disclosures)"]
        D4["customer + vehicle + repair_order + service_survey + service_outcome"]
        D5["used_listing + listing_snapshot + listing_outcome (6,744 cars, 39,144 snapshots)"]
    end

    subgraph Batch ["2. Nightly Batch Engine (pipeline/run_all.py)"]
        M21["2.1 churn.py: Out-of-time XGBClassifier + Logit Uplift + SHAP + KM/CoxPH"]
        M22["2.2 benchmark.py: Store-day KPIs + Tier Peer MAD-z + Funnel Logit Counterfactual"]
        M23["2.3 days_to_sell.py: Initial-Snapshot XGBRegressor + SHAP + Tree Export"]
        M24["2.4 fni.py: Deal-Clustered Binomial GLM + Peer Contrast + Holm"]
        FBIN["artifacts/feedback.jsonl (logged T1 actions)"]
        RANK["Build Ranked Actions Feed + Value Summary + 9 Truth Checks"]

        D4 --> M21
        FBIN --> M21
        M21 -->|"store_retention (₹/month)"| M22
        D1 --> M22
        D2 --> M22
        D3 --> M22
        D4 --> M22
        D5 --> M23
        D3 --> M24
        M21 --> RANK
        M22 --> RANK
        M23 --> RANK
        M24 --> RANK
    end

    subgraph Outputs ["3. Runtime Artifacts & Web Sync"]
        PJ["artifacts/pulse.json"]
        DX["artifacts/dts_xgb.json"]
        DM["artifacts/dts_model.json (220 raw trees)"]
        SYNC["web/public/ + web/dist/ synced automatically"]
    end

    subgraph Runtime ["4. FastAPI + Browser Experience"]
        API["api/main.py: /api/*, /api/dts/whatif, /api/ask, /api/feedback, /api/refresh"]
        UI["React Single-File App (6 Screens + Live Browser XGBoost Simulator)"]
    end

    RANK --> PJ
    M23 --> DX
    M23 --> DM
    PJ --> SYNC
    DM --> SYNC
    PJ --> API
    DX --> API
    DM --> API
    SYNC --> UI
    UI -->|"POST /api/feedback (with localStorage fallback)"| API
    API -->|"Append action outcome"| FBIN
```

---

### 1.2 Step-by-Step Pipeline Execution Order

The nightly batch ([pipeline/run_all.py](file:///Users/somyaupadhyay/Downloads/chatur/pipeline/run_all.py)) runs in **5 structured stages** (~5 seconds total on Dataset C):

| Stage | Script | Execution Order | Why This Order / Key Anti-Leakage Rules |
|---|---|---|---|
| **Stage 1** | [churn.py](file:///Users/somyaupadhyay/Downloads/chatur/pipeline/churn.py) | Runs **1st** | Produces `store_retention` (₹ lost per store from lapsed service customers), which Stage 2 needs to price Store 9's service-delay penalty. Uses **strictly pre-`decision_on` RO history**, cross-store group returns (`service_outcome`), out-of-time pilot split, and excludes `marketing_consent = 0`, open complaints, and already-called customers from `feedback.jsonl`. |
| **Stage 2** | [benchmark.py](file:///Users/somyaupadhyay/Downloads/chatur/pipeline/benchmark.py) | Runs **2nd** (depends on Stage 1) | Aggregates store-day metrics over the trailing 3-month window (`WINDOW_START = 2026-09-01` to `AS_OF = 2026-11-30`). Uses `lead_outcome` (`delivered_30d IS NOT NULL`) so immature `<30d` leads never tank close rate, and uses **actual survey count** (`service_survey`) in standard errors so low-survey Store 12 isn't falsely flagged. |
| **Stage 3** | [days_to_sell.py](file:///Users/somyaupadhyay/Downloads/chatur/pipeline/days_to_sell.py) | Runs **3rd** (independent) | Trains `XGBRegressor` on mature sold listings (`listed_on <= 2026-09-15`) using their **earliest snapshot** (`observed_on = listed_on`) so reactive mid-listing price cuts/photo uploads don't leak into training. Scores unsold cars on the lot (`censored == 1`) using their **latest snapshot**. Exports identical float32 trees to `dts_model.json` for zero-latency browser what-if sliders. |
| **Stage 4** | [fni.py](file:///Users/somyaupadhyay/Downloads/chatur/pipeline/fni.py) | Runs **4th** (independent) | Fits a **deal-clustered Binomial GLM** over `fi_product WHERE eligible = 1` (14,766 eligible offers across 7,721 deals) controlling for product type, financing, log price, new/used, vehicle segment, age band, first-time buyer, and rural status. Compares each advisor to same-tier peers (`Metro` vs `Tier-2/3`) with Holm-Bonferroni correction, and pairs flags with missing disclosure rates (`accepted` without `disclosure_recorded`) and cancellations. |
| **Stage 5** | [run_all.py](file:///Users/somyaupadhyay/Downloads/chatur/pipeline/run_all.py) | Runs **5th** (aggregation) | Builds the unified rupee-ranked `actions` feed, computes the 4-line `value` table, validates 9 ground-truth checks against `dataset final/ground_truth.json`, writes `artifacts/pulse.json`, and copies `pulse.json` + `dts_model.json` into `web/public/` and `web/dist/`. |

---

## 2. UX Design Philosophy for Non-Tech-Literate Dealership Users

A dealership General Manager, Service Advisor, or Used-Car Manager is **not** a data scientist. They often check numbers on a phone or desktop between customer calls, in 60-second bursts, under sales pressure. Every screen is designed around five human realities:

### 2.1 User Personas & Their Real-World Pain Points

| Role | Primary Screen | What Stresses Them Out at 9:00 AM | What the Screen Must Give Them in 5 Seconds |
|---|---|---|---|
| **Group GM / Dealer Principal** | `Today` & `Value` | *"Which fire actually costs us the most money this week, and is this software proving its worth?"* | One ranked to-do list in `₹`, one color map of all 12 showrooms, and one button to send each task to the right manager. |
| **Sales Manager** | `Stores` | *"Head office blames my town showroom for low close rate compared to Jaipur, or says our sales are down—where are we actually losing deals?"* | Fair comparison only against similar showrooms, a visual funnel showing *which step* is broken, and what happens if callbacks speed up. |
| **Service Advisor / Manager** | `Customers` | *"I have 600 cars due for service. I cannot call everyone, and discounts eat my margin. Who should I call first?"* | A short prioritized phone list of only **consent-approved customers who will actually respond to a call**, with 2–3 plain reasons and the exact offer to pitch. |
| **Used-Car Manager** | `Used cars` | *"Cars are sitting on the lot bleeding interest every day. Should I cut the price or did my team just forget to upload interior photos?"* | Which cars are overdue *for their model/year*, whether photos or price caused the delay, and instant sliders to preview days & rupees saved before changing anything. |
| **F&I Compliance Lead** | `F&I` | *"Two advisors have high add-on percentages—is one just selling financed SUVs, or is someone pressuring rural/first-time buyers without proper disclosure?"* | Side-by-side "Raw report vs Fair comparison", showing who is innocent due to car mix, who is quietly mis-selling, and missing disclosure proof. |

### 2.2 Seven Design Rules for Effortless Accessibility

1. **Zero Data-Science Jargon on Action Screens**: Never put `"SHAP"`, `"MAD z-score"`, `"Holm-adjusted"`, `"Binomial GLM"`, or `"censored"` on a button or primary headline. Write *"3 reasons they may skip service"*, *"Compared against similar Metro showrooms"*, and *"Missing consent proof on 34% of add-ons"*.
2. **One High-Contrast Action Color (`#f7e463` Yellow)**: On the calm dark-navy workspace (`#0b1433` / `#111c47`), **bright yellow is reserved exclusively for primary actions and active selection**. A non-technical user always knows: *"Look for the yellow button."*
3. **Color + Shape + Text Redundancy (Colorblind-Safe)**: Critical alerts never rely on red alone—flagged heatmap cells get a crisp white inner border (`.hm-c.flag`), values are printed inside cells, and every status uses plain words (`Outlier`, `Behind`, `In line`, `Ahead`, `Well ahead`).
4. **Large, Forgiving Tap Targets (`>= 44×44 px`)**: Every primary button, search input, tab, checkbox, and dropdown meets touch-friendly height (`44–46 px`) with clear keyboard focus rings (`2px solid #f7e463`).
5. **No Hidden Menus or Nested Hamburger Drawers**: All 6 views live in one visible top tab strip (`Today`, `Stores`, `Customers`, `Used cars`, `F&I`, `Value`). Every screen is one click away.
6. **Instant Forgiving Feedback**: Tapping any primary button immediately dims the row (`Sent ✓` / `Called ✓`), persists locally (`localStorage`) *and* logs to the server (`/api/feedback`), and flashes a plain-English confirmation banner at the bottom (`"Sent to T1 and logged"`).
7. **Indian Number Formatting Everywhere**: All rupee numbers automatically format into familiar dealership shorthand (`₹87,000`, `₹1.7 L`, `₹3.6 L`) with tabular numbers so columns align cleanly.

---

## 3. Global Navigation Shell (Present on Every Screen)

```
+---------------------------------------------------------------------------------------------------+
| [Pulse Icon] ARC Pulse                              [ Ask Pulse, e.g. Why is Store 4 below... ] [Ask] |
|              beside Tekion ARC · data as of 30 Nov 2026                                           |
+---------------------------------------------------------------------------------------------------+
| [ Today ]  [ Stores ]  [ Customers ]  [ Used cars ]  [ F&I ]  [ Value ]                           |
+---------------------------------------------------------------------------------------------------+
| (On Today or after unknown query:)                                                                |
| [ "Who should we call this week?" ] [ "Why is Store 4 below its peers?" ] [ "Which cars..." ] [ "Which advisors..." ] |
+---------------------------------------------------------------------------------------------------+
```

### Global Controls & Exact Functionality

| Control | Visual Style | What the User Experiences | Underlying Functionality |
|---|---|---|---|
| **Search Input (`#ask-input`) + Yellow `Ask` Button** | `44px` tall dark input + yellow submit button | User types any everyday question (*"store 9 late"*, *"ageing cars"*, *"who to call"*, *"f&i review"*) and presses Enter or `Ask`. | `submitAsk(ask)` in `App.jsx` runs regex intent matching (`route(q)`): detects `store <N>` or keywords (`advisor/f&i`, `car/stock/photo`, `call/churn`, `peer/store`, `value/roi`) and switches directly to the target tab + `focusStore`. If unrecognized, displays a gentle hint + shows the 4 starter chips. |
| **4 Question Chips** | Pill buttons (`36px` tall, `1px` border) | Users who don't want to type simply tap one of the 4 common questions. | Sets the input text to that question and immediately calls `submitAsk(q)` to jump to the corresponding screen. |
| **6 Navigation Tabs** | Horizontal tab bar with yellow underline on active tab | Clicking any tab switches the workspace without page reloads or lost filter state. | Updates React `view` state, syncs URL hash (`#stores`, `#customers`, etc.) via `history.replaceState`, and smoothly scrolls to top. |

---

## 4. Screen-by-Screen UI/UX Blueprint & Button Directory

### Screen 1: `Today` — Morning Control Room (Landing Screen)

**Who uses it:** Group GM / Dealer Principal  
**Pain point solved:** Replaces 4 separate month-end PDF reports with a single 30-second Monday briefing ranked by money at stake.

#### Visual Layout Wireframe
```
+---------------------------------------------------------------------------------------------------+
| HEADLINE: "8 moves for this week. The biggest: Store 4 is leaving about ₹1.4 L a month on the      |
|            table by calling leads back late."                                                     |
+---------------------------------------------------------------------------------------------------+
| [ Store gap to peers ]   [ Customers worth a call ]   [ Cars past forecast ]   [ Advisors to review ] |
|   ₹1.7 L                   98 (consented)               59 of 576                3                |
|   gross a month            due in 60 days               ₹32,601/day holding      1 hidden in raw  |
+---------------------------------------------------------------------------------------------------+
| LEFT PANEL (58% width): Store Weather Map        | RIGHT PANEL (42% width): Next moves, ranked by ₹ |
| "Every store, every KPI, against its true peers" |                                                  |
| [ Open the hub -> ]                              | 1. 2.2 Benchmarking · Sales manager    ₹1.4 L  |
|                                                  |    Store 4: leads wait 47 min...    [Send to T1] |
| Metro peers:                                     | 2. 2.3 Days-to-sell · Used-car mgr     ₹3.6 L  |
|   Store 1  [ ][ ][ ][ ][ ][ ]                    |    Fix 59 ageing listings           [Send to T1] |
|   Store 4  [R][R][ ][R][ ][ ]  <-- white border  | 3. 2.1 Churn · Service advisor         ₹87,000 |
| Tier-2/3 peers:                                  |    Call 25 consented persuadables   [Send to T1] |
|   Store 9  [ ][ ][ ][ ][R][ ]                    | 4. 2.4 F&I · Compliance lead             Risk    |
|   Store 12 [ ][ ][ ][ ][ ][ ]  (not red!)        |    Review Shalini E. (FA-08-2)      [Send to T1] |
+---------------------------------------------------------------------------------------------------+
| BOTTOM STRIP: "How a flag becomes a next move": [1.Read] -> [2.Govern] -> [3.Predict] -> ...     |
+---------------------------------------------------------------------------------------------------+
```

#### Every Button & Interactive Element on `Today`

| Element | Where | Visual Affordance | What Happens for User | Technical Functionality |
|---|---|---|---|---|
| **4 Top KPI Summary Tiles** | Top band | Card with subtle border; yellow border on hover (`cursor: pointer`) | Tapping any tile jumps straight to that department's deep-dive screen (`Stores`, `Customers`, `Used cars`, or `F&I`). | `onClick={() => go(f.view)}` switches active tab and scrolls to top. |
| **`Open the hub ->` link** | Top-right of Heatmap panel | Bold yellow text link | Opens the full 9-KPI `Stores` benchmarking view. | `onClick={() => go("stores")}`. |
| **Compact Heatmap Cells** | Left panel grid | Colored rectangles (blue/teal/slate/yellow/red + white outline on outliers). Hover shows native tooltip with exact numbers. | Tapping any colored cell jumps directly to `Stores` pre-focused on **that exact store** (so the GM can inspect *why* Store 4 or Store 9 is red). | `onPick={(sid) => go("stores", sid)}` sets `focusStore = sid` and switches `view` to `"stores"`. |
| **Action Row Title/Text** | Right panel list items | Clickable left column of each ranked move (`hover` turns title yellow) | Clicking the text opens the underlying module screen (and focuses the right store for store flags) so the GM can inspect the proof before delegating. | `go(MOD[a.module], storeIdFromRef)`. |
| **`Send to T1` / `Sent ✓` Button** | Right edge of each action row | Small yellow button (`36px`). Changes to dimmed outline button `Sent ✓` when clicked. | Sends that task into T1 for the named owner (Sales Manager, Service Advisor, etc.) and grays out the row so the GM doesn't assign it twice. | `markDone(a.ref)` updates React `done` map, saves to `localStorage["pulse-done"]`, calls `POST /api/feedback` (`{card_id: a.ref, outcome: "sent_to_t1"}`) → appends to `artifacts/feedback.jsonl`, and triggers bottom toast notification. |

---

### Screen 2: `Stores` — Cross-Store Benchmarking Hub (Module 2.2)

**Who uses it:** Group GM & Sales/Service Managers  
**Pain point solved:** Stops unfair "Metro vs Small-Town" comparisons and prevents managers from wasting time on sample-size noise (like Store 12 having only 11 service surveys).

#### Visual Layout Wireframe
```
+---------------------------------------------------------------------------------------------------+
| HEADLINE: "Store 4 converts like its peers once buyers walk in. It loses them before that,       |
|            waiting 47 minutes to call back."                                                      |
+---------------------------------------------------------------------------------------------------+
| LEFT PANEL (55%): Store × 9 KPIs Heatmap         | RIGHT COLUMN (45%): Selected Cell + Root Cause |
| Header: "12 real outliers"  [True peers | Group avg] | +----------------------------------------+ |
|                                                  | | Jaipur · Metro · Mid                   | |
| Metro peers:   Reply Appt Show Close S-CSI ...   | | Store 4 · Sitapura                     | |
|   Store 1..6   numbers inside every cell         | | Close rate: 5.5% (peer median 9.5%)    | |
| Tier-2/3 peers:                                  | +----------------------------------------+ |
|   Store 7..12  Store 9 Late cars [34.9%] (RED)   | | ACTION CARD:                           | |
|                                                  | | Why is Store 4 below its peers? ₹1.4 L | |
| Legend: [Well ahead][Ahead][In line][Behind][Outlier] | | 1. 78% of gap at appointment step...   | |
| (If Group avg selected: explains false flags!)   | | 2. Logged leads wait median 47 min...    | |
|                                                  | | What if: Answer at 22 min -> +3.1 cars | |
|                                                  | | Next move · Sales manager  [Send to T1]| |
+---------------------------------------------------------------------------------------------------+
| BOTTOM SPLIT (shown when selected store has a close-rate root cause):                             |
| LEFT: Funnel Dumbbell Chart                      | RIGHT: 11-Month Mature Trend LineChart         |
|  Appointment rate   [Store 4 ●-----● Peers]      |  Store 4 (thick yellow) vs Peer median (teal)  |
|  Show rate          [Store 4 ●● Peers]           |  & grey peer lines (proves chronic process)    |
|  Close after visit  [Store 4 ●● Peers]           |                                                |
+---------------------------------------------------------------------------------------------------+
```

#### Every Button & Interactive Element on `Stores`

| Element | Where | Visual Affordance | What Happens for User | Technical Functionality |
|---|---|---|---|---|
| **`True peers` / `Group average` Segmented Toggle** | Top-right of Heatmap | Two-part pill switch; active option turns solid yellow | **Main teaching moment:** Default is `True peers` (Metro vs Metro, Town vs Town). Tapping `Group average` switches colors to show what a naive flat report gets wrong (e.g., falsely blaming Store 12 on CSI despite tiny survey count, while blurring Store 4). | `setView("peer" \| "flat")` switches cell coloring between `c.severity_peer`/`c.flag_peer` and `c.severity_flat`/`c.flag_flat`, and reveals the `flat_view_false_flags` explanation note below the legend. |
| **108 Store × KPI Heatmap Cells (`12 × 9`)** | Inside Heatmap | Numeric value inside color-coded button; hovered cell gets crisp border; active store name turns yellow | Clicking *any* cell selects that store and KPI on the right panel—showing its exact definition, peer median, and either its plain-English Root Cause Card or a reassuring `"Nothing to fix here"` card. | `onPick(sid, kpiKey)` updates `pick = {store: sid, kpi: kpiKey}` and `focusStore = sid`, filtering `benchmark.root_causes` and recalculating the 11-month peer trend lines via `useMemo`. |
| **`Send to T1` Button (on Root Cause ActionCard)** | Bottom-right of ActionCard | Primary yellow button (`44px` tall) | Assigns the store fix (e.g. 15-min callback SLA or bay-load promise quoting) to the Sales or Service Manager. | `markDone(r.id)` logs `{card_id: r.id, outcome: "sent_to_t1"}` to `/api/feedback` + `localStorage`. |
| **Trend LineChart Crosshair Hover** | Bottom-right chart | Hovering anywhere across months snaps a vertical line + floating tooltip box | Lets a manager check whether a drop happened in one bad festival month or persisted all year. | Mouse `X` coordinate maps to nearest month index in `charts.jsx`, rendering SVG circles and `.tip` values for active store vs peer median. |

---

### Screen 3: `Customers` — Service Churn & Win-Back Call List (Module 2.1)

**Who uses it:** Service Manager & Service Advisors  
**Pain point solved:** Replaces cold-calling random service reminders with a consented, ranked phone list of customers who will genuinely return *only if reached out to*.

#### Visual Layout Wireframe
```
+---------------------------------------------------------------------------------------------------+
| HEADLINE: "Owners drift away when the warranty ends. A well-timed offer brings back 19 in 100     |
|            of the right customers, and almost 2 of the rest."                                     |
+---------------------------------------------------------------------------------------------------+
| LEFT PANEL: Retention Over Time (Kaplan-Meier)   | RIGHT PANEL: What the Fair Pilot Proved        |
|  Line chart: 0 to 84 months since purchase       |  Offer group (all):      [████████░░] 84.4%    |
|  Vertical dashed lines at "3 yr" and "5 yr"      |  Holdout group (all):    [███████░░░] 79.7%    |
|  Yellow curve (Standard) vs Teal (Extended)      |  Offer (post-warranty):  [██████░░░░] 65.1%    |
|                                                  |  Holdout (post-warranty):[█████░░░░░] 49.6%    |
|                                                  |  [ +17 pts top 30% ]   [ +2 pts everyone else ]|
+---------------------------------------------------------------------------------------------------+
| LEFT PANEL: 60-Day Due Breakdown (Stacked Bar)   | RIGHT PANEL: What Drives Drop-Off              |
|  [Yellow Persuadable][Teal Sure][Slate Hard][Red DND] | Distance (+10 km):  22% more likely to leave  |
|  - Persuadable (98)  - Sure thing (457)          |  Uses dealer app:   26% less likely            |
|  - Hard to win (76)  - Do not disturb (188)      |  Extended warranty: 42% less likely            |
+---------------------------------------------------------------------------------------------------+
| BOTTOM FULL-WIDTH PANEL: Call List This Week                        [ Store: All stores v ]       |
| Customer        | Why they may not come back   | Offer to make          | Risk | Lift   | Gain  |  |
| C04424 · Store 7| • Warranty ended 5 mo ago    | Post-warranty care plan| 49%  | +20 pts| ₹1,851|[Mark called] |
|                 | • Scored last visit 75/100   |                        |      |        |       |  |
+---------------------------------------------------------------------------------------------------+
```

#### Every Button & Interactive Element on `Customers`

| Element | Where | Visual Affordance | What Happens for User | Technical Functionality |
|---|---|---|---|---|
| **`Store` Filter Dropdown (`#cl-store`)** | Top-right of Call List panel | Native `<select>` (`40px` tall) listing `All stores` + stores present in call list | A Service Advisor at Store 7 picks `"Store 7"` to see only their own showroom's customers to call today. | `setStore(Number(e.target.value))` filters `ch.call_list` in memory (showing top 25 consented, uncalled `Persuadable` rows). |
| **Retention Chart Hover** | Top-left Survival chart | Interactive crosshair tooltip at 3-month ticks | Shows exact % of owners still servicing at month 12, 24, 36, 48, 60, etc. | `LineChart` in `charts.jsx` snaps to nearest `x` in `ch.survival_curves`. |
| **`Mark called` / `Called ✓` Button** | Rightmost column of each customer row (or bottom of stacked mobile card) | Small yellow button (`36px` tall); turns dimmed outline `Called ✓` on tap | Records that the advisor called this customer so nobody else on the team calls them again—and excludes them on the next nightly batch! | `markDone("call-" + c.customer_id, "called")` updates `localStorage`, sends `POST /api/feedback` (`outcome: "called"`), and `pipeline/churn.py` checks `feedback.jsonl` on next run to suppress already-called customers from `call_list`. |

> **Mobile Floor-Staff Design:** Below `600px` screen width, the wide table automatically collapses into clean vertical phone cards (`.tbl.stack`) with labeled rows (`Customer`, `Why`, `Offer`, `Risk`, `Offer lift`, `Gain`) and a full-tap `Mark called` button so an advisor can work straight from a smartphone.

---

### Screen 4: `Used cars` — Lot Ageing Explainer & Live What-If Simulator (Module 2.3)

**Who uses it:** Used-Car Manager  
**Pain point solved:** Shows *why* a specific car is sitting on the lot—without blindly telling the manager to slash prices when the real issue is missing photos or an incomplete listing.

#### Visual Layout Wireframe
```
+---------------------------------------------------------------------------------------------------+
| HEADLINE: "59 cars have sat longer than they should. At Store 10 the cause is the listing..."      |
+---------------------------------------------------------------------------------------------------+
| LEFT COLUMN (35%): Needs attention today [Store: All v] | RIGHT COLUMN (65%): Selected Car Details |
| Scrollable list of overdue cars (sorted by ₹ at risk):  | +--------------------------------------+ |
| +--------------------------------------------------+ |  | Store 10 · V006267 · Listed ₹8.4 L   | |
| | > 2020 Popular Hatchback (Selected - yellow rim) | |  | 52 days on lot (18 past normal)      | |
| |   Store 10 · V006267                             | |  | [======RED ON LOT======|34d BP|79d FC]| |
| |   52 d on lot · normal 34 d  |  Price vs market  | |  | Why slow (bars in +days):            | |
| +--------------------------------------------------+ |  |  Price vs market (+8%)     [████] +9 d| |
| |   2019 Mid Sedan                                 | |  |  No interior photos        [███ ] +5 d| |
| +--------------------------------------------------+ |  +--------------------------------------+ |
|                                                      |  | WHAT IF?       [Reset] [Apply best practice] |
|                                                      |  |  Price vs market: [---●---] +8%       |
|                                                      |  |  Photos:          [----●--] 11        |
|                                                      |  |  Listing complete:[-----●-] 78%       |
|                                                      |  |  Photo quality:   [---●---] 3/5       |
|                                                      |  |  [✓] Interior photos                  |
|                                                      |  |  RESULT BOX:                          |
|                                                      |  |  13 fewer days | ₹15,126 saved | [Send fix to used-car manager] |
|                                                      |  +--------------------------------------+ |
+---------------------------------------------------------------------------------------------------+
| BOTTOM FULL-WIDTH BAR CHART: Holding cost still to come on flagged cars, by store (Store 10 top)  |
+---------------------------------------------------------------------------------------------------+
```

#### Every Button, Slider & Interactive Element on `Used cars`

| Element | Where | Visual Affordance | What Happens for User | Technical Functionality |
|---|---|---|---|---|
| **`Store` Filter Dropdown (`#car-store`)** | Top-right of left car list | Native `<select>` | Filters overdue cars to one showroom and auto-selects the top flagged car in that store. | `setStore(s)` filters `d.flagged`, finds first matching `vehicle_id`, and sets `vid` + resets slider state `lv`. |
| **Car Selection List Buttons (`.carlist`)** | Left scrollable panel | Card buttons (`10px` padding); active car gets solid yellow border | Lets the manager tap through overdue cars in priority order (`₹` at risk). | `setVid(c.vehicle_id)` switches active car; `useEffect` resets `lv` sliders to that car's latest snapshot features (`car.features`). |
| **4 Range Sliders (`Price vs market`, `Photos`, `Listing complete`, `Photo quality`) + `Interior photos` Checkbox** | Inside `What if?` panel | Yellow-accented sliders (`28px` touch height) + `22×22px` checkbox (`44px` hit target) | Dragging any slider or toggling interior photos **immediately** moves the yellow `"With your changes"` marker on the timeline and updates `"X fewer days"` and `"₹Y holding cost saved"`. | Runs `predict(x)` in `util.js` (`makePredictor`) **directly inside the browser**, traversing the 220 XGBoost trees from `dts_model.json` using `Math.fround()` (matching server-side `POST /api/dts/whatif` to `4e-05` days). |
| **`Apply best practice` Button** | Top-right of `What if?` | Small solid yellow button | One-tap shortcut for non-tech users who don't want to drag 5 sliders—sets photos to 24, interior to ON, completeness to 95%, quality to 4/5, and price at market (without raising an already-discounted price). | Sets `lv` to `{...bp, price_to_market_pct: Math.min(car.features.price_to_market_pct, 0)}`. |
| **`Reset` Button** | Next to `Apply best practice` | Small outline button | Reverts all sliders back to the car's actual listing today. | Restores `lv` from `car.features`. |
| **`Send fix to used-car manager` / `Sent ✓` Button** | Inside the dark Result Box | Large yellow primary button (`44px` tall) | Dispatches the recommended listing action into T1 and marks the vehicle handled. | `markDone("car-" + car.vehicle_id, "listing_fix_sent")` saves locally and calls `POST /api/feedback`. |

---

### Screen 5: `F&I` — Fair Add-On Compliance Auditor (Module 2.4)

**Who uses it:** F&I Compliance Lead  
**Pain point solved:** Stops compliance teams from falsely accusing advisors whose customers simply buy financed SUVs, while catching advisors who quietly push add-ons onto cash, rural, or first-time buyers without proper disclosure.

#### Visual Layout Wireframe
```
+---------------------------------------------------------------------------------------------------+
| HEADLINE: "A raw attach-rate report flags the wrong advisors. Compared like for like, 3 need a    |
|            review, and one of them never shows up in the raw numbers."                            |
+---------------------------------------------------------------------------------------------------+
| LEFT PANEL: Same advisors, two verdicts          | RIGHT PANEL: Selected Advisor Review Card      |
|  Slope Chart:                                    |  +------------------------------------------+ |
|   Raw view (left) ---------> Like-for-like (right)|  | Review Shalini E. (FA-08-2), Store 8 · Kota| |
|   Red lines: flagged advisors                    |  | 1.9x add-on odds of peer advisor         | |
|   Yellow line: raw-only false alarm (FA-03-2!)   |  | 1. Attaches on 40% vs 27% expected       | |
|   Grey lines: normal advisors                    |  | 2. Excess sits with rural & age 60+      | |
|   [Red horizontal dashed "flag line"]            |  | 3. 34% missing disclosure; 10% cancelled   | |
|   ("tap a coloured line")                        |  | Note: Raw view misses this (looks normal!) | |
|                                                  |  | Next move · Compliance lead   [Send to T1] | |
|  Note below: lists raw false alarms (FA-03-2...) |  +------------------------------------------+ |
+---------------------------------------------------------------------------------------------------+
| BOTTOM LEFT: Actual vs Expected by Buyer Group   | BOTTOM RIGHT: Detection Speed & Group Fairness |
|  First-time buyers   [Expected ●---● Actual]     |  [ February 2026 ] vs [ never ]                |
|  Rural customers     [Expected ●----● Actual]    |  like-for-like view    raw attach-rate report  |
|  Age 60+             [Expected ●-----● Actual]   |  Group fairness: Rural 1.1x, First-time 1.0x |
|  Everyone else       [Expected ●● Actual]        |  Missing disclosure & ₹38k/mo chargeback risk  |
+---------------------------------------------------------------------------------------------------+
```

#### Every Button & Interactive Element on `F&I`

| Element | Where | Visual Affordance | What Happens for User | Technical Functionality |
|---|---|---|---|---|
| **Colored Advisor Slope Lines** | Inside `SlopeStrip` SVG | Thick red/yellow lines (`2.2px`, `3.5px` when selected, `cursor: pointer`) with endpoint circles & names | Tapping any highlighted advisor (either a true controlled flag like `FA-08-2` / `FA-03-1`, or a cleared raw false alarm like `FA-03-2`) updates the right-hand card, the bottom-left buyer breakdown, and the detection-speed box. | `onPick(a.advisor_id)` updates `pick` state; if `pick` is a cleared advisor (`FA-03-2`), the right column shows a clear reassurance card (`"Not flagged once customer mix is accounted for"`). |
| **`Send to T1` Button (on Review ActionCard)** | Bottom-right of Review Card | Primary yellow button (`44px` tall) | Opens a human deal-jacket audit in T1 for the F&I compliance lead—**never** issues an automated penalty or sanction. | `markDone(card.id, "review_opened")` persists to `localStorage` and `POST /api/feedback`. |

---

### Screen 6: `Value` — Honest ROI, Ground-Truth Proof & Editable Assumptions

**Who uses it:** Group GM / Finance Controller / Project Evaluators  
**Pain point solved:** Answers *"Is this proven or just an estimate? What happens if our dealership's margin or holding cost is different?"*

#### Visual Layout Wireframe
```
+---------------------------------------------------------------------------------------------------+
| HEADLINE: "No magic ROI. Each module owns one line of group gross profit and proves its lift..."  |
+---------------------------------------------------------------------------------------------------+
| LEFT PANEL: Rupees by module (bar list)          | RIGHT COLUMN:                                  |
|  2.3 Days-to-sell [██████████] ₹3.6 L            |  [Planted problems / checks found]             |
|    [Estimate: prove with car holdout]            |   ✓ Store 4 close-rate flag                    |
|  2.2 Benchmarking [█████     ] ₹1.7 L            |   ✓ Store 9 promise-time flag                  |
|    [Estimate: prove with staggered rollout]      |   ✓ Store 12 small-sample CSI not peer-flagged |
|  2.1 Churn        [███       ] ₹87,000           |   ... (9/9 PASS)                               |
|    [Holdout-proven] (Teal badge!)                |  [Assumptions behind every ₹]                  |
|  2.4 F&I fairness [█         ] ₹38,227           |   Service margin: 45% | Kept: 2 visits × 3 yrs |
|    [Exposure, not profit] (Red bar!)             |   Holding cost: 0.08%/day | Good: 24 photos    |
+---------------------------------------------------------------------------------------------------+
| BOTTOM STRIP: Rollout Roadmap ("Now -> Pilot -> Group -> 100+ rooftops")                          |
+---------------------------------------------------------------------------------------------------+
```

---

## 5. Practical UX Improvements Recommended for the Next Frontend Pass

To make the current React implementation (`web/src/`) even friendlier for non-tech-literate dealership staff while preserving its clean visual design:

1. **Hide Internal Module Codes from Navigation Tabs**: Replace `Stores 2.2`, `Customers 2.1`, `Used cars 2.3`, `F&I 2.4` tags in `App.jsx` with plain business labels (`Stores`, `Service Calls`, `Used Cars`, `F&I Audit`)—non-tech users shouldn't have to wonder what `2.1` or `2.4` means.
2. **Add an Undo Option on `Sent ✓` / `Called ✓`**: Right now clicking `Send to T1` is one-way (`done[id] = true`). Allowing a second click (or an `Undo` link inside the toast) prevents anxiety if a manager taps the wrong row on mobile.
3. **Add a Visible `"Refresh Data"` Action for Managers**: `api/main.py` already provides `POST /api/refresh` (`re-runs pipeline/run_all.py`), but there is no button for it in the UI header or `Value` tab. Adding a secondary `"Run nightly refresh"` button in `Value` (disabled with spinner while running) lets a GM re-price all cards after editing `ASSUMPTIONS` or logging feedback.
4. **Fix Dynamic Metric Copy on `Stores.jsx` False-Flag Note**: Currently `Stores.jsx` line 114 hardcodes `"close rate"` when describing `flat_view_false_flags`; on Dataset C, Store 12's false flag is `service_csi`. Reading `b.kpis.find(k => k.key === f.kpi).label` fixes this cleanly.
5. **Surface Consent & Disclosure Counts Visually**: Dataset C tracks `suppressed_no_consent` (`125`), `suppressed_open_complaint` (`68`), and `missing_disclosure_pct` per advisor (`46.7%` on `FA-03-1`, `34.4%` on `FA-08-2`). Displaying a small plain-English note above the `Customers` call list (*"125 customers hidden due to no marketing consent; 68 paused for open complaints"*) builds huge trust with compliance-conscious managers.
6. **Add Plain-English Tooltips / Subtitles for Remaining Technical Words**: Replace `"Risk model AUC 0.71"` on `Customers.jsx` with `"Accuracy score: 71/100 on future months (0.71 AUC)"` and `"z-score, Holm-adjusted"` on `Fni.jsx` with `"How unusual after checking all 28 advisors fairly"`.

---

## 6. UI-to-Backend Traceability Matrix

| UI Action / Control | File | Data Source / Endpoint | Pipeline Origin (`pipeline/*.py`) |
|---|---|---|---|
| Initial boot load | `App.jsx` | `pulse.json` + `dts_model.json` | `run_all.py` + `days_to_sell.py` |
| Ask bar & 4 prompt chips | `App.jsx` | Client `route()` (or `GET /api/ask`) | Maps question to module tab + store |
| Heatmap `True peers` / `Group avg` | `Stores.jsx` | `benchmark.cells` + `flat_view_false_flags` | `benchmark.py` (`score()`) |
| Store drilldown & driver tree | `Stores.jsx` | `benchmark.root_causes` + `close_rate_trend` | `benchmark.py` (`close_rate_driver_tree`, `response_time_counterfactual`) |
| Service survival & pilot bars | `Customers.jsx` | `churn.survival_curves` + `churn.pilot` + `churn.hazards` | `churn.py` (`survival()`, out-of-time pilot) |
| Service call list & `Mark called` | `Customers.jsx` | `churn.call_list` → `POST /api/feedback` | `churn.py` (`live_snapshot()` + `load_feedback()`) |
| Used-car sliders & `Apply best practice` | `Cars.jsx` | `util.js` `makePredictor(dts_model.json)` (or `POST /api/dts/whatif`) | `days_to_sell.py` (220 XGBoost trees) |
| F&I slope chart & buyer slices | `Fni.jsx` | `fni.advisors` + `fni.cards` + `fni.time_to_detect` | `fni.py` (deal-clustered Binomial GLM on `fi_product`) |
| `Send to T1` / `Send fix` | `App.jsx`, `Cars.jsx` | `POST /api/feedback` + `localStorage` | Logged to `artifacts/feedback.jsonl` |
| ROI table & truth checks | `Value.jsx` | `value` + `meta.checks` + `meta.assumptions` | `run_all.py` + `common.py` |
