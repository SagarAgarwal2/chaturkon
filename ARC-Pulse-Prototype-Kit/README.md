# ARC Pulse · Pre-model casebook and synthetic database

This fixture follows Team SS's Chatushkon presentation. Benchmarking is the hub. Service retention, used-car ageing and F&I are the other three Theme 2 modules. Acquisition extends the leads and CRM data that feed the benchmarking hub.

## What to open

- arc_pulse.sqlite — populated relational database. Open it in a SQLite viewer or with the Python sqlite3 module.
- cases.psv — 20 curated cases, separated by the pipe character. Each includes evidence, a competing explanation, a decision check, an action owner, an outcome and a source or hypothesis label.
- schema.sql, generate.py and checks.sql — schema, seeded generator and data checks. Run `python3 generate.py` from this folder to regenerate the database on Python 3.9 or newer.
- examples.sql — read-only exploratory queries.

## Regional assumptions

The dataset represents 12 fictional rooftops across Jaipur, Jodhpur, Kota, Ajmer, Sikar and Bhilwara, with two placeholder brand families across the six markets. It covers December 2025 through November 2026 and includes an explicit festive window. Some existing owners have a service history event before December 2025. Distances, language, channels, dealership volume, workshop capacity, prices in rupees and product choices are generated inputs. The distributions reflect design assumptions and do not estimate real behavior in any city. The dataset uses IDs and contains no names, phone numbers or real customer records.

## Turn a complaint into a decision

1. Define the event and its decision date. Use the customer vehicle for service, original lead for conversion, listing for ageing, and eligible deal and product for F&I.
2. Establish a comparable baseline. Match sales leads by source, period, brand and market type where sample size permits. Compare used stock by segment, age, mileage and region. Compare F&I by payment method and eligibility. Always display the denominator.
3. Record the observed signals and a competing explanation. An overdue visit may be a sister-store visit. A high attach rate may reflect a finance-heavy book. A price gap may reflect a different condition grade.
4. Apply a verification check before assigning an action. Use the case catalog as a versioned checklist and log the reviewer decision and reason. Send a human review for weak evidence or a consequential F&I flag.
5. Record execution, then wait for the outcome window. A booked appointment and a completed repair order are separate events. Do not count an open acquisition lead or unsold inventory as a final loss.
6. Review outcomes before changing the decision rules. Separate the effect of an intervention from the risk of the outcome. Compare mature randomized offer and holdout groups for service. Retain reviewer overrides and failed actions for later evaluation.

The decision log includes eight illustrative, populated examples. Store the structured evidence and reviewer outcome, rather than relying on a model to remember an earlier explanation. Start with the casebook and SQL checks. When you add a model, connect it to the same definitions and checks and evaluate it on a later time window.

## Acquisition playbook

| What the buyer states | Action to test | Check |
| --- | --- | --- |
| Needs a car soon and the exact variant is unavailable | Give a reliable ETA, offer a stock alert or discuss an acceptable alternative | Track quote, test drive and delivered sale separately |
| Is comparing EMI and running costs today | Give an itemized on-road quote and compare costs using stated usage | Test quote-to-drive and delivery rates by lead source |
| Expects a longer commute, family change or replacement later | Record the stated horizon and request a date for a follow-up | Count requalification separately from immediate conversion |
| Entered through one rooftop and bought at another | Credit group acquisition and retain the original source | Attribute the deal only once |
| Has opted out of marketing | Keep outbound campaign suppressed | Track opt-out compliance independently from sales outcomes |

## Label and feature rules

| Subject | Available at decision time | Outcome |
| --- | --- | --- |
| Service cycle | Prior completed jobs and surveys, warranty state as of decision, existing appointments, stated preferences | Any group repair order from the decision date through 30 days after the service due date. After-cutoff cycles remain NULL. |
| Acquisition | Lead source, timestamp, stated needs. Response delay and test-drive status are usable only once observed. | Delivered vehicle at any group rooftop within 30 days. Leads without full observation remain NULL. |
| Used inventory | Latest listing snapshot by decision date and contemporaneous regional reference | Days from listing to sale, or age at cutoff with a censoring flag. |
| F&I | Eligible and offered products, payment type and disclosure evidence available at review time | Reviewer disposition. Cancellation is a later signal, with a mature window needed for comparisons. |

Keep fixture_truth for scenario acceptance testing only. Keep current lead status, post-decision repair orders, later listing snapshots, F&I cancellations and reviewer outcomes out of historical feature snapshots. Use the simulated service experiment arm and action costs for evaluation. Offer effects and injected flags are generator assumptions. They cannot establish business ROI or model accuracy on a real dealership.

## Source context and scope

- J.D. Power's 2023 India CSI study motivates modeling pre-service communication and advisor actions. https://www.jdpower.com/business/press-releases/2023-india-customer-service-index-csi-study
- Ipsos's 2020 India mystery-shopping study motivates missed digital enquiries, response delays and test-drive follow-ups. Treat it as a historical example. https://www.ipsos.com/en-in/automakers-not-100-digitally-ready
- Google–Kantar buyer research, reported by Autocar India in December 2026, motivates modeling customers who reach a showroom with a shortlist and specific questions. https://www.autocarindia.com/auto-features/google-kantar-study-shows-effect-of-ai-on-the-car-buying-process-441377
- FADA's October 2026 release provides context for seasonal demand and new passenger-vehicle stock. The reported 43–45 days is a new-stock measure and does not calibrate the used-car listing duration in this fixture. https://files.tijorifinance.com/india/industrybody/3/07112026/fada_automobile_2026-11_vr_55.pdf
- IRDAI's FY 2024–25 annual report discusses disclosure and unfair-business-practice grievances against life insurers. That evidence motivates the review design without establishing the prevalence of dealership F&I issues. https://www.lifeinscouncil.org/component/IRDAI%20Annual%20Report%202024-25.pdf#page=106

This is a pre-model fixture. Live Tekion field mappings and internal dealership incident records are pending. Before a pilot, expand the fixture with dealership-approved data definitions, multi-event prospect histories, business-hour clocks, changes in consent, verified lost reasons, available workshop slots, contemporaneous vehicle-comparable records and reviewed F&I outcomes. The current fixture uses one simulated lead per prospect and one cycle per existing owner.
