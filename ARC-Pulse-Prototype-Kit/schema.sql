PRAGMA foreign_keys=ON;
CREATE TABLE case_catalog(id TEXT PRIMARY KEY, module TEXT, situation TEXT, signals TEXT, alternative TEXT, decision_check TEXT, owner TEXT, action TEXT, outcome TEXT, source TEXT);
CREATE TABLE store(id INTEGER PRIMARY KEY, city TEXT, market_type TEXT, brand TEXT, bays INTEGER);
CREATE TABLE advisor(id INTEGER PRIMARY KEY, store_id INTEGER REFERENCES store, roster_number INTEGER, UNIQUE(id,store_id));
CREATE TABLE store_day(store_id INTEGER REFERENCES store, day TEXT, festival INTEGER, planned_bays INTEGER, PRIMARY KEY(store_id,day));
CREATE TABLE customer(id INTEGER PRIMARY KEY, home_store_id INTEGER REFERENCES store, language TEXT, preferred_channel TEXT, marketing_consent INTEGER CHECK(marketing_consent IN (0,1)), distance_km INTEGER);
CREATE TABLE vehicle(id INTEGER PRIMARY KEY, customer_id INTEGER REFERENCES customer, segment TEXT, fuel TEXT, warranty_expiry TEXT);
CREATE TABLE lead(id INTEGER PRIMARY KEY, customer_id INTEGER REFERENCES customer, store_id INTEGER REFERENCES store, created_on TEXT, source TEXT, stated_need TEXT, purchase_horizon_days INTEGER, first_response_min INTEGER, test_drive_on TEXT, desired_variant_unavailable INTEGER, current_status TEXT);
CREATE TABLE lead_contact(lead_id INTEGER REFERENCES lead, contact_on TEXT, delay_min INTEGER, purpose TEXT, trigger_type TEXT, PRIMARY KEY(lead_id,contact_on,delay_min));
CREATE TABLE deal(id INTEGER PRIMARY KEY, lead_id INTEGER UNIQUE REFERENCES lead, store_id INTEGER REFERENCES store, advisor_id INTEGER REFERENCES advisor, delivered_on TEXT, payment TEXT, gross_inr INTEGER, FOREIGN KEY(advisor_id,store_id) REFERENCES advisor(id,store_id));
CREATE TABLE fi_product(deal_id INTEGER REFERENCES deal, product TEXT, eligible INTEGER, offered INTEGER, accepted INTEGER, disclosure_recorded INTEGER, cancelled_on TEXT, PRIMARY KEY(deal_id,product), CHECK(accepted<=offered AND offered<=eligible));
CREATE TABLE service_cycle(vehicle_id INTEGER PRIMARY KEY REFERENCES vehicle, decision_on TEXT, due_on TEXT, followup_end TEXT, experiment_arm TEXT, prefers_weekend INTEGER);
CREATE TABLE appointment(vehicle_id INTEGER REFERENCES vehicle, booked_on TEXT, scheduled_on TEXT, status TEXT, PRIMARY KEY(vehicle_id,scheduled_on));
CREATE TABLE repair_order(vehicle_id INTEGER REFERENCES vehicle, store_id INTEGER REFERENCES store, completed_on TEXT, job_type TEXT, invoice_inr INTEGER, complaint_noted INTEGER, PRIMARY KEY(vehicle_id,completed_on));
CREATE TABLE service_survey(vehicle_id INTEGER REFERENCES vehicle, received_on TEXT, score INTEGER CHECK(score BETWEEN 1 AND 5), PRIMARY KEY(vehicle_id,received_on));
CREATE TABLE service_action(vehicle_id INTEGER PRIMARY KEY REFERENCES vehicle, action_on TEXT, action TEXT, cost_inr INTEGER);
CREATE TABLE used_listing(id INTEGER PRIMARY KEY, store_id INTEGER REFERENCES store, segment TEXT, model_year INTEGER, odometer_km INTEGER, listed_on TEXT, sold_on TEXT);
CREATE TABLE listing_snapshot(listing_id INTEGER REFERENCES used_listing, observed_on TEXT, asking_inr INTEGER, regional_reference_inr INTEGER, photo_count INTEGER, inspection_published INTEGER, PRIMARY KEY(listing_id,observed_on));
CREATE TABLE fixture_truth(case_id TEXT REFERENCES case_catalog, entity_type TEXT, entity_id INTEGER, PRIMARY KEY(case_id,entity_type,entity_id));
CREATE TABLE decision_log(
  id INTEGER PRIMARY KEY,
  case_id TEXT REFERENCES case_catalog,
  entity_type TEXT NOT NULL CHECK(entity_type IN ('vehicle','lead','listing','deal','store')),
  entity_id INTEGER NOT NULL,
  evaluated_at TEXT NOT NULL,
  rule_version TEXT NOT NULL,
  evidence TEXT NOT NULL,
  competing_explanation TEXT NOT NULL,
  recommendation TEXT NOT NULL,
  reviewer_decision TEXT,
  executed_at TEXT,
  outcome_due_on TEXT NOT NULL,
  outcome_on TEXT,
  outcome TEXT,
  CHECK(executed_at IS NULL OR executed_at >= evaluated_at),
  CHECK(outcome_on IS NULL OR outcome_on >= evaluated_at)
);
CREATE VIEW service_outcome AS
SELECT c.*, CASE WHEN c.followup_end > '2026-11-30' THEN NULL ELSE EXISTS(
  SELECT 1 FROM repair_order r WHERE r.vehicle_id=c.vehicle_id
    AND r.completed_on BETWEEN c.decision_on AND c.followup_end
) END AS returned_in_group
FROM service_cycle c;
CREATE VIEW lead_outcome AS
SELECT l.id, l.store_id AS origin_store, d.store_id AS delivery_store,
       CASE WHEN date(l.created_on,'+30 days') > '2026-11-30' THEN NULL
            WHEN d.delivered_on <= date(l.created_on,'+30 days') THEN 1 ELSE 0 END AS delivered_30d
FROM lead l LEFT JOIN deal d ON d.lead_id=l.id;
CREATE VIEW listing_outcome AS
SELECT id, sold_on IS NULL AS censored,
       CAST(julianday(COALESCE(sold_on,'2026-11-30'))-julianday(listed_on) AS INTEGER) AS duration_days
FROM used_listing;
CREATE VIEW fi_cohort AS
SELECT d.store_id,d.advisor_id,d.payment,f.product,count(*) AS eligible_deals,
       sum(f.offered) AS offered, sum(f.accepted) AS accepted,
       sum(f.accepted=1 AND f.disclosure_recorded IS NULL) AS accepted_without_record,
       sum(f.cancelled_on IS NOT NULL) AS observed_cancellations
FROM deal d JOIN fi_product f ON d.id=f.deal_id WHERE f.eligible=1
GROUP BY d.store_id,d.advisor_id,d.payment,f.product;
CREATE TABLE lead_need(
  lead_id INTEGER REFERENCES lead,
  recorded_on TEXT NOT NULL,
  horizon TEXT CHECK(horizon IN ('current','future')),
  stated_goal TEXT,
  decision_barrier TEXT,
  target_days INTEGER,
  PRIMARY KEY(lead_id,horizon)
);
