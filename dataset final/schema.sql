PRAGMA foreign_keys = ON;

CREATE TABLE case_catalog (
  id TEXT PRIMARY KEY,
  module TEXT NOT NULL,
  situation TEXT NOT NULL,
  signals TEXT NOT NULL,
  alternative TEXT NOT NULL,
  decision_check TEXT NOT NULL,
  owner TEXT NOT NULL,
  action TEXT NOT NULL,
  outcome TEXT NOT NULL,
  source TEXT NOT NULL
);

CREATE TABLE store (
  id INTEGER PRIMARY KEY,
  store_name TEXT NOT NULL,
  city TEXT NOT NULL,
  tier TEXT NOT NULL CHECK (tier IN ('Metro', 'Tier-2/3')),
  size TEXT NOT NULL CHECK (size IN ('Large', 'Mid', 'Small')),
  brand TEXT NOT NULL CHECK (brand IN ('A', 'B')),
  bays INTEGER NOT NULL CHECK (bays > 0),
  monthly_enquiries INTEGER NOT NULL CHECK (monthly_enquiries > 0),
  label TEXT NOT NULL
);

CREATE TABLE advisor (
  id TEXT PRIMARY KEY,
  store_id INTEGER NOT NULL REFERENCES store(id),
  advisor_name TEXT NOT NULL,
  roster_number INTEGER NOT NULL CHECK (roster_number > 0),
  tenure_months INTEGER NOT NULL CHECK (tenure_months > 0),
  UNIQUE (id, store_id)
);

CREATE TABLE store_day (
  store_id INTEGER NOT NULL REFERENCES store(id),
  day TEXT NOT NULL,
  festival INTEGER NOT NULL CHECK (festival IN (0, 1)),
  planned_bays INTEGER NOT NULL CHECK (planned_bays >= 0),
  bay_utilization REAL NOT NULL CHECK (bay_utilization >= 0),
  PRIMARY KEY (store_id, day)
);

CREATE TABLE customer (
  id TEXT PRIMARY KEY,
  home_store_id INTEGER NOT NULL REFERENCES store(id),
  language TEXT NOT NULL,
  preferred_channel TEXT NOT NULL CHECK (preferred_channel IN ('phone', 'WhatsApp', 'email')),
  marketing_consent INTEGER NOT NULL CHECK (marketing_consent IN (0, 1)),
  distance_km REAL NOT NULL CHECK (distance_km > 0),
  app_user INTEGER NOT NULL CHECK (app_user IN (0, 1)),
  first_time_buyer INTEGER NOT NULL CHECK (first_time_buyer IN (0, 1)),
  rural INTEGER NOT NULL CHECK (rural IN (0, 1)),
  age_band TEXT NOT NULL CHECK (age_band IN ('18-30', '31-45', '46-60', '60+'))
);

CREATE TABLE vehicle (
  id TEXT PRIMARY KEY,
  customer_id TEXT NOT NULL REFERENCES customer(id),
  selling_store_id INTEGER NOT NULL REFERENCES store(id),
  segment TEXT NOT NULL CHECK (segment IN ('Hatchback', 'Sedan', 'Compact SUV', 'Premium SUV')),
  fuel TEXT NOT NULL CHECK (fuel IN ('Petrol', 'Diesel', 'CNG', 'EV')),
  purchase_date TEXT NOT NULL,
  warranty_years INTEGER NOT NULL CHECK (warranty_years IN (2, 3, 5)),
  warranty_expiry TEXT NOT NULL,
  service_interval_days INTEGER NOT NULL CHECK (service_interval_days IN (150, 180, 210))
);

CREATE TABLE lead (
  id TEXT PRIMARY KEY,
  customer_id TEXT NOT NULL REFERENCES customer(id),
  store_id INTEGER NOT NULL REFERENCES store(id),
  created_on TEXT NOT NULL,
  source TEXT NOT NULL CHECK (source IN ('Website', 'OEM portal', 'Marketplace', 'Phone', 'Social')),
  stated_need TEXT NOT NULL,
  purchase_horizon_days INTEGER NOT NULL CHECK (purchase_horizon_days > 0),
  first_response_min REAL,
  appointment_set INTEGER NOT NULL CHECK (appointment_set IN (0, 1)),
  showed INTEGER NOT NULL CHECK (showed IN (0, 1)),
  test_drive_on TEXT,
  desired_variant_unavailable INTEGER NOT NULL CHECK (desired_variant_unavailable IN (0, 1)),
  current_status TEXT NOT NULL CHECK (current_status IN ('open', 'lost', 'delivered')),
  CHECK (showed <= appointment_set),
  CHECK (first_response_min IS NULL OR first_response_min > 0),
  CHECK (test_drive_on IS NULL OR test_drive_on >= created_on)
);

CREATE TABLE lead_contact (
  lead_id TEXT NOT NULL REFERENCES lead(id),
  contact_on TEXT NOT NULL,
  delay_min REAL NOT NULL CHECK (delay_min > 0),
  purpose TEXT NOT NULL,
  trigger_type TEXT NOT NULL CHECK (trigger_type IN ('inbound', 'outbound_followup')),
  PRIMARY KEY (lead_id, contact_on, delay_min, purpose)
);

CREATE TABLE lead_need (
  lead_id TEXT NOT NULL REFERENCES lead(id),
  recorded_on TEXT NOT NULL,
  horizon TEXT NOT NULL CHECK (horizon IN ('current', 'future')),
  stated_goal TEXT NOT NULL,
  decision_barrier TEXT NOT NULL,
  target_days INTEGER NOT NULL CHECK (target_days > 0),
  PRIMARY KEY (lead_id, horizon)
);

CREATE TABLE deal (
  id TEXT PRIMARY KEY,
  lead_id TEXT UNIQUE REFERENCES lead(id),
  customer_id TEXT NOT NULL REFERENCES customer(id),
  origin_store_id INTEGER NOT NULL REFERENCES store(id),
  store_id INTEGER NOT NULL REFERENCES store(id),
  advisor_id TEXT NOT NULL,
  delivered_on TEXT NOT NULL,
  new_used TEXT NOT NULL CHECK (new_used IN ('New', 'Used')),
  vehicle_segment TEXT NOT NULL CHECK (vehicle_segment IN ('Hatchback', 'Sedan', 'Compact SUV', 'Premium SUV')),
  price_lakh REAL NOT NULL CHECK (price_lakh > 0),
  payment TEXT NOT NULL CHECK (payment IN ('finance', 'cash')),
  financed INTEGER NOT NULL CHECK (financed IN (0, 1)),
  first_time_buyer INTEGER NOT NULL CHECK (first_time_buyer IN (0, 1)),
  rural INTEGER NOT NULL CHECK (rural IN (0, 1)),
  customer_age_band TEXT NOT NULL CHECK (customer_age_band IN ('18-30', '31-45', '46-60', '60+')),
  front_gross INTEGER NOT NULL CHECK (front_gross >= 0),
  sales_csi_score INTEGER NOT NULL CHECK (sales_csi_score BETWEEN 1 AND 10),
  FOREIGN KEY (advisor_id, store_id) REFERENCES advisor(id, store_id),
  CHECK ((payment = 'finance' AND financed = 1) OR (payment = 'cash' AND financed = 0))
);

CREATE TABLE fi_product (
  deal_id TEXT NOT NULL REFERENCES deal(id),
  product TEXT NOT NULL CHECK (product IN ('extended_warranty', 'insurance_addon')),
  eligible INTEGER NOT NULL CHECK (eligible IN (0, 1)),
  offered INTEGER NOT NULL CHECK (offered IN (0, 1)),
  accepted INTEGER NOT NULL CHECK (accepted IN (0, 1)),
  disclosure_recorded INTEGER CHECK (disclosure_recorded IN (1)),
  fni_gross INTEGER NOT NULL CHECK (fni_gross >= 0),
  cancelled_on TEXT,
  PRIMARY KEY (deal_id, product),
  CHECK (accepted <= offered AND offered <= eligible),
  CHECK (accepted = 1 OR (fni_gross = 0 AND cancelled_on IS NULL))
);

CREATE TABLE service_cycle (
  id TEXT PRIMARY KEY,
  vehicle_id TEXT NOT NULL REFERENCES vehicle(id),
  decision_on TEXT NOT NULL,
  due_on TEXT NOT NULL,
  followup_end TEXT NOT NULL,
  experiment_arm TEXT NOT NULL CHECK (experiment_arm IN ('offer', 'holdout', 'observational', 'ineligible')),
  prefers_weekend INTEGER NOT NULL CHECK (prefers_weekend IN (0, 1)),
  warranty_active_at_due INTEGER NOT NULL CHECK (warranty_active_at_due IN (0, 1)),
  CHECK (due_on >= decision_on AND followup_end > due_on)
);

CREATE TABLE appointment (
  id TEXT PRIMARY KEY,
  vehicle_id TEXT NOT NULL REFERENCES vehicle(id),
  store_id INTEGER NOT NULL REFERENCES store(id),
  booked_on TEXT NOT NULL,
  scheduled_on TEXT NOT NULL,
  status TEXT NOT NULL CHECK (status IN ('completed', 'no_show', 'cancelled')),
  CHECK (scheduled_on >= booked_on)
);

CREATE TABLE repair_order (
  id TEXT PRIMARY KEY,
  vehicle_id TEXT NOT NULL REFERENCES vehicle(id),
  customer_id TEXT NOT NULL REFERENCES customer(id),
  store_id INTEGER NOT NULL REFERENCES store(id),
  completed_on TEXT NOT NULL,
  job_type TEXT NOT NULL CHECK (job_type IN ('routine', 'warranty_repair', 'wear_tear', 'complaint_revisit')),
  ro_amount INTEGER NOT NULL CHECK (ro_amount > 0),
  under_warranty INTEGER NOT NULL CHECK (under_warranty IN (0, 1)),
  promise_missed INTEGER NOT NULL CHECK (promise_missed IN (0, 1)),
  wait_hours REAL NOT NULL CHECK (wait_hours >= 0),
  complaint_noted INTEGER NOT NULL CHECK (complaint_noted IN (0, 1))
);

CREATE TABLE service_survey (
  ro_id TEXT PRIMARY KEY REFERENCES repair_order(id),
  vehicle_id TEXT NOT NULL REFERENCES vehicle(id),
  store_id INTEGER NOT NULL REFERENCES store(id),
  received_on TEXT NOT NULL,
  score REAL NOT NULL CHECK (score >= 1.0 AND score <= 10.0)
);

CREATE TABLE service_action (
  cycle_id TEXT PRIMARY KEY REFERENCES service_cycle(id),
  vehicle_id TEXT NOT NULL REFERENCES vehicle(id),
  action_on TEXT NOT NULL,
  action TEXT NOT NULL,
  cost_inr INTEGER NOT NULL CHECK (cost_inr >= 0)
);

CREATE TABLE used_listing (
  id TEXT PRIMARY KEY,
  store_id INTEGER NOT NULL REFERENCES store(id),
  segment TEXT NOT NULL CHECK (segment IN ('Hatchback', 'Sedan', 'Compact SUV', 'Premium SUV')),
  make_group TEXT NOT NULL CHECK (make_group IN ('Popular', 'Mid', 'Premium')),
  model_year INTEGER NOT NULL CHECK (model_year BETWEEN 2015 AND 2026),
  odometer_km INTEGER NOT NULL CHECK (odometer_km > 0),
  condition_grade TEXT NOT NULL CHECK (condition_grade IN ('A', 'B', 'C')),
  listed_on TEXT NOT NULL,
  sold_on TEXT,
  CHECK (sold_on IS NULL OR sold_on >= listed_on)
);

CREATE TABLE listing_snapshot (
  listing_id TEXT NOT NULL REFERENCES used_listing(id),
  observed_on TEXT NOT NULL,
  list_price_lakh REAL NOT NULL CHECK (list_price_lakh > 0),
  market_price_lakh REAL NOT NULL CHECK (market_price_lakh > 0),
  price_to_market_pct REAL NOT NULL,
  photo_count INTEGER NOT NULL CHECK (photo_count >= 0),
  has_interior_photos INTEGER NOT NULL CHECK (has_interior_photos IN (0, 1)),
  listing_completeness_pct INTEGER NOT NULL CHECK (listing_completeness_pct BETWEEN 0 AND 100),
  photo_quality INTEGER NOT NULL CHECK (photo_quality BETWEEN 1 AND 5),
  inspection_published INTEGER NOT NULL CHECK (inspection_published IN (0, 1)),
  PRIMARY KEY (listing_id, observed_on)
);

CREATE TABLE fixture_truth (
  case_id TEXT NOT NULL REFERENCES case_catalog(id),
  entity_type TEXT NOT NULL CHECK (entity_type IN ('store', 'advisor', 'lead', 'deal', 'vehicle', 'listing', 'cycle')),
  entity_id TEXT NOT NULL,
  PRIMARY KEY (case_id, entity_type, entity_id)
);

CREATE TABLE decision_log (
  id INTEGER PRIMARY KEY,
  case_id TEXT NOT NULL REFERENCES case_catalog(id),
  entity_type TEXT NOT NULL CHECK (entity_type IN ('store', 'advisor', 'lead', 'deal', 'vehicle', 'listing', 'cycle')),
  entity_id TEXT NOT NULL,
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
  CHECK (executed_at IS NULL OR executed_at >= evaluated_at),
  CHECK (outcome_on IS NULL OR outcome_on >= evaluated_at)
);

-- Anti-leakage & right-censoring views (AS_OF = 2026-11-30)
CREATE VIEW service_outcome AS
SELECT
  c.*,
  CASE
    WHEN c.followup_end > '2026-11-30' THEN NULL
    ELSE EXISTS (
      SELECT 1 FROM repair_order r
      WHERE r.vehicle_id = c.vehicle_id
        AND r.completed_on BETWEEN c.decision_on AND c.followup_end
    )
  END AS returned_in_group
FROM service_cycle c;

CREATE VIEW lead_outcome AS
SELECT
  l.id,
  l.customer_id,
  l.store_id AS origin_store_id,
  d.store_id AS delivery_store_id,
  CASE
    WHEN date(l.created_on, '+30 days') > '2026-11-30' THEN NULL
    WHEN d.delivered_on IS NOT NULL AND d.delivered_on <= date(l.created_on, '+30 days') THEN 1
    ELSE 0
  END AS delivered_30d
FROM lead l
LEFT JOIN deal d ON d.lead_id = l.id;

CREATE VIEW listing_outcome AS
SELECT
  id,
  store_id,
  listed_on,
  sold_on,
  CASE WHEN sold_on IS NULL THEN 1 ELSE 0 END AS censored,
  CAST(julianday(COALESCE(sold_on, '2026-11-30')) - julianday(listed_on) AS INTEGER) AS duration_days
FROM used_listing;

CREATE VIEW fi_cohort AS
SELECT
  d.store_id,
  d.advisor_id,
  d.payment,
  f.product,
  count(*) AS eligible_deals,
  sum(f.offered) AS offered,
  sum(f.accepted) AS accepted,
  sum(CASE WHEN f.accepted = 1 AND f.disclosure_recorded IS NULL THEN 1 ELSE 0 END) AS accepted_without_record,
  sum(CASE WHEN f.cancelled_on IS NOT NULL THEN 1 ELSE 0 END) AS observed_cancellations
FROM deal d
JOIN fi_product f ON d.id = f.deal_id
WHERE f.eligible = 1
GROUP BY d.store_id, d.advisor_id, d.payment, f.product;
