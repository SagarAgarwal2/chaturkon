-- All checks must return 0.

-- 1. Core store and calendar coverage
SELECT count(*) FROM (
  SELECT 1 WHERE (SELECT count(*) FROM store) <> 12
     OR (SELECT count(*) FROM store_day) <> 4380
);

-- 2. Lead-linked deals must deliver on or after test drive and lead creation, and mark lead delivered
SELECT count(*) FROM deal d
JOIN lead l ON l.id = d.lead_id
WHERE d.delivered_on < l.created_on
   OR l.test_drive_on IS NULL
   OR d.delivered_on < l.test_drive_on
   OR l.current_status <> 'delivered';

-- 3. Service outreach actions only happen for consented offer-arm cycles on decision_on
SELECT count(*) FROM service_action a
JOIN service_cycle s ON s.id = a.cycle_id
JOIN vehicle v ON v.id = s.vehicle_id
JOIN customer c ON c.id = v.customer_id
WHERE s.experiment_arm <> 'offer'
   OR c.marketing_consent = 0
   OR a.action_on <> s.decision_on;

-- 4. Right-censored service cycles must yield NULL in service_outcome
SELECT count(*) FROM service_outcome
WHERE followup_end > '2026-11-30' AND returned_in_group IS NOT NULL;

-- 5. Right-censored leads (< 30d mature) must yield NULL in lead_outcome
SELECT count(*) FROM lead_outcome lo
JOIN lead l ON l.id = lo.id
WHERE date(l.created_on, '+30 days') > '2026-11-30' AND lo.delivered_30d IS NOT NULL;

-- 6. Listing snapshots must stay strictly within [listed_on, COALESCE(sold_on, cutoff)]
SELECT count(*) FROM listing_snapshot s
JOIN used_listing l ON l.id = s.listing_id
WHERE s.observed_on < l.listed_on
   OR s.observed_on > COALESCE(l.sold_on, '2026-11-30');

-- 7. F&I cancellations must follow acceptance and occur within [delivered_on, cutoff]
SELECT count(*) FROM fi_product f
JOIN deal d ON d.id = f.deal_id
WHERE f.cancelled_on IS NOT NULL
  AND (f.accepted = 0 OR f.cancelled_on < d.delivered_on OR f.cancelled_on > '2026-11-30');

-- 8. Service surveys must arrive on or after the repair order completion and before cutoff
SELECT count(*) FROM service_survey sv
JOIN repair_order ro ON ro.id = sv.ro_id
WHERE sv.received_on < ro.completed_on OR sv.received_on > '2026-11-30';

-- 9. Appointments must be scheduled on or after booking and before cutoff
SELECT count(*) FROM appointment
WHERE scheduled_on < booked_on OR scheduled_on > '2026-11-30';
