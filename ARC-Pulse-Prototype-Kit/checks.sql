SELECT count(*) FROM (SELECT 1 WHERE (SELECT count(*) FROM customer)<>5000 OR (SELECT count(*) FROM store_day)<>4380);
SELECT count(*) FROM deal d JOIN lead l ON l.id=d.lead_id WHERE d.delivered_on<l.test_drive_on OR l.test_drive_on IS NULL;
SELECT count(*) FROM service_action a JOIN service_cycle s USING(vehicle_id) JOIN vehicle v ON v.id=s.vehicle_id JOIN customer c ON c.id=v.customer_id WHERE s.experiment_arm<>'offer' OR c.marketing_consent=0 OR a.action_on<>s.decision_on;
SELECT count(*) FROM service_outcome WHERE followup_end>'2026-11-30' AND returned_in_group IS NOT NULL;
SELECT count(*) FROM listing_snapshot s JOIN used_listing l ON l.id=s.listing_id WHERE s.observed_on NOT BETWEEN l.listed_on AND COALESCE(l.sold_on,'2026-11-30');
SELECT count(*) FROM fi_product f JOIN deal d ON d.id=f.deal_id WHERE cancelled_on IS NOT NULL AND (accepted=0 OR cancelled_on<d.delivered_on OR cancelled_on>'2026-11-30');
SELECT count(*) FROM appointment WHERE scheduled_on<booked_on OR scheduled_on>'2026-11-30';
