-- Review scenario coverage. Use only for acceptance testing.
SELECT c.module,c.id,c.situation,count(f.entity_id) AS tagged_examples
FROM case_catalog c LEFT JOIN fixture_truth f ON f.case_id=c.id
GROUP BY c.module,c.id,c.situation ORDER BY c.module,c.id;

-- Compare mature simulated service outcomes by randomized arm.
SELECT experiment_arm,count(*) AS mature_cycles,round(avg(returned_in_group),3) AS return_rate
FROM service_outcome
WHERE returned_in_group IS NOT NULL AND experiment_arm IN ('offer','holdout')
GROUP BY experiment_arm;

-- Benchmark only within relevant peers and the same source and origin month.
WITH groups AS (
  SELECT s.brand,s.market_type,s.id AS store_id,l.source,substr(l.created_on,1,7) AS month,
         count(*) AS mature_leads,avg(o.delivered_30d) AS close_rate
  FROM lead l JOIN lead_outcome o USING(id) JOIN store s ON s.id=l.store_id
  WHERE o.delivered_30d IS NOT NULL
  GROUP BY s.brand,s.market_type,s.id,l.source,substr(l.created_on,1,7)
)
SELECT g.*,round(g.close_rate-avg(p.close_rate),3) AS gap_to_peer_store_mean,
       count(p.store_id) AS peer_count
FROM groups g JOIN groups p ON p.brand=g.brand AND p.market_type=g.market_type
 AND p.month=g.month AND p.source=g.source AND p.store_id<>g.store_id
GROUP BY g.brand,g.market_type,g.store_id,g.source,g.month
ORDER BY gap_to_peer_store_mean;

-- Find active used listings with current evidence.
WITH latest AS (
  SELECT *,row_number() OVER(PARTITION BY listing_id ORDER BY observed_on DESC) AS position
  FROM listing_snapshot
)
SELECT l.listing_id,o.duration_days,l.photo_count,l.inspection_published,
       round(1.0*l.asking_inr/l.regional_reference_inr,3) AS price_to_reference
FROM latest l JOIN listing_outcome o ON o.id=l.listing_id
WHERE l.position=1 AND o.censored=1 ORDER BY o.duration_days DESC;

-- Show F&I denominators side by side with disclosure gaps.
SELECT *,round(1.0*accepted/eligible_deals,3) AS attach_rate
FROM fi_cohort ORDER BY payment,product,store_id,advisor_id;

-- Near-term and future needs for permitted follow-up planning.
SELECT n.lead_id,n.horizon,n.stated_goal,n.decision_barrier,n.target_days,c.preferred_channel
FROM lead_need n JOIN lead l ON l.id=n.lead_id JOIN customer c ON c.id=l.customer_id
WHERE c.marketing_consent=1 AND l.current_status='open'
ORDER BY n.target_days,n.lead_id;
