-- 1. Scenario coverage in fixture_truth (acceptance testing only, never use as features)
SELECT c.module, c.id, c.situation, count(f.entity_id) AS tagged_examples
FROM case_catalog c
LEFT JOIN fixture_truth f ON f.case_id = c.id
GROUP BY c.module, c.id, c.situation
ORDER BY c.module, c.id;

-- 2. Mature randomized service win-back pilot comparison (cross-store group retention)
SELECT experiment_arm, count(*) AS mature_cycles, round(avg(returned_in_group), 3) AS return_rate
FROM service_outcome
WHERE returned_in_group IS NOT NULL AND experiment_arm IN ('offer', 'holdout')
GROUP BY experiment_arm;

-- 3. Peer-matched lead close rate within brand, tier, source, and month (mature leads only)
WITH groups AS (
  SELECT s.brand, s.tier, s.id AS store_id, l.source, substr(l.created_on, 1, 7) AS month,
         count(*) AS mature_leads, avg(o.delivered_30d) AS close_rate
  FROM lead l
  JOIN lead_outcome o ON o.id = l.id
  JOIN store s ON s.id = l.store_id
  WHERE o.delivered_30d IS NOT NULL
  GROUP BY s.brand, s.tier, s.id, l.source, substr(l.created_on, 1, 7)
)
SELECT g.*, round(g.close_rate - avg(p.close_rate), 3) AS gap_to_peer_mean, count(p.store_id) AS peer_count
FROM groups g
JOIN groups p ON p.brand = g.brand AND p.tier = g.tier AND p.month = g.month AND p.source = g.source AND p.store_id <> g.store_id
GROUP BY g.brand, g.tier, g.store_id, g.source, g.month
ORDER BY gap_to_peer_mean;

-- 4. Point-in-time early (day <= 7) vs latest snapshot for used inventory (avoids remediation leakage)
WITH ranked AS (
  SELECT *,
         row_number() OVER (PARTITION BY listing_id ORDER BY observed_on ASC) AS rn_first,
         row_number() OVER (PARTITION BY listing_id ORDER BY observed_on DESC) AS rn_last
  FROM listing_snapshot
)
SELECT l.id, o.censored, o.duration_days,
       f.photo_count AS initial_photos, f.price_to_market_pct AS initial_ptm,
       cur.photo_count AS latest_photos, cur.price_to_market_pct AS latest_ptm
FROM used_listing l
JOIN listing_outcome o ON o.id = l.id
JOIN ranked f ON f.listing_id = l.id AND f.rn_first = 1
JOIN ranked cur ON cur.listing_id = l.id AND cur.rn_last = 1
WHERE o.censored = 1
ORDER BY o.duration_days DESC
LIMIT 25;

-- 5. F&I cohort denominators side by side with missing disclosure & cancellations
SELECT *, round(1.0 * accepted / eligible_deals, 3) AS attach_rate
FROM fi_cohort
ORDER BY payment, product, store_id, advisor_id;

-- 6. Permitted open leads with future horizon
SELECT n.lead_id, n.horizon, n.stated_goal, n.decision_barrier, n.target_days, c.preferred_channel
FROM lead_need n
JOIN lead l ON l.id = n.lead_id
JOIN customer c ON c.id = l.customer_id
WHERE c.marketing_consent = 1 AND l.current_status = 'open'
ORDER BY n.target_days, n.lead_id
LIMIT 25;
