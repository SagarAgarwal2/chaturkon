"""Generate the ARC Pulse SQLite fixture with Python's standard library."""
import csv
import random
import sqlite3
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent
START = date(2025, 12, 1)
END = date(2026, 11, 30)
rng = random.Random(20261204)
sqlite3.register_adapter(date, lambda value: value.isoformat())


def day(offset):
    return START + timedelta(days=offset)


def insert(table, rows):
    placeholders = ','.join('?' for _ in rows[0])
    db.executemany(f'INSERT INTO {table} VALUES ({placeholders})', rows)


def advisor_candidate(store, customer):
    return store * 10 + customer % 4 + 1


def choose(items):
    return rng.choice(items)


target = ROOT / 'arc_pulse.sqlite'
temporary = target.with_suffix('.tmp')
temporary.unlink(missing_ok=True)
db = sqlite3.connect(temporary)
db.executescript((ROOT / 'schema.sql').read_text())
with (ROOT / 'cases.psv').open() as handle:
    cases = list(csv.DictReader(handle, delimiter='|'))
insert('case_catalog', [tuple(row.values()) for row in cases])
cities = ['Jaipur', 'Jodhpur', 'Kota', 'Ajmer', 'Sikar', 'Bhilwara']
stores = [(i, cities[(i-1)//2], 'regional_hub' if i <= 6 else 'smaller_market',
           'A' if i % 2 else 'B', 8 if i <= 6 else 5) for i in range(1, 13)]
insert('store', stores)
insert('advisor', [(store*10+n, store, n) for store in range(1,13) for n in range(1,5)])
insert('store_day', [(s, day(d), int(d in range(336, 345)),
                      0 if day(d).weekday() == 6 else bays)
                     for s, _, _, _, bays in stores for d in range(365)])

customers, vehicles, leads, contacts, deals, inventory, snapshots = ([] for _ in range(7))
offers, surveys, cycles, bookings, repairs, actions, truth = ([] for _ in range(7))
for i in range(1, 5001):
    store = choose(stores)[0]
    consent = int(rng.random() < .85)
    lang = choose(['Hindi', 'Hindi', 'English', 'Marwari'])
    customers.append((i, store, lang, choose(['phone', 'WhatsApp', 'email']), consent,
                      choose([4, 10, 22, 48, 85])))
    if i <= 3200:
        offset = rng.randrange(365)
        created = day(offset)
        channel = choose(['OEM web', 'dealer web', 'walk-in', 'referral', 'marketplace'])
        need = choose(['first car', 'family upgrade', 'lower running cost', 'commute'])
        horizon = choose([7, 30, 90, 180])
        festive = 336 <= offset < 345
        minutes = choose([8, 20, 70, 160]) + (100 if store == 1 else 0)
        if rng.random() < (.18 if store == 1 else .07):
            minutes = None
        limited = rng.random() < (.29 if festive else .15)
        test_offset = rng.randint(1, 6) if minutes is not None and rng.random() < .66 else None
        delivery = (test_offset + rng.randint(3, 22)
                    if test_offset and rng.random() < (.19 if limited else .49) else None)
        sold = delivery is not None and offset + delivery < 365
        test = day(offset+test_offset) if test_offset and offset+test_offset < 365 else None
        delivery_store = (store % 12 + 1) if sold and store not in (1, 12) and rng.random() < .08 else store
        lead_status = 'delivered' if sold else 'open' if offset+30 >= 365 or horizon > 30 else 'lost'
        leads.append((i, i, store, created, channel, need, horizon, minutes, test, int(limited), lead_status))
        if minutes is not None:
            contacts.append((i, created, minutes, 'enquiry_reply', 'inbound'))
        if sold:
            sold_at = day(offset+delivery)
            pay = 'finance' if rng.random() < (.88 if delivery_store == 4 else .36 if advisor_candidate(delivery_store, i) == 52 else .55) else 'cash'
            advisor = advisor_candidate(delivery_store, i)
            deals.append((i, i, delivery_store, advisor, sold_at, pay, rng.randint(22000, 79000)))
            p = .64 if pay == 'finance' else .23
            for product in ('extended_warranty', 'insurance_addon'):
                eligible = int(product == 'extended_warranty' or pay == 'finance')
                offered = eligible and rng.random() < .91
                anomaly = advisor in (11, 52)
                accepted = int(offered and rng.random() < p + .30*anomaly)
                missing = bool(accepted and rng.random() < (.56 if anomaly else .035))
                cancelled = int(accepted and sold_at + timedelta(days=14) <= END
                                and rng.random() < (.37 if missing else .04))
                offers.append((i, product, eligible, int(offered), accepted,
                               None if missing or not offered else 1,
                               sold_at + timedelta(days=14) if cancelled else None))
                if missing and anomaly:
                    truth.append(('F02', 'deal', i))
            if delivery_store != store:
                truth.append(('A06', 'lead', i))
        if not consent:
            truth.append(('A05', 'lead', i))
        if limited:
            truth.append(('A03', 'lead', i))
        if minutes is not None and minutes >= 120:
            truth.append(('A01', 'lead', i))
        if need == 'lower running cost':
            truth.append(('A02', 'lead', i))
        if horizon >= 90:
            truth.append(('A04', 'lead', i))
        if festive:
            truth.append(('B01', 'lead', i))
        if store == 1 and minutes is not None and minutes >= 120:
            truth.append(('B02', 'lead', i))
        if sold and delivery_store == 4 and pay == 'finance':
            truth.append(('F03', 'deal', i))
        if sold and advisor in (11,52):
            truth.append(('F01', 'deal', i))
    else:
        vehicle = i
        due = day(rng.randrange(10, 365))
        warranty = due + timedelta(days=choose([-90, -20, 190, 400]))
        vehicles.append((vehicle, i, choose(['hatchback', 'compact SUV', 'sedan']),
                         choose(['petrol', 'CNG', 'diesel', 'EV']), warranty))
        complaint = rng.random() < .12
        weekend = rng.random() < .28
        no_show = rng.random() < (.39 if weekend else .17)
        prior = due - timedelta(days=180)
        repairs.append((vehicle, store, prior, 'routine', rng.randint(900, 7600), int(complaint)))
        if store != 12 or rng.random() < .08:
            surveys.append((vehicle, prior + timedelta(days=1), rng.randint(2, 5) if complaint else rng.randint(4, 5)))
            if store == 12:
                truth.append(('B03', 'vehicle', vehicle))
        maturity = due + timedelta(days=30)
        decision = due - timedelta(days=10)
        eligible = consent and not complaint
        arm = choose(['holdout', 'offer']) if eligible else 'ineligible'
        if arm == 'offer':
            actions.append((vehicle, decision, 'weekend_slot' if weekend else 'itemized_estimate', rng.randint(40, 150)))
        prob = .83 - .22*(warranty < due) - .17*complaint - .20*no_show + .10*(arm == 'offer')
        returned = rng.random() < prob
        visit = due + timedelta(days=rng.randint(-4, 27))
        visit_store = (store % 12 + 1) if rng.random() < .11 else store
        if no_show:
            bookings.append((vehicle, due - timedelta(days=20), due - timedelta(days=14), 'no_show'))
        if returned and visit <= END:
            bookings.append((vehicle, visit-timedelta(days=1), visit, 'completed'))
            repairs.append((vehicle, visit_store, visit, 'routine', rng.randint(1200, 9200), 0))
            if visit_store != store:
                truth.append(('S05', 'vehicle', vehicle))
        cycles.append((vehicle, decision, due, maturity, arm, int(weekend)))
        if warranty < due:
            truth.append(('S01', 'vehicle', vehicle))
        if no_show and weekend:
            truth.append(('S02', 'vehicle', vehicle))
        if complaint:
            truth.append(('S03', 'vehicle', vehicle))
        if maturity > END:
            truth.append(('S04', 'vehicle', vehicle))

for i in range(1, 1201):
    store = choose(stores)[0]
    listed = day(rng.randrange(365))
    segment = choose(['hatchback', 'compact SUV', 'sedan'])
    photo_gap = rng.random() < .19
    priced_high = rng.random() < .20
    market = rng.randint(32,105)*10000
    ask = round(market * (1.13 if priced_high else rng.uniform(.94,1.06)))
    sold = listed + timedelta(days=rng.randint(8, 53) + 17*photo_gap + 22*priced_high)
    inventory.append((i, store, segment, rng.randint(2017, 2024), rng.randint(10000, 120000),
                      listed, sold if sold <= END else None))
    for age in range(0, (min(sold, END)-listed).days + 1, 7):
        snapshots.append((i, listed+timedelta(days=age), ask, market,
                          3 if photo_gap and age < 28 else 12,
                          int(not photo_gap or age >= 28)))
    if photo_gap:
        truth.append(('I01', 'listing', i))
    if priced_high:
        truth.append(('I02', 'listing', i))
    if sold > END:
        truth.append(('I03', 'listing', i))

for table, rows in [
    ('customer', customers), ('vehicle', vehicles), ('lead', leads), ('lead_contact', contacts),
    ('deal', deals), ('fi_product', offers), ('service_cycle', cycles), ('appointment', bookings),
    ('repair_order', repairs), ('service_survey', surveys), ('service_action', actions),
    ('used_listing', inventory), ('listing_snapshot', snapshots), ('fixture_truth', sorted(set(truth)))
]:
    insert(table, rows)
db.execute("""
INSERT INTO lead_need
SELECT id,created_on,'current', stated_need,
       CASE WHEN stated_need='lower running cost' THEN 'running cost and EMI'
            WHEN stated_need='first car' THEN 'budget and test drive'
            ELSE 'usage and variant fit' END,
       purchase_horizon_days FROM lead
""")
db.execute("""
INSERT INTO lead_need
SELECT id,created_on,'future',
       CASE WHEN stated_need='family upgrade' THEN 'more seating'
            WHEN stated_need='commute' THEN 'longer commute'
            ELSE 'planned vehicle replacement' END,
       'reconfirm planned change before follow-up',purchase_horizon_days
FROM lead WHERE purchase_horizon_days>=90
""")
db.execute("""
INSERT INTO decision_log
(case_id,entity_type,entity_id,evaluated_at,rule_version,evidence,competing_explanation,
recommendation,reviewer_decision,executed_at,outcome_due_on,outcome_on,outcome)
SELECT 'S02','vehicle',s.vehicle_id,s.decision_on,'fixture-v1',
       'Weekend preference and earlier missed booking',
       'An open booking could already exist',
       'Offer a weekend slot after confirming capacity','approved',a.action_on,s.followup_end,
       CASE WHEN s.returned_in_group IS NOT NULL THEN s.followup_end END,
       CASE s.returned_in_group WHEN 1 THEN 'group service completed' WHEN 0 THEN 'no group visit' END
FROM service_outcome s JOIN service_action a USING(vehicle_id)
JOIN fixture_truth f ON f.entity_type='vehicle' AND f.entity_id=s.vehicle_id AND f.case_id='S02'
ORDER BY s.vehicle_id LIMIT 8
""")
db.commit()
assert db.execute('PRAGMA foreign_key_check').fetchall() == []
assert db.execute('PRAGMA integrity_check').fetchone() == ('ok',)
for query in (ROOT / 'checks.sql').read_text().split(';'):
    if query.strip():
        assert db.execute(query).fetchone()[0] == 0, query
assert db.execute('SELECT count(DISTINCT case_id) FROM fixture_truth').fetchone()[0] == len(cases)
db.close()
temporary.replace(target)
