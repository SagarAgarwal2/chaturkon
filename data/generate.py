"""
ARC-shaped synthetic data for ARC Pulse.

Builds a 12-store Indian dealer group with 12 months of activity
(1 Dec 2025 - 30 Nov 2026) and plants known problems on purpose, so the
models can be checked against a ground truth:

  P1  Store 4 (Jaipur Sitapura) answers leads slowly -> fewer appointments
      -> close rate well below its metro peers.
  P2  Store 9 (Sikar) misses promised delivery times in service -> low
      service CSI -> more customers lapse.
  P3  Tier-2/3 stores have naturally lower close rates. A flat "vs group
      average" view flags them; a like-for-like peer view does not.
  P4  Store 10 (Alwar) uploads few photos and rarely interior shots, and
      ~15% of used cars across the group are overpriced -> cars age.
  P5  F&I: advisor FA-03-1 (Store 3) pushes add-ons on everyone (obvious).
      Advisor FA-08-2 (Store 8, Kota) pushes add-ons on first-time and
      rural buyers; their raw attach rate looks normal because their
      customers are mostly cash, low-ticket used-car buyers.
      Advisor FA-03-2 (Store 3) has a high raw attach rate that is fully
      explained by customer mix (financed premium SUVs) -> a raw view
      wrongly flags them.
  P6  Win-back offer pilot (May-Aug 2026) was randomised 50/50, so the
      offer's true lift can be measured against a holdout.

Run:  python data/generate.py   (writes CSVs to data/raw/)
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=DeprecationWarning)

SEED = 42
rng = np.random.default_rng(SEED)

START = pd.Timestamp("2025-12-01")
AS_OF = pd.Timestamp("2026-11-30")
OUT = Path(__file__).resolve().parent / "raw"
OUT.mkdir(parents=True, exist_ok=True)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


# --------------------------------------------------------------------------
# Stores
# --------------------------------------------------------------------------
STORES = [
    # id, name, city, tier, size, monthly enquiries
    (1, "Malviya Nagar", "Jaipur", "Metro", "Large", 430),
    (2, "Vaishali Nagar", "Jaipur", "Metro", "Large", 410),
    (3, "Tonk Road", "Jaipur", "Metro", "Large", 450),
    (4, "Sitapura", "Jaipur", "Metro", "Mid", 330),
    (5, "Sohna Road", "Gurugram", "Metro", "Large", 440),
    (6, "Jagatpura", "Jaipur", "Metro", "Mid", 320),
    (7, "Ajmer", "Ajmer", "Tier-2/3", "Mid", 240),
    (8, "Kota", "Kota", "Tier-2/3", "Mid", 250),
    (9, "Sikar", "Sikar", "Tier-2/3", "Small", 190),
    (10, "Alwar", "Alwar", "Tier-2/3", "Mid", 230),
    (11, "Bhilwara", "Bhilwara", "Tier-2/3", "Small", 180),
    (12, "Jhunjhunu", "Jhunjhunu", "Tier-2/3", "Small", 170),
]
stores = pd.DataFrame(
    STORES, columns=["store_id", "store_name", "city", "tier", "size", "monthly_enquiries"]
)
stores["label"] = "Store " + stores.store_id.astype(str) + " · " + stores.store_name
store_tier = dict(zip(stores.store_id, stores.tier))

days = pd.date_range(START, AS_OF, freq="D")
month_season = {12: 1.05, 1: 0.9, 2: 0.95, 3: 1.1, 4: 0.95, 5: 0.9, 6: 0.85,
                7: 0.85, 8: 0.95, 9: 1.1, 10: 1.35, 11: 1.15}  # festive Oct-Nov

# --------------------------------------------------------------------------
# P1/P3  Leads funnel  (enquiry -> appointment -> show -> sold)
# --------------------------------------------------------------------------
SOURCES = ["Website", "OEM portal", "Marketplace", "Phone", "Social"]
SRC_P = [0.28, 0.22, 0.25, 0.15, 0.10]
SRC_EFFECT = {"Website": 0.0, "OEM portal": 0.25, "Marketplace": -0.25, "Phone": 0.35, "Social": -0.45}

lead_rows = []
lead_id = 0
for s in stores.itertuples():
    metro = s.tier == "Metro"
    resp_median = 20 if metro else 28
    if s.store_id == 4:
        resp_median = 96  # P1: slow responders
    for d in days:
        lam = s.monthly_enquiries / 30.4 * month_season[d.month]
        n = rng.poisson(lam)
        if n == 0:
            continue
        src = rng.choice(SOURCES, size=n, p=SRC_P)
        resp = rng.lognormal(np.log(resp_median), 0.75, size=n).clip(1, 2880)
        src_eff = np.array([SRC_EFFECT[x] for x in src])
        # appointment depends on response speed (the planted lever)
        base_appt = 0.30 if metro else 0.10
        p_appt = sigmoid(base_appt + src_eff - 0.55 * np.log(resp / 20.0))
        appt = rng.random(n) < p_appt
        p_show = sigmoid((0.85 if metro else 0.66) + 0.3 * src_eff)
        show = appt & (rng.random(n) < p_show)
        p_close = sigmoid((-0.75 if metro else -0.95) + 0.2 * src_eff)
        sold = show & (rng.random(n) < p_close)
        for i in range(n):
            lead_id += 1
            lead_rows.append((f"L{lead_id:06d}", s.store_id, d.date(), src[i],
                              round(float(resp[i]), 1), int(appt[i]), int(show[i]), int(sold[i])))
leads = pd.DataFrame(lead_rows, columns=["lead_id", "store_id", "date", "source", "response_minutes",
                                         "appointment_set", "showed", "sold"])

# --------------------------------------------------------------------------
# P5  Deals + F&I
# --------------------------------------------------------------------------
SEGMENTS = ["Hatchback", "Sedan", "Compact SUV", "Premium SUV"]
SEG_PRICE = {"Hatchback": 6.5, "Sedan": 9.5, "Compact SUV": 11.5, "Premium SUV": 19.0}  # lakh
SEG_EFFECT = {"Hatchback": -0.3, "Sedan": 0.0, "Compact SUV": 0.2, "Premium SUV": 0.45}

advisors = []
for s in stores.itertuples():
    k = 3 if s.size == "Large" else 2
    for j in range(1, k + 1):
        advisors.append((f"FA-{s.store_id:02d}-{j}", s.store_id))
advisors = pd.DataFrame(advisors, columns=["advisor_id", "store_id"])
ADVISOR_NAMES = ["Rohit S.", "Neha K.", "Amit V.", "Pooja R.", "Vikas M.", "Sneha J.", "Karan T.",
                 "Anjali P.", "Manish G.", "Ritu B.", "Deepak L.", "Swati N.", "Arjun D.", "Kavita C.",
                 "Sanjay Y.", "Meena H.", "Gaurav A.", "Priya O.", "Nitin F.", "Shalini E.", "Rahul I.",
                 "Divya U.", "Ashok W.", "Komal Z.", "Yash Q.", "Isha X.", "Hemant B.", "Tanvi D."]
advisors["advisor_name"] = ADVISOR_NAMES[: len(advisors)]

PUSHY_ALL = "FA-03-1"        # obvious pusher
PUSHY_TARGETED = "FA-08-2"   # targets first-time + rural buyers
MIX_ADVISOR = "FA-03-2"      # high raw rate, fully explained by mix

sold_leads = leads[leads.sold == 1]
deal_rows = []
deal_id = 0
for s in stores.itertuples():
    metro = s.tier == "Metro"
    store_sold = sold_leads[sold_leads.store_id == s.store_id]
    # walk-in sales roughly equal enquiry sales
    walkins = rng.poisson(len(store_sold) * 0.9)
    walk_dates = rng.choice(days, size=walkins)
    dates = list(pd.to_datetime(store_sold.date)) + list(pd.to_datetime(walk_dates))
    advs = advisors[advisors.store_id == s.store_id].advisor_id.tolist()
    for d in dates:
        deal_id += 1
        adv = rng.choice(advs)
        # customer mix: who walks in depends on store + advisor book
        if adv == MIX_ADVISOR:
            seg = rng.choice(SEGMENTS, p=[0.05, 0.10, 0.30, 0.55])
            used = rng.random() < 0.05
            financed = rng.random() < 0.92
        elif adv == PUSHY_TARGETED:
            seg = rng.choice(SEGMENTS, p=[0.60, 0.25, 0.13, 0.02])
            used = rng.random() < 0.65
            financed = rng.random() < 0.30
        elif metro:
            seg = rng.choice(SEGMENTS, p=[0.25, 0.25, 0.32, 0.18])
            used = rng.random() < 0.25
            financed = rng.random() < 0.70
        else:
            seg = rng.choice(SEGMENTS, p=[0.45, 0.25, 0.25, 0.05])
            used = rng.random() < 0.40
            financed = rng.random() < 0.50
        price = SEG_PRICE[seg] * rng.lognormal(0, 0.15) * (0.6 if used else 1.0)
        first_time = rng.random() < (0.45 if used else 0.30)
        rural = (rng.random() < (0.55 if not metro else 0.08))
        age_band = rng.choice(["18-30", "31-45", "46-60", "60+"], p=[0.28, 0.40, 0.22, 0.10])
        # legitimate drivers of add-on attach
        logit = (-0.55 + 1.05 * financed + SEG_EFFECT[seg] - 0.75 * used + 0.25 * metro
                 + 0.35 * np.log(price / 8.0))
        # planted behaviour
        if adv == PUSHY_ALL:
            logit += 1.25
        if adv == PUSHY_TARGETED and (first_time or rural):
            logit += 1.55
        logit += rng.normal(0, 0.15)  # advisor-level noise
        addon = rng.random() < sigmoid(logit)
        products = int(addon) * rng.choice([1, 2, 3, 4], p=[0.35, 0.35, 0.2, 0.1])
        pushed = adv in (PUSHY_ALL, PUSHY_TARGETED)
        cancel_p = (0.22 if pushed else 0.06) if addon else 0.0
        cancelled = addon and (rng.random() < cancel_p)
        fni_gross = products * rng.normal(9500, 1500) if addon else 0.0
        front_gross = price * 1e5 * (0.022 if not used else 0.055) * rng.lognormal(0, 0.25)
        deal_rows.append((f"D{deal_id:06d}", s.store_id, d.date(), adv, "Used" if used else "New", seg,
                          round(price, 2), int(financed), int(first_time), int(rural), age_band,
                          int(addon), products, round(fni_gross), int(cancelled), round(front_gross),
                          int(rng.integers(6, 11) if not (s.store_id == 4 and rng.random() < 0.15) else rng.integers(4, 8))))
deals = pd.DataFrame(deal_rows, columns=["deal_id", "store_id", "date", "fni_advisor_id", "new_used",
                                         "vehicle_segment", "price_lakh", "financed", "first_time_buyer",
                                         "rural", "customer_age_band", "addon_attached", "addon_products",
                                         "fni_gross", "cancelled_30d", "front_gross", "sales_csi_score"])

# --------------------------------------------------------------------------
# P2/P6  Service customers and repair orders
# --------------------------------------------------------------------------
N_CUST = 5000
store_weights = stores.monthly_enquiries / stores.monthly_enquiries.sum()
cust = pd.DataFrame({
    "customer_id": [f"C{i:05d}" for i in range(1, N_CUST + 1)],
    "home_store_id": rng.choice(stores.store_id, size=N_CUST, p=store_weights),
})
cust["tier"] = cust.home_store_id.map(store_tier)
cust["vehicle_segment"] = rng.choice(SEGMENTS, size=N_CUST, p=[0.38, 0.24, 0.28, 0.10])
# purchases spread 2019-06 .. 2026-05
purchase_offset = rng.integers(0, (pd.Timestamp("2026-05-31") - pd.Timestamp("2019-06-01")).days, N_CUST)
cust["purchase_date"] = pd.Timestamp("2019-06-01") + pd.to_timedelta(purchase_offset, unit="D")
cust["warranty_years"] = rng.choice([2, 3, 5], size=N_CUST, p=[0.25, 0.55, 0.20])  # 5 = extended
cust["warranty_end"] = cust.purchase_date + pd.to_timedelta(cust.warranty_years * 365, unit="D")
cust["distance_km"] = np.where(cust.tier == "Metro", rng.gamma(2.2, 5.0, N_CUST), rng.gamma(2.0, 9.0, N_CUST)).round(1)
cust["app_user"] = (rng.random(N_CUST) < np.where(cust.tier == "Metro", 0.45, 0.22)).astype(int)
cust["price_sensitive"] = (rng.random(N_CUST) < 0.4).astype(int)  # latent, NOT exported
cust["service_interval_days"] = rng.choice([150, 180, 210], size=N_CUST, p=[0.3, 0.5, 0.2])

PILOT_START, PILOT_END = pd.Timestamp("2026-05-01"), pd.Timestamp("2026-09-15")
cust["in_pilot"] = 0
cust["offer_sent"] = 0

ro_rows = []
ro_id = 0
churn_date = {}
for c in cust.itertuples():
    t = c.purchase_date
    last_csi = 8.5
    visits = 0
    treated_flag = None
    while True:
        due = t + pd.Timedelta(days=int(c.service_interval_days))
        if due > AS_OF:
            break
        warranty_active = due <= c.warranty_end
        # randomised pilot: customers whose service fell due in the pilot window
        offer = 0
        if PILOT_START <= due <= PILOT_END and treated_flag is None:
            treated_flag = int(rng.random() < 0.5)
            cust.at[c.Index, "in_pilot"] = 1
            cust.at[c.Index, "offer_sent"] = treated_flag
            offer = treated_flag
        logit = (0.45 + 2.3 * warranty_active - 0.035 * c.distance_km + 0.45 * c.app_user
                 + 0.7 * (last_csi - 8.0) - 0.5 * c.price_sensitive * (not warranty_active)
                 - 0.55 * ((c.tier != "Metro") and not warranty_active) + 0.04 * min(visits, 8))
        if offer:  # heterogeneous true effect of the win-back offer
            if not warranty_active:
                logit += 1.3 if c.distance_km < 25 else 0.5
                logit += 0.4 * c.price_sensitive
            else:
                logit += 0.1
        if rng.random() > sigmoid(logit):
            churn_date[c.customer_id] = due
            break
        visit = due + pd.Timedelta(days=int(rng.integers(-20, 40)))
        if visit > AS_OF:
            break
        ro_id += 1
        store_id = c.home_store_id
        promise_miss = rng.random() < (0.38 if store_id == 9 else 0.12)
        wait_hours = rng.gamma(2.0, 2.0) + (rng.gamma(2.0, 3.0) if promise_miss else 0)
        csi = np.clip(rng.normal(8.7 - 2.3 * promise_miss, 0.9), 1, 10)
        amount = (2800 if warranty_active else 5200) * {"Hatchback": 0.8, "Sedan": 1.0, "Compact SUV": 1.2,
                                                          "Premium SUV": 1.9}[c.vehicle_segment] * rng.lognormal(0, 0.3)
        ro_rows.append((f"RO{ro_id:06d}", c.customer_id, store_id, visit.date(), round(amount),
                        int(warranty_active), int(promise_miss), round(float(wait_hours), 1), round(float(csi), 1)))
        last_csi = csi
        visits += 1
        t = visit

ros = pd.DataFrame(ro_rows, columns=["ro_id", "customer_id", "store_id", "date", "ro_amount",
                                     "under_warranty", "promise_missed", "wait_hours", "service_csi_score"])

# --------------------------------------------------------------------------
# P4  Used-car inventory
# --------------------------------------------------------------------------
MAKE_GROUPS = ["Popular", "Mid", "Premium"]
inv_rows = []
car_id = 0
intake_days = pd.date_range(START - pd.Timedelta(days=60), AS_OF, freq="D")
for s in stores.itertuples():
    metro = s.tier == "Metro"
    per_day = (1.6 if metro else 1.0) * (1.2 if s.size == "Large" else 1.0)
    for d in intake_days:
        for _ in range(rng.poisson(per_day)):
            car_id += 1
            seg = rng.choice(SEGMENTS, p=[0.42, 0.22, 0.28, 0.08])
            make = rng.choice(MAKE_GROUPS, p=[0.6, 0.3, 0.1])
            age = int(rng.integers(1, 10))
            km = int(max(5000, rng.normal(12000 * age, 4000 * np.sqrt(age))))
            market = SEG_PRICE[seg] * {"Popular": 0.9, "Mid": 1.0, "Premium": 1.5}[make] * (0.88 ** age)
            overpriced = rng.random() < 0.15
            ptm = rng.normal(9 if overpriced else 0, 3.0)
            if s.store_id == 10:
                photos = int(np.clip(rng.normal(8, 3), 2, 40))
                interior = int(rng.random() < 0.30)
            else:
                photos = int(np.clip(rng.normal(22, 6), 4, 40))
                interior = int(rng.random() < 0.85)
            listing = int(np.clip(rng.normal(88 if s.store_id != 10 else 74, 9), 40, 100))
            quality = int(np.clip(round(rng.normal(3.8 if s.store_id != 10 else 2.9, 0.7)), 1, 5))
            # true days-to-sell process
            base = {"Hatchback": 24, "Sedan": 31, "Compact SUV": 26, "Premium SUV": 38}[seg]
            mult = (np.exp(0.045 * ptm)
                    * (1.0 + 0.55 * np.exp(-photos / 8.0))
                    * (1.0 if interior else 1.22)
                    * (1.0 + 0.012 * max(0, 85 - listing))
                    * (1.0 + 0.06 * (4 - quality))
                    * (1.0 + 0.025 * max(0, age - 5))
                    * (1.0 + 0.10 * (make == "Premium"))
                    * (1.08 if not metro else 1.0)
                    / month_season[d.month] ** 0.5)
            dts = max(2, int(rng.gamma(9.0, base * mult / 9.0)))
            sold_on = d + pd.Timedelta(days=dts)
            sold = sold_on <= AS_OF
            if not sold and d < START:
                continue
            inv_rows.append((f"V{car_id:06d}", s.store_id, d.date(), seg, make, 2026 - age, km,
                             round(market * (1 + ptm / 100), 2), round(market, 2), round(ptm, 1), photos,
                             interior, listing, quality, sold_on.date() if sold else None,
                             dts if sold else None, (AS_OF - d).days if not sold else None))
inventory = pd.DataFrame(inv_rows, columns=["vehicle_id", "store_id", "intake_date", "segment", "make_group",
                                            "model_year", "odometer_km", "list_price_lakh", "market_price_lakh",
                                            "price_to_market_pct", "photo_count", "has_interior_photos",
                                            "listing_completeness_pct", "photo_quality", "sold_date",
                                            "days_to_sell", "days_on_lot"])
inventory = inventory[(pd.to_datetime(inventory.sold_date) >= START) | inventory.sold_date.isna()]

# --------------------------------------------------------------------------
# Write
# --------------------------------------------------------------------------
export_cust = cust.drop(columns=["price_sensitive", "tier"])
stores.to_csv(OUT / "stores.csv", index=False)
leads.to_csv(OUT / "leads.csv", index=False)
deals.to_csv(OUT / "deals.csv", index=False)
advisors.to_csv(OUT / "fni_advisors.csv", index=False)
export_cust.to_csv(OUT / "customers.csv", index=False)
ros.to_csv(OUT / "repair_orders.csv", index=False)
inventory.to_csv(OUT / "used_inventory.csv", index=False)

truth = {
    "as_of": str(AS_OF.date()),
    "planted": {
        "slow_lead_response_store": 4,
        "service_promise_miss_store": 9,
        "poor_photo_store": 10,
        "pushy_advisor_obvious": PUSHY_ALL,
        "pushy_advisor_targeted": PUSHY_TARGETED,
        "mix_explained_advisor": MIX_ADVISOR,
    },
}
(OUT / "ground_truth.json").write_text(json.dumps(truth, indent=2))

print(f"stores {len(stores)}  leads {len(leads):,}  deals {len(deals):,}  customers {len(cust):,}  "
      f"repair orders {len(ros):,}  used cars {len(inventory):,}  pilot customers {cust.in_pilot.sum():,}")
