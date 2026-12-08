"""
Dataset C generator for ARC Pulse (dataset final/).

Combines:
  - Dataset A's production-scale volumes and continuous feature distributions
    (leads, deals, multi-year repair orders, used-car listings).
  - Dataset B's normalized relational schema, foreign keys, consent/disclosure
    governance, time-varying listing snapshots, and right-censoring views.
  - Realistic data-generating noise, continuous store/advisor random effects,
    cross-store customer journeys, survey non-response bias, and endogenous
    used-car price/photo updates (eliminating "eye-pleasing" step anomalies).
  - Parameterized multi-seed and clean null-dataset modes (G22 verification).

Outputs:
  - dataset final/arc_pulse.sqlite
  - dataset final/csv/*.csv
  - dataset final/ground_truth.json
"""
from __future__ import annotations

import argparse
import csv
import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DEFAULT_SEED = 20261207

START = pd.Timestamp("2025-12-01")
AS_OF = pd.Timestamp("2026-11-30")
PILOT_START = pd.Timestamp("2026-05-01")
PILOT_END = pd.Timestamp("2026-09-15")
FESTIVE_START = pd.Timestamp("2026-10-08")
FESTIVE_END = pd.Timestamp("2026-11-12")


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def iso(ts) -> str:
    return pd.Timestamp(ts).strftime("%Y-%m-%d")


STORES_SPEC = [
    # id, store_name, city, tier, size, brand, bays, monthly_enquiries
    (1, "Malviya Nagar", "Jaipur", "Metro", "Large", "A", 8, 430),
    (2, "Vaishali Nagar", "Jaipur", "Metro", "Large", "B", 8, 410),
    (3, "Tonk Road", "Jaipur", "Metro", "Large", "A", 8, 450),
    (4, "Sitapura", "Jaipur", "Metro", "Mid", "B", 6, 330),
    (5, "Sohna Road", "Gurugram", "Metro", "Large", "A", 8, 440),
    (6, "Jagatpura", "Jaipur", "Metro", "Mid", "B", 6, 320),
    (7, "Ajmer", "Ajmer", "Tier-2/3", "Mid", "A", 6, 240),
    (8, "Kota", "Kota", "Tier-2/3", "Mid", "B", 6, 250),
    (9, "Sikar", "Sikar", "Tier-2/3", "Small", "A", 5, 190),
    (10, "Alwar", "Alwar", "Tier-2/3", "Mid", "B", 6, 230),
    (11, "Bhilwara", "Bhilwara", "Tier-2/3", "Small", "A", 5, 180),
    (12, "Jhunjhunu", "Jhunjhunu", "Tier-2/3", "Small", "B", 5, 170),
]

SISTER_STORE = {
    1: 2, 2: 1, 3: 4, 4: 6, 5: 1, 6: 3,
    7: 8, 8: 7, 9: 12, 10: 9, 11: 7, 12: 9,
}

ADVISOR_NAMES = [
    "Rohit S.", "Neha K.", "Amit V.", "Pooja R.", "Vikas M.", "Sneha J.", "Karan T.",
    "Anjali P.", "Manish G.", "Ritu B.", "Deepak L.", "Swati N.", "Arjun D.", "Kavita C.",
    "Sanjay Y.", "Meena H.", "Gaurav A.", "Priya O.", "Nitin F.", "Shalini E.", "Rahul I.",
    "Divya U.", "Ashok W.", "Komal Z.", "Yash Q.", "Isha X.", "Hemant B.", "Tanvi D.",
]


def build_dataset(
    seed: int = DEFAULT_SEED,
    out_dir: Path | None = None,
    null_mode: bool = False,
    export_csv: bool = True,
    quiet: bool = False,
) -> dict:
    """Build Dataset C SQLite (and optional CSVs) for any random seed or clean null baseline."""
    out_root = Path(out_dir) if out_dir else ROOT
    out_root.mkdir(parents=True, exist_ok=True)
    csv_dir = out_root / "csv"
    if export_csv:
        csv_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)

    # 1. Stores
    stores_rows = [
        (sid, name, city, tier, size, brand, bays, enq, f"Store {sid} · {name}")
        for sid, name, city, tier, size, brand, bays, enq in STORES_SPEC
    ]
    store_meta = {
        sid: {
            "name": name, "city": city, "tier": tier, "size": size,
            "brand": brand, "bays": bays, "monthly_enquiries": enq,
            "metro": tier == "Metro",
        }
        for sid, name, city, tier, size, brand, bays, enq in STORES_SPEC
    }

    if null_mode:
        store_resp_mult = {sid: float(rng.lognormal(0.0, 0.10)) for sid in store_meta}
        store_appt_re = {sid: float(rng.normal(0.0, 0.08)) for sid in store_meta}
        store_show_re = {sid: float(rng.normal(0.0, 0.08)) for sid in store_meta}
        store_close_re = {sid: float(rng.normal(0.0, 0.08)) for sid in store_meta}
        store_promise_re = {sid: float(rng.normal(0.0, 0.14)) for sid in store_meta}
        store_photo_shift = {sid: float(rng.normal(0.0, 1.2)) for sid in store_meta}
        store_interior_p = {sid: float(np.clip(rng.normal(0.81, 0.03), 0.70, 0.90)) for sid in store_meta}
    else:
        store_resp_mult = {sid: float(rng.lognormal(0.0, 0.22)) for sid in store_meta}
        store_resp_mult[4] = 2.25
        store_resp_mult[6] = max(store_resp_mult[6], 1.45)

        store_appt_re = {sid: float(rng.normal(0.0, 0.14)) for sid in store_meta}
        store_show_re = {sid: float(rng.normal(0.0, 0.12)) for sid in store_meta}
        store_close_re = {sid: float(rng.normal(0.0, 0.12)) for sid in store_meta}

        store_promise_re = {sid: float(rng.normal(0.0, 0.25)) for sid in store_meta}
        store_promise_re[9] = 0.85
        store_promise_re[11] = max(store_promise_re[11], 0.35)

        store_photo_shift = {sid: float(rng.normal(0.0, 2.2)) for sid in store_meta}
        store_photo_shift[10] = -6.5
        store_interior_p = {sid: float(np.clip(rng.normal(0.81, 0.05), 0.65, 0.92)) for sid in store_meta}
        store_interior_p[10] = 0.48
        store_interior_p[8] = min(store_interior_p[8], 0.68)

    # 2. Store-day calendar (365 days)
    days = pd.date_range(START, AS_OF, freq="D")
    month_season = {
        12: 1.05, 1: 0.92, 2: 0.95, 3: 1.08, 4: 0.96, 5: 0.90,
        6: 0.86, 7: 0.86, 8: 0.95, 9: 1.08, 10: 1.32, 11: 1.15,
    }
    store_day_rows = []
    day_util = {}
    for sid, m in store_meta.items():
        for d in days:
            fest = int(FESTIVE_START <= d <= FESTIVE_END)
            sunday = d.weekday() == 6
            bays = 0 if sunday else (max(2, m["bays"] - 1) if fest else m["bays"])
            util = 0.0 if sunday else float(np.clip(rng.normal(0.76 + (0.14 if fest else 0.0), 0.14), 0.35, 1.25))
            day_util[(sid, iso(d))] = (fest, util)
            store_day_rows.append((sid, iso(d), fest, bays, round(util, 3)))

    # 3. Advisors (28 advisors)
    advisor_rows = []
    store_advisors = {sid: [] for sid in store_meta}
    idx = 0
    for sid, m in store_meta.items():
        k = 3 if m["size"] == "Large" else 2
        for r in range(1, k + 1):
            aid = f"FA-{sid:02d}-{r}"
            tenure = int(rng.integers(8, 72))
            advisor_rows.append((aid, sid, ADVISOR_NAMES[idx], r, tenure))
            store_advisors[sid].append(aid)
            idx += 1

    PUSHY_ALL = "FA-03-1"
    PUSHY_TARGETED = "FA-08-2"
    MIX_ADVISOR = "FA-03-2"
    if null_mode:
        adv_re = {row[0]: float(rng.normal(0.0, 0.14)) for row in advisor_rows}
    else:
        adv_re = {row[0]: float(rng.normal(0.0, 0.22)) for row in advisor_rows}
        adv_re[PUSHY_ALL] = 0.78
        adv_re[PUSHY_TARGETED] = 0.05
        adv_re[MIX_ADVISOR] = 0.04

    # 4. Unified Customer Pool
    SEGMENTS = ["Hatchback", "Sedan", "Compact SUV", "Premium SUV"]
    SEG_PRICE = {"Hatchback": 6.8, "Sedan": 9.8, "Compact SUV": 11.8, "Premium SUV": 19.2}
    SEG_EFFECT = {"Hatchback": -0.25, "Sedan": 0.0, "Compact SUV": 0.18, "Premium SUV": 0.40}
    FUELS = ["Petrol", "Diesel", "CNG", "EV"]

    customer_rows = []
    cust_info = {}

    def make_customer(cid: str, home_sid: int):
        metro = store_meta[home_sid]["metro"]
        lang = str(rng.choice(["Hindi", "English", "Marwari"], p=[0.54, 0.28, 0.18]))
        chan = str(rng.choice(["phone", "WhatsApp", "email"], p=[0.42, 0.38, 0.20]))
        consent = int(rng.random() < 0.85)
        dist = round(float(rng.gamma(2.1, 5.2) if metro else rng.gamma(2.0, 9.0)), 1)
        dist = max(0.4, dist)
        app = int(rng.random() < (0.44 if metro else 0.23))
        rural = int(rng.random() < (0.09 if metro else 0.54))
        ftb = int(rng.random() < 0.34)
        age_band = str(rng.choice(["18-30", "31-45", "46-60", "60+"], p=[0.27, 0.40, 0.23, 0.10]))
        price_sens = int(rng.random() < 0.40)
        latent_churn_u = float(rng.normal(0.0, 0.48))
        latent_fni_u = float(rng.normal(0.0, 0.40))
        customer_rows.append((cid, home_sid, lang, chan, consent, dist, app, ftb, rural, age_band))
        cust_info[cid] = {
            "home_store_id": home_sid, "metro": metro, "consent": consent, "distance_km": dist,
            "app_user": app, "first_time_buyer": ftb, "rural": rural, "age_band": age_band,
            "price_sensitive": price_sens, "latent_churn_u": latent_churn_u, "latent_fni_u": latent_fni_u,
        }

    store_weights = np.array([store_meta[s]["monthly_enquiries"] for s in range(1, 13)], dtype=float)
    store_weights /= store_weights.sum()

    N_BASE_SERVICE = 5000
    for i in range(1, N_BASE_SERVICE + 1):
        sid = int(rng.choice(np.arange(1, 13), p=store_weights))
        make_customer(f"C{i:05d}", sid)

    # 5. Leads, Contacts, Needs, and Deals
    SOURCES = ["Website", "OEM portal", "Marketplace", "Phone", "Social"]
    SRC_BASE_P = np.array([0.28, 0.22, 0.25, 0.15, 0.10])
    SRC_FEST_P = np.array([0.24, 0.19, 0.31, 0.12, 0.14])
    SRC_EFFECT = {"Website": 0.0, "OEM portal": 0.22, "Marketplace": -0.22, "Phone": 0.30, "Social": -0.38}
    NEEDS = ["first car", "family upgrade", "lower running cost", "commute"]

    lead_rows = []
    lead_contact_rows = []
    lead_need_rows = []
    deal_rows = []
    fi_product_rows = []
    truth_rows = []

    cust_seq = N_BASE_SERVICE
    lead_seq = 0
    deal_seq = 0
    vehicle_seq = 0
    vehicle_rows = []
    veh_info = {}

    for i in range(1, N_BASE_SERVICE + 1):
        cid = f"C{i:05d}"
        ci = cust_info[cid]
        vehicle_seq += 1
        vid = f"VEH{vehicle_seq:05d}"
        seg = str(rng.choice(SEGMENTS, p=[0.38, 0.24, 0.28, 0.10]))
        fuel = str(rng.choice(FUELS, p=[0.52, 0.22, 0.18, 0.08]))
        poff = int(rng.integers(0, (pd.Timestamp("2025-12-31") - pd.Timestamp("2020-06-01")).days))
        pdate = pd.Timestamp("2020-06-01") + pd.Timedelta(days=poff)
        wy = int(rng.choice([2, 3, 5], p=[0.35, 0.50, 0.15]))
        wexp = pdate + pd.Timedelta(days=wy * 365)
        interval = int(rng.choice([150, 180, 210], p=[0.30, 0.50, 0.20]))
        vehicle_rows.append((vid, cid, ci["home_store_id"], seg, fuel, iso(pdate), wy, iso(wexp), interval))
        veh_info[vid] = {
            "customer_id": cid, "selling_store_id": ci["home_store_id"], "segment": seg, "fuel": fuel,
            "purchase_date": pdate, "warranty_years": wy, "warranty_expiry": wexp, "interval": interval,
        }

    def record_fi_for_deal(did: str, adv: str, new_used: str, seg: str, price: float, financed: int,
                           ftb: int, rural: int, metro: bool, delivered_ts: pd.Timestamp, latent_fni: float, model_year_age: int):
        pushed_all = (not null_mode) and (adv == PUSHY_ALL)
        pushed_targ = (not null_mode) and (adv == PUSHY_TARGETED and (ftb == 1 or rural == 1))
        for prod in ("extended_warranty", "insurance_addon"):
            if prod == "extended_warranty":
                eligible = int(new_used == "New" or model_year_age <= 5)
            else:
                eligible = int(new_used == "New" or financed == 1 or rng.random() < 0.70)
            offered = int(eligible and rng.random() < 0.89)
            logit = (
                -0.75 + 0.95 * financed + SEG_EFFECT[seg] - 0.65 * (new_used == "Used")
                + 0.20 * metro + 0.30 * np.log(price / 8.5)
                + (0.25 if prod == "extended_warranty" else -0.10)
                + adv_re[adv] + latent_fni
            )
            if pushed_targ:
                logit += 0.95
            accepted = int(offered and rng.random() < sigmoid(logit))
            if not offered:
                disc = None
            else:
                missing_p = 0.44 if (pushed_all or pushed_targ) else 0.05
                disc = None if (accepted and rng.random() < missing_p) or (not accepted and rng.random() < 0.12) else 1
            fni_gross = int(max(3500, rng.normal(9200 if prod == "extended_warranty" else 8400, 1800))) if accepted else 0
            cancel_p = (0.16 if (pushed_all or pushed_targ or disc is None) else 0.055) if accepted else 0.0
            cancel_days = int(rng.integers(3, 35))
            cand_cancel = delivered_ts + pd.Timedelta(days=cancel_days)
            cancelled_on = iso(cand_cancel) if (accepted and rng.random() < cancel_p and cand_cancel <= AS_OF) else None
            fi_product_rows.append((did, prod, eligible, offered, accepted, disc, fni_gross, cancelled_on))
            if not null_mode and disc is None and accepted and (pushed_all or pushed_targ):
                truth_rows.append(("F02", "deal", did))
        if not null_mode and adv in (PUSHY_ALL, PUSHY_TARGETED):
            truth_rows.append(("F01", "deal", did))
        if not null_mode and adv == MIX_ADVISOR:
            truth_rows.append(("F03", "deal", did))

    prospect_ids = []
    for sid, m in store_meta.items():
        metro = m["metro"]
        resp_base = (21.0 if metro else 29.0) * store_resp_mult[sid]
        for d in days:
            fest, util = day_util[(sid, iso(d))]
            lam = m["monthly_enquiries"] / 30.4 * month_season[d.month] * (1.12 if fest else 1.0)
            n = int(rng.poisson(lam))
            if n == 0:
                continue
            p_src = SRC_FEST_P if fest else SRC_BASE_P
            sources = rng.choice(SOURCES, size=n, p=p_src)
            for i in range(n):
                lead_seq += 1
                lid = f"L{lead_seq:06d}"
                r_reuse = rng.random()
                if r_reuse < 0.06:
                    cid = f"C{int(rng.integers(1, N_BASE_SERVICE + 1)):05d}"
                elif r_reuse < 0.15 and len(prospect_ids) > 200:
                    cid = prospect_ids[int(rng.integers(0, len(prospect_ids)))]
                else:
                    cust_seq += 1
                    cid = f"C{cust_seq:05d}"
                    make_customer(cid, sid)
                    prospect_ids.append(cid)
                ci = cust_info[cid]
                src = str(sources[i])
                need = str(rng.choice(NEEDS))
                horizon = int(rng.choice([7, 30, 90, 180], p=[0.24, 0.34, 0.25, 0.17]))
                var_unavail = int(rng.random() < (0.24 if fest else 0.13))

                miss_resp_p = 0.08 if null_mode else (0.13 if sid == 4 else 0.07)
                if rng.random() < miss_resp_p:
                    resp = None
                    effective_resp = resp_base * 2.4
                else:
                    resp = round(float(np.clip(rng.lognormal(np.log(resp_base), 0.72), 1.5, 2400.0)), 1)
                    effective_resp = resp

                src_eff = SRC_EFFECT[src]
                intent_u = float(rng.normal(0.0, 0.55))
                p_appt = sigmoid(
                    (0.24 if metro else 0.05) + store_appt_re[sid] + src_eff
                    - 0.45 * np.log(effective_resp / 22.0) - 0.22 * var_unavail
                    - 0.002 * max(0, horizon - 30) + intent_u
                )
                appt = int(resp is not None and rng.random() < p_appt)
                p_show = sigmoid((0.78 if metro else 0.62) + store_show_re[sid] + 0.25 * src_eff + 0.35 * intent_u)
                showed = int(appt and rng.random() < p_show)

                td_offset = int(rng.integers(0, 7))
                td_date = d + pd.Timedelta(days=td_offset)
                test_drive_on = iso(td_date) if (showed and td_date <= AS_OF) else None

                p_close = sigmoid(
                    (-0.78 if metro else -0.96) + store_close_re[sid] + 0.20 * src_eff
                    - 0.50 * var_unavail - (0.18 if fest else 0.0) + 0.40 * intent_u
                )
                will_sell = bool(test_drive_on is not None and rng.random() < p_close)
                deliv_offset = int(rng.integers(1, 22))
                deliv_date = td_date + pd.Timedelta(days=deliv_offset)
                sold_by_cutoff = will_sell and (deliv_date <= AS_OF)

                if sold_by_cutoff:
                    status = "delivered"
                elif (AS_OF - d).days <= 30 or horizon >= 90 or (will_sell and deliv_date > AS_OF):
                    status = "open"
                else:
                    status = "lost"

                lead_rows.append((
                    lid, cid, sid, iso(d), src, need, horizon, resp, appt, showed,
                    test_drive_on, var_unavail, status,
                ))

                if resp is not None:
                    lead_contact_rows.append((lid, iso(d), resp, "enquiry_reply", "inbound"))
                    if appt and rng.random() < 0.55 and d + pd.Timedelta(days=1) <= AS_OF:
                        lead_contact_rows.append((lid, iso(d + pd.Timedelta(days=1)), round(float(rng.uniform(30, 360)), 1), "appointment_confirm", "outbound_followup"))

                barrier = ("running cost and EMI" if need == "lower running cost"
                           else "budget and test drive" if need == "first car"
                           else "usage and variant fit")
                lead_need_rows.append((lid, iso(d), "current", need, barrier, horizon))
                if horizon >= 90:
                    fut_goal = "more seating" if need == "family upgrade" else ("longer commute" if need == "commute" else "planned vehicle replacement")
                    lead_need_rows.append((lid, iso(d), "future", fut_goal, "reconfirm planned change before follow-up", horizon))

                if ci["consent"] == 0:
                    truth_rows.append(("A05", "lead", lid))
                if var_unavail:
                    truth_rows.append(("A03", "lead", lid))
                if resp is not None and resp >= 120:
                    truth_rows.append(("A01", "lead", lid))
                if not null_mode and sid == 4 and resp is not None and resp >= 90:
                    truth_rows.append(("B02", "lead", lid))
                if need == "lower running cost":
                    truth_rows.append(("A02", "lead", lid))
                if horizon >= 90:
                    truth_rows.append(("A04", "lead", lid))
                if fest:
                    truth_rows.append(("B01", "lead", lid))

                if sold_by_cutoff:
                    deal_seq += 1
                    did = f"D{deal_seq:06d}"
                    deliv_sid = SISTER_STORE[sid] if rng.random() < 0.08 else sid
                    if deliv_sid != sid:
                        truth_rows.append(("A06", "lead", lid))
                    adv = str(rng.choice(store_advisors[deliv_sid]))
                    deliv_metro = store_meta[deliv_sid]["metro"]
                    if not null_mode and adv == MIX_ADVISOR:
                        seg = str(rng.choice(SEGMENTS, p=[0.10, 0.15, 0.33, 0.42]))
                        used = rng.random() < 0.10
                        financed = int(rng.random() < 0.82)
                    elif not null_mode and adv == PUSHY_TARGETED:
                        seg = str(rng.choice(SEGMENTS, p=[0.55, 0.27, 0.15, 0.03]))
                        used = rng.random() < 0.55
                        financed = int(rng.random() < 0.38)
                    elif deliv_metro:
                        seg = str(rng.choice(SEGMENTS, p=[0.26, 0.25, 0.32, 0.17]))
                        used = rng.random() < 0.25
                        financed = int(rng.random() < 0.68)
                    else:
                        seg = str(rng.choice(SEGMENTS, p=[0.44, 0.25, 0.25, 0.06]))
                        used = rng.random() < 0.40
                        financed = int(rng.random() < 0.50)

                    new_used = "Used" if used else "New"
                    age_yr = int(rng.integers(1, 7)) if used else 0
                    price = round(float(SEG_PRICE[seg] * rng.lognormal(0, 0.15) * (0.62 if used else 1.0)), 2)
                    front_gross = int(max(4500, price * 1e5 * (0.022 if not used else 0.055) * rng.lognormal(0, 0.28)))
                    sales_csi = int(np.clip(round(rng.normal(8.1 - (0.35 if (not null_mode and deliv_sid == 4) else 0.0), 1.0)), 1, 10))
                    pay = "finance" if financed else "cash"
                    deal_rows.append((
                        did, lid, cid, sid, deliv_sid, adv, iso(deliv_date), new_used, seg, price,
                        pay, financed, ci["first_time_buyer"], ci["rural"], ci["age_band"], front_gross, sales_csi,
                    ))
                    record_fi_for_deal(did, adv, new_used, seg, price, financed, ci["first_time_buyer"],
                                       ci["rural"], deliv_metro, deliv_date, ci["latent_fni_u"], age_yr)
                    if not used and deliv_date <= pd.Timestamp("2026-05-31"):
                        vehicle_seq += 1
                        vid = f"VEH{vehicle_seq:05d}"
                        wy = int(rng.choice([2, 3, 5], p=[0.25, 0.55, 0.20]))
                        wexp = deliv_date + pd.Timedelta(days=wy * 365)
                        interval = int(rng.choice([150, 180, 210], p=[0.30, 0.50, 0.20]))
                        fuel = str(rng.choice(FUELS, p=[0.52, 0.20, 0.18, 0.10]))
                        vehicle_rows.append((vid, cid, deliv_sid, seg, fuel, iso(deliv_date), wy, iso(wexp), interval))
                        veh_info[vid] = {
                            "customer_id": cid, "selling_store_id": deliv_sid, "segment": seg, "fuel": fuel,
                            "purchase_date": deliv_date, "warranty_years": wy, "warranty_expiry": wexp, "interval": interval,
                        }

    sold_by_store = pd.DataFrame(
        deal_rows,
        columns=[
            "id", "lead_id", "customer_id", "origin_store_id", "store_id", "advisor_id",
            "delivered_on", "new_used", "vehicle_segment", "price_lakh", "payment",
            "financed", "first_time_buyer", "rural", "customer_age_band", "front_gross", "sales_csi_score",
        ],
    ).groupby("store_id").size().to_dict()
    for sid, m in store_meta.items():
        metro = m["metro"]
        n_walk = int(rng.poisson(sold_by_store.get(sid, 200) * 0.90))
        for _ in range(n_walk):
            deal_seq += 1
            did = f"D{deal_seq:06d}"
            d = days[int(rng.integers(0, len(days)))]
            cust_seq += 1
            cid = f"C{cust_seq:05d}"
            make_customer(cid, sid)
            ci = cust_info[cid]
            adv = str(rng.choice(store_advisors[sid]))
            if not null_mode and adv == MIX_ADVISOR:
                seg = str(rng.choice(SEGMENTS, p=[0.10, 0.15, 0.33, 0.42]))
                used = rng.random() < 0.10
                financed = int(rng.random() < 0.82)
            elif not null_mode and adv == PUSHY_TARGETED:
                seg = str(rng.choice(SEGMENTS, p=[0.55, 0.27, 0.15, 0.03]))
                used = rng.random() < 0.55
                financed = int(rng.random() < 0.38)
            elif metro:
                seg = str(rng.choice(SEGMENTS, p=[0.26, 0.25, 0.32, 0.17]))
                used = rng.random() < 0.25
                financed = int(rng.random() < 0.68)
            else:
                seg = str(rng.choice(SEGMENTS, p=[0.44, 0.25, 0.25, 0.06]))
                used = rng.random() < 0.40
                financed = int(rng.random() < 0.50)
            new_used = "Used" if used else "New"
            age_yr = int(rng.integers(1, 7)) if used else 0
            price = round(float(SEG_PRICE[seg] * rng.lognormal(0, 0.15) * (0.62 if used else 1.0)), 2)
            front_gross = int(max(4500, price * 1e5 * (0.022 if not used else 0.055) * rng.lognormal(0, 0.28)))
            sales_csi = int(np.clip(round(rng.normal(8.1 - (0.35 if (not null_mode and sid == 4) else 0.0), 1.0)), 1, 10))
            pay = "finance" if financed else "cash"
            deal_rows.append((
                did, None, cid, sid, sid, adv, iso(d), new_used, seg, price,
                pay, financed, ci["first_time_buyer"], ci["rural"], ci["age_band"], front_gross, sales_csi,
            ))
            record_fi_for_deal(did, adv, new_used, seg, price, financed, ci["first_time_buyer"],
                               ci["rural"], metro, d, ci["latent_fni_u"], age_yr)

    # 6. Service Histories, Surveys, Appointments & Randomized Win-Back Cycles
    SEG_RO_MULT = {"Hatchback": 0.80, "Sedan": 1.00, "Compact SUV": 1.20, "Premium SUV": 1.85}
    ro_rows = []
    survey_rows = []
    appt_rows = []
    cycle_rows = []
    service_action_rows = []

    ro_seq = 0
    appt_seq = 0
    cycle_seq = 0

    for vid, vi in veh_info.items():
        cid = vi["customer_id"]
        ci = cust_info[cid]
        home_sid = ci["home_store_id"]
        t = vi["purchase_date"]
        last_csi = 8.4
        last_complaint = 0
        visits = 0
        pilot_used = False

        while True:
            due = t + pd.Timedelta(days=vi["interval"])
            if due > AS_OF:
                break
            warranty_active = int(due <= vi["warranty_expiry"])
            in_analysis_window = due >= START
            prefers_weekend = int(rng.random() < 0.28)
            prior_noshow = int(visits > 0 and rng.random() < (0.28 if prefers_weekend else 0.13))

            decision_dt = max(START, due - pd.Timedelta(days=14))
            followup_end = due + pd.Timedelta(days=45)

            offer_sent = 0
            arm = None
            if in_analysis_window:
                cycle_seq += 1
                cyid = f"SC{cycle_seq:06d}"
                eligible = (ci["consent"] == 1) and (last_complaint == 0)
                if not eligible:
                    arm = "ineligible"
                elif PILOT_START <= due <= PILOT_END and not pilot_used:
                    arm = "offer" if rng.random() < 0.50 else "holdout"
                    pilot_used = True
                    offer_sent = int(arm == "offer")
                else:
                    arm = "observational"
                cycle_rows.append((cyid, vid, iso(decision_dt), iso(due), iso(followup_end), arm, prefers_weekend, warranty_active))
                if offer_sent:
                    act_name = "weekend_slot" if prefers_weekend else ("itemized_estimate" if not warranty_active else "pickup_reminder")
                    service_action_rows.append((cyid, vid, iso(decision_dt), act_name, int(rng.integers(45, 160))))
                if not warranty_active:
                    truth_rows.append(("S01", "cycle", cyid))
                if prior_noshow and prefers_weekend:
                    truth_rows.append(("S02", "cycle", cyid))
                if last_complaint:
                    truth_rows.append(("S03", "cycle", cyid))
                if followup_end > AS_OF:
                    truth_rows.append(("S04", "cycle", cyid))

            months_post_war = max(0.0, (due - vi["warranty_expiry"]).days / 30.4)
            logit = (
                0.35 + 1.85 * warranty_active - 0.03 * min(months_post_war, 24.0)
                - 0.032 * ci["distance_km"]
                + 0.40 * ci["app_user"] + 0.52 * (last_csi - 8.2)
                - 0.72 * last_complaint - 0.48 * (prior_noshow and prefers_weekend)
                - 0.45 * ci["price_sensitive"] * (1 - warranty_active)
                - 0.35 * ((not ci["metro"]) and (1 - warranty_active))
                + 0.05 * min(visits, 6) + ci["latent_churn_u"]
            )
            if offer_sent and not null_mode:
                if not warranty_active:
                    logit += 0.42 if ci["distance_km"] < 25 else 0.15
                    logit += 0.22 * ci["price_sensitive"]
                else:
                    logit += 0.05

            returned = rng.random() < sigmoid(logit)
            if not returned:
                if prior_noshow and in_analysis_window:
                    appt_seq += 1
                    bk = min(AS_OF, max(START, due - pd.Timedelta(days=18)))
                    sc = min(AS_OF, bk + pd.Timedelta(days=5))
                    appt_rows.append((f"AP{appt_seq:06d}", vid, home_sid, iso(bk), iso(sc), "no_show"))
                break

            visit = due + pd.Timedelta(days=int(rng.integers(-16, 36)))
            if visit > AS_OF:
                break

            visit_sid = SISTER_STORE[home_sid] if rng.random() < 0.10 else home_sid
            if visit_sid != home_sid and in_analysis_window:
                truth_rows.append(("S05", "vehicle", vid))

            if in_analysis_window:
                if prior_noshow:
                    appt_seq += 1
                    sc = min(visit - pd.Timedelta(days=1), due - pd.Timedelta(days=14))
                    bk = sc - pd.Timedelta(days=5)
                    appt_rows.append((f"AP{appt_seq:06d}", vid, home_sid, iso(bk), iso(sc), "no_show"))
                appt_seq += 1
                bk = visit - pd.Timedelta(days=int(rng.integers(1, 8)))
                appt_rows.append((f"AP{appt_seq:06d}", vid, visit_sid, iso(bk), iso(visit), "completed"))

            ro_seq += 1
            roid = f"RO{ro_seq:06d}"
            _, util = day_util.get((visit_sid, iso(visit)), (0, 0.78))
            miss_logit = -2.1 + store_promise_re[visit_sid] + 0.9 * max(0.0, util - 0.80)
            promise_miss = int(rng.random() < sigmoid(miss_logit))
            wait_hours = round(float(rng.gamma(2.1, 1.9) + (rng.gamma(2.0, 2.8) if promise_miss else 0.0)), 1)
            complaint = int(rng.random() < (0.22 if promise_miss else 0.06))
            job_type = ("complaint_revisit" if last_complaint else
                        ("warranty_repair" if warranty_active and rng.random() < 0.15 else
                         ("wear_tear" if not warranty_active and rng.random() < 0.35 else "routine")))
            base_amt = 2850 if warranty_active else 5350
            ro_amt = int(max(650, base_amt * SEG_RO_MULT[vi["segment"]] * rng.lognormal(0, 0.32)))

            ro_rows.append((roid, vid, cid, visit_sid, iso(visit), job_type, ro_amt, warranty_active, promise_miss, wait_hours, complaint))

            true_csi = float(np.clip(rng.normal(8.6 - 1.9 * promise_miss - 0.7 * complaint, 0.95), 1.0, 10.0))
            resp_p = 0.44 if null_mode else (0.12 if visit_sid == 12 else (0.52 if promise_miss else 0.44))
            if rng.random() < resp_p:
                recv = min(AS_OF, visit + pd.Timedelta(days=int(rng.integers(1, 5))))
                survey_rows.append((roid, vid, visit_sid, iso(recv), round(true_csi, 1)))
                if not null_mode and visit_sid == 12 and in_analysis_window:
                    truth_rows.append(("B03", "store", str(visit_sid)))

            last_csi = true_csi
            last_complaint = complaint
            visits += 1
            t = visit

    # 7. Used Inventory & Time-Varying Snapshots
    MAKE_GROUPS = ["Popular", "Mid", "Premium"]
    used_listing_rows = []
    snapshot_rows = []
    car_seq = 0
    intake_days = pd.date_range(START - pd.Timedelta(days=60), AS_OF, freq="D")

    for sid, m in store_meta.items():
        metro = m["metro"]
        per_day = (1.6 if metro else 1.0) * (1.2 if m["size"] == "Large" else 1.0)
        for d in intake_days:
            k_cars = int(rng.poisson(per_day))
            for _ in range(k_cars):
                car_seq += 1
                lid = f"V{car_seq:06d}"
                seg = str(rng.choice(SEGMENTS, p=[0.42, 0.22, 0.28, 0.08]))
                make = str(rng.choice(MAKE_GROUPS, p=[0.60, 0.30, 0.10]))
                age = int(rng.integers(1, 10))
                km = int(max(5000, rng.normal(12000 * age, 4200 * np.sqrt(age))))
                cond = str(rng.choice(["A", "B", "C"], p=[0.30, 0.52, 0.18]))
                cond_mult = {"A": 0.90, "B": 1.00, "C": 1.24}[cond]
                market = round(float(SEG_PRICE[seg] * {"Popular": 0.9, "Mid": 1.0, "Premium": 1.5}[make] * (0.88 ** age)), 2)

                overpriced = rng.random() < 0.18
                ptm = round(float(np.clip(rng.normal(8.0 if overpriced else 0.0, 3.2), -12.0, 20.0)), 1)
                photos = int(np.clip(rng.normal(21.0 + store_photo_shift[sid], 5.5), 3, 40))
                interior = int(rng.random() < store_interior_p[sid])
                poor_comp_store = (not null_mode) and (sid == 10)
                listing_comp = int(np.clip(rng.normal(75 if poor_comp_store else 86, 10), 40, 100))
                photo_qual = int(np.clip(round(rng.normal(3.0 if poor_comp_store else 3.7, 0.8)), 1, 5))
                insp = int(rng.random() < (0.55 if poor_comp_store else 0.85))

                unobserved_u = float(rng.lognormal(0.0, 0.24))
                base = {"Hatchback": 24, "Sedan": 31, "Compact SUV": 26, "Premium SUV": 38}[seg]
                mult = (
                    np.exp(0.042 * ptm)
                    * (1.0 + 0.48 * np.exp(-photos / 9.0))
                    * (1.0 if interior else 1.20)
                    * (1.0 + 0.011 * max(0, 85 - listing_comp))
                    * (1.0 + 0.05 * (4 - photo_qual))
                    * (1.0 + 0.025 * max(0, age - 5))
                    * (1.0 + 0.10 * (make == "Premium"))
                    * (1.07 if not metro else 1.0)
                    * cond_mult
                    * unobserved_u
                    / (month_season[d.month] ** 0.5)
                )
                dts = max(3, int(rng.gamma(7.5, base * mult / 7.5)))
                sold_on = d + pd.Timedelta(days=dts)
                sold = sold_on <= AS_OF
                if sold and sold_on < START:
                    continue

                sold_str = iso(sold_on) if sold else None
                used_listing_rows.append((lid, sid, seg, make, 2026 - age, km, cond, iso(d), sold_str))

                end_obs = min(sold_on, AS_OF) if sold else AS_OF
                cur_ptm = ptm
                cur_photos = photos
                cur_int = interior
                cur_comp = listing_comp
                cur_qual = photo_qual
                cur_insp = insp
                remediated = False

                max_age = (end_obs - d).days
                for age_d in range(0, max_age + 1, 7):
                    obs_dt = d + pd.Timedelta(days=age_d)
                    if not remediated and age_d >= 21:
                        if cur_ptm > 4.0 and rng.random() < 0.48:
                            cur_ptm = round(cur_ptm - float(rng.uniform(3.0, 6.0)), 1)
                            remediated = True
                        if (cur_photos < 14 or cur_int == 0) and rng.random() < 0.42:
                            cur_photos = int(np.clip(cur_photos + rng.integers(8, 16), 12, 32))
                            cur_int = 1
                            cur_comp = max(cur_comp, int(rng.integers(85, 98)))
                            cur_insp = 1
                            remediated = True
                    list_p = round(market * (1.0 + cur_ptm / 100.0), 2)
                    snapshot_rows.append((
                        lid, iso(obs_dt), list_p, market, cur_ptm, cur_photos, cur_int, cur_comp, cur_qual, cur_insp,
                    ))

                if photos < 14 or interior == 0:
                    truth_rows.append(("I01", "listing", lid))
                elif overpriced:
                    truth_rows.append(("I02", "listing", lid))
                if not sold:
                    truth_rows.append(("I03", "listing", lid))

    # 8. Build SQLite DB, Run Checks, & Export CSVs
    target = out_root / "arc_pulse.sqlite"
    tmp = out_root / "arc_pulse.sqlite.tmp"
    tmp.unlink(missing_ok=True)
    db = sqlite3.connect(tmp)
    db.executescript((ROOT / "schema.sql").read_text())

    with (ROOT / "cases.psv").open() as f:
        cases = list(csv.DictReader(f, delimiter="|"))
    db.executemany("INSERT INTO case_catalog VALUES (?,?,?,?,?,?,?,?,?,?)", [tuple(r.values()) for r in cases])

    def insert_many(table: str, rows: list[tuple]):
        if not rows:
            return
        ph = ",".join("?" for _ in rows[0])
        db.executemany(f"INSERT INTO {table} VALUES ({ph})", rows)

    insert_many("store", stores_rows)
    insert_many("store_day", store_day_rows)
    insert_many("advisor", advisor_rows)
    insert_many("customer", customer_rows)
    insert_many("vehicle", vehicle_rows)
    insert_many("lead", lead_rows)
    insert_many("lead_contact", lead_contact_rows)
    insert_many("lead_need", lead_need_rows)
    insert_many("deal", deal_rows)
    insert_many("fi_product", fi_product_rows)
    insert_many("service_cycle", cycle_rows)
    insert_many("appointment", appt_rows)
    insert_many("repair_order", ro_rows)
    insert_many("service_survey", survey_rows)
    insert_many("service_action", service_action_rows)
    insert_many("used_listing", used_listing_rows)
    insert_many("listing_snapshot", snapshot_rows)
    insert_many("fixture_truth", sorted(set(truth_rows)))

    db.execute("""
    INSERT INTO decision_log
      (case_id, entity_type, entity_id, evaluated_at, rule_version, evidence, competing_explanation,
       recommendation, reviewer_decision, executed_at, outcome_due_on, outcome_on, outcome)
    SELECT 'S02', 'cycle', s.id, s.decision_on, 'dataset-c-v1',
           'Prior missed weekday appointment with weekend preference',
           'Customer may have booked at a sister rooftop',
           'Offer weekend slot after checking bay capacity',
           'approved', a.action_on, s.followup_end,
           CASE WHEN s.returned_in_group IS NOT NULL THEN s.followup_end END,
           CASE s.returned_in_group WHEN 1 THEN 'group service completed' WHEN 0 THEN 'no group visit' END
    FROM service_outcome s
    JOIN service_action a ON a.cycle_id = s.id
    JOIN fixture_truth f ON f.entity_type = 'cycle' AND f.entity_id = s.id AND f.case_id = 'S02'
    ORDER BY s.id
    LIMIT 8
    """)
    if not null_mode:
        db.execute("""
        INSERT INTO decision_log
          (case_id, entity_type, entity_id, evaluated_at, rule_version, evidence, competing_explanation,
           recommendation, reviewer_decision, executed_at, outcome_due_on, outcome_on, outcome)
        SELECT 'F02', 'deal', f.entity_id, d.delivered_on, 'dataset-c-v1',
               'Accepted F&I add-on without recorded disclosure in matched peer cohort',
               'Paper consent form may not have synced to DMS',
               'Audit deal jacket and re-confirm customer consent',
               'pending_review', NULL, date(d.delivered_on, '+30 days'), NULL, NULL
        FROM fixture_truth f
        JOIN deal d ON d.id = f.entity_id
        WHERE f.case_id = 'F02' AND f.entity_type = 'deal'
        ORDER BY d.delivered_on DESC
        LIMIT 4
        """)

    db.commit()

    fk_err = db.execute("PRAGMA foreign_key_check").fetchall()
    assert fk_err == [], f"FK error: {fk_err[:5]}"
    ic = db.execute("PRAGMA integrity_check").fetchone()
    assert ic == ("ok",), f"Integrity error: {ic}"

    checks_sql = (ROOT / "checks.sql").read_text()
    for q in [x.strip() for x in checks_sql.split(";") if x.strip() and not all(l.strip().startswith("--") or not l.strip() for l in x.splitlines())]:
        res = db.execute(q).fetchone()[0]
        assert res == 0, f"Check failed ({res} rows): {q}"

    if export_csv:
        tables_to_export = [
            "case_catalog", "store", "store_day", "advisor", "customer", "vehicle",
            "lead", "lead_contact", "lead_need", "deal", "fi_product",
            "service_cycle", "appointment", "repair_order", "service_survey",
            "service_action", "used_listing", "listing_snapshot",
            "fixture_truth", "decision_log",
            "service_outcome", "lead_outcome", "listing_outcome", "fi_cohort",
        ]
        for t in tables_to_export:
            pd.read_sql_query(f"SELECT * FROM {t}", db).to_csv(csv_dir / f"{t}.csv", index=False)

    db.close()
    tmp.replace(target)

    truth = {
        "as_of": str(AS_OF.date()),
        "seed": int(seed),
        "null_mode": bool(null_mode),
        "dataset": "Dataset C (Null Baseline)" if null_mode else "Dataset C (Unified Realistic Prototype)",
        "planted": {} if null_mode else {
            "slow_lead_response_store": 4,
            "service_promise_miss_store": 9,
            "poor_photo_store": 10,
            "low_survey_volume_store": 12,
            "pushy_advisor_obvious": PUSHY_ALL,
            "pushy_advisor_targeted": PUSHY_TARGETED,
            "mix_explained_advisor": MIX_ADVISOR,
        },
    }
    (out_root / "ground_truth.json").write_text(json.dumps(truth, indent=2))

    summary = {
        "db_path": str(target),
        "seed": int(seed),
        "null_mode": bool(null_mode),
        "customers": len(customer_rows),
        "vehicles": len(vehicle_rows),
        "leads": len(lead_rows),
        "deals": len(deal_rows),
        "fi_products": len(fi_product_rows),
        "repair_orders": len(ro_rows),
        "surveys": len(survey_rows),
        "used_listings": len(used_listing_rows),
        "snapshots": len(snapshot_rows),
    }
    if not quiet:
        print(
            f"Built Dataset C (seed={seed}, null={null_mode}): "
            f"customers={summary['customers']:,}  vehicles={summary['vehicles']:,}  "
            f"leads={summary['leads']:,}  deals={summary['deals']:,}  "
            f"fi_products={summary['fi_products']:,}  repair_orders={summary['repair_orders']:,}  "
            f"surveys={summary['surveys']:,}  used_listings={summary['used_listings']:,}  "
            f"snapshots={summary['snapshots']:,}"
        )
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Build Dataset C SQLite and CSVs")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--null", action="store_true", help="Generate clean null dataset with zero planted anomalies")
    p.add_argument("--no-csv", action="store_true", help="Skip CSV export (faster multi-seed runs)")
    args = p.parse_args()
    build_dataset(seed=args.seed, out_dir=args.out_dir, null_mode=args.null, export_csv=not args.no_csv)
