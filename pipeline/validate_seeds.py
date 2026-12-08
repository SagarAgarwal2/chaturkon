"""
20-seed robustness, clean Null-Dataset calibration, and empirical Statistical Power Curve verifier (G22 + Issues 2 & 4).

Generates 20 independent seeds + 1 clean Null Dataset (zero planted anomalies), computes:
  - Per-problem empirical detection rate across 20 seeds (using size-normalized Store 10 per-car exposure & de-noised EB spread)
  - Null-dataset false-alarm rate (expect 0/120 benchmark, 0/28 F&I)
  - Monte Carlo Statistical Power Curve over a Store-9-sized store (N=55 quarterly ROs) for
    promise-miss gaps of +5, +10, +20, and +30 pct pts under BH q < 0.05 vs persistence rule (q < 0.25 & >= 2 mo).

Writes: artifacts/seed_validation.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))

import benchmark
import churn
import common
import days_to_sell
import fni
from common import ARTIFACTS

GEN_PATH = ROOT / "dataset final" / "generate.py"
spec = importlib.util.spec_from_file_location("dataset_gen", GEN_PATH)
dataset_gen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dataset_gen)


def compute_power_curve(n_draws: int = 400, seed: int = 2026) -> list[dict]:
    """
    Measure exact BH FDR power vs effect size for a small Tier-2 store (~55 quarterly ROs)
    at baseline 10% promise-miss rate across +5, +10, +20, +30 pct-pt gaps (Issue 4).
    """
    rng = np.random.default_rng(seed)
    n_ro = 55
    p_base = 0.10
    tau_eb = 2.30  # typical de-noised Tier-2 promise-miss EB dispersion in pct pts
    out = []
    # 119 other null p-values from Uniform(0,1) represent the full 120-cell testing backdrop
    for gap_pts in (5, 10, 20, 30):
        p_true = min(0.95, p_base + gap_pts / 100.0)
        hits_bh05 = 0
        hits_pers = 0
        for _ in range(n_draws):
            k_miss = rng.binomial(n_ro, p_true)
            rate = k_miss / n_ro * 100.0
            se = math.sqrt((rate / 100.0) * (1.0 - rate / 100.0) / n_ro) * 100.0
            se = max(se, 2.0)
            z = (rate - p_base * 100.0) / math.sqrt(tau_eb ** 2 + se ** 2)
            p_cell = float(2.0 * stats.norm.sf(abs(z)))
            p_all = np.concatenate([[p_cell], rng.uniform(0.0, 1.0, 118)])
            q0 = float(common.benjamini_hochberg(p_all)[0])
            if z >= 2.0 and q0 < 0.05:
                hits_bh05 += 1
            # Simulate persistence: check if 2 of 3 sub-months (~18 ROs each) reach monthly z >= 1.5
            m_hits = 0
            for _m in range(3):
                km = rng.binomial(18, p_true)
                rm = km / 18.0 * 100.0
                sem = max(math.sqrt((rm / 100.0) * (1.0 - rm / 100.0) / 18.0) * 100.0, 3.0)
                if (rm - p_base * 100.0) / math.sqrt(tau_eb ** 2 + sem ** 2) >= 1.5:
                    m_hits += 1
            if z >= 2.0 and (q0 < 0.05 or (q0 < 0.25 and m_hits >= 2)):
                hits_pers += 1
        out.append({
            "gap_pct_pts": gap_pts,
            "detection_bh_q05_pct": round(hits_bh05 / n_draws * 100.0, 1),
            "detection_fdr_or_persist_pct": round(hits_pers / n_draws * 100.0, 1),
        })
    return out


def evaluate_once(seed: int, null_mode: bool, tmp_dir: Path) -> dict:
    sub = tmp_dir / f"s_{seed}_{'null' if null_mode else 'planted'}"
    dataset_gen.build_dataset(seed=seed, out_dir=sub, null_mode=null_mode, export_csv=False, quiet=True)
    dbp = sub / "arc_pulse.sqlite"

    ch = churn.run(db_path=dbp, fast_ci=True)
    bm = benchmark.run(churn_retention=ch["store_retention"], db_path=dbp)
    dts = days_to_sell.run(db_path=dbp)
    fa = fni.run(db_path=dbp)

    bm_flagged = {(c["store_id"], c["kpi"]) for c in bm["cells"] if c["flag_peer"]}
    planted_bm = {
        (4, "lead_response_min"), (4, "unlogged_response_pct"), (4, "close_rate"), (4, "appointment_rate"),
        (9, "promise_miss_rate"), (11, "promise_miss_rate"),
    }
    unplanted_bm = bm_flagged - planted_bm

    fni_conduct = {a["advisor_id"] for a in fa["advisors"] if a["verdict"] == "conduct_review"}
    unplanted_fni = fni_conduct - {"FA-03-1", "FA-08-2"}

    # Issue 2: Rank DTS ageing store fairly by size-normalized excess exposure per car (and flagged share)
    top_dts_per_car = max(dts["store_view"], key=lambda s: s["cost_at_risk_per_car"])["store_id"]
    top_dts_share = max(dts["store_view"], key=lambda s: s["flagged_share"])["store_id"]

    fa_08_2 = next(a for a in fa["advisors"] if a["advisor_id"] == "FA-08-2")
    fa_03_2 = next(a for a in fa["advisors"] if a["advisor_id"] == "FA-03-2")
    fa_01_2 = next(a for a in fa["advisors"] if a["advisor_id"] == "FA-01-2")
    s12_csi = next(c for c in bm["cells"] if c["store_id"] == 12 and c["kpi"] == "service_csi")

    return {
        "seed": seed,
        "null_mode": null_mode,
        "checks": {
            "store4_response_sla_flagged": (4, "lead_response_min") in bm_flagged,
            "store4_close_rate_alone_flagged": (4, "close_rate") in bm_flagged,
            "store9_promise_flagged": (9, "promise_miss_rate") in bm_flagged,
            "store12_csi_insufficient_or_protected": not s12_csi["flag_peer"],
            "store10_top_ageing_per_car": top_dts_per_car == 10,
            "store10_top_overdue_share": top_dts_share == 10,
            "fa_03_1_conduct_flagged": "FA-03-1" in fni_conduct,
            "fa_08_2_hidden_conduct_flagged": ("FA-08-2" in fni_conduct) and (not fa_08_2["flag_raw"]),
            "fa_01_2_not_misbranded_pusher": fa_01_2["verdict"] != "conduct_review",
            "fa_03_2_mix_cleared": not fa_03_2["excess_attach"],
            "uplift_top30_beats_blanket": ch["pilot"]["lift_top30_by_model_pts"] > ch["pilot"]["lift_all_pts"],
        },
        "unplanted_bm_flags": len(unplanted_bm) if not null_mode else len(bm_flagged),
        "unplanted_fni_flags": len(unplanted_fni) if not null_mode else len(fni_conduct),
        "null_bm_flags": len(bm_flagged) if null_mode else 0,
        "null_fni_flags": len(fni_conduct) if null_mode else 0,
        "churn_auc": ch["model"]["auc"],
        "dts_c_index": dts["model"]["c_index"],
    }


def run_validation(n_seeds: int = 20) -> dict:
    t0 = time.time()
    power = compute_power_curve()
    seeds = list(range(20261201, 20261201 + n_seeds))
    with tempfile.TemporaryDirectory(prefix="arc_pulse_seeds_") as td:
        tmp = Path(td)
        results = []
        for idx, s in enumerate(seeds, 1):
            print(f"[{idx}/{n_seeds}] validating planted seed {s} ...", flush=True)
            results.append(evaluate_once(s, False, tmp))
        print("[null] validating clean null baseline seed 999999 ...", flush=True)
        null_res = evaluate_once(999999, True, tmp)

    keys = list(results[0]["checks"].keys())
    detection_rates = {
        k: round(sum(1 for r in results if r["checks"][k]) / len(results) * 100.0, 1)
        for k in keys
    }
    avg_unplanted_bm = round(sum(r["unplanted_bm_flags"] for r in results) / len(results), 2)
    avg_unplanted_fni = round(sum(r["unplanted_fni_flags"] for r in results) / len(results), 2)
    avg_auc = round(sum(r["churn_auc"] for r in results) / len(results), 3)
    avg_c_idx = round(sum(r["dts_c_index"] for r in results) / len(results), 3)

    summary = {
        "n_seeds": len(results),
        "seeds": [seeds[0], seeds[-1]],
        "duration_seconds": round(time.time() - t0, 1),
        "detection_rates_pct": detection_rates,
        "avg_unplanted_benchmark_flags_per_seed": avg_unplanted_bm,
        "avg_unplanted_fni_flags_per_seed": avg_unplanted_fni,
        "mean_churn_auc": avg_auc,
        "mean_dts_c_index": avg_c_idx,
        "power_curve_store9_size": power,
        "null_dataset": {
            "seed": 999999,
            "benchmark_false_flags": null_res["null_bm_flags"],
            "fni_conduct_false_flags": null_res["null_fni_flags"],
            "expected_unadjusted_chance_flags": 5.4,
        },
    }
    out_p = ARTIFACTS / "seed_validation.json"
    out_p.write_text(json.dumps(summary, indent=2))
    print("Wrote", out_p)
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, default=20)
    args = p.parse_args()
    run_validation(n_seeds=args.seeds)
