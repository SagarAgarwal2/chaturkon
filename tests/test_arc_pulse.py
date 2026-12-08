"""
Automated regression, statistical invariant, schema contract, and E2E ASGI API tests (Issues 5, 6, 7.2).
Run via: .venv/bin/python -m unittest discover -s tests -v
"""
from __future__ import annotations

import asyncio
import importlib.util
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from fastapi import HTTPException

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))
sys.path.insert(0, str(ROOT / "api"))

import common
import contracts
import days_to_sell
import main as api_main
import run_all


async def asgi_request(app, method: str, path: str, body: dict | None = None, headers: dict | None = None):
    """Lightweight zero-dependency ASGI wire caller testing full FastAPI routing & headers."""
    raw_headers = [(k.lower().encode("latin-1"), v.encode("latin-1")) for k, v in (headers or {}).items()]
    payload = b""
    if body is not None:
        payload = json.dumps(body).encode("utf-8")
        raw_headers.append((b"content-type", b"application/json"))
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method.upper(),
        "path": path.split("?")[0],
        "query_string": (path.split("?", 1)[1] if "?" in path else "").encode("latin-1"),
        "headers": raw_headers,
    }
    sent_messages = []
    body_sent = False

    async def receive():
        nonlocal body_sent
        if not body_sent:
            body_sent = True
            return {"type": "http.request", "body": payload, "more_body": False}
        return {"type": "http.disconnect"}

    async def send(msg):
        sent_messages.append(msg)

    await app(scope, receive, send)
    status = next(m["status"] for m in sent_messages if m["type"] == "http.response.start")
    resp_body = b"".join(m.get("body", b"") for m in sent_messages if m["type"] == "http.response.body")
    return status, json.loads(resp_body.decode("utf-8")) if resp_body else None


class TestStatisticalUtilities(unittest.TestCase):
    def test_holm_and_bh_fdr(self):
        adj3 = common.holm(np.array([0.533, 0.022, 0.170]))
        self.assertGreater(adj3[1], 0.05)

        p = np.concatenate([[1e-5, 2e-4], np.linspace(0.03, 0.99, 118)])
        q = common.benjamini_hochberg(p)
        self.assertLess(q[0], 0.01)
        self.assertGreater(q[2], 0.10)

    def test_feedback_uuid_fold_and_undo(self):
        with tempfile.TemporaryDirectory() as td:
            fb_p = Path(td) / "fb.jsonl"
            e1 = {"event_id": "u1", "ts": "2026-11-30T10:00:00Z", "card_id": "call-C001", "outcome": "called"}
            e2 = {"event_id": "u2", "ts": "2026-11-30T10:01:00Z", "card_id": "call-C002", "outcome": "called"}
            u1 = {"event_id": "u3", "ts": "2026-11-30T10:02:00Z", "card_id": "call-C001", "outcome": "undone", "reverts_event_id": "u1"}
            fb_p.write_text("\n".join(json.dumps(x) for x in [e1, e2, u1]) + "\n")
            df, active = common.fold_feedback(fb_p)
            self.assertEqual(len(df), 1)
            self.assertNotIn("call-C001", active)
            self.assertIn("call-C002", active)


class TestAftSurvivalAndMonotonicity(unittest.TestCase):
    def test_conditional_remaining_days_and_exported_trees(self):
        model_p = ROOT / "artifacts" / "dts_model.json"
        pulse_p = ROOT / "artifacts" / "pulse.json"
        if not (model_p.exists() and pulse_p.exists()):
            self.skipTest("Run pipeline/run_all.py first")
        model = json.loads(model_p.read_text())
        pulse = json.loads(pulse_p.read_text())
        self.assertEqual(model["objective"], "survival:aft")
        self.assertLess(pulse["dts"]["model"]["tree_export_max_error"], 0.01)
        cov = pulse["dts"]["model"]["interval_coverage_50_pct"]
        self.assertTrue(40.0 <= cov <= 60.0, f"50% PI empirical coverage out of range: {cov}")

        trees = model["trees"]
        bs_log = math.log(model["base_score"])

        def eval_med(x_dict):
            s = bs_log
            for t in trees:
                n = t
                while "leaf" not in n:
                    v = np.float32(x_dict[n["split"]])
                    nxt = n["yes"] if v < np.float32(n["split_condition"]) else n["no"]
                    n = next(c for c in n["children"] if c["nodeid"] == nxt)
                s += n["leaf"]
            return math.exp(s)

        base_x = dict(pulse["dts"]["flagged"][0]["features"])
        x_more = {**base_x, "photo_count": 35.0, "has_interior_photos": 1.0, "photo_quality": 5.0}
        self.assertLessEqual(eval_med(x_more), eval_med(base_x) + 1e-6)
        self.assertGreaterEqual(eval_med({**base_x, "price_to_market_pct": 18.0}), eval_med({**base_x, "price_to_market_pct": -5.0}) - 1e-6)


class TestContractsHoldoutAndEndToEndAsgi(unittest.TestCase):
    def test_pulse_json_reconciliations_and_holdout_scope(self):
        pulse_p = ROOT / "artifacts" / "pulse.json"
        if not pulse_p.exists():
            self.skipTest("Run pipeline/run_all.py first")
        data = json.loads(pulse_p.read_text())
        parsed = contracts.PulseReport.model_validate(data)

        # Issue 5: Compliance suppressions separated from DND, counts reconcile to exact scored_count
        m = parsed.churn["model"]
        elig_sum = sum(parsed.churn["segments"].values())
        self.assertEqual(m["uplift_eligible_count"], elig_sum)
        self.assertEqual(m["suppressed_total"] + elig_sum, parsed.churn["scored_count"])

        # Issue 1: Churn proof tier distinguishes lift vs rupee significance & includes negative blanket offer
        ch_line = next(v for v in parsed.value if "Churn" in v.module)
        self.assertEqual(ch_line.proof_tier, "Lift: Proven · ₹: Estimate")
        self.assertLess(ch_line.blanket_per_month, 0)

        # Issue 6: Compliance (fni) and Store (benchmark) cards NEVER held out
        for act in parsed.actions:
            if act.module in ("fni", "benchmark"):
                self.assertFalse(act.holdout_eligible)
                self.assertFalse(act.holdout_withheld)

    def test_e2e_fresh_seed_pipeline_and_asgi_http(self):
        """Full end-to-end smoke test: generate fresh seed -> run all 4 modules -> validate schema -> hit ASGI API."""
        spec = importlib.util.spec_from_file_location("dg", ROOT / "dataset final" / "generate.py")
        dg = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(dg)

        with tempfile.TemporaryDirectory(prefix="arc_e2e_") as td:
            sub = Path(td)
            dg.build_dataset(seed=20261299, out_dir=sub, null_mode=False, export_csv=False, quiet=True)
            out = run_all.build_pulse(db_path=sub / "arc_pulse.sqlite", write_artifacts=False, fast_ci=True)
            contracts.PulseReport.model_validate(out)

        # Hit live FastAPI ASGI routes over wire HTTP simulation
        if not (ROOT / "artifacts" / "pulse.json").exists():
            self.skipTest("Artifacts required for ASGI route test")
        api_main.load_state()

        async def exercise_http():
            s, h = await asgi_request(api_main.app, "GET", "/api/health")
            self.assertEqual(s, 200)
            self.assertTrue(h["ok"])

            s, tr = await asgi_request(api_main.app, "GET", "/api/trust")
            self.assertEqual(s, 200)
            self.assertEqual(len(tr["trust"]["sql_anti_leakage_checks"]), 9)

            s, bm = await asgi_request(api_main.app, "GET", "/api/benchmark?view=peer")
            self.assertEqual(s, 200)
            self.assertIn("multiple_testing", bm)

            s, ask_bad = await asgi_request(api_main.app, "GET", "/api/ask?q=weather%20in%20jaipur")
            self.assertEqual(s, 200)
            self.assertIsNone(ask_bad["intent"])
            self.assertEqual(len(ask_bad["suggested_questions"]), 4)

            car_id = api_main.P()["dts"]["flagged"][0]["vehicle_id"]
            s, wi = await asgi_request(
                api_main.app, "POST", "/api/dts/whatif",
                body={"vehicle_id": car_id, "changes": {"photo_count": 30.0}},
            )
            self.assertEqual(s, 200)
            self.assertGreaterEqual(wi["days_saved"], 0.0)

            # Auth enforcement on POST /api/refresh (401 without role header)
            s_unauth, _ = await asgi_request(api_main.app, "POST", "/api/refresh")
            self.assertEqual(s_unauth, 401)

        asyncio.run(exercise_http())


if __name__ == "__main__":
    unittest.main()
