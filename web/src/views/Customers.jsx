import React, { useMemo, useState } from "react";
import { Bar, LineChart } from "../charts.jsx";
import { inr } from "../util.js";

const PICK_MONTHS = [12, 24, 36, 48, 60];

export default function Customers({ data, done, markDone }) {
  const ch = data.churn;
  const m = ch.model;
  const [store, setStore] = useState(0);
  const [selMonth, setSelMonth] = useState(36);
  const p = ch.pilot;
  const v = ch.value;
  const fbOut = ch.feedback_outcomes || {};
  const list = useMemo(() => ch.call_list.filter((c) => !store || c.store_id === store).slice(0, 25), [ch, store]);

  const curveEntries = Object.entries(ch.survival_curves);
  const curves = curveEntries.map(([name, pts], i) => ({
    name,
    label: i === 0 ? "Standard" : "Extended",
    color: i === 0 ? "#3E55C8" : "#00C4B4",
    width: 4,
    points: pts.map((q) => ({ x: q.month, y: q.still_with_us })),
  }));
  const stdAtMonth = curveEntries[0]?.[1].find((q) => q.month === selMonth)?.still_with_us;
  const extAtMonth = curveEntries[1]?.[1].find((q) => q.month === selMonth)?.still_with_us;

  const qiniSeries = (ch.qini_curve || []).length ? [
    { name: "Uplift model", label: "Model", color: "#00756A", width: 4, points: ch.qini_curve.map((x) => ({ x: x.pct_targeted, y: x.model_inc_per_100 })) },
    { name: "Random (AUUC = 0.00)", label: "Random (0.00)", color: "#9FB4B0", width: 2.5, dim: true, points: ch.qini_curve.map((x) => ({ x: x.pct_targeted, y: x.random_inc_per_100 })) },
  ] : [];

  // Issue 5: Strict reconciliation — Eligibility Guardrails vs Uplift Segments (never mixed)
  const seg = ch.segments;
  const eligTotal = m.uplift_eligible_count;
  const segInfo = [
    { k: "Persuadable", label: "Persuadable (Call)", d: "Likely to lapse, and the voucher shifts their return.", c: "#00756A", fg: "#FFFFFF" },
    { k: "Sure thing", label: "Sure thing (No voucher needed)", d: "High baseline return — don't subsidize loyalty.", c: "#00C4B4", fg: "#10302D" },
    { k: "No measurable effect", label: "No measurable effect", d: "Uncertain uplift (95% CI spans zero).", c: "#7B9CFF", fg: "#10213F" },
    { k: "Do not disturb", label: "Do not disturb (Neg 95% CI)", d: "Only customers whose upper 95% uplift CI is < 0.", c: "#3E55C8", fg: "#FFFFFF" },
  ].filter((s) => seg[s.k]);

  const stores = [...new Set(ch.call_list.map((c) => c.store_id))].sort((a, b) => a - b);

  return (
    <>
      <section className="band head">
        <div className="page-pills">
          <span className="page-pill">Customers</span>
          <span className="page-subpill">Untreated-cycle AUC {m.auc.toFixed(3)} · Lift: Proven · ₹: Estimate</span>
        </div>
        <h1>
          Lift is proven (+{p.lift_top30_by_model_pts.toFixed(1)} pts, CI +{p.lift_top30_ci_low_pts.toFixed(1)}..+{p.lift_top30_ci_high_pts.toFixed(1)}).{" "}
          <span className="hl-italic">Blanket vouchers lose {inr(Math.abs(v.blanket_net_1visit_per_month))}/mo; targeting cuts waste and isolates the 101 persuadables.</span>
        </h1>
        <p className="lede">
          Why net ₹ is not yet proven: at {inr(v.voucher_cost_per_redemption)}/voucher, 95% rupee CIs cross ₹0. Next step: test a lighter/lower-cost voucher cleanly in pilot.
        </p>
      </section>

      <section className="band split">
        <div className="panel">
          <h2>Blanket Offer vs Targeted Economics (net of {inr(v.voucher_cost_per_redemption)} voucher)</h2>
          <div className="duo" style={{ marginBottom: 12 }}>
            <div style={{ background: "#FDECEB", color: "#8A1F17" }}>
              <b>{inr(v.blanket_net_1visit_per_month)}/mo</b>
              <span>Blanket offer to all {v.blanket_customers_per_month}/mo (1-visit net; KM-decayed: {inr(v.blanket_net_km_per_month)}/mo) — loses money paying Sure Things</span>
            </div>
            <div>
              <b>{inr(v.net_1visit_per_month)} to {inr(v.targeted_value_per_month)}/mo</b>
              <span>Targeted {v.persuadables_per_month}/mo Persuadables (1-visit net to KM-decayed {v.km_decayed_visits} visits; 95% CI {inr(v.targeted_value_ci_low)}..{inr(v.targeted_value_ci_high)})</span>
            </div>
          </div>
          {qiniSeries.length > 0 && (
            <>
              <h3>Held-out Qini Curve (AUUC excess +{p.auuc_excess} per 100 vs random = 0.00)</h3>
              <LineChart
                series={qiniSeries}
                height={220}
                xTicks={[0, 20, 40, 60, 80, 100]}
                xFmt={(x) => `${x}%`}
                yFmt={(y) => `+${y.toFixed(1)}`}
                note="Cumulative incremental returns vs random baseline (0.00 AUUC excess)"
              />
            </>
          )}
          <p className="note">Upside footnote only (not headline): un-decayed 3-year scenario = {inr(v.upside_3yr_customer_value_footnote)}/customer.</p>
        </div>

        <div className="panel accent">
          <h2>Kaplan–Meier Owner Retention</h2>
          <p className="lede sm">Share of owners still servicing across any group rooftop:</p>
          <LineChart
            series={curves}
            height={230}
            yDomain={[0, 100]}
            xTicks={[0, 12, 24, 36, 48, 60, 72, 84]}
            xFmt={(mo) => `${mo} mo`}
            yFmt={(val) => `${Math.round(val)}%`}
            refLines={[{ x: 36, label: "3 yr", short: "3y" }, { x: 60, label: "5 yr", short: "5y" }]}
            note="Kaplan-Meier service survival curves"
          />
          <div className="month-pills" role="group" aria-label="Select month">
            {PICK_MONTHS.map((mo) => (
              <button key={mo} type="button" className={selMonth === mo ? "on" : ""} onClick={() => setSelMonth(mo)}>{mo} mo</button>
            ))}
          </div>
          <div className="note-box">
            At month {selMonth}: <b>{stdAtMonth}%</b> retained (standard warranty) vs <b>{extAtMonth}%</b> (extended).
          </div>
        </div>
      </section>

      <section className="band split">
        <div className="panel">
          <h2>Exact Cohort Reconciliation ({ch.scored_count} due in 60 days)</h2>
          <div className="note-box" style={{ marginBottom: 10 }}>
            <b>1. Compliance Suppressed ({m.suppressed_total} owners):</b> {m.suppressed_no_consent_only} opted out only + {m.suppressed_open_complaint_only} open complaint only + {m.suppressed_both} both = <b>{m.suppressed_total}</b> blocked before uplift scoring.
          </div>
          <p className="lede sm"><b>2. Uplift-Eligible Pool ({eligTotal} owners):</b> {m.suppressed_total} suppressed + {eligTotal} eligible = <b>{ch.scored_count} total</b>.</p>
          <div className="stackbar">
            {segInfo.map((s) => (
              <span key={s.k} style={{ width: `${(seg[s.k] / eligTotal) * 100}%`, background: s.c, color: s.fg }} title={`${s.label}: ${seg[s.k]}`}>
                {seg[s.k] / eligTotal >= 0.07 ? seg[s.k] : ""}
              </span>
            ))}
          </div>
          <ul className="seglist">
            {segInfo.map((s) => (
              <li key={s.k}>
                <i style={{ background: s.c }} />
                <div><b>{s.label} · {seg[s.k]}</b><span>{s.d}</span></div>
              </li>
            ))}
          </ul>
        </div>

        <div className="panel">
          <h2>Why owners leave (Cox PH) &amp; Feedback Outcomes</h2>
          {ch.hazards.map((h) => (
            <div key={h.factor} className="kv" style={{ background: h.hazard_ratio > 1 ? "#EAEEFF" : "#DFF5F2", borderColor: "transparent" }}>
              <span>{h.factor}</span>
              <b style={{ color: h.hazard_ratio > 1 ? "#2F3F94" : "#00574F" }}>
                {h.hazard_ratio > 1 ? `+${((h.hazard_ratio - 1) * 100).toFixed(0)}% churn hazard` : `−${((1 - h.hazard_ratio) * 100).toFixed(0)}% churn hazard`}
              </b>
            </div>
          ))}
          <div className="note-box" style={{ marginTop: 10 }}>
            <b>Closed-loop outreach outcomes:</b> {fbOut.called_total || 0} logged called · {fbOut.returned || 0} returned · {fbOut.no_return || 0} lapsed · {fbOut.pending_window || 0} in 60d window.
          </div>
        </div>
      </section>

      <section className="band">
        <div className="panel accent">
          <div className="panel-h">
            <div>
              <h2>Call list this week ({list.length} of {seg.Persuadable || 0} persuadables)</h2>
              <span className="hint">Each card separates risk reason (SHAP), causal persuasion reason, and right-moment timing</span>
            </div>
            <label className="sel-l" htmlFor="cl-store">Store
              <select id="cl-store" value={store} onChange={(e) => setStore(Number(e.target.value))}>
                <option value={0}>All stores</option>
                {stores.map((s) => <option key={s} value={s}>Store {s}</option>)}
              </select>
            </label>
          </div>

          <div className="call-cards">
            {list.map((c) => {
              const id = `call-${c.customer_id}`;
              const isDone = !!done[id];
              return (
                <article key={c.customer_id} className={`call-card ${isDone ? "is-done" : ""}`}>
                  <div className="call-id">
                    <b>{c.customer_id}</b>
                    <small>{c.store} · {c.segment_vehicle}</small>
                    <small style={{ color: "#00574F", fontWeight: 700 }}>{c.timing_reason}</small>
                  </div>
                  <div className="call-why" style={{ paddingLeft: 0, listStyle: "none", display: "grid", gap: 4 }}>
                    <div><b>Why at risk (SHAP):</b> {c.reasons.map((r) => r.text).join("; ")}</div>
                    <div style={{ color: "#00574F" }}><b>Why voucher works:</b> {c.why_offer_works}</div>
                  </div>
                  <div className="call-offer">
                    <small>Offer via {c.preferred_channel}</small>
                    <span>{c.offer}</span>
                  </div>
                  <div className="call-pills">
                    <span className="pill-tag indigo">Risk {Math.round(c.risk * 100)}%</span>
                    <span className="pill-tag mint">+{Math.round(c.uplift * 100)} pts lift</span>
                    <span className="pill-tag lav">Net {inr(c.expected_gain)} (KM)</span>
                  </div>
                  <button
                    type="button"
                    className={isDone ? "btn sm ghost" : "btn sm"}
                    style={{ minWidth: 150 }}
                    onClick={() => markDone(id, "called", `Undone. ${c.customer_id} restored.`)}
                  >
                    {isDone ? "Called ✓ · undo" : "Mark called"}
                  </button>
                </article>
              );
            })}
          </div>
        </div>
      </section>
    </>
  );
}
