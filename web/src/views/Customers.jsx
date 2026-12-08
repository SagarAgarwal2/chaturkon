import React, { useMemo, useState } from "react";
import { LineChart } from "../charts.jsx";
import { inr } from "../util.js";

const PICK_MONTHS = [12, 24, 36, 48, 60];

export default function Customers({ data, done, markDone }) {
  const ch = data.churn;
  const m = ch.model;
  const [store, setStore] = useState(0);
  const [statusFilter, setStatusFilter] = useState("all");
  const [search, setSearch] = useState("");
  const [expandedId, setExpandedId] = useState(null);
  const [selMonth, setSelMonth] = useState(36);
  const p = ch.pilot;
  const v = ch.value;
  const fbOut = ch.feedback_outcomes || {};

  const list = useMemo(() => {
    const q = search.trim().toLowerCase();
    return ch.call_list
      .filter((c) => !store || c.store_id === store)
      .filter((c) => {
        const isDone = !!done[`call-${c.customer_id}`];
        if (statusFilter === "pending") return !isDone;
        if (statusFilter === "called") return isDone;
        return true;
      })
      .filter((c) => !q || `${c.customer_id} ${c.store} ${c.segment_vehicle} ${c.offer}`.toLowerCase().includes(q))
      .slice(0, 25);
  }, [ch, store, statusFilter, search, done]);

  const curveEntries = Object.entries(ch.survival_curves);
  const curves = curveEntries.map(([name, pts], i) => ({
    name,
    label: i === 0 ? "Standard" : "Extended",
    color: i === 0 ? "#2563EB" : "#0F766E",
    width: 3,
    points: pts.map((q) => ({ x: q.month, y: q.still_with_us })),
  }));
  const stdAtMonth = curveEntries[0]?.[1].find((q) => q.month === selMonth)?.still_with_us;
  const extAtMonth = curveEntries[1]?.[1].find((q) => q.month === selMonth)?.still_with_us;

  const qiniSeries = (ch.qini_curve || []).length ? [
    { name: "Uplift model", label: "Model", color: "#0F766E", width: 3, points: ch.qini_curve.map((x) => ({ x: x.pct_targeted, y: x.model_inc_per_100 })) },
    { name: "Random (AUUC = 0.00)", label: "Random", color: "#94A3B8", width: 2, dim: true, points: ch.qini_curve.map((x) => ({ x: x.pct_targeted, y: x.random_inc_per_100 })) },
  ] : [];

  const seg = ch.segments;
  const eligTotal = m.uplift_eligible_count;
  const segInfo = [
    { k: "Persuadable", label: "Persuadable (Call)", d: "Likely to lapse; voucher shifts return.", c: "#059669", fg: "#FFFFFF" },
    { k: "Sure thing", label: "Sure thing (No voucher)", d: "High baseline return — don't subsidize.", c: "#0D9488", fg: "#FFFFFF" },
    { k: "No measurable effect", label: "No measurable effect", d: "Uncertain uplift (95% CI spans zero).", c: "#94A3B8", fg: "#0F172A" },
    { k: "Do not disturb", label: "Do not disturb", d: "Upper 95% uplift CI is < 0.", c: "#DC2626", fg: "#FFFFFF" },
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
          <span className="hl-italic">Blanket vouchers lose {inr(Math.abs(v.blanket_net_1visit_per_month))}/mo; targeting isolates the {seg.Persuadable || 101} persuadables.</span>
        </h1>
        <p className="lede">
          At {inr(v.voucher_cost_per_redemption)}/voucher, 95% rupee CIs cross ₹0 — test a lower-cost offer cleanly in pilot.
        </p>
      </section>

      <section className="band split">
        <div className="panel">
          <h2>Blanket Offer vs Targeted Economics (net of {inr(v.voucher_cost_per_redemption)} voucher)</h2>
          <div className="duo">
            <div className="neg">
              <b>{inr(v.blanket_net_1visit_per_month)}/mo</b>
              <span>Blanket offer to all {v.blanket_customers_per_month}/mo (KM-decayed: {inr(v.blanket_net_km_per_month)}/mo) — subsidizes Sure Things</span>
            </div>
            <div className="pos">
              <b>{inr(v.net_1visit_per_month)} to {inr(v.targeted_value_per_month)}/mo</b>
              <span>Targeted {v.persuadables_per_month}/mo Persuadables (KM {v.km_decayed_visits} visits · CI {inr(v.targeted_value_ci_low)}..{inr(v.targeted_value_ci_high)})</span>
            </div>
          </div>
          {qiniSeries.length > 0 && (
            <>
              <h3>Held-out Qini Curve (AUUC excess +{p.auuc_excess} per 100 vs random)</h3>
              <LineChart
                series={qiniSeries}
                height={200}
                xTicks={[0, 20, 40, 60, 80, 100]}
                xFmt={(x) => `${x}%`}
                yFmt={(y) => `+${y.toFixed(1)}`}
                note="Cumulative incremental returns vs random baseline"
              />
            </>
          )}
          <p className="note">Upside footnote only: un-decayed 3-year scenario = {inr(v.upside_3yr_customer_value_footnote)}/customer.</p>
        </div>

        <div className="panel">
          <div className="panel-h">
            <div>
              <h2>Kaplan–Meier Owner Retention</h2>
              <span className="hint">Share of owners still servicing across any group rooftop</span>
            </div>
          </div>
          <LineChart
            series={curves}
            height={210}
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
          <div className="note-box">
            <b>1. Compliance Suppressed ({m.suppressed_total}):</b> {m.suppressed_no_consent_only} opted out + {m.suppressed_open_complaint_only} open complaint + {m.suppressed_both} both — blocked before uplift scoring.
          </div>
          <p className="lede sm"><b>2. Uplift-Eligible Pool ({eligTotal}):</b> {m.suppressed_total} suppressed + {eligTotal} eligible = <b>{ch.scored_count} total</b>.</p>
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
          <h2>Why owners leave (Cox PH) &amp; Feedback</h2>
          {ch.hazards.map((h) => (
            <div key={h.factor} className="kv">
              <span>{h.factor}</span>
              <b style={{ color: h.hazard_ratio > 1 ? "#DC2626" : "#059669" }}>
                {h.hazard_ratio > 1 ? `+${((h.hazard_ratio - 1) * 100).toFixed(0)}% churn hazard` : `−${((1 - h.hazard_ratio) * 100).toFixed(0)}% churn hazard`}
              </b>
            </div>
          ))}
          <div className="note-box mint">
            <b>Closed-loop outreach outcomes:</b> {fbOut.called_total || 0} logged called · {fbOut.returned || 0} returned · {fbOut.no_return || 0} lapsed · {fbOut.pending_window || 0} in 60d window.
          </div>
        </div>
      </section>

      <section className="band">
        <div className="panel">
          <div className="panel-h">
            <div>
              <h2>Weekly Call Queue ({list.length} of {seg.Persuadable || 0} persuadables)</h2>
              <span className="hint">Click any row to inspect SHAP risk drivers &amp; causal persuasion rationale</span>
            </div>
            <div className="toolbar">
              <input
                className="input-sm"
                placeholder="Search customer, vehicle, offer…"
                value={search}
                onChange={(e) => setSearch(e.target.value)}
                aria-label="Search call queue"
              />
              <div className="seg" role="group" aria-label="Call status filter">
                <button type="button" className={statusFilter === "all" ? "on" : ""} onClick={() => setStatusFilter("all")}>All</button>
                <button type="button" className={statusFilter === "pending" ? "on" : ""} onClick={() => setStatusFilter("pending")}>Pending</button>
                <button type="button" className={statusFilter === "called" ? "on" : ""} onClick={() => setStatusFilter("called")}>Called</button>
              </div>
              <label className="sel-l" htmlFor="cl-store">Store
                <select id="cl-store" value={store} onChange={(e) => setStore(Number(e.target.value))}>
                  <option value={0}>All stores</option>
                  {stores.map((s) => <option key={s} value={s}>Store {s}</option>)}
                </select>
              </label>
            </div>
          </div>

          <div className="table-wrap">
            <table className="dt">
              <thead>
                <tr>
                  <th>Customer</th>
                  <th>Timing</th>
                  <th>Risk</th>
                  <th>Uplift</th>
                  <th>Net Gain (KM)</th>
                  <th>Offer &amp; Channel</th>
                  <th style={{ textAlign: "right" }}>Action</th>
                </tr>
              </thead>
              <tbody>
                {list.map((c) => {
                  const id = `call-${c.customer_id}`;
                  const isDone = !!done[id];
                  const isOpen = expandedId === c.customer_id;
                  return (
                    <React.Fragment key={c.customer_id}>
                      <tr
                        className={`${isDone ? "row-done" : ""} ${isOpen ? "row-sel" : ""}`}
                        onClick={() => setExpandedId(isOpen ? null : c.customer_id)}
                        style={{ cursor: "pointer" }}
                      >
                        <td>
                          <b>{c.customer_id}</b>
                          <div><small>{c.store} · {c.segment_vehicle}</small></div>
                        </td>
                        <td><span style={{ color: "#0F766E", fontWeight: 500 }}>{c.timing_reason}</span></td>
                        <td><span className="pill-tag indigo">{Math.round(c.risk * 100)}%</span></td>
                        <td><span className="pill-tag mint">+{Math.round(c.uplift * 100)} pts</span></td>
                        <td><b>{inr(c.expected_gain)}</b></td>
                        <td>
                          <div>{c.offer}</div>
                          <small>via {c.preferred_channel}</small>
                        </td>
                        <td style={{ textAlign: "right" }} onClick={(e) => e.stopPropagation()}>
                          <button
                            type="button"
                            className={isDone ? "btn sm dark-done" : "btn sm"}
                            onClick={() => markDone(id, "called", `Undone. ${c.customer_id} restored.`)}
                          >
                            {isDone ? "Called ✓ · Undo" : "Mark called"}
                          </button>
                        </td>
                      </tr>
                      {isOpen && (
                        <tr>
                          <td colSpan={7} style={{ background: "#F8FAFC" }}>
                            <div style={{ display: "grid", gap: 4, fontSize: 12.5 }}>
                              <div><b>Why at risk (SHAP):</b> {c.reasons.map((r) => r.text).join("; ")}</div>
                              <div style={{ color: "#065F46" }}><b>Why voucher works:</b> {c.why_offer_works}</div>
                            </div>
                          </td>
                        </tr>
                      )}
                    </React.Fragment>
                  );
                })}
                {list.length === 0 && (
                  <tr>
                    <td colSpan={7} style={{ textAlign: "center", color: "#64748B", padding: 20 }}>
                      No customers match current filters.
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        </div>
      </section>
    </>
  );
}
