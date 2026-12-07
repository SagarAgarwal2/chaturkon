import React from "react";
import { Heatmap } from "./Stores.jsx";
import { inr } from "../util.js";

const MOD = { benchmark: "stores", churn: "customers", dts: "cars", fni: "fni" };
const MODNAME = { benchmark: "2.2 Benchmarking", churn: "2.1 Churn & win-back", dts: "2.3 Days-to-sell", fni: "2.4 F&I fairness" };

export default function Today({ data, go, done, markDone }) {
  const acts = data.actions;
  const ch = data.churn, dts = data.dts, fni = data.fni, bm = data.benchmark;
  const store4 = bm.root_causes.find((r) => r.kpi === "close_rate");
  const figures = [
    { view: "stores", label: "Store gap to peers", value: inr(data.value[1].per_month), sub: "gross a month, mostly Store 4's slow lead replies" },
    { view: "customers", label: "Customers worth a call", value: String(ch.segments.Persuadable || 0), sub: `due in 60 days; the offer lifts their return by ${ch.pilot.lift_top30_by_model_pts.toFixed(0)} pts` },
    { view: "cars", label: "Cars past their forecast", value: `${dts.lot_summary.flagged} of ${dts.lot_summary.on_lot}`, sub: `${inr(dts.lot_summary.holding_cost_flagged_per_day)} holding cost a day` },
    { view: "fni", label: "Advisors to review", value: String(fni.cards.length), sub: `${fni.cards.filter((c) => c.hidden_in_raw_view).length} invisible in a raw attach report` },
  ];
  return (
    <>
      <section className="band head">
        <h1>{acts.length} moves for this week. The biggest: Store 4 is leaving about {inr(store4?.rupee_gap_per_month)} a month on the table by calling leads back late.</h1>
      </section>
      <section className="band figs">
        {figures.map((f) => (
          <button key={f.label} type="button" className="fig-t" onClick={() => go(f.view)}>
            <small>{f.label}</small><b>{f.value}</b><span>{f.sub}</span>
          </button>
        ))}
      </section>
      <section className="band split wide-l">
        <div className="panel">
          <div className="panel-h">
            <h2>Every store, every KPI, against its true peers</h2>
            <button type="button" className="link" onClick={() => go("stores")}>Open the hub →</button>
          </div>
          <Heatmap data={data} compact onPick={(sid) => go("stores", sid)} />
        </div>
        <div className="panel">
          <h2>Next moves, ranked by rupees</h2>
          <ol className="feed">
            {acts.map((a) => (
              <li key={a.ref} className={done[a.ref] ? "is-done" : ""}>
                <button type="button" className="feed-b" onClick={() => go(MOD[a.module], a.module === "benchmark" ? Number(a.ref.split("-").pop()) : undefined)}>
                  <small>{MODNAME[a.module]} · {a.owner}</small>
                  <b>{a.title}</b>
                  <span>{a.text}</span>
                </button>
                <div className="feed-r">
                  {a.rupees ? <em>{inr(a.rupees)}</em> : <em className="risk">Risk</em>}
                  <button type="button" className={done[a.ref] ? "btn sm ghost" : "btn sm"} onClick={() => markDone(a.ref)}>
                    {done[a.ref] ? "Sent ✓" : "Send to T1"}
                  </button>
                </div>
              </li>
            ))}
          </ol>
          <p className="note">₹ is gross profit a month, except used cars (holding cost still to come on today's lot) and F&I (a risk, not a profit line).</p>
        </div>
      </section>
      <section className="band loop">
        <h2>How a flag becomes a next move</h2>
        <ol className="steps">
          <li><b>Read</b><span>Sales, service, stock, F&I and CRM from ARC through read-only APC Open APIs.</span></li>
          <li><b>Govern</b><span>One definition per KPI at store-day grain; peer cohorts by tier and size.</span></li>
          <li><b>Predict</b><span>Churn risk and uplift, peer z-scores, days-to-sell forecast, controlled F&I regression.</span></li>
          <li><b>Explain</b><span>SHAP and driver trees give the top reasons; what-if prices the fix.</span></li>
          <li><b>Act</b><span>A plain-English card lands in T1 for the GM, advisor or manager.</span></li>
          <li><b>Learn</b><span>What happened next (offer taken, car sold, flag cleared) retrains the models nightly.</span></li>
        </ol>
      </section>
    </>
  );
}
