import React from "react";
import { Bar } from "../charts.jsx";
import { inr } from "../util.js";

export default function Value({ data }) {
  const v = data.value;
  const max = Math.max(...v.map((x) => x.per_month));
  const a = data.meta.assumptions;
  const checks = data.meta.checks || {};
  return (
    <>
      <section className="band head">
        <h1>No magic ROI. Each module owns one line of group gross profit and proves its lift against a holdout, on the dealer's own numbers.</h1>
        <p className="lede">Value = (result with ARC Pulse − result without) × volume × gross per unit, checked every month. Only the churn module is holdout-proven so far; the rest say how they will be.</p>
      </section>
      <section className="band split">
        <div className="panel">
          <h2>Rupees by module: a month, except used cars (today's lot)</h2>
          {v.map((x) => (
            <div key={x.module} className="vrow">
              <Bar label={x.module} sub={x.line} value={x.per_month} max={max} fmt={inr} tone={x.proof === "Holdout-proven" ? "good" : x.proof.startsWith("Exposure") ? "bad" : "acc"} />
              <p><span className={`badge ${x.proof === "Holdout-proven" ? "ok" : ""}`}>{x.proof}</span>{x.how}</p>
            </div>
          ))}
        </div>
        <div className="col">
          <div className="panel">
            <h2>Planted problems, found</h2>
            <p className="lede sm">The synthetic data hides known problems so the models can be graded. This run:</p>
            <ul className="checks">
              {Object.entries(checks).map(([k, ok]) => <li key={k} className={ok ? "ok" : "bad"}><b>{ok ? "✓" : "✗"}</b>{k}</li>)}
            </ul>
          </div>
          <div className="panel">
            <h2>Assumptions behind every ₹</h2>
            <p className="kv"><span>Service gross margin</span><b>{Math.round(a.service_gross_margin * 100)}%</b><span>of a repair order</span></p>
            <p className="kv"><span>Kept customer</span><b>{a.visits_per_year} visits × {a.retained_years} yrs</b><span>of service</span></p>
            <p className="kv"><span>Holding cost</span><b>{(a.holding_cost_pct_per_day * 100).toFixed(2)}%</b><span>of list price a day</span></p>
            <p className="kv"><span>Good listing</span><b>{a.best_practice.photo_count} photos</b><span>interior shots, {a.best_practice.listing_completeness_pct}% complete, at market</span></p>
            <p className="note">Edit them in pipeline/common.py; tonight's batch reprices every card.</p>
          </div>
        </div>
      </section>
      <section className="band">
        <div className="panel">
          <h2>From one showroom to the whole group</h2>
          <ol className="steps">
            <li><b>Now</b><span>Synthetic ARC-shaped data: 12 stores, 5,000 customers, 12 months, problems planted on purpose.</span></li>
            <li><b>Pilot</b><span>One dealer, read-only APC Open APIs, a holdout per module, monthly value report.</span></li>
            <li><b>Group</b><span>Same models, more rows. Each new store adds data, not new models.</span></li>
            <li><b>100+ rooftops</b><span>One nightly batch, peer cohorts by brand, size and tier; feedback retrains.</span></li>
          </ol>
        </div>
      </section>
    </>
  );
}
