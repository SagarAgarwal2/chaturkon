import React from "react";
import { inr } from "../util.js";

function tierClass(tier) {
  if (tier === "Proven (holdout)" || tier === "Lift: Proven · ₹: Estimate") return "proven";
  if (tier === "Exposure") return "exposure";
  return "estimate";
}

export default function Value({ data, go }) {
  const v = data.value;
  const a = data.meta.assumptions;
  const hc = a.holding_cost_components || {};
  const checks = data.meta.checks || {};
  const unitHoldoutEligible = (data.actions || []).filter((c) => c.holdout_eligible);
  const excludedHoldout = (data.actions || []).filter((c) => !c.holdout_eligible);

  return (
    <>
      <section className="band head">
        <div className="page-pills">
          <span className="page-pill">Value</span>
          <span className="page-subpill">{data.meta.group}</span>
        </div>
        <h1>
          Evaluated on Dataset C: no blended grand totals.{" "}
          <span className="hl-italic">Lift is separated from uncertain rupees, flows from lot stock, and risk exposure from profit.</span>
        </h1>
        <p className="lede">
          Every line below shows its exact unit and evidence grade. Blanket vs targeted comparison sits transparently on the Churn row.
        </p>
      </section>

      <section className="band split">
        <div className="panel accent">
          <h2>Evaluated on Dataset C: Value &amp; Proof Ledger (No Blended Total)</h2>
          <div style={{ display: "grid", gap: 14 }}>
            {v.map((x) => {
              const displayAmt = x.unit_kind === "one_time_lot" ? x.one_time_lot : x.per_month;
              return (
                <div key={x.module} className="vrow">
                  <div style={{ display: "flex", justifyContent: "space-between", gap: 12, alignItems: "baseline", flexWrap: "wrap" }}>
                    <div>
                      <b style={{ fontSize: 17, color: "#00574F" }}>{x.module}</b>
                      <div style={{ fontSize: 13, color: "#4C6864", fontWeight: 600 }}>{x.line}</div>
                    </div>
                    <div style={{ textAlign: "right" }}>
                      <div style={{ fontSize: 22, fontWeight: 800, color: "#1E3B38", fontVariantNumeric: "tabular-nums" }}>
                        {inr(displayAmt)} <small style={{ fontSize: 13, fontWeight: 600 }}>{x.unit_label}</small>
                      </div>
                      {x.ci_low !== null && x.ci_low !== undefined && (
                        <div style={{ fontSize: 12, color: "#4C6864", fontVariantNumeric: "tabular-nums" }}>
                          95% bootstrap CI: {inr(x.ci_low)} to {inr(x.ci_high)} / mo (blanket offer: {inr(x.blanket_per_month)}/mo)
                        </div>
                      )}
                    </div>
                  </div>
                  <p style={{ marginTop: 8 }}>
                    <span className={`proof-pill ${tierClass(x.proof_tier)}`}>{x.proof_tier}</span>{" "}
                    {x.how}
                  </p>
                  {x.footnote && (
                    <p className="note" style={{ marginTop: 4 }}>{x.footnote}</p>
                  )}
                </div>
              );
            })}
          </div>
        </div>

        <div className="col">
          <div className="panel">
            <h2>Dataset C Scenario Checks (Single Seed · See Trust for 20-Seed Rates)</h2>
            <p className="lede sm">Single-seed diagnostic behavior vs cross-seed robustness:</p>
            <ul className="checks">
              {Object.entries(checks).map(([k, ok]) => (
                <li key={k} className={ok ? "ok" : "bad"}>
                  <b>{ok ? "✓" : "✗"}</b>
                  <span>{k}</span>
                </li>
              ))}
            </ul>
            <button type="button" className="link" style={{ marginTop: 10 }} onClick={() => go("trust")}>
              View honest 20-seed rates, power curve &amp; null dataset →
            </button>
          </div>

          <div className="panel">
            <h2>Assumptions &amp; Holdout Governance</h2>
            <p className="kv"><span>Service gross margin</span><b>{Math.round(a.service_gross_margin * 100)}%</b><span>of repair order amount</span></p>
            <p className="kv"><span>Voucher redemption cost</span><b>{inr(data.churn.value.voucher_cost_per_redemption)}</b><span>15% labour + check overhead (subtracted)</span></p>
            <p className="kv">
              <span>Holding cost / day</span>
              <b>{(a.holding_cost_pct_per_day * 100).toFixed(2)}%</b>
              <span>{hc.floor_plan_annual_pct}% floor-plan + {hc.depreciation_annual_pct}% depr. p.a. + yard care</span>
            </p>
            <p className="kv">
              <span>20% Holdout Scope (Issue 6)</span>
              <b>{unitHoldoutEligible.length} high-N unit modules</b>
              <span>Customer &amp; car modules only; {excludedHoldout.length} compliance &amp; 12-store cards strictly never held out</span>
            </p>
          </div>
        </div>
      </section>
    </>
  );
}
