import React from "react";
import { tierBadgeClass } from "../App.jsx";
import { inr } from "../util.js";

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
          Value &amp; Proof Ledger (No Blended Total).{" "}
          <span className="hl-italic">Lift is separated from uncertain rupees, flows from lot stock, and risk exposure from profit.</span>
        </h1>
        <p className="lede">
          Every line below shows its exact unit and evidence grade. Blanket vs targeted comparison sits transparently on the Churn row.
        </p>
      </section>

      <section className="band">
        <div className="panel">
          <h2>Evaluated on Dataset C: Module Ledger</h2>
          <div className="table-wrap">
            <table className="dt">
              <thead>
                <tr>
                  <th>Module &amp; Line</th>
                  <th>Amount &amp; Unit</th>
                  <th>95% CI / Comparison</th>
                  <th>Proof Tier</th>
                  <th>How It Is Measured</th>
                </tr>
              </thead>
              <tbody>
                {v.map((x) => {
                  const displayAmt = x.unit_kind === "one_time_lot" ? x.one_time_lot : x.per_month;
                  return (
                    <tr key={x.module}>
                      <td>
                        <b>{x.module}</b>
                        <div><small>{x.line}</small></div>
                      </td>
                      <td>
                        <b style={{ fontSize: 15 }}>{inr(displayAmt)}</b>
                        <div><small>{x.unit_label}</small></div>
                      </td>
                      <td>
                        {x.ci_low !== null && x.ci_low !== undefined ? (
                          <div>
                            <div>{inr(x.ci_low)} to {inr(x.ci_high)} / mo</div>
                            <small>Blanket: {inr(x.blanket_per_month)}/mo</small>
                          </div>
                        ) : (
                          <small>—</small>
                        )}
                      </td>
                      <td><span className={`proof-pill ${tierBadgeClass(x.proof_tier)}`}>{x.proof_tier}</span></td>
                      <td>
                        <div>{x.how}</div>
                        {x.footnote && <small style={{ display: "block", marginTop: 4 }}>{x.footnote}</small>}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      </section>

      <section className="band split">
        <div className="panel">
          <div className="panel-h">
            <h2>Dataset C Scenario Checks (Single Seed)</h2>
            <button type="button" className="link" onClick={() => go("trust")}>
              20-seed rates &amp; power curve →
            </button>
          </div>
          <p className="lede sm">Single-seed diagnostic verification across planted scenarios</p>
          <ul className="checks">
            {Object.entries(checks).map(([k, ok]) => (
              <li key={k} className={ok ? "ok" : "bad"}>
                <b>{ok ? "✓" : "✗"}</b>
                <span>{k}</span>
              </li>
            ))}
          </ul>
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
            <span>20% Holdout Scope</span>
            <b>{unitHoldoutEligible.length} high-N modules</b>
            <span>Customer &amp; car modules only; {excludedHoldout.length} compliance &amp; 12-store cards never held out</span>
          </p>
        </div>
      </section>
    </>
  );
}
