import React, { useState } from "react";
import { Heatmap } from "./Stores.jsx";
import { inr } from "../util.js";

const MOD = { benchmark: "stores", churn: "customers", dts: "cars", fni: "fni" };
const MODNAME = { benchmark: "Stores", churn: "Customers", dts: "Used cars", fni: "F&I" };

function tierClass(tier) {
  if (tier === "Proven (holdout)" || tier === "Lift: Proven · ₹: Estimate") return "proven";
  if (tier === "Exposure") return "exposure";
  return "estimate";
}

export default function Today({ data, go, done, markDone }) {
  const acts = data.actions;
  const ch = data.churn, dts = data.dts, fni = data.fni;
  const [previewPersona, setPreviewPersona] = useState(0);

  const figures = [
    {
      view: "customers",
      tone: "mint",
      tier: "Lift: Proven · ₹: Estimate",
      label: "Churn win-back (targeted vs blanket)",
      value: `${inr(ch.value.targeted_value_per_month)}/mo`,
      sub: `CI ${inr(ch.value.targeted_value_ci_low)}..${inr(ch.value.targeted_value_ci_high)} · blanket loses ${inr(Math.abs(ch.value.blanket_net_km_per_month))}/mo`,
    },
    {
      view: "stores",
      tone: "lav",
      tier: "Estimate",
      label: "Store response SLA gap",
      value: `${inr(data.value[1].per_month)}/mo`,
      sub: "47 vs 22 min confirmed outlier · SLA rollout test",
    },
    {
      view: "cars",
      tone: "mint",
      tier: "Estimate",
      label: "Overdue lot exposure (one-time)",
      value: `${inr(dts.lot_summary.cost_at_risk)}`,
      sub: `${dts.lot_summary.flagged} overdue cars · flow ${inr(dts.lot_summary.estimated_monthly_flow)}/mo`,
    },
    {
      view: "fni",
      tone: "lav",
      tier: "Exposure",
      label: "F&I conduct risk exposure",
      value: `${inr(fni.chargeback_exposure_per_month)}/mo`,
      sub: `${fni.cards.length} conduct reviews · never held out`,
    },
  ];

  const personaCards = [];
  const seenP = new Set();
  for (const a of acts) {
    if (!seenP.has(a.persona)) {
      seenP.add(a.persona);
      personaCards.push(a);
    }
  }
  const activeCard = personaCards[previewPersona] || acts[0];
  const cardDone = !!done[activeCard?.ref];

  return (
    <>
      <section className="band head">
        <h1>
          {acts.length} prioritized moves this week.{" "}
          <span className="hl-italic">Lift vs rupee significance, flows vs stock, and risk vs profit stay strictly separated.</span>
        </h1>
        <p className="lede">
          Every module reports its own unit and proof grade cleanly—no blended grand total and no unverified ₹ claims.
        </p>
      </section>

      <section className="band figs" aria-label="Four module tiles">
        {figures.map((f) => (
          <button key={f.label} type="button" className={`fig-t ${f.tone}`} onClick={() => go(f.view)}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
              <small>{f.label}</small>
              <span className={`proof-pill ${tierClass(f.tier)}`}>{f.tier}</span>
            </div>
            <b>{f.value}</b>
            <span>{f.sub}</span>
          </button>
        ))}
      </section>

      <section className="band split wide-l">
        <div className="panel">
          <div className="panel-h">
            <h2>Every store, against its true peers (BH FDR &lt; 0.05)</h2>
            <button type="button" className="link" onClick={() => go("stores")}>Open Stores →</button>
          </div>
          <Heatmap data={data} compact onPick={(sid) => go("stores", sid)} />
        </div>

        <div className="panel accent">
          <div className="panel-h">
            <h2>Inside Tekion T1 (Persona Preview)</h2>
            <span className="hint">360 px mobile card</span>
          </div>

          <div className="adv-chips" role="tablist" aria-label="Switch T1 persona">
            {personaCards.map((c, idx) => (
              <button
                key={c.ref}
                type="button"
                className={`chip ${idx === previewPersona ? "on" : ""}`}
                style={idx === previewPersona ? { background: "#00756A", color: "#FFFFFF", borderColor: "#00756A" } : undefined}
                onClick={() => setPreviewPersona(idx)}
              >
                {c.persona}
              </button>
            ))}
          </div>

          {activeCard && (
            <div className="t1-phone" aria-label="Tekion T1 companion card preview">
              <div className="t1-bar">
                <span>Tekion ARC · {activeCard.owner}</span>
                <span className={`proof-pill ${tierClass(activeCard.proof_tier)}`}>{activeCard.proof_tier}</span>
              </div>
              <div className="t1-card">
                <div>
                  <small style={{ color: "#4C6864", fontWeight: 700 }}>{MODNAME[activeCard.module]}</small>
                  <h3>{activeCard.title}</h3>
                </div>
                <p style={{ margin: 0, fontSize: 14, color: "#1E3B38" }}>
                  <b>Why:</b> {activeCard.why}
                </p>
                <div style={{ background: "#F6FBFA", padding: "8px 10px", borderRadius: 10, fontSize: 14 }}>
                  <b>Impact:</b> {activeCard.rupees ? `${inr(activeCard.rupees)} ${activeCard.rupee_unit || ""}` : "Compliance risk reduction"}
                </div>
                <p style={{ margin: 0, fontSize: 14, color: "#00574F", fontWeight: 600 }}>
                  <b>Action:</b> {activeCard.text}
                </p>
                <div className="t1-btns">
                  <button
                    type="button"
                    className={cardDone ? "" : "primary"}
                    onClick={() => markDone(activeCard.ref, "sent_to_t1")}
                  >
                    {cardDone ? "Sent ✓" : "Send to T1"}
                  </button>
                  <button type="button" onClick={() => markDone(activeCard.ref, "done")}>Done</button>
                  <button type="button" onClick={() => markDone(activeCard.ref, "not_useful")}>Not useful</button>
                </div>
                <details className="evidence-drawer">
                  <summary>Evidence &amp; math</summary>
                  <div className="evidence-body">
                    {Object.entries(activeCard.evidence_summary || {}).map(([k, v]) => (
                      <div key={k}>{k.replace(/_/g, " ")}: <b>{String(v)}</b></div>
                    ))}
                    <div style={{ color: "#2F3F94" }}>
                      {activeCard.holdout_eligible
                        ? "Unit-level 20% holdout eligible."
                        : "Excluded from 20% holdout (never withhold compliance or 12-store cards)."}
                    </div>
                  </div>
                </details>
              </div>
            </div>
          )}

          <ol className="feed" style={{ marginTop: 12 }}>
            {acts.map((a) => {
              const targetStore = a.module === "benchmark" ? Number(a.ref.split("-").pop()) : undefined;
              return (
                <li key={a.ref} className={done[a.ref] ? "is-done" : ""}>
                  <div className="feed-top">
                    <small>{MODNAME[a.module]} · {a.owner}</small>
                    <span className={`proof-pill ${tierClass(a.proof_tier)}`}>{a.rupees ? `${inr(a.rupees)} ${a.rupee_unit || ""}` : "Conduct risk"}</span>
                  </div>
                  <button type="button" className="feed-b" onClick={() => go(MOD[a.module], targetStore)}>
                    <b>{a.title}</b>
                    <span>{a.why}</span>
                  </button>
                </li>
              );
            })}
          </ol>
        </div>
      </section>
    </>
  );
}
