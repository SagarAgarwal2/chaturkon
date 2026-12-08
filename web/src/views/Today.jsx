import React, { useState } from "react";
import { Heatmap } from "./Stores.jsx";
import { tierBadgeClass } from "../App.jsx";
import { inr } from "../util.js";

const MOD = { benchmark: "stores", churn: "customers", dts: "cars", fni: "fni" };
const MODNAME = { benchmark: "Stores", churn: "Customers", dts: "Used cars", fni: "F&I" };

export default function Today({ data, go, done, markDone }) {
  const acts = data.actions;
  const ch = data.churn;
  const dts = data.dts;
  const fni = data.fni;
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [previewPersona, setPreviewPersona] = useState(0);

  const figures = [
    {
      view: "customers",
      tier: "Lift: Proven · ₹: Estimate",
      label: "Churn win-back (targeted)",
      value: `${inr(ch.value.targeted_value_per_month)}/mo`,
      sub: `Blanket offer loses ${inr(Math.abs(ch.value.blanket_net_km_per_month))}/mo`,
      tip: `95% CI: ${inr(ch.value.targeted_value_ci_low)} to ${inr(ch.value.targeted_value_ci_high)}`,
    },
    {
      view: "stores",
      tier: "Estimate",
      label: "Store response SLA gap",
      value: `${inr(data.value[1].per_month)}/mo`,
      sub: "47 vs 22 min confirmed outlier",
      tip: "Estimated upside from SLA rollout",
    },
    {
      view: "cars",
      tier: "Estimate",
      label: "Overdue lot exposure (one-time)",
      value: `${inr(dts.lot_summary.cost_at_risk)}`,
      sub: `${dts.lot_summary.flagged} overdue cars · ${inr(dts.lot_summary.estimated_monthly_flow)}/mo flow`,
      tip: "One-time remaining drag on current lot",
    },
    {
      view: "fni",
      tier: "Exposure",
      label: "F&I conduct risk exposure",
      value: `${inr(fni.chargeback_exposure_per_month)}/mo`,
      sub: `${fni.cards.length} conduct reviews · never held out`,
      tip: "Chargeback & regulatory exposure, not profit",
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
        <div className="head-top">
          <div className="page-pills">
            <span className="page-pill">Executive Brief</span>
            <span className="page-subpill">{acts.length} prioritized moves · strict unit &amp; proof separation</span>
          </div>
          <button type="button" className="btn sm ghost" onClick={() => setDrawerOpen(true)}>
            Preview in Tekion T1 Mobile
          </button>
        </div>
        <h1>
          {acts.length} prioritized moves this week.{" "}
          <span className="hl-italic">Lift, cashflow, lot stock, and compliance exposure stay strictly separated.</span>
        </h1>
      </section>

      <section className="band figs" aria-label="Four module tiles">
        {figures.map((f) => (
          <button key={f.label} type="button" className="fig-t" onClick={() => go(f.view)} title={f.tip}>
            <div className="fig-top">
              <small>{f.label}</small>
              <span className={`proof-pill ${tierBadgeClass(f.tier)}`}>{f.tier}</span>
            </div>
            <b>{f.value}</b>
            <span className="fig-sub">{f.sub}</span>
          </button>
        ))}
      </section>

      <section className="band split wide-l">
        <div className="panel">
          <div className="panel-h">
            <div>
              <h2>Store Health vs True Peers</h2>
              <span className="hint">BH FDR &lt; 0.10 · click any store or cell to inspect</span>
            </div>
            <button type="button" className="link" onClick={() => go("stores")}>Full matrix →</button>
          </div>
          <Heatmap data={data} compact onPick={(sid) => go("stores", sid)} />
        </div>

        <div className="panel">
          <div className="panel-h">
            <div>
              <h2>Prioritized Action Queue</h2>
              <span className="hint">Ranked moves ready for T1 dispatch</span>
            </div>
            <button type="button" className="link" onClick={() => setDrawerOpen(true)}>T1 preview</button>
          </div>

          <ol className="feed">
            {acts.map((a) => {
              const targetStore = a.module === "benchmark" ? Number(a.ref.split("-").pop()) : undefined;
              const isSent = !!done[a.ref];
              const pIdx = personaCards.findIndex((c) => c.ref === a.ref);
              return (
                <li key={a.ref} className={isSent ? "is-done" : ""}>
                  <div className="feed-top">
                    <div className="feed-meta">
                      <span>{MODNAME[a.module]}</span>
                      <span>·</span>
                      <span>{a.owner}</span>
                    </div>
                    <span className={`proof-pill ${tierBadgeClass(a.proof_tier)}`}>
                      {a.rupees ? `${inr(a.rupees)} ${a.rupee_unit || ""}` : "Conduct risk"}
                    </span>
                  </div>
                  <button type="button" className="feed-b" onClick={() => go(MOD[a.module], targetStore)}>
                    <b>{a.title}</b>
                    <span>{a.why}</span>
                  </button>
                  <div className="feed-actions">
                    <button
                      type="button"
                      className="link"
                      onClick={() => {
                        if (pIdx >= 0) setPreviewPersona(pIdx);
                        setDrawerOpen(true);
                      }}
                    >
                      T1 card
                    </button>
                    <button
                      type="button"
                      className={isSent ? "btn sm dark-done" : "btn sm"}
                      onClick={() => markDone(a.ref, "sent_to_t1")}
                    >
                      {isSent ? "Sent ✓ · Undo" : "Send to T1"}
                    </button>
                  </div>
                </li>
              );
            })}
          </ol>
        </div>
      </section>

      {drawerOpen && activeCard && (
        <div className="modal-backdrop" onClick={() => setDrawerOpen(false)}>
          <aside className="drawer" aria-label="Tekion T1 companion card preview" onClick={(e) => e.stopPropagation()}>
            <div className="panel-h">
              <div>
                <h2>Tekion T1 Companion Preview</h2>
                <span className="hint">360 px mobile card dispatched to frontline</span>
              </div>
              <button type="button" className="btn sm ghost" onClick={() => setDrawerOpen(false)}>Close</button>
            </div>

            <div className="seg" role="tablist" aria-label="Switch T1 persona" style={{ flexWrap: "wrap" }}>
              {personaCards.map((c, idx) => (
                <button
                  key={c.ref}
                  type="button"
                  className={idx === previewPersona ? "on" : ""}
                  onClick={() => setPreviewPersona(idx)}
                >
                  {c.persona}
                </button>
              ))}
            </div>

            <div className="t1-phone">
              <div className="t1-bar">
                <span>Tekion ARC · {activeCard.owner}</span>
                <span className={`proof-pill ${tierBadgeClass(activeCard.proof_tier)}`}>{activeCard.proof_tier}</span>
              </div>
              <div className="t1-card">
                <div>
                  <small style={{ fontWeight: 600 }}>{MODNAME[activeCard.module]}</small>
                  <h3>{activeCard.title}</h3>
                </div>
                <p className="prose"><b>Why:</b> {activeCard.why}</p>
                <div className="note-box">
                  <b>Impact:</b> {activeCard.rupees ? `${inr(activeCard.rupees)} ${activeCard.rupee_unit || ""}` : "Compliance risk reduction"}
                </div>
                <p className="prose" style={{ color: "#0F766E", fontWeight: 600 }}>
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
                    <div style={{ color: "#1E40AF" }}>
                      {activeCard.holdout_eligible
                        ? "Unit-level 20% holdout eligible."
                        : "Excluded from 20% holdout (never withhold compliance or 12-store cards)."}
                    </div>
                  </div>
                </details>
              </div>
            </div>
          </aside>
        </div>
      )}
    </>
  );
}
