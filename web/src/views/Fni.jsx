import React, { useState } from "react";
import { ActionCard } from "../App.jsx";
import { Bar, Dumbbell, SlopeStrip } from "../charts.jsx";
import { inr } from "../util.js";

export default function Fni({ data, done, markDone }) {
  const f = data.fni;
  const conductIds = f.advisors.filter((a) => a.verdict === "conduct_review").map((a) => a.advisor_id);
  const highPerfIds = f.advisors.filter((a) => a.verdict === "high_performer").map((a) => a.advisor_id);
  const rawOnly = f.raw_false_flags.map((a) => a.advisor_id);
  const highlight = [...new Set([...conductIds, ...highPerfIds, ...rawOnly])];

  const [pick, setPick] = useState(
    conductIds.find((id) => f.cards.find((c) => c.advisor_id === id)?.hidden_in_raw_view) || conductIds[0] || highlight[0]
  );
  const a = f.advisors.find((x) => x.advisor_id === pick) || f.advisors[0];
  const card = f.cards.find((c) => c.advisor_id === pick);
  const det = f.time_to_detect[pick];
  const mon = (m) => (m ? new Date(m + "-01T00:00:00").toLocaleDateString("en-IN", { month: "long", year: "numeric" }) : "Never");

  const chipSubLabel = (adv) => {
    if (!adv) return "";
    if (adv.verdict === "conduct_review") return adv.flag_raw ? "Conduct review (both views)" : "Conduct review (hidden in raw)";
    if (adv.verdict === "high_performer") return "High performer: light check";
    return "Mix-explained false alarm, cleared";
  };

  return (
    <>
      <section className="band head">
        <div className="page-pills">
          <span className="page-pill">F&amp;I</span>
          <span className="page-subpill">{f.model.eligible_offers?.toLocaleString("en-IN")} eligible offers · Two-Axis Conduct Audit (never held out)</span>
        </div>
        <h1>
          High attach alone is not misconduct.{" "}
          <span className="hl-italic">Only advisors combining unexplained attach with missing disclosures or cancellations trigger a Conduct Review.</span>
        </h1>
        <p className="lede">
          Two-axis matrix under IRDAI fair-practice guidelines: <b>FA-01-2</b> (high attach with 7.8% missing disclosures vs 8.7% baseline) stays a <b>High performer</b>, while hidden conduct failure <b>FA-08-2</b> surfaces clearly.
        </p>
      </section>

      <section className="band split">
        <div className="panel">
          <div className="panel-h">
            <h2>Same advisors: raw report vs like-for-like GLM</h2>
            <span className="hint">Tap an advisor to inspect</span>
          </div>
          <SlopeStrip advisors={f.advisors} highlight={highlight} threshold={3} onPick={setPick} picked={pick} />
          <div className="adv-chips" role="group" aria-label="Pick advisor">
            {highlight.map((id) => {
              const adv = f.advisors.find((x) => x.advisor_id === id);
              const clearedOrHp = adv?.verdict !== "conduct_review";
              return (
                <button
                  key={id}
                  type="button"
                  className={`adv-chip ${clearedOrHp ? "cleared" : ""} ${pick === id ? "on" : ""}`}
                  aria-pressed={pick === id}
                  onClick={() => setPick(id)}
                >
                  {adv?.name} · {id}
                  <small>{chipSubLabel(adv)}</small>
                </button>
              );
            })}
          </div>
          {f.high_performers?.length > 0 && (
            <div className="note-box" style={{ background: "#DFF5F2", color: "#00574F" }}>
              <b>High performer separated cleanly:</b> {f.high_performers.map((h) => `${h.name} (${h.advisor_id}, ${h.attach_pct}% attach, clean ${h.missing_disclosure_pct}% missing disc.)`).join("; ")}. Light check only — not flagged for misconduct.
            </div>
          )}
        </div>

        <div className="col">
          {card ? (
            <>
              <ActionCard card={card} done={done[card.id]} onDone={(id) => markDone(id, "review_opened")} />
              <div className="panel">
                <h2>Composite Conduct Risk Score: {a.composite_conduct_score.toFixed(1)} z</h2>
                <p className="lede sm">Scale: weighted z-score units (<b>0.0</b> = peer baseline; <b>≥ 2.5</b> flags review; normal peers sit at 0.0–0.7):</p>
                <Bar label="Unexplained attach (25%)" value={Math.max(0, a.z_controlled)} max={15} fmt={(v) => `z=${v.toFixed(1)}`} tone="peer" />
                <Bar label="Missing disclosures (45%)" value={Math.max(0, a.z_missing_disc)} max={28} fmt={(v) => `z=${v.toFixed(1)}`} tone="bad" />
                <Bar label="30-day cancellations (30%)" value={Math.max(0, a.z_cancel_30d)} max={12} fmt={(v) => `z=${v.toFixed(1)}`} tone="bad" />
              </div>
            </>
          ) : (
            <div className="panel quiet">
              <h2>{a.name} ({a.advisor_id}) · {a.verdict_label} (Score {a.composite_conduct_score.toFixed(1)} z)</h2>
              <p className="prose">
                {a.verdict === "high_performer"
                  ? `Strong seller (${a.attach_pct}% attach vs ${a.expected_pct}% mix expectation), but conduct signals are clean (${a.missing_disclosure_pct}% missing disclosures vs ${f.group_missing_disclosure_pct}% baseline). Recognized as High Performer — light check only.`
                  : `Adjusted attach (${a.attach_pct}%) aligns with expected ${a.expected_pct}% for their financed buyer mix (${a.mix.financed}% financed). Cleared.`}
              </p>
              <Bar label="Unexplained attach (25%)" value={Math.max(0, a.z_controlled)} max={15} fmt={(v) => `z=${v.toFixed(1)}`} tone="good" />
              <Bar label="Missing disclosures (45%)" value={Math.max(0, a.z_missing_disc)} max={15} fmt={(v) => `z=${v.toFixed(1)}`} tone="good" />
              <Bar label="30-day cancellations (30%)" value={Math.max(0, a.z_cancel_30d)} max={15} fmt={(v) => `z=${v.toFixed(1)}`} tone="good" />
            </div>
          )}
        </div>
      </section>

      <section className="band split">
        <div className="panel">
          <h2>{a.name}: buyer segment breakdown</h2>
          <div className="dlegend">
            <span><i className="peer" />Expected for buyer/deal mix</span>
            <span><i className="you" />Actual attach</span>
          </div>
          {a.segments.map((s) => (
            <Dumbbell
              key={s.segment}
              label={s.segment}
              note={`${s.deals} deals`}
              a={s.actual}
              b={s.expected}
              aLabel="Actual"
              bLabel="Expected"
              max={100}
              fmt={(v) => `${v.toFixed(0)}%`}
            />
          ))}
        </div>

        <div className="panel">
          <h2>Vulnerable Customer Groups (Holm-Corrected · IRDAI Frame)</h2>
          <p className="lede sm">Multiple-testing adjustment prevents false alarms on uncorrected traits:</p>
          {f.fairness_traits.map((t) => (
            <p className="kv" key={t.trait}>
              <span>{t.trait}</span>
              <b>{t.odds_ratio.toFixed(2)}×</b>
              <span>p={t.p.toFixed(3)} · Holm p_adj={t.p_adj.toFixed(3)} ({t.significant ? "significant" : "not significant"})</span>
            </p>
          ))}
          {det && (
            <div className="duo" style={{ marginTop: 10 }}>
              <div><b>{mon(det.controlled)}</b><span>caught by GLM</span></div>
              <div><b>{mon(det.raw)}</b><span>raw report</span></div>
            </div>
          )}
          <div className="note-box" style={{ marginTop: 10 }}>
            Missing disclosure baseline: <b>{f.group_missing_disclosure_pct}%</b> · 30d cancellations: <b>{f.group_cancel_pct}%</b> · Exposure (Conduct Review advisors only): <b>{inr(f.chargeback_exposure_per_month)}/month</b>.
          </div>
        </div>
      </section>
    </>
  );
}
