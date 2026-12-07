import React, { useState } from "react";
import { ActionCard } from "../App.jsx";
import { Dumbbell, SlopeStrip } from "../charts.jsx";
import { inr } from "../util.js";

export default function Fni({ data, done, markDone }) {
  const f = data.fni;
  const flagged = f.advisors.filter((a) => a.flag_controlled).map((a) => a.advisor_id);
  const rawOnly = f.raw_false_flags.map((a) => a.advisor_id);
  const highlight = [...new Set([...flagged, ...rawOnly])];
  const [pick, setPick] = useState(flagged.find((id) => f.cards.find((c) => c.advisor_id === id)?.hidden_in_raw_view) || flagged[0]);
  const a = f.advisors.find((x) => x.advisor_id === pick);
  const card = f.cards.find((c) => c.advisor_id === pick);
  const det = f.time_to_detect[pick];
  const mon = (m) => (m ? new Date(m + "-01T00:00:00").toLocaleDateString("en-IN", { month: "long", year: "numeric" }) : "never");
  const hidden = f.cards.find((c) => c.hidden_in_raw_view);

  return (
    <>
      <section className="band head">
        <h1>A raw attach-rate report flags the wrong advisors. Compared like for like, {f.cards.length} need a review, and one of them never shows up in the raw numbers.</h1>
        <p className="lede">{f.model.deals.toLocaleString("en-IN")} deals, {f.model.advisors} F&I advisors. Each advisor is compared with the average advisor of the same store tier, after controlling for whether the buyer took a loan, the car's price and segment, new or used, and the customer's age, first-time and rural status.</p>
      </section>
      <section className="band split">
        <div className="panel">
          <div className="panel-h"><h2>Same advisors, two verdicts</h2><span className="hint">tap a coloured line</span></div>
          <SlopeStrip advisors={f.advisors} highlight={highlight} threshold={3} onPick={setPick} picked={pick} />
          <div className="dlegend">
            <span><i style={{ background: "#e8452c" }} />Flagged in that view</span>
            <span><i style={{ background: "#7d89bb" }} />Not flagged</span>
            <span>Height = how unusual (z-score, Holm-adjusted across {f.model.advisors} advisors)</span>
          </div>
          {f.raw_false_flags.length > 0 && (
            <p className="note">Raw view false alarms: {f.raw_false_flags.map((r) => `${r.name} (${r.attach_pct}% attach, ${r.expected_pct}% expected: ${r.mix.financed}% of buyers finance)`).join("; ")}. Their customers simply buy more add-ons.</p>
          )}
        </div>
        <div className="col">
          {card ? <ActionCard card={card} done={done[card.id]} onDone={(id) => markDone(id, "review_opened")} /> : (
            <div className="panel quiet"><h3>{a.name} · {a.advisor_id}</h3><p>Not flagged once customer mix is accounted for: {a.attach_pct}% attach vs {a.expected_pct}% expected.</p></div>
          )}
        </div>
      </section>
      <section className="band split">
        <div className="panel">
          <h2>{a.name}: add-on attach by customer group, actual vs expected</h2>
          {a.segments.map((s) => (
            <Dumbbell key={s.segment} label={s.segment} note={`${s.deals} deals`} a={s.actual} b={s.expected}
              aLabel="Actual" bLabel="Expected" max={100} fmt={(v) => `${v.toFixed(0)}%`} />
          ))}
          <div className="dlegend"><span><i className="you" />Actual</span><span><i className="peer" />Expected for these customers</span></div>
        </div>
        <div className="panel">
          <h2>How fast it would have been caught</h2>
          <div className="duo">
            <div><b>{mon(det?.controlled)}</b><span>like-for-like view, re-run monthly on deals to date</span></div>
            <div><b>{mon(det?.raw)}</b><span>raw attach-rate report</span></div>
          </div>
          <h3>Fairness across the group</h3>
          {f.fairness_traits.map((t) => (
            <p className="kv" key={t.trait}><span>{t.trait}</span><b>{t.odds_ratio.toFixed(2)}×</b><span>{t.p < 0.05 ? "higher add-on odds than similar customers" : "no significant difference"}</span></p>
          ))}
          <p className="note">Early cancellations: {f.group_cancel_pct}% of add-ons are cancelled within 30 days across the group. Chargeback exposure above that on flagged advisors: {inr(f.chargeback_exposure_per_month)} a month, before any regulatory cost.</p>
          {hidden && <p className="note">IRDAI mis-selling complaints rose 14.3% in 2024-25: the hidden pattern is the one an inspector finds first.</p>}
        </div>
      </section>
    </>
  );
}
