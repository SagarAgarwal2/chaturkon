import React, { useMemo, useState } from "react";
import { Bar, LineChart } from "../charts.jsx";
import { inr } from "../util.js";

export default function Customers({ data, done, markDone }) {
  const ch = data.churn;
  const [store, setStore] = useState(0);
  const p = ch.pilot;
  const list = useMemo(() => ch.call_list.filter((c) => !store || c.store_id === store).slice(0, 25), [ch, store]);
  const curves = Object.entries(ch.survival_curves).map(([name, pts], i) => ({
    name, label: i === 0 ? "Standard" : "Extended", color: i === 0 ? "#f7e463" : "#4fc1c6", width: i === 0 ? 3 : 2.5,
    points: pts.map((q) => ({ x: q.month, y: q.still_with_us })),
  }));
  const seg = ch.segments;
  const segTotal = Object.values(seg).reduce((a, b) => a + b, 0);
  const segInfo = [
    { k: "Persuadable", d: "Likely to lapse, and the offer changes their mind. Call these.", c: "#f7e463" },
    { k: "Sure thing", d: "Coming back anyway. An offer only gives away margin.", c: "#4fc1c6" },
    { k: "Hard to win", d: "Likely to lapse whatever we send. Don't spend here first.", c: "#7d89bb" },
    { k: "Do not disturb", d: "An offer makes them less likely to return.", c: "#e8452c" },
  ].filter((s) => seg[s.k]);
  const stores = [...new Set(ch.call_list.map((c) => c.store_id))].sort((a, b) => a - b);

  return (
    <>
      <section className="band head">
        <h1>Owners drift away when the warranty ends. A well-timed offer brings back {p.lift_top30_by_model_pts.toFixed(0)} in 100 of the right customers, and almost none of the rest.</h1>
        <p className="lede">Proved on a randomised pilot: {p.offer_group.toLocaleString("en-IN")} customers got a win-back offer, {p.holdout_group.toLocaleString("en-IN")} did not. The model learned who the offer actually moves.</p>
      </section>
      <section className="band split">
        <div className="panel">
          <h2>Share of owners still servicing with us, by months since purchase</h2>
          <LineChart series={curves} height={300} yDomain={[0, 100]} xTicks={[0, 12, 24, 36, 48, 60, 72, 84]}
            xFmt={(m) => `${m} mo`} yFmt={(v) => `${Math.round(v)}%`}
            refLines={[{ x: 36, label: "3-yr warranty ends", short: "3 yr" }, { x: 60, label: "Extended ends", short: "5 yr" }]}
            note="Kaplan-Meier survival of service customers" />
          <p className="note">Kaplan-Meier on all 5,000 customers. The standard-warranty curve bends down where cover ends; extended cover delays the drop.</p>
        </div>
        <div className="panel">
          <h2>What the pilot proved</h2>
          <Bar label="Offer group" sub="all pilot customers" value={p.return_rate_offer} max={100} fmt={(v) => `${v}%`} />
          <Bar label="No-offer holdout" sub="all pilot customers" value={p.return_rate_holdout} max={100} fmt={(v) => `${v}%`} tone="peer" />
          <Bar label="Offer group" sub="warranty already ended" value={p.return_rate_offer_post_warranty} max={100} fmt={(v) => `${v}%`} />
          <Bar label="No-offer holdout" sub="warranty already ended" value={p.return_rate_holdout_post_warranty} max={100} fmt={(v) => `${v}%`} tone="peer" />
          <div className="duo">
            <div><b>+{p.lift_top30_by_model_pts.toFixed(0)} pts</b><span>lift for the top 30% the model picks</span></div>
            <div><b>{Math.round(p.lift_rest_pts) > 0 ? "+" : ""}{Math.abs(Math.round(p.lift_rest_pts)) === 0 ? "0" : Math.round(p.lift_rest_pts)} pts</b><span>lift for everyone else</span></div>
          </div>
          <p className="note">Measured on {p.test_customers} held-out customers the model never saw. Risk model AUC {ch.model.auc.toFixed(2)}.</p>
        </div>
      </section>
      <section className="band split">
        <div className="panel">
          <h2>Who the offer moves, among {segTotal} customers due in the next 60 days</h2>
          <div className="stackbar">
            {segInfo.map((s) => <span key={s.k} style={{ width: `${(seg[s.k] / segTotal) * 100}%`, background: s.c }} title={`${s.k}: ${seg[s.k]}`} />)}
          </div>
          <ul className="seglist">
            {segInfo.map((s) => <li key={s.k}><i style={{ background: s.c }} /><b>{s.k}</b><em>{seg[s.k]}</em><span>{s.d}</span></li>)}
          </ul>
        </div>
        <div className="panel">
          <h2>What drives drop-off</h2>
          {ch.hazards.map((h) => (
            <Bar key={h.factor} label={h.factor} value={h.hazard_ratio} max={2} tone={h.hazard_ratio > 1 ? "bad" : "good"}
              fmt={(v) => (v > 1 ? `${((v - 1) * 100).toFixed(0)}% more likely to leave` : `${((1 - v) * 100).toFixed(0)}% less likely`)} />
          ))}
          <p className="note">Cox proportional-hazards model on time to lapse. Warranty status itself is the strongest driver in the risk model.</p>
        </div>
      </section>
      <section className="band">
        <div className="panel">
          <div className="panel-h">
            <h2>Call list this week: persuadables ranked by expected gain</h2>
            <label className="sel-l" htmlFor="cl-store">Store
              <select id="cl-store" value={store} onChange={(e) => setStore(Number(e.target.value))}>
                <option value={0}>All stores</option>
                {stores.map((s) => <option key={s} value={s}>Store {s}</option>)}
              </select>
            </label>
          </div>
          <div className="scroll">
            <table className="tbl stack">
              <thead><tr><th>Customer</th><th>Why they may not come back</th><th>Offer</th><th className="num">Risk</th><th className="num">Offer lift</th><th className="num">Gain</th><th /></tr></thead>
              <tbody>
                {list.map((c) => {
                  const id = `call-${c.customer_id}`;
                  return (
                    <tr key={c.customer_id} className={done[id] ? "is-done" : ""}>
                      <td data-l="Customer"><b>{c.customer_id}</b><small>{c.store} · {c.segment_vehicle} · due {new Date(c.due + "T00:00:00").toLocaleDateString("en-IN", { day: "numeric", month: "short" })}</small></td>
                      <td data-l="Why"><ul className="why">{c.reasons.map((r) => <li key={r.text}>{r.text}</li>)}</ul></td>
                      <td data-l="Offer">{c.offer}</td>
                      <td className="num" data-l="Risk">{Math.round(c.risk * 100)}%</td>
                      <td className="num" data-l="Offer lift">+{Math.round(c.uplift * 100)} pts</td>
                      <td className="num" data-l="Gain">{inr(c.expected_gain)}</td>
                      <td><button type="button" className={done[id] ? "btn sm ghost" : "btn sm"} onClick={() => markDone(id, "called")}>{done[id] ? "Called ✓" : "Mark called"}</button></td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
          <p className="note">Gain = offer lift × {inr(ch.value.customer_value)} service gross a kept customer brings over {data.meta.assumptions.retained_years} years. Reasons come from SHAP on the risk model.</p>
        </div>
      </section>
    </>
  );
}
