import React, { useEffect, useMemo, useState } from "react";
import { Bar } from "../charts.jsx";
import { inr } from "../util.js";

const LEVERS = [
  { key: "price_to_market_pct", label: "Price vs market", min: -10, max: 20, step: 1, fmt: (v) => `${v > 0 ? "+" : ""}${v}%` },
  { key: "photo_count", label: "Photos", min: 2, max: 40, step: 1, fmt: (v) => `${v}` },
  { key: "listing_completeness_pct", label: "Listing complete", min: 40, max: 100, step: 1, fmt: (v) => `${v}%` },
  { key: "photo_quality", label: "Photo quality", min: 1, max: 5, step: 1, fmt: (v) => `${v}/5` },
];

export default function Cars({ data, predict, done, markDone }) {
  const d = data.dts;
  const [store, setStore] = useState(0);
  const cars = useMemo(() => d.flagged.filter((c) => !store || c.store_id === store), [d, store]);
  const [vid, setVid] = useState(d.flagged[0].vehicle_id);
  const car = d.flagged.find((c) => c.vehicle_id === vid) || cars[0];
  const [lv, setLv] = useState({});
  useEffect(() => {
    if (car) setLv(Object.fromEntries(["price_to_market_pct", "photo_count", "has_interior_photos", "listing_completeness_pct", "photo_quality"].map((k) => [k, car.features[k]])));
  }, [car?.vehicle_id]);

  if (!car) return null;
  const x = { ...car.features, ...lv };
  const now = predict(car.features);
  const after = predict(x);
  const saved = now - after;
  const rupees = Math.max(0, saved) * car.holding_cost_per_day;
  const bp = d.best_practice;
  const applyBest = () => setLv({ ...bp, price_to_market_pct: Math.min(car.features.price_to_market_pct, 0) });
  const reset = () => setLv(Object.fromEntries(Object.keys(lv).map((k) => [k, car.features[k]])));
  const maxDays = Math.max(car.days_on_lot, now, 60) * 1.08;
  const sv = [...d.store_view].sort((a, b) => b.cost_at_risk - a.cost_at_risk);
  const topLever = car.levers[0];
  const id = `car-${car.vehicle_id}`;

  return (
    <>
      <section className="band head">
        <h1>{d.lot_summary.flagged} cars have sat longer than they should. At Store 10 the cause is the listing, not the price: too few photos and no interior shots.</h1>
        <p className="lede">Each car gets its own forecast from {d.model.train_cars.toLocaleString("en-IN")} past sales, and a best-practice forecast for the same car with a good listing at market price. Pulse explains why a car is slow. It does not set the price.</p>
      </section>
      <section className="band split wide-r">
        <div className="panel list-p">
          <div className="panel-h">
            <h2>Needs attention today</h2>
            <label className="sel-l" htmlFor="car-store">Store
              <select id="car-store" value={store} onChange={(e) => { const s = Number(e.target.value); setStore(s); const f = d.flagged.find((c) => !s || c.store_id === s); if (f) setVid(f.vehicle_id); }}>
                <option value={0}>All</option>
                {[...new Set(d.flagged.map((c) => c.store_id))].sort((a, b) => a - b).map((s) => <option key={s} value={s}>Store {s}</option>)}
              </select>
            </label>
          </div>
          <ul className="carlist">
            {cars.slice(0, 30).map((c) => (
              <li key={c.vehicle_id}>
                <button type="button" className={c.vehicle_id === car.vehicle_id ? "on" : ""} onClick={() => setVid(c.vehicle_id)}>
                  <b>{c.title}</b>
                  <small>{c.store} · {c.vehicle_id}</small>
                  <span><em>{c.days_on_lot} d</em> on lot · normal {Math.round(c.best_practice_forecast)} d</span>
                  <i>{c.levers[0].lever}</i>
                </button>
              </li>
            ))}
          </ul>
        </div>
        <div className="col">
          <div className="panel">
            <small className="kicker">{car.store} · {car.vehicle_id} · {car.odometer_km.toLocaleString("en-IN")} km · listed ₹{car.list_price_lakh.toFixed(2)} L (market ₹{car.market_price_lakh.toFixed(2)} L)</small>
            <h2>{car.title}: {car.days_on_lot} days on the lot, {Math.round(car.days_on_lot - car.best_practice_forecast)} past normal</h2>
            <div className="timeline" aria-label="Days on lot vs forecasts">
              <div className="tl-track">
                <span className="tl-on" style={{ width: `${(car.days_on_lot / maxDays) * 100}%` }} />
                <span className={`tl-mark bp ${car.best_practice_forecast / maxDays > 0.55 ? "flip" : ""}`} style={{ left: `${(car.best_practice_forecast / maxDays) * 100}%` }}><em>Normal for this car · {Math.round(car.best_practice_forecast)} d</em></span>
                <span className={`tl-mark fc ${now / maxDays > 0.55 ? "flip" : ""}`} style={{ left: `${(now / maxDays) * 100}%` }}><em>Forecast as listed · {Math.round(now)} d</em></span>
                {Math.abs(after - now) >= 1 && (<span className={`tl-mark wi ${after / maxDays > 0.55 ? "flip" : ""}`} style={{ left: `${(after / maxDays) * 100}%` }}><em>With your changes · {Math.round(after)} d</em></span>)}
              </div>
            </div>
            <h3>Why it is slow, in days added vs a best-practice listing</h3>
            {car.levers.filter((l) => l.days_vs_best_practice > 0.5).map((l) => (
              <Bar key={l.key} label={l.lever} sub={l.text} value={l.days_vs_best_practice} max={Math.max(...car.levers.map((q) => q.days_vs_best_practice), 10)} fmt={(v) => `+${v.toFixed(0)} d`} tone="bad" />
            ))}
            <p className="note">Not a lever: {car.intrinsic.map((i) => `${i.factor.toLowerCase()} (${i.shap_days > 0 ? "+" : ""}${i.shap_days.toFixed(0)} d)`).join(", ")}. SHAP values in days on the same model.</p>
          </div>
          <div className="panel whatif-p">
            <div className="panel-h">
              <h2>What if?</h2>
              <div className="row-btns">
                <button type="button" className="btn sm ghost" onClick={reset}>Reset</button>
                <button type="button" className="btn sm" onClick={applyBest}>Apply best practice</button>
              </div>
            </div>
            <div className="sliders">
              {LEVERS.map((l) => (
                <label key={l.key} className="sl" htmlFor={`wi-${l.key}`}>
                  <span>{l.label}<b>{l.fmt(lv[l.key] ?? car.features[l.key])}</b></span>
                  <input id={`wi-${l.key}`} type="range" min={l.min} max={l.max} step={l.step} value={lv[l.key] ?? car.features[l.key]}
                    onChange={(e) => setLv({ ...lv, [l.key]: Number(e.target.value) })} />
                </label>
              ))}
              <label className="tog" htmlFor="wi-interior">
                <input id="wi-interior" type="checkbox" checked={!!(lv.has_interior_photos ?? car.features.has_interior_photos)}
                  onChange={(e) => setLv({ ...lv, has_interior_photos: e.target.checked ? 1 : 0 })} />
                <span>Interior photos</span>
              </label>
            </div>
            <div className="result">
              <div><b>{saved >= 0 ? `${Math.round(saved)} fewer days` : `${Math.round(-saved)} more days`}</b><span>to sell, from {Math.round(now)} to {Math.round(after)}</span></div>
              <div><b>{inr(rupees)}</b><span>holding cost saved at {inr(car.holding_cost_per_day)}/day</span></div>
              <button type="button" className={done[id] ? "btn ghost" : "btn"} onClick={() => markDone(id, "listing_fix_sent")}>{done[id] ? "Sent ✓" : "Send fix to used-car manager"}</button>
            </div>
            <p className="note">Runs the same XGBoost model in your browser (its {data.dts.model.train_cars.toLocaleString("en-IN")}-car training, MAE {d.model.mae_days} days vs {d.model.naive_mae_days} for a flat average). Biggest lever here: {topLever.lever.toLowerCase()}.</p>
          </div>
        </div>
      </section>
      <section className="band">
        <div className="panel">
          <h2>Holding cost still to come on flagged cars, by store</h2>
          {sv.map((s) => (
            <Bar key={s.store_id} label={s.store} sub={`${s.flagged} of ${s.on_lot} cars flagged${s.main_lever ? ` · main lever: ${s.main_lever.toLowerCase()}` : ""}`}
              value={s.cost_at_risk} max={sv[0].cost_at_risk} fmt={inr} tone={s === sv[0] ? "bad" : "acc"} />
          ))}
          <p className="note">Excess days vs each car's best-practice forecast × {(data.meta.assumptions.holding_cost_pct_per_day * 100).toFixed(2)}% of list price a day (interest and depreciation).</p>
        </div>
      </section>
    </>
  );
}
