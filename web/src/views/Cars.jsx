import React, { useEffect, useMemo, useState } from "react";
import { Bar } from "../charts.jsx";
import { inr } from "../util.js";

const LEVER_META = [
  { key: "price_to_market_pct", label: "Price vs market", step: 1, fmt: (v) => `${v > 0 ? "+" : ""}${v}%` },
  { key: "photo_count", label: "Photos", step: 1, fmt: (v) => `${v}` },
  { key: "listing_completeness_pct", label: "Listing complete", step: 1, fmt: (v) => `${v}%` },
  { key: "photo_quality", label: "Photo quality", step: 1, fmt: (v) => `${v} of 5` },
];

export default function Cars({ data, model, predict, done, markDone }) {
  const d = data.dts;
  const ranges = d.observed_ranges || model?.observed_ranges || {};
  const [store, setStore] = useState(0);
  const [search, setSearch] = useState("");
  const [sortBy, setSortBy] = useState("risk");

  const cars = useMemo(() => {
    const q = search.trim().toLowerCase();
    const list = d.flagged
      .filter((c) => !store || c.store_id === store)
      .filter((c) => !q || `${c.title} ${c.vehicle_id} ${c.store}`.toLowerCase().includes(q));
    if (sortBy === "days") return [...list].sort((a, b) => b.days_on_lot - a.days_on_lot);
    if (sortBy === "rem") return [...list].sort((a, b) => b.forecast - a.forecast);
    return list;
  }, [d, store, search, sortBy]);

  const [vid, setVid] = useState(d.flagged[0]?.vehicle_id);
  const car = cars.find((c) => c.vehicle_id === vid) || cars[0] || d.flagged[0];
  const [lv, setLv] = useState({});

  useEffect(() => {
    if (car) {
      setLv(Object.fromEntries(["price_to_market_pct", "photo_count", "has_interior_photos", "listing_completeness_pct", "photo_quality"].map((k) => [k, car.features[k]])));
    }
  }, [car?.vehicle_id]);

  if (!car) return null;

  const x = { ...car.features, ...lv };
  const resNow = predict(car.features, car.days_on_lot);
  const resAfter = predict(x, car.days_on_lot);
  const remNow = resNow.remExpected;
  const remAfter = resAfter.remExpected;
  const saved = remNow - remAfter;
  const rupees = Math.max(0, saved) * car.holding_cost_per_day;
  const bp = d.best_practice;

  const applyBest = () => setLv({ ...bp, price_to_market_pct: Math.min(car.features.price_to_market_pct, 0) });
  const reset = () => setLv(Object.fromEntries(Object.keys(lv).map((k) => [k, car.features[k]])));

  const outsideTypical = LEVER_META.filter((l) => {
    const r = ranges[l.key];
    const v = lv[l.key] ?? car.features[l.key];
    return r && (v < r.p05 || v > r.p95);
  });

  const sv = [...d.store_view].sort((a, b) => (b.cost_at_risk_per_car || 0) - (a.cost_at_risk_per_car || 0));
  const id = `car-${car.vehicle_id}`;
  const isDone = !!done[id];
  const daysRounded = Math.round(saved);
  const maxDays = Math.max(car.days_on_lot + remNow, car.days_on_lot + remAfter, 75) * 1.08;

  return (
    <>
      <section className="band head">
        <div className="page-pills">
          <span className="page-pill">Used cars</span>
          <span className="page-subpill">
            survival:aft · C-index {d.model.c_index} · MAE {d.model.mae_days}d (naive {d.model.naive_mae_days}d) · 50% PI cov {d.model.interval_coverage_50_pct}%
          </span>
        </div>
        <h1>
          {d.lot_summary.flagged} overdue cars hold{" "}
          <span className="hl-italic">{inr(d.lot_summary.cost_at_risk)} one-time remaining drag on today&rsquo;s lot.</span>
        </h1>
        <p className="lede">
          <b>Overdue rule:</b> {d.model.overdue_definition}. {d.model.train_serve_note}
        </p>
      </section>

      <section className="band split wide-r">
        <div className="panel">
          <div className="panel-h">
            <h2>Slow-moving queue ({cars.length})</h2>
            <select
              id="car-store"
              aria-label="Filter cars by store"
              value={store}
              onChange={(e) => {
                const s = Number(e.target.value);
                setStore(s);
                const f = d.flagged.find((c) => !s || c.store_id === s);
                if (f) setVid(f.vehicle_id);
              }}
            >
              <option value={0}>All stores</option>
              {[...new Set(d.flagged.map((c) => c.store_id))].sort((a, b) => a - b).map((s) => (
                <option key={s} value={s}>Store {s}</option>
              ))}
            </select>
          </div>
          <div className="toolbar">
            <input
              className="input-sm"
              style={{ flex: "1 1 140px" }}
              placeholder="Search model or ID…"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              aria-label="Search cars"
            />
            <select value={sortBy} onChange={(e) => setSortBy(e.target.value)} aria-label="Sort cars">
              <option value="risk">Sort: Risk</option>
              <option value="days">Sort: Days sat</option>
              <option value="rem">Sort: Rem days</option>
            </select>
          </div>
          <ul className="carlist">
            {cars.slice(0, 30).map((c) => (
              <li key={c.vehicle_id}>
                <button type="button" className={c.vehicle_id === car.vehicle_id ? "on" : ""} onClick={() => setVid(c.vehicle_id)}>
                  <div className="carlist-row">
                    <b>{c.title}</b>
                    <em>+{Math.round(c.forecast)} d rem</em>
                  </div>
                  <small>{c.store} · {c.vehicle_id} · {c.days_on_lot} d sat · P{c.risk_percentile}</small>
                  <i>Top lever: {c.levers[0]?.lever}</i>
                </button>
              </li>
            ))}
            {cars.length === 0 && <li className="hint" style={{ padding: 12 }}>No vehicles match filter.</li>}
          </ul>
        </div>

        <div className="col">
          <div className="panel">
            <div className="panel-h">
              <div>
                <span className="proof-pill estimate">Top {Math.max(1, 100 - car.risk_percentile)}% slow-mover risk</span>
                <h2 style={{ marginTop: 6, fontSize: 17 }}>{car.store} · {car.vehicle_id} · {car.title}</h2>
              </div>
              <div style={{ textAlign: "right" }}>
                <b style={{ fontSize: 15, color: "#0F172A" }}>Listed ₹{car.list_price_lakh.toFixed(2)} L</b>
                <div><small>Market ₹{car.market_price_lakh.toFixed(2)} L · Grade {car.condition_grade}</small></div>
              </div>
            </div>
            <p className="prose">
              Already sat <b>{car.days_on_lot} days</b>. Expected <b>{Math.round(remNow)} more days</b> (calibrated 50% PI: {Math.round(resNow.p25)}–{Math.round(resNow.p75)} d) vs <b>{Math.round(car.best_practice_forecast)} remaining</b> at best practice.
            </p>

            <div className="timeline" aria-label="Elapsed plus remaining forecast">
              <div className="tl-track">
                <span className="tl-on" style={{ width: `${Math.min(100, (car.days_on_lot / maxDays) * 100)}%` }} />
                <span className="tl-mark fc" style={{ left: `${Math.min(96, ((car.days_on_lot + remNow) / maxDays) * 100)}%` }}>
                  <em>Today · +{Math.round(remNow)} d</em>
                </span>
                {Math.abs(remAfter - remNow) >= 1 && (
                  <span className="tl-mark wi" style={{ left: `${Math.min(96, ((car.days_on_lot + remAfter) / maxDays) * 100)}%` }}>
                    <em>With fixes · +{Math.round(remAfter)} d</em>
                  </span>
                )}
              </div>
            </div>

            <h3>Actionable drivers (conditional remaining days saved)</h3>
            {car.levers.filter((l) => l.days_vs_best_practice > 0.3).map((l) => (
              <Bar
                key={l.key}
                label={l.lever}
                sub={l.text}
                value={l.days_vs_best_practice}
                max={Math.max(...car.levers.map((q) => q.days_vs_best_practice), 8)}
                fmt={(v) => `+${v.toFixed(1)} d`}
                tone="bad"
              />
            ))}
            <details className="evidence-drawer">
              <summary>Unchangeable context &amp; calibration proof</summary>
              <div className="evidence-body">
                <div>Intrinsic SHAP factors: {car.intrinsic.map((i) => `${i.factor} (${i.shap_days > 0 ? "+" : ""}${i.shap_days.toFixed(1)}d)`).join(", ")}</div>
                <div>Model metrics: C-index {d.model.c_index} · uncensored MAE {d.model.mae_days}d (naive {d.model.naive_mae_days}d) · OOT [P25, P75] coverage {d.model.interval_coverage_50_pct}%.</div>
              </div>
            </details>
          </div>

          <div className="panel">
            <div className="panel-h">
              <h2>Monotone What-If Simulator</h2>
              <div className="row-btns">
                <button type="button" className="btn sm ghost" onClick={reset}>Reset</button>
                <button type="button" className="btn sm" onClick={applyBest}>Apply best practice</button>
              </div>
            </div>

            <div className="sliders">
              {LEVER_META.map((l) => {
                const r = ranges[l.key] || { min: l.key === "price_to_market_pct" ? -12 : 1, max: l.key === "photo_count" ? 40 : 100 };
                const val = lv[l.key] ?? car.features[l.key];
                return (
                  <label key={l.key} className="sl" htmlFor={`wi-${l.key}`}>
                    <span>{l.label}<b>{l.fmt(val)}</b></span>
                    <input
                      id={`wi-${l.key}`}
                      type="range"
                      min={r.min}
                      max={r.max}
                      step={l.step}
                      value={val}
                      onChange={(e) => setLv({ ...lv, [l.key]: Number(e.target.value) })}
                    />
                  </label>
                );
              })}
            </div>

            <label className="tog" htmlFor="wi-interior">
              <input
                id="wi-interior"
                type="checkbox"
                checked={!!(lv.has_interior_photos ?? car.features.has_interior_photos)}
                onChange={(e) => setLv({ ...lv, has_interior_photos: e.target.checked ? 1 : 0 })}
              />
              <span>Interior photos added</span>
            </label>

            {outsideTypical.length > 0 && (
              <div className="warn-box">
                Outside typical 5th–95th percentile range ({outsideTypical.map((x) => x.label).join(", ")}): monotone tree clamping limits extrapolation past historical support.
              </div>
            )}

            <div className="result" aria-live="polite">
              <div>
                <b>{daysRounded === 0 ? "No change yet" : daysRounded > 0 ? `${daysRounded} fewer rem. days` : `${Math.abs(daysRounded)} more rem. days`}</b>
                <span>+{Math.round(remNow)} → +{Math.round(remAfter)} d remaining (50% PI: {Math.round(resAfter.p25)}–{Math.round(resAfter.p75)} d)</span>
              </div>
              <div>
                <b>{inr(rupees)}</b>
                <span>holding cost saved at {inr(car.holding_cost_per_day)}/day</span>
              </div>
              <button type="button" className={isDone ? "btn sm dark-done" : "btn sm teal"} onClick={() => markDone(id, "listing_fix_sent")}>
                {isDone ? "Sent ✓ · Undo" : "Send fix to manager"}
              </button>
            </div>
          </div>
        </div>
      </section>

      <section className="band">
        <div className="panel">
          <h2>Size-normalized overdue exposure per car on lot by store</h2>
          <p className="note-box">{d.lot_summary.monthly_flow_formula}</p>
          {sv.map((s, idx) => (
            <Bar
              key={s.store_id}
              label={s.store}
              sub={`${s.flagged} of ${s.on_lot} (${s.flagged_share.toFixed(0)}%) overdue · total ${inr(s.cost_at_risk)}`}
              value={s.cost_at_risk_per_car}
              max={sv[0].cost_at_risk_per_car}
              fmt={(v) => `${inr(v)}/car`}
              tone={idx === 0 ? "bad" : "peer"}
            />
          ))}
        </div>
      </section>
    </>
  );
}
