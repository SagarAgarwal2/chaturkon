import React, { useMemo, useState } from "react";
import { ActionCard } from "../App.jsx";
import { Dumbbell, LineChart } from "../charts.jsx";
import { SCALE, binFor, fmtKpi } from "../util.js";

const SHORT = {
  lead_response_min: "Reply", unlogged_response_pct: "Unlogged", appointment_rate: "Appt",
  show_rate: "Show", close_rate: "Close", sales_csi: "S-CSI", service_csi: "Service",
  promise_miss_rate: "Late", fni_attach: "F&I", front_gross_per_unit: "Gross",
};

/** Weather-chart field: stores × KPIs, showing outlier vs normal vs insufficient_data (hatched). */
export function Heatmap({ data, view = "peer", selected, selectedKpi, onPick, compact }) {
  const b = data.benchmark;
  const stores = data.stores;
  const cell = useMemo(() => {
    const m = {};
    b.cells.forEach((c) => { m[`${c.store_id}|${c.kpi}`] = c; });
    return m;
  }, [b]);
  const kpis = compact ? b.kpis.filter((k) => !["show_rate", "sales_csi", "front_gross_per_unit", "fni_attach"].includes(k.key)) : b.kpis;
  let lastTier = null;
  return (
    <div className="hm-wrap">
      <div className="hm" style={{ gridTemplateColumns: `minmax(108px, 1.25fr) repeat(${kpis.length}, minmax(0, 1fr))` }}>
        <div className="hm-h" />
        {kpis.map((k) => <div key={k.key} className="hm-h" title={k.definition}>{SHORT[k.key] || k.label}</div>)}
        {stores.map((s) => {
          const sep = s.tier !== lastTier;
          lastTier = s.tier;
          return (
            <React.Fragment key={s.store_id}>
              {sep && <div className="hm-tier" style={{ gridColumn: `1 / span ${kpis.length + 1}` }}>{s.tier} peers</div>}
              <button
                type="button"
                className={`hm-s ${selected === s.store_id ? "on" : ""}`}
                onClick={() => onPick && onPick(s.store_id, selectedKpi || "close_rate")}
              >
                <b>Store {s.store_id}</b>
                <span>{s.store_name}</span>
              </button>
              {kpis.map((k) => {
                const c = cell[`${s.store_id}|${k.key}`];
                const isInsuff = view === "peer" && c.status === "insufficient_data";
                const sev = view === "peer" ? c.severity_peer : c.severity_flat * 1.6;
                const flag = view === "peer" ? c.flag_peer : c.flag_flat;
                const bin = binFor(sev, flag, view === "peer" ? c.status : "tested");
                const isSel = selected === s.store_id && selectedKpi === k.key;
                const valTxt = isInsuff
                  ? (compact ? "n/a" : "Low n")
                  : compact
                    ? (k.unit === "₹" ? `₹${Math.round(c.value / 1000)}k` : Math.round(c.value * 10) / 10)
                    : (k.unit === "₹" ? `₹${(c.value / 1000).toFixed(0)}k` : fmtKpi(k, c.value));
                return (
                  <button
                    key={k.key}
                    type="button"
                    className={`hm-c ${flag ? "flag" : ""} ${isInsuff ? "insuff" : ""} ${isSel ? "sel" : ""}`}
                    style={{
                      background: bin.color,
                      color: bin.ink,
                      borderColor: isSel ? "#1E3B38" : (bin.key === "normal" || bin.key === "better" ? bin.border : "transparent"),
                    }}
                    onClick={() => onPick && onPick(s.store_id, k.key)}
                    title={
                      isInsuff
                        ? `Store ${s.store_id} · ${k.label}: Insufficient data (${c.insufficient_note})`
                        : `Store ${s.store_id} · ${k.label}: ${fmtKpi(k, c.value)} (${view === "peer" ? `peer median ${fmtKpi(k, c.peer_median)}, BH q=${c.q_peer?.toFixed(3)}` : `group average ${fmtKpi(k, c.group_mean)}`}) — ${bin.label}`
                    }
                  >
                    {valTxt}
                  </button>
                );
              })}
            </React.Fragment>
          );
        })}
      </div>
      <div className="legend" aria-label="Colour scale">
        {SCALE.map((s) => (
          <span key={s.key}>
            <i style={{
              background: s.color,
              border: s.hatched ? "1.5px dashed #7D9893" : (s.key === "better" || s.key === "normal" ? `1px solid ${s.border}` : undefined),
              boxShadow: s.key === "much-worse" ? "inset 0 0 0 2px #FFFFFF, 0 0 0 2px #3E55C8" : undefined,
            }} />
            {s.label}
          </span>
        ))}
        <em>
          {view === "peer"
            ? `Same-tier peers · BH FDR q < 0.10 across ${b.multiple_testing?.tested_cells || 119} tested cells (${b.multiple_testing?.insufficient_data_cells || 1} hatched insufficient data)`
            : `Flat group average (unadjusted — ${b.multiple_testing?.expected_chance_flags_unadjusted || 5.4} chance false flags expected)`}
        </em>
      </div>
    </div>
  );
}

export default function Stores({ data, done, markDone, focusStore, setFocusStore }) {
  const b = data.benchmark;
  const [view, setView] = useState("peer");
  const [pick, setPick] = useState({ store: focusStore || 4, kpi: "close_rate" });
  const store = data.stores.find((s) => s.store_id === pick.store) || data.stores[0];
  const rc = b.root_causes.filter((r) => r.store_id === pick.store);
  const kpi = b.kpis.find((k) => k.key === pick.kpi) || b.kpis[0];
  const c = b.cells.find((x) => x.store_id === pick.store && x.kpi === pick.kpi);
  const storeInsuff = b.insufficient_data_cells?.filter((x) => x.store_id === pick.store) || [];
  const sv = b.store_volumes?.[pick.store];

  const onPick = (sid, k) => {
    setPick({ store: sid, kpi: k || pick.kpi });
    setFocusStore(sid);
  };

  const trend = useMemo(() => {
    const months = [...new Set(b.close_rate_trend.map((r) => r.month))];
    const tier = store.tier;
    const ids = data.stores.filter((s) => s.tier === tier).map((s) => s.store_id);
    const idx = (m) => months.indexOf(m);
    const series = ids.filter((id) => id !== pick.store).map((id) => ({
      name: `Store ${id}`, color: "#B8C6C3", width: 1.8, dim: true,
      points: b.close_rate_trend.filter((r) => r.store_id === id).map((r) => ({ x: idx(r.month), y: r.value })),
    }));
    const med = months.map((m, i) => {
      const v = b.close_rate_trend.filter((r) => r.month === m && ids.includes(r.store_id) && r.store_id !== pick.store).map((r) => r.value).sort((a, z) => a - z);
      return { x: i, y: v[Math.floor(v.length / 2)] };
    });
    series.push({ name: `${tier} peer median`, color: "#00C4B4", width: 3.5, points: med, label: "Peer median" });
    series.push({
      name: `Store ${pick.store}`, color: "#3E55C8", width: 5, label: `Store ${pick.store}`,
      points: b.close_rate_trend.filter((r) => r.store_id === pick.store).map((r) => ({ x: idx(r.month), y: r.value })),
    });
    return { months, series };
  }, [b, pick.store, store.tier, data.stores]);

  const mt = b.multiple_testing || {};
  const s4 = b.root_causes.find((r) => r.store_id === 4 && r.kpi === "close_rate");

  const headline = pick.store === 4 && s4
    ? <>Store 4 converts like peers in the showroom. <span className="hl-italic">It loses leads waiting {s4.evidence.store_response_min} min to call back ({s4.evidence.unlogged_pct}% unlogged).</span></>
    : rc.length
      ? <>{rc[0].title} <span className="hl-italic">{rc[0].headline}.</span></>
      : storeInsuff.length
        ? <>Store {pick.store} has insufficient survey volume to judge CSI. <span className="hl-italic">{storeInsuff[0].insufficient_note}</span></>
        : <>Store {pick.store} sits within its {store.tier} peer band. <span className="hl-italic">Tap Store 4, Store 9, or Store 12 to inspect flags and low-data states.</span></>;

  return (
    <>
      <section className="band head">
        <div className="page-pills">
          <span className="page-pill">Stores</span>
          <span className="page-subpill">Window {b.window.start} to {b.window.end} · 10 KPIs incl. Unlogged %</span>
        </div>
        <h1>{headline}</h1>
        <p className="lede">
          Peer spread uses 15 store-month observations shrunk with Empirical Bayes and native unit floors. Benjamini-Hochberg FDR (q &lt; 0.10) separates real outliers from ~{mt.expected_chance_flags_unadjusted} chance flags.
        </p>
      </section>

      <section className="band split">
        <div className="panel">
          <div className="panel-h">
            <h2>{view === "peer" ? `${mt.peer_flagged_cells} BH-confirmed outliers (plus ${mt.insufficient_data_cells} insufficient data)` : `${mt.flat_flagged_cells} flat group-average flags`}</h2>
            <div className="seg" role="tablist" aria-label="Comparison mode">
              <button type="button" className={view === "peer" ? "on" : ""} onClick={() => setView("peer")}>True peers (FDR)</button>
              <button type="button" className={view === "flat" ? "on" : ""} onClick={() => setView("flat")}>Group average</button>
            </div>
          </div>
          <Heatmap data={data} view={view} selected={pick.store} selectedKpi={pick.kpi} onPick={onPick} />
        </div>

        <div className="col">
          <div className="sel-card">
            <small>{store.city} · {store.tier} · {store.size} · Brand {store.brand}</small>
            <h2>Store {store.store_id} · {store.store_name}</h2>
            <div className="kv-val">
              {kpi.label}: {c.status === "insufficient_data" && view === "peer" ? "Insufficient data" : fmtKpi(kpi, c.value)}{" "}
              <small>
                ({view === "peer" ? `peer median ${fmtKpi(kpi, c.peer_median)}, floor ±${kpi.floor}` : `group mean ${fmtKpi(kpi, c.group_mean)}`})
              </small>
            </div>
            <p className="def">{kpi.definition}</p>
            {sv && (
              <details className="evidence-drawer">
                <summary>Store sample &amp; FDR evidence</summary>
                <div className="evidence-body">
                  <div>Window volumes: <b>{sv.enquiries}</b> leads ({sv.unlogged_response_pct}% unlogged) · <b>{sv.deals}</b> deals · <b>{sv.ros}</b> ROs · <b>{sv.surveys}</b> surveys ({sv.survey_response_pct}%)</div>
                  <div>Cell stats: z_peer = <b>{c.z_peer}</b> · q_FDR = <b>{c.q_peer?.toFixed(4)}</b> · persistence = <b>{c.persistence_months}/3</b> months</div>
                </div>
              </details>
            )}
          </div>

          {rc.length ? rc.map((r) => (
            <ActionCard key={r.id} card={r} done={done[r.id]} onDone={(id) => markDone(id)} />
          )) : storeInsuff.length ? (
            <div className="panel" style={{ borderColor: "#7D9893", background: "#F6FBFA" }}>
              <h2>Cannot judge Service CSI yet (Insufficient Data)</h2>
              <p className="prose">{storeInsuff[0].insufficient_note}</p>
              <p className="note">Pulse intentionally withholds performance judgement here rather than declaring &ldquo;healthy&rdquo;. Action: trigger automated SMS/WhatsApp survey prompts after bay closeout.</p>
            </div>
          ) : (
            <div className="panel quiet">
              <h2>Inside peer range across tested KPIs.</h2>
              <p className="prose">No KPI at Store {store.store_id} breaches BH FDR q &lt; 0.10 once peer tier, store-month dispersion, and sample size are accounted for.</p>
            </div>
          )}
        </div>
      </section>

      {rc.filter((r) => r.kpi === "lead_response_min" || r.kpi === "close_rate").map((r) => (
        <section className="band split" key={`tree${r.id}`}>
          <div className="panel">
            <h2>Where Store {r.store_id} loses buyers</h2>
            <p className="lede sm">Log-multiplicative funnel decomposition across mature 30-day enquiries:</p>
            {r.driver_tree.map((t) => (
              <Dumbbell
                key={t.step}
                label={t.step}
                note={`${t.share_of_gap}% of gap`}
                a={t.store}
                b={t.peer}
                aLabel={`Store ${r.store_id}`}
                bLabel="Peers"
                max={100}
                fmt={(v) => `${v.toFixed(0)}%`}
              />
            ))}
            <div className="dlegend">
              <span><i className="you" />Store {r.store_id}</span>
              <span><i className="peer" />Peers</span>
            </div>
            <p className="note">{r.evidence?.method}</p>
          </div>

          <div className="panel">
            <h2>Close rate, month by month</h2>
            <p className="lede sm">Store {r.store_id} persists below peers across mature months:</p>
            <LineChart
              series={trend.series}
              height={260}
              xFmt={(i) => { const m = trend.months[i]; return m ? new Date(m + "-01T00:00:00").toLocaleDateString("en-IN", { month: "short" }) : ""; }}
              yFmt={(v) => `${v.toFixed(0)}%`}
              note="Mature 30-day close rate trend"
            />
          </div>
        </section>
      ))}
    </>
  );
}
