import React, { useMemo, useState } from "react";
import { ActionCard } from "../App.jsx";
import { Dumbbell, LineChart } from "../charts.jsx";
import { SCALE, binFor, fmtKpi, inr } from "../util.js";

const SHORT = {
  lead_response_min: "Lead reply", appointment_rate: "Appt rate", show_rate: "Show rate", close_rate: "Close rate",
  sales_csi: "Sales CSI", service_csi: "Service CSI", promise_miss_rate: "Late cars", fni_attach: "F&I attach",
  front_gross_per_unit: "Gross/unit",
};

/** Weather-chart field: stores × KPIs, coloured by distance from true peers. */
export function Heatmap({ data, view = "peer", selected, onPick, compact }) {
  const b = data.benchmark;
  const stores = data.stores;
  const cell = useMemo(() => {
    const m = {};
    b.cells.forEach((c) => { m[`${c.store_id}|${c.kpi}`] = c; });
    return m;
  }, [b]);
  const kpis = compact ? b.kpis.filter((k) => !["show_rate", "sales_csi", "front_gross_per_unit"].includes(k.key)) : b.kpis;
  let lastTier = null;
  return (
    <div className="hm-wrap">
      <div className="hm" style={{ gridTemplateColumns: `minmax(118px,1.3fr) repeat(${kpis.length}, minmax(0,1fr))` }}>
        <div className="hm-h" />
        {kpis.map((k) => <div key={k.key} className="hm-h" title={k.definition}>{SHORT[k.key]}</div>)}
        {stores.map((s) => {
          const sep = s.tier !== lastTier;
          lastTier = s.tier;
          return (
            <React.Fragment key={s.store_id}>
              {sep && <div className="hm-tier" style={{ gridColumn: `1 / span ${kpis.length + 1}` }}>{s.tier} peers</div>}
              <div className={`hm-s ${selected === s.store_id ? "on" : ""}`}>
                <b>Store {s.store_id}</b><span>{s.store_name}</span>
              </div>
              {kpis.map((k) => {
                const c = cell[`${s.store_id}|${k.key}`];
                const sev = view === "peer" ? c.severity_peer : c.severity_flat * 1.6;
                const flag = view === "peer" ? c.flag_peer : c.flag_flat;
                const bin = binFor(sev, flag);
                return (
                  <button key={k.key} type="button" className={`hm-c ${flag ? "flag" : ""}`}
                    style={{ background: bin.color, color: bin.ink }}
                    onClick={() => onPick && onPick(s.store_id, k.key)}
                    title={`Store ${s.store_id} · ${k.label}: ${fmtKpi(k, c.value)} (${view === "peer" ? `peer median ${fmtKpi(k, c.peer_median)}` : `group average ${fmtKpi(k, c.group_mean)}`})`}>
                    {compact ? "" : k.unit === "₹" ? `₹${(c.value / 1000).toFixed(1)}k` : fmtKpi(k, c.value)}
                  </button>
                );
              })}
            </React.Fragment>
          );
        })}
      </div>
      <div className="legend" aria-label="Colour scale">
        {SCALE.map((s) => <span key={s.key}><i style={{ background: s.color }} />{s.label}</span>)}
        <em>{view === "peer" ? "vs stores of the same tier (median, noise-adjusted)" : "vs the group average (flat view)"}</em>
      </div>
    </div>
  );
}

export default function Stores({ data, done, markDone, focusStore, setFocusStore }) {
  const b = data.benchmark;
  const [view, setView] = useState("peer");
  const [pick, setPick] = useState({ store: focusStore, kpi: "close_rate" });
  const store = data.stores.find((s) => s.store_id === pick.store);
  const rc = b.root_causes.filter((r) => r.store_id === pick.store);
  const kpi = b.kpis.find((k) => k.key === pick.kpi);
  const c = b.cells.find((x) => x.store_id === pick.store && x.kpi === pick.kpi);
  const ff = b.flat_view_false_flags;

  const onPick = (sid, k) => { setPick({ store: sid, kpi: k }); setFocusStore(sid); };

  const trend = useMemo(() => {
    const months = [...new Set(b.close_rate_trend.map((r) => r.month))];
    const tier = store.tier;
    const ids = data.stores.filter((s) => s.tier === tier).map((s) => s.store_id);
    const idx = (m) => months.indexOf(m);
    const series = ids.filter((id) => id !== pick.store).map((id) => ({
      name: `Store ${id}`, color: "#55618f", width: 1.2, dim: true,
      points: b.close_rate_trend.filter((r) => r.store_id === id).map((r) => ({ x: idx(r.month), y: r.value })),
    }));
    const med = months.map((m, i) => {
      const v = b.close_rate_trend.filter((r) => r.month === m && ids.includes(r.store_id) && r.store_id !== pick.store).map((r) => r.value).sort((a, z) => a - z);
      return { x: i, y: v[Math.floor(v.length / 2)] };
    });
    series.push({ name: `${tier} peer median`, color: "#4fc1c6", width: 2.5, points: med, label: "Peer median" });
    series.push({ name: `Store ${pick.store}`, color: "#f7e463", width: 3, label: `Store ${pick.store}`,
      points: b.close_rate_trend.filter((r) => r.store_id === pick.store).map((r) => ({ x: idx(r.month), y: r.value })) });
    return { months, series };
  }, [b, pick.store, store.tier, data.stores]);

  const flagsPeer = b.cells.filter((x) => x.flag_peer).length;
  const flagsFlat = b.cells.filter((x) => x.flag_flat).length;

  return (
    <>
      <section className="band head">
        <h1>Store 4 converts like its peers once buyers walk in. It loses them before that, waiting {b.root_causes[0]?.evidence.store_response_min} minutes to call back.</h1>
        <p className="lede">Nine governed KPIs, one definition each, compared like with like: metro showrooms against metro showrooms, town showrooms against town showrooms. Click any cell for its root cause. Window {b.window.start} to {b.window.end}.</p>
      </section>
      <section className="band split">
        <div className="panel">
          <div className="panel-h">
            <h2>{view === "peer" ? `${flagsPeer} real outliers` : `${flagsFlat} cells look bad against the group average`}</h2>
            <div className="seg" role="tablist">
              <button type="button" className={view === "peer" ? "on" : ""} onClick={() => setView("peer")}>True peers</button>
              <button type="button" className={view === "flat" ? "on" : ""} onClick={() => setView("flat")}>Group average</button>
            </div>
          </div>
          <Heatmap data={data} view={view} selected={pick.store} onPick={onPick} />
          {view === "flat" && (
            <p className="note">The flat view flags town stores for being town stores. {ff.map((f) => `Store ${f.store_id}'s close rate (${f.value.toFixed(1)}%) is below the group's ${f.group_mean.toFixed(1)}% but close to its Tier-2/3 peers' ${f.peer_median.toFixed(1)}%.`).join(" ")} It also misses how far Store 4 really is from stores like it.</p>
          )}
        </div>
        <div className="col">
          <div className="panel sel">
            <small>{store.city} · {store.tier} · {store.size}</small>
            <h2>Store {store.store_id} · {store.store_name}</h2>
            <p className="kv"><span>{kpi.label}</span><b>{fmtKpi(kpi, c.value)}</b><span>peer median {fmtKpi(kpi, c.peer_median)}</span></p>
            <p className="def">{kpi.definition}</p>
          </div>
          {rc.length ? rc.map((r) => (
            <ActionCard key={r.id} card={r} done={done[r.id]} onDone={(id) => markDone(id)} />
          )) : (
            <div className="panel quiet">
              <h3>Nothing to fix here</h3>
              <p>No KPI at Store {store.store_id} is outside the range of its {store.tier} peers once sample size is accounted for.</p>
            </div>
          )}
        </div>
      </section>
      {rc.filter((r) => r.kpi === "close_rate").map((r) => (
        <section className="band split" key={`tree${r.id}`}>
          <div className="panel">
            <h2>Driver tree: where the close-rate gap sits</h2>
            <p className="lede sm">Close rate = appointment rate × show rate × close after visit. The log-gap splits cleanly across the three.</p>
            {r.driver_tree.map((t) => (
              <Dumbbell key={t.step} label={t.step} note={`${t.share_of_gap}% of the gap`} a={t.store} b={t.peer}
                aLabel={`Store ${r.store_id}`} bLabel="Peers" max={100} fmt={(v) => `${v.toFixed(0)}%`} />
            ))}
            <div className="dlegend"><span><i className="you" />Store {r.store_id}</span><span><i className="peer" />Peer median</span></div>
            <p className="note">Response-time model fitted on {data.benchmark.store_volumes ? Object.values(data.benchmark.store_volumes).reduce((a, v) => a + v.enquiries, 0).toLocaleString("en-IN") : ""} enquiries this quarter (logistic, coefficient {r.evidence.coef_log_response} per log-minute): appointment odds fall steadily the longer a lead waits.</p>
          </div>
          <div className="panel">
            <h2>Close rate, last 12 months</h2>
            <LineChart series={trend.series} height={280}
              xFmt={(i) => { const m = trend.months[i]; return m ? new Date(m + "-01T00:00:00").toLocaleDateString("en-IN", { month: "short" }) : ""; }}
              yFmt={(v) => `${v.toFixed(0)}%`} note="Close rate by month, selected store vs its peers" />
            <p className="note">Grey lines are the other {store.tier} stores. The gap is steady all year, so it is a process, not a bad month.</p>
          </div>
        </section>
      ))}
    </>
  );
}
