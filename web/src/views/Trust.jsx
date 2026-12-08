import React from "react";
import { Bar } from "../charts.jsx";
import { pct } from "../util.js";

export default function Trust({ data }) {
  const tr = data.trust;
  const m = data.meta;
  const sv = tr?.seed_validation;
  const power = sv?.power_curve_store9_size || [];
  const surveyEntries = Object.entries(tr?.survey_response_by_store || {}).map(([sid, val]) => ({
    sid: Number(sid),
    store: data.stores.find((s) => s.store_id === Number(sid))?.label || `Store ${sid}`,
    val: Number(val),
  }));

  return (
    <>
      <section className="band head">
        <div className="page-pills">
          <span className="page-pill">Trust &amp; Governance</span>
          <span className="page-subpill">Run {m.run_id?.slice(0, 8)} · Data SHA {m.dataset_sha256?.slice(0, 10)}</span>
        </div>
        <h1>
          Honest 20-seed rates, measured power curves, and null calibration{" "}
          <span className="hl-italic">— reporting exactly where stats catch issues and where small samples sit on the power cliff.</span>
        </h1>
        <p className="lede">{tr.auth_disclosure}</p>
      </section>

      <section className="band">
        <div className="trust-grid">
          <div className="trust-stat">
            <small>Snapshot &amp; Run Provenance</small>
            <b>{m.as_of}</b>
            <span>Generated {new Date(m.generated_at).toLocaleString("en-IN")} · git {m.git_sha}</span>
          </div>
          <div className="trust-stat">
            <small>Dataset Scale (Unified C)</small>
            <b>{tr.row_counts.lead?.toLocaleString("en-IN")} leads</b>
            <span>{tr.row_counts.customer?.toLocaleString("en-IN")} customers · {tr.row_counts.repair_order?.toLocaleString("en-IN")} ROs · {tr.row_counts.used_listing?.toLocaleString("en-IN")} listings</span>
          </div>
          <div className="trust-stat">
            <small>Unlogged Lead Replies</small>
            <b>{tr.null_rates.lead_first_response_missing_pct}%</b>
            <span>Tracked as KPI #10 + counterfactual sensitivity bounds</span>
          </div>
          <div className="trust-stat">
            <small>Unsold Used Stock Censored</small>
            <b>{tr.null_rates.used_listings_unsold_censored_pct}%</b>
            <span>Retained in XGBoost survival:aft (50% PI coverage verified)</span>
          </div>
        </div>
      </section>

      <section className="band split">
        <div className="panel">
          <h2>Model performance vs baselines</h2>
          <div className="table-wrap">
            <table className="dt">
              <thead>
                <tr>
                  <th>Module &amp; Metric</th>
                  <th>Model</th>
                  <th>Baseline</th>
                  <th>Notes</th>
                </tr>
              </thead>
              <tbody>
                {tr.model_baselines.map((mb) => (
                  <tr key={mb.module}>
                    <td>
                      <b>{mb.module}</b>
                      <div><small>{mb.metric}</small></div>
                    </td>
                    <td><b>{mb.model_value}</b></td>
                    <td>{mb.baseline}</td>
                    <td><small style={{ color: "#0F766E", fontWeight: 500 }}>{mb.extra}</small></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        <div className="panel">
          <h2>Service survey response rate by store</h2>
          <p className="lede sm">Stores below 25% capture move into hatched Insufficient Data rather than claiming &ldquo;healthy&rdquo;.</p>
          {surveyEntries.map((s) => (
            <Bar
              key={s.sid}
              label={s.store}
              value={s.val}
              max={100}
              fmt={(v) => pct(v, 0)}
              tone={s.val < 25 ? "bad" : "good"}
            />
          ))}
        </div>
      </section>

      <section className="band split">
        <div className="panel">
          <h2>20-Seed Detection Rates &amp; Null Calibration</h2>
          {sv ? (
            <>
              <p className="lede sm">
                Empirical rates across <b>{sv.n_seeds} independent seeds</b> ({sv.seeds[0]}–{sv.seeds[1]}) plus <b>1 clean Null Dataset</b>:
              </p>
              <div className="duo">
                <div className="pos">
                  <b>{sv.null_dataset.benchmark_false_flags} / 120</b>
                  <span>Benchmark false flags on clean Null Dataset (vs {sv.null_dataset.expected_unadjusted_chance_flags} chance flags unadjusted)</span>
                </div>
                <div className="pos">
                  <b>{sv.null_dataset.fni_conduct_false_flags} / 28</b>
                  <span>F&amp;I Conduct false flags on Null Dataset (avg unplanted across 20 seeds: {sv.avg_unplanted_fni_flags_per_seed})</span>
                </div>
              </div>
              <ul className="checks">
                {Object.entries(sv.detection_rates_pct).map(([k, rate]) => (
                  <li key={k} className={rate >= 70 ? "ok" : "bad"}>
                    <b>{rate.toFixed(0)}%</b>
                    <span>{k.replace(/_/g, " ")} ({sv.n_seeds} seeds)</span>
                  </li>
                ))}
              </ul>
            </>
          ) : (
            <p className="note-box">Run <code>python pipeline/validate_seeds.py</code> to compute 20-seed robustness telemetry.</p>
          )}
        </div>

        <div className="col">
          <div className="panel">
            <h2>Statistical Power Curve (Small Store, N = 55 ROs)</h2>
            <p className="lede sm">Probability BH FDR (q &lt; 0.05) catches a promise-miss shift above 10% baseline on N = 55 quarterly ROs</p>
            {power.map((pw) => (
              <Bar
                key={pw.gap_pct_pts}
                label={`+${pw.gap_pct_pts} pct-pt miss gap (${10 + pw.gap_pct_pts}% vs 10%)`}
                sub={`With persistence (q<0.25 & ≥2 mo): ${pw.detection_fdr_or_persist_pct}%`}
                value={pw.detection_bh_q05_pct}
                max={100}
                fmt={(v) => `${v.toFixed(0)}%`}
                tone={pw.detection_bh_q05_pct >= 60 ? "good" : "peer"}
              />
            ))}
            <p className="note">Low detection on modest +10 pt shifts at small stores is a sample-size power limit under FDR—not silent failure.</p>
          </div>

          <div className="panel">
            <h2>9 SQL Anti-Leakage Checks</h2>
            <ul className="checks">
              {tr.sql_anti_leakage_checks.map((c) => (
                <li key={c.name} className={c.ok ? "ok" : "bad"}>
                  <b>{c.ok ? "✓" : "✗"}</b>
                  <span>{c.name} ({c.violations})</span>
                </li>
              ))}
            </ul>
          </div>
        </div>
      </section>
    </>
  );
}
