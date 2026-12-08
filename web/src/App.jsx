import React, { useEffect, useMemo, useState } from "react";
import { inr, loadDone, makePredictor, saveDone, sendFeedback, transitionCard } from "./util.js";
import Today from "./views/Today.jsx";
import Stores from "./views/Stores.jsx";
import Customers from "./views/Customers.jsx";
import Cars from "./views/Cars.jsx";
import Fni from "./views/Fni.jsx";
import Value from "./views/Value.jsx";
import Trust from "./views/Trust.jsx";

const VIEWS = [
  { id: "today", label: "Today" },
  { id: "stores", label: "Stores" },
  { id: "customers", label: "Customers" },
  { id: "cars", label: "Used cars" },
  { id: "fni", label: "F&I" },
  { id: "value", label: "Value" },
  { id: "trust", label: "Trust" },
];

export const QUESTIONS = [
  { q: "Who should we call this week?", view: "customers" },
  { q: "Why is Store 4 below its peers?", view: "stores", store: 4 },
  { q: "Which cars need attention today?", view: "cars" },
  { q: "Which advisors need a review?", view: "fni" },
];

// G32: Strict matching — off-script queries never half-match a wrong module
function route(q) {
  const s = q.toLowerCase().trim();
  const store = s.match(/store\s*(\d+)/);
  if (/\b(advisor|f&i|fni|disclosure|mis.?sell|conduct review)\b/.test(s)) return { view: "fni", label: "F&I" };
  if (/\b(used cars?|ageing|aging|on the lot|days.to.sell|need attention today)\b/.test(s)) return { view: "cars", label: "Used cars" };
  if (/\b(who should we call|call list|win.?back|churn|persuadable|service due)\b/.test(s)) return { view: "customers", label: "Customers" };
  if (store || /\b(why is store|peer|benchmark|promise miss)\b/.test(s)) {
    return { view: "stores", label: "Stores", store: store ? Number(store[1]) : 4 };
  }
  if (/\b(value|roi|proof tier)\b/.test(s)) return { view: "value", label: "Value" };
  if (/\b(trust|data quality|leakage|seed|baseline)\b/.test(s)) return { view: "trust", label: "Trust" };
  return null;
}

function tierBadgeClass(tier) {
  if (tier === "Proven (holdout)") return "proven";
  if (tier === "Lift: Proven · ₹: Estimate") return "proven";
  if (tier === "Exposure") return "exposure";
  return "estimate";
}

/** G29: Clean 4-line manager card + collapsed Evidence & math drawer. */
export function ActionCard({ card, done, onDone, compact }) {
  const tier = card.proof_tier || (card.rupees ? "Estimate" : "Exposure");
  const ev = card.evidence_summary || card.evidence || {};
  return (
    <article className={`acard ${done ? "is-done" : ""}`}>
      <header>
        <div>
          <span className={`proof-pill ${tierBadgeClass(tier)}`}>{tier}</span>
          {card.stage && card.stage !== "new" && (
            <span className="badge" style={{ marginLeft: 6 }}>{card.stage}</span>
          )}
          <h3 style={{ marginTop: 6 }}>{card.title}</h3>
        </div>
        {card.rupee_label || card.rupees ? (
          <div className="rupee-box">
            <small>{card.rupee_unit || "Impact"}</small>
            <span className="rupee">{card.rupee_label || inr(card.rupees)}</span>
          </div>
        ) : null}
      </header>

      {/* Line 1: What's wrong */}
      {card.headline && <p className="ahead">{card.headline}</p>}
      {/* Line 2: Why (concise plain English) */}
      {(card.why || (card.reasons && card.reasons[0])) && (
        <p className="prose" style={{ margin: "6px 0" }}>{card.why || card.reasons[0]}</p>
      )}
      {card.what_if && <p className="whatif"><b>Expected move:</b> {card.what_if}</p>}

      {/* Line 3 & 4: Who acts + action button */}
      {!compact && (card.action || card.text) && (
        <footer>
          <div>
            <small>Next move · {card.owner}</small>
            <p>{card.action || card.text}</p>
          </div>
          <button type="button" className={done ? "btn lg ghost" : "btn lg"} onClick={() => onDone && onDone(card.id || card.ref)}>
            {done ? "Sent ✓ · tap to undo" : "Send to T1"}
          </button>
        </footer>
      )}

      {/* Collapsed Evidence Drawer (statistics hidden unless expanded) */}
      <details className="evidence-drawer">
        <summary>Evidence &amp; math</summary>
        <div className="evidence-body">
          {card.reasons && card.reasons.map((r) => <div key={r}>• {r}</div>)}
          {card.raw_note && <div>• {card.raw_note}</div>}
          {Object.keys(ev).length > 0 && (
            <div style={{ fontFamily: "monospace", fontSize: 12 }}>
              {Object.entries(ev).map(([k, v]) => `${k}: ${v}`).join(" · ")}
            </div>
          )}
        </div>
      </details>
    </article>
  );
}

export default function App() {
  const [data, setData] = useState(null);
  const [model, setModel] = useState(null);
  const [err, setErr] = useState(null);
  const [view, setView] = useState(() => {
    const h = (location.hash || "").slice(1);
    return VIEWS.some((v) => v.id === h) ? h : "today";
  });
  const [focusStore, setFocusStore] = useState(4);
  const [ask, setAsk] = useState("");
  const [askHit, setAskHit] = useState(null);
  const [askHint, setAskHint] = useState(false);
  const [done, setDone] = useState(loadDone);
  const [eventMap, setEventMap] = useState({});
  const [toast, setToast] = useState(null);

  useEffect(() => {
    (async () => {
      try {
        const [p, m] = await Promise.all([fetch("/pulse.json"), fetch("/dts_model.json")]);
        if (!p.ok || !m.ok) throw new Error("data files missing");
        setData(await p.json());
        setModel(await m.json());
      } catch (e) { setErr(String(e)); }
    })();
    const onHash = () => {
      const h = (location.hash || "").slice(1);
      if (VIEWS.some((v) => v.id === h)) setView(h);
    };
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);

  const predict = useMemo(() => (model ? makePredictor(model) : null), [model]);

  const go = (v, store) => {
    if (store) setFocusStore(store);
    setView(v);
    setAskHit(null);
    setAskHint(false);
    if (location.hash !== `#${v}`) history.replaceState(null, "", `#${v}`);
    window.scrollTo({ top: 0, behavior: "smooth" });
  };

  const markDone = async (id, outcome = "sent_to_t1", customUndoMsg) => {
    const wasDone = !!done[id];
    const next = { ...done, [id]: !wasDone };
    setDone(next);
    saveDone(next);
    if (wasDone) {
      await sendFeedback(id, "undone", eventMap[id] || null);
      await transitionCard(id, "new");
      setToast(customUndoMsg || "Undone. Card reverted cleanly.");
    } else {
      const r = await sendFeedback(id, outcome);
      if (r.event_id) setEventMap((prev) => ({ ...prev, [id]: r.event_id }));
      await transitionCard(id, outcome === "done" ? "done" : "sent");
      setToast(r.where === "api" ? "Logged with UUID & updated T1 card lifecycle." : "Logged on this device (static preview).");
    }
    setTimeout(() => setToast(null), 3200);
  };

  const submitAsk = (q) => {
    const r = route(q);
    if (!r) {
      setAskHit(null);
      setAskHint(true);
      return;
    }
    setAskHit(r);
    setAskHint(false);
  };

  if (err) return <p className="boot">Couldn&rsquo;t load artifacts ({err}). Run <code>.venv/bin/python pipeline/run_all.py</code>.</p>;
  if (!data || !predict) return <p className="boot">ARC Pulse · loading latest validated batch…</p>;

  const props = { data, model, predict, go, done, markDone, focusStore, setFocusStore };
  const showChips = view === "today" || askHint;

  return (
    <div className="app">
      <header className="top">
        <button type="button" className="brand" onClick={() => go("today")}>
          <span className="brand-mark" aria-hidden="true">
            <span className="brand-pill" />
            <span className="brand-dot" />
          </span>
          <span>
            <b>ARC Pulse</b>
            <small>beside Tekion ARC · as of {new Date(data.meta.as_of + "T00:00:00").toLocaleDateString("en-IN", { day: "numeric", month: "short", year: "numeric" })} · run {data.meta.run_id?.slice(0, 8)}</small>
          </span>
        </button>
        <span className="status-pill">Dataset C · {data.stores.length} stores · audited</span>
      </header>

      <section className="ask-wrap" aria-label="Ask Pulse">
        <label htmlFor="ask-input" className="ask-label">Ask Pulse</label>
        <form className="ask" onSubmit={(e) => { e.preventDefault(); submitAsk(ask); }}>
          <input id="ask-input" value={ask} onChange={(e) => setAsk(e.target.value)} placeholder="Ask one of the four operational questions below…" />
          <button className="btn" type="submit">Ask</button>
        </form>
        <div aria-live="polite">
          {askHit && (
            <div className="ask-hit">
              <span>Routing to <b>{askHit.label}</b>:</span>
              <button type="button" className="btn sm" onClick={() => go(askHit.view, askHit.store)}>Open {askHit.label}</button>
            </div>
          )}
          {askHint && (
            <div className="ask-hint">
              I can answer these four operational questions reliably — tap one below to jump straight there.
            </div>
          )}
        </div>
      </section>

      <nav className="nav" aria-label="Screens">
        {VIEWS.map((v) => (
          <button key={v.id} type="button" className={view === v.id ? "on" : ""} aria-current={view === v.id ? "page" : undefined} onClick={() => go(v.id)}>
            {v.label}
          </button>
        ))}
      </nav>

      {showChips && (
        <div className="chips" role="list">
          <span className="chips-label">Four operational questions:</span>
          {QUESTIONS.map((x) => (
            <button key={x.q} type="button" role="listitem" className="chip" onClick={() => { setAsk(x.q); go(x.view, x.store); }}>“{x.q}”</button>
          ))}
        </div>
      )}

      <main>
        {view === "today" && <Today {...props} />}
        {view === "stores" && <Stores {...props} />}
        {view === "customers" && <Customers {...props} />}
        {view === "cars" && <Cars {...props} />}
        {view === "fni" && <Fni {...props} />}
        {view === "value" && <Value {...props} />}
        {view === "trust" && <Trust {...props} />}
      </main>

      <footer className="foot">
        ARC Pulse · Run {data.meta.run_id?.slice(0, 8)} · Dataset SHA {data.meta.dataset_sha256?.slice(0, 10)}.
        Read-only against DMS; proof tiers separated across flows, one-time lot, and risk exposure.
      </footer>
      {toast && <div className="toast" role="status">{toast}</div>}
    </div>
  );
}

export { inr };
