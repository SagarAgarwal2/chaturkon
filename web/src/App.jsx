import React, { useEffect, useMemo, useRef, useState } from "react";
import { inr, loadDone, loadEvents, makePredictor, saveDone, saveEvents, sendFeedback, transitionCard } from "./util.js";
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
  { q: "Who should we call this week?", view: "customers", tag: "Customers" },
  { q: "Why is Store 4 below its peers?", view: "stores", store: 4, tag: "Stores" },
  { q: "Which cars need attention today?", view: "cars", tag: "Used cars" },
  { q: "Which advisors need a review?", view: "fni", tag: "F&I" },
];

function parseHash() {
  const raw = (location.hash || "").slice(1);
  const [viewPart, queryPart] = raw.split("?");
  const view = VIEWS.some((v) => v.id === viewPart) ? viewPart : "today";
  const params = new URLSearchParams(queryPart || "");
  const storeParam = Number(params.get("store"));
  return { view, store: Number.isFinite(storeParam) && storeParam > 0 ? storeParam : null };
}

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

export function tierBadgeClass(tier) {
  if (tier === "Proven (holdout)" || tier === "Lift: Proven · ₹: Estimate") return "proven";
  if (tier === "Exposure") return "exposure";
  return "estimate";
}

export function ActionCard({ card, done, onDone, compact }) {
  const tier = card.proof_tier || (card.rupees ? "Estimate" : "Exposure");
  const tierCls = tierBadgeClass(tier);
  const ev = card.evidence_summary || card.evidence || {};
  return (
    <article className={`acard tier-${tierCls} ${done ? "is-done" : ""}`}>
      <header>
        <div>
          <div style={{ display: "flex", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
            <span className={`proof-pill ${tierCls}`}>{tier}</span>
            {card.stage && card.stage !== "new" && <span className="badge">{card.stage}</span>}
          </div>
          <h3>{card.title}</h3>
        </div>
        {card.rupee_label || card.rupees ? (
          <div className="rupee-box">
            <small>{card.rupee_unit || "Impact"}</small>
            <span className="rupee">{card.rupee_label || inr(card.rupees)}</span>
          </div>
        ) : null}
      </header>

      {card.headline && <p className="ahead">{card.headline}</p>}
      {(card.why || (card.reasons && card.reasons[0])) && (
        <p className="prose">{card.why || card.reasons[0]}</p>
      )}
      {card.what_if && <p className="whatif"><b>Expected move:</b> {card.what_if}</p>}

      {!compact && (card.action || card.text) && (
        <footer>
          <div style={{ flex: "1 1 220px" }}>
            <small>Next move · {card.owner}</small>
            <p>{card.action || card.text}</p>
          </div>
          <button
            type="button"
            className={done ? "btn sm dark-done" : "btn sm"}
            onClick={() => onDone && onDone(card.id || card.ref)}
          >
            {done ? "Sent ✓ · Undo" : "Send to T1"}
          </button>
        </footer>
      )}

      <details className="evidence-drawer">
        <summary>Evidence &amp; math</summary>
        <div className="evidence-body">
          {card.reasons && card.reasons.map((r) => <div key={r}>• {r}</div>)}
          {card.raw_note && <div>• {card.raw_note}</div>}
          {Object.keys(ev).length > 0 && (
            <div style={{ fontFamily: "monospace", fontSize: 11.5 }}>
              {Object.entries(ev).map(([k, v]) => `${k}: ${v}`).join(" · ")}
            </div>
          )}
        </div>
      </details>
    </article>
  );
}

export default function App() {
  const initial = parseHash();
  const [data, setData] = useState(null);
  const [model, setModel] = useState(null);
  const [err, setErr] = useState(null);
  const [view, setView] = useState(initial.view);
  const [focusStore, setFocusStore] = useState(initial.store || 4);
  const [ask, setAsk] = useState("");
  const [askOpen, setAskOpen] = useState(false);
  const [askMiss, setAskMiss] = useState(false);
  const [done, setDone] = useState(loadDone);
  const [eventMap, setEventMap] = useState(loadEvents);
  const [toast, setToast] = useState(null);
  const [refreshing, setRefreshing] = useState(false);
  const toastTimer = useRef(null);
  const askRef = useRef(null);

  const loadArtifacts = async () => {
    const [p, m] = await Promise.all([fetch("/pulse.json"), fetch("/dts_model.json")]);
    if (!p.ok || !m.ok) throw new Error("data files missing");
    setData(await p.json());
    setModel(await m.json());
  };

  useEffect(() => {
    loadArtifacts().catch((e) => setErr(String(e)));
    const onHash = () => {
      const parsed = parseHash();
      setView(parsed.view);
      if (parsed.store) setFocusStore(parsed.store);
    };
    const onDocClick = (e) => {
      if (askRef.current && !askRef.current.contains(e.target)) {
        setAskOpen(false);
      }
    };
    window.addEventListener("hashchange", onHash);
    document.addEventListener("mousedown", onDocClick);
    return () => {
      window.removeEventListener("hashchange", onHash);
      document.removeEventListener("mousedown", onDocClick);
      if (toastTimer.current) clearTimeout(toastTimer.current);
    };
  }, []);

  const showToast = (msg) => {
    setToast(msg);
    if (toastTimer.current) clearTimeout(toastTimer.current);
    toastTimer.current = setTimeout(() => setToast(null), 3200);
  };

  const predict = useMemo(() => (model ? makePredictor(model) : null), [model]);

  const go = (v, store) => {
    const nextStore = store || focusStore;
    if (store) setFocusStore(store);
    setView(v);
    setAskOpen(false);
    setAskMiss(false);
    const nextHash = v === "stores" && nextStore ? `#${v}?store=${nextStore}` : `#${v}`;
    if (location.hash !== nextHash) history.replaceState(null, "", nextHash);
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
      showToast(customUndoMsg || "Undone. Card reverted cleanly.");
    } else {
      const r = await sendFeedback(id, outcome);
      if (r.event_id) {
        const nextEv = { ...eventMap, [id]: r.event_id };
        setEventMap(nextEv);
        saveEvents(nextEv);
      }
      await transitionCard(id, outcome === "done" ? "done" : "sent");
      showToast(r.where === "api" ? "Logged with UUID & updated T1 card lifecycle." : "Logged locally (static preview).");
    }
  };

  const submitAsk = (q) => {
    const r = route(q);
    if (!r) {
      setAskMiss(true);
      setAskOpen(true);
      return;
    }
    setAskMiss(false);
    setAskOpen(false);
    go(r.view, r.store);
  };

  const handleRefresh = async () => {
    if (refreshing) return;
    setRefreshing(true);
    try {
      const res = await fetch("/api/refresh", { method: "POST", headers: { "X-Pulse-Role": "manager" } });
      if (!res.ok) throw new Error("API refresh unavailable");
      let active = true;
      while (active) {
        await new Promise((r) => setTimeout(r, 1200));
        const st = await fetch("/api/refresh/status").then((r) => r.json());
        active = !!st.running;
        if (!active && st.last_error) throw new Error(st.last_error);
      }
      await loadArtifacts();
      showToast("Batch refreshed and artifacts reloaded.");
    } catch (e) {
      showToast("Refresh requires live API server.");
    } finally {
      setRefreshing(false);
    }
  };

  if (err) {
    return <p className="boot">Couldn&rsquo;t load artifacts ({err}). Run <code>python pipeline/run_all.py</code>.</p>;
  }
  if (!data || !predict) {
    return <p className="boot">ARC Pulse · loading latest validated batch…</p>;
  }

  const props = { data, model, predict, go, done, markDone, focusStore, setFocusStore };
  const asOfText = new Date(data.meta.as_of + "T00:00:00").toLocaleDateString("en-IN", {
    day: "numeric",
    month: "short",
    year: "numeric",
  });

  return (
    <div className="shell">
      <header className="topbar">
        <div className="topbar-inner">
          <button type="button" className="brand" onClick={() => go("today")}>
            <span className="brand-mark" aria-hidden="true">AP</span>
            <span className="brand-text">
              <b>ARC Pulse</b>
              <small>beside Tekion ARC · {asOfText}</small>
            </span>
          </button>

          <nav className="nav" aria-label="Screens">
            {VIEWS.map((v) => (
              <button
                key={v.id}
                type="button"
                className={view === v.id ? "on" : ""}
                aria-current={view === v.id ? "page" : undefined}
                onClick={() => go(v.id)}
              >
                {v.label}
              </button>
            ))}
          </nav>

          <div className="top-tools">
            <div className="ask-box" ref={askRef}>
              <form
                className="ask-form"
                onSubmit={(e) => {
                  e.preventDefault();
                  submitAsk(ask);
                }}
              >
                <span className="ask-icon" aria-hidden="true">⌕</span>
                <input
                  id="ask-input"
                  value={ask}
                  onFocus={() => setAskOpen(true)}
                  onChange={(e) => {
                    setAsk(e.target.value);
                    setAskMiss(false);
                    setAskOpen(true);
                  }}
                  placeholder="Ask Pulse a question…"
                  aria-label="Ask Pulse"
                />
                <button className="ask-go" type="submit">Go</button>
              </form>
              {askOpen && (
                <div className="ask-dropdown" role="listbox" aria-label="Operational questions">
                  {askMiss && (
                    <div className="ask-drop-msg">
                      Only these four operational questions are routed reliably — pick one below:
                    </div>
                  )}
                  <div className="ask-drop-head">Operational shortcuts</div>
                  {QUESTIONS.map((x) => (
                    <button
                      key={x.q}
                      type="button"
                      className="ask-drop-item"
                      onClick={() => {
                        setAsk(x.q);
                        go(x.view, x.store);
                      }}
                    >
                      <span>{x.q}</span>
                      <small>{x.tag} →</small>
                    </button>
                  ))}
                </div>
              )}
            </div>

            <span className="meta-pill" title={`Run ${data.meta.run_id}`}>
              <span className="meta-dot" />
              {data.stores.length} stores
            </span>

            <button
              type="button"
              className="btn sm ghost"
              onClick={handleRefresh}
              disabled={refreshing}
              title="Re-run nightly batch pipeline"
            >
              {refreshing ? "Refreshing…" : "Refresh"}
            </button>
          </div>
        </div>
      </header>

      <main className="app">
        {view === "today" && <Today {...props} />}
        {view === "stores" && <Stores {...props} />}
        {view === "customers" && <Customers {...props} />}
        {view === "cars" && <Cars {...props} />}
        {view === "fni" && <Fni {...props} />}
        {view === "value" && <Value {...props} />}
        {view === "trust" && <Trust {...props} />}
      </main>

      <footer className="foot">
        <b>{data.meta.group}</b> · Run <code>{data.meta.run_id?.slice(0, 8)}</code> · Dataset C synthetic benchmark (not live dealership PII). Built beside Tekion ARC via read-only API design.
      </footer>

      {toast && <div className="toast" role="status" aria-live="polite">{toast}</div>}
    </div>
  );
}
