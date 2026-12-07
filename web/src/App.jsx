import React, { useEffect, useMemo, useState } from "react";
import { inr, loadDone, makePredictor, saveDone, sendFeedback } from "./util.js";
import Today from "./views/Today.jsx";
import Stores from "./views/Stores.jsx";
import Customers from "./views/Customers.jsx";
import Cars from "./views/Cars.jsx";
import Fni from "./views/Fni.jsx";
import Value from "./views/Value.jsx";

const VIEWS = [
  { id: "today", label: "Today" },
  { id: "stores", label: "Stores", tag: "2.2" },
  { id: "customers", label: "Customers", tag: "2.1" },
  { id: "cars", label: "Used cars", tag: "2.3" },
  { id: "fni", label: "F&I", tag: "2.4" },
  { id: "value", label: "Value" },
];

export const QUESTIONS = [
  { q: "Who should we call this week?", view: "customers" },
  { q: "Why is Store 4 below its peers?", view: "stores" },
  { q: "Which cars need attention today?", view: "cars" },
  { q: "Which advisors need a review?", view: "fni" },
];

function route(q) {
  const s = q.toLowerCase();
  const store = s.match(/store\s*(\d+)/);
  if (/advisor|f&i|fni|add.?on|insurance|fair|mis.?sell/.test(s)) return { view: "fni" };
  if (/car|stock|ag(e)?ing|lot|inventory|listing|photo/.test(s)) return { view: "cars" };
  if (/call|churn|lapse|win.?back|customer|retain|service due/.test(s)) return { view: "customers" };
  if (store || /peer|below|benchmark|compare|why is|store/.test(s)) return { view: "stores", store: store ? Number(store[1]) : 4 };
  if (/value|roi|rupee|₹|holdout|worth/.test(s)) return { view: "value" };
  return null;
}

/** The plain-English card Pulse sends into T1. */
export function ActionCard({ card, done, onDone, compact }) {
  return (
    <article className={`acard ${done ? "is-done" : ""}`}>
      <header>
        <h3>{card.title}</h3>
        {card.rupee_label ? <span className="rupee">{card.rupee_label}</span> : null}
      </header>
      {card.headline && <p className="ahead">{card.headline}</p>}
      {card.reasons && (
        <ol className="reasons">{card.reasons.map((r) => <li key={r}>{r}</li>)}</ol>
      )}
      {card.what_if && <p className="whatif"><b>What if:</b> {card.what_if}</p>}
      {card.raw_note && <p className="note">{card.raw_note}</p>}
      {!compact && card.action && (
        <footer>
          <div><small>Next move · {card.owner}</small><p>{card.action}</p></div>
          <button type="button" className={done ? "btn ghost" : "btn"} onClick={() => onDone && onDone(card.id)}>
            {done ? "Sent to T1 ✓" : "Send to T1"}
          </button>
        </footer>
      )}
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
  const [askMsg, setAskMsg] = useState("");
  const [done, setDone] = useState(loadDone);
  const [toast, setToast] = useState(null);

  useEffect(() => {
    (async () => {
      try {
        const [p, m] = await Promise.all([fetch("pulse.json"), fetch("dts_model.json")]);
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
    if (location.hash !== `#${v}`) history.replaceState(null, "", `#${v}`);
    window.scrollTo({ top: 0, behavior: "smooth" });
  };

  const markDone = async (id, outcome = "sent_to_t1") => {
    const next = { ...done, [id]: true };
    setDone(next);
    saveDone(next);
    const r = await sendFeedback(id, outcome);
    setToast(r.where === "api" ? "Sent to T1 and logged for tonight's retrain." : "Logged on this device (demo has no live API).");
    setTimeout(() => setToast(null), 3200);
  };

  const submitAsk = (q) => {
    const r = route(q);
    if (!r) { setAskMsg("Try one of the four questions below."); return; }
    setAskMsg("");
    go(r.view, r.store);
  };

  if (err) return <p className="boot">Couldn't load the batch output ({err}). Run <code>python pipeline/run_all.py</code>, then <code>npm run build</code>.</p>;
  if (!data || !predict) return <p className="boot">ARC Pulse · loading the nightly batch…</p>;

  const props = { data, predict, go, done, markDone, focusStore, setFocusStore };
  const persist = view === "today";

  return (
    <div className="app">
      <header className="top">
        <div className="brand">
          <svg width="30" height="30" viewBox="0 0 30 30" aria-hidden="true">
            <rect x="1" y="1" width="28" height="28" rx="7" fill="#f7e463" />
            <polyline points="5,17 10,17 13,9 17,22 20,14 25,14" fill="none" stroke="#0b1433" strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round" />
          </svg>
          <div><b>ARC Pulse</b><small>beside Tekion ARC · data as of {new Date(data.meta.as_of + "T00:00:00").toLocaleDateString("en-IN", { day: "numeric", month: "short", year: "numeric" })}</small></div>
        </div>
        <form className="ask" onSubmit={(e) => { e.preventDefault(); submitAsk(ask); }}>
          <label htmlFor="ask-input" className="sr">Ask Pulse</label>
          <input id="ask-input" value={ask} onChange={(e) => setAsk(e.target.value)} placeholder="Ask Pulse, e.g. Why is Store 4 below its peers?" />
          <button className="btn" type="submit">Ask</button>
        </form>
      </header>
      <nav className="nav" aria-label="Modules">
        {VIEWS.map((v) => (
          <button key={v.id} type="button" className={view === v.id ? "on" : ""} onClick={() => go(v.id)}>
            {v.label}{v.tag && <small>{v.tag}</small>}
          </button>
        ))}
      </nav>
      {(persist || askMsg) && (
        <div className="chips" role="list">
          {askMsg && <span className="askmsg">{askMsg}</span>}
          {QUESTIONS.map((x) => (
            <button key={x.q} type="button" role="listitem" className="chip" onClick={() => { setAsk(x.q); submitAsk(x.q); }}>“{x.q}”</button>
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
      </main>
      <footer className="foot">
        Prototype on synthetic ARC-shaped data: {data.stores.length} stores, 5,000 service customers, 12 months, with problems planted on purpose.
        Read-only: nothing is written back to the DMS except the explanation and next action. Team SS · BIT Mesra.
      </footer>
      {toast && <div className="toast" role="status">{toast}</div>}
    </div>
  );
}

export { inr };
