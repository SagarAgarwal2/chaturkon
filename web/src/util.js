// Formatting, colour scale and the in-browser days-to-sell model.

export function inr(x, short = true) {
  if (x === null || x === undefined || Number.isNaN(x)) return "—";
  const v = Math.abs(Number(x));
  const sign = x < 0 ? "−" : "";
  if (short && v >= 1e7) return `${sign}₹${(v / 1e7).toFixed(2)} Cr`;
  if (short && v >= 1e5) return `${sign}₹${(v / 1e5).toFixed(1)} L`;
  return `${sign}₹${Math.round(v).toLocaleString("en-IN")}`;
}

export const pct = (v, d = 0) => `${Number(v).toFixed(d)}%`;

export function fmtKpi(kpi, v) {
  if (v === null || v === undefined) return "—";
  switch (kpi.unit) {
    case "%": return `${v.toFixed(1)}%`;
    case "min": return `${Math.round(v)} min`;
    case "/100": return `${Math.round(v)}`;
    case "₹": return inr(v);
    default: return String(v);
  }
}

// Weather-chart scale for "how far from true peers": better ← normal → worse
export const SCALE = [
  { key: "much-better", label: "Well ahead", color: "#3b4fd8", ink: "#ffffff" },
  { key: "better", label: "Ahead", color: "#4fc1c6", ink: "#0b1433" },
  { key: "normal", label: "In line", color: "#26315f", ink: "#dfe4ff" },
  { key: "worse", label: "Behind", color: "#f7e463", ink: "#0b1433" },
  { key: "much-worse", label: "Outlier", color: "#e8452c", ink: "#ffffff" },
];

export function binFor(severity, flagged) {
  if (flagged) return SCALE[4];
  if (severity >= 1.2) return SCALE[3];
  if (severity <= -2.5) return SCALE[0];
  if (severity <= -1.2) return SCALE[1];
  return SCALE[2];
}

// XGBoost trees exported by pipeline/days_to_sell.py. xgboost compares in float32.
export function makePredictor(model) {
  const trees = model.trees.map((t) => {
    const map = new Map();
    const walk = (n) => { map.set(n.nodeid, n); (n.children || []).forEach(walk); };
    walk(t);
    return map;
  });
  return (x) => {
    let s = model.base_score;
    for (const map of trees) {
      let n = map.get(0);
      while (n.leaf === undefined) {
        const v = Math.fround(x[n.split]);
        n = map.get(v < Math.fround(n.split_condition) ? n.yes : n.no);
      }
      s += n.leaf;
    }
    return s;
  };
}

// Feedback loop: POST to the API when it is there; keep a local log otherwise.
export async function sendFeedback(card_id, outcome) {
  const rec = { card_id, outcome, ts: new Date().toLocaleString("en-IN") };
  try {
    const r = await fetch("/api/feedback", {
      method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ card_id, outcome }),
    });
    if (r.ok) return { ...rec, where: "api" };
  } catch (e) { /* static demo: no API */ }
  try {
    const log = JSON.parse(localStorage.getItem("pulse-feedback") || "[]");
    log.push(rec);
    localStorage.setItem("pulse-feedback", JSON.stringify(log));
  } catch (e) { /* storage blocked */ }
  return { ...rec, where: "local" };
}

export function loadDone() {
  try { return JSON.parse(localStorage.getItem("pulse-done") || "{}"); } catch (e) { return {}; }
}
export function saveDone(d) {
  try { localStorage.setItem("pulse-done", JSON.stringify(d)); } catch (e) { /* ignore */ }
}
