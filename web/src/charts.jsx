import React, { useEffect, useRef, useState } from "react";

// Measures its box so SVG is drawn at real pixel size.
function useSize(ref) {
  const [size, setSize] = useState({ w: 600, h: 300 });
  useEffect(() => {
    if (!ref.current) return undefined;
    const ro = new ResizeObserver(([e]) => {
      const { width, height } = e.contentRect;
      setSize({ w: Math.max(260, width), h: Math.max(180, height) });
    });
    ro.observe(ref.current);
    return () => ro.disconnect();
  }, [ref]);
  return size;
}

/**
 * Multi-series line chart with a crosshair tooltip.
 */
export function LineChart({ series, xTicks, xFmt = (x) => x, yFmt = (y) => y, yDomain, refLines = [], height = 300, note }) {
  const ref = useRef(null);
  const { w } = useSize(ref);
  const h = height;
  const [hover, setHover] = useState(null);
  const narrow = w < 520;
  const m = { l: 44, r: narrow ? 16 : 116, t: 20, b: 30 };
  const xs = series.flatMap((s) => s.points.map((p) => p.x));
  const ys = series.flatMap((s) => s.points.map((p) => p.y));
  const x0 = Math.min(...xs), x1 = Math.max(...xs);
  const [y0, y1] = yDomain || [Math.min(...ys), Math.max(...ys)];
  const X = (x) => m.l + ((x - x0) / (x1 - x0 || 1)) * (w - m.l - m.r);
  const Y = (y) => m.t + (1 - (y - y0) / (y1 - y0 || 1)) * (h - m.t - m.b);
  const yt = [0, 0.25, 0.5, 0.75, 1].map((f) => y0 + f * (y1 - y0));
  const ticks = (xTicks || [...new Set(xs)]).filter((_, i) => !narrow || i % 2 === 0);
  const allX = [...new Set(xs)].sort((a, b) => a - b);

  const onMove = (e) => {
    const r = ref.current.getBoundingClientRect();
    const px = e.clientX - r.left;
    let best = allX[0];
    for (const x of allX) if (Math.abs(X(x) - px) < Math.abs(X(best) - px)) best = x;
    setHover(best);
  };

  const ends = series.filter((s) => s.label).map((s) => ({ s, y: Y(s.points[s.points.length - 1].y) }))
    .sort((a, b) => a.y - b.y);
  for (let i = 1; i < ends.length; i++) if (ends[i].y - ends[i - 1].y < 18) ends[i].y = ends[i - 1].y + 18;

  return (
    <div className="lc" ref={ref} style={{ height: h }} onMouseMove={onMove} onMouseLeave={() => setHover(null)}>
      <svg width={w} height={h} role="img" aria-label={note || "line chart"}>
        {yt.map((t) => (
          <g key={t}>
            <line x1={m.l} x2={w - m.r} y1={Y(t)} y2={Y(t)} className="grid" />
            <text x={m.l - 8} y={Y(t) + 4} textAnchor="end" className="tick">{yFmt(t)}</text>
          </g>
        ))}
        {ticks.map((t) => <text key={t} x={X(t)} y={h - 8} textAnchor="middle" className="tick">{xFmt(t)}</text>)}
        {refLines.map((r) => (
          <g key={r.x}>
            <line x1={X(r.x)} x2={X(r.x)} y1={m.t} y2={h - m.b} className="ref" />
            <text x={X(r.x) + 6} y={m.t - 4} className="reflabel">{narrow && r.short ? r.short : r.label}</text>
          </g>
        ))}
        {series.map((s) => (
          <polyline
            key={s.name}
            fill="none"
            stroke={s.color}
            strokeWidth={s.width || 3}
            strokeLinejoin="round"
            strokeLinecap="round"
            points={s.points.map((p) => `${X(p.x)},${Y(p.y)}`).join(" ")}
            opacity={s.dim ? 0.65 : 1}
          />
        ))}
        {!narrow && ends.map(({ s, y }) => (
          <text key={s.name} x={w - m.r + 8} y={y + 4} className="endlabel">{s.label}</text>
        ))}
        {hover !== null && (
          <g>
            <line x1={X(hover)} x2={X(hover)} y1={m.t} y2={h - m.b} className="cross" />
            {series.filter((s) => !s.dim).map((s) => {
              const p = s.points.find((q) => q.x === hover);
              return p ? <circle key={s.name} cx={X(p.x)} cy={Y(p.y)} r={5.5} fill={s.color} stroke="#FFFFFF" strokeWidth={2.5} /> : null;
            })}
          </g>
        )}
      </svg>
      {hover !== null && (
        <div className="tip" style={{ left: Math.min(X(hover) + 12, w - 195) }}>
          <b>{xFmt(hover)}</b>
          {series.filter((s) => !s.dim).map((s) => {
            const p = s.points.find((q) => q.x === hover);
            return p ? <div key={s.name}><i style={{ background: s.color }} />{s.name}<span>{yFmt(p.y)}</span></div> : null;
          })}
        </div>
      )}
    </div>
  );
}

/** Horizontal comparison row: store/actual value vs peer/expected value on a mint track. */
export function Dumbbell({ label, a, b, aLabel, bLabel, max, fmt = (v) => v, note }) {
  const pa = Math.min(100, (a / max) * 100);
  const pb = Math.min(100, (b / max) * 100);
  const lo = Math.min(pa, pb);
  const hi = Math.max(pa, pb);
  return (
    <div className="db">
      <div className="db-top">
        <b>{label}</b>
        <span>{`${fmt(a)} vs ${fmt(b)}`}{note ? ` · ${note}` : ""}</span>
      </div>
      <div className="db-t">
        <span className="db-seg" style={{ left: `${lo}%`, width: `${hi - lo}%` }} />
        <span className="db-dot peer" style={{ left: `${pb}%` }} title={`${bLabel} ${fmt(b)}`} />
        <span className="db-dot you" style={{ left: `${pa}%` }} title={`${aLabel} ${fmt(a)}`} />
      </div>
    </div>
  );
}

/** Pill bar with rounded mint track and Fraunces value column. */
export function Bar({ label, value, max, fmt = (v) => v, tone = "acc", sub }) {
  const w = Math.max(0, Math.min(100, (Math.abs(value) / (max || 1)) * 100));
  return (
    <div className="bar">
      <div className="bar-l">{label}{sub && <small>{sub}</small>}</div>
      <div className="bar-t"><span className={`bar-f ${tone}`} style={{ width: `${w}%` }} /></div>
      <div className="bar-v">{fmt(value)}</div>
    </div>
  );
}

/**
 * Slope strip: each advisor's z in the raw view (left) and the controlled view (right).
 */
export function SlopeStrip({ advisors, threshold = 2.6, highlight, onPick, picked }) {
  const ref = useRef(null);
  const { w } = useSize(ref);
  const h = 370;
  const narrow = w < 520;
  const m = { l: narrow ? 70 : 145, r: narrow ? 70 : 145, t: 36, b: 22 };
  const zs = advisors.flatMap((a) => [a.z_raw, a.z_controlled]);
  const lo = Math.min(-4, ...zs), hi = Math.max(4, ...zs);
  const Y = (z) => m.t + (1 - (z - lo) / (hi - lo)) * (h - m.t - m.b);
  const xa = m.l, xb = w - m.r;
  const lab = (a) => (narrow ? a.advisor_id.replace("FA-", "") : `${a.name} · ${a.advisor_id}`);
  const isHi = (a) => highlight.includes(a.advisor_id);
  const dotColor = (a, side) => {
    const flag = side === "raw" ? a.flag_raw : a.flag_controlled;
    return flag ? "#3E55C8" : "#7B9CFF";
  };
  return (
    <div className="slope" ref={ref} style={{ height: h }}>
      <svg width={w} height={h} role="img" aria-label="Advisor flags, raw report versus like-for-like view">
        <rect x={xa - 24} y={Y(hi)} width={xb - xa + 48} height={Math.max(0, Y(threshold) - Y(hi))} className="zone" />
        <line x1={xa - 24} x2={xb + 24} y1={Y(threshold)} y2={Y(threshold)} stroke="#1E3B38" strokeWidth={2} strokeDasharray="7 6" />
        <line x1={xa - 24} x2={xb + 24} y1={Y(0)} y2={Y(0)} className="grid" />
        <text x={xa - 20} y={Y(threshold) - 7} fontSize={13} fontWeight={800} fill="#1E3B38">Flag line</text>
        <text x={xa} y={18} textAnchor="middle" className="colhead">Raw report</text>
        <text x={xb} y={18} textAnchor="middle" className="colhead">Like for like</text>
        {advisors.filter((a) => !isHi(a)).map((a) => (
          <line key={a.advisor_id} x1={xa} y1={Y(a.z_raw)} x2={xb} y2={Y(a.z_controlled)} className="slope-q" />
        ))}
        {advisors.filter(isHi).map((a) => {
          const active = picked === a.advisor_id;
          const color = a.flag_controlled ? "#3E55C8" : "#7B9CFF";
          return (
            <g key={a.advisor_id} className="slope-h" onClick={() => onPick(a.advisor_id)} style={{ cursor: "pointer" }}>
              <line
                x1={xa} y1={Y(a.z_raw)} x2={xb} y2={Y(a.z_controlled)}
                strokeWidth={active ? 6.5 : 3}
                strokeDasharray={a.flag_controlled ? undefined : "8 6"}
                strokeLinecap="round"
                stroke={color}
              />
              <circle cx={xa} cy={Y(a.z_raw)} r={active ? 7 : 5.5} fill={dotColor(a, "raw")} stroke="#FFFFFF" strokeWidth={2.5} />
              <circle cx={xb} cy={Y(a.z_controlled)} r={active ? 7 : 5.5} fill={dotColor(a, "ctl")} stroke="#FFFFFF" strokeWidth={2.5} />
              <text x={xa - 12} y={Y(a.z_raw) + 4} textAnchor="end" className="slabel">{lab(a)}</text>
              <text x={xb + 12} y={Y(a.z_controlled) + 4} className="slabel">{lab(a)}</text>
            </g>
          );
        })}
        {advisors.filter((a) => !isHi(a)).map((a) => (
          <g key={`d${a.advisor_id}`}>
            <circle cx={xa} cy={Y(a.z_raw)} r={3.5} fill="#B8C6C3" />
            <circle cx={xb} cy={Y(a.z_controlled)} r={3.5} fill="#B8C6C3" />
          </g>
        ))}
      </svg>
    </div>
  );
}
