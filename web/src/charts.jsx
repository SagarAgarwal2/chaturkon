import React, { useEffect, useRef, useState } from "react";

function useSize(ref) {
  const [size, setSize] = useState({ w: 600, h: 280 });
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

function resolveLabelY(items, minY, maxY, minGap = 15) {
  const sorted = [...items].sort((a, b) => a.y - b.y);
  for (let i = 1; i < sorted.length; i++) {
    if (sorted[i].y - sorted[i - 1].y < minGap) {
      sorted[i].y = sorted[i - 1].y + minGap;
    }
  }
  if (sorted.length && sorted[sorted.length - 1].y > maxY) {
    sorted[sorted.length - 1].y = maxY;
    for (let i = sorted.length - 2; i >= 0; i--) {
      if (sorted[i + 1].y - sorted[i].y < minGap) {
        sorted[i].y = sorted[i + 1].y - minGap;
      }
    }
  }
  if (sorted.length && sorted[0].y < minY) {
    sorted[0].y = minY;
    for (let i = 1; i < sorted.length; i++) {
      if (sorted[i].y - sorted[i - 1].y < minGap) {
        sorted[i].y = sorted[i - 1].y + minGap;
      }
    }
  }
  return new Map(sorted.map((item) => [item.id, item.y]));
}

/**
 * Multi-series SVG line chart with collision-safe end labels and interactive crosshair tooltip.
 */
export function LineChart({ series, xTicks, xFmt = (x) => x, yFmt = (y) => y, yDomain, refLines = [], height = 260, note }) {
  const ref = useRef(null);
  const { w } = useSize(ref);
  const h = height;
  const [hover, setHover] = useState(null);
  const narrow = w < 520;
  const hasEndLabels = !narrow && series.some((s) => s.label);
  const m = { l: 44, r: hasEndLabels ? 104 : 16, t: 22, b: 28 };
  const xs = series.flatMap((s) => s.points.map((p) => p.x));
  const ys = series.flatMap((s) => s.points.map((p) => p.y));
  const x0 = Math.min(...xs);
  const x1 = Math.max(...xs);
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

  const endMap = resolveLabelY(
    series
      .filter((s) => s.label && s.points.length)
      .map((s) => ({ id: s.name, y: Y(s.points[s.points.length - 1].y) })),
    m.t + 6,
    h - m.b - 4,
    16
  );

  return (
    <div className="lc" ref={ref} style={{ height: h }} onMouseMove={onMove} onMouseLeave={() => setHover(null)}>
      <svg width={w} height={h} role="img" aria-label={note || "line chart"}>
        {yt.map((t) => (
          <g key={t}>
            <line x1={m.l} x2={w - m.r} y1={Y(t)} y2={Y(t)} className="grid" />
            <text x={m.l - 8} y={Y(t) + 4} textAnchor="end" className="tick">{yFmt(t)}</text>
          </g>
        ))}
        {ticks.map((t) => <text key={t} x={X(t)} y={h - 6} textAnchor="middle" className="tick">{xFmt(t)}</text>)}
        {refLines.map((r) => (
          <g key={r.x}>
            <line x1={X(r.x)} x2={X(r.x)} y1={m.t} y2={h - m.b} className="ref" />
            <text x={X(r.x) + 5} y={m.t - 6} className="reflabel">{narrow && r.short ? r.short : r.label}</text>
          </g>
        ))}
        {series.map((s) => (
          <polyline
            key={s.name}
            fill="none"
            stroke={s.color}
            strokeWidth={s.width || 2.5}
            strokeLinejoin="round"
            strokeLinecap="round"
            points={s.points.map((p) => `${X(p.x)},${Y(p.y)}`).join(" ")}
            opacity={s.dim ? 0.5 : 1}
          />
        ))}
        {hasEndLabels && series.filter((s) => s.label && s.points.length).map((s) => (
          <text
            key={s.name}
            x={w - m.r + 8}
            y={(endMap.get(s.name) ?? Y(s.points[s.points.length - 1].y)) + 4}
            className="endlabel"
            style={{ fill: s.color }}
          >
            {s.label}
          </text>
        ))}
        {hover !== null && (
          <g>
            <line x1={X(hover)} x2={X(hover)} y1={m.t} y2={h - m.b} className="cross" />
            {series.filter((s) => !s.dim).map((s) => {
              const p = s.points.find((q) => q.x === hover);
              return p ? <circle key={s.name} cx={X(p.x)} cy={Y(p.y)} r={4.5} fill={s.color} stroke="#FFFFFF" strokeWidth={2} /> : null;
            })}
          </g>
        )}
      </svg>
      {hover !== null && (
        <div
          className="tip"
          style={{
            left: X(hover) > w * 0.62 ? Math.max(8, X(hover) - 196) : Math.min(X(hover) + 12, w - 196),
          }}
        >
          <div className="tip-head">{xFmt(hover)}</div>
          {series.filter((s) => !s.dim).map((s) => {
            const p = s.points.find((q) => q.x === hover);
            return p ? <div key={s.name}><i style={{ background: s.color }} />{s.name}<span>{yFmt(p.y)}</span></div> : null;
          })}
        </div>
      )}
    </div>
  );
}

/** Horizontal comparison row: actual vs peer/expected on a clean track. */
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
        <span className="db-dot peer" style={{ left: `${pb}%` }} title={`${bLabel}: ${fmt(b)}`} />
        <span className="db-dot you" style={{ left: `${pa}%` }} title={`${aLabel}: ${fmt(a)}`} />
      </div>
    </div>
  );
}

/** Crisp horizontal bar row with tabular value readout. */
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
 * Slope strip: each advisor's z in the raw view (left) vs controlled GLM view (right),
 * with vertical label collision avoidance and hover isolation.
 */
export function SlopeStrip({ advisors, threshold = 2.6, highlight, onPick, picked }) {
  const ref = useRef(null);
  const { w } = useSize(ref);
  const [hovered, setHovered] = useState(null);
  const h = 340;
  const narrow = w < 520;
  const m = { l: narrow ? 68 : 148, r: narrow ? 68 : 148, t: 34, b: 20 };
  const zs = advisors.flatMap((a) => [a.z_raw, a.z_controlled]);
  const lo = Math.min(-4, ...zs);
  const hi = Math.max(4, ...zs);
  const Y = (z) => m.t + (1 - (z - lo) / (hi - lo)) * (h - m.t - m.b);
  const xa = m.l;
  const xb = w - m.r;
  const lab = (a) => (narrow ? a.advisor_id.replace("FA-", "") : `${a.name} · ${a.advisor_id}`);
  const isHi = (a) => highlight.includes(a.advisor_id);
  const hiAdvisors = advisors.filter(isHi);

  const leftYMap = resolveLabelY(
    hiAdvisors.map((a) => ({ id: a.advisor_id, y: Y(a.z_raw) })),
    m.t + 8,
    h - m.b - 6,
    17
  );
  const rightYMap = resolveLabelY(
    hiAdvisors.map((a) => ({ id: a.advisor_id, y: Y(a.z_controlled) })),
    m.t + 8,
    h - m.b - 6,
    17
  );

  const dotColor = (a, side) => {
    const flag = side === "raw" ? a.flag_raw : a.flag_controlled;
    if (flag) return "#DC2626";
    if (a.verdict === "high_performer") return "#059669";
    return "#64748B";
  };

  return (
    <div className="slope" ref={ref} style={{ height: h }}>
      <svg width={w} height={h} role="img" aria-label="Advisor flags, raw report versus like-for-like view">
        <rect x={xa - 18} y={Y(hi)} width={xb - xa + 36} height={Math.max(0, Y(threshold) - Y(hi))} className="zone" />
        <line x1={xa - 18} x2={xb + 18} y1={Y(threshold)} y2={Y(threshold)} stroke="#B91C1C" strokeWidth={1.5} strokeDasharray="5 5" />
        <line x1={xa - 18} x2={xb + 18} y1={Y(0)} y2={Y(0)} className="grid" />
        <text x={xa - 14} y={Y(threshold) - 6} fontSize={11} fontWeight={700} fill="#B91C1C">Flag threshold (z={threshold})</text>
        <text x={xa} y={16} textAnchor="middle" className="colhead">Raw report</text>
        <text x={xb} y={16} textAnchor="middle" className="colhead">Like-for-like GLM</text>
        {advisors.filter((a) => !isHi(a)).map((a) => (
          <line key={a.advisor_id} x1={xa} y1={Y(a.z_raw)} x2={xb} y2={Y(a.z_controlled)} className="slope-q" />
        ))}
        {advisors.filter((a) => !isHi(a)).map((a) => (
          <g key={`d${a.advisor_id}`}>
            <circle cx={xa} cy={Y(a.z_raw)} r={3} fill="#CBD5E1" />
            <circle cx={xb} cy={Y(a.z_controlled)} r={3} fill="#CBD5E1" />
          </g>
        ))}
        {hiAdvisors.map((a) => {
          const active = picked === a.advisor_id;
          const isHov = hovered === a.advisor_id;
          const dimmed = hovered && !isHov && !active;
          const color = a.flag_controlled ? "#DC2626" : a.verdict === "high_performer" ? "#059669" : "#2563EB";
          const ly = leftYMap.get(a.advisor_id) ?? Y(a.z_raw);
          const ry = rightYMap.get(a.advisor_id) ?? Y(a.z_controlled);
          return (
            <g
              key={a.advisor_id}
              className="slope-h"
              opacity={dimmed ? 0.35 : 1}
              onClick={() => onPick(a.advisor_id)}
              onMouseEnter={() => setHovered(a.advisor_id)}
              onMouseLeave={() => setHovered(null)}
              style={{ cursor: "pointer" }}
            >
              <line
                x1={xa} y1={Y(a.z_raw)} x2={xb} y2={Y(a.z_controlled)}
                strokeWidth={active || isHov ? 3.5 : 2}
                strokeDasharray={a.flag_controlled ? undefined : "6 4"}
                strokeLinecap="round"
                stroke={color}
              />
              {Math.abs(ly - Y(a.z_raw)) > 3 && (
                <line x1={xa - 10} y1={ly} x2={xa} y2={Y(a.z_raw)} stroke="#CBD5E1" strokeWidth={1} />
              )}
              {Math.abs(ry - Y(a.z_controlled)) > 3 && (
                <line x1={xb} y1={Y(a.z_controlled)} x2={xb + 10} y2={ry} stroke="#CBD5E1" strokeWidth={1} />
              )}
              <circle cx={xa} cy={Y(a.z_raw)} r={active || isHov ? 5.5 : 4.5} fill={dotColor(a, "raw")} stroke="#FFFFFF" strokeWidth={2} />
              <circle cx={xb} cy={Y(a.z_controlled)} r={active || isHov ? 5.5 : 4.5} fill={dotColor(a, "ctl")} stroke="#FFFFFF" strokeWidth={2} />
              <text
                x={xa - 12}
                y={ly + 4}
                textAnchor="end"
                className="slabel"
                style={{ fill: active || isHov ? "#0F172A" : "#475569", fontWeight: active ? 700 : 500 }}
              >
                {lab(a)}
              </text>
              <text
                x={xb + 12}
                y={ry + 4}
                className="slabel"
                style={{ fill: active || isHov ? "#0F172A" : "#475569", fontWeight: active ? 700 : 500 }}
              >
                {lab(a)}
              </text>
            </g>
          );
        })}
      </svg>
    </div>
  );
}
