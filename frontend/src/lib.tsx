import React from "react";

// One fixed colour per model, used on every chart (colour follows the model, never its rank).
export const MODEL_COLORS: Record<string, string> = {
  "Image only": "#0072B2",
  "Text only": "#E69F00",
  "Tabular only": "#009E73",
  "Early fusion": "#CC79A7",
  "Intermediate fusion": "#56B4E9",
  "Late fusion": "#D55E00",
  "Attention fusion": "#7B61C9",
};

export const f3 = (v: number | null | undefined) => (v == null ? "–" : v.toFixed(3));
export const pct = (v: number | null | undefined) => (v == null ? "–" : `${(v * 100).toFixed(1)}%`);
export const pval = (p: number) => (p < 0.001 ? "< 0.001" : p.toFixed(3));

export function Card(props: { title?: React.ReactNode; sub?: React.ReactNode; children: React.ReactNode; className?: string }) {
  return (
    <div className={`card ${props.className ?? ""}`}>
      {props.title && <h3>{props.title}</h3>}
      {props.sub && <p className="muted" style={{ marginTop: 0 }}>{props.sub}</p>}
      {props.children}
    </div>
  );
}

export function Stat({ v, l }: { v: React.ReactNode; l: React.ReactNode }) {
  return (
    <div className="card stat">
      <div className="v">{v}</div>
      <div className="l">{l}</div>
    </div>
  );
}

export function Legend({ names }: { names: string[] }) {
  return (
    <div className="legend">
      {names.map((n) => (
        <span key={n}><span className="dot" style={{ background: MODEL_COLORS[n] }} />{n}</span>
      ))}
    </div>
  );
}

export function TT({ active, payload, label, fmt, labelFmt }: any) {
  if (!active || !payload?.length) return null;
  return (
    <div className="tt">
      {label != null && <div style={{ fontWeight: 600, marginBottom: 4 }}>{labelFmt ? labelFmt(label) : label}</div>}
      {payload.map((p: any) => (
        <div key={p.dataKey + p.name}>
          <span className="dot" style={{ background: p.color || p.fill }} />
          {p.name}: <b>{fmt ? fmt(p.value) : p.value}</b>
        </div>
      ))}
    </div>
  );
}

export function Meter({ label, value, color }: { label: string; value: number; color: string }) {
  return (
    <div className="meter">
      <span>{label}</span>
      <div className="bar"><span style={{ width: `${Math.max(2, value * 100)}%`, background: color }} /></div>
      <span className="n">{pct(value)}</span>
    </div>
  );
}
