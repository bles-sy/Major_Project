import React from "react";

// One fixed colour per model, used on every chart (colour follows the model, never its rank).
export const MODEL_COLORS: Record<string, string> = {
  "Image only": "#4aa8e0",
  "Text only": "#f2b45a",
  "Tabular only": "#f07c7c",
  "Early fusion": "#e28ac0",
  "Intermediate fusion": "#9fd8f5",
  "Late fusion": "#5fe39a",
  "Attention fusion": "#a08cf0",
};

/* small stroke icon set */
const ICONS: Record<string, string> = {
  lungs: "M12 3v7M12 10c-1.2 1.4-2.6 2.2-4.3 2.2C5.9 12.2 4 14 4 17.5 4 20 5.6 21 7 21c2.6 0 5-2.4 5-6.5V10zM12 10c1.2 1.4 2.6 2.2 4.3 2.2 1.8 0 3.7 1.8 3.7 5.3 0 2.5-1.6 3.5-3 3.5-2.6 0-5-2.4-5-6.5V10z",
  why: "M12 2a7 7 0 0 0-4 12.7V17h8v-2.3A7 7 0 0 0 12 2zM9 21h6",
  eye: "M1 12s4-8 11-8 11 8 11 8-4 8-11 8-11-8-11-8zM12 15a3 3 0 1 0 0-6 3 3 0 0 0 0 6z",
  bars: "M12 20V10M18 20V4M6 20v-4",
  sliders: "M4 21v-7M4 10V3M12 21v-9M12 8V3M20 21v-5M20 12V3M1 14h6M9 8h6M17 16h6",
  note: "M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8zM14 2v6h6M16 13H8M16 17H8M10 9H8",
  upload: "M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4M17 8l-5-5-5 5M12 3v12",
  chev: "M9 18l6-6-6-6",
  x: "M18 6L6 18M6 6l12 12",
};
export const Icon = ({ n, s = 20 }: { n: string; s?: number }) => (
  <svg width={s} height={s} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><path d={ICONS[n]} /></svg>
);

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

/* ---------- readable-page building blocks ---------- */
export type Tone = "good" | "warn" | "neutral";

/** Row of 2–4 headline findings shown at the top of a page. */
export function Takeaways({ items }: { items: { v: React.ReactNode; t: React.ReactNode; d?: React.ReactNode; tone?: Tone }[] }) {
  return (
    <div className="takeaways">
      {items.map((x, i) => (
        <div key={i} className={`card take ${x.tone ?? "neutral"}`}>
          <div className="v">{x.v}</div>
          <b>{x.t}</b>
          {x.d && <p>{x.d}</p>}
        </div>
      ))}
    </div>
  );
}

/** Chips that jump to sections further down the page. */
export function OnThisPage({ items }: { items: { id: string; label: string }[] }) {
  return (
    <nav className="toc" aria-label="On this page">
      <span className="muted">Jump to</span>
      {items.map((x) => (
        <button key={x.id} className="pill" onClick={() => document.getElementById(x.id)?.scrollIntoView({ behavior: "smooth", block: "start" })}>{x.label}</button>
      ))}
    </nav>
  );
}

/** A question, its one-line answer, one visual, and the fine print folded away. */
export function Section(props: {
  id: string; n?: number; q: React.ReactNode; answer?: React.ReactNode; tone?: Tone;
  children?: React.ReactNode; details?: React.ReactNode; detailsLabel?: string;
}) {
  return (
    <section id={props.id} className="card qa section">
      <div className="qa-head">
        {props.n != null && <span className="qn">{props.n}</span>}
        <div>
          <h3>{props.q}</h3>
          {props.answer && <p className={`answer ${props.tone ?? "good"}`}>{props.answer}</p>}
        </div>
      </div>
      {props.children}
      {props.details && (
        <details className="more">
          <summary>{props.detailsLabel ?? "Show the details"}</summary>
          <div className="more-body">{props.details}</div>
        </details>
      )}
    </section>
  );
}

/** Two-option switch, e.g. "Key models" vs "All models". */
export function Seg<T extends string>({ value, set, options }: { value: T; set: (v: any) => void; options: [T, string][] }) {
  return (
    <div className="seg">
      {options.map(([v, l]) => <button key={v} className={v === value ? "on" : ""} onClick={() => set(v)}>{l}</button>)}
    </div>
  );
}
