import { useEffect, useRef, useState } from "react";
import { Icon, MODEL_COLORS } from "../lib";
import "../preview.css";

type Use = { image: boolean; notes: boolean; clinical: boolean };
const ALL: Use = { image: true, notes: true, clinical: true };

const CLIN: [string, string, string][] = [
  ["age", "Age", "yrs"], ["sex_male", "Sex", ""], ["temperature", "Temperature", "°C"],
  ["pO2_saturation", "Oxygen level", "%"], ["leukocyte_count", "White cells", "×10⁹/L"], ["lymphocyte_count", "Lymphocytes", "×10⁹/L"],
];
const FIELDS: [string, string][] = [
  ["age", "Age (years)"], ["temperature", "Temperature (°C)"], ["pO2_saturation", "Oxygen saturation (%)"],
  ["leukocyte_count", "White cells (10⁹/L)"], ["neutrophil_count", "Neutrophils (10⁹/L)"], ["lymphocyte_count", "Lymphocytes (10⁹/L)"],
];

/* animated number */
function useCount(target: number, ms = 900) {
  const [v, setV] = useState(0);
  const from = useRef(0);
  useEffect(() => {
    const start = performance.now(), a = from.current;
    let raf = 0;
    const step = (t: number) => {
      const k = Math.min(1, (t - start) / ms), e = 1 - Math.pow(1 - k, 3);
      setV(a + (target - a) * e);
      if (k < 1) raf = requestAnimationFrame(step); else from.current = target;
    };
    raf = requestAnimationFrame(step);
    return () => { cancelAnimationFrame(raf); from.current = target; };
  }, [target]);
  return v;
}

// Local: "" (Vite forwards /api to uvicorn). Online: the Hugging Face Space URL, set as VITE_API_URL when building.
const API = (import.meta.env.VITE_API_URL ?? "").replace(/\/$/, "");
const OFFLINE = API
  ? "The AI server is waking up (the free server sleeps when unused). Please wait a minute and try again."
  : "The AI server is not running.";
const api = (path: string, init: RequestInit) =>
  fetch(API + path, init).catch(() => { throw new Error(OFFLINE); }).then(asJson);

async function asJson(r: Response) {
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || OFFLINE);
  return r.json();
}
// Saved answers for the 12 demo patients (every on/off combination of the three sources), made from the real
// models by the AI server. Used when no AI server is reachable, so the demo also works as a static website.
const saved: Record<number, Promise<any>> = {};
let serverDown = false;
function savedSample(id: number, u: Use) {
  saved[id] ??= fetch(`results/offline/${id}.json`).then((r) => (r.ok ? r.json() : Promise.reject(new Error(OFFLINE))));
  return saved[id].then((d) => {
    const o = d.results[`${+u.image}${+u.notes}${+u.clinical}`];
    if (!o) throw new Error("Keep at least one modality switched on");
    return { ...o, xray_png: d.xray_png };
  });
}
const callSample = (id: number, u: Use, heatmap = true): Promise<any> =>
  serverDown ? savedSample(id, u) : api("/api/predict/sample", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ id, use_image: u.image, use_notes: u.notes, use_clinical: u.clinical, heatmap }),
  }).catch((e) => {
    if (/at least one/i.test(e.message)) throw e;
    serverDown = true;
    return savedSample(id, u).catch(() => { throw e; });
  });
function callUpload(fd: FormData, u: Use) {
  const f = new FormData();
  fd.forEach((v, k) => f.append(k, v));
  f.set("use_notes", String(u.notes)); f.set("use_clinical", String(u.clinical));
  return api("/api/predict/upload", { method: "POST", body: f }).catch((e) => {
    throw serverDown || e.message === OFFLINE
      ? new Error("Uploading your own X-ray needs the AI server, which is not running here. The 12 demo patients still work.")
      : e;
  });
}

type Upload = { fd: FormData; thumb: string; note: string; clinical: Record<string, number | null> };

export default function TryPatient() {
  const [samples, setSamples] = useState<any[]>([]);
  const [sel, setSel] = useState<any>(null);
  const [up, setUp] = useState<Upload | null>(null);
  const [use, setUse] = useState<Use>(ALL);
  const [out, setOut] = useState<any>(null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState("");
  const [heat, setHeat] = useState(70);
  const [modal, setModal] = useState<string | null>(null);
  const [revealed, setRevealed] = useState(false);
  const req = useRef(0);

  useEffect(() => {
    fetch("results/samples.json").then((r) => r.json()).then((s) => { setSamples(s); pick(s[0]); })
      .catch(() => setErr("No samples yet. Run the pipeline first."));
    const k = (e: KeyboardEvent) => e.key === "Escape" && setModal(null);
    addEventListener("keydown", k);
    return () => removeEventListener("keydown", k);
  }, []);

  async function run(job: () => Promise<any>) {
    const my = ++req.current;
    setBusy(true); setErr("");
    try { const o = await job(); if (my === req.current) setOut(o); }
    catch (e: any) { if (my === req.current) setErr(e.message); }
    if (my === req.current) setBusy(false);
  }
  function pick(s: any) {
    setSel(s); setUp(null); setRevealed(false); setUse(ALL);
    run(() => callSample(s.id, ALL));
  }
  function flip(k: keyof Use) {
    const u = { ...use, [k]: !use[k] };
    if (!u.image && !u.notes && !u.clinical) return;
    setUse(u);
    run(() => (up ? callUpload(up.fd, u) : callSample(sel.id, u)));
  }
  async function submitUpload(fd: FormData, thumb: string) {
    const clinical: Record<string, number | null> = {};
    CLIN.forEach(([k]) => {
      const v = k === "sex_male" ? ({ M: 1, F: 0 } as any)[String(fd.get("sex"))] : parseFloat(String(fd.get(k) ?? ""));
      clinical[k] = v == null || Number.isNaN(v) ? null : v;
    });
    setModal(null); setSel(null); setRevealed(false); setUse(ALL);
    setUp({ fd, thumb, note: String(fd.get("notes") ?? ""), clinical });
    await run(async () => { const o = await callUpload(fd, ALL); setUp((u) => u && { ...u, note: o.masked_note }); return o; });
  }
  const runScenario = (u: Use) => (up ? callUpload(up.fd, u) : callSample(sel.id, u, false));

  const p = out?.p_covid ?? 0;
  const isCovid = p >= 0.5;
  const conf = out ? (isCovid ? p : 1 - p) : 0;
  const shown = useCount(conf * 100);
  const color = isCovid ? "var(--n-covid)" : "var(--n-other)";
  const C = 2 * Math.PI * 64;
  const idx = samples.findIndex((s) => s.id === sel?.id) + 1;
  const clinical = up ? up.clinical : sel?.clinical;
  const note = up ? up.note : sel?.note;

  return (
    <>
      <div className="neo-hello">
        <small>{up ? "Your upload" : "Held-out patient"} · Try a patient</small>
        <h1>Let's look inside <em>{up ? "your X-ray" : sel ? `Patient ${idx}'s lungs` : "the lungs"}</em></h1>
      </div>

      <div className="neo-grid">
        {/* ---------------- left: patient ---------------- */}
        <div className="neo-col">
          <div className="g">
            <h3>Choose a patient <small>never seen in training</small></h3>
            <div className="neo-strip">
              {samples.map((s, i) => (
                <button key={s.id} className={`neo-thumb ${sel?.id === s.id ? "on" : ""}`} onClick={() => pick(s)} aria-label={`Patient ${i + 1}`}>
                  <img src={`results/${s.image}`} alt="" /><span>{i + 1}</span>
                </button>
              ))}
            </div>
            <button className="ib" style={{ marginTop: 12 }} onClick={() => setModal("upload")}>
              <span className="ic"><Icon n="upload" /></span>
              <span><b>Upload your own X-ray</b><small>PNG / JPG, notes optional</small></span>
              <span className="chev"><Icon n="chev" s={18} /></span>
            </button>
          </div>

          {clinical && (
            <div className="g">
              <h3>Today's overview <small>clinical numbers</small></h3>
              <div className="tiles">
                {CLIN.map(([k, label, unit]) => {
                  const v = clinical[k];
                  const val = v == null ? "—" : k === "sex_male" ? (v ? "Male" : "Female") : k === "age" ? Math.round(v) : v;
                  return (
                    <div key={k} className={`tile ${v == null ? "missing" : ""}`}>
                      <small>{label}</small>
                      <b>{val}{v != null && unit && <i>{unit}</i>}</b>
                      <div className="st">{v == null ? "not recorded" : "recorded"}</div>
                    </div>
                  );
                })}
              </div>
            </div>
          )}

          {(sel || up) && (
            <div className="g">
              <h3>Doctor's notes <small>masked</small></h3>
              <div className="neo-note"><Masked text={note} /></div>
            </div>
          )}
        </div>

        {/* ---------------- middle: hero + result ---------------- */}
        <div className="neo-col">
          <div className="neo-hero">
            {out?.xray_png ? <img className="base" src={out.xray_png} alt="Lung crop of the chest X-ray" />
              : (up || sel) && <img className="base" src={up ? up.thumb : `results/${sel.image}`} alt="Chest X-ray" />}
            {out?.heatmap_png && use.image && <img src={out.heatmap_png} alt="Grad-CAM heatmap" style={{ opacity: heat / 100 }} />}
            {busy && <div className="neo-scan" />}
            <div className="neo-hero-tag"><span className="chip green">{busy ? "Analysing…" : use.image ? "AI heatmap overlay" : "X-ray switched off"}</span></div>
            {use.image && out?.heatmap_png && (
              <div className="neo-hero-bar">
                <label>X-ray</label>
                <input type="range" min={0} max={100} value={heat} onChange={(e) => setHeat(+e.target.value)} aria-label="Heatmap strength" />
                <label>Heatmap</label>
              </div>
            )}
          </div>

          <div className="g">
            <div className="neo-result">
              <div className={`ring ${busy && !out ? "busy" : ""}`} style={{ color }}>
                <svg width="150" height="150" viewBox="0 0 150 150">
                  <circle className="track" cx="75" cy="75" r="64" strokeWidth="12" fill="none" />
                  <circle className="val" cx="75" cy="75" r="64" strokeWidth="12" fill="none" stroke="currentColor" strokeLinecap="round"
                    strokeDasharray={C} strokeDashoffset={C * (1 - conf)} />
                </svg>
                <div className="mid"><div><b>{out ? Math.round(shown) : "··"}<i>%</i></b><small>confidence</small></div></div>
              </div>
              <div className="neo-verdict">
                <small>{out ? `${out.headline_model} says` : "Waiting for the AI…"}</small>
                <h2 style={{ color }}>{out ? out.prediction : "—"}</h2>
                <p>{out ? `Probability of COVID-19: ${(p * 100).toFixed(1)}%` : "Pick a patient to start."}</p>
                <div className="neo-switches">
                  {([["image", "X-ray"], ["notes", "Notes"], ["clinical", "Numbers"]] as const)
                    .filter(([k]) => !(up && k === "image"))
                    .map(([k, l]) => (
                      <span key={k} className={`sw ${use[k] ? "on" : ""}`} role="switch" aria-checked={use[k]} tabIndex={0}
                        onClick={() => flip(k)} onKeyDown={(e) => (e.key === "Enter" || e.key === " ") && (e.preventDefault(), flip(k))}>
                        <span className="knob" />{l}
                      </span>
                    ))}
                </div>
              </div>
            </div>
          </div>
          {err && <div className="neo-err">{err} Start it with <code>.venv\Scripts\uvicorn api.main:app --port 8000</code> in the backend folder.</div>}
        </div>

        {/* ---------------- right: insight buttons ---------------- */}
        <div className="neo-col neo-col-right">
          <div className="g" style={{ display: "grid", gap: 10 }}>
            <h3 style={{ marginBottom: 2 }}>Insights <small>tap to open</small></h3>
            <Insight icon="why" title="Why this answer?" sub="Which source the AI trusted" onClick={() => setModal("why")} disabled={!out} />
            <Insight icon="eye" title="Where it looked" sub="Heatmap on the X-ray" onClick={() => setModal("heat")} disabled={!out?.heatmap_png} />
            <Insight icon="bars" title="All 7 models" sub="Compare every model's vote" onClick={() => setModal("models")} disabled={!out} />
            <Insight icon="sliders" title="What if info is missing?" sub="Run 4 scenarios live" onClick={() => setModal("whatif")} disabled={!out} />
            <Insight icon="note" title="How notes are cleaned" sub="Hidden give-away words" onClick={() => setModal("notes")} disabled={!sel && !up} />
          </div>

          {sel && !up && (
            <div className="g">
              <h3>True diagnosis</h3>
              {!revealed ? (
                <button className="reveal" onClick={() => setRevealed(true)} disabled={!out}>Reveal the real answer</button>
              ) : (
                <div className={`truth ${out?.true_label === out?.prediction ? "ok" : "bad"}`}>
                  <b>{out?.true_label}</b><br />
                  {out?.true_label === out?.prediction ? "The AI got this one right ✓" : "The AI got this one wrong. Errors are shown honestly."}
                  <br /><small style={{ color: "var(--n-muted)" }}>Type: {sel.subtype}</small>
                </div>
              )}
            </div>
          )}

          <div className="tip">
            <b>Good to know</b>
            <p>{out?.model_note ?? "Each sample patient is predicted by models that never saw them."} Research prototype, not for clinical use.</p>
            {sel && !up && <p style={{ color: "var(--n-muted)" }}>Image licence: {sel.license}</p>}
          </div>
        </div>
      </div>

      {modal && (
        <div className="modal-bg" onClick={() => setModal(null)}>
          <div className="modal" role="dialog" aria-modal="true" onClick={(e) => e.stopPropagation()}>
            {modal === "why" && <WhyModal out={out} close={() => setModal(null)} />}
            {modal === "heat" && <HeatModal out={out} close={() => setModal(null)} />}
            {modal === "models" && <ModelsModal out={out} close={() => setModal(null)} />}
            {modal === "whatif" && <WhatIfModal run={runScenario} close={() => setModal(null)} />}
            {modal === "notes" && <NotesModal note={note} close={() => setModal(null)} />}
            {modal === "upload" && <UploadModal submit={submitUpload} close={() => setModal(null)} />}
          </div>
        </div>
      )}
    </>
  );
}

function Insight({ icon, title, sub, onClick, disabled }: any) {
  return (
    <button className="ib" onClick={onClick} disabled={disabled}>
      <span className="ic"><Icon n={icon} /></span>
      <span><b>{title}</b><small>{sub}</small></span>
      <span className="chev"><Icon n="chev" s={18} /></span>
    </button>
  );
}

function Head({ title, sub, close }: any) {
  return (
    <div className="modal-h">
      <div><h2>{title}</h2><p>{sub}</p></div>
      <button className="x" onClick={close} aria-label="Close"><Icon n="x" s={18} /></button>
    </div>
  );
}

function HBar({ label, v, color }: { label: string; v: number; color: string }) {
  const [w, setW] = useState(0);
  useEffect(() => { const t = setTimeout(() => setW(v), 30); return () => clearTimeout(t); }, [v]);
  return (
    <div className="hbar">
      <span className="lbl">{label}</span>
      <div className="t"><span style={{ width: `${Math.max(1.5, w * 100)}%`, background: color }} /></div>
      <span className="n">{Math.round(v * 100)}%</span>
    </div>
  );
}

function Masked({ text }: { text?: string }) {
  if (!text) return <i style={{ color: "var(--n-muted)" }}>No notes for this patient</i>;
  return <>{text.split(/(\[MASK\])/g).map((t, i) => (t === "[MASK]" ? <mark key={i}>hidden</mark> : <span key={i}>{t}</span>))}</>;
}

function WhyModal({ out, close }: any) {
  const a = out.attention;
  const top = Object.entries(a).sort((x: any, y: any) => y[1] - x[1])[0][0];
  return (
    <>
      <Head title="Why this answer?" sub="The attention model learns how much to trust each source for each patient." close={close} />
      <HBar label="X-ray" v={a["X-ray"]} color="#4aa8e0" />
      <HBar label="Doctor's notes" v={a["Doctor's notes"]} color="#f2b45a" />
      <HBar label="Clinical numbers" v={a["Clinical numbers"]} color="#f07c7c" />
      <p className="explain" style={{ marginTop: 16 }}>
        For this patient the AI leaned most on <b>{top.toLowerCase()}</b>. Sources that are switched off or missing get 0%.
        Like a doctor, it weighs the evidence it has instead of relying on one test.
      </p>
    </>
  );
}

function HeatModal({ out, close }: any) {
  return (
    <>
      <Head title="Where the AI looked" sub="Grad-CAM heatmap from the X-ray model" close={close} />
      <div className="pair">
        <figure><img src={out.xray_png} alt="Lung crop" /><figcaption>What the AI sees (lung crop)</figcaption></figure>
        <figure><img src={out.heatmap_png} alt="Grad-CAM heatmap" /><figcaption>Bright = pushed the decision</figcaption></figure>
      </div>
      <p className="explain" style={{ marginTop: 14 }}>
        Bright areas pushed the X-ray model towards its answer. Across all patients the heatmap falls inside the lungs about as often as chance,
        so we treat it with caution. That is one reason the system also reads the notes and numbers.
      </p>
    </>
  );
}

function ModelsModal({ out, close }: any) {
  const rows = Object.entries(out.per_model) as [string, number][];
  return (
    <>
      <Head title="What every model says" sub="Probability of COVID-19 from each of the 7 models. Line in the middle = 50%." close={close} />
      <div className="half">{rows.map(([k, v]) => <HBar key={k} label={k} v={v} color={MODEL_COLORS[k]} />)}</div>
      <p className="explain" style={{ marginTop: 14 }}>
        The first three use one source each. The last four <b>combine</b> them. <b>{out.headline_model}</b> is shown as the main answer
        because it scored best in cross-validation.
      </p>
    </>
  );
}

const SCEN: { k: string; u: Use }[] = [
  { k: "All information", u: ALL },
  { k: "Without doctor's notes", u: { image: true, notes: false, clinical: true } },
  { k: "Without clinical numbers", u: { image: true, notes: true, clinical: false } },
  { k: "X-ray only", u: { image: true, notes: false, clinical: false } },
];

function WhatIfModal({ run, close }: { run: (u: Use) => Promise<any>; close: () => void }) {
  const [res, setRes] = useState<(any | null)[]>(SCEN.map(() => null));
  const [err, setErr] = useState("");
  useEffect(() => {
    let alive = true;
    (async () => {
      for (let i = 0; i < SCEN.length; i++) {
        try {
          const o = await run(SCEN[i].u);
          if (!alive) return;
          setRes((r) => r.map((x, j) => (j === i ? o : x)));
        } catch (e: any) { if (alive) setErr(e.message); return; }
      }
    })();
    return () => { alive = false; };
  }, []);
  return (
    <>
      <Head title="What if information is missing?" sub="We re-run the AI live with sources removed. Hospitals often lack some data." close={close} />
      <div className="scen">
        {SCEN.map((s, i) => {
          const o = res[i];
          const c = o && (o.p_covid >= 0.5 ? "var(--n-covid)" : "var(--n-other)");
          return (
            <div className="row" key={s.k}>
              <div>
                <b style={{ fontSize: 14 }}>{s.k}</b><br />
                {o ? <small>says <b style={{ color: c }}>{o.prediction}</b></small> : <small>running…</small>}
                <div style={{ marginTop: 8 }}>{o ? <HBar label="P(COVID-19)" v={o.p_covid} color={c} /> : <div className="skeleton" />}</div>
              </div>
            </div>
          );
        })}
      </div>
      {err && <p className="neo-err" style={{ marginTop: 12 }}>{err}</p>}
    </>
  );
}

function NotesModal({ note, close }: { note?: string; close: () => void }) {
  const n = ((note ?? "").match(/\[MASK\]/g) || []).length;
  return (
    <>
      <Head title="How the notes are cleaned" sub="Stopping the AI from reading the answer" close={close} />
      <div className="g" style={{ padding: 14 }}><div className="neo-note" style={{ maxHeight: 220 }}><Masked text={note} /></div></div>
      <p className="explain" style={{ marginTop: 14 }}>
        Words that would give the answer away (<b>COVID, SARS, PCR, germ names, drug names, places, dates</b> and journal words like "figure")
        are replaced before the AI reads the note. {n ? <>This note had <b>{n}</b> hidden part{n > 1 ? "s" : ""}.</> : <>This note had nothing to hide.</>}
        {" "}Only symptoms and descriptions a doctor would write remain.
      </p>
    </>
  );
}

function UploadModal({ submit, close }: { submit: (fd: FormData, thumb: string) => void; close: () => void }) {
  const [thumb, setThumb] = useState("");
  const [err, setErr] = useState("");
  function onSubmit(e: React.FormEvent<HTMLFormElement>) {
    e.preventDefault();
    const fd = new FormData(e.currentTarget);
    if (!(fd.get("image") as File)?.size) { setErr("Choose an X-ray image first."); return; }
    submit(fd, thumb);
  }
  return (
    <>
      <Head title="Upload your own X-ray" sub="A frontal chest X-ray (PNG or JPG). Notes and numbers are optional." close={close} />
      <form className="upload-form" onSubmit={onSubmit}>
        <label className="drop">
          {thumb ? <img src={thumb} alt="Selected X-ray" /> : <><Icon n="upload" s={26} /><span>Click to choose an image</span></>}
          <input type="file" name="image" accept="image/png,image/jpeg" hidden
            onChange={(e) => { const f = e.target.files?.[0]; if (f) { setThumb(URL.createObjectURL(f)); setErr(""); } }} />
        </label>
        <label className="f">Doctor's notes (optional)<textarea name="notes" placeholder="e.g. 54-year-old man with fever and dry cough for 5 days…" /></label>
        <div className="upload-fields">
          {FIELDS.map(([k, l]) => <label className="f" key={k}>{l}<input type="number" step="any" name={k} /></label>)}
          <label className="f">Sex<select name="sex" defaultValue=""><option value="">unknown</option><option value="M">Male</option><option value="F">Female</option></select></label>
        </div>
        {err && <p className="neo-err">{err}</p>}
        <button className="primary" type="submit">Analyse this X-ray</button>
      </form>
    </>
  );
}
