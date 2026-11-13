import { useEffect, useState } from "react";
import { Card, MODEL_COLORS, Meter, pct } from "../lib";

const FIELDS = [
  ["age", "Age (years)"], ["temperature", "Temperature (°C)"], ["pO2_saturation", "Oxygen saturation (%)"],
  ["leukocyte_count", "White cells (10⁹/L)"], ["neutrophil_count", "Neutrophils (10⁹/L)"], ["lymphocyte_count", "Lymphocytes (10⁹/L)"],
];
const CLIN_LABEL: Record<string, string> = {
  age: "Age", sex_male: "Sex", temperature: "Temperature", pO2_saturation: "O₂ saturation",
  leukocyte_count: "White cells", neutrophil_count: "Neutrophils", lymphocyte_count: "Lymphocytes",
};

export default function TryPatient() {
  const [mode, setMode] = useState<"sample" | "upload">("sample");
  const [samples, setSamples] = useState<any[]>([]);
  const [sel, setSel] = useState<any>(null);
  const [use, setUse] = useState({ image: true, notes: true, clinical: true });
  const [out, setOut] = useState<any>(null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState("");
  const [api, setApi] = useState<"checking" | "up" | "down">("checking");

  useEffect(() => {
    fetch("/results/samples.json").then((r) => r.json()).then((s) => { setSamples(s); setSel(s[0]); }).catch(() => {});
    fetch("/api/health").then((r) => r.json()).then((h) => setApi(h.ready ? "up" : "down")).catch(() => setApi("down"));
  }, []);

  async function runSample(s = sel, u = use) {
    if (!s) return;
    setBusy(true); setErr("");
    try {
      const r = await fetch("/api/predict/sample", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ id: s.id, use_image: u.image, use_notes: u.notes, use_clinical: u.clinical }),
      });
      if (!r.ok) throw new Error((await r.json()).detail || r.statusText);
      setOut(await r.json());
    } catch (e: any) { setErr(e.message || "The AI server is not running."); setOut(null); }
    setBusy(false);
  }

  async function runUpload(ev: React.FormEvent<HTMLFormElement>) {
    ev.preventDefault();
    const fd = new FormData(ev.currentTarget);
    if (!(fd.get("image") as File)?.size) { setErr("Choose an X-ray image first."); return; }
    fd.set("use_notes", String(use.notes)); fd.set("use_clinical", String(use.clinical));
    setBusy(true); setErr("");
    try {
      const r = await fetch("/api/predict/upload", { method: "POST", body: fd });
      if (!r.ok) throw new Error((await r.json()).detail || r.statusText);
      setOut(await r.json());
    } catch (e: any) { setErr(e.message || "The AI server is not running."); setOut(null); }
    setBusy(false);
  }

  function toggle(k: "image" | "notes" | "clinical") {
    const u = { ...use, [k]: !use[k] };
    if (!u.image && !u.notes && !u.clinical) return;
    setUse(u);
    if (out && mode === "sample") runSample(sel, u);   // live "what if" update
  }

  return (
    <>
      <div className="page-intro">
        <h2>Try a patient</h2>
        <p>
          Pick a held-out patient. The models that make the prediction <b>never saw this patient</b> during training.
          Or upload your own chest X-ray. Switch sources off to see how the prediction changes when information is missing.
        </p>
      </div>
      {api === "down" && (
        <div className="callout warn" style={{ marginBottom: 16 }}>
          The AI server is not running, so live predictions are off (the other pages still work).
          Start it in a terminal: <code>cd backend</code> then <code>.venv\Scripts\uvicorn api.main:app --port 8000</code>
        </div>
      )}

      <div className="seg" style={{ marginBottom: 14 }}>
        <button className={mode === "sample" ? "on" : ""} onClick={() => { setMode("sample"); setOut(null); }}>Sample patients</button>
        <button className={mode === "upload" ? "on" : ""} onClick={() => { setMode("upload"); setOut(null); }}>Upload an X-ray</button>
      </div>

      <div className="grid g2">
        <div>
          {mode === "sample" ? (
            <Card title="1. Choose a patient" sub="Images shown are the lung crops the AI actually sees.">
              <div className="samples">
                {samples.map((s, i) => (
                  <button key={s.id} className={`sample ${sel?.id === s.id ? "on" : ""}`} onClick={() => { setSel(s); setOut(null); }}>
                    <img src={`/results/${s.image}`} alt={`Patient ${i + 1} chest X-ray`} />
                    <small>Patient {i + 1}</small>
                  </button>
                ))}
              </div>
              {sel && (
                <>
                  <h3 style={{ marginTop: 16 }}>Doctor's notes (after masking)</h3>
                  <div className="note">{sel.note || <i>No notes</i>}</div>
                  <h3 style={{ marginTop: 12 }}>Clinical numbers</h3>
                  <div className="tbl-wrap"><table><tbody>
                    {Object.entries(sel.clinical).map(([k, v]: any) => (
                      <tr key={k}><td>{CLIN_LABEL[k]}</td><td>{v == null ? <span className="muted">missing</span> : k === "sex_male" ? (v ? "Male" : "Female") : v}</td></tr>
                    ))}
                  </tbody></table></div>
                  <small>Image licence: {sel.license} · source: <a href={sel.source?.startsWith("http") ? sel.source : `https://doi.org/${sel.source}`} target="_blank">{sel.source}</a></small>
                </>
              )}
            </Card>
          ) : (
            <Card title="1. Upload" sub="PNG or JPG frontal chest X-ray. Notes and numbers are optional.">
              <form className="upload" onSubmit={runUpload}>
                <input type="file" name="image" accept="image/png,image/jpeg" />
                <label className="f">Doctor's notes (optional)<textarea name="notes" placeholder="e.g. 54-year-old man with fever and dry cough for 5 days…" /></label>
                <div className="fields">
                  {FIELDS.map(([k, l]) => <label className="f" key={k}>{l}<input type="number" step="any" name={k} /></label>)}
                  <label className="f">Sex<select name="sex" defaultValue=""><option value="">unknown</option><option value="M">Male</option><option value="F">Female</option></select></label>
                </div>
                <div><button className="primary" disabled={busy || api !== "up"}>{busy ? "Analysing…" : "Analyse"}</button></div>
              </form>
            </Card>
          )}

          <Card title="2. Which information can the AI use?" className="section">
            <div className="toggles">
              {mode === "sample" && <label className="toggle"><input type="checkbox" checked={use.image} onChange={() => toggle("image")} /> X-ray</label>}
              <label className="toggle"><input type="checkbox" checked={use.notes} onChange={() => toggle("notes")} /> Doctor's notes</label>
              <label className="toggle"><input type="checkbox" checked={use.clinical} onChange={() => toggle("clinical")} /> Clinical numbers</label>
            </div>
            {mode === "sample" && <button className="primary" disabled={busy || !sel || api !== "up"} onClick={() => runSample()}>{busy ? "Analysing…" : "Predict"}</button>}
            {err && <p className="err">{err}</p>}
          </Card>
        </div>

        <div>
          {!out && <Card title="3. Result"><p className="muted">The prediction, the X-ray heatmap and the trust given to each source will appear here.</p></Card>}
          {out && <ResultView out={out} />}
        </div>
      </div>
    </>
  );
}

function ResultView({ out }: { out: any }) {
  const isCovid = out.p_covid >= 0.5;
  const correct = out.true_label ? (out.true_label === out.prediction) : null;
  return (
    <>
      <Card title="3. Result">
        <div className="verdict" style={{ color: isCovid ? "var(--covid)" : "var(--other)" }}>{out.prediction}</div>
        <p style={{ marginTop: 2 }}>{out.headline_model} · probability of COVID-19: <b>{pct(out.p_covid)}</b></p>
        <div className="bar" style={{ height: 14 }}>
          <span style={{ width: `${out.p_covid * 100}%`, background: isCovid ? "var(--covid)" : "var(--other)" }} />
        </div>
        {out.true_label && (
          <div className={`callout ${correct ? "good" : "warn"}`} style={{ marginTop: 12 }}>
            True diagnosis: <b>{out.true_label}</b>. {correct ? "The model is correct." : "The model is wrong on this patient."}
          </div>
        )}
        <p className="muted" style={{ marginTop: 10 }}>{out.model_note}</p>
      </Card>

      {out.heatmap_png && (
        <Card title="Where the X-ray model looked (Grad-CAM)" className="section" sub="Bright = regions that pushed the decision. Good models look inside the lungs.">
          <div className="imgs">
            <figure><img src={out.xray_png} alt="Lung crop" /><figcaption>Lung crop</figcaption></figure>
            <figure><img src={out.heatmap_png} alt="Grad-CAM heatmap" /><figcaption>Heatmap</figcaption></figure>
          </div>
        </Card>
      )}

      <Card title="How much the attention model trusted each source" className="section">
        {Object.entries(out.attention).map(([k, v]: any) => <Meter key={k} label={k} value={v} color="var(--accent)" />)}
      </Card>

      <Card title="What every model says" className="section" sub="Probability of COVID-19 from each of the 7 models">
        {Object.entries(out.per_model).map(([k, v]: any) => <Meter key={k} label={k} value={v} color={MODEL_COLORS[k]} />)}
      </Card>
    </>
  );
}
