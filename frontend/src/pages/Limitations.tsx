import type { ReactNode } from "react";
import { Card, Section, Takeaways } from "../lib";

type Lim = { t: string; what: ReactNode; did: ReactNode; status: "Handled" | "Partly handled" | "Open" };
const TONE: Record<Lim["status"], string> = { "Handled": "covid", "Partly handled": "", "Open": "other" };

function LimCard({ x }: { x: Lim }) {
  return (
    <div className="lim">
      <div className="lim-h"><b>{x.t}</b><span className={`pill ${TONE[x.status]}`}>{x.status}</span></div>
      <p>{x.what}</p>
      <p className="did"><span>What we did: </span>{x.did}</p>
    </div>
  );
}

export default function Limitations({ res }: { res: any }) {
  const d = res.dataset;
  const last = d.flow[d.flow.length - 1];

  const groups: { title: string; items: Lim[] }[] = [
    {
      title: "The data", items: [
        { t: "Small dataset", status: "Partly handled",
          what: <>Only {last.images} X-rays from {last.patients} patients, so every number has a wide margin of error.</>,
          did: "Report 95% confidence intervals and avoid claiming differences the data cannot support." },
        { t: "Class imbalance", status: "Handled",
          what: <>{d.classes[0].images} COVID-19 vs. {d.classes[1].images} other pneumonia images.</>,
          did: "Class weights, plus balanced accuracy and specificity alongside accuracy." },
        { t: "Lab values are mostly missing", status: "Open",
          what: "Temperature, oxygen and blood counts exist for few patients, and mostly for COVID-19 cases, which can act as a hidden shortcut.",
          did: "Median filling and missing-value flags; SHAP shown with how often each value is recorded." },
        { t: "Mixed image sources", status: "Partly handled",
          what: "Images come from papers and websites, with different hospitals, formats and quality. The AI could learn the source instead of the disease.",
          did: "Crop every X-ray to the lungs and check Grad-CAM heatmaps. This reduces, but cannot remove, source shortcuts." },
        { t: "Notes written after the fact", status: "Partly handled",
          what: "Case-report notes may use wording typical of 2020 COVID-19 reports, even after masking.",
          did: "Mask give-away words and show which words the model uses (Explainability page)." },
        { t: "\"Is the information there?\" as a shortcut", status: "Partly handled",
          what: "Every non-COVID case has notes, but about 20% of COVID-19 cases do not.",
          did: "Removed \"present\" flags from fusion inputs and added a fair test on patients with notes (Robustness page)." },
      ],
    },
    {
      title: "The model", items: [
        { t: "The X-ray model is the weakest link", status: "Open",
          what: "Its heatmaps are not clearly lung-focused, and its accuracy collapses with even mild image noise.",
          did: "Fusion with notes and numbers softens this. A fine-tuned image model is needed to fix it." },
        { t: "Pretrained encoders are frozen", status: "Open",
          what: "The X-ray and text models are used as-is, not fine-tuned. Safer on a small dataset, but may leave accuracy on the table.",
          did: "A deliberate choice for this data size; fine-tuning is future work." },
      ],
    },
    {
      title: "The evaluation", items: [
        { t: "Several images per patient", status: "Handled",
          what: "Images of the same patient are not independent.",
          did: "Patients are never split between training and testing, and a patient-level bootstrap is used. DeLong p-values remain slightly optimistic." },
        { t: "No external test set", status: "Open",
          what: "All results are cross-validated on one collection; we do not know yet how it does on another hospital's data.",
          did: "Planned as future work (see below)." },
      ],
    },
  ];
  const all = groups.flatMap((g) => g.items);
  const count = (s: Lim["status"]) => all.filter((x) => x.status === s).length;

  return (
    <>
      <div className="page-intro">
        <h2>Limitations & future work</h2>
        <p className="lead">What this prototype cannot claim yet, what we did about each weakness, and what comes next.</p>
      </div>

      <Takeaways items={[
        { v: count("Handled"), t: "Handled", tone: "good", d: "Addressed in the method and checked." },
        { v: count("Partly handled"), t: "Partly handled", d: "Reduced, but some risk remains." },
        { v: count("Open"), t: "Open", tone: "warn", d: "Known weaknesses that need more data or work." },
      ]} />

      <div className="callout warn section">
        <b>Not for clinical use.</b> This is an academic research prototype, not a medical device.
      </div>

      <Card className="section">
        {groups.map((g) => (
          <div key={g.title} className="lim-group">
            <h3>{g.title}</h3>
            <div className="lims">{g.items.map((x) => <LimCard key={x.t} x={x} />)}</div>
          </div>
        ))}
      </Card>

      <Section id="future" q="What comes next?"
        answer="Bigger, better-documented data first; then external validation and fine-tuned models."
        tone="neutral">
        <ol className="steps">
          <li><span><b>MIMIC-IV + MIMIC-CXR + MIMIC-IV-ED</b> (credentialed PhysioNet access): pneumonia vs. no pneumonia with emergency-room vital signs, full lab panels and chief complaints. Only the data loader (<code>pipeline/data.py</code>) needs replacing.</span></li>
          <li><span><b>External validation</b> on another hospital's X-rays (e.g. the COVID-19 Radiography Database).</span></li>
          <li><span><b>Fine-tuning</b> the X-ray and text models end to end on the larger dataset.</span></li>
          <li><span><b>Early severity prediction:</b> ICU admission or oxygen need from the first X-ray.</span></li>
          <li><span><b>Prospective evaluation</b> with clinicians and timestamps, so only information available at admission is used.</span></li>
        </ol>
      </Section>

      <Section id="repro" q="Can someone reproduce this?" tone="neutral"
        answer={<>Yes: one command reruns everything, with fixed settings and seed {res.meta.seed}.</>}
        detailsLabel="Show reproducibility details"
        details={<ul style={{ margin: 0 }}>
          <li>Generated {res.meta.generated} · seed {res.meta.seed} · {res.meta.n_folds}-fold patient-grouped CV · {res.meta.n_bootstrap} bootstrap resamples.</li>
          <li>Image encoder: {res.meta.image_encoder}. Text encoder: {res.meta.text_encoder}. All hyperparameters fixed in <code>backend/config.py</code>, never tuned on test folds.</li>
          <li>Dataset: <a href={res.meta.dataset_url} target="_blank">{res.meta.dataset}</a>. Cohen J.P. et al., "COVID-19 Image Data Collection: Prospective Predictions Are the Future", arXiv:2006.11988.</li>
          <li>Rerun everything: <code>python run_pipeline.py</code> (features are cached after the first run).</li>
        </ul>} />
    </>
  );
}
